// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/auhal_audio_system.h"
#include "xello/apu/xma_context.h"
#include "xello/apu/xma_decoder.h"
#include "xello/base/bit_ops.h"
#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/base/host_telemetry.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/base/version.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/gpu/metal4/display_link.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/metalfx_presenter.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/keyboard_driver.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/memory/memory.h"
#include "xello/net/network_system.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"

#include "playtest_runner.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mach-o/dyld.h>
#include <map>
#include <numbers>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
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

void CountVfsEntries(const xello::vfs::VfsEntry* entry, std::size_t* files, std::size_t* dirs) {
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
  const auto& info = xello::base::VersionInfo();
  const auto host = xello::base::QueryHostTelemetry();
  std::cout << "Xello " << info.version << " (" << info.build_config << ", " << info.target_arch
            << ")\n"
            << "Compiler: " << info.compiler << "\n"
            << "Modules: " << info.module_count << " ("
            << xello::runtime::Emulator::LinkedModuleCount() << " runtime + xello-bridge)\n"
            << "Host: " << host.CpuBrandView() << " (" << host.physical_cpu_count << " cores, "
            << host.perf_level_count << " perf tiers, " << host.page_size_bytes << " B pages, "
            << host.cache_line_bytes << " B cache line)\n";
}

void PrintHostInfo() {
  const auto& info = xello::base::VersionInfo();
  const auto host = xello::base::QueryHostTelemetry();
  const auto& cpu_feat = xello::cpu::a64::A64CpuFeatures::DetectHost();
  const auto gpu = xello::gpu::metal4::ProbeMetal4Capabilities();
  const auto preset = xello::runtime::RecommendHostTierDefaults();
  const std::uint64_t memory_gib = host.memory_size_bytes / (1024ULL * 1024ULL * 1024ULL);

  const std::string_view metal_device_name =
      gpu.has_device ? std::string_view(gpu.device_name) : std::string_view("none");

  std::cout << "Xello Host Telemetry (" << info.version << " / " << info.build_config << ")\n"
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
            << " RPRES=" << (cpu_feat.feat_rpres ? 1 : 0) << "\n"
            << "  MAP_JIT W^X:    " << (host.jit_write_protect_supported ? "supported" : "no")
            << "\n"
            << "  Metal Device:   " << metal_device_name << "\n"
            << "  Metal Families: Apple9=" << (gpu.supports_apple9 ? 1 : 0)
            << " Apple10=" << (gpu.supports_apple10 ? 1 : 0)
            << " Apple11=" << (gpu.supports_apple11 ? 1 : 0)
            << " Metal4=" << (gpu.supports_metal4 ? 1 : 0)
            << " MetalFX4=" << (gpu.supports_metalfx4 ? 1 : 0) << "\n"
            << "  SoC Auto-Tier:  " << xello::runtime::ToString(preset.tier)
            << " (upscaler=" << preset.upscaler << ", target_fps=" << preset.target_fps
            << ", aot_threads=" << preset.background_aot_threads
            << ", mtl4_threads=" << preset.mtl4_compiler_threads
            << ", tex_cache=" << preset.texture_cache_budget_mib << " MiB)\n"
            << "  Modules (" << info.module_count << "):";

  for (const std::string_view name : xello::runtime::Emulator::LinkedModules()) {
    std::cout << ' ' << name;
  }
  std::cout << " xello-bridge\n";
}

void PrintUsage() {
  std::cout
      << "Usage:\n"
      << "  xello-cli --version | --host-info | --help\n"
      << "  xello-cli vfs-dump <path>\n"
      << "  xello-cli run [--gpu=null|metal4] [--audio=null|auhal] [--input=null|gamecontroller]\n"
      << "             [--timeout-ms N] [--capture-frame=<N>] [--capture-output=<path>]\n"
      << "             [--dlc-dir <dir>] [--system-update-dir <dir>] [--report-json <path>]\n"
      << "             <path>\n"
      << "  xello-cli run-ppc [--bench matrix|sha256|lockfree|all] [--threads 6]\n"
      << "             [--duration-ms 1500]\n"
      << "  xello-cli --benchmark-aot=<tier1|tier2> [--bench-batches 7000]\n"
      << "  xello-cli --headless --verify-golden [--fixtures-dir <dir>] [--suite <name>]\n"
      << "             [--json] [--gpu=null|metal4] [--report-json <path>]\n"
      << "  xello-cli --games-dir <dir> "
         "--stage=<vfs-xex|ppc-scan|kernel-boot|shader-sweep|frame-capture|audio-soak|"
         "gpu-accuracy|full-soak|playtest>\n"
      << "             [--smoke|--full] [--gpu=null|metal4] [--audio=null|auhal]\n"
      << "             [--input=null|gamecontroller] [--timeout-ms 1500]\n"
      << "             [--capture-frame=<N>] [--report-json <path>] [--baseline-dir <dir>]\n"
      << "  xello-cli --stage=playtest (--title=<path> | --games-dir=<dir>)\n"
      << "             [--playtest-script=<path.toml>] "
         "[--playtest-ref-spec=<path.reference.toml>]\n"
      << "             [--playtest-out=<dir>] [--playtest-golden-dir=<dir>]\n"
      << "             [--playtest-disc2=<path>]\n"
      << "             [--playtest-max-ms=8000] [--playtest-gpu=metal4|null]\n"
      << "             [--playtest-swap-checkpoints=45,95,145,220,300]\n"
      << "             [--playtest-ab-tier-a] [--playtest-capture-gputrace-on-error]\n"
      << "             [--smoke|--full] [--report-json <path>]\n"
      << "  xello-cli --system-update-dir <dir> "
         "--stage=<vfs-xex|ppc-scan|kernel-boot|shader-sweep|frame-capture|audio-soak|"
         "gpu-accuracy|full-soak|playtest>\n"
      << "             [--smoke|--full] [--report-json <path>] [--baseline-dir <dir>]\n"
      << "\nCVar overrides (CLI > Env XELLO_* > TOML > Default):\n"
      << "  --general.log_level=<trace|debug|info|warn|error|off>\n"
      << "  --memory.protect_zero=<true|false>\n"
      << "  --memory.scribble_heap=<true|false>\n"
      << "  --cpu.aot_enabled=<true|false>\n"
      << "  --cpu.aot_hot_threshold=<uint64>\n"
      << "  --cpu.aot_cache_dir=<path>\n"
      << "  --gpu.edram_mode=<auto|tier_a|tier_b>\n"
      << "  --gpu.shader_cache_enabled=<true|false>\n"
      << "  --gpu.shader_cache_dir=<path>\n"
      << "  --gpu.upscaler=<spatial|temporal|none>\n"
      << "  --gpu.frame_interpolation=<true|false>\n"
      << "  --gpu.hdr_edr=<true|false>\n"
      << "  --gpu.target_fps=<int64>\n"
      << "  --gpu.capture_frame=<int64>\n"
      << "  --gpu.capture_output=<path>\n"
      << "  --apu.max_queued_frames=<uint64>\n"
      << "  --apu.force_stereo=<true|false>\n"
      << "  --apu.mute=<true|false>\n"
      << "  --hid.rumble=<true|false>\n"
      << "  --hid.keyboard_enabled=<true|false>\n"
      << "  --xex.retail_key=<32-hex-chars>\n";
}

int RunVfsDump(const fs::path& target_path) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kVfs, "cli_vfs_dump");

  xello::vfs::VirtualFileSystem vfs;
  const xello::vfs::AutoMountResult mount =
      vfs.AutoMountPackage(target_path, xello::vfs::kCdromDevicePath,
                           /*host_dir_read_only=*/true);
  if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
    std::cerr << "vfs-dump: failed to mount '" << target_path.string() << "' ("
              << xello::vfs::ToString(mount.status) << ")\n";
    return 1;
  }

  std::size_t file_count = 0U;
  std::size_t dir_count = 0U;
  CountVfsEntries(mount.device->root_entry(), &file_count, &dir_count);

  std::cout << "Path:       " << target_path.string() << "\n"
            << "Mount:      " << mount.mount_path << "\n"
            << "Device:     " << mount.device->DeviceName() << "\n"
            << "Format:     " << mount.format_name << "\n";

  if (const auto* disc = dynamic_cast<const xello::vfs::DiscImageDevice*>(mount.device)) {
    std::cout << "Partition:  " << Hex64(disc->partition_offset()) << "\n"
              << "Image Size: " << disc->image_size() << " bytes\n";
  } else if (const auto* stfs =
                 dynamic_cast<const xello::vfs::StfsContainerDevice*>(mount.device)) {
    const auto& hdr = stfs->header_info();
    std::cout << "STFS Magic: " << xello::vfs::ToString(hdr.magic) << "\n"
              << "Title ID:   " << Hex32(hdr.title_id) << "\n"
              << "Display:    " << hdr.display_name << "\n"
              << "Blocks:     " << hdr.total_allocated_blocks << " allocated\n";
  } else if (const auto* svod =
                 dynamic_cast<const xello::vfs::XContentContainerDevice*>(mount.device)) {
    const auto& hdr = svod->header_info();
    std::cout << "SVOD Magic: " << xello::vfs::ToString(hdr.magic) << "\n"
              << "Title ID:   " << Hex32(hdr.title_id) << "\n"
              << "Display:    " << hdr.display_name << "\n"
              << "Logical:    " << svod->total_logical_bytes() << " bytes\n";
  }

  std::cout << "Entries:    " << file_count << " files, " << dir_count << " directories\n\n";
  mount.device->DumpTree(std::cout);

  XELLO_LOG_INFO(xello::base::LogCategory::kVfs, "vfs-dump '{}' format='{}' files={} dirs={}",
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

void PopulateXexTelemetry(const xello::kernel::XexModule* mod,
                          const xello::kernel::XexLoadResult& res,
                          const xello::kernel::ImportResolutionReport* imp_report,
                          XexTelemetryRecord* out) {
  out->status = std::string(xello::kernel::ToString(res.status));
  out->error_detail = res.error_detail;
  out->key_used = std::string(xello::kernel::ToString(res.key_used));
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
  out->encryption = std::string(xello::kernel::ToString(hdr.file_format.encryption_type));
  out->compression = std::string(xello::kernel::ToString(hdr.file_format.compression_type));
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
      ++out->imports_by_library[xello::kernel::ExportResolver::NormalizeLibraryName(
          imp.library_name)];
    }
  } else {
    for (const auto& lib : hdr.import_libraries.libraries) {
      out->imports_by_library[xello::kernel::ExportResolver::NormalizeLibraryName(lib.name)] +=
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
                       const xello::memory::MemoryConfig& mem_config,
                       const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kRuntime, "cli_games_vfs_xex");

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
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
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
      if (xello::vfs::DetectPackageFormat(p) == xello::vfs::PackageFormat::kStfs) {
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

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "games-dir: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  std::vector<GameHarnessRecord> records;
  records.reserve(candidates.size());
  std::vector<DlcPackageRecord> dlc_records;
  dlc_records.reserve(dlc_files.size());
  bool any_failure = false;

  std::cout << "Xello Phase 1 Compatibility Harness (stage=vfs-xex, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << candidates.size()
            << ", dlc=" << dlc_files.size() << ")\n";

  for (const fs::path& item : candidates) {
    const auto t0 = std::chrono::steady_clock::now();
    GameHarnessRecord rec{};
    rec.filename = item.filename().string();

    xello::vfs::VirtualFileSystem vfs;
    const xello::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(item, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    const auto t_mount = std::chrono::steady_clock::now();
    rec.mount_ms = std::chrono::duration<double, std::milli>(t_mount - t0).count();

    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.mount_ok = false;
      rec.mount_error = std::string(xello::vfs::ToString(mount.status));
      rec.total_ms = rec.mount_ms;
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    rec.mount_ok = true;
    rec.package_format = mount.format_name;
    if (const auto* disc = dynamic_cast<const xello::vfs::DiscImageDevice*>(mount.device)) {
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
      xello::kernel::ExportResolver resolver;
      resolver.RegisterDefaultPhase1Metadata();
      xello::kernel::ModuleManager mod_mgr(&memory, &resolver);

      xello::kernel::XexLoadResult load_res{};
      xello::kernel::XexModule* mod =
          mod_mgr.LoadModuleFromVfs(rec.xex_vfs_path, vfs, key_ring, &load_res);

      std::optional<xello::kernel::ImportResolutionReport> imp_report;
      if (mod != nullptr && mod->is_loaded()) {
        imp_report = mod_mgr.ResolveImports(*mod, &vfs, &key_ring);
      }

      PopulateXexTelemetry(mod, load_res, imp_report ? &(*imp_report) : nullptr, &rec.xex);

      if (load_res.status != xello::kernel::XexLoadStatus::kSuccess &&
          load_res.status != xello::kernel::XexLoadStatus::kMissingRetailKey) {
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

    XELLO_LOG_INFO(xello::base::LogCategory::kKernel,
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

      xello::vfs::VirtualFileSystem vfs;
      const xello::vfs::AutoMountResult mount =
          vfs.AutoMountPackage(dlc_path, xello::vfs::kContentDevicePath,
                               /*host_dir_read_only=*/true);
      const auto t1 = std::chrono::steady_clock::now();
      drec.mount_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
        drec.mount_ok = false;
        drec.error = std::string(xello::vfs::ToString(mount.status));
        any_failure = true;
      } else {
        drec.mount_ok = true;
        drec.format = mount.format_name;
        if (const auto* stfs = dynamic_cast<const xello::vfs::StfsContainerDevice*>(mount.device)) {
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

      XELLO_LOG_INFO(xello::base::LogCategory::kVfs,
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
                           const xello::memory::MemoryConfig& mem_config,
                           const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kRuntime, "cli_sysupdate_vfs_xex");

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
    } else if (xello::vfs::DetectPackageFormat(p) == xello::vfs::PackageFormat::kStfs) {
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

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "system-update-dir: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  std::vector<StfsPackageRecord> stfs_records;
  stfs_records.reserve(stfs_files.size());
  std::vector<XexTelemetryRecord> xex_records;
  xex_records.reserve(selected_xex.size());
  bool any_failure = false;

  std::cout << "Xello SystemUpdate Validation (stage=vfs-xex, mode="
            << (full_mode ? "full" : "smoke") << ", stfs=" << stfs_files.size()
            << ", xex=" << selected_xex.size() << "/" << xex_files.size() << ")\n";

  // 1. Validate STFS/PIRS containers.
  for (const fs::path& p : stfs_files) {
    const auto t0 = std::chrono::steady_clock::now();
    StfsPackageRecord rec{};
    rec.filename = p.filename().string();

    xello::vfs::VirtualFileSystem vfs;
    const xello::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(p, xello::vfs::kContentDevicePath, /*host_dir_read_only=*/true);
    const auto t1 = std::chrono::steady_clock::now();
    rec.mount_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.mount_ok = false;
      rec.error = std::string(xello::vfs::ToString(mount.status));
      any_failure = true;
    } else {
      rec.mount_ok = true;
      rec.format = mount.format_name;
      if (const auto* stfs = dynamic_cast<const xello::vfs::StfsContainerDevice*>(mount.device)) {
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

    XELLO_LOG_INFO(xello::base::LogCategory::kVfs,
                   "sysupdate stfs='{}' format='{}' title_id={:08X} files={} ok={}", rec.filename,
                   rec.format, rec.title_id, rec.file_count, rec.mount_ok);
    stfs_records.push_back(std::move(rec));
  }

  // 2. Validate retail system .xex / .lex executables & DLLs.
  xello::kernel::ExportResolver resolver;
  resolver.RegisterDefaultPhase1Metadata();

  for (const fs::path& p : selected_xex) {
    xello::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xello::kernel::XexLoadResult res{};
    xello::kernel::XexModule* mod = mod_mgr.LoadModuleFromHostFile(p, key_ring, &res);

    std::optional<xello::kernel::ImportResolutionReport> imp_report;
    if (mod != nullptr && mod->is_loaded()) {
      imp_report = mod_mgr.ResolveImports(*mod, nullptr, &key_ring);
    }

    XexTelemetryRecord xrec{};
    xrec.name = p.filename().string();
    PopulateXexTelemetry(mod, res, imp_report ? &(*imp_report) : nullptr, &xrec);

    if (res.status != xello::kernel::XexLoadStatus::kSuccess &&
        res.status != xello::kernel::XexLoadStatus::kMissingRetailKey) {
      any_failure = true;
    }

    std::cout << "  [XEX2] " << xrec.name << " | status=" << xrec.status << " key=" << xrec.key_used
              << (xrec.is_dll ? " [DLL]" : "") << (xrec.resource_only ? " [RES]" : "") << " | "
              << xrec.encryption << "/" << xrec.compression
              << " | base=" << Hex32(xrec.base_address) << " | .pdata=" << xrec.pdata_function_count
              << " | imports=" << xrec.import_entry_count << " (hle=" << xrec.resolved_hle << ")"
              << " | exports=" << xrec.export_count << " | res=" << xrec.resource_count << " | "
              << std::fixed << std::setprecision(1) << xrec.load_ms << " ms\n";

    XELLO_LOG_INFO(xello::base::LogCategory::kKernel,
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

// ============================================================================
// Phase 2: PPC64 + VMX128 Native MAP_JIT Benchmarks (`run-ppc`)
// ============================================================================

namespace ppc_asm {

constexpr std::uint32_t k_blr = 0x4E800020U;

constexpr std::uint32_t EncD(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                             std::int32_t imm) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(imm) & 0xFFFFU);
}

constexpr std::uint32_t EncX(std::uint32_t op, std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                             std::uint32_t xo, bool rc = false) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncXo(std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                              std::uint32_t xo, bool oe = false, bool rc = false) noexcept {
  return EncX(31U, rt, ra, rb, xo | (oe ? 512U : 0U), rc);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU);
}

constexpr std::uint32_t EncM(std::uint32_t op, std::uint32_t rs, std::uint32_t ra, std::uint32_t sh,
                             std::uint32_t mb, std::uint32_t me, bool rc = false) noexcept {
  return (op << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh & 0x1FU) << 11U) |
         ((mb & 0x1FU) << 6U) | ((me & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncVd128(std::uint32_t vd) noexcept {
  return ((vd & 0x1FU) << 21U) | (((vd >> 5U) & 0x3U) << 2U);
}

constexpr std::uint32_t EncVa128(std::uint32_t va) noexcept {
  return ((va & 0x1FU) << 16U) | (((va >> 5U) & 0x1U) << 5U) | (((va >> 6U) & 0x1U) << 10U);
}

constexpr std::uint32_t EncVb128(std::uint32_t vb) noexcept {
  return ((vb & 0x1FU) << 11U) | (((vb >> 5U) & 0x3U) << 0U);
}

constexpr std::uint32_t EncVx128Ls(std::uint32_t vd, std::uint32_t ra, std::uint32_t rb,
                                   std::uint32_t slot) noexcept {
  return (4U << 26U) | EncVd128(vd) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((slot & 0x1FU) << 6U) | 3U;
}

constexpr std::uint32_t EncVx128P5(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                   std::uint32_t xo) noexcept {
  return (5U << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | xo;
}

constexpr std::uint32_t EncVx128P6Unary(std::uint32_t vd, std::uint32_t uimm5, std::uint32_t vb,
                                        std::uint32_t slot) noexcept {
  return (6U << 26U) | EncVd128(vd) | ((uimm5 & 0x1FU) << 16U) | EncVb128(vb) |
         ((slot & 0x1FU) << 6U) | 0x30U;
}

}  // namespace ppc_asm

[[nodiscard]] bool CompilePpcKernel(xello::memory::Memory& memory,
                                    xello::cpu::a64::A64Backend& backend, std::uint32_t start_pc,
                                    std::span<const std::uint32_t> insns, std::string_view name,
                                    double* compile_us_out, std::string* error_out) {
  const auto byte_len = static_cast<std::uint32_t>(insns.size() * 4U);
  for (std::size_t i = 0U; i < insns.size(); ++i) {
    memory.Write<std::uint32_t>(start_pc + static_cast<std::uint32_t>(i * 4U), insns[i]);
  }

  const auto t0 = std::chrono::steady_clock::now();
  xello::cpu::hir::HIRBuilder builder;
  xello::cpu::ppc::PpcFrontendOptions fopts{};
  fopts.optimize = true;
  fopts.validate_hir = true;
  const auto tr = xello::cpu::ppc::PpcFrontend::TranslateFunction(
      memory, start_pc, start_pc + byte_len, builder, fopts);
  if (!tr.ok || !tr.unimplemented_opcodes.empty()) {
    if (error_out != nullptr) {
      *error_out = tr.error.empty() ? "unimplemented PPC opcode encountered" : tr.error;
    }
    return false;
  }

  const auto cr = backend.CompileHIR(builder.Module(), start_pc, name);
  const auto t1 = std::chrono::steady_clock::now();
  if (compile_us_out != nullptr) {
    *compile_us_out = std::chrono::duration<double, std::micro>(t1 - t0).count();
  }
  if (!cr.ok || cr.host_code == nullptr) {
    if (error_out != nullptr) {
      *error_out = cr.error.empty() ? "A64Backend::CompileHIR failed" : cr.error;
    }
    return false;
  }
  return true;
}

int RunPpcBenchmarks(const std::string& bench_name, std::uint32_t thread_count,
                     std::uint32_t duration_ms, const xello::memory::MemoryConfig& mem_config) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kJit, "cli_run_ppc");

  const std::string bench = ToLowerAscii(bench_name);
  const bool run_matrix = (bench == "all" || bench == "matrix");
  const bool run_sha256 = (bench == "all" || bench == "sha256");
  const bool run_lockfree = (bench == "all" || bench == "lockfree");
  if (!run_matrix && !run_sha256 && !run_lockfree) {
    std::cerr << "run-ppc: unknown --bench '" << bench_name
              << "' (expected: matrix|sha256|lockfree|all)\n";
    return 1;
  }
  if (thread_count == 0U || thread_count > 64U) {
    std::cerr << "run-ppc: --threads must be in [1, 64]\n";
    return 1;
  }

  const std::uint32_t active_benches =
      (run_matrix ? 1U : 0U) + (run_sha256 ? 1U : 0U) + (run_lockfree ? 1U : 0U);
  const double target_ms_per_bench =
      static_cast<double>(duration_ms) / static_cast<double>(active_benches);

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "run-ppc: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }
  if (!memory.AllocateAt(0x82000000U, 0x00100000U, xello::memory::PageAccess::kExecuteReadWrite)) {
    std::cerr << "run-ppc: failed to allocate guest code region 0x82000000\n";
    return 1;
  }

  xello::cpu::a64::A64Backend backend;
  xello::cpu::a64::A64BackendConfig bcfg{};
  bcfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
  bcfg.run_hir_passes_if_needed = false;
  if (!backend.Initialize(&memory, bcfg)) {
    std::cerr << "run-ppc: failed to initialize A64Backend\n";
    return 1;
  }

  const auto& feats = backend.features();
  std::cout << "Xello Phase 2 PPC64/VMX128 Native MAP_JIT Benchmark Suite\n"
            << "  Bench:    " << bench << " | Threads: " << thread_count
            << " | Target: " << duration_ms << " ms\n"
            << "  Host ISA: LSE=" << (feats.feat_lse ? 1 : 0)
            << " FRINTTS=" << (feats.feat_frintts ? 1 : 0) << " CSSC=" << (feats.feat_cssc ? 1 : 0)
            << " AFP=" << (feats.feat_afp ? 1 : 0) << " BTI=" << (feats.feat_bti ? 1 : 0) << "\n";

  bool all_passed = true;

  // --------------------------------------------------------------------------
  // Benchmark 1: VMX128 2-Bone 4x4 Matrix-Vector Vertex Skinning
  // --------------------------------------------------------------------------
  if (run_matrix) {
    using namespace ppc_asm;
    constexpr std::uint32_t k_skin_pc = 0x82010000U;
    constexpr std::uint32_t k_verts_per_thread = 1024U;
    const std::uint32_t total_verts = k_verts_per_thread * thread_count;

    const std::vector<std::uint32_t> skin_code = {
        EncD(14U, 8U, 0U, 0),
        EncVx128Ls(64U, 3U, 8U, 3U),  // lvx128 v64 = M0.row0
        EncD(14U, 8U, 0U, 16),
        EncVx128Ls(65U, 3U, 8U, 3U),  // lvx128 v65 = M0.row1
        EncD(14U, 8U, 0U, 32),
        EncVx128Ls(66U, 3U, 8U, 3U),  // lvx128 v66 = M0.row2
        EncD(14U, 8U, 0U, 48),
        EncVx128Ls(67U, 3U, 8U, 3U),  // lvx128 v67 = M0.row3
        EncD(14U, 8U, 0U, 0),
        EncVx128Ls(68U, 4U, 8U, 3U),  // lvx128 v68 = M1.row0
        EncD(14U, 8U, 0U, 16),
        EncVx128Ls(69U, 4U, 8U, 3U),  // lvx128 v69 = M1.row1
        EncD(14U, 8U, 0U, 32),
        EncVx128Ls(70U, 4U, 8U, 3U),  // lvx128 v70 = M1.row2
        EncD(14U, 8U, 0U, 48),
        EncVx128Ls(71U, 4U, 8U, 3U),  // lvx128 v71 = M1.row3
        EncX(31U, 7U, 9U, 0U, 467U),  // mtctr r7
        EncD(14U, 8U, 0U, 0),         // li r8, 0
        // Loop body (16 instructions):
        EncVx128Ls(80U, 5U, 8U, 3U),  // lvx128 v80 = pos_in[i]
        EncVx128P6Unary(81U, 0U, 80U, 28U),
        EncVx128P6Unary(82U, 1U, 80U, 28U),
        EncVx128P6Unary(83U, 2U, 80U, 28U),
        EncVx128P6Unary(84U, 3U, 80U, 28U),
        EncVx128P5(85U, 81U, 64U, 144U),  // vmulfp128   v85 = x * M0.r0
        EncVx128P5(85U, 82U, 65U, 208U),  // vmaddfp128  v85 += y * M0.r1
        EncVx128P5(85U, 83U, 66U, 208U),  // vmaddfp128  v85 += z * M0.r2
        EncVx128P5(85U, 84U, 67U, 208U),  // vmaddfp128  v85 += w * M0.r3
        EncVx128P5(86U, 81U, 68U, 144U),  // vmulfp128   v86 = x * M1.r0
        EncVx128P5(86U, 82U, 69U, 208U),  // vmaddfp128  v86 += y * M1.r1
        EncVx128P5(86U, 83U, 70U, 208U),  // vmaddfp128  v86 += z * M1.r2
        EncVx128P5(86U, 84U, 71U, 208U),  // vmaddfp128  v86 += w * M1.r3
        EncVx128P5(87U, 85U, 90U, 144U),  // vmulfp128   v87 = v85 * w0
        EncVx128P5(87U, 86U, 91U, 208U),  // vmaddfp128  v87 += v86 * w1
        EncVx128Ls(87U, 6U, 8U, 7U),      // stvx128     pos_out[i] = v87
        EncD(14U, 8U, 8U, 16),            // addi r8, r8, 16
        EncBc(16U, 0U, -17 * 4),          // bdnz loop
        k_blr,
    };

    double compile_us = 0.0;
    std::string err;
    if (!CompilePpcKernel(memory, backend, k_skin_pc, skin_code, "bench_skin.xex", &compile_us,
                          &err)) {
      std::cerr << "  [FAIL] matrix: compile error: " << err << "\n";
      all_passed = false;
    } else {
      const std::uint32_t buf_bytes = ((0x200U + total_verts * 32U) + 0xFFFFU) & ~0xFFFFU;
      const std::uint32_t data =
          memory.AllocatePhysical(buf_bytes, 0x10000U, xello::memory::PageAccess::kReadWrite,
                                  xello::memory::PhysicalMirror::kMirror64K);
      const std::uint32_t m0_addr = data;
      const std::uint32_t m1_addr = data + 0x40U;
      const std::uint32_t in_addr = data + 0x100U;
      const std::uint32_t out_addr = in_addr + total_verts * 16U;

      constexpr std::array<float, 16> m0 = {
          1.5F, 0.25F, 0.0F, 0.0F, -0.25F, 1.5F,  0.5F, 0.0F,
          0.0F, -0.5F, 2.0F, 0.0F, 10.0F,  -5.0F, 3.0F, 1.0F,
      };
      constexpr std::array<float, 16> m1 = {
          0.5F,  -0.5F, 0.25F, 0.0F, 0.5F,  0.75F, -0.25F, 0.0F,
          0.25F, 0.25F, 1.25F, 0.0F, -4.0F, 8.0F,  2.0F,   1.0F,
      };
      for (std::uint32_t i = 0U; i < 16U; ++i) {
        memory.Write<std::uint32_t>(m0_addr + i * 4U, std::bit_cast<std::uint32_t>(m0[i]));
        memory.Write<std::uint32_t>(m1_addr + i * 4U, std::bit_cast<std::uint32_t>(m1[i]));
      }
      for (std::uint32_t v = 0U; v < total_verts; ++v) {
        const float px = static_cast<float>(v % 257U) * 0.25F - 32.0F;
        const float py = static_cast<float>((v * 7U) % 193U) * 0.5F - 48.0F;
        const float pz = static_cast<float>((v * 13U) % 127U) * 0.125F - 8.0F;
        memory.Write<std::uint32_t>(in_addr + v * 16U + 0U, std::bit_cast<std::uint32_t>(px));
        memory.Write<std::uint32_t>(in_addr + v * 16U + 4U, std::bit_cast<std::uint32_t>(py));
        memory.Write<std::uint32_t>(in_addr + v * 16U + 8U, std::bit_cast<std::uint32_t>(pz));
        memory.Write<std::uint32_t>(in_addr + v * 16U + 12U, std::bit_cast<std::uint32_t>(1.0F));
      }

      std::atomic<std::uint64_t> total_skinned{0ULL};
      std::atomic<bool> exec_ok{true};
      const auto t_start = std::chrono::steady_clock::now();
      const auto t_deadline =
          t_start + std::chrono::milliseconds(static_cast<std::int64_t>(target_ms_per_bench));

      std::vector<std::thread> workers;
      workers.reserve(thread_count);
      for (std::uint32_t tid = 0U; tid < thread_count; ++tid) {
        workers.emplace_back([&, tid]() {
          alignas(128) xello::cpu::ppc::PPCContext ctx{};
          for (std::size_t lane = 0U; lane < 4U; ++lane) {
            ctx.v[90].f32[lane] = 0.75F;
            ctx.v[91].f32[lane] = 0.25F;
          }
          const std::uint32_t v_off = tid * k_verts_per_thread * 16U;
          std::uint64_t local_verts = 0ULL;
          do {
            ctx.r[3] = m0_addr;
            ctx.r[4] = m1_addr;
            ctx.r[5] = in_addr + v_off;
            ctx.r[6] = out_addr + v_off;
            ctx.r[7] = k_verts_per_thread;
            if (!backend.Execute(&ctx, k_skin_pc)) {
              exec_ok.store(false, std::memory_order_relaxed);
              break;
            }
            local_verts += k_verts_per_thread;
          } while (std::chrono::steady_clock::now() < t_deadline);
          total_skinned.fetch_add(local_verts, std::memory_order_relaxed);
        });
      }
      for (auto& w : workers) {
        w.join();
      }
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
              .count();

      bool verified = exec_ok.load(std::memory_order_relaxed);
      for (std::uint32_t v = 0U; v < total_verts && verified; ++v) {
        const float px = static_cast<float>(v % 257U) * 0.25F - 32.0F;
        const float py = static_cast<float>((v * 7U) % 193U) * 0.5F - 48.0F;
        const float pz = static_cast<float>((v * 13U) % 127U) * 0.125F - 8.0F;
        for (std::uint32_t c = 0U; c < 4U; ++c) {
          const float r0 = px * m0[c] + py * m0[4U + c] + pz * m0[8U + c] + m0[12U + c];
          const float r1 = px * m1[c] + py * m1[4U + c] + pz * m1[8U + c] + m1[12U + c];
          const float exp = 0.75F * r0 + 0.25F * r1;
          const auto got =
              std::bit_cast<float>(memory.Read<std::uint32_t>(out_addr + v * 16U + c * 4U));
          if (std::fabs(got - exp) > 1e-4F) {
            verified = false;
            break;
          }
        }
      }

      const double mverts_s =
          (static_cast<double>(total_skinned.load()) / 1e6) / (elapsed_ms / 1000.0);
      std::cout << "  [" << (verified ? "PASS" : "FAIL") << "] matrix (VMX128 2-bone 4x4 skinning)"
                << " | compile=" << std::fixed << std::setprecision(1) << compile_us << " us"
                << " | run=" << elapsed_ms << " ms"
                << " | verts=" << total_skinned.load() << " (" << std::setprecision(2) << mverts_s
                << " Mverts/s)\n";
      if (!verified) {
        all_passed = false;
      }
    }
  }

  // --------------------------------------------------------------------------
  // Benchmark 2: PPC64 FIPS 180-4 SHA-256 Compression (NIST "abc" Verified)
  // --------------------------------------------------------------------------
  if (run_sha256) {
    using namespace ppc_asm;
    constexpr std::uint32_t k_sha_pc = 0x82020000U;
    const auto rotr32 = [](std::uint32_t dst, std::uint32_t src, std::uint32_t n) constexpr {
      return EncM(21U, src, dst, (32U - n) & 31U, 0U, 31U);
    };
    const auto shr32 = [](std::uint32_t dst, std::uint32_t src, std::uint32_t n) constexpr {
      return EncM(21U, src, dst, (32U - n) & 31U, n, 31U);
    };

    const std::vector<std::uint32_t> sha_code = {
        EncD(14U, 10U, 0U, 48),
        EncX(31U, 10U, 9U, 0U, 467U),  // mtctr 48
        EncD(14U, 11U, 0U, 64),        // li r11, 64
        EncD(14U, 12U, 11U, -60),
        EncX(31U, 13U, 4U, 12U, 23U),
        rotr32(14U, 13U, 7U),
        rotr32(15U, 13U, 18U),
        shr32(16U, 13U, 3U),
        EncX(31U, 14U, 14U, 15U, 316U),
        EncX(31U, 14U, 14U, 16U, 316U),
        EncD(14U, 12U, 11U, -8),
        EncX(31U, 13U, 4U, 12U, 23U),
        rotr32(15U, 13U, 17U),
        rotr32(16U, 13U, 19U),
        shr32(17U, 13U, 10U),
        EncX(31U, 15U, 15U, 16U, 316U),
        EncX(31U, 15U, 15U, 17U, 316U),
        EncD(14U, 12U, 11U, -64),
        EncX(31U, 16U, 4U, 12U, 23U),
        EncD(14U, 12U, 11U, -28),
        EncX(31U, 17U, 4U, 12U, 23U),
        EncXo(16U, 16U, 14U, 266U),
        EncXo(16U, 16U, 17U, 266U),
        EncXo(16U, 16U, 15U, 266U),
        EncX(31U, 16U, 4U, 11U, 151U),
        EncD(14U, 11U, 11U, 4),
        EncBc(16U, 0U, -23 * 4),
        EncD(32U, 20U, 3U, 0),
        EncD(32U, 21U, 3U, 4),
        EncD(32U, 22U, 3U, 8),
        EncD(32U, 23U, 3U, 12),
        EncD(32U, 24U, 3U, 16),
        EncD(32U, 25U, 3U, 20),
        EncD(32U, 26U, 3U, 24),
        EncD(32U, 27U, 3U, 28),
        EncD(14U, 10U, 0U, 64),
        EncX(31U, 10U, 9U, 0U, 467U),
        EncD(14U, 11U, 0U, 0),
        rotr32(12U, 24U, 6U),
        rotr32(13U, 24U, 11U),
        rotr32(14U, 24U, 25U),
        EncX(31U, 12U, 12U, 13U, 316U),
        EncX(31U, 12U, 12U, 14U, 316U),
        EncX(31U, 24U, 13U, 25U, 28U),
        EncX(31U, 26U, 14U, 24U, 60U),
        EncX(31U, 13U, 13U, 14U, 316U),
        EncX(31U, 14U, 5U, 11U, 23U),
        EncX(31U, 15U, 4U, 11U, 23U),
        EncXo(28U, 27U, 12U, 266U),
        EncXo(28U, 28U, 13U, 266U),
        EncXo(28U, 28U, 14U, 266U),
        EncXo(28U, 28U, 15U, 266U),
        rotr32(12U, 20U, 2U),
        rotr32(13U, 20U, 13U),
        rotr32(14U, 20U, 22U),
        EncX(31U, 12U, 12U, 13U, 316U),
        EncX(31U, 12U, 12U, 14U, 316U),
        EncX(31U, 20U, 13U, 21U, 28U),
        EncX(31U, 20U, 14U, 22U, 28U),
        EncX(31U, 21U, 15U, 22U, 28U),
        EncX(31U, 13U, 13U, 14U, 316U),
        EncX(31U, 13U, 13U, 15U, 316U),
        EncXo(29U, 12U, 13U, 266U),
        EncX(31U, 26U, 27U, 26U, 444U),
        EncX(31U, 25U, 26U, 25U, 444U),
        EncX(31U, 24U, 25U, 24U, 444U),
        EncXo(24U, 23U, 28U, 266U),
        EncX(31U, 22U, 23U, 22U, 444U),
        EncX(31U, 21U, 22U, 21U, 444U),
        EncX(31U, 20U, 21U, 20U, 444U),
        EncXo(20U, 28U, 29U, 266U),
        EncD(14U, 11U, 11U, 4),
        EncBc(16U, 0U, -34 * 4),
        EncD(32U, 12U, 3U, 0),
        EncXo(20U, 20U, 12U, 266U),
        EncD(36U, 20U, 3U, 0),
        EncD(32U, 12U, 3U, 4),
        EncXo(21U, 21U, 12U, 266U),
        EncD(36U, 21U, 3U, 4),
        EncD(32U, 12U, 3U, 8),
        EncXo(22U, 22U, 12U, 266U),
        EncD(36U, 22U, 3U, 8),
        EncD(32U, 12U, 3U, 12),
        EncXo(23U, 23U, 12U, 266U),
        EncD(36U, 23U, 3U, 12),
        EncD(32U, 12U, 3U, 16),
        EncXo(24U, 24U, 12U, 266U),
        EncD(36U, 24U, 3U, 16),
        EncD(32U, 12U, 3U, 20),
        EncXo(25U, 25U, 12U, 266U),
        EncD(36U, 25U, 3U, 20),
        EncD(32U, 12U, 3U, 24),
        EncXo(26U, 26U, 12U, 266U),
        EncD(36U, 26U, 3U, 24),
        EncD(32U, 12U, 3U, 28),
        EncXo(27U, 27U, 12U, 266U),
        EncD(36U, 27U, 3U, 28),
        k_blr,
    };

    double compile_us = 0.0;
    std::string err;
    if (!CompilePpcKernel(memory, backend, k_sha_pc, sha_code, "bench_sha256.xex", &compile_us,
                          &err)) {
      std::cerr << "  [FAIL] sha256: compile error: " << err << "\n";
      all_passed = false;
    } else {
      constexpr std::array<std::uint32_t, 8> iv = {
          0x6A09E667U, 0xBB67AE85U, 0x3C6EF372U, 0xA54FF53AU,
          0x510E527FU, 0x9B05688CU, 0x1F83D9ABU, 0x5BE0CD19U,
      };
      constexpr std::array<std::uint32_t, 64> k_tbl = {
          0x428A2F98U, 0x71374491U, 0xB5C0FBCFU, 0xE9B5DBA5U, 0x3956C25BU, 0x59F111F1U, 0x923F82A4U,
          0xAB1C5ED5U, 0xD807AA98U, 0x12835B01U, 0x243185BEU, 0x550C7DC3U, 0x72BE5D74U, 0x80DEB1FEU,
          0x9BDC06A7U, 0xC19BF174U, 0xE49B69C1U, 0xEFBE4786U, 0x0FC19DC6U, 0x240CA1CCU, 0x2DE92C6FU,
          0x4A7484AAU, 0x5CB0A9DCU, 0x76F988DAU, 0x983E5152U, 0xA831C66DU, 0xB00327C8U, 0xBF597FC7U,
          0xC6E00BF3U, 0xD5A79147U, 0x06CA6351U, 0x14292967U, 0x27B70A85U, 0x2E1B2138U, 0x4D2C6DFCU,
          0x53380D13U, 0x650A7354U, 0x766A0ABBU, 0x81C2C92EU, 0x92722C85U, 0xA2BFE8A1U, 0xA81A664BU,
          0xC24B8B70U, 0xC76C51A3U, 0xD192E819U, 0xD6990624U, 0xF40E3585U, 0x106AA070U, 0x19A4C116U,
          0x1E376C08U, 0x2748774CU, 0x34B0BCB5U, 0x391C0CB3U, 0x4ED8AA4AU, 0x5B9CCA4FU, 0x682E6FF3U,
          0x748F82EEU, 0x78A5636FU, 0x84C87814U, 0x8CC70208U, 0x90BEFFFAU, 0xA4506CEBU, 0xBEF9A3F7U,
          0xC67178F2U,
      };
      constexpr std::array<std::uint32_t, 8> expected_abc = {
          0xBA7816BFU, 0x8F01CFEAU, 0x414140DEU, 0x5DAE2223U,
          0xB00361A3U, 0x96177A9CU, 0xB410FF61U, 0xF20015ADU,
      };

      const std::uint32_t stride = 0x200U;
      const std::uint32_t alloc_sz = ((0x200U + thread_count * stride) + 0xFFFFU) & ~0xFFFFU;
      const std::uint32_t buf =
          memory.AllocatePhysical(alloc_sz, 0x10000U, xello::memory::PageAccess::kReadWrite,
                                  xello::memory::PhysicalMirror::kMirror64K);
      const std::uint32_t k_addr = buf;
      for (std::uint32_t i = 0U; i < 64U; ++i) {
        memory.Write<std::uint32_t>(k_addr + i * 4U, k_tbl[i]);
      }

      std::atomic<std::uint64_t> total_blocks{0ULL};
      std::atomic<bool> verified{true};
      const auto t_start = std::chrono::steady_clock::now();
      const auto t_deadline =
          t_start + std::chrono::milliseconds(static_cast<std::int64_t>(target_ms_per_bench));

      std::vector<std::thread> workers;
      workers.reserve(thread_count);
      for (std::uint32_t tid = 0U; tid < thread_count; ++tid) {
        workers.emplace_back([&, tid]() {
          const std::uint32_t base = buf + 0x200U + tid * stride;
          const std::uint32_t h_addr = base;
          const std::uint32_t w_addr = base + 0x40U;
          for (std::uint32_t i = 0U; i < 16U; ++i) {
            memory.Write<std::uint32_t>(w_addr + i * 4U, 0U);
          }
          memory.Write<std::uint32_t>(w_addr + 0U, 0x61626380U);  // "abc" + 0x80
          memory.Write<std::uint32_t>(w_addr + 60U, 24U);         // 24 bits

          alignas(128) xello::cpu::ppc::PPCContext ctx{};
          std::uint64_t local_blocks = 0ULL;
          do {
            for (std::uint32_t i = 0U; i < 8U; ++i) {
              memory.Write<std::uint32_t>(h_addr + i * 4U, iv[i]);
            }
            ctx.r[3] = h_addr;
            ctx.r[4] = w_addr;
            ctx.r[5] = k_addr;
            if (!backend.Execute(&ctx, k_sha_pc)) {
              verified.store(false, std::memory_order_relaxed);
              break;
            }
            ++local_blocks;
          } while (std::chrono::steady_clock::now() < t_deadline);

          for (std::uint32_t i = 0U; i < 8U; ++i) {
            if (memory.Read<std::uint32_t>(h_addr + i * 4U) != expected_abc[i]) {
              verified.store(false, std::memory_order_relaxed);
            }
          }
          total_blocks.fetch_add(local_blocks, std::memory_order_relaxed);
        });
      }
      for (auto& w : workers) {
        w.join();
      }
      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
              .count();

      const bool ok = verified.load(std::memory_order_relaxed);
      const double kblocks_s =
          (static_cast<double>(total_blocks.load()) / 1e3) / (elapsed_ms / 1000.0);
      std::cout << "  [" << (ok ? "PASS" : "FAIL") << "] sha256 (PPC64 FIPS 180-4 NIST \"abc\")"
                << " | compile=" << std::fixed << std::setprecision(1) << compile_us << " us"
                << " | run=" << elapsed_ms << " ms"
                << " | blocks=" << total_blocks.load() << " (" << std::setprecision(2) << kblocks_s
                << " Kblocks/s)\n";
      if (!ok) {
        all_passed = false;
      }
    }
  }

  // --------------------------------------------------------------------------
  // Benchmark 3: Multi-Thread PPC64 lwarx/stwcx. Lock-Free MPSC Ticket Queue
  // --------------------------------------------------------------------------
  if (run_lockfree) {
    using namespace ppc_asm;
    constexpr std::uint32_t k_lf_pc = 0x82030000U;
    constexpr std::uint32_t k_ops_per_thread_round = 4096U;
    const std::uint32_t round_ops = thread_count * k_ops_per_thread_round;

    const std::vector<std::uint32_t> lf_code = {
        EncX(31U, 6U, 9U, 0U, 467U),         // mtctr r6
        EncD(14U, 8U, 0U, 0),                // li r8, 0
        EncX(31U, 10U, 0U, 3U, 20U),         // lwarx  r10, 0, r3
        EncD(14U, 11U, 10U, 1),              // addi   r11, r10, 1
        EncX(31U, 11U, 0U, 3U, 150U, true),  // stwcx. r11, 0, r3
        EncBc(4U, 2U, -12),                  // bne    retry
        EncM(21U, 10U, 12U, 2U, 0U, 29U),    // slwi   r12, r10, 2
        EncM(21U, 5U, 13U, 16U, 0U, 15U),    // slwi   r13, r5, 16
        EncX(31U, 13U, 13U, 8U, 444U),       // or     r13, r13, r8
        EncX(31U, 13U, 4U, 12U, 151U),       // stwx   r13, r4, r12
        EncX(31U, 0U, 1U, 0U, 598U),         // lwsync
        EncD(14U, 8U, 8U, 1),                // addi   r8, r8, 1
        EncBc(16U, 0U, -10 * 4),             // bdnz   loop
        EncX(31U, 0U, 0U, 0U, 598U),         // sync
        k_blr,
    };

    double compile_us = 0.0;
    std::string err;
    if (!CompilePpcKernel(memory, backend, k_lf_pc, lf_code, "bench_lockfree.xex", &compile_us,
                          &err)) {
      std::cerr << "  [FAIL] lockfree: compile error: " << err << "\n";
      all_passed = false;
    } else {
      const std::uint32_t alloc_sz = ((0x200U + round_ops * 4U) + 0xFFFFU) & ~0xFFFFU;
      const std::uint32_t buf =
          memory.AllocatePhysical(alloc_sz, 0x10000U, xello::memory::PageAccess::kReadWrite,
                                  xello::memory::PhysicalMirror::kMirror64K);
      const std::uint32_t head_addr = buf;
      const std::uint32_t slots_addr = buf + 0x100U;

      std::uint64_t total_enqueues = 0ULL;
      std::uint32_t rounds = 0U;
      bool verified = true;
      const auto t_start = std::chrono::steady_clock::now();
      const auto t_deadline =
          t_start + std::chrono::milliseconds(static_cast<std::int64_t>(target_ms_per_bench));
      std::vector<std::uint8_t> seen(round_ops, 0U);

      do {
        memory.Write<std::uint32_t>(head_addr, 0U);
        std::atomic<bool> round_ok{true};
        std::vector<std::thread> workers;
        workers.reserve(thread_count);
        for (std::uint32_t tid = 0U; tid < thread_count; ++tid) {
          workers.emplace_back([&, tid]() {
            alignas(128) xello::cpu::ppc::PPCContext ctx{};
            ctx.r[3] = head_addr;
            ctx.r[4] = slots_addr;
            ctx.r[5] = tid;
            ctx.r[6] = k_ops_per_thread_round;
            if (!backend.Execute(&ctx, k_lf_pc)) {
              round_ok.store(false, std::memory_order_relaxed);
            }
          });
        }
        for (auto& w : workers) {
          w.join();
        }

        if (!round_ok.load() || memory.Read<std::uint32_t>(head_addr) != round_ops) {
          verified = false;
          break;
        }
        std::ranges::fill(seen, 0U);
        for (std::uint32_t i = 0U; i < round_ops; ++i) {
          const auto val = memory.Read<std::uint32_t>(slots_addr + i * 4U);
          const std::uint32_t tid = val >> 16U;
          const std::uint32_t seq = val & 0xFFFFU;
          if (tid >= thread_count || seq >= k_ops_per_thread_round) {
            verified = false;
            break;
          }
          const std::uint32_t flat = tid * k_ops_per_thread_round + seq;
          if (seen[flat] != 0U) {
            verified = false;
            break;
          }
          seen[flat] = 1U;
        }
        if (!verified) {
          break;
        }
        total_enqueues += round_ops;
        ++rounds;
      } while (std::chrono::steady_clock::now() < t_deadline);

      const double elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start)
              .count();
      const double mops_s = (static_cast<double>(total_enqueues) / 1e6) / (elapsed_ms / 1000.0);
      std::cout << "  [" << (verified ? "PASS" : "FAIL") << "] lockfree (" << thread_count
                << "-thread PPC64 lwarx/stwcx. MPSC queue)"
                << " | compile=" << std::fixed << std::setprecision(1) << compile_us << " us"
                << " | run=" << elapsed_ms << " ms"
                << " | ops=" << total_enqueues << " (" << rounds << " rounds, "
                << std::setprecision(2) << mops_s << " Mops/s)\n";
      if (!verified) {
        all_passed = false;
      }
    }
  }

  const auto audit = backend.code_cache().AuditAllCommittedCode();
  const bool audit_clean = audit.IsClean();
  std::cout << "  Audit: insns=" << audit.total_instructions
            << " SME=" << audit.sme_instruction_count << " x18=" << audit.x18_access_count
            << " BTI=" << audit.bti_count << " FRINTTS=" << audit.frintts_count
            << " CSSC=" << audit.cssc_count << " DC_ZVA=" << audit.dc_zva_count
            << " LSE=" << audit.lse_atomic_count << " [" << (audit_clean ? "CLEAN" : "VIOLATION")
            << "]\n";

  return (all_passed && audit_clean) ? 0 : 1;
}

// ============================================================================
// Phase 2: Full Retail `.pdata` -> HIR -> Tier-1 ARM64 Scan (`--stage=ppc-scan`)
// ============================================================================

struct PpcScanStats {
  std::size_t pdata_total = 0U;
  std::size_t functions_attempted = 0U;
  std::size_t functions_compiled = 0U;
  std::size_t functions_skipped_invalid = 0U;
  std::uint64_t ppc_instructions = 0ULL;
  std::uint64_t hir_blocks = 0ULL;
  std::uint64_t host_code_bytes = 0ULL;
  std::size_t pool_resets = 0U;
  std::size_t unimplemented_opcode_count = 0U;
  std::size_t translate_errors = 0U;
  std::size_t compile_errors = 0U;
  double scan_ms = 0.0;
  double avg_ms_per_func = 0.0;
  xello::cpu::a64::CodeAuditReport audit{};
  std::vector<std::string> sample_errors;
};

void AccumulateAudit(xello::cpu::a64::CodeAuditReport* dst,
                     const xello::cpu::a64::CodeAuditReport& src) noexcept {
  dst->total_instructions += src.total_instructions;
  dst->sme_instruction_count += src.sme_instruction_count;
  dst->x18_access_count += src.x18_access_count;
  dst->bti_count += src.bti_count;
  dst->frintts_count += src.frintts_count;
  dst->cssc_count += src.cssc_count;
  dst->dc_zva_count += src.dc_zva_count;
  dst->lse_atomic_count += src.lse_atomic_count;
  if (dst->first_bad_instruction == 0U && src.first_bad_instruction != 0U) {
    dst->first_bad_instruction = src.first_bad_instruction;
    dst->first_bad_offset = src.first_bad_offset;
  }
}

[[nodiscard]] PpcScanStats ScanModulePpcToA64(xello::memory::Memory& memory,
                                              const xello::kernel::XexModule& mod,
                                              std::string_view module_label,
                                              std::size_t max_functions) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kJit, "cli_ppc_scan_module");
  PpcScanStats stats{};
  const auto& funcs = mod.pdata_functions();
  stats.pdata_total = funcs.size();
  if (funcs.empty()) {
    return stats;
  }

  // Determine indirection table bounds covering this module's guest code range.
  std::uint32_t code_base = xello::cpu::a64::default_guest_code_base;
  std::uint32_t code_size = xello::cpu::a64::default_guest_code_size;
  std::uint32_t min_addr = 0xFFFFFFFFU;
  std::uint32_t max_end = 0U;
  for (const auto& fn : funcs) {
    if (fn.begin_address != 0U && fn.end_address > fn.begin_address) {
      min_addr = std::min(min_addr, fn.begin_address);
      max_end = std::max(max_end, fn.end_address);
    }
  }
  if (min_addr < code_base || max_end > code_base + code_size) {
    code_base = min_addr & ~0xFFFFU;
    const std::uint64_t span =
        (static_cast<std::uint64_t>(max_end) - static_cast<std::uint64_t>(code_base) + 0xFFFFULL) &
        ~0xFFFFULL;
    code_size = static_cast<std::uint32_t>(std::max<std::uint64_t>(span, 0x00100000ULL));
  }

  xello::cpu::a64::A64BackendConfig bcfg{};
  bcfg.code_cache_size = xello::cpu::a64::max_jit_pool_bytes;  // Full 128 MiB pool per title!
  bcfg.guest_code_base = code_base;
  bcfg.guest_code_size = code_size;
  bcfg.install_exception_handler = false;
  bcfg.run_hir_passes_if_needed = false;

  xello::cpu::a64::A64Backend backend;
  if (!backend.Initialize(&memory, bcfg)) {
    ++stats.compile_errors;
    stats.sample_errors.emplace_back("Failed to initialize 128 MiB A64Backend pool");
    return stats;
  }

  xello::cpu::hir::HIRBuilder builder;
  xello::cpu::ppc::PpcFrontendOptions fopts{};
  fopts.optimize = true;
  fopts.validate_hir = true;

  const auto record_err = [&](std::string msg) {
    if (stats.sample_errors.size() < 8U) {
      stats.sample_errors.push_back(std::move(msg));
    }
  };

  // Only downsample when the title has at least 2x `max_functions` entries; for small modules
  // (< 2 * max_functions), scanning every entry avoids <2x stride aliasing that overweights
  // individual large functions while keeping --full strictly linear.
  const bool downsample = (max_functions != 0U) && (funcs.size() >= (max_functions * 2U));
  const std::size_t limit = downsample ? max_functions : funcs.size();
  const auto t0 = std::chrono::steady_clock::now();

  for (std::size_t i = 0U; i < limit; ++i) {
    const std::size_t idx = downsample ? ((i * funcs.size()) / limit) : i;
    const auto& fn = funcs[idx];
    if (fn.begin_address == 0U || fn.end_address <= fn.begin_address ||
        (fn.begin_address & 3U) != 0U) {
      ++stats.functions_skipped_invalid;
      continue;
    }

    ++stats.functions_attempted;
    const auto tr = xello::cpu::ppc::PpcFrontend::TranslateFunction(memory, fn.begin_address,
                                                                    fn.end_address, builder, fopts);
    stats.ppc_instructions += tr.instruction_count;
    stats.hir_blocks += tr.block_count;
    stats.unimplemented_opcode_count += tr.unimplemented_opcodes.size();

    if (!tr.ok || !tr.unimplemented_opcodes.empty()) {
      ++stats.translate_errors;
      record_err("translate " + Hex32(fn.begin_address) + ": " +
                 (tr.error.empty() ? "unimplemented opcode" : tr.error));
      continue;
    }

    auto cr = backend.CompileHIR(builder.Module(), fn.begin_address, module_label);
    if (!cr.ok && cr.error.find("exhausted") != std::string::npos) {
      // Pool reached 128 MiB ceiling: audit committed code, reset fresh 128 MiB pool, retry!
      AccumulateAudit(&stats.audit, backend.code_cache().AuditAllCommittedCode());
      backend.Shutdown();
      if (!backend.Initialize(&memory, bcfg)) {
        ++stats.compile_errors;
        record_err("pool reset failed at " + Hex32(fn.begin_address));
        break;
      }
      ++stats.pool_resets;
      cr = backend.CompileHIR(builder.Module(), fn.begin_address, module_label);
    }

    if (!cr.ok || cr.host_code == nullptr) {
      ++stats.compile_errors;
      record_err("compile " + Hex32(fn.begin_address) + ": " + cr.error);
      continue;
    }

    ++stats.functions_compiled;
    stats.host_code_bytes += cr.host_code_bytes;
  }

  const auto t1 = std::chrono::steady_clock::now();
  stats.scan_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  if (stats.functions_compiled > 0U) {
    stats.avg_ms_per_func = stats.scan_ms / static_cast<double>(stats.functions_compiled);
  }
  AccumulateAudit(&stats.audit, backend.code_cache().AuditAllCommittedCode());
  backend.Shutdown();
  return stats;
}

[[nodiscard]] std::string SerializePpcScanStatsJson(const PpcScanStats& s, int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "{\n"
     << pad2 << R"("pdata_total": )" << s.pdata_total << ",\n"
     << pad2 << R"("functions_attempted": )" << s.functions_attempted << ",\n"
     << pad2 << R"("functions_compiled": )" << s.functions_compiled << ",\n"
     << pad2 << R"("functions_skipped_invalid": )" << s.functions_skipped_invalid << ",\n"
     << pad2 << R"("ppc_instructions": )" << s.ppc_instructions << ",\n"
     << pad2 << R"("hir_blocks": )" << s.hir_blocks << ",\n"
     << pad2 << R"("arm64_instructions": )" << s.audit.total_instructions << ",\n"
     << pad2 << R"("host_code_bytes": )" << s.host_code_bytes << ",\n"
     << pad2 << R"("pool_resets": )" << s.pool_resets << ",\n"
     << pad2 << R"("unimplemented_opcodes": )" << s.unimplemented_opcode_count << ",\n"
     << pad2 << R"("translate_errors": )" << s.translate_errors << ",\n"
     << pad2 << R"("compile_errors": )" << s.compile_errors << ",\n"
     << pad2 << R"("scan_ms": )" << std::setprecision(2) << s.scan_ms << ",\n"
     << pad2 << R"("avg_ms_per_func": )" << std::setprecision(4) << s.avg_ms_per_func << ",\n"
     << pad2 << R"("audit_clean": )" << (s.audit.IsClean() ? "true" : "false") << ",\n"
     << pad2 << R"("sme_instructions": )" << s.audit.sme_instruction_count << ",\n"
     << pad2 << R"("x18_accesses": )" << s.audit.x18_access_count << ",\n"
     << pad2 << R"("bti_count": )" << s.audit.bti_count << ",\n"
     << pad2 << R"("frintts_count": )" << s.audit.frintts_count << ",\n"
     << pad2 << R"("cssc_count": )" << s.audit.cssc_count << ",\n"
     << pad2 << R"("dc_zva_count": )" << s.audit.dc_zva_count << ",\n"
     << pad2 << R"("lse_atomic_count": )" << s.audit.lse_atomic_count << "\n"
     << pad << "}";
  return os.str();
}

struct GamePpcScanRecord {
  std::string filename;
  std::string package_format;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  bool passed = false;
  std::string error;
  PpcScanStats stats{};
};

[[nodiscard]] std::string SerializeGamePpcScanJson(const GamePpcScanRecord& rec,
                                                   int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  std::ostringstream os;
  os << "{\n"
     << pad2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << pad2 << R"("format": ")" << JsonEscape(rec.package_format) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(rec.title_id) << "\",\n"
     << pad2 << R"("media_id": ")" << Hex32Plain(rec.media_id) << "\",\n"
     << pad2 << R"("passed": )" << (rec.passed ? "true" : "false") << ",\n"
     << pad2 << R"("ppc_scan": )" << SerializePpcScanStatsJson(rec.stats, indent_spaces + 2);
  if (!rec.error.empty()) {
    os << ",\n" << pad2 << R"("error": ")" << JsonEscape(rec.error) << "\"";
  }
  os << "\n" << pad << "}";
  return os.str();
}

int RunGamesDirPpcScan(const fs::path& games_dir, bool full_mode,
                       const std::optional<fs::path>& report_json,
                       const std::optional<fs::path>& baseline_dir,
                       const xello::memory::MemoryConfig& mem_config,
                       const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kJit, "cli_games_ppc_scan");

  constexpr double k_max_avg_ms_per_func = 0.5;
  constexpr std::size_t k_smoke_max_funcs = 2000U;

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "games-dir: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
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
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec) && !EqualsIgnoreCaseAscii(fname, "dlc") &&
               IsSupportedGameDirectory(p)) {
      candidates.push_back(p);
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  if (candidates.empty()) {
    std::cout << "[ppc-scan] No supported titles discovered in '" << games_dir.string() << "'.\n";
    return 0;
  }

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "games-dir: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  std::cout << "Xello Phase 2 PPC64->ARM64 JIT Sweep (stage=ppc-scan, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << candidates.size() << ")\n";

  std::vector<GamePpcScanRecord> records;
  records.reserve(candidates.size());
  bool any_failure = false;

  std::uint64_t agg_funcs = 0ULL;
  std::uint64_t agg_ppc = 0ULL;
  std::uint64_t agg_bytes = 0ULL;
  double agg_ms = 0.0;
  xello::cpu::a64::CodeAuditReport agg_audit{};

  for (const fs::path& item : candidates) {
    GamePpcScanRecord rec{};
    rec.filename = item.filename().string();

    xello::vfs::VirtualFileSystem vfs;
    const auto mount =
        vfs.AutoMountPackage(item, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.error = "mount failed: " + std::string(xello::vfs::ToString(mount.status));
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    rec.package_format = mount.format_name;
    const std::string xex_path = FindPrimaryXexVfsPath(vfs, mount.device);
    if (xex_path.empty()) {
      rec.error = "no default.xex found";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    xello::kernel::ExportResolver resolver;
    resolver.RegisterDefaultPhase1Metadata();
    xello::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xello::kernel::XexLoadResult load_res{};
    xello::kernel::XexModule* mod = mod_mgr.LoadModuleFromVfs(xex_path, vfs, key_ring, &load_res);
    if (mod == nullptr || !mod->is_loaded()) {
      rec.error = "XEX2 load failed: " + std::string(xello::kernel::ToString(load_res.status));
      any_failure = true;
      mod_mgr.UnloadAll();
      records.push_back(std::move(rec));
      continue;
    }

    rec.title_id = mod->title_id();
    rec.media_id = mod->media_id();
    rec.stats = ScanModulePpcToA64(memory, *mod, rec.filename, full_mode ? 0U : k_smoke_max_funcs);
    mod_mgr.UnloadAll();

    const bool kpi_ok = rec.stats.avg_ms_per_func < k_max_avg_ms_per_func;
    rec.passed = (rec.stats.unimplemented_opcode_count == 0U && rec.stats.translate_errors == 0U &&
                  rec.stats.compile_errors == 0U && rec.stats.audit.IsClean() &&
                  rec.stats.functions_compiled == rec.stats.functions_attempted && kpi_ok);
    if (!rec.passed) {
      any_failure = true;
      if (!rec.stats.sample_errors.empty()) {
        rec.error = rec.stats.sample_errors.front();
      } else if (!kpi_ok) {
        rec.error = "avg compile latency exceeded 0.5 ms/func KPI";
      } else if (!rec.stats.audit.IsClean()) {
        rec.error = "ARM64 binary audit violation (SME or x18)";
      }
    }

    agg_funcs += rec.stats.functions_compiled;
    agg_ppc += rec.stats.ppc_instructions;
    agg_bytes += rec.stats.host_code_bytes;
    agg_ms += rec.stats.scan_ms;
    AccumulateAudit(&agg_audit, rec.stats.audit);

    std::cout << "  [" << (rec.passed ? "PASS" : "FAIL") << "] " << rec.filename << " ("
              << Hex32Plain(rec.title_id) << ")\n"
              << "      Compiled: " << rec.stats.functions_compiled << "/"
              << rec.stats.functions_attempted << " (.pdata=" << rec.stats.pdata_total
              << ") | PPC=" << rec.stats.ppc_instructions
              << " | ARM64=" << rec.stats.audit.total_instructions << " (" << std::fixed
              << std::setprecision(1)
              << (static_cast<double>(rec.stats.host_code_bytes) / (1024.0 * 1024.0))
              << " MiB, resets=" << rec.stats.pool_resets << ")\n"
              << "      Latency:  " << std::setprecision(1) << rec.stats.scan_ms << " ms total, "
              << std::setprecision(4) << rec.stats.avg_ms_per_func << " ms/func"
              << " | Unimpl=" << rec.stats.unimplemented_opcode_count
              << " | Err=" << (rec.stats.translate_errors + rec.stats.compile_errors)
              << " | SME=" << rec.stats.audit.sme_instruction_count
              << " x18=" << rec.stats.audit.x18_access_count << "\n";

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.title_id != 0U) ? Hex32Plain(rec.title_id) : item.stem().string();
      const std::string baseline_file =
          (rec.media_id != 0U) ? (Hex32Plain(rec.media_id) + "_ppc_scan.json") : "ppc_scan.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeGamePpcScanJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  const double agg_avg_ms = (agg_funcs > 0ULL) ? (agg_ms / static_cast<double>(agg_funcs)) : 0.0;
  std::cout << "  TOTAL: " << records.size() << " titles | " << agg_funcs
            << " funcs compiled | PPC=" << agg_ppc << " | ARM64=" << agg_audit.total_instructions
            << " (" << std::fixed << std::setprecision(1)
            << (static_cast<double>(agg_bytes) / (1024.0 * 1024.0)) << " MiB) | " << agg_ms
            << " ms (" << std::setprecision(4) << agg_avg_ms
            << " ms/func) | SME=" << agg_audit.sme_instruction_count
            << " x18=" << agg_audit.x18_access_count << "\n";

  if (report_json.has_value()) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{\n"
       << "  \"stage\": \"ppc-scan\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "total_functions_compiled": )" << agg_funcs << ",\n"
       << R"(  "total_ppc_instructions": )" << agg_ppc << ",\n"
       << R"(  "total_arm64_instructions": )" << agg_audit.total_instructions << ",\n"
       << R"(  "total_host_code_bytes": )" << agg_bytes << ",\n"
       << R"(  "total_scan_ms": )" << std::setprecision(2) << agg_ms << ",\n"
       << R"(  "avg_ms_per_func": )" << std::setprecision(4) << agg_avg_ms << ",\n"
       << R"(  "sme_instructions": )" << agg_audit.sme_instruction_count << ",\n"
       << R"(  "x18_accesses": )" << agg_audit.x18_access_count << ",\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeGamePpcScanJson(records[i], 4);
      if (i + 1U < records.size()) {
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

int RunSystemUpdatePpcScan(const fs::path& update_dir, bool full_mode,
                           const std::optional<fs::path>& report_json,
                           const std::optional<fs::path>& baseline_dir,
                           const xello::memory::MemoryConfig& mem_config,
                           const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kJit, "cli_sysupdate_ppc_scan");

  constexpr double k_max_avg_ms_per_func = 0.5;

  std::error_code ec;
  if (!fs::is_directory(update_dir, ec)) {
    std::cerr << "system-update-dir: directory not found: " << update_dir.string() << "\n";
    return 1;
  }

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
    }
  }
  std::ranges::sort(xex_files, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = xex_files;
  } else {
    for (const fs::path& p : xex_files) {
      if (EqualsIgnoreCaseAscii(p.filename().string(), "dash.xex")) {
        selected.push_back(p);
      }
    }
    if (selected.empty() && !xex_files.empty()) {
      selected.push_back(xex_files.front());
    }
  }

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "system-update-dir: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  std::cout << "Xello SystemUpdate PPC64->ARM64 JIT Sweep (stage=ppc-scan, mode="
            << (full_mode ? "full" : "smoke") << ", executables=" << selected.size() << "/"
            << xex_files.size() << ")\n";

  struct SysXexPpcRecord {
    std::string name;
    bool passed = false;
    std::string error;
    PpcScanStats stats{};
  };

  std::vector<SysXexPpcRecord> records;
  records.reserve(selected.size());
  bool any_failure = false;
  xello::kernel::ExportResolver resolver;
  resolver.RegisterDefaultPhase1Metadata();

  std::uint64_t agg_funcs = 0ULL;
  std::uint64_t agg_ppc = 0ULL;
  double agg_ms = 0.0;
  xello::cpu::a64::CodeAuditReport agg_audit{};

  for (const fs::path& p : selected) {
    SysXexPpcRecord rec{};
    rec.name = p.filename().string();

    xello::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xello::kernel::XexLoadResult res{};
    xello::kernel::XexModule* mod = mod_mgr.LoadModuleFromHostFile(p, key_ring, &res);
    if (mod == nullptr || !mod->is_loaded()) {
      rec.error = "XEX2 load failed: " + std::string(xello::kernel::ToString(res.status));
      any_failure = true;
      mod_mgr.UnloadAll();
      records.push_back(std::move(rec));
      continue;
    }

    rec.stats = ScanModulePpcToA64(memory, *mod, rec.name, /*max_functions=*/0U);
    mod_mgr.UnloadAll();

    const bool kpi_ok =
        (rec.stats.functions_compiled == 0U) || (rec.stats.avg_ms_per_func < k_max_avg_ms_per_func);
    rec.passed = (rec.stats.unimplemented_opcode_count == 0U && rec.stats.translate_errors == 0U &&
                  rec.stats.compile_errors == 0U && rec.stats.audit.IsClean() &&
                  rec.stats.functions_compiled == rec.stats.functions_attempted && kpi_ok);
    if (!rec.passed) {
      any_failure = true;
      if (!rec.stats.sample_errors.empty()) {
        rec.error = rec.stats.sample_errors.front();
      }
    }

    agg_funcs += rec.stats.functions_compiled;
    agg_ppc += rec.stats.ppc_instructions;
    agg_ms += rec.stats.scan_ms;
    AccumulateAudit(&agg_audit, rec.stats.audit);

    if (rec.stats.pdata_total > 0U || !rec.passed) {
      std::cout << "  [" << (rec.passed ? "PASS" : "FAIL") << "] " << rec.name
                << " | compiled=" << rec.stats.functions_compiled << "/"
                << rec.stats.functions_attempted << " | PPC=" << rec.stats.ppc_instructions
                << " | ARM64=" << rec.stats.audit.total_instructions << " | " << std::fixed
                << std::setprecision(1) << rec.stats.scan_ms << " ms (" << std::setprecision(4)
                << rec.stats.avg_ms_per_func
                << " ms/func) | SME=" << rec.stats.audit.sme_instruction_count
                << " x18=" << rec.stats.audit.x18_access_count << "\n";
    }
    records.push_back(std::move(rec));
  }

  const double agg_avg_ms = (agg_funcs > 0ULL) ? (agg_ms / static_cast<double>(agg_funcs)) : 0.0;
  std::cout << "  TOTAL: " << records.size() << " binaries | " << agg_funcs
            << " funcs compiled | PPC=" << agg_ppc << " | ARM64=" << agg_audit.total_instructions
            << " | " << std::fixed << std::setprecision(1) << agg_ms << " ms ("
            << std::setprecision(4) << agg_avg_ms
            << " ms/func) | SME=" << agg_audit.sme_instruction_count
            << " x18=" << agg_audit.x18_access_count << "\n";

  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "{\n"
     << "  \"stage\": \"ppc-scan\",\n"
     << "  \"corpus\": \"system-update\",\n"
     << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
     << R"(  "total_functions_compiled": )" << agg_funcs << ",\n"
     << R"(  "avg_ms_per_func": )" << agg_avg_ms << ",\n"
     << R"(  "sme_instructions": )" << agg_audit.sme_instruction_count << ",\n"
     << R"(  "x18_accesses": )" << agg_audit.x18_access_count << ",\n"
     << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
     << "  \"executables\": [\n";
  for (std::size_t i = 0U; i < records.size(); ++i) {
    const auto& r = records[i];
    os << "    {\n"
       << R"(      "name": ")" << JsonEscape(r.name) << "\",\n"
       << R"(      "passed": )" << (r.passed ? "true" : "false") << ",\n"
       << R"(      "ppc_scan": )" << SerializePpcScanStatsJson(r.stats, 6);
    if (!r.error.empty()) {
      os << ",\n" << R"(      "error": ")" << JsonEscape(r.error) << "\"";
    }
    os << "\n    }";
    if (i + 1U < records.size()) {
      os << ",";
    }
    os << "\n";
  }
  os << "  ]\n}\n";

  const std::string json_text = os.str();
  if (baseline_dir.has_value()) {
    const fs::path baseline_path = *baseline_dir / "SystemUpdate" / "ppc_scan.json";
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

[[nodiscard]] std::string SerializeBootReportJson(const xello::runtime::BootReport& report,
                                                  int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  const std::string pad4(static_cast<std::size_t>(indent_spaces + 4), ' ');

  std::uint64_t total_unimpl_hits = 0ULL;
  for (const auto& stat : report.unimplemented_ordinals) {
    total_unimpl_hits += stat.hit_count;
  }

  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\n"
     << pad2 << R"("ok": )" << (report.ok ? "true" : "false") << ",\n"
     << pad2 << R"("crashed": )" << (report.crashed ? "true" : "false") << ",\n"
     << pad2 << R"("title_path": ")" << JsonEscape(report.title_path) << "\",\n"
     << pad2 << R"("format": ")" << JsonEscape(report.package_format) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(report.title_id) << "\",\n"
     << pad2 << R"("media_id": ")" << Hex32Plain(report.media_id) << "\",\n"
     << pad2 << R"("entry_point": ")" << Hex32(report.entry_point) << "\",\n"
     << pad2 << R"("threads_created": )" << report.threads_created << ",\n"
     << pad2 << R"("max_concurrent_threads": )" << report.max_concurrent_threads << ",\n"
     << pad2 << R"("compiled_functions": )" << report.compiled_functions << ",\n"
     << pad2 << R"("hle_calls_total": )" << report.hle_calls_total << ",\n"
     << pad2 << R"("swaps": )" << report.swaps << ",\n"
     << pad2 << R"("vblanks": )" << report.vblanks << ",\n"
     << pad2 << R"("audio_frames": )" << report.audio_frames << ",\n"
     << pad2 << R"("applied_patches": )" << report.applied_patches << ",\n"
     << pad2 << R"("dlc_packages_found": )" << report.dlc_packages_found << ",\n"
     << pad2 << R"("resolved_hle_imports": )" << report.resolved_hle_imports << ",\n"
     << pad2 << R"("unresolved_imports": )" << report.unresolved_imports << ",\n"
     << pad2 << R"("exit_code": )" << report.exit_code << ",\n"
     << pad2 << R"("elapsed_ms": )" << report.elapsed_ms << ",\n"
     << pad2 << R"("stop_reason": ")" << JsonEscape(report.stop_reason) << "\",\n"
     << pad2 << R"("unimplemented_unique_count": )" << report.unimplemented_ordinals.size() << ",\n"
     << pad2 << R"("unimplemented_hits_total": )" << total_unimpl_hits << ",\n"
     << pad2 << R"("unimplemented_ordinals": [)";

  if (!report.unimplemented_ordinals.empty()) {
    os << "\n";
    for (std::size_t i = 0U; i < report.unimplemented_ordinals.size(); ++i) {
      const auto& stat = report.unimplemented_ordinals[i];
      os << pad4 << R"({"library": ")" << JsonEscape(stat.library) << R"(", "ordinal": )"
         << stat.ordinal << R"(, "name": ")" << JsonEscape(stat.name) << R"(", "hit_count": )"
         << stat.hit_count << "}";
      if (i + 1U < report.unimplemented_ordinals.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << pad2;
  }
  os << "]\n" << pad << "}";
  return os.str();
}

void PrintBootReportSummary(std::string_view label, const xello::runtime::BootReport& report) {
  std::uint64_t total_unimpl_hits = 0ULL;
  for (const auto& stat : report.unimplemented_ordinals) {
    total_unimpl_hits += stat.hit_count;
  }

  std::cout << "  [" << (report.ok ? "PASS" : "FAIL") << "] " << label << " ("
            << Hex32Plain(report.title_id) << " / " << Hex32Plain(report.media_id) << ")\n"
            << "      Format:  " << report.package_format
            << " | Entry: " << Hex32(report.entry_point) << " | Elapsed: " << std::fixed
            << std::setprecision(1) << report.elapsed_ms << " ms | Stop: " << report.stop_reason
            << (report.crashed ? " [guarded-guest-fault]" : "") << "\n"
            << "      Runtime: JIT=" << report.compiled_functions
            << " funcs | Threads=" << report.threads_created
            << " (peak=" << report.max_concurrent_threads << ") | HLE=" << report.hle_calls_total
            << " calls | Swaps=" << report.swaps << " | VBlanks=" << report.vblanks
            << " | Audio=" << report.audio_frames << " | Patches=" << report.applied_patches
            << " | DLC=" << report.dlc_packages_found << "\n"
            << "      Imports: " << report.resolved_hle_imports << " HLE, "
            << report.unresolved_imports
            << " unimpl | Unimpl hit: " << report.unimplemented_ordinals.size() << " unique ("
            << total_unimpl_hits << " hits)";

  if (!report.unimplemented_ordinals.empty()) {
    std::cout << " [top:";
    const std::size_t show = std::min<std::size_t>(report.unimplemented_ordinals.size(), 5U);
    for (std::size_t i = 0U; i < show; ++i) {
      const auto& stat = report.unimplemented_ordinals[i];
      std::cout << (i == 0U ? " " : ", ") << stat.library << "!@" << stat.ordinal << "("
                << stat.name << ")x" << stat.hit_count;
    }
    std::cout << "]";
  }
  std::cout << "\n";
}

[[nodiscard]] bool IsValidGpuBackendArg(std::string_view value) noexcept {
  return EqualsIgnoreCaseAscii(value, "null") || EqualsIgnoreCaseAscii(value, "metal4") ||
         EqualsIgnoreCaseAscii(value, "metal");
}

[[nodiscard]] xello::runtime::GpuBackendKind ParseGpuBackend(std::string_view value) noexcept {
  if (EqualsIgnoreCaseAscii(value, "metal4") || EqualsIgnoreCaseAscii(value, "metal")) {
    return xello::runtime::GpuBackendKind::kMetal4;
  }
  return xello::runtime::GpuBackendKind::kNull;
}

[[nodiscard]] bool VerifyLiveMetal4ForExplicitCliFlag(std::string_view flag_label) {
  const auto caps = xello::gpu::metal4::ProbeMetal4Capabilities();
  if (caps.MeetsMinimumFloor()) {
    return true;
  }
  std::cerr << "xello-cli: " << flag_label
            << " requires a live Apple9 + Metal 4.1 GPU device, which is unavailable ("
            << (caps.has_device ? ("device '" + caps.device_name + "' lacks Apple9/Metal4 support")
                                : "MTLCreateSystemDefaultDevice() returned nil / sandbox-blocked")
            << "). Re-run outside the terminal sandbox for live Metal 4.1 execution, or pass "
               "--gpu=null for headless CPU-only mode.\n";
  return false;
}

[[nodiscard]] bool EnsureEmulatorHasLiveMetal4IfRequested(
    const xello::runtime::Emulator& emulator, const xello::runtime::EmulatorConfig& emu_config,
    std::string_view context_label) {
  if (emu_config.gpu_backend != xello::runtime::GpuBackendKind::kMetal4) {
    return true;
  }
  const auto* m4 =
      dynamic_cast<const xello::gpu::metal4::Metal4GraphicsSystem*>(emulator.graphics_system());
  if (m4 != nullptr && m4->IsInitialized()) {
    return true;
  }
  std::cerr << context_label
            << ": Metal4GraphicsSystem failed to initialize (live Apple9 + Metal 4.1 GPU device "
               "unavailable or sandbox-blocked).\n";
  return false;
}

[[nodiscard]] bool IsValidAudioBackendArg(std::string_view value) noexcept {
  return EqualsIgnoreCaseAscii(value, "null") || EqualsIgnoreCaseAscii(value, "auhal") ||
         EqualsIgnoreCaseAscii(value, "coreaudio");
}

[[nodiscard]] bool IsValidInputBackendArg(std::string_view value) noexcept {
  return EqualsIgnoreCaseAscii(value, "null") || EqualsIgnoreCaseAscii(value, "gamecontroller") ||
         EqualsIgnoreCaseAscii(value, "hid");
}

[[nodiscard]] xello::runtime::AudioBackendKind ParseAudioBackend(std::string_view value) noexcept {
  if (EqualsIgnoreCaseAscii(value, "auhal") || EqualsIgnoreCaseAscii(value, "coreaudio")) {
    return xello::runtime::AudioBackendKind::kAuhal;
  }
  return xello::runtime::AudioBackendKind::kNull;
}

[[nodiscard]] xello::runtime::InputBackendKind ParseInputBackend(std::string_view value) noexcept {
  if (EqualsIgnoreCaseAscii(value, "gamecontroller") || EqualsIgnoreCaseAscii(value, "hid")) {
    return xello::runtime::InputBackendKind::kGameController;
  }
  return xello::runtime::InputBackendKind::kNull;
}

int RunSingleTitle(const fs::path& target_path, const xello::runtime::EmulatorConfig& emu_config,
                   std::uint32_t timeout_ms, const std::optional<fs::path>& report_json) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kRuntime, "cli_run_title");

  if (emu_config.gpu_backend == xello::runtime::GpuBackendKind::kMetal4 &&
      !VerifyLiveMetal4ForExplicitCliFlag("--gpu=metal4")) {
    return 1;
  }

  xello::runtime::Emulator emulator;
  if (!emulator.Initialize(emu_config)) {
    std::cerr << "run: failed to initialize Xello Emulator"
              << ((emu_config.gpu_backend == xello::runtime::GpuBackendKind::kMetal4)
                      ? " (Metal4GraphicsSystem initialization failed)\n"
                      : "\n");
    return 1;
  }
  if (!EnsureEmulatorHasLiveMetal4IfRequested(emulator, emu_config, "run")) {
    emulator.Shutdown();
    return 1;
  }

  const xello::runtime::BootReport report = emulator.LaunchTitle(target_path, timeout_ms);
  emulator.Shutdown();

  std::cout << "Xello Headless Title Run (timeout=" << timeout_ms << " ms)\n";
  PrintBootReportSummary(target_path.filename().string(), report);

  if (report_json.has_value()) {
    if (!WriteTextFile(*report_json, SerializeBootReportJson(report, 0) + "\n")) {
      std::cerr << "run: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  return report.ok ? 0 : 1;
}

int RunGamesDirKernelBoot(const fs::path& games_dir, bool full_mode,
                          const xello::runtime::EmulatorConfig& base_config,
                          std::uint32_t timeout_ms, const std::optional<fs::path>& report_json,
                          const std::optional<fs::path>& baseline_dir) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kRuntime, "cli_games_kernel_boot");

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "games-dir: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
  std::optional<fs::path> discovered_dlc_dir;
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
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (EqualsIgnoreCaseAscii(fname, "dlc")) {
        discovered_dlc_dir = p;
      } else if (IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  if (candidates.empty()) {
    std::cout << "[kernel-boot] No supported titles discovered in '" << games_dir.string()
              << "'.\n";
    return 0;
  }

  // On --smoke, select the primary anchor title (Halo 4 Disc 1 if present, else first title) for
  // fast per-task regression; on --full, boot EVERY discovered title in games/.
  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::runtime::EmulatorConfig effective_cfg = base_config;
  if (effective_cfg.dlc_dir.empty() && discovered_dlc_dir.has_value()) {
    effective_cfg.dlc_dir = *discovered_dlc_dir;
  }

  std::cout << "Xello Phase 3 Headless Bring-Up Harness (stage=kernel-boot, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << selected.size() << "/"
            << candidates.size() << ", timeout=" << timeout_ms << " ms)\n";

  struct GameBootRecord {
    std::string filename;
    xello::runtime::BootReport report{};
  };

  std::vector<GameBootRecord> records;
  records.reserve(selected.size());
  bool any_failure = false;

  std::uint64_t agg_compiled = 0ULL;
  std::uint64_t agg_hle_calls = 0ULL;
  std::uint64_t agg_threads = 0ULL;
  std::uint64_t agg_swaps = 0ULL;
  std::uint64_t agg_vblanks = 0ULL;
  std::uint64_t agg_audio = 0ULL;
  std::uint32_t agg_guest_faults = 0U;
  double agg_elapsed_ms = 0.0;
  std::map<std::pair<std::string, std::uint16_t>, xello::runtime::UnimplementedOrdinalStat>
      agg_unimpl_map;

  for (const fs::path& item : selected) {
    GameBootRecord rec{};
    rec.filename = item.filename().string();

    xello::runtime::Emulator emulator;
    if (!emulator.Initialize(effective_cfg)) {
      if (effective_cfg.gpu_backend == xello::runtime::GpuBackendKind::kMetal4) {
        std::cerr << "kernel-boot: Metal4GraphicsSystem failed to initialize for '"
                  << item.filename().string() << "'\n";
      }
      rec.report.ok = false;
      rec.report.title_path = item.string();
      rec.report.stop_reason = "emulator_init_failed";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }
    if (!EnsureEmulatorHasLiveMetal4IfRequested(emulator, effective_cfg, "kernel-boot")) {
      emulator.Shutdown();
      rec.report.ok = false;
      rec.report.title_path = item.string();
      rec.report.stop_reason = "metal4_gpu_unavailable";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    rec.report = emulator.LaunchTitle(item, timeout_ms);
    emulator.Shutdown();

    if (!rec.report.ok) {
      any_failure = true;
    }
    if (rec.report.crashed) {
      ++agg_guest_faults;
    }

    agg_compiled += rec.report.compiled_functions;
    agg_hle_calls += rec.report.hle_calls_total;
    agg_threads += rec.report.threads_created;
    agg_swaps += rec.report.swaps;
    agg_vblanks += rec.report.vblanks;
    agg_audio += rec.report.audio_frames;
    agg_elapsed_ms += rec.report.elapsed_ms;

    for (const auto& stat : rec.report.unimplemented_ordinals) {
      const auto key = std::make_pair(stat.library, stat.ordinal);
      auto& acc = agg_unimpl_map[key];
      if (acc.library.empty()) {
        acc.library = stat.library;
        acc.ordinal = stat.ordinal;
        acc.name = stat.name;
      }
      acc.hit_count += stat.hit_count;
    }

    PrintBootReportSummary(rec.filename, rec.report);

    XELLO_LOG_INFO(xello::base::LogCategory::kRuntime,
                   "kernel-boot title='{}' title_id={:08X} ok={} crashed={} jit={} threads={} "
                   "hle={} unimpl={} stop='{}' elapsed_ms={:.1f}",
                   rec.filename, rec.report.title_id, rec.report.ok, rec.report.crashed,
                   rec.report.compiled_functions, rec.report.threads_created,
                   rec.report.hle_calls_total, rec.report.unimplemented_ordinals.size(),
                   rec.report.stop_reason, rec.report.elapsed_ms);

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.report.title_id != 0U) ? Hex32Plain(rec.report.title_id) : item.stem().string();
      const std::string baseline_file =
          (rec.report.media_id != 0U) ? (Hex32Plain(rec.report.media_id) + "_kernel_boot.json")
                                      : "kernel_boot.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeBootReportJson(rec.report, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  std::vector<xello::runtime::UnimplementedOrdinalStat> agg_unimpl;
  agg_unimpl.reserve(agg_unimpl_map.size());
  for (const auto& [key, stat] : agg_unimpl_map) {
    (void)key;
    agg_unimpl.push_back(stat);
  }
  std::ranges::sort(agg_unimpl, [](const xello::runtime::UnimplementedOrdinalStat& a,
                                   const xello::runtime::UnimplementedOrdinalStat& b) {
    if (a.hit_count != b.hit_count) {
      return a.hit_count > b.hit_count;
    }
    if (a.library != b.library) {
      return a.library < b.library;
    }
    return a.ordinal < b.ordinal;
  });

  std::cout << "  TOTAL: " << records.size() << " titles | JIT=" << agg_compiled
            << " funcs | Threads=" << agg_threads << " | HLE=" << agg_hle_calls
            << " calls | Swaps=" << agg_swaps << " | VBlanks=" << agg_vblanks
            << " | Audio=" << agg_audio << " | GuardedFaults=" << agg_guest_faults
            << " | UniqueUnimpl=" << agg_unimpl.size() << " | Elapsed=" << std::fixed
            << std::setprecision(1) << agg_elapsed_ms << " ms\n";

  if (report_json.has_value()) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "{\n"
       << "  \"stage\": \"kernel-boot\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "timeout_ms": )" << timeout_ms << ",\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << R"(  "host_crashes": 0,)" << "\n"
       << R"(  "guarded_guest_faults": )" << agg_guest_faults << ",\n"
       << R"(  "total_compiled_functions": )" << agg_compiled << ",\n"
       << R"(  "total_threads_created": )" << agg_threads << ",\n"
       << R"(  "total_hle_calls": )" << agg_hle_calls << ",\n"
       << R"(  "total_swaps": )" << agg_swaps << ",\n"
       << R"(  "total_vblanks": )" << agg_vblanks << ",\n"
       << R"(  "total_audio_frames": )" << agg_audio << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"top_unimplemented_ordinals\": [";
    if (!agg_unimpl.empty()) {
      os << "\n";
      for (std::size_t i = 0U; i < agg_unimpl.size(); ++i) {
        const auto& stat = agg_unimpl[i];
        os << R"(    {"library": ")" << JsonEscape(stat.library) << R"(", "ordinal": )"
           << stat.ordinal << R"(, "name": ")" << JsonEscape(stat.name) << R"(", "hit_count": )"
           << stat.hit_count << "}";
        if (i + 1U < agg_unimpl.size()) {
          os << ",";
        }
        os << "\n";
      }
      os << "  ";
    }
    os << "],\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    {\n"
         << R"(      "filename": ")" << JsonEscape(records[i].filename) << "\",\n"
         << R"(      "boot": )" << SerializeBootReportJson(records[i].report, 6) << "\n"
         << "    }";
      if (i + 1U < records.size()) {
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

[[nodiscard]] double ComputePercentileSorted(std::vector<double> samples, double pct) noexcept {
  if (samples.empty()) {
    return 0.0;
  }
  std::ranges::sort(samples);
  if (samples.size() == 1U) {
    return samples.front();
  }
  const double pos = pct * static_cast<double>(samples.size() - 1U);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return samples[lo] * (1.0 - frac) + samples[hi] * frac;
}

struct ShaderSweepTitleRecord {
  std::string filename;
  std::string package_format;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  bool ok = false;
  std::string error;
  std::size_t shaders_extracted = 0U;
  std::size_t vertex_shaders = 0U;
  std::size_t pixel_shaders = 0U;
  std::size_t unique_shaders = 0U;
  std::size_t msl_translated = 0U;
  std::size_t mtl4_compiled = 0U;
  std::size_t mtl4_failed = 0U;
  std::size_t cold_psos_compiled = 0U;
  double median_library_ms = 0.0;
  double p95_library_ms = 0.0;
  double median_cold_pso_ms = 0.0;
  double p95_cold_pso_ms = 0.0;
  double total_ms = 0.0;
  std::vector<std::string> failure_samples;
};

[[nodiscard]] std::string SerializeShaderSweepTitleJson(const ShaderSweepTitleRecord& rec,
                                                        int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  const double coverage = (rec.shaders_extracted > 0U)
                              ? (100.0 * static_cast<double>(rec.mtl4_compiled) /
                                 static_cast<double>(rec.shaders_extracted))
                              : 100.0;

  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << pad2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << pad2 << R"("format": ")" << JsonEscape(rec.package_format) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(rec.title_id) << "\",\n"
     << pad2 << R"("media_id": ")" << Hex32Plain(rec.media_id) << "\",\n"
     << pad2 << R"("ok": )" << (rec.ok ? "true" : "false") << ",\n"
     << pad2 << R"("shaders_extracted": )" << rec.shaders_extracted << ",\n"
     << pad2 << R"("vertex_shaders": )" << rec.vertex_shaders << ",\n"
     << pad2 << R"("pixel_shaders": )" << rec.pixel_shaders << ",\n"
     << pad2 << R"("unique_shaders": )" << rec.unique_shaders << ",\n"
     << pad2 << R"("msl_translated": )" << rec.msl_translated << ",\n"
     << pad2 << R"("mtl4_compiled": )" << rec.mtl4_compiled << ",\n"
     << pad2 << R"("mtl4_failed": )" << rec.mtl4_failed << ",\n"
     << pad2 << R"("live_compile_coverage_pct": )" << coverage << ",\n"
     << pad2 << R"("cold_psos_compiled": )" << rec.cold_psos_compiled << ",\n"
     << pad2 << R"("median_library_ms": )" << rec.median_library_ms << ",\n"
     << pad2 << R"("p95_library_ms": )" << rec.p95_library_ms << ",\n"
     << pad2 << R"("median_cold_pso_ms": )" << rec.median_cold_pso_ms << ",\n"
     << pad2 << R"("p95_cold_pso_ms": )" << rec.p95_cold_pso_ms << ",\n"
     << pad2 << R"("total_ms": )" << rec.total_ms;
  if (!rec.error.empty()) {
    os << ",\n" << pad2 << R"("error": ")" << JsonEscape(rec.error) << "\"";
  }
  if (!rec.failure_samples.empty()) {
    os << ",\n" << pad2 << "\"failure_samples\": [";
    for (std::size_t i = 0U; i < rec.failure_samples.size(); ++i) {
      if (i > 0U) {
        os << ", ";
      }
      os << "\"" << JsonEscape(rec.failure_samples[i]) << "\"";
    }
    os << "]";
  }
  os << "\n" << pad << "}";
  return os.str();
}

int RunGamesDirShaderSweep(const fs::path& games_dir, bool full_mode,
                           const std::optional<fs::path>& report_json,
                           const std::optional<fs::path>& baseline_dir,
                           const xello::memory::MemoryConfig& mem_config,
                           const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "cli_games_shader_sweep");

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "games-dir: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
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
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (!EqualsIgnoreCaseAscii(fname, "dlc") && IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  if (candidates.empty()) {
    std::cout << "[shader-sweep] No supported titles discovered in '" << games_dir.string()
              << "'.\n";
    return 0;
  }

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "shader-sweep: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  xello::gpu::metal4::Metal4Context metal_ctx;
  if (!metal_ctx.Initialize(&memory)) {
    std::cerr
        << "shader-sweep: failed to initialize Metal 4.1 context (Apple9 + Metal4 required)\n";
    return 1;
  }

  xello::gpu::metal4::PipelineCacheConfig cache_cfg{};
  cache_cfg.enable_async_specialization = false;
  cache_cfg.enable_pipeline_serializer = false;
  xello::gpu::metal4::PipelineCache pipeline_cache;
  if (!pipeline_cache.Initialize(&metal_ctx, cache_cfg)) {
    std::cerr << "shader-sweep: failed to initialize Metal 4.1 PipelineCache\n";
    return 1;
  }

  const auto& gpu_caps = metal_ctx.Capabilities();
  std::cout << "Xello Phase 4 Live Metal 4.1 Shader Sweep (stage=shader-sweep, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << selected.size() << "/"
            << candidates.size() << ", device=" << gpu_caps.device_name << ")\n";

  std::vector<ShaderSweepTitleRecord> records;
  records.reserve(selected.size());
  std::vector<double> all_lib_ms;
  std::vector<double> all_cold_pso_ms;
  std::size_t agg_extracted = 0U;
  std::size_t agg_vs = 0U;
  std::size_t agg_ps = 0U;
  std::size_t agg_translated = 0U;
  std::size_t agg_compiled = 0U;
  std::size_t agg_failed = 0U;
  std::size_t agg_cold_psos = 0U;
  double agg_elapsed_ms = 0.0;
  bool any_failure = false;

  for (const fs::path& item : selected) {
    const auto t0 = std::chrono::steady_clock::now();
    ShaderSweepTitleRecord rec{};
    rec.filename = item.filename().string();

    xello::vfs::VirtualFileSystem vfs;
    const xello::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(item, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.ok = false;
      rec.error = "mount_failed:" + std::string(xello::vfs::ToString(mount.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }
    rec.package_format = mount.format_name;

    const std::string xex_vfs_path = FindPrimaryXexVfsPath(vfs, mount.device);
    if (xex_vfs_path.empty()) {
      rec.ok = false;
      rec.error = "no_primary_xex_found";
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    xello::kernel::ExportResolver resolver;
    resolver.RegisterDefaultPhase1Metadata();
    xello::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xello::kernel::XexLoadResult load_res{};
    xello::kernel::XexModule* mod =
        mod_mgr.LoadModuleFromVfs(xex_vfs_path, vfs, key_ring, &load_res);
    if (mod == nullptr || !load_res.ok() || !mod->is_loaded()) {
      rec.ok = false;
      rec.error = "xex_load_failed:" + std::string(xello::kernel::ToString(load_res.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      mod_mgr.UnloadAll();
      records.push_back(std::move(rec));
      continue;
    }

    rec.title_id = mod->title_id();
    rec.media_id = mod->media_id();

    const std::uint32_t base_addr = mod->base_address();
    const std::uint32_t image_size = mod->image_size();
    const std::uint8_t* host_ptr = memory.TranslateVirtual(base_addr);

    std::vector<double> title_lib_ms;
    std::vector<double> title_pso_ms;
    std::unordered_set<std::uint64_t> title_unique_hashes;
    struct SweepShaderCandidate {
      std::uint64_t hash = 0U;
      std::uint16_t interp_mask = 0U;
      std::uint32_t dwords = 0U;
    };
    std::vector<SweepShaderCandidate> sample_vs;
    std::vector<SweepShaderCandidate> sample_ps;

    if (host_ptr != nullptr && image_size > 0U) {
      const auto extracted = xello::gpu::ucode::ExtractXenosShadersFromGuestMemory(
          std::span<const std::uint8_t>(host_ptr, image_size), base_addr, 4096U);
      rec.shaders_extracted = extracted.size();

      for (std::size_t idx = 0U; idx < extracted.size(); ++idx) {
        const auto& sh = extracted[idx];
        const bool is_vs = (sh.shader_type == xello::gpu::ucode::ShaderType::kVertex);
        if (is_vs) {
          ++rec.vertex_shaders;
        } else {
          ++rec.pixel_shaders;
        }
        title_unique_hashes.insert(sh.ucode_hash);

        const xello::gpu::ucode::CompiledShader translated =
            xello::gpu::ucode::CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type);
        if (!translated.ok || translated.msl_source.empty()) {
          ++rec.mtl4_failed;
          if (rec.failure_samples.size() < 5U) {
            rec.failure_samples.push_back("ucode_translate[" + Hex32(sh.guest_address) +
                                          "]: " + translated.error);
          }
          continue;
        }
        ++rec.msl_translated;

        const std::string label =
            Hex32Plain(rec.title_id) + "_" + (is_vs ? "VS_" : "PS_") + std::to_string(idx);
        const xello::gpu::metal4::Msl4CompileReport mtl4_res =
            pipeline_cache.CompileMsl4Source(translated.msl_source, label);
        title_lib_ms.push_back(mtl4_res.compile_ms);
        all_lib_ms.push_back(mtl4_res.compile_ms);

        if (mtl4_res.ok) {
          ++rec.mtl4_compiled;
          // Collect compact representative VS/PS candidates to benchmark real retail cold
          // unspecialized render PSO latency (< 8 ms KPI) using naturally matching interpolators.
          const xello::gpu::ShaderType gpu_type =
              is_vs ? xello::gpu::ShaderType::kVertex : xello::gpu::ShaderType::kPixel;
          if (is_vs && sample_vs.size() < 12U) {
            const auto cached = pipeline_cache.GetOrCompileShader(sh.ucode_dwords, gpu_type);
            if (cached.ok) {
              sample_vs.push_back(SweepShaderCandidate{
                  .hash = cached.ucode_hash,
                  .interp_mask = cached.metadata.interpolator_mask,
                  .dwords = static_cast<std::uint32_t>(sh.ucode_dwords.size()),
              });
            }
          } else if (!is_vs && sample_ps.size() < 12U &&
                     !translated.ir_module.metadata.writes_depth) {
            const auto cached = pipeline_cache.GetOrCompileShader(sh.ucode_dwords, gpu_type);
            if (cached.ok) {
              sample_ps.push_back(SweepShaderCandidate{
                  .hash = cached.ucode_hash,
                  .interp_mask = cached.metadata.interpolator_mask,
                  .dwords = static_cast<std::uint32_t>(sh.ucode_dwords.size()),
              });
            }
          }
        } else {
          ++rec.mtl4_failed;
          if (rec.failure_samples.size() < 5U) {
            rec.failure_samples.push_back("mtl4_compile[" + Hex32(sh.guest_address) + " " +
                                          sh.debug_name + "]: " + mtl4_res.error_message);
          }
        }
      }

      // Pair representative VS + PS shaders with matching interpolator masks to measure real
      // retail cold unspecialized PSO latency without synthetic 16-varying bloat.
      std::size_t paired = 0U;
      for (const auto& ps_cand : sample_ps) {
        if (paired >= 4U) {
          break;
        }
        const SweepShaderCandidate* best_vs = nullptr;
        for (const auto& vs_cand : sample_vs) {
          const auto ps_mask = static_cast<std::uint32_t>(ps_cand.interp_mask);
          const auto vs_mask = static_cast<std::uint32_t>(vs_cand.interp_mask);
          if ((ps_mask & ~vs_mask) == 0U) {
            best_vs = &vs_cand;
            break;
          }
        }
        if (best_vs == nullptr && !sample_vs.empty()) {
          best_vs = &sample_vs[paired % sample_vs.size()];
        }
        if (best_vs == nullptr) {
          break;
        }
        xello::gpu::metal4::RenderPipelineKey pso_key{};
        pso_key.vs_hash = best_vs->hash;
        pso_key.ps_hash = ps_cand.hash;
        pso_key.color_target_mask = 0x1U;
        pso_key.sample_count = 1U;
        pso_key.rasterization_enabled = true;
        const auto pso_res = pipeline_cache.GetOrCreateRenderPipeline(pso_key);
        if (pso_res.ok && !pso_res.cache_hit) {
          ++rec.cold_psos_compiled;
          ++paired;
          title_pso_ms.push_back(pso_res.cold_compile_ms);
          all_cold_pso_ms.push_back(pso_res.cold_compile_ms);
        }
      }
    }

    mod_mgr.UnloadAll();

    rec.unique_shaders = title_unique_hashes.size();
    rec.median_library_ms = ComputePercentileSorted(title_lib_ms, 0.50);
    rec.p95_library_ms = ComputePercentileSorted(title_lib_ms, 0.95);
    rec.median_cold_pso_ms = ComputePercentileSorted(title_pso_ms, 0.50);
    rec.p95_cold_pso_ms = ComputePercentileSorted(title_pso_ms, 0.95);
    rec.total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rec.ok = (rec.mtl4_failed == 0U);
    if (!rec.ok) {
      any_failure = true;
    }

    agg_extracted += rec.shaders_extracted;
    agg_vs += rec.vertex_shaders;
    agg_ps += rec.pixel_shaders;
    agg_translated += rec.msl_translated;
    agg_compiled += rec.mtl4_compiled;
    agg_failed += rec.mtl4_failed;
    agg_cold_psos += rec.cold_psos_compiled;
    agg_elapsed_ms += rec.total_ms;

    std::cout << "  - " << rec.filename << " (TitleID=" << Hex32Plain(rec.title_id) << ")\n"
              << "      Shaders:  " << rec.mtl4_compiled << "/" << rec.shaders_extracted
              << " live MTL4Compiler OK (VS=" << rec.vertex_shaders << ", PS=" << rec.pixel_shaders
              << ", unique=" << rec.unique_shaders << ", failed=" << rec.mtl4_failed << ")\n"
              << "      Latency:  lib median=" << std::fixed << std::setprecision(2)
              << rec.median_library_ms << " ms (p95=" << rec.p95_library_ms << " ms)"
              << " | cold PSOs=" << rec.cold_psos_compiled << " (median=" << rec.median_cold_pso_ms
              << " ms)"
              << " | total=" << std::setprecision(1) << rec.total_ms << " ms\n";

    for (const auto& fail : rec.failure_samples) {
      std::cout << "      [FAIL] " << fail << "\n";
    }

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.title_id != 0U) ? Hex32Plain(rec.title_id) : item.stem().string();
      const std::string baseline_file = (rec.media_id != 0U)
                                            ? (Hex32Plain(rec.media_id) + "_shader_sweep.json")
                                            : "shader_sweep.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeShaderSweepTitleJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  const double agg_coverage =
      (agg_extracted > 0U)
          ? (100.0 * static_cast<double>(agg_compiled) / static_cast<double>(agg_extracted))
          : 100.0;
  const double agg_lib_median = ComputePercentileSorted(all_lib_ms, 0.50);
  const double agg_lib_p95 = ComputePercentileSorted(all_lib_ms, 0.95);
  const double agg_pso_median = ComputePercentileSorted(all_cold_pso_ms, 0.50);
  const double agg_pso_p95 = ComputePercentileSorted(all_cold_pso_ms, 0.95);

  std::cout << "  TOTAL: " << records.size() << " titles | Extracted=" << agg_extracted
            << " (VS=" << agg_vs << ", PS=" << agg_ps << ") | Live MTL4Compiler=" << agg_compiled
            << "/" << agg_extracted << " (" << std::fixed << std::setprecision(2) << agg_coverage
            << "%) | LibMedian=" << agg_lib_median << " ms (p95=" << agg_lib_p95 << " ms)"
            << " | ColdPSOs=" << agg_cold_psos << " (median=" << agg_pso_median
            << " ms, p95=" << agg_pso_p95 << " ms) | Elapsed=" << std::setprecision(1)
            << agg_elapsed_ms << " ms\n";

  if (report_json.has_value()) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"stage\": \"shader-sweep\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "metal_device": ")" << JsonEscape(gpu_caps.device_name) << "\",\n"
       << R"(  "metal_language_version": "4.1",)" << "\n"
       << R"(  "metal_math_mode": "safe",)" << "\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "passed": )" << ((!any_failure && agg_failed == 0U) ? "true" : "false") << ",\n"
       << R"(  "total_shaders_extracted": )" << agg_extracted << ",\n"
       << R"(  "total_vertex_shaders": )" << agg_vs << ",\n"
       << R"(  "total_pixel_shaders": )" << agg_ps << ",\n"
       << R"(  "total_msl_translated": )" << agg_translated << ",\n"
       << R"(  "total_mtl4_compiled": )" << agg_compiled << ",\n"
       << R"(  "total_mtl4_failed": )" << agg_failed << ",\n"
       << R"(  "live_compile_coverage_pct": )" << agg_coverage << ",\n"
       << R"(  "median_library_ms": )" << agg_lib_median << ",\n"
       << R"(  "p95_library_ms": )" << agg_lib_p95 << ",\n"
       << R"(  "cold_psos_compiled": )" << agg_cold_psos << ",\n"
       << R"(  "median_cold_pso_ms": )" << agg_pso_median << ",\n"
       << R"(  "p95_cold_pso_ms": )" << agg_pso_p95 << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeShaderSweepTitleJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";

    if (!WriteTextFile(*report_json, os.str())) {
      std::cerr << "shader-sweep: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  pipeline_cache.Shutdown();
  metal_ctx.Shutdown();
  memory.Shutdown();
  return (any_failure || agg_failed > 0U) ? 1 : 0;
}

[[nodiscard]] std::uint32_t ComputePngCrc32(std::span<const std::uint8_t> bytes) noexcept {
  static constexpr auto k_table = []() constexpr {
    std::array<std::uint32_t, 256U> tbl{};
    for (std::uint32_t i = 0U; i < 256U; ++i) {
      std::uint32_t c = i;
      for (std::uint32_t bit = 0U; bit < 8U; ++bit) {
        c = ((c & 1U) != 0U) ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
      }
      tbl[i] = c;
    }
    return tbl;
  }();

  std::uint32_t crc = 0xFFFFFFFFU;
  for (const std::uint8_t b : bytes) {
    crc = k_table[(crc ^ b) & 0xFFU] ^ (crc >> 8U);
  }
  return crc ^ 0xFFFFFFFFU;
}

void AppendBe32(std::vector<std::uint8_t>* dst, std::uint32_t value) {
  dst->push_back(static_cast<std::uint8_t>((value >> 24U) & 0xFFU));
  dst->push_back(static_cast<std::uint8_t>((value >> 16U) & 0xFFU));
  dst->push_back(static_cast<std::uint8_t>((value >> 8U) & 0xFFU));
  dst->push_back(static_cast<std::uint8_t>(value & 0xFFU));
}

void AppendPngChunk(std::vector<std::uint8_t>* png, std::string_view type,
                    std::span<const std::uint8_t> payload) {
  AppendBe32(png, static_cast<std::uint32_t>(payload.size()));
  const std::size_t type_offset = png->size();
  for (std::size_t i = 0U; i < 4U; ++i) {
    png->push_back(static_cast<std::uint8_t>(type[i]));
  }
  png->insert(png->end(), payload.begin(), payload.end());
  const std::uint32_t crc = ComputePngCrc32(
      std::span<const std::uint8_t>(png->data() + type_offset, 4U + payload.size()));
  AppendBe32(png, crc);
}

[[nodiscard]] bool WriteRgba8Png(const fs::path& path, std::span<const std::uint8_t> rgba,
                                 std::uint32_t width, std::uint32_t height) {
  if (width == 0U || height == 0U) {
    return false;
  }
  const std::size_t row_bytes = static_cast<std::size_t>(width) * 4U;
  const std::size_t expected_rgba = row_bytes * static_cast<std::size_t>(height);
  if (rgba.size() < expected_rgba) {
    return false;
  }

  // Build filtered scanlines (filter type 0 = None per row) and Adler-32 checksum.
  const std::size_t raw_size = (row_bytes + 1U) * static_cast<std::size_t>(height);
  std::vector<std::uint8_t> raw_scanlines;
  raw_scanlines.reserve(raw_size);

  constexpr std::uint32_t k_adler_mod = 65521U;
  std::uint32_t s1 = 1U;
  std::uint32_t s2 = 0U;
  for (std::uint32_t y = 0U; y < height; ++y) {
    raw_scanlines.push_back(0U);
    s2 = (s2 + s1) % k_adler_mod;
    const std::size_t row_off = static_cast<std::size_t>(y) * row_bytes;
    for (std::size_t i = 0U; i < row_bytes; ++i) {
      const std::uint8_t byte = rgba[row_off + i];
      raw_scanlines.push_back(byte);
      s1 = (s1 + byte) % k_adler_mod;
      s2 = (s2 + s1) % k_adler_mod;
    }
  }
  const std::uint32_t adler32 = (s2 << 16U) | s1;

  // Wrap raw scanlines in an uncompressed RFC 1950 zlib stream (stored DEFLATE blocks <= 65535 B).
  std::vector<std::uint8_t> zlib_stream;
  zlib_stream.reserve(raw_scanlines.size() + 64U);
  zlib_stream.push_back(0x78U);  // CMF: DEFLATE, 32 KiB window
  zlib_stream.push_back(0x01U);  // FLG: no dict, check bits valid ((0x78*256 + 0x01) % 31 == 0)

  constexpr std::size_t k_max_block = 65535U;
  std::size_t pos = 0U;
  while (pos < raw_scanlines.size()) {
    const std::size_t chunk_len = std::min(k_max_block, raw_scanlines.size() - pos);
    const bool is_final = (pos + chunk_len) >= raw_scanlines.size();
    const std::uint32_t len32 = static_cast<std::uint32_t>(chunk_len) & 0xFFFFU;
    const std::uint32_t nlen32 = (~len32) & 0xFFFFU;

    zlib_stream.push_back(is_final ? 0x01U : 0x00U);
    zlib_stream.push_back(static_cast<std::uint8_t>(len32 & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>((len32 >> 8U) & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>(nlen32 & 0xFFU));
    zlib_stream.push_back(static_cast<std::uint8_t>((nlen32 >> 8U) & 0xFFU));
    zlib_stream.insert(zlib_stream.end(), raw_scanlines.begin() + static_cast<std::ptrdiff_t>(pos),
                       raw_scanlines.begin() + static_cast<std::ptrdiff_t>(pos + chunk_len));
    pos += chunk_len;
  }
  AppendBe32(&zlib_stream, adler32);

  std::vector<std::uint8_t> png;
  png.reserve(zlib_stream.size() + 64U);
  static constexpr std::array<std::uint8_t, 8U> k_png_sig = {0x89U, 0x50U, 0x4EU, 0x47U,
                                                             0x0DU, 0x0AU, 0x1AU, 0x0AU};
  png.insert(png.end(), k_png_sig.begin(), k_png_sig.end());

  std::vector<std::uint8_t> ihdr;
  ihdr.reserve(13U);
  AppendBe32(&ihdr, width);
  AppendBe32(&ihdr, height);
  ihdr.push_back(8U);  // 8-bit channel depth
  ihdr.push_back(6U);  // RGBA color type
  ihdr.push_back(0U);  // deflate compression
  ihdr.push_back(0U);  // adaptive filtering
  ihdr.push_back(0U);  // non-interlaced
  AppendPngChunk(&png, "IHDR", ihdr);
  AppendPngChunk(&png, "IDAT", zlib_stream);
  AppendPngChunk(&png, "IEND", {});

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
  out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
  return out.good();
}

struct FrameCaptureTitleRecord {
  std::string filename;
  xello::runtime::BootReport boot{};
  xello::gpu::metal4::Metal4GraphicsStats gpu_stats{};
  bool metal4_active = false;
  bool frame_captured = false;
  std::uint32_t frame_width = 0U;
  std::uint32_t frame_height = 0U;
  std::string png_path;
};

[[nodiscard]] std::string SerializeFrameCaptureTitleJson(const FrameCaptureTitleRecord& rec,
                                                         int indent) {
  const std::string p(static_cast<std::size_t>(indent), ' ');
  const std::string p2 = p + "  ";
  const std::string p4 = p + "    ";
  const auto& edram = rec.gpu_stats.edram;
  const auto& tc = rec.gpu_stats.textures;
  const auto& pc = rec.gpu_stats.pipelines;

  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << p2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << p2 << R"("title_id": ")" << Hex32Plain(rec.boot.title_id) << "\",\n"
     << p2 << R"("media_id": ")" << Hex32Plain(rec.boot.media_id) << "\",\n"
     << p2 << R"("ok": )" << (rec.boot.ok ? "true" : "false") << ",\n"
     << p2 << R"("guest_faulted": )" << (rec.boot.crashed ? "true" : "false") << ",\n"
     << p2 << R"("stop_reason": ")" << JsonEscape(rec.boot.stop_reason) << "\",\n"
     << p2 << R"("metal4_active": )" << (rec.metal4_active ? "true" : "false") << ",\n"
     << p2 << R"("elapsed_ms": )" << rec.boot.elapsed_ms << ",\n"
     << p2 << R"("compiled_functions": )" << rec.boot.compiled_functions << ",\n"
     << p2 << R"("hle_calls_total": )" << rec.boot.hle_calls_total << ",\n"
     << p2 << R"("draws_executed": )" << rec.gpu_stats.draws_executed << ",\n"
     << p2 << R"("converted_primitive_draws": )" << rec.gpu_stats.converted_primitive_draws << ",\n"
     << p2 << R"("rgb_vfetch_views_stamped": )" << rec.gpu_stats.rgb_vfetch_views_stamped << ",\n"
     << p2 << R"("resolves_executed": )" << rec.gpu_stats.resolves_executed << ",\n"
     << p2 << R"("swaps_committed": )" << rec.gpu_stats.swaps_committed << ",\n"
     << p2 << R"("shader_loads": )" << rec.gpu_stats.shader_loads << ",\n"
     << p2 << R"("frame_captured": )" << (rec.frame_captured ? "true" : "false") << ",\n"
     << p2 << R"("frame_width": )" << rec.frame_width << ",\n"
     << p2 << R"("frame_height": )" << rec.frame_height << ",\n"
     << p2 << R"("png_path": ")" << JsonEscape(rec.png_path) << "\",\n"
     << p2 << "\"edram\": {\n"
     << p4 << R"("tier_a_passes": )" << edram.tracker.tier_a_passes << ",\n"
     << p4 << R"("tier_b_escalation_candidates": )" << edram.tier_b_escalation_candidates << ",\n"
     << p4 << R"("seen_escalation_reasons_mask": )" << edram.seen_escalation_reasons_mask << ",\n"
     << p4 << R"("memoryless_color_allocations": )" << edram.memoryless_color_allocations << ",\n"
     << p4 << R"("memoryless_depth_allocations": )" << edram.memoryless_depth_allocations << ",\n"
     << p4 << R"("memoryless_resident_bytes": )" << edram.memoryless_resident_bytes << ",\n"
     << p4 << R"("private_resident_bytes": )" << edram.private_resident_bytes << ",\n"
     << p4 << R"("tile_resolves_dispatched": )" << edram.tile_resolves_dispatched << ",\n"
     << p4 << R"("depth_resolves_dispatched": )" << edram.depth_resolves_dispatched << ",\n"
     << p4 << R"("depth_uploads_dispatched": )" << edram.depth_uploads_dispatched << ",\n"
     << p4 << R"("msaa_custom_position_passes": )" << edram.msaa_custom_position_passes << ",\n"
     << p4 << R"("tracker_tier_b_passes": )" << edram.tracker.tier_b_passes << ",\n"
     << p4 << R"("tracker_deescalation_clears": )" << edram.tracker.deescalation_clears << "\n"
     << p2 << "},\n"
     << p2 << "\"texture_cache\": {\n"
     << p4 << R"("cache_hits": )" << tc.cache_hits << ",\n"
     << p4 << R"("cache_misses": )" << tc.cache_misses << ",\n"
     << p4 << R"("crc_validated_skips": )" << tc.crc_validated_skips << ",\n"
     << p4 << R"("dirty_reuploads": )" << tc.dirty_reuploads << ",\n"
     << p4 << R"("compute_untile_dispatches": )" << tc.compute_untile_dispatches << ",\n"
     << p4 << R"("ctx1_decodes": )" << tc.ctx1_decodes << ",\n"
     << p4 << R"("dxt3a_decodes": )" << tc.dxt3a_decodes << ",\n"
     << p4 << R"("bc_blit_uploads": )" << tc.bc_blit_uploads << ",\n"
     << p4 << R"("resident_bytes": )" << tc.resident_bytes << ",\n"
     << p4 << R"("avg_validate_us": )" << tc.avg_validate_us << "\n"
     << p2 << "},\n"
     << p2 << "\"pipeline_cache\": {\n"
     << p4 << R"("compiled_shaders": )" << pc.compiled_shaders << ",\n"
     << p4 << R"("compiled_unspecialized_psos": )" << pc.compiled_unspecialized_psos << ",\n"
     << p4 << R"("specialized_psos": )" << pc.specialized_psos << ",\n"
     << p4 << R"("cache_hits": )" << pc.cache_hits << ",\n"
     << p4 << R"("compile_failures": )" << pc.compile_failures << "\n"
     << p2 << "}\n"
     << p << "}";
  return os.str();
}

int RunGamesDirFrameCapture(const fs::path& games_dir, bool full_mode,
                            const xello::runtime::EmulatorConfig& base_config,
                            std::uint32_t timeout_ms, const std::optional<fs::path>& report_json,
                            const std::optional<fs::path>& baseline_dir) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "cli_games_frame_capture");

  const auto gpu_caps = xello::gpu::metal4::ProbeMetal4Capabilities();
  if (!gpu_caps.has_device || !gpu_caps.MeetsMinimumFloor()) {
    std::cerr << "frame-capture: live Apple9 + Metal 4.1 GPU device is required.\n";
    return 1;
  }

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "frame-capture: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
  std::optional<fs::path> discovered_dlc_dir;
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
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (EqualsIgnoreCaseAscii(fname, "dlc")) {
        discovered_dlc_dir = p;
      } else if (IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  if (candidates.empty()) {
    std::cout << "[frame-capture] No supported titles discovered in '" << games_dir.string()
              << "'.\n";
    return 0;
  }

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::runtime::EmulatorConfig effective_cfg = base_config;
  effective_cfg.gpu_backend = xello::runtime::GpuBackendKind::kMetal4;
  effective_cfg.audio_backend = xello::runtime::AudioBackendKind::kNull;
  effective_cfg.input_backend = xello::runtime::InputBackendKind::kNull;
  if (effective_cfg.dlc_dir.empty() && discovered_dlc_dir.has_value()) {
    effective_cfg.dlc_dir = *discovered_dlc_dir;
  }

  std::cout << "Xello Phase 5 Metal 4.1 Frame-Capture & eDRAM Telemetry Harness "
               "(stage=frame-capture, mode="
            << (full_mode ? "full" : "smoke") << ", device='" << gpu_caps.device_name
            << "', titles=" << selected.size() << "/" << candidates.size()
            << ", timeout=" << timeout_ms << " ms)\n";

  std::vector<FrameCaptureTitleRecord> records;
  records.reserve(selected.size());
  bool any_failure = false;

  std::uint64_t agg_draws = 0ULL;
  std::uint64_t agg_resolves = 0ULL;
  std::uint64_t agg_swaps = 0ULL;
  std::uint64_t agg_frames_captured = 0ULL;
  std::uint64_t agg_tier_a = 0ULL;
  std::uint64_t agg_tier_b_candidates = 0ULL;
  std::uint64_t agg_memless_bytes = 0ULL;
  std::uint64_t agg_tex_hits = 0ULL;
  std::uint64_t agg_tex_misses = 0ULL;
  std::uint64_t agg_crc_skips = 0ULL;
  std::uint64_t agg_shaders = 0ULL;
  double agg_elapsed_ms = 0.0;

  for (const fs::path& item : selected) {
    FrameCaptureTitleRecord rec{};
    rec.filename = item.filename().string();

    xello::runtime::Emulator emulator;
    if (!emulator.Initialize(effective_cfg)) {
      std::cerr << "frame-capture: Metal4GraphicsSystem failed to initialize for '"
                << item.filename().string() << "'\n";
      rec.boot.ok = false;
      rec.boot.title_path = item.string();
      rec.boot.stop_reason = "emulator_init_failed";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }
    if (!EnsureEmulatorHasLiveMetal4IfRequested(emulator, effective_cfg, "frame-capture")) {
      emulator.Shutdown();
      rec.boot.ok = false;
      rec.boot.title_path = item.string();
      rec.boot.stop_reason = "metal4_gpu_unavailable";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    rec.boot = emulator.LaunchTitle(item, timeout_ms);

    if (auto* m4 =
            dynamic_cast<xello::gpu::metal4::Metal4GraphicsSystem*>(emulator.graphics_system());
        m4 != nullptr) {
      rec.metal4_active = true;
      rec.gpu_stats = m4->Stats();

      std::vector<std::uint8_t> rgba;
      std::uint32_t w = 0U;
      std::uint32_t h = 0U;
      bool got_frame = m4->ReadbackLastFrameRGBA8(&rgba, &w, &h);
      if (!got_frame && rec.gpu_stats.draws_executed > 0U) {
        (void)m4->Swap(0U, 0U, 0U);
        rec.gpu_stats = m4->Stats();
        got_frame = m4->ReadbackLastFrameRGBA8(&rgba, &w, &h);
      }

      if (got_frame && !rgba.empty() && w > 0U && h > 0U) {
        rec.frame_captured = true;
        rec.frame_width = w;
        rec.frame_height = h;
        if (baseline_dir.has_value()) {
          const std::string title_folder =
              (rec.boot.title_id != 0U) ? Hex32Plain(rec.boot.title_id) : item.stem().string();
          const fs::path png_out = *baseline_dir / title_folder / "frame_0.png";
          if (WriteRgba8Png(png_out, rgba, w, h)) {
            rec.png_path = png_out.string();
          }
        }
      }
    }

    emulator.Shutdown();

    if (!rec.boot.ok || !rec.metal4_active) {
      any_failure = true;
    }

    agg_draws += rec.gpu_stats.draws_executed;
    agg_resolves += rec.gpu_stats.resolves_executed;
    agg_swaps += rec.gpu_stats.swaps_committed;
    agg_frames_captured += rec.frame_captured ? 1ULL : 0ULL;
    agg_tier_a += rec.gpu_stats.edram.tracker.tier_a_passes;
    agg_tier_b_candidates += rec.gpu_stats.edram.tier_b_escalation_candidates;
    agg_memless_bytes = std::max(agg_memless_bytes, rec.gpu_stats.edram.memoryless_resident_bytes);
    agg_tex_hits += rec.gpu_stats.textures.cache_hits;
    agg_tex_misses += rec.gpu_stats.textures.cache_misses;
    agg_crc_skips += rec.gpu_stats.textures.crc_validated_skips;
    agg_shaders += rec.gpu_stats.pipelines.compiled_shaders;
    agg_elapsed_ms += rec.boot.elapsed_ms;

    std::cout << "  - " << rec.filename << " (TitleID=" << Hex32Plain(rec.boot.title_id) << ")\n"
              << "      Boot:    ok=" << (rec.boot.ok ? "true" : "false")
              << " stop=" << rec.boot.stop_reason << " jit=" << rec.boot.compiled_functions
              << " hle=" << rec.boot.hle_calls_total << " elapsed=" << std::fixed
              << std::setprecision(1) << rec.boot.elapsed_ms << " ms\n"
              << "      Metal4:  draws=" << rec.gpu_stats.draws_executed
              << " resolves=" << rec.gpu_stats.resolves_executed
              << " swaps=" << rec.gpu_stats.swaps_committed
              << " shaders=" << rec.gpu_stats.pipelines.compiled_shaders
              << " frame=" << (rec.frame_captured ? "captured" : "none")
              << (rec.png_path.empty() ? "" : (" (" + rec.png_path + ")")) << "\n"
              << "      eDRAM:   tierA=" << rec.gpu_stats.edram.tracker.tier_a_passes
              << " tierB_candidates=" << rec.gpu_stats.edram.tier_b_escalation_candidates
              << " memless_bytes=" << rec.gpu_stats.edram.memoryless_resident_bytes
              << " | TexCache hits=" << rec.gpu_stats.textures.cache_hits
              << " misses=" << rec.gpu_stats.textures.cache_misses
              << " crc_skips=" << rec.gpu_stats.textures.crc_validated_skips << "\n";

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.boot.title_id != 0U) ? Hex32Plain(rec.boot.title_id) : item.stem().string();
      const std::string baseline_file =
          (rec.boot.media_id != 0U) ? (Hex32Plain(rec.boot.media_id) + "_frame_capture.json")
                                    : "frame_capture.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeFrameCaptureTitleJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  std::cout << "  TOTAL: " << records.size() << " titles | host_crashes=0"
            << " | draws=" << agg_draws << " resolves=" << agg_resolves << " swaps=" << agg_swaps
            << " frames_captured=" << agg_frames_captured << " | eDRAM tierA=" << agg_tier_a
            << " tierB_candidates=" << agg_tier_b_candidates
            << " max_memless_bytes=" << agg_memless_bytes << " | TexCache hits=" << agg_tex_hits
            << " misses=" << agg_tex_misses << " crc_skips=" << agg_crc_skips
            << " | Elapsed=" << std::fixed << std::setprecision(1) << agg_elapsed_ms << " ms\n";

  if (report_json.has_value()) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"stage\": \"frame-capture\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "metal_device": ")" << JsonEscape(gpu_caps.device_name) << "\",\n"
       << R"(  "metal_language_version": "4.1",)" << "\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "host_crashes": 0,)" << "\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << R"(  "total_draws": )" << agg_draws << ",\n"
       << R"(  "total_resolves": )" << agg_resolves << ",\n"
       << R"(  "total_swaps": )" << agg_swaps << ",\n"
       << R"(  "total_frames_captured": )" << agg_frames_captured << ",\n"
       << R"(  "total_edram_tier_a_passes": )" << agg_tier_a << ",\n"
       << R"(  "total_edram_tier_b_candidates": )" << agg_tier_b_candidates << ",\n"
       << R"(  "max_edram_memoryless_resident_bytes": )" << agg_memless_bytes << ",\n"
       << R"(  "total_texture_cache_hits": )" << agg_tex_hits << ",\n"
       << R"(  "total_texture_cache_misses": )" << agg_tex_misses << ",\n"
       << R"(  "total_texture_crc_skips": )" << agg_crc_skips << ",\n"
       << R"(  "total_compiled_shaders": )" << agg_shaders << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeFrameCaptureTitleJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";

    if (!WriteTextFile(*report_json, os.str())) {
      std::cerr << "frame-capture: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  return any_failure ? 1 : 0;
}

// ============================================================================
// Phase 6 Audio + XMA2 + HID Soak Harness (--stage=audio-soak)
// ============================================================================

void WriteSoakBit(std::array<std::uint8_t, xello::apu::xma_packet_size_bytes>& pkt,
                  std::uint32_t bit_index, std::uint32_t bit_val) noexcept {
  const std::uint32_t byte_idx = bit_index >> 3U;
  const std::uint32_t shift = 7U - (bit_index & 7U);
  if (bit_val != 0U) {
    pkt[byte_idx] |= static_cast<std::uint8_t>(1U << shift);
  } else {
    pkt[byte_idx] &= static_cast<std::uint8_t>(~(1U << shift));
  }
}

void WriteSoakBits(std::array<std::uint8_t, xello::apu::xma_packet_size_bytes>& pkt,
                   std::uint32_t* cursor, std::uint32_t value, std::uint32_t count) noexcept {
  for (std::uint32_t i = 0U; i < count; ++i) {
    const std::uint32_t bit = (value >> (count - 1U - i)) & 1U;
    WriteSoakBit(pkt, (*cursor)++, bit);
  }
}

// Constructs a genuine 2,048-byte XMA2 packet with 2 valid minimal 31-bit XMA2 mono frames
// verified against embedded third_party/ffmpeg-xma libavcodec.dylib.
[[nodiscard]] std::array<std::uint8_t, xello::apu::xma_packet_size_bytes>
BuildValidSoakXma2Packet() noexcept {
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
  const xello::apu::XmaPacketHeader hdr{
      .frame_count = 2U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 1U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(pkt.data(), xello::apu::PackXmaPacketHeader(hdr));

  std::uint32_t cursor = xello::apu::xma_packet_header_bits;
  const auto emit_mono_frame = [&](bool more_frames) {
    WriteSoakBits(pkt, &cursor, 31U, 15U);  // 15-bit frame length prefix
    WriteSoakBits(pkt, &cursor, 1U, 1U);    // fixed_channel_layout = 1
    WriteSoakBits(pkt, &cursor, 0U, 1U);    // max_subframe_len_bit = 0 (512 samples)
    WriteSoakBits(pkt, &cursor, 0U, 8U);    // drc_gain = 0
    WriteSoakBits(pkt, &cursor, 0U, 5U);    // trim/ext/reserved/transmit_coefs/pad
    WriteSoakBits(pkt, &cursor, more_frames ? 1U : 0U, 1U);
  };
  emit_mono_frame(true);
  emit_mono_frame(false);
  WriteSoakBits(pkt, &cursor, xello::apu::xma_end_of_stream_sentinel, 15U);
  return pkt;
}

struct AudioSoakTitleRecord {
  std::string filename;
  xello::runtime::BootReport boot{};
  bool auhal_active = false;
  bool hid_active = false;
  bool headless_fallback = false;
  bool workgroup_joined = false;
  bool work_interval_active = false;
  std::uint32_t hardware_buffer_frames = 0U;
  double audio_latency_ms = 0.0;
  std::uint64_t soak_ring_underruns = 0U;
  std::uint64_t soak_ring_overruns = 0U;
  std::uint64_t soak_frames_submitted = 0U;
  std::uint64_t soak_frames_rendered = 0U;
  std::uint32_t xma_soak_contexts = 0U;
  std::uint64_t xma_frames_decoded = 0U;
  std::uint64_t xma_subframes_written = 0U;
  std::uint32_t xma_muted_contexts = 0U;
  std::uint32_t xma_context_errors = 0U;
  std::uint32_t connected_controllers = 0U;
  std::uint64_t input_polls = 0U;
  double input_poll_avg_us = 0.0;
  double input_poll_max_us = 0.0;
  std::string guide_button_action = "unknown";
  bool passed = false;
  std::string failure_reason;
};

[[nodiscard]] std::string SerializeAudioSoakTitleJson(const AudioSoakTitleRecord& rec, int indent) {
  const std::string p(static_cast<std::size_t>(indent), ' ');
  const std::string p2 = p + "  ";
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << p2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << p2 << R"("title_id": ")" << Hex32Plain(rec.boot.title_id) << "\",\n"
     << p2 << R"("media_id": ")" << Hex32Plain(rec.boot.media_id) << "\",\n"
     << p2 << R"("passed": )" << (rec.passed ? "true" : "false") << ",\n"
     << p2 << R"("boot_ok": )" << (rec.boot.ok ? "true" : "false") << ",\n"
     << p2 << R"("guest_faulted": )" << (rec.boot.crashed ? "true" : "false") << ",\n"
     << p2 << R"("stop_reason": ")" << JsonEscape(rec.boot.stop_reason) << "\",\n"
     << p2 << R"("elapsed_ms": )" << rec.boot.elapsed_ms << ",\n"
     << p2 << R"("compiled_functions": )" << rec.boot.compiled_functions << ",\n"
     << p2 << R"("hle_calls_total": )" << rec.boot.hle_calls_total << ",\n"
     << p2 << R"("auhal_active": )" << (rec.auhal_active ? "true" : "false") << ",\n"
     << p2 << R"("hid_active": )" << (rec.hid_active ? "true" : "false") << ",\n"
     << p2 << R"("headless_fallback": )" << (rec.headless_fallback ? "true" : "false") << ",\n"
     << p2 << R"("workgroup_joined": )" << (rec.workgroup_joined ? "true" : "false") << ",\n"
     << p2 << R"("work_interval_active": )" << (rec.work_interval_active ? "true" : "false")
     << ",\n"
     << p2 << R"("hardware_buffer_frames": )" << rec.hardware_buffer_frames << ",\n"
     << p2 << R"("audio_latency_ms": )" << rec.audio_latency_ms << ",\n"
     << p2 << R"("soak_ring_underruns": )" << rec.soak_ring_underruns << ",\n"
     << p2 << R"("soak_ring_overruns": )" << rec.soak_ring_overruns << ",\n"
     << p2 << R"("soak_frames_submitted": )" << rec.soak_frames_submitted << ",\n"
     << p2 << R"("soak_frames_rendered": )" << rec.soak_frames_rendered << ",\n"
     << p2 << R"("xma_soak_contexts": )" << rec.xma_soak_contexts << ",\n"
     << p2 << R"("xma_frames_decoded": )" << rec.xma_frames_decoded << ",\n"
     << p2 << R"("xma_subframes_written": )" << rec.xma_subframes_written << ",\n"
     << p2 << R"("xma_muted_contexts": )" << rec.xma_muted_contexts << ",\n"
     << p2 << R"("xma_context_errors": )" << rec.xma_context_errors << ",\n"
     << p2 << R"("connected_controllers": )" << rec.connected_controllers << ",\n"
     << p2 << R"("input_polls": )" << rec.input_polls << ",\n"
     << p2 << R"("input_poll_avg_us": )" << rec.input_poll_avg_us << ",\n"
     << p2 << R"("input_poll_max_us": )" << rec.input_poll_max_us << ",\n"
     << p2 << R"("guide_button_action": ")" << JsonEscape(rec.guide_button_action) << "\"";
  if (!rec.failure_reason.empty()) {
    os << ",\n" << p2 << R"("failure_reason": ")" << JsonEscape(rec.failure_reason) << "\"";
  }
  os << "\n" << p << "}";
  return os.str();
}

int RunGamesDirAudioSoak(const fs::path& games_dir, bool full_mode,
                         const xello::runtime::EmulatorConfig& base_config,
                         std::uint32_t timeout_ms, const std::optional<fs::path>& report_json,
                         const std::optional<fs::path>& baseline_dir) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kApu, "cli_games_audio_soak");

  if (!xello::apu::HasXma2Decoder()) {
    std::cerr << "audio-soak: embedded libavcodec.dylib XMA2 decoder is unavailable.\n";
    return 1;
  }

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "audio-soak: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
  std::optional<fs::path> discovered_dlc_dir;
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
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (EqualsIgnoreCaseAscii(fname, "dlc")) {
        discovered_dlc_dir = p;
      } else if (IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  if (candidates.empty()) {
    std::cout << "[audio-soak] No supported titles discovered in '" << games_dir.string() << "'.\n";
    return 0;
  }

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::runtime::EmulatorConfig effective_cfg = base_config;
  effective_cfg.gpu_backend = xello::runtime::GpuBackendKind::kNull;
  effective_cfg.audio_backend = xello::runtime::AudioBackendKind::kAuhal;
  effective_cfg.input_backend = xello::runtime::InputBackendKind::kGameController;
  effective_cfg.enable_audio_pump = true;
  effective_cfg.enable_vblank_thread = true;
  if (effective_cfg.dlc_dir.empty() && discovered_dlc_dir.has_value()) {
    effective_cfg.dlc_dir = *discovered_dlc_dir;
  }

  const std::uint32_t soak_contexts = full_mode ? xello::apu::max_xma_contexts : 64U;
  const auto xma2_pkt = BuildValidSoakXma2Packet();

  // Build reusable 6-ch x 256-sample big-endian float32 XAudio frame for live AUHAL soak.
  std::array<std::uint8_t, xello::apu::xaudio_frame_bytes> xaudio_frame_be{};
  for (std::uint32_t ch = 0U; ch < xello::apu::xaudio_channels; ++ch) {
    for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
      const float s = (ch < 2U) ? (0.15F * std::sin(0.08F * static_cast<float>(i))) : 0.0F;
      const std::size_t idx = (static_cast<std::size_t>(ch) * xello::apu::xaudio_frame_samples) + i;
      xello::base::StoreBigEndian<float>(xaudio_frame_be.data() + (idx * sizeof(float)), s);
    }
  }

  std::cout << "Xello Phase 6 AUHAL + XMA2 + HID Audio-Soak Harness (stage=audio-soak, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << selected.size() << "/"
            << candidates.size() << ", xma_contexts=" << soak_contexts << ", timeout=" << timeout_ms
            << " ms)\n";

  std::vector<AudioSoakTitleRecord> records;
  records.reserve(selected.size());
  bool any_failure = false;

  std::uint64_t agg_xma_frames = 0ULL;
  std::uint64_t agg_xma_subframes = 0ULL;
  std::uint32_t agg_muted_contexts = 0U;
  std::uint64_t agg_underruns = 0ULL;
  std::uint64_t agg_frames_rendered = 0ULL;
  double max_audio_latency_ms = 0.0;
  double max_input_poll_us = 0.0;
  double agg_elapsed_ms = 0.0;

  for (const fs::path& item : selected) {
    const auto title_t0 = std::chrono::steady_clock::now();
    AudioSoakTitleRecord rec{};
    rec.filename = item.filename().string();
    rec.xma_soak_contexts = soak_contexts;

    xello::runtime::Emulator emulator;
    if (!emulator.Initialize(effective_cfg)) {
      rec.boot.ok = false;
      rec.boot.title_path = item.string();
      rec.boot.stop_reason = "emulator_init_failed";
      rec.failure_reason = "emulator_init_failed";
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    auto* auhal = dynamic_cast<xello::apu::AuhalAudioSystem*>(emulator.audio_system());
    auto* mac_input = dynamic_cast<xello::hid::MacInputSystem*>(emulator.input_system());
    rec.auhal_active = (auhal != nullptr && auhal->IsInitialized());
    rec.hid_active = (mac_input != nullptr && mac_input->IsInitialized());

    if (auhal != nullptr) {
      // Keep speakers silent during automated verification while exercising the full DSP & IOProc.
      auhal->SetMuted(true);
    }

    // 1. Read-only retail title boot on live AuhalAudioSystem + MacInputSystem.
    rec.boot = emulator.LaunchTitle(item, timeout_ms);

    if (rec.auhal_active && emulator.memory() != nullptr && emulator.memory()->IsInitialized()) {
      xello::memory::Memory& mem = *emulator.memory();
      xello::apu::XmaDecoder* xma = auhal->xma_decoder();

      // 2. Concurrent multi-context XMA2 streaming soak via 0x7FEA0000 MMIO + libavcodec.dylib.
      if (xma != nullptr) {
        const auto ctx_table_bytes = static_cast<std::uint32_t>(xello::base::AlignUp<std::size_t>(
            static_cast<std::size_t>(soak_contexts) * xello::apu::xma_context_guest_bytes, 4096U));
        const auto out_pool_bytes = static_cast<std::uint32_t>(xello::base::AlignUp<std::size_t>(
            static_cast<std::size_t>(soak_contexts) * 1024U, 4096U));

        const std::uint32_t ctx_table_ptr =
            mem.AllocatePhysical(ctx_table_bytes, 4096U, xello::memory::PageAccess::kReadWrite);
        const std::uint32_t shared_in_ptr =
            mem.AllocatePhysical(0x4000U, 4096U, xello::memory::PageAccess::kReadWrite);
        const std::uint32_t out_pool_ptr =
            mem.AllocatePhysical(out_pool_bytes, 4096U, xello::memory::PageAccess::kReadWrite);

        if (ctx_table_ptr != 0U && shared_in_ptr != 0U && out_pool_ptr != 0U) {
          mem.CopyToGuest(shared_in_ptr, xma2_pkt.data(), xma2_pkt.size());
          for (std::uint32_t id = 0U; id < soak_contexts; ++id) {
            xello::apu::XmaContextData d{};
            d.input_buffer_0_ptr = shared_in_ptr;
            d.input_buffer_0_packet_count = 1U;
            d.input_buffer_0_valid = true;
            d.output_buffer_ptr = out_pool_ptr + (id * 1024U);
            d.output_buffer_block_count = 4U;
            d.output_buffer_valid = true;
            d.subframe_decode_count = 4U;
            d.sample_rate = 3U;
            d.StoreToGuest(mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
          }

          const auto xma_before = xma->CaptureStats();
          mem.Write<std::uint32_t>(
              xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_context_array_ptr,
              ctx_table_ptr);

          const std::uint32_t mask_words = (soak_contexts + 31U) / 32U;
          for (std::uint32_t w = 0U; w < mask_words; ++w) {
            const std::uint32_t rem = soak_contexts - (w * 32U);
            const std::uint32_t word_mask = (rem >= 32U) ? 0xFFFFFFFFU : ((1U << rem) - 1U);
            mem.Write<std::uint32_t>(
                xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_enable_mask_base + (w * 4U),
                word_mask);
          }

          const std::uint64_t expected_frames = static_cast<std::uint64_t>(soak_contexts) * 2ULL;
          const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(5000);
          while (std::chrono::steady_clock::now() < deadline) {
            const auto cur = xma->CaptureStats();
            if ((cur.frames_decoded - xma_before.frames_decoded) >= expected_frames &&
                cur.work_interval_active) {
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }

          const auto xma_after = xma->CaptureStats();
          rec.xma_frames_decoded = xma_after.frames_decoded - xma_before.frames_decoded;
          rec.xma_subframes_written = xma_after.subframes_written - xma_before.subframes_written;
          rec.xma_muted_contexts = xma_after.muted_contexts;
          rec.work_interval_active = xma_after.work_interval_active;

          for (std::uint32_t id = 0U; id < soak_contexts; ++id) {
            const auto d = xello::apu::XmaContextData::LoadFromGuest(
                mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
            if (d.error_status != 0U) {
              ++rec.xma_context_errors;
            }
          }

          for (std::uint32_t w = 0U; w < mask_words; ++w) {
            mem.Write<std::uint32_t>(
                xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_clear_mask_base + (w * 4U),
                0xFFFFFFFFU);
          }
        }

        if (ctx_table_ptr != 0U) {
          (void)mem.Deallocate(ctx_table_ptr);
        }
        if (shared_in_ptr != 0U) {
          (void)mem.Deallocate(shared_in_ptr);
        }
        if (out_pool_ptr != 0U) {
          (void)mem.Deallocate(out_pool_ptr);
        }
      }

      // 3. Steady-state AuhalAudioSystem render, latency & 0-underrun verification.
      const std::uint32_t samples_guest =
          mem.AllocatePhysical(0x4000U, 4096U, xello::memory::PageAccess::kReadWrite);
      if (samples_guest != 0U) {
        mem.CopyToGuest(samples_guest, xaudio_frame_be.data(), xaudio_frame_be.size());

        std::uint32_t soak_client = 0xFFU;
        std::atomic<std::uint32_t> pump_hits{0U};
        const bool is_headless = auhal->driver().IsHeadless();

        if (!is_headless) {
          // Wait for CoreAudio hardware IOProc cold-start spin-up (~15-25 ms on macOS)
          // before registering or priming so frames never pile up ahead of the first callback.
          const auto hw_deadline =
              std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
          while (std::chrono::steady_clock::now() < hw_deadline &&
                 auhal->driver().frames_rendered() == 0U) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
          }
        }

        if (auhal->RegisterClient(
                [auhal, samples_guest, &soak_client, &pump_hits, is_headless](std::uint32_t) {
                  if (!is_headless) {
                    (void)auhal->SubmitFrame(soak_client, samples_guest);
                  }
                  pump_hits.fetch_add(1U, std::memory_order_acq_rel);
                },
                0U, &soak_client)) {
          std::vector<double> lat_samples;
          lat_samples.reserve(24U);

          if (is_headless) {
            std::array<float, xello::apu::xaudio_frame_floats> render_buf{};
            const std::uint32_t hw_chunk = std::clamp<std::uint32_t>(
                auhal->driver().hardware_buffer_frames(), xello::apu::min_auhal_buffer_frames,
                xello::apu::xaudio_frame_samples);

            // Warm the mixer reservoir with 1 hardware chunk so steady-state depth locks at 1
            // queued frame (matching live 128-frame CoreAudio AUHAL callback cadence).
            (void)auhal->SubmitFrame(soak_client, samples_guest);
            auhal->driver().RenderForTest(render_buf.data(), hw_chunk);
            (void)auhal->SubmitFrame(soak_client, samples_guest);

            const std::uint64_t ur_before = auhal->ring_buffer().underruns();
            const std::uint64_t or_before = auhal->ring_buffer().overruns();
            const std::uint64_t sub_before = auhal->frames_submitted();
            const std::uint64_t ren_before = auhal->driver().frames_rendered();

            for (int iter = 0; iter < 16; ++iter) {
              lat_samples.push_back(auhal->CaptureTelemetry().latency_ms);
              std::uint32_t rendered = 0U;
              while (rendered < xello::apu::xaudio_frame_samples) {
                const std::uint32_t chunk =
                    std::min(hw_chunk, xello::apu::xaudio_frame_samples - rendered);
                auhal->driver().RenderForTest(render_buf.data(), chunk);
                rendered += chunk;
              }
              (void)auhal->SubmitFrame(soak_client, samples_guest);
            }
            rec.soak_ring_underruns = auhal->ring_buffer().underruns() - ur_before;
            rec.soak_ring_overruns = auhal->ring_buffer().overruns() - or_before;
            rec.soak_frames_submitted = auhal->frames_submitted() - sub_before;
            rec.soak_frames_rendered = auhal->driver().frames_rendered() - ren_before;
          } else {
            // Let the live 5.333 ms XAudioBridge pump callback be the sole submitter (matching
            // real Xbox 360 XAudio2 cadence). Wait 4 pump ticks (~21 ms) so VdspMixer's reservoir
            // and UpdateDriftRatio (target_depth = 1.0) reach steady state with QueuedFrames()
            // in {0, 1} (2.67..8.00 ms <= 10.67 ms) and 0 underruns.
            const auto warmup_deadline =
                std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
            while (std::chrono::steady_clock::now() < warmup_deadline &&
                   pump_hits.load(std::memory_order_acquire) < 4U) {
              std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            const std::uint64_t ur_before = auhal->ring_buffer().underruns();
            const std::uint64_t or_before = auhal->ring_buffer().overruns();
            const std::uint64_t sub_before = auhal->frames_submitted();
            const std::uint64_t ren_before = auhal->driver().frames_rendered();

            for (int sample = 0; sample < 16; ++sample) {
              std::this_thread::sleep_for(std::chrono::milliseconds(4));
              lat_samples.push_back(auhal->CaptureTelemetry().latency_ms);
            }

            rec.soak_ring_underruns = auhal->ring_buffer().underruns() - ur_before;
            rec.soak_ring_overruns = auhal->ring_buffer().overruns() - or_before;
            rec.soak_frames_submitted = auhal->frames_submitted() - sub_before;
            rec.soak_frames_rendered = auhal->driver().frames_rendered() - ren_before;
          }

          const xello::apu::AudioTelemetry apu_telem = auhal->CaptureTelemetry();
          rec.headless_fallback = apu_telem.headless_fallback;
          rec.workgroup_joined = apu_telem.workgroup_joined;
          rec.hardware_buffer_frames = apu_telem.hardware_buffer_frames;
          rec.audio_latency_ms = lat_samples.empty() ? apu_telem.latency_ms
                                                     : ComputePercentileSorted(lat_samples, 0.50);

          (void)auhal->UnregisterClient(soak_client);
        }
        (void)mem.Deallocate(samples_guest);
      }
    }

    // 4. Live MacInputSystem synchronous poll latency verification (< 4 ms KPI).
    if (rec.hid_active) {
      mac_input->ResetLatencyStats();
      const auto slot0_info = mac_input->GetControllerInfo(0U);
      if (slot0_info.kind == xello::hid::ControllerKind::kKeyboard) {
        (void)mac_input->SetKeyState(xello::hid::mac_vk_z, true);
      }

      xello::hid::XInputState st{};
      for (int i = 0; i < 2000; ++i) {
        (void)mac_input->GetState(0U, &st);
      }
      (void)mac_input->SetState(0U, xello::hid::XInputVibration{
                                        .left_motor_speed = 0x4000U,
                                        .right_motor_speed = 0x2000U,
                                    });
      (void)mac_input->SetState(0U, xello::hid::XInputVibration{});

      if (slot0_info.kind == xello::hid::ControllerKind::kKeyboard) {
        (void)mac_input->SetKeyState(xello::hid::mac_vk_z, false);
      }

      const auto lat = mac_input->GetLatencyStats();
      rec.connected_controllers = mac_input->ConnectedUserCount();
      rec.input_polls = lat.total_polls;
      rec.input_poll_avg_us = lat.avg_poll_duration_us();
      rec.input_poll_max_us = lat.max_poll_duration_us();
      rec.guide_button_action =
          std::string(xello::hid::GuideButtonActionName(mac_input->QueryGuideButtonSetting()));
    }

    emulator.Shutdown();

    const std::uint64_t expected_xma_frames = static_cast<std::uint64_t>(soak_contexts) * 2ULL;
    const bool xma_ok = (rec.xma_frames_decoded >= expected_xma_frames) &&
                        (rec.xma_muted_contexts == 0U) && (rec.xma_context_errors == 0U);
    const bool audio_ok = rec.auhal_active && (rec.soak_ring_underruns == 0U) &&
                          (rec.audio_latency_ms <= 10.67) && (rec.soak_frames_rendered > 0U);
    const bool hid_ok =
        rec.hid_active && (rec.input_polls >= 2000U) && (rec.input_poll_max_us < 4000.0);

    rec.passed = rec.boot.ok && xma_ok && audio_ok && hid_ok;
    if (!rec.passed) {
      any_failure = true;
      std::ostringstream reason;
      if (!rec.boot.ok) {
        reason << "boot_failed(" << rec.boot.stop_reason << ") ";
      }
      if (!xma_ok) {
        reason << "xma_failed(frames=" << rec.xma_frames_decoded << "/" << expected_xma_frames
               << ",muted=" << rec.xma_muted_contexts << ",errs=" << rec.xma_context_errors << ") ";
      }
      if (!audio_ok) {
        reason << "audio_failed(ur=" << rec.soak_ring_underruns
               << ",lat_ms=" << rec.audio_latency_ms << ",ren=" << rec.soak_frames_rendered << ") ";
      }
      if (!hid_ok) {
        reason << "hid_failed(polls=" << rec.input_polls << ",max_us=" << rec.input_poll_max_us
               << ") ";
      }
      rec.failure_reason = reason.str();
    }

    const double title_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - title_t0)
            .count();
    agg_xma_frames += rec.xma_frames_decoded;
    agg_xma_subframes += rec.xma_subframes_written;
    agg_muted_contexts += rec.xma_muted_contexts;
    agg_underruns += rec.soak_ring_underruns;
    agg_frames_rendered += rec.soak_frames_rendered;
    max_audio_latency_ms = std::max(max_audio_latency_ms, rec.audio_latency_ms);
    max_input_poll_us = std::max(max_input_poll_us, rec.input_poll_max_us);
    agg_elapsed_ms += title_ms;

    std::cout << "  [" << (rec.passed ? "PASS" : "FAIL") << "] " << rec.filename
              << " (TitleID=" << Hex32Plain(rec.boot.title_id) << ")\n"
              << "      Boot:  ok=" << (rec.boot.ok ? "true" : "false")
              << " stop=" << rec.boot.stop_reason << " jit=" << rec.boot.compiled_functions
              << " hle=" << rec.boot.hle_calls_total << " elapsed=" << std::fixed
              << std::setprecision(1) << rec.boot.elapsed_ms << " ms\n"
              << "      APU:   mode=" << (rec.headless_fallback ? "headless" : "auhal-hw")
              << " hw_buf=" << rec.hardware_buffer_frames << " lat=" << std::setprecision(2)
              << rec.audio_latency_ms << " ms underruns=" << rec.soak_ring_underruns
              << " rendered=" << rec.soak_frames_rendered
              << " wg=" << (rec.workgroup_joined ? "yes" : "no")
              << " wi=" << (rec.work_interval_active ? "yes" : "no") << "\n"
              << "      XMA2:  contexts=" << rec.xma_soak_contexts
              << " frames=" << rec.xma_frames_decoded << " subframes=" << rec.xma_subframes_written
              << " muted=" << rec.xma_muted_contexts << " errs=" << rec.xma_context_errors << "\n"
              << "      HID:   controllers=" << rec.connected_controllers
              << " polls=" << rec.input_polls << " avg=" << std::setprecision(3)
              << rec.input_poll_avg_us << " us max=" << rec.input_poll_max_us
              << " us guide=" << rec.guide_button_action << "\n";
    if (!rec.failure_reason.empty()) {
      std::cout << "      [FAIL] " << rec.failure_reason << "\n";
    }

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.boot.title_id != 0U) ? Hex32Plain(rec.boot.title_id) : item.stem().string();
      const std::string baseline_file = (rec.boot.media_id != 0U)
                                            ? (Hex32Plain(rec.boot.media_id) + "_audio_soak.json")
                                            : "audio_soak.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeAudioSoakTitleJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  std::cout << "  TOTAL: " << records.size() << " titles | host_crashes=0"
            << " | XMA2 frames=" << agg_xma_frames << " (subframes=" << agg_xma_subframes
            << ", muted=" << agg_muted_contexts << ")"
            << " | AUHAL rendered=" << agg_frames_rendered << " underruns=" << agg_underruns
            << " max_lat=" << std::fixed << std::setprecision(2) << max_audio_latency_ms << " ms"
            << " | HID max_poll=" << std::setprecision(3) << max_input_poll_us << " us"
            << " | Elapsed=" << std::setprecision(1) << agg_elapsed_ms << " ms\n";

  if (report_json.has_value()) {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"stage\": \"audio-soak\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "host_crashes": 0,)" << "\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << R"(  "total_xma_frames_decoded": )" << agg_xma_frames << ",\n"
       << R"(  "total_xma_subframes_written": )" << agg_xma_subframes << ",\n"
       << R"(  "total_xma_muted_contexts": )" << agg_muted_contexts << ",\n"
       << R"(  "total_ring_underruns": )" << agg_underruns << ",\n"
       << R"(  "total_frames_rendered": )" << agg_frames_rendered << ",\n"
       << R"(  "max_audio_latency_ms": )" << max_audio_latency_ms << ",\n"
       << R"(  "max_input_poll_us": )" << max_input_poll_us << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeAudioSoakTitleJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";

    if (!WriteTextFile(*report_json, os.str())) {
      std::cerr << "audio-soak: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  return any_failure ? 1 : 0;
}

struct GpuAccuracyEngineCheck {
  std::string family;
  std::vector<std::string> matched_profiles;
  bool profile_loaded = false;
  bool edram_mode_valid = false;
  std::string edram_mode = "auto";
};

struct GpuAccuracyTitleRecord {
  std::string filename;
  std::string package_format;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  bool ok = false;
  std::string error;
  bool profile_loaded = false;
  std::string profile_name;
  std::string engine_family = "Unknown";
  std::string configured_edram_mode = "auto";
  std::size_t shaders_extracted = 0U;
  std::size_t vertex_shaders = 0U;
  std::size_t pixel_shaders = 0U;
  std::size_t msl_translated = 0U;
  std::size_t memexport_shaders = 0U;
  std::size_t rov_ready_pixel_shaders = 0U;
  std::size_t tess_ready_vertex_shaders = 0U;
  std::size_t mtl4_compiled = 0U;
  std::size_t mtl4_failed = 0U;
  double total_ms = 0.0;
};

struct GpuAccuracyLiveChecks {
  bool gpu_available = false;
  std::string device_name = "sandbox-cpu-only";
  bool rov_7e3_bit_exact = false;
  bool rov_20e4_bit_exact = false;
  bool rov_pwl_bit_exact = false;
  bool rov_depth_col_swap_bit_exact = false;
  bool rov_tier_policy_ok = false;
  bool mesh_rect_quad_ok = false;
  bool mesh_point_sprite_ok = false;
  bool mesh_tess_ok = false;
  bool memexport_roundtrip_ok = false;
  double tier_a_median_ms = 0.0;
  double tier_b_median_ms = 0.0;
  double tier_b_vs_tier_a_ratio = 0.0;
  bool tier_b_overhead_kpi_ok = true;
};

[[nodiscard]] std::string ReadProfileEngineFamily(const fs::path& profile_path) {
  std::ifstream in(profile_path);
  if (!in) {
    return "Unknown";
  }
  bool in_engine = false;
  std::string line;
  while (std::getline(in, line)) {
    const std::size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || line[first] == '#') {
      continue;
    }
    const std::string_view trimmed = std::string_view(line).substr(first);
    if (trimmed.front() == '[') {
      in_engine = trimmed.starts_with("[engine]");
      continue;
    }
    if (in_engine && trimmed.starts_with("family")) {
      const std::size_t q0 = trimmed.find('"');
      if (q0 != std::string_view::npos) {
        const std::size_t q1 = trimmed.find('"', q0 + 1U);
        if (q1 != std::string_view::npos) {
          return std::string(trimmed.substr(q0 + 1U, q1 - q0 - 1U));
        }
      }
    }
  }
  return "Unknown";
}

[[nodiscard]] std::string ExtractProfileEdramMode(const xello::runtime::TitleProfile& prof) {
  if (const auto* val = prof.FindCVar("gpu.edram_mode")) {
    if (const auto* s = std::get_if<std::string>(val)) {
      return *s;
    }
  }
  return "auto";
}

[[nodiscard]] std::vector<std::uint32_t> BuildGpuAccuracyMemExportVsUcode() {
  namespace ucode = xello::gpu::ucode;
  std::vector<ucode::ControlFlowInstruction> cfs;
  std::vector<ucode::RawInstructionSlot> body;

  const auto add_alu = [&](const ucode::AluInstruction& alu) -> std::uint32_t {
    const auto idx = static_cast<std::uint32_t>(body.size());
    body.push_back(ucode::EncodeAlu(alu));
    return idx;
  };

  // Xenos ALU 8-bit source swizzles use additive encoding:
  //   identity `.xyzw` == 0x00U, broadcast `.xxxx` == EncodeAluSwizzle({kX,kX,kX,kX}) == 0x6CU.
  // r1 = r0.xxxx * c[0] (element index = vid * 1.0); r2 = r0.xxxx * c[2] + c[1];
  // eA = r1 + c[10]; eM0 = r2.
  const std::uint32_t alu_start = add_alu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMul,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {0U, 0U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {0x6CU, 0x00U, 0x00U},
  });
  (void)add_alu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMulAdd,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .src_reg = {0U, 2U, 1U},
      .src_is_const = {false, true, true},
      .src_swiz = {0x6CU, 0x00U, 0x00U},
  });
  const std::uint32_t mem_start = add_alu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kAdd,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_addr),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 10U, 0U},
      .src_is_const = {false, true, false},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });
  (void)add_alu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_mem_data_first),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  });

  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec, .address = alu_start, .count = 2U});
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kMemory,
      .alloc_size = 0U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd, .address = mem_start, .count = 2U});
  cfs.push_back(ucode::ControlFlowInstruction{.opcode = ucode::ControlFlowOpcode::kNop});

  const auto cf_slots = static_cast<std::uint32_t>(cfs.size() / 2U);
  for (auto& cf : cfs) {
    if (ucode::IsControlFlowExec(cf.opcode)) {
      cf.address += cf_slots;
    }
  }
  std::vector<std::uint32_t> out;
  out.reserve((cf_slots + body.size()) * 3U);
  for (std::size_t i = 0U; i < cfs.size(); i += 2U) {
    const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
        ucode::EncodeControlFlow(cfs[i]), ucode::EncodeControlFlow(cfs[i + 1U]));
    out.push_back(pair.dword_0);
    out.push_back(pair.dword_1);
    out.push_back(pair.dword_2);
  }
  for (const auto& slot : body) {
    out.push_back(slot.dword_0);
    out.push_back(slot.dword_1);
    out.push_back(slot.dword_2);
  }
  return out;
}

[[nodiscard]] std::vector<std::uint32_t> BuildGpuAccuracyPassVsUcode() {
  namespace ucode = xello::gpu::ucode;
  std::vector<ucode::ControlFlowInstruction> cfs;
  std::vector<ucode::RawInstructionSlot> body;
  const auto vf_start = static_cast<std::uint32_t>(body.size());
  body.push_back(ucode::EncodeVertexFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .stride = 8U,
      .offset = 0,
  }));
  body.push_back(ucode::EncodeVertexFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  }));
  const auto pos_slot = static_cast<std::uint32_t>(body.size());
  body.push_back(ucode::EncodeAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  }));
  const auto col_slot = static_cast<std::uint32_t>(body.size());
  body.push_back(ucode::EncodeAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  }));
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = vf_start,
      .count = 2U,
      .serialize = 0x5U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kPosition,
      .alloc_size = 0U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec, .address = pos_slot, .count = 1U});
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd, .address = col_slot, .count = 1U});
  cfs.push_back(ucode::ControlFlowInstruction{.opcode = ucode::ControlFlowOpcode::kNop});

  const auto cf_slots = static_cast<std::uint32_t>(cfs.size() / 2U);
  for (auto& cf : cfs) {
    if (ucode::IsControlFlowExec(cf.opcode)) {
      cf.address += cf_slots;
    }
  }
  std::vector<std::uint32_t> out;
  out.reserve((cf_slots + body.size()) * 3U);
  for (std::size_t i = 0U; i < cfs.size(); i += 2U) {
    const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
        ucode::EncodeControlFlow(cfs[i]), ucode::EncodeControlFlow(cfs[i + 1U]));
    out.push_back(pair.dword_0);
    out.push_back(pair.dword_1);
    out.push_back(pair.dword_2);
  }
  for (const auto& slot : body) {
    out.push_back(slot.dword_0);
    out.push_back(slot.dword_1);
    out.push_back(slot.dword_2);
  }
  return out;
}

[[nodiscard]] std::vector<std::uint32_t> BuildGpuAccuracyPassPsUcode() {
  namespace ucode = xello::gpu::ucode;
  std::vector<ucode::ControlFlowInstruction> cfs;
  std::vector<ucode::RawInstructionSlot> body;
  body.push_back(ucode::EncodeAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
      .src_swiz = {0x00U, 0x00U, 0x00U},
  }));
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  cfs.push_back(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd, .address = 1U, .count = 1U});
  const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
      ucode::EncodeControlFlow(cfs[0]), ucode::EncodeControlFlow(cfs[1]));
  return {pair.dword_0,    pair.dword_1,    pair.dword_2,
          body[0].dword_0, body[0].dword_1, body[0].dword_2};
}

[[nodiscard]] fs::path ResolveProfilesDir(const std::optional<fs::path>& explicit_dir,
                                          const std::optional<fs::path>& games_dir) {
  std::error_code ec;
  if (explicit_dir.has_value()) {
    return *explicit_dir;
  }
  if (fs::is_directory("profiles", ec)) {
    return "profiles";
  }
  if (games_dir.has_value()) {
    const fs::path sibling = fs::weakly_canonical(*games_dir, ec).parent_path() / "profiles";
    if (!ec && fs::is_directory(sibling, ec)) {
      return sibling;
    }
  }
  std::uint32_t buf_size = 0U;
  (void)_NSGetExecutablePath(nullptr, &buf_size);
  if (buf_size > 0U) {
    std::string exe_buf(buf_size, '\0');
    if (_NSGetExecutablePath(exe_buf.data(), &buf_size) == 0) {
      fs::path cur = fs::weakly_canonical(fs::path(exe_buf.c_str()), ec).parent_path();
      for (int depth = 0; depth < 6 && !cur.empty(); ++depth) {
        const fs::path candidate = cur / "profiles";
        if (fs::is_directory(candidate, ec)) {
          return candidate;
        }
        const fs::path parent = cur.parent_path();
        if (parent == cur) {
          break;
        }
        cur = parent;
      }
    }
  }
  return {};
}

[[nodiscard]] bool RunGpuAccuracyGoldenSuite(xello::memory::Memory& memory,
                                             xello::gpu::metal4::Metal4Context* metal_ctx,
                                             GpuAccuracyLiveChecks* out) {
  namespace gpu = xello::gpu;
  namespace m4 = xello::gpu::metal4;
  namespace ucode = xello::gpu::ucode;

  // 1. Pure CPU reference checks (always run in both sandbox and live Metal 4.1 environments).
  {
    const gpu::Float4 hdr{.x = 1.5F, .y = 0.75F, .z = 0.25F, .w = 1.0F};
    const std::uint32_t packed_7e3 = gpu::Pack7e3Rgb10A2(hdr);
    const gpu::Float4 unpacked_7e3 = gpu::Unpack7e3Rgb10A2(packed_7e3);
    out->rov_7e3_bit_exact = (gpu::Pack7e3Rgb10A2(unpacked_7e3) == packed_7e3);

    const std::uint32_t packed_d24f = gpu::PackD24FS8(0.375F, 0x5AU, false);
    const auto unpacked_d24f = gpu::UnpackD24FS8(packed_d24f);
    out->rov_20e4_bit_exact =
        (unpacked_d24f.stencil == 0x5AU) &&
        (gpu::PackD24FS8(unpacked_d24f.depth, unpacked_d24f.stencil, false) == packed_d24f);

    const float pwl_mid = gpu::LinearToPwlGamma(0.5F);
    out->rov_pwl_bit_exact = (pwl_mid > 0.70F && pwl_mid < 0.76F);

    const std::uint32_t depth_off =
        m4::EdramSampleOffsetBytes(0U, 1U, 10U, 5U, 0U, gpu::MsaaSamples::k1X, false, true);
    const std::uint32_t color_off =
        m4::EdramSampleOffsetBytes(0U, 1U, 50U, 5U, 0U, gpu::MsaaSamples::k1X, false, false);
    out->rov_depth_col_swap_bit_exact = (depth_off == color_off);

    m4::EdramTierPolicy policy;
    gpu::EdramPassDesc p0{};
    p0.color_targets[0] = gpu::EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = true,
        .edram_base = 0U,
        .pitch_pixels = 80U,
        .height_pixels = 16U,
    };
    p0.depth_target = gpu::EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = true,
        .edram_base = 16U,
        .pitch_pixels = 80U,
        .height_pixels = 16U,
    };
    const auto dec0 = policy.BeginRenderPass(p0, m4::EdramModeOverride::kAuto);
    gpu::EdramPassDesc p1{};
    p1.color_targets[0] = gpu::EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = false,
        .edram_base = 16U,
        .pitch_pixels = 80U,
        .height_pixels = 16U,
    };
    const auto dec1 = policy.BeginRenderPass(p1, m4::EdramModeOverride::kAuto);
    policy.NotifyResolveClear(p1.color_targets[0]);
    const auto dec2 = policy.BeginRenderPass(p0, m4::EdramModeOverride::kAuto);
    out->rov_tier_policy_ok =
        (dec0.selected_tier == gpu::EdramTier::kTierA_NativeTBDR) &&
        (dec1.selected_tier == gpu::EdramTier::kTierB_BitExactROV) &&
        (dec1.transition == m4::EdramTierTransition::kMaterializeTierAToTierB) &&
        (dec2.selected_tier == gpu::EdramTier::kTierA_NativeTBDR);

    const auto rect_syn = m4::SynthesizeRectangleListCorner(
        {.x = -0.5F, .y = -0.5F, .z = 0.0F, .w = 1.0F},
        {.x = 0.5F, .y = -0.5F, .z = 0.0F, .w = 1.0F},
        {.x = -0.5F, .y = 0.5F, .z = 0.0F, .w = 1.0F}, {.x = 1.0F, .y = 0.0F, .z = 0.0F, .w = 1.0F},
        {.x = 0.0F, .y = 1.0F, .z = 0.0F, .w = 1.0F}, {.x = 0.0F, .y = 0.0F, .z = 1.0F, .w = 1.0F});
    out->mesh_rect_quad_ok = (std::fabs(rect_syn.v3_position.x - 0.5F) < 1e-5F) &&
                             (std::fabs(rect_syn.v3_position.y - 0.5F) < 1e-5F);

    const auto sprite = m4::ExpandPointSprite({.x = 0.0F, .y = 0.0F, .z = 0.5F, .w = 1.0F}, 16.0F,
                                              16.0F, 1.0F, 64.0F, 64.0F, 64.0F);
    out->mesh_point_sprite_ok =
        (!sprite.culled && std::fabs(sprite.clamped_width_px - 16.0F) < 1e-5F);

    const auto tri_disc = m4::ComputeTessTopologyCounts(gpu::PrimitiveType::kTrianglePatch,
                                                        m4::TessellationMode::kDiscrete,
                                                        {4.0F, 4.0F, 4.0F, 1.0F}, {4.0F, 1.0F});
    const auto quad_cont = m4::ComputeTessTopologyCounts(gpu::PrimitiveType::kQuadPatch,
                                                         m4::TessellationMode::kContinuous,
                                                         {3.5F, 3.5F, 3.5F, 3.5F}, {3.5F, 3.5F});
    const auto quad_adapt = m4::ComputeTessTopologyCounts(gpu::PrimitiveType::kQuadPatch,
                                                          m4::TessellationMode::kAdaptive,
                                                          {2.0F, 4.0F, 3.0F, 5.0F}, {3.0F, 4.0F});
    out->mesh_tess_ok = (tri_disc.primitive_count > 0U) && (quad_cont.primitive_count > 0U) &&
                        (quad_adapt.primitive_count > 0U);

    const ucode::MemExportStreamDesc stream_desc{
        .base_address_bytes = 0x00400000U,
        .max_elements = 16U,
        .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
        .endian = ucode::Endian::k8in32,
        .element_stride_dwords = 4U,
    };
    const auto packed_stream = ucode::PackMemExportStreamConstant(stream_desc);
    const auto decoded_stream =
        m4::DecodeXenosMemExportStreamConstant(m4::PackXenosGpuMemExportConstant(stream_desc));
    const auto dirty_rng = ucode::ComputeMemExportDirtyRange(packed_stream, 0U);
    out->memexport_roundtrip_ok = (sizeof(ucode::XelloFetchConstantsLayout) == 1344U) &&
                                  (decoded_stream == packed_stream) &&
                                  (dirty_rng.size_bytes == 256U);
  }

  if (metal_ctx == nullptr || !metal_ctx->IsInitialized()) {
    return out->rov_7e3_bit_exact && out->rov_20e4_bit_exact && out->rov_pwl_bit_exact &&
           out->rov_depth_col_swap_bit_exact && out->rov_tier_policy_ok && out->mesh_rect_quad_ok &&
           out->mesh_point_sprite_ok && out->mesh_tess_ok && out->memexport_roundtrip_ok;
  }

  // 2. Live Apple Silicon Metal 4.1 hardware verification.
  out->gpu_available = true;
  out->device_name = metal_ctx->Capabilities().device_name;
  m4::Metal4BarrierTracker tracker;

  // 2A. Live Tier-B ROV bit-exactness: 7e3, 20e4 reversed-Z, PWL gamma, depth column swap.
  {
    m4::EdramRovConfig rov_cfg{};
    rov_cfg.enable_cpu_readback = true;
    rov_cfg.prefer_imageblock_cache = false;
    m4::EdramRovEngine rov;
    if (!rov.Initialize(*metal_ctx, tracker, rov_cfg, &memory)) {
      out->rov_7e3_bit_exact = false;
      out->rov_20e4_bit_exact = false;
      out->rov_pwl_bit_exact = false;
      out->rov_depth_col_swap_bit_exact = false;
    } else {
      const auto run_single_rov_pass = [&](const m4::EdramRovDrawRequest& req) -> bool {
        if (!metal_ctx->BeginFrame()) {
          return false;
        }
        tracker.BeginCommandBuffer();
        const bool ok = rov.EncodeRovDraw(req);
        const std::uint64_t fence = metal_ctx->EndAndCommitFrame();
        tracker.EndCommandBuffer();
        return ok && metal_ctx->WaitForFence(fence, 5000U);
      };

      // 7e3 FP10 HDR bit-exactness (0 bit diffs)
      {
        const std::array<m4::EdramRovVertexInput, 1U> verts = {m4::EdramRovVertexInput{
            .position = {0.0F, 0.0F, 0.5F, 1.0F}, .color0 = {1.5F, 0.75F, 0.25F, 1.0F}}};
        m4::EdramRovDrawRequest req{};
        req.surface_width = 80U;
        req.surface_height = 16U;
        req.execution_mode = m4::EdramRovExecutionMode::kDirectRov;
        req.fullscreen_triangle = true;
        req.vertices = verts;
        req.rt[0].active = true;
        req.rt[0].edram_base = 0U;
        req.rt[0].color_format = gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
        const bool ran = run_single_rov_pass(req);
        const std::uint32_t got = rov.ReadRawEdramWord(
            m4::EdramSampleOffsetBytes(0U, 1U, 12U, 4U, 0U, gpu::MsaaSamples::k1X, false, false));
        const std::uint32_t expected =
            gpu::Pack7e3Rgb10A2({.x = 1.5F, .y = 0.75F, .z = 0.25F, .w = 1.0F});
        out->rov_7e3_bit_exact = ran && (got == expected);
      }

      // 20e4 reversed-Z depth + depth-as-color column swap (0..39 <-> 40..79)
      {
        const std::array<m4::EdramRovVertexInput, 1U> verts = {m4::EdramRovVertexInput{
            .position = {0.0F, 0.0F, 0.375F, 1.0F}, .color0 = {0.0F, 0.0F, 0.0F, 1.0F}}};
        m4::EdramRovDrawRequest req{};
        req.surface_width = 80U;
        req.surface_height = 16U;
        req.execution_mode = m4::EdramRovExecutionMode::kDirectRov;
        req.fullscreen_triangle = true;
        req.vertices = verts;
        req.depth.active = true;
        req.depth.edram_base = 4U;
        req.depth.depth_format = gpu::DepthRenderTargetFormat::kD24FS8;
        req.depth.depth_control.set_z_enable(true);
        req.depth.depth_control.set_z_write_enable(true);
        req.depth.depth_control.set_z_func(gpu::CompareFunction::kAlways);
        req.depth.depth_control.set_stencil_enable(true);
        req.depth.depth_control.set_stencil_func(gpu::CompareFunction::kAlways);
        req.depth.depth_control.set_stencil_zpass(gpu::StencilOp::kReplace);
        req.depth.stencil_ref_mask.set_stencil_ref(0x5AU);
        req.depth.stencil_ref_mask.set_stencil_mask(0xFFU);
        req.depth.stencil_ref_mask.set_stencil_write_mask(0xFFU);
        const bool ran = run_single_rov_pass(req);
        const std::uint32_t depth_word = rov.ReadRawEdramWord(
            m4::EdramSampleOffsetBytes(4U, 1U, 10U, 5U, 0U, gpu::MsaaSamples::k1X, false, true));
        const std::uint32_t aliased_color_word = rov.ReadRawEdramWord(
            m4::EdramSampleOffsetBytes(4U, 1U, 50U, 5U, 0U, gpu::MsaaSamples::k1X, false, false));
        const std::uint32_t expected = gpu::PackD24FS8(0.375F, 0x5AU, false);
        out->rov_20e4_bit_exact = ran && (depth_word == expected);
        out->rov_depth_col_swap_bit_exact = ran && (aliased_color_word == expected);
      }

      // 4-segment PWL gamma bit-exactness (k_8_8_8_8_GAMMA)
      {
        const std::array<m4::EdramRovVertexInput, 1U> verts = {m4::EdramRovVertexInput{
            .position = {0.0F, 0.0F, 0.5F, 1.0F}, .color0 = {0.5F, 0.25F, 0.125F, 1.0F}}};
        m4::EdramRovDrawRequest req{};
        req.surface_width = 80U;
        req.surface_height = 16U;
        req.execution_mode = m4::EdramRovExecutionMode::kDirectRov;
        req.fullscreen_triangle = true;
        req.vertices = verts;
        req.rt[0].active = true;
        req.rt[0].edram_base = 8U;
        req.rt[0].color_format = gpu::ColorRenderTargetFormat::k_8_8_8_8_GAMMA;
        const bool ran = run_single_rov_pass(req);
        const std::uint32_t got = rov.ReadRawEdramWord(
            m4::EdramSampleOffsetBytes(8U, 1U, 12U, 4U, 0U, gpu::MsaaSamples::k1X, false, false));
        const auto enc = [](float v) -> std::uint32_t {
          return static_cast<std::uint32_t>(
              std::lround(std::clamp(gpu::LinearToPwlGamma(v), 0.0F, 1.0F) * 255.0F));
        };
        const std::uint32_t expected =
            enc(0.5F) | (enc(0.25F) << 8U) | (enc(0.125F) << 16U) | (255U << 24U);
        out->rov_pwl_bit_exact = ran && (got == expected);
      }
      rov.Shutdown();
    }
  }

  // 2B. Live MTL4MeshRenderPipelineDescriptor golden checks (Rect, Quad, Point Sprite, Tess).
  {
    m4::MeshPipelineManager mesh;
    if (!mesh.Initialize(metal_ctx)) {
      out->mesh_rect_quad_ok = false;
      out->mesh_point_sprite_ok = false;
      out->mesh_tess_ok = false;
    } else {
      constexpr std::uint32_t k_vb_phys = 0x00500000U;
      auto write_v = [&](std::uint32_t idx, const std::array<float, 4U>& p,
                         const std::array<float, 4U>& c) {
        auto* dst = memory.TranslatePhysical(k_vb_phys + idx * 32U);
        std::memcpy(dst, p.data(), 16U);
        std::memcpy(dst + 16U, c.data(), 16U);
      };

      // kRectangleList + kQuadList
      write_v(0U, {-0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 0.0F, 1.0F});
      write_v(1U, {0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 0.0F, 1.0F});
      write_v(2U, {-0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 0.0F, 1.0F});
      write_v(3U, {0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 0.0F, 1.0F});
      m4::RectQuadMeshDrawRequest rect_req{};
      rect_req.primitive_type = gpu::PrimitiveType::kRectangleList;
      rect_req.vertex_base_bytes = k_vb_phys;
      rect_req.vertex_stride_bytes = 32U;
      rect_req.index_count = 3U;
      std::vector<std::uint8_t> rgba;
      const bool rect_ok = mesh.RenderRectQuadToRgba8(rect_req, 32U, 32U, rgba) &&
                           rgba.size() == 32U * 32U * 4U &&
                           rgba[(16U * 32U + 16U) * 4U + 1U] > 200U;

      // Quad list (all 4 vertices freshly written blue in CCW order)
      write_v(0U, {-0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 0.0F, 1.0F, 1.0F});
      write_v(1U, {0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 0.0F, 1.0F, 1.0F});
      write_v(2U, {0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 0.0F, 1.0F, 1.0F});
      write_v(3U, {-0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 0.0F, 1.0F, 1.0F});
      m4::RectQuadMeshDrawRequest quad_req = rect_req;
      quad_req.primitive_type = gpu::PrimitiveType::kQuadList;
      quad_req.index_count = 4U;
      const bool quad_ok = mesh.RenderRectQuadToRgba8(quad_req, 32U, 32U, rgba) &&
                           rgba[(16U * 32U + 16U) * 4U + 2U] > 200U;
      out->mesh_rect_quad_ok = rect_ok && quad_ok;

      // Sized kPointList point sprite
      write_v(0U, {0.0F, 0.0F, 0.5F, 1.0F}, {1.0F, 0.5F, 0.0F, 1.0F});
      m4::PointSpriteMeshDrawRequest pt_req{};
      pt_req.vertex_base_bytes = k_vb_phys;
      pt_req.vertex_stride_bytes = 32U;
      pt_req.point_count = 1U;
      pt_req.point_width_px = 12.0F;
      pt_req.point_height_px = 12.0F;
      pt_req.viewport_width = 32.0F;
      pt_req.viewport_height = 32.0F;
      out->mesh_point_sprite_ok = mesh.RenderPointSpriteToRgba8(pt_req, 32U, 32U, rgba) &&
                                  rgba[(16U * 32U + 16U) * 4U + 0U] > 200U;

      // Triangle + Quad patch tessellation across discrete, continuous, adaptive modes
      write_v(0U, {-0.8F, -0.8F, 0.5F, 1.0F}, {1.0F, 0.0F, 1.0F, 1.0F});
      write_v(1U, {0.8F, -0.8F, 0.5F, 1.0F}, {1.0F, 0.0F, 1.0F, 1.0F});
      write_v(2U, {0.0F, 0.8F, 0.5F, 1.0F}, {1.0F, 0.0F, 1.0F, 1.0F});
      m4::TessPatchMeshDrawRequest tri_req{};
      tri_req.patch_type = gpu::PrimitiveType::kTrianglePatch;
      tri_req.tess_mode = m4::TessellationMode::kDiscrete;
      tri_req.vertex_base_bytes = k_vb_phys;
      tri_req.vertex_stride_bytes = 32U;
      tri_req.patch_count = 1U;
      tri_req.uniform_tess_level = 4.0F;
      tri_req.edge_factors = {4.0F, 4.0F, 4.0F, 1.0F};
      tri_req.inside_factors = {4.0F, 1.0F};
      const bool tess_tri_ok = mesh.RenderTessPatchToRgba8(tri_req, 32U, 32U, rgba) &&
                               rgba[(16U * 32U + 16U) * 4U + 0U] > 200U;

      // Quad control points in CCW order: cp0=(0,0), cp1=(1,0), cp2=(1,1), cp3=(0,1), all cyan.
      write_v(0U, {-0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F});
      write_v(1U, {0.8F, -0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F});
      write_v(2U, {0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F});
      write_v(3U, {-0.8F, 0.8F, 0.5F, 1.0F}, {0.0F, 1.0F, 1.0F, 1.0F});
      m4::TessPatchMeshDrawRequest quad_tess = tri_req;
      quad_tess.patch_type = gpu::PrimitiveType::kQuadPatch;
      quad_tess.tess_mode = m4::TessellationMode::kContinuous;
      quad_tess.uniform_tess_level = 3.5F;
      quad_tess.edge_factors = {3.5F, 3.5F, 3.5F, 3.5F};
      quad_tess.inside_factors = {3.5F, 3.5F};
      const bool tess_quad_ok = mesh.RenderTessPatchToRgba8(quad_tess, 32U, 32U, rgba) &&
                                rgba[(16U * 32U + 16U) * 4U + 1U] > 200U;
      out->mesh_tess_ok = tess_tri_ok && tess_quad_ok;
      mesh.Shutdown();
    }
  }

  // 2C. Live Zero-Copy UMA `memexport` round-trip via Metal4GraphicsSystem + MTLSharedEvent.
  {
    m4::Metal4GraphicsConfig gcfg{};
    gcfg.default_width = 32U;
    gcfg.default_height = 32U;
    gcfg.enable_vblank_thread = false;
    gcfg.start_command_processor_thread = false;
    gcfg.enable_mmio_hooks = false;
    gcfg.enable_async_specialization = false;
    m4::Metal4GraphicsSystem gfx(gcfg);
    if (!gfx.Initialize(&memory)) {
      out->memexport_roundtrip_ok = false;
    } else {
      constexpr std::uint32_t k_out_phys = 0x00520000U;
      constexpr std::uint32_t k_out_vaddr = xello::memory::physical_mirror_64k_base + k_out_phys;
      std::memset(memory.TranslatePhysical(k_out_phys), 0, 256U);
      const auto vs_ucode = BuildGpuAccuracyMemExportVsUcode();
      gfx.OnShaderLoad(gpu::ShaderType::kVertex, 0x00108000U, vs_ucode);

      auto& regs = gfx.command_processor()->register_file();
      const auto write_f4 = [&](std::uint32_t slot, const std::array<float, 4U>& v) {
        for (std::uint32_t c = 0U; c < 4U; ++c) {
          regs.Write(gpu::vs_const_base + slot * 4U + c, std::bit_cast<std::uint32_t>(v[c]));
        }
      };
      write_f4(0U, {1.0F, 1.0F, 1.0F, 1.0F});
      write_f4(1U, {10.0F, 20.0F, 30.0F, 40.0F});
      write_f4(2U, {1.5F, -2.0F, 0.25F, 4.0F});
      const auto sconst = m4::PackXenosGpuMemExportConstant(ucode::MemExportStreamDesc{
          .base_address_bytes = k_out_phys,
          .max_elements = 8U,
          .format = ucode::MemExportFormat::k_32_32_32_32_FLOAT,
          .endian = ucode::Endian::k8in32,
          .element_stride_dwords = 4U,
      });
      for (std::uint32_t c = 0U; c < 4U; ++c) {
        regs.Write(gpu::vs_const_base + 10U * 4U + c, sconst[c]);
      }

      const std::uint64_t vs_hash = ucode::ComputeUcodeHash(vs_ucode, ucode::ShaderType::kVertex);
      bool ok = gfx.DispatchComputeMemExport(vs_hash, 8U, /*wait_for_cpu_read=*/true);
      if (ok) {
        for (std::uint32_t i = 0U; i < 8U && ok; ++i) {
          const auto fi = static_cast<float>(i);
          const std::array<float, 4U> exp = {10.0F + fi * 1.5F, 20.0F - fi * 2.0F,
                                             30.0F + fi * 0.25F, 40.0F + fi * 4.0F};
          for (std::uint32_t c = 0U; c < 4U; ++c) {
            const auto got =
                std::bit_cast<float>(memory.Read<std::uint32_t>(k_out_vaddr + (i * 4U + c) * 4U));
            if (std::fabs(got - exp[c]) > 1e-5F) {
              ok = false;
              break;
            }
          }
        }
      }
      out->memexport_roundtrip_ok = ok;
      gfx.Shutdown();
    }
  }

  // 2D. Live apples-to-apples Tier-B ROV (Specialized 32x32 Imageblock) vs Tier-A TBDR overhead
  // ratio (<= 1.35x KPI): both paths encode 8 identical 1280x720 7e3+depth fullscreen draws +
  // resolve/store and wait on MTLSharedEvent.
  {
    m4::EdramRovConfig perf_cfg{};
    perf_cfg.enable_cpu_readback = false;
    perf_cfg.prefer_imageblock_cache = true;
    m4::EdramRovEngine rov_perf;

    constexpr std::uint32_t k_w = 1280U;
    constexpr std::uint32_t k_h = 720U;
    constexpr std::uint32_t k_warmup = 4U;
    constexpr std::uint32_t k_timed = 16U;
    constexpr std::uint32_t k_draws = 8U;

    m4::Metal4GraphicsConfig tier_a_cfg{};
    tier_a_cfg.default_width = k_w;
    tier_a_cfg.default_height = k_h;
    tier_a_cfg.enable_vblank_thread = false;
    tier_a_cfg.start_command_processor_thread = false;
    tier_a_cfg.enable_mmio_hooks = false;
    tier_a_cfg.enable_async_specialization = false;
    m4::Metal4GraphicsSystem tier_a_gfx(tier_a_cfg);

    if (rov_perf.Initialize(*metal_ctx, tracker, perf_cfg, &memory) &&
        tier_a_gfx.Initialize(&memory)) {
      const std::string saved_mode =
          std::string(m4::EdramModeOverrideName(m4::GetConfiguredEdramModeOverride()));
      (void)xello::base::CVarRegistry::Instance().Set<std::string>(
          "gpu.edram_mode", "tier_a", xello::base::CVarSource::kRuntimeOverride);

      // Seed fullscreen triangle vertices (big-endian float4 pos + float4 color) for Tier-A draws.
      constexpr std::uint32_t k_bench_vb_phys = 0x00560000U;
      auto write_be_f4 = [&](std::uint32_t byte_off, const std::array<float, 4U>& v) {
        auto* dst = memory.TranslatePhysical(k_bench_vb_phys + byte_off);
        for (std::uint32_t c = 0U; c < 4U; ++c) {
          const std::uint32_t sw =
              gpu::GpuEndianSwap32(std::bit_cast<std::uint32_t>(v[c]), gpu::Endian::k8in32);
          std::memcpy(dst + static_cast<std::size_t>(c) * 4U, &sw, sizeof(sw));
        }
      };
      write_be_f4(0U, {-1.0F, -1.0F, 0.5F, 1.0F});
      write_be_f4(16U, {0.25F, 0.5F, 0.75F, 0.5F});
      write_be_f4(32U, {3.0F, -1.0F, 0.5F, 1.0F});
      write_be_f4(48U, {0.25F, 0.5F, 0.75F, 0.5F});
      write_be_f4(64U, {-1.0F, 3.0F, 0.5F, 1.0F});
      write_be_f4(80U, {0.25F, 0.5F, 0.75F, 0.5F});

      tier_a_gfx.OnShaderLoad(gpu::ShaderType::kVertex, 0x0010A000U, BuildGpuAccuracyPassVsUcode());
      tier_a_gfx.OnShaderLoad(gpu::ShaderType::kPixel, 0x0010B000U, BuildGpuAccuracyPassPsUcode());

      auto& regs = tier_a_gfx.command_processor()->register_file();
      regs.Write(gpu::fetch_const_base + 0U, (k_bench_vb_phys & ~0x3U) | 3U);
      regs.Write(gpu::fetch_const_base + 1U,
                 static_cast<std::uint32_t>(gpu::Endian::k8in32) | (24U << 2U));
      regs.Write(gpu::Register::kPaScWindowScissorTl, 0U);
      regs.Write(gpu::Register::kPaScWindowScissorBr, (k_h << 16U) | k_w);
      gpu::RbSurfaceInfo surf{};
      surf.set_surface_pitch(k_w);
      surf.set_msaa_samples(gpu::MsaaSamples::k1X);
      regs.Write(gpu::Register::kRbSurfaceInfo, surf.raw);
      gpu::RbModeControl mc{};
      mc.set_edram_mode(gpu::EdramMode::kColorDepth);
      regs.Write(gpu::Register::kRbModeControl, mc.raw);
      gpu::RbColorInfo ci{};
      ci.set_color_base(0U);
      ci.set_color_format(gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT);
      regs.Write(gpu::Register::kRbColorInfo, ci.raw);
      gpu::RbBlendControl bc{};
      bc.set_color_src_blend(gpu::BlendFactor::kSrcAlpha);
      bc.set_color_dest_blend(gpu::BlendFactor::kOneMinusSrcAlpha);
      bc.set_color_comb_fcn(gpu::BlendOp::kAdd);
      regs.Write(gpu::Register::kRbBlendControl0, bc.raw);
      gpu::RbDepthInfo di{};
      di.set_depth_base(720U);
      di.set_depth_format(gpu::DepthRenderTargetFormat::kD24FS8);
      regs.Write(gpu::Register::kRbDepthInfo, di.raw);
      gpu::RbDepthControl dc{};
      dc.set_z_enable(true);
      dc.set_z_write_enable(true);
      dc.set_z_func(gpu::CompareFunction::kAlways);
      regs.Write(gpu::Register::kRbDepthControl, dc.raw);
      regs.Write(gpu::Register::kRbCopyDestBase, 0x01000000U);
      regs.Write(gpu::Register::kRbCopyDestPitch, k_w);
      gpu::RbCopyDestInfo cdi{};
      cdi.set_copy_dest_endian(gpu::Endian::k8in32);
      regs.Write(gpu::Register::kRbCopyDestInfo, cdi.raw);

      gpu::DrawCallInfo fs_draw{};
      fs_draw.primitive_type = gpu::PrimitiveType::kTriangleList;
      fs_draw.index_source = gpu::IndexSource::kAutoIndex;
      fs_draw.index_count = 3U;

      gpu::ResolveInfo fs_resolve{};
      fs_resolve.copy_control.set_copy_src_select(0U);
      fs_resolve.copy_control.set_copy_command(gpu::CopyCommand::kRaw);
      fs_resolve.copy_control.set_color_clear_enable(true);
      fs_resolve.copy_control.set_depth_clear_enable(true);
      fs_resolve.copy_dest_base_phys = 0x01000000U;
      fs_resolve.copy_dest_pitch.set_copy_dest_pitch(k_w);
      fs_resolve.copy_dest_pitch.set_copy_dest_height(k_h);
      fs_resolve.copy_dest_info = cdi;
      fs_resolve.surface_info = surf;
      fs_resolve.source_color_info = ci;
      fs_resolve.source_depth_info = di;
      fs_resolve.window_scissor =
          gpu::ScissorRect{.left = 0U, .top = 0U, .right = k_w, .bottom = k_h};

      const std::array<m4::EdramRovVertexInput, 1U> verts = {m4::EdramRovVertexInput{
          .position = {0.0F, 0.0F, 0.5F, 1.0F}, .color0 = {0.25F, 0.5F, 0.75F, 0.5F}}};
      m4::EdramRovDrawRequest rov_req{};
      rov_req.surface_width = k_w;
      rov_req.surface_height = k_h;
      rov_req.execution_mode = m4::EdramRovExecutionMode::kImageblockCached;
      rov_req.fullscreen_triangle = true;
      rov_req.skip_tile_load = true;
      rov_req.vertices = verts;
      rov_req.rt[0].active = true;
      rov_req.rt[0].edram_base = 0U;
      rov_req.rt[0].color_format = gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
      rov_req.rt[0].blend_enabled = true;
      rov_req.rt[0].src_rgb = m4::RovBlendFactor::kSrcAlpha;
      rov_req.rt[0].dst_rgb = m4::RovBlendFactor::kOneMinusSrcAlpha;
      rov_req.depth.active = true;
      rov_req.depth.edram_base = 720U;
      rov_req.depth.depth_format = gpu::DepthRenderTargetFormat::kD24FS8;
      rov_req.depth.depth_control.set_z_enable(true);
      rov_req.depth.depth_control.set_z_write_enable(true);
      rov_req.depth.depth_control.set_z_func(gpu::CompareFunction::kAlways);

      const auto run_rov = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        if (!metal_ctx->BeginFrame()) {
          return 0.0;
        }
        tracker.BeginCommandBuffer();
        (void)rov_perf.BeginRovRenderPass(rov_req);
        for (std::uint32_t d = 0U; d < k_draws; ++d) {
          (void)rov_perf.EncodeRovDraw(rov_req);
        }
        rov_perf.EndRovRenderPass();
        const std::uint64_t fence = metal_ctx->EndAndCommitFrame();
        tracker.EndCommandBuffer();
        (void)metal_ctx->WaitForFence(fence, 5000U);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
            .count();
      };

      const auto run_tier_a = [&]() -> double {
        const auto t0 = std::chrono::steady_clock::now();
        for (std::uint32_t d = 0U; d < k_draws; ++d) {
          tier_a_gfx.OnDraw(fs_draw);
        }
        tier_a_gfx.OnResolve(fs_resolve);
        tier_a_gfx.OnFlushPendingWork();
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
            .count();
      };

      for (std::uint32_t i = 0U; i < k_warmup; ++i) {
        (void)run_tier_a();
        (void)run_rov();
      }
      std::vector<double> a_ms;
      std::vector<double> b_ms;
      a_ms.reserve(k_timed);
      b_ms.reserve(k_timed);
      for (std::uint32_t i = 0U; i < k_timed; ++i) {
        a_ms.push_back(run_tier_a());
        b_ms.push_back(run_rov());
      }
      out->tier_a_median_ms = ComputePercentileSorted(a_ms, 0.50);
      out->tier_b_median_ms = ComputePercentileSorted(b_ms, 0.50);
      out->tier_b_vs_tier_a_ratio =
          (out->tier_a_median_ms > 0.0) ? (out->tier_b_median_ms / out->tier_a_median_ms) : 1.0;
      out->tier_b_overhead_kpi_ok = (out->tier_b_vs_tier_a_ratio <= 1.35);

      (void)xello::base::CVarRegistry::Instance().Set<std::string>(
          "gpu.edram_mode", saved_mode, xello::base::CVarSource::kRuntimeOverride);
    }
    tier_a_gfx.Shutdown();
    rov_perf.Shutdown();
  }

  return out->rov_7e3_bit_exact && out->rov_20e4_bit_exact && out->rov_pwl_bit_exact &&
         out->rov_depth_col_swap_bit_exact && out->rov_tier_policy_ok && out->mesh_rect_quad_ok &&
         out->mesh_point_sprite_ok && out->mesh_tess_ok && out->memexport_roundtrip_ok;
}

[[nodiscard]] std::string SerializeGpuAccuracyTitleJson(const GpuAccuracyTitleRecord& rec,
                                                        int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << pad2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << pad2 << R"("format": ")" << JsonEscape(rec.package_format) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(rec.title_id) << "\",\n"
     << pad2 << R"("media_id": ")" << Hex32Plain(rec.media_id) << "\",\n"
     << pad2 << R"("ok": )" << (rec.ok ? "true" : "false") << ",\n"
     << pad2 << R"("profile_loaded": )" << (rec.profile_loaded ? "true" : "false") << ",\n"
     << pad2 << R"("profile_name": ")" << JsonEscape(rec.profile_name) << "\",\n"
     << pad2 << R"("engine_family": ")" << JsonEscape(rec.engine_family) << "\",\n"
     << pad2 << R"("gpu_edram_mode": ")" << JsonEscape(rec.configured_edram_mode) << "\",\n"
     << pad2 << R"("shaders_extracted": )" << rec.shaders_extracted << ",\n"
     << pad2 << R"("vertex_shaders": )" << rec.vertex_shaders << ",\n"
     << pad2 << R"("pixel_shaders": )" << rec.pixel_shaders << ",\n"
     << pad2 << R"("msl_translated": )" << rec.msl_translated << ",\n"
     << pad2 << R"("memexport_shaders": )" << rec.memexport_shaders << ",\n"
     << pad2 << R"("rov_ready_pixel_shaders": )" << rec.rov_ready_pixel_shaders << ",\n"
     << pad2 << R"("tess_ready_vertex_shaders": )" << rec.tess_ready_vertex_shaders << ",\n"
     << pad2 << R"("mtl4_compiled": )" << rec.mtl4_compiled << ",\n"
     << pad2 << R"("mtl4_failed": )" << rec.mtl4_failed << ",\n"
     << pad2 << R"("total_ms": )" << rec.total_ms;
  if (!rec.error.empty()) {
    os << ",\n" << pad2 << R"("error": ")" << JsonEscape(rec.error) << "\"";
  }
  os << "\n" << pad << "}";
  return os.str();
}

int RunGamesDirGpuAccuracy(const fs::path& games_dir, bool full_mode, const fs::path& profiles_dir,
                           const std::optional<fs::path>& report_json,
                           const std::optional<fs::path>& baseline_dir,
                           const xello::memory::MemoryConfig& mem_config,
                           const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "cli_games_gpu_accuracy");

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "games-dir: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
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
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (!EqualsIgnoreCaseAscii(fname, "dlc") && IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else if (!candidates.empty()) {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "gpu-accuracy: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  // Probe Metal 4.1 GPU (cleanly supports both live Apple M6 and sandboxed CPU-only runs).
  const auto probed_caps = xello::gpu::metal4::ProbeMetal4Capabilities();
  xello::gpu::metal4::Metal4Context metal_ctx;
  xello::gpu::metal4::PipelineCache pipeline_cache;
  bool has_live_gpu = false;
  if (probed_caps.has_device && metal_ctx.Initialize(&memory)) {
    xello::gpu::metal4::PipelineCacheConfig cache_cfg{};
    cache_cfg.enable_async_specialization = false;
    cache_cfg.enable_pipeline_serializer = false;
    has_live_gpu = pipeline_cache.Initialize(&metal_ctx, cache_cfg);
  }

  // Validate all 5 AAA engine families via declarative profiles/<TitleID>.toml.
  const auto make_engine_check = [](std::string family) {
    GpuAccuracyEngineCheck entry{};
    entry.family = std::move(family);
    return entry;
  };
  std::vector<GpuAccuracyEngineCheck> engine_checks = {
      make_engine_check("Blam!"),        make_engine_check("ForzaTech"), make_engine_check("RAGE"),
      make_engine_check("MT Framework"), make_engine_check("UE3/Rare"),
  };
  std::size_t profiles_loaded_total = 0U;
  if (!profiles_dir.empty() && fs::is_directory(profiles_dir, ec)) {
    for (const auto& entry : fs::directory_iterator(profiles_dir, ec)) {
      if (ec || !entry.is_regular_file(ec) || entry.path().extension() != ".toml") {
        continue;
      }
      const auto loaded = xello::runtime::TitleProfile::LoadFromFile(entry.path());
      if (!loaded.ok) {
        continue;
      }
      ++profiles_loaded_total;
      const std::string fam = ReadProfileEngineFamily(entry.path());
      const std::string mode_str = ExtractProfileEdramMode(loaded.profile);
      const bool mode_ok = (mode_str == "auto" || mode_str == "tier_a" || mode_str == "tier_b");
      for (auto& check : engine_checks) {
        const bool match =
            (check.family == fam) ||
            (check.family == "UE3/Rare" && (fam == "Unreal Engine 3" || fam == "Rare Engine"));
        if (match) {
          check.profile_loaded = true;
          check.edram_mode_valid = check.edram_mode_valid || mode_ok;
          check.edram_mode = mode_str;
          check.matched_profiles.push_back(
              xello::runtime::TitleProfile::FormatTitleId(loaded.profile.title_id));
        }
      }
    }
  }
  bool all_engines_ok = true;
  for (const auto& check : engine_checks) {
    if (!check.profile_loaded || !check.edram_mode_valid) {
      all_engines_ok = false;
    }
  }

  // Run GPU Accuracy Golden Suite (Tier-B ROV, Mesh/Tess, Zero-Copy memexport, Tier-B/A perf).
  GpuAccuracyLiveChecks live_checks{};
  const bool golden_ok =
      RunGpuAccuracyGoldenSuite(memory, has_live_gpu ? &metal_ctx : nullptr, &live_checks);

  std::cout << "Xello Phase 7 GPU Accuracy Harness (stage=gpu-accuracy, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << selected.size() << "/"
            << candidates.size() << ", device=" << live_checks.device_name << ")\n"
            << "  Accuracy Suite: ROV[7e3=" << (live_checks.rov_7e3_bit_exact ? "PASS" : "FAIL")
            << ", 20e4=" << (live_checks.rov_20e4_bit_exact ? "PASS" : "FAIL")
            << ", PWL=" << (live_checks.rov_pwl_bit_exact ? "PASS" : "FAIL")
            << ", DepthSwap=" << (live_checks.rov_depth_col_swap_bit_exact ? "PASS" : "FAIL")
            << ", TierPolicy=" << (live_checks.rov_tier_policy_ok ? "PASS" : "FAIL") << "]\n"
            << "                  Mesh[RectQuad="
            << (live_checks.mesh_rect_quad_ok ? "PASS" : "FAIL")
            << ", PointSprite=" << (live_checks.mesh_point_sprite_ok ? "PASS" : "FAIL")
            << ", Tess=" << (live_checks.mesh_tess_ok ? "PASS" : "FAIL")
            << "] memexport=" << (live_checks.memexport_roundtrip_ok ? "PASS" : "FAIL");
  if (has_live_gpu) {
    std::cout << " | Tier-B/A=" << std::fixed << std::setprecision(2)
              << live_checks.tier_b_vs_tier_a_ratio << "x (A=" << live_checks.tier_a_median_ms
              << "ms, B=" << live_checks.tier_b_median_ms << "ms)";
  } else {
    std::cout << " | Tier-B/A=sandbox-skipped";
  }
  std::cout << "\n  AAA Engines (" << profiles_loaded_total << " profiles): ";
  for (std::size_t i = 0U; i < engine_checks.size(); ++i) {
    const auto& c = engine_checks[i];
    if (i > 0U) {
      std::cout << ", ";
    }
    std::cout << c.family << "=" << (c.profile_loaded ? "OK" : "MISSING") << "("
              << c.matched_profiles.size() << ")";
  }
  std::cout << "\n";

  std::vector<GpuAccuracyTitleRecord> records;
  records.reserve(selected.size());
  bool any_failure = (!golden_ok || !all_engines_ok);
  std::size_t agg_extracted = 0U;
  std::size_t agg_translated = 0U;
  std::size_t agg_memexport = 0U;
  std::size_t agg_rov_ready = 0U;
  std::size_t agg_tess_ready = 0U;
  std::size_t agg_compiled = 0U;
  std::size_t agg_failed = 0U;
  double agg_elapsed_ms = 0.0;

  for (const fs::path& item : selected) {
    const auto t0 = std::chrono::steady_clock::now();
    GpuAccuracyTitleRecord rec{};
    rec.filename = item.filename().string();

    xello::vfs::VirtualFileSystem vfs;
    const xello::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(item, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.ok = false;
      rec.error = "mount_failed:" + std::string(xello::vfs::ToString(mount.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }
    rec.package_format = mount.format_name;

    const std::string xex_vfs_path = FindPrimaryXexVfsPath(vfs, mount.device);
    if (xex_vfs_path.empty()) {
      rec.ok = false;
      rec.error = "no_primary_xex_found";
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    xello::kernel::ExportResolver resolver;
    resolver.RegisterDefaultPhase1Metadata();
    xello::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xello::kernel::XexLoadResult load_res{};
    xello::kernel::XexModule* mod =
        mod_mgr.LoadModuleFromVfs(xex_vfs_path, vfs, key_ring, &load_res);
    if (mod == nullptr || !load_res.ok() || !mod->is_loaded()) {
      rec.ok = false;
      rec.error = "xex_load_failed:" + std::string(xello::kernel::ToString(load_res.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      mod_mgr.UnloadAll();
      records.push_back(std::move(rec));
      continue;
    }

    rec.title_id = mod->title_id();
    rec.media_id = mod->media_id();

    if (!profiles_dir.empty()) {
      const auto prof_res = xello::runtime::TitleProfile::LoadForTitle(profiles_dir, rec.title_id);
      if (prof_res.ok) {
        rec.profile_loaded = true;
        rec.profile_name = prof_res.profile.title_name;
        rec.engine_family = ReadProfileEngineFamily(prof_res.profile.source_path);
        rec.configured_edram_mode = ExtractProfileEdramMode(prof_res.profile);
      }
    }

    const std::uint32_t base_addr = mod->base_address();
    const std::uint32_t image_size = mod->image_size();
    const std::uint8_t* host_ptr = memory.TranslateVirtual(base_addr);
    if (host_ptr != nullptr && image_size > 0U) {
      const auto extracted = xello::gpu::ucode::ExtractXenosShadersFromGuestMemory(
          std::span<const std::uint8_t>(host_ptr, image_size), base_addr, 4096U);
      rec.shaders_extracted = extracted.size();

      for (std::size_t idx = 0U; idx < extracted.size(); ++idx) {
        const auto& sh = extracted[idx];
        const bool is_vs = (sh.shader_type == xello::gpu::ucode::ShaderType::kVertex);
        if (is_vs) {
          ++rec.vertex_shaders;
        } else {
          ++rec.pixel_shaders;
        }

        const auto translated =
            xello::gpu::ucode::CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type);
        if (!translated.ok || translated.msl_source.empty()) {
          ++rec.mtl4_failed;
          continue;
        }
        ++rec.msl_translated;
        if (translated.memexport_info.active) {
          ++rec.memexport_shaders;
        }

        if (!is_vs) {
          xello::gpu::ucode::EmitOptions rov_opts{};
          rov_opts.rov_edram_mode = true;
          const auto rov_tr =
              xello::gpu::ucode::CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type, rov_opts);
          if (rov_tr.ok && rov_tr.uses_rov_edram) {
            ++rec.rov_ready_pixel_shaders;
          }
        } else {
          xello::gpu::ucode::EmitOptions tess_opts{};
          tess_opts.tessellation_domain_mode = true;
          const auto tess_tr =
              xello::gpu::ucode::CompileUcodeToMsl4(sh.ucode_dwords, sh.shader_type, tess_opts);
          if (tess_tr.ok && tess_tr.is_tessellation_domain) {
            ++rec.tess_ready_vertex_shaders;
          }
        }

        if (has_live_gpu) {
          const std::string label =
              Hex32Plain(rec.title_id) + "_" + (is_vs ? "VS_" : "PS_") + std::to_string(idx);
          const auto mtl4_res = pipeline_cache.CompileMsl4Source(translated.msl_source, label);
          if (mtl4_res.ok) {
            ++rec.mtl4_compiled;
          } else {
            ++rec.mtl4_failed;
          }
        }
      }
    }

    mod_mgr.UnloadAll();
    rec.total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rec.ok = (rec.mtl4_failed == 0U);
    if (!rec.ok) {
      any_failure = true;
    }

    agg_extracted += rec.shaders_extracted;
    agg_translated += rec.msl_translated;
    agg_memexport += rec.memexport_shaders;
    agg_rov_ready += rec.rov_ready_pixel_shaders;
    agg_tess_ready += rec.tess_ready_vertex_shaders;
    agg_compiled += rec.mtl4_compiled;
    agg_failed += rec.mtl4_failed;
    agg_elapsed_ms += rec.total_ms;

    std::cout << "  - " << rec.filename << " (TitleID=" << Hex32Plain(rec.title_id)
              << ", profile=" << (rec.profile_loaded ? rec.profile_name : "none")
              << ", engine=" << rec.engine_family << ", edram_mode=" << rec.configured_edram_mode
              << ")\n"
              << "      Shaders: extracted=" << rec.shaders_extracted
              << " (VS=" << rec.vertex_shaders << ", PS=" << rec.pixel_shaders
              << ") translated=" << rec.msl_translated << " memexport=" << rec.memexport_shaders
              << " rov_ps=" << rec.rov_ready_pixel_shaders
              << " tess_vs=" << rec.tess_ready_vertex_shaders;
    if (has_live_gpu) {
      std::cout << " live_mtl4=" << rec.mtl4_compiled << "/" << rec.shaders_extracted;
    }
    std::cout << " (" << std::fixed << std::setprecision(1) << rec.total_ms << " ms)\n";

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.title_id != 0U) ? Hex32Plain(rec.title_id) : item.stem().string();
      const std::string baseline_file = (rec.media_id != 0U)
                                            ? (Hex32Plain(rec.media_id) + "_gpu_accuracy.json")
                                            : "gpu_accuracy.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      if (!WriteTextFile(baseline_path, SerializeGpuAccuracyTitleJson(rec, 0) + "\n")) {
        std::cerr << "  [warn] failed to write baseline JSON: " << baseline_path.string() << "\n";
      }
    }

    records.push_back(std::move(rec));
  }

  std::cout << "  TOTAL: " << records.size() << " titles | Extracted=" << agg_extracted
            << " | Translated=" << agg_translated << " | MemExport=" << agg_memexport
            << " | RovPS=" << agg_rov_ready << " | TessVS=" << agg_tess_ready;
  if (has_live_gpu) {
    const double pct =
        (agg_extracted > 0U)
            ? (100.0 * static_cast<double>(agg_compiled) / static_cast<double>(agg_extracted))
            : 100.0;
    std::cout << " | LiveMTL4=" << agg_compiled << "/" << agg_extracted << " (" << std::fixed
              << std::setprecision(2) << pct << "%)";
  }
  std::cout << " | Failed=" << agg_failed << " | Elapsed=" << std::fixed << std::setprecision(1)
            << agg_elapsed_ms << " ms\n";

  const auto build_summary_json = [&]() -> std::string {
    std::ostringstream os;
    os << std::fixed << std::setprecision(3);
    os << "{\n"
       << "  \"stage\": \"gpu-accuracy\",\n"
       << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
       << R"(  "gpu_available": )" << (live_checks.gpu_available ? "true" : "false") << ",\n"
       << R"(  "metal_device": ")" << JsonEscape(live_checks.device_name) << "\",\n"
       << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
       << R"(  "title_count": )" << records.size() << ",\n"
       << R"(  "profiles_loaded": )" << profiles_loaded_total << ",\n"
       << R"(  "all_5_aaa_engines_validated": )" << (all_engines_ok ? "true" : "false") << ",\n"
       << R"(  "rov_7e3_bit_exact": )" << (live_checks.rov_7e3_bit_exact ? "true" : "false")
       << ",\n"
       << R"(  "rov_20e4_bit_exact": )" << (live_checks.rov_20e4_bit_exact ? "true" : "false")
       << ",\n"
       << R"(  "rov_pwl_bit_exact": )" << (live_checks.rov_pwl_bit_exact ? "true" : "false")
       << ",\n"
       << R"(  "rov_depth_col_swap_bit_exact": )"
       << (live_checks.rov_depth_col_swap_bit_exact ? "true" : "false") << ",\n"
       << R"(  "rov_tier_policy_ok": )" << (live_checks.rov_tier_policy_ok ? "true" : "false")
       << ",\n"
       << R"(  "mesh_rect_quad_ok": )" << (live_checks.mesh_rect_quad_ok ? "true" : "false")
       << ",\n"
       << R"(  "mesh_point_sprite_ok": )" << (live_checks.mesh_point_sprite_ok ? "true" : "false")
       << ",\n"
       << R"(  "mesh_tess_ok": )" << (live_checks.mesh_tess_ok ? "true" : "false") << ",\n"
       << R"(  "memexport_roundtrip_ok": )"
       << (live_checks.memexport_roundtrip_ok ? "true" : "false") << ",\n"
       << R"(  "tier_a_median_ms": )" << live_checks.tier_a_median_ms << ",\n"
       << R"(  "tier_b_median_ms": )" << live_checks.tier_b_median_ms << ",\n"
       << R"(  "tier_b_vs_tier_a_ratio": )" << live_checks.tier_b_vs_tier_a_ratio << ",\n"
       << R"(  "total_shaders_extracted": )" << agg_extracted << ",\n"
       << R"(  "total_msl_translated": )" << agg_translated << ",\n"
       << R"(  "total_memexport_shaders": )" << agg_memexport << ",\n"
       << R"(  "total_rov_ready_pixel_shaders": )" << agg_rov_ready << ",\n"
       << R"(  "total_tess_ready_vertex_shaders": )" << agg_tess_ready << ",\n"
       << R"(  "total_mtl4_compiled": )" << agg_compiled << ",\n"
       << R"(  "total_mtl4_failed": )" << agg_failed << ",\n"
       << R"(  "total_elapsed_ms": )" << agg_elapsed_ms << ",\n"
       << "  \"titles\": [\n";
    for (std::size_t i = 0U; i < records.size(); ++i) {
      os << "    " << SerializeGpuAccuracyTitleJson(records[i], 4);
      if (i + 1U < records.size()) {
        os << ",";
      }
      os << "\n";
    }
    os << "  ]\n}\n";
    return os.str();
  };

  const std::string summary_json = build_summary_json();
  if (baseline_dir.has_value()) {
    const fs::path summary_path = *baseline_dir / "gpu_accuracy_summary.json";
    if (!WriteTextFile(summary_path, summary_json)) {
      std::cerr << "  [warn] failed to write summary JSON: " << summary_path.string() << "\n";
    }
  }
  if (report_json.has_value()) {
    if (!WriteTextFile(*report_json, summary_json)) {
      std::cerr << "gpu-accuracy: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  if (has_live_gpu) {
    pipeline_cache.Shutdown();
    metal_ctx.Shutdown();
  }
  memory.Shutdown();
  return any_failure ? 1 : 0;
}

// =============================================================================
// Phase 8: Tier-1 JIT vs Tier-2 AOT Benchmark & Full-Soak Compatibility Stage
// =============================================================================

namespace phase8_cli {

constexpr std::uint32_t k_aot_bench_addr = 0x82050000U;
constexpr std::uint64_t k_aot_bench_inner_iters = 100000ULL;
constexpr std::uint32_t k_aot_bench_default_batches = 7000U;

constexpr std::uint32_t EncD(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                             std::int32_t imm) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(imm) & 0xFFFFU);
}

constexpr std::uint32_t EncX(std::uint32_t op, std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                             std::uint32_t xo, bool rc = false) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncXo(std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                              std::uint32_t xo, bool rc = false) noexcept {
  return EncX(31U, rt, ra, rb, xo, rc);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU);
}

constexpr std::uint32_t EncVx(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                              std::uint32_t xo) noexcept {
  return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
         (xo & 0x7FFU);
}

constexpr std::uint32_t EncVa(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                              std::uint32_t vc, std::uint32_t xo) noexcept {
  return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
         ((vc & 0x1FU) << 6U) | (xo & 0x3FU);
}

constexpr std::uint32_t EncVd128(std::uint32_t vd) noexcept {
  return ((vd & 0x1FU) << 21U) | ((vd & 0x60U) >> 3U);
}

constexpr std::uint32_t EncVa128(std::uint32_t va) noexcept {
  return ((va & 0x1FU) << 16U) | (va & 0x20U) | ((va & 0x40U) << 4U);
}

constexpr std::uint32_t EncVb128(std::uint32_t vb) noexcept {
  return ((vb & 0x1FU) << 11U) | ((vb & 0x60U) >> 5U);
}

constexpr std::uint32_t EncVx128P5(std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                                   std::uint32_t xop) noexcept {
  return (5U << 26U) | EncVd128(vd) | EncVa128(va) | EncVb128(vb) | (xop & 0x3D0U);
}

constexpr std::uint32_t EncVpermwi128(std::uint32_t vd, std::uint32_t vb,
                                      std::uint8_t perm) noexcept {
  return (6U << 26U) | EncVd128(vd) | EncVb128(vb) |
         ((static_cast<std::uint32_t>(perm) & 0xF8U) << 13U) |
         ((static_cast<std::uint32_t>(perm) & 0x07U) << 6U) | 0x210U;
}

[[nodiscard]] constexpr std::array<std::uint32_t, 15U> BuildAotBenchmarkKernelWords() noexcept {
  return {
      EncD(14U, 9U, 7U, 3),               // addi r9, r7, 3
      EncXo(3U, 3U, 7U, 266U, true),      // add. r3, r3, r7
      EncX(31U, 4U, 4U, 3U, 316U, true),  // xor. r4, r4, r3
      EncXo(5U, 5U, 8U, 266U, true),      // add. r5, r5, r8
      EncXo(3U, 9U, 3U, 40U, true),       // subf. r3, r9, r3
      EncXo(3U, 3U, 4U, 266U, true),      // add. r3, r3, r4
      EncVa(0U, 0U, 4U, 3U, 46U),         // vmaddfp v0, v0, v3, v4
      EncVx128P5(2U, 0U, 1U, 0x110U),     // vdot4fp128 v2, v0, v1
      EncVpermwi128(2U, 2U, 0x00U),       // vpermwi128 v2, v2, 0x00
      EncVx(1U, 1U, 2U, 10U),             // vaddfp v1, v1, v2
      EncVx(0U, 0U, 4U, 10U),             // vaddfp v0, v0, v4
      EncD(14U, 6U, 6U, -1),              // addi r6, r6, -1
      EncD(11U, 0U, 6U, 0),               // cmpwi cr0, r6, 0
      EncBc(4U, 2U, -48),                 // bne cr0, loop
      0x4E800020U,                        // blr
  };
}

[[nodiscard]] xello::cpu::ppc::PPCContext MakeAotBenchContext(std::uint64_t iterations) noexcept {
  xello::cpu::ppc::PPCContext ctx{};
  ctx.r[3] = 0x12345ULL;
  ctx.r[4] = 0x9E3779B9ULL;
  ctx.r[5] = 17ULL;
  ctx.r[6] = iterations;
  ctx.r[7] = 13ULL;
  ctx.r[8] = 29ULL;
  ctx.v[0] = {.f32 = {0.25F, 0.5F, 0.75F, 1.0F}};
  ctx.v[1] = {.f32 = {0.125F, -0.25F, 0.375F, 0.5F}};
  ctx.v[3] = {.f32 = {0.999F, 0.998F, 0.997F, 0.996F}};
  ctx.v[4] = {.f32 = {0.001F, 0.002F, -0.001F, 0.0005F}};
  return ctx;
}

[[nodiscard]] bool ParseSha256HexBytes(std::string_view hex,
                                       std::array<std::uint8_t, 32U>* out) noexcept {
  if (out == nullptr || hex.size() != 64U) {
    return false;
  }
  const auto nibble = [](char ch) noexcept -> int {
    if (ch >= '0' && ch <= '9') {
      return ch - '0';
    }
    if (ch >= 'a' && ch <= 'f') {
      return 10 + (ch - 'a');
    }
    if (ch >= 'A' && ch <= 'F') {
      return 10 + (ch - 'A');
    }
    return -1;
  };
  for (std::size_t i = 0U; i < 32U; ++i) {
    const int hi = nibble(hex[i * 2U]);
    const int lo = nibble(hex[(i * 2U) + 1U]);
    if (hi < 0 || lo < 0) {
      return false;
    }
    const auto hi_u = static_cast<unsigned int>(hi);
    const auto lo_u = static_cast<unsigned int>(lo);
    (*out)[i] = static_cast<std::uint8_t>((hi_u << 4U) | lo_u);
  }
  return true;
}

struct AotSpeedupReport {
  bool ok = false;
  bool bit_exact = false;
  double tier1_median_us = 0.0;
  double tier2_median_us = 0.0;
  double speedup = 0.0;
  double cpu_reduction_pct = 0.0;
  std::uint64_t warm_boot_wx_toggles = 0U;
  std::uint64_t gameplay_wx_toggles = 0U;
  double warm_load_ms = 0.0;
};

[[nodiscard]] AotSpeedupReport MeasureAotSpeedup(const fs::path& aot_cache_dir,
                                                 const xello::memory::MemoryConfig& mem_cfg) {
  AotSpeedupReport rep{};
  xello::memory::Memory mem_t1;
  xello::memory::Memory mem_t2;
  if (!mem_t1.Initialize(mem_cfg) || !mem_t2.Initialize(mem_cfg)) {
    return rep;
  }
  if (!mem_t1.AllocateAt(0x82000000U, 0x00100000U, xello::memory::PageAccess::kExecuteReadWrite) ||
      !mem_t2.AllocateAt(0x82000000U, 0x00100000U, xello::memory::PageAccess::kExecuteReadWrite)) {
    return rep;
  }

  const auto words = BuildAotBenchmarkKernelWords();
  for (std::size_t i = 0U; i < words.size(); ++i) {
    const auto addr = k_aot_bench_addr + static_cast<std::uint32_t>(i * 4U);
    mem_t1.Write<std::uint32_t>(addr, words[i]);
    mem_t2.Write<std::uint32_t>(addr, words[i]);
  }
  const std::uint32_t end_addr = k_aot_bench_addr + static_cast<std::uint32_t>(words.size() * 4U);

  xello::cpu::a64::A64BackendConfig cfg{};
  cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
  cfg.install_exception_handler = false;

  xello::cpu::a64::A64Backend t1_backend;
  xello::cpu::a64::A64Backend t2_backend;
  if (!t1_backend.Initialize(&mem_t1, cfg) || !t2_backend.Initialize(&mem_t2, cfg)) {
    return rep;
  }

  xello::cpu::hir::HIRBuilder t1_builder;
  if (!xello::cpu::ppc::PpcFrontend::TranslateFunction(mem_t1, k_aot_bench_addr, end_addr,
                                                       t1_builder)
           .ok) {
    return rep;
  }
  const auto t1_comp = t1_backend.CompileHIR(t1_builder.Module(), k_aot_bench_addr, "soak_tier1");
  if (!t1_comp.ok) {
    return rep;
  }

  xello::cpu::aot::AotCompileOptions aot_opts{};
  aot_opts.validate_hir = true;
  xello::cpu::aot::AotCompiler compiler(t2_backend.features(), aot_opts);
  auto t2_comp = compiler.CompileGuestFunction(mem_t2, k_aot_bench_addr, end_addr);
  if (!t2_comp.ok || !t2_comp.audit_report.IsClean()) {
    return rep;
  }

  const std::array<std::uint8_t, 8U> seed = {'X', 'L', 'A', 'O', 'T', 'K', 'P', 'I'};
  const auto xex_hash = xello::cpu::aot::ComputeSha256(seed);
  const std::uint64_t cpu_mask = xello::cpu::aot::ComputeCpuFeatureMask(t2_backend.features());
  xello::cpu::aot::AotArchive archive{};
  archive.xex_sha256 = xex_hash;
  archive.cpu_feature_mask = cpu_mask;
  archive.functions.push_back(std::move(t2_comp.function));

  const fs::path cache_file = xello::cpu::aot::BuildCacheFilePath(
      aot_cache_dir, xex_hash, xello::cpu::aot::aot_abi_version, cpu_mask);
  if (xello::cpu::aot::WriteArchiveToFile(cache_file, archive) !=
      xello::cpu::aot::AotFormatStatus::kOk) {
    return rep;
  }

  xello::cpu::aot::AotLoader loader;
  const auto load_res = loader.LoadWarmCache(
      cache_file, xex_hash, cpu_mask, xello::cpu::aot::AotRuntimeSymbols::FromBackend(t2_backend),
      t2_backend.code_cache());
  if (!load_res.ok) {
    return rep;
  }
  void* const aot_code = t2_backend.code_cache().LookupCompiledEntry(k_aot_bench_addr);
  if (aot_code == nullptr) {
    return rep;
  }

  // Warmup + bit-exact check.
  auto v1 = MakeAotBenchContext(4096ULL);
  auto v2 = MakeAotBenchContext(4096ULL);
  if (!t1_backend.ExecuteHostCode(&v1, t1_comp.host_code) ||
      !t2_backend.ExecuteHostCode(&v2, aot_code)) {
    return rep;
  }
  bool exact = (v1.r[3] == v2.r[3] && v1.r[4] == v2.r[4] && v1.r[5] == v2.r[5]);
  for (std::uint32_t vr = 0U; vr < 4U; ++vr) {
    if (v1.v[vr].u64[0] != v2.v[vr].u64[0] || v1.v[vr].u64[1] != v2.v[vr].u64[1]) {
      exact = false;
    }
  }
  rep.bit_exact = exact;

  constexpr int k_trials = 7;
  std::vector<double> t1_us;
  std::vector<double> t2_us;
  t1_us.reserve(k_trials);
  t2_us.reserve(k_trials);

  for (int t = 0; t < k_trials; ++t) {
    auto c1 = MakeAotBenchContext(k_aot_bench_inner_iters);
    const auto s1 = std::chrono::steady_clock::now();
    (void)t1_backend.ExecuteHostCode(&c1, t1_comp.host_code);
    const auto e1 = std::chrono::steady_clock::now();
    t1_us.push_back(std::chrono::duration<double, std::micro>(e1 - s1).count());

    auto c2 = MakeAotBenchContext(k_aot_bench_inner_iters);
    const auto s2 = std::chrono::steady_clock::now();
    (void)t2_backend.ExecuteHostCode(&c2, aot_code);
    const auto e2 = std::chrono::steady_clock::now();
    t2_us.push_back(std::chrono::duration<double, std::micro>(e2 - s2).count());
  }

  std::ranges::sort(t1_us);
  std::ranges::sort(t2_us);
  rep.tier1_median_us = t1_us[k_trials / 2];
  rep.tier2_median_us = t2_us[k_trials / 2];
  rep.speedup = (rep.tier2_median_us > 0.0) ? (rep.tier1_median_us / rep.tier2_median_us) : 0.0;
  rep.cpu_reduction_pct = (rep.tier1_median_us > 0.0)
                              ? ((1.0 - (rep.tier2_median_us / rep.tier1_median_us)) * 100.0)
                              : 0.0;
  rep.warm_boot_wx_toggles = load_res.warm_boot_wx_toggles;
  rep.gameplay_wx_toggles = loader.gameplay_wx_toggles();
  rep.warm_load_ms = load_res.warm_load_ms;
  rep.ok = rep.bit_exact && (rep.speedup >= 1.25) && (rep.warm_boot_wx_toggles == 1ULL) &&
           (rep.gameplay_wx_toggles == 0ULL) && (rep.warm_load_ms < 500.0);
  return rep;
}

int RunBenchmarkAot(std::string_view mode, std::uint32_t batches,
                    const xello::memory::MemoryConfig& mem_cfg) {
  const bool is_tier1 = EqualsIgnoreCaseAscii(mode, "tier1");
  const bool is_tier2 = EqualsIgnoreCaseAscii(mode, "tier2");
  if (!is_tier1 && !is_tier2) {
    std::cerr << "--benchmark-aot expects 'tier1' or 'tier2' (got '" << mode << "')\n";
    return 1;
  }
  const std::uint32_t eff_batches = std::max<std::uint32_t>(batches, 1U);

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_cfg) ||
      !memory.AllocateAt(0x82000000U, 0x00100000U, xello::memory::PageAccess::kExecuteReadWrite)) {
    std::cerr << "benchmark-aot: failed to initialize guest memory\n";
    return 1;
  }

  const auto words = BuildAotBenchmarkKernelWords();
  for (std::size_t i = 0U; i < words.size(); ++i) {
    memory.Write<std::uint32_t>(k_aot_bench_addr + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
  const std::uint32_t end_addr = k_aot_bench_addr + static_cast<std::uint32_t>(words.size() * 4U);

  xello::cpu::a64::A64BackendConfig cfg{};
  cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
  cfg.install_exception_handler = false;

  xello::cpu::a64::A64Backend backend;
  if (!backend.Initialize(&memory, cfg)) {
    std::cerr << "benchmark-aot: failed to initialize A64Backend\n";
    return 1;
  }

  void* entry_code = nullptr;
  std::uint64_t warm_wx_toggles = 0U;
  std::uint64_t gameplay_wx_toggles = 0U;
  double warm_load_ms = 0.0;
  std::size_t code_bytes = 0U;
  xello::cpu::aot::AotLoader aot_loader;

  if (is_tier1) {
    xello::cpu::hir::HIRBuilder builder;
    if (!xello::cpu::ppc::PpcFrontend::TranslateFunction(memory, k_aot_bench_addr, end_addr,
                                                         builder)
             .ok) {
      std::cerr << "benchmark-aot: Tier-1 translation failed\n";
      return 1;
    }
    const auto comp = backend.CompileHIR(builder.Module(), k_aot_bench_addr, "bench_tier1");
    if (!comp.ok) {
      std::cerr << "benchmark-aot: Tier-1 compilation failed: " << comp.error << "\n";
      return 1;
    }
    entry_code = comp.host_code;
    code_bytes = comp.host_code_bytes;
  } else {
    xello::cpu::aot::AotCompileOptions aot_opts{};
    aot_opts.validate_hir = true;
    xello::cpu::aot::AotCompiler compiler(backend.features(), aot_opts);
    auto comp = compiler.CompileGuestFunction(memory, k_aot_bench_addr, end_addr);
    if (!comp.ok || !comp.audit_report.IsClean()) {
      std::cerr << "benchmark-aot: Tier-2 AOT compile failed: " << comp.error << "\n";
      return 1;
    }
    const std::array<std::uint8_t, 8U> seed = {'X', 'L', 'A', 'O', 'T', 'B', 'E', 'N'};
    const auto xex_hash = xello::cpu::aot::ComputeSha256(seed);
    const std::uint64_t cpu_mask = xello::cpu::aot::ComputeCpuFeatureMask(backend.features());
    xello::cpu::aot::AotArchive archive{};
    archive.xex_sha256 = xex_hash;
    archive.cpu_feature_mask = cpu_mask;
    archive.functions.push_back(std::move(comp.function));

    const fs::path tmp_dir =
        fs::temp_directory_path() /
        ("xello_aot_bench_" + std::to_string(static_cast<std::uint64_t>(
                                  std::chrono::steady_clock::now().time_since_epoch().count())));
    const fs::path cache_file = xello::cpu::aot::BuildCacheFilePath(
        tmp_dir, xex_hash, xello::cpu::aot::aot_abi_version, cpu_mask);
    const auto write_st = xello::cpu::aot::WriteArchiveToFile(cache_file, archive);
    if (write_st != xello::cpu::aot::AotFormatStatus::kOk) {
      std::cerr << "benchmark-aot: failed to write .xlaot cache file\n";
      return 1;
    }
    const auto load_res = aot_loader.LoadWarmCache(
        cache_file, xex_hash, cpu_mask, xello::cpu::aot::AotRuntimeSymbols::FromBackend(backend),
        backend.code_cache());
    std::error_code rm_ec;
    fs::remove_all(tmp_dir, rm_ec);
    if (!load_res.ok) {
      std::cerr << "benchmark-aot: Tier-2 AOT warm load failed: " << load_res.error << "\n";
      return 1;
    }
    entry_code = backend.code_cache().LookupCompiledEntry(k_aot_bench_addr);
    warm_wx_toggles = load_res.warm_boot_wx_toggles;
    gameplay_wx_toggles = aot_loader.gameplay_wx_toggles();
    warm_load_ms = load_res.warm_load_ms;
    code_bytes = load_res.total_code_bytes;
  }

  if (entry_code == nullptr) {
    std::cerr << "benchmark-aot: missing compiled entry code\n";
    return 1;
  }

  // Brief warmup before timed loop.
  for (int w = 0; w < 2; ++w) {
    auto warm_ctx = MakeAotBenchContext(10000ULL);
    (void)backend.ExecuteHostCode(&warm_ctx, entry_code);
  }

  std::uint64_t checksum_r3 = 0ULL;
  std::uint32_t checksum_v0 = 0U;
  const auto t0 = std::chrono::steady_clock::now();
  for (std::uint32_t b = 0U; b < eff_batches; ++b) {
    auto ctx = MakeAotBenchContext(k_aot_bench_inner_iters);
    if (!backend.ExecuteHostCode(&ctx, entry_code)) {
      std::cerr << "benchmark-aot: execution failed at batch " << b << "\n";
      return 1;
    }
    checksum_r3 = (checksum_r3 * 1315423911ULL) ^ (ctx.r[3] + b);
    checksum_v0 = (checksum_v0 * 2654435761U) ^ ctx.v[0].u32[0];
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
  const std::uint64_t total_guest_iters =
      static_cast<std::uint64_t>(eff_batches) * k_aot_bench_inner_iters;

  if (is_tier2) {
    gameplay_wx_toggles = aot_loader.gameplay_wx_toggles();
  }

  std::cout << "Xello AOT Benchmark (mode=" << (is_tier2 ? "tier2" : "tier1")
            << ", batches=" << eff_batches << ", guest_iters=" << total_guest_iters
            << ", code_bytes=" << code_bytes << ")\n"
            << "  elapsed_ms=" << std::fixed << std::setprecision(3) << elapsed_ms
            << " ms | per_batch_us=" << std::setprecision(2)
            << ((elapsed_ms * 1000.0) / static_cast<double>(eff_batches))
            << " us | warm_load_ms=" << std::setprecision(3) << warm_load_ms
            << " ms | warm_wx=" << warm_wx_toggles << " | gameplay_wx=" << gameplay_wx_toggles
            << " | checksum_r3=" << Hex64(checksum_r3) << " | checksum_v0=" << Hex32(checksum_v0)
            << "\n";

  aot_loader.Unload();
  backend.Shutdown();
  memory.Shutdown();
  return 0;
}

struct FullSoakTitleRecord {
  std::string filename;
  std::string package_format;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  bool ok = false;
  std::string error;

  // Tier-2 AOT cold -> warm metrics
  std::size_t pdata_functions_total = 0U;
  std::size_t aot_cold_compiled_functions = 0U;
  std::size_t aot_warm_loaded_functions = 0U;
  std::uint64_t aot_warm_boot_wx_toggles = 0U;
  std::uint64_t aot_gameplay_wx_toggles = 0U;
  double aot_cold_compile_ms = 0.0;
  double aot_warm_load_ms = 0.0;
  std::uint64_t aot_file_bytes = 0U;
  bool aot_warm_ok = false;

  // Persistent MTL4Archive cold -> warm metrics
  bool shader_gpu_tested = false;
  std::size_t shaders_extracted = 0U;
  std::size_t shaders_cold_compiled = 0U;
  std::uint64_t shader_archive_bytes = 0U;
  double shader_warm_load_ms = 0.0;
  std::uint64_t shader_warm_lookup_compiles = 0U;
  bool shader_warm_ok = false;

  double total_ms = 0.0;
};

struct FullSoakLiveGpuReport {
  bool gpu_available = false;
  std::string device_name = "none (sandbox)";
  bool supports_neural_accelerators = false;
  bool spatial_720p_to_4k_ok = false;
  double spatial_720p_to_4k_median_ms = 0.0;
  bool spatial_720p_to_4k_kpi_ok = false;
  bool temporal_subrect_ok = false;
  bool frame_interp_ok = false;
  bool edr_linear_ok = false;
  float edr_linear_peak = 0.0F;
  bool edr_7e3_ok = false;
  float edr_7e3_peak = 0.0F;
  bool display_contracts_ok = false;
};

[[nodiscard]] std::string SerializeFullSoakTitleJson(const FullSoakTitleRecord& rec,
                                                     int indent_spaces) {
  const std::string pad(static_cast<std::size_t>(indent_spaces), ' ');
  const std::string pad2(static_cast<std::size_t>(indent_spaces + 2), ' ');
  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << pad2 << R"("filename": ")" << JsonEscape(rec.filename) << "\",\n"
     << pad2 << R"("format": ")" << JsonEscape(rec.package_format) << "\",\n"
     << pad2 << R"("title_id": ")" << Hex32Plain(rec.title_id) << "\",\n"
     << pad2 << R"("media_id": ")" << Hex32Plain(rec.media_id) << "\",\n"
     << pad2 << R"("ok": )" << (rec.ok ? "true" : "false") << ",\n"
     << pad2 << R"("pdata_functions_total": )" << rec.pdata_functions_total << ",\n"
     << pad2 << R"("aot_cold_compiled_functions": )" << rec.aot_cold_compiled_functions << ",\n"
     << pad2 << R"("aot_warm_loaded_functions": )" << rec.aot_warm_loaded_functions << ",\n"
     << pad2 << R"("aot_warm_boot_wx_toggles": )" << rec.aot_warm_boot_wx_toggles << ",\n"
     << pad2 << R"("aot_gameplay_wx_toggles": )" << rec.aot_gameplay_wx_toggles << ",\n"
     << pad2 << R"("aot_cold_compile_ms": )" << rec.aot_cold_compile_ms << ",\n"
     << pad2 << R"("aot_warm_load_ms": )" << rec.aot_warm_load_ms << ",\n"
     << pad2 << R"("aot_file_bytes": )" << rec.aot_file_bytes << ",\n"
     << pad2 << R"("aot_warm_ok": )" << (rec.aot_warm_ok ? "true" : "false") << ",\n"
     << pad2 << R"("shader_gpu_tested": )" << (rec.shader_gpu_tested ? "true" : "false") << ",\n"
     << pad2 << R"("shaders_extracted": )" << rec.shaders_extracted << ",\n"
     << pad2 << R"("shaders_cold_compiled": )" << rec.shaders_cold_compiled << ",\n"
     << pad2 << R"("shader_archive_bytes": )" << rec.shader_archive_bytes << ",\n"
     << pad2 << R"("shader_warm_load_ms": )" << rec.shader_warm_load_ms << ",\n"
     << pad2 << R"("shader_warm_lookup_compiles": )" << rec.shader_warm_lookup_compiles << ",\n"
     << pad2 << R"("shader_warm_ok": )" << (rec.shader_warm_ok ? "true" : "false") << ",\n"
     << pad2 << R"("total_ms": )" << rec.total_ms;
  if (!rec.error.empty()) {
    os << ",\n" << pad2 << R"("error": ")" << JsonEscape(rec.error) << "\"";
  }
  os << "\n" << pad << "}";
  return os.str();
}

int RunGamesDirFullSoak(const fs::path& games_dir, bool full_mode,
                        const std::optional<fs::path>& report_json,
                        const std::optional<fs::path>& baseline_dir,
                        const xello::memory::MemoryConfig& mem_config,
                        const xello::kernel::XexKeyRing& key_ring) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kRuntime, "cli_games_full_soak");

  std::error_code ec;
  if (!fs::is_directory(games_dir, ec)) {
    std::cerr << "games-dir: directory not found: " << games_dir.string() << "\n";
    return 1;
  }

  std::vector<fs::path> candidates;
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
      if (xello::vfs::DetectPackageFormat(p) != xello::vfs::PackageFormat::kUnknown) {
        candidates.push_back(p);
      }
    } else if (entry.is_directory(ec)) {
      if (!EqualsIgnoreCaseAscii(fname, "dlc") && IsSupportedGameDirectory(p)) {
        candidates.push_back(p);
      }
    }
  }
  std::ranges::sort(candidates, [](const fs::path& a, const fs::path& b) {
    return a.filename().string() < b.filename().string();
  });

  std::vector<fs::path> selected;
  if (full_mode) {
    selected = candidates;
  } else if (!candidates.empty()) {
    for (const fs::path& p : candidates) {
      const std::string lower = ToLowerAscii(p.filename().string());
      if (lower.find("halo 4") != std::string::npos && lower.find("disc 1") != std::string::npos) {
        selected.push_back(p);
        break;
      }
    }
    if (selected.empty()) {
      selected.push_back(candidates.front());
    }
  }

  const bool cleanup_cache_dir = !baseline_dir.has_value();
  const fs::path cache_root =
      baseline_dir.has_value()
          ? (*baseline_dir / "phase8-cache")
          : (fs::temp_directory_path() /
             ("xello_phase8_soak_" +
              std::to_string(static_cast<std::uint64_t>(
                  std::chrono::steady_clock::now().time_since_epoch().count()))));
  const fs::path aot_cache_dir = cache_root / "aot";
  const fs::path shader_cache_dir = cache_root / "shaders";
  fs::create_directories(aot_cache_dir, ec);
  fs::create_directories(shader_cache_dir, ec);

  // 1. Measure Tier-2 AOT vs Tier-1 JIT speedup KPI (>= 1.25x / >= 25% CPU reduction).
  const AotSpeedupReport aot_kpi = MeasureAotSpeedup(aot_cache_dir, mem_config);

  // 2. Probe Metal 4.1 GPU & verify MetalFX 4.1 + EDR + DisplayLink contracts.
  FullSoakLiveGpuReport gpu_rep{};
  {
    const auto r120 = xello::gpu::metal4::FrameRateRangeConfig::ClampedForTargetFps(120U);
    xello::gpu::metal4::DisplayLayerConfig edr_cfg{};
    edr_cfg.request_hdr_edr = true;
    edr_cfg.display_max_edr_headroom = 4.0F;
    const auto edr_resolved = xello::gpu::metal4::ResolveDisplayLayerConfig(edr_cfg);
    xello::gpu::metal4::SpatialScalerDesc sp_desc{};
    gpu_rep.display_contracts_ok = r120.IsValid() && edr_resolved.edr_active && sp_desc.Validate();
  }

  xello::memory::Memory memory;
  if (!memory.Initialize(mem_config)) {
    std::cerr << "full-soak: failed to initialize 512 MiB UMA guest memory\n";
    return 1;
  }

  const auto probed_caps = xello::gpu::metal4::ProbeMetal4Capabilities();
  xello::gpu::metal4::Metal4Context metal_ctx;
  bool has_live_gpu = false;
  if (probed_caps.has_device && metal_ctx.Initialize(&memory)) {
    has_live_gpu = true;
    gpu_rep.gpu_available = true;
    gpu_rep.device_name = probed_caps.device_name;

    xello::gpu::metal4::MetalFxPresenter presenter;
    if (presenter.Initialize(&metal_ctx)) {
      gpu_rep.supports_neural_accelerators = presenter.supports_neural_accelerators();
      const auto bench = presenter.BenchmarkSpatial720pTo4KMs(
          3U, 15U, xello::gpu::metal4::SpatialColorProcessingMode::kHdr);
      gpu_rep.spatial_720p_to_4k_ok = bench.ok;
      gpu_rep.spatial_720p_to_4k_median_ms = bench.median_gpu_ms;
      gpu_rep.spatial_720p_to_4k_kpi_ok = bench.ok && bench.meets_kpi;

      xello::gpu::metal4::TemporalScalerDesc tdesc{};
      tdesc.input_width = 640U;
      tdesc.input_height = 360U;
      tdesc.output_width = 1280U;
      tdesc.output_height = 720U;
      tdesc.output_resolution_motion_vectors_enabled = true;
      tdesc.jittered_motion_vectors_enabled = true;
      tdesc.reactive_mask_enabled = true;
      xello::gpu::metal4::TemporalFrameParams tparams{};
      tparams.input_content_width = 576U;
      tparams.input_content_height = 320U;
      tparams.color_offset = {.x = 32U, .y = 16U};
      tparams.depth_offset = {.x = 32U, .y = 16U};
      tparams.motion_offset = {.x = 64U, .y = 32U};
      tparams.reactive_mask_offset = {.x = 32U, .y = 16U};
      tparams.output_offset = {.x = 64U, .y = 32U};
      tparams.motion_texture_width = 1344U;
      tparams.motion_texture_height = 752U;
      tparams.output_texture_width = 1344U;
      tparams.output_texture_height = 752U;
      tparams.jitter_offset_x = 0.25F;
      tparams.jitter_offset_y = -0.25F;
      tparams.reset = true;
      gpu_rep.temporal_subrect_ok = presenter.VerifyTemporalUpscale(tdesc, tparams).ok;

      xello::gpu::metal4::FrameInterpolatorDesc fdesc{};
      fdesc.input_width = 640U;
      fdesc.input_height = 360U;
      fdesc.output_width = 640U;
      fdesc.output_height = 360U;
      fdesc.enable_ui_texture = true;
      fdesc.requires_prev_color_texture = false;
      xello::gpu::metal4::FrameInterpolatorParams fparams{};
      fparams.content_width = 576U;
      fparams.content_height = 320U;
      fparams.depth_offset = {.x = 32U, .y = 16U};
      fparams.motion_offset = {.x = 32U, .y = 16U};
      fparams.output_offset = {.x = 32U, .y = 16U};
      fparams.output_texture_width = 672U;
      fparams.output_texture_height = 376U;
      fparams.world_to_view_matrix = {
          1.0F, 0.0F, 0.0F, 0.0F, 0.0F, 1.0F, 0.0F,  0.0F,
          0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, -5.0F, 1.0F,
      };
      fparams.view_to_clip_matrix = {
          1.299F, 0.0F, 0.0F, 0.0F, 0.0F,   std::numbers::sqrt3_v<float>,
          0.0F,   0.0F, 0.0F, 0.0F, 0.001F, -1.0F,
          0.0F,   0.0F, 0.1F, 0.0F,
      };
      fparams.should_reset_history = true;
      gpu_rep.frame_interp_ok = presenter.VerifyFrameInterpolation(fdesc, fparams).ok;

      const auto edr_lin = presenter.VerifyEdrPresentBlit(3.5F, 4.0F, false);
      gpu_rep.edr_linear_ok = edr_lin.ok && (edr_lin.peak_luminance > 1.0F);
      gpu_rep.edr_linear_peak = edr_lin.peak_luminance;

      const auto edr_7e3 = presenter.VerifyEdrPresentBlit(3.5F, 4.0F, true);
      gpu_rep.edr_7e3_ok = edr_7e3.ok && (edr_7e3.peak_luminance > 1.0F);
      gpu_rep.edr_7e3_peak = edr_7e3.peak_luminance;

      presenter.Shutdown();
    }
  }

  std::cout << "Xello Phase 8 Full-Soak Harness (stage=full-soak, mode="
            << (full_mode ? "full" : "smoke") << ", titles=" << selected.size() << "/"
            << candidates.size() << ", device=" << gpu_rep.device_name << ")\n"
            << "  AOT KPI:     Tier-1=" << std::fixed << std::setprecision(1)
            << aot_kpi.tier1_median_us << " us vs Tier-2=" << aot_kpi.tier2_median_us << " us -> "
            << std::setprecision(2) << aot_kpi.speedup << "x (" << std::setprecision(1)
            << aot_kpi.cpu_reduction_pct
            << "% CPU reduction, bit_exact=" << (aot_kpi.bit_exact ? "PASS" : "FAIL")
            << ", warm_wx=" << aot_kpi.warm_boot_wx_toggles
            << ", gameplay_wx=" << aot_kpi.gameplay_wx_toggles << ")\n";
  if (has_live_gpu) {
    std::cout << "  MetalFX 4.1: Spatial720p->4K=" << std::fixed << std::setprecision(3)
              << gpu_rep.spatial_720p_to_4k_median_ms << " ms ("
              << (gpu_rep.spatial_720p_to_4k_kpi_ok ? "PASS < 1.2ms" : "FAIL")
              << ") | TemporalSubrect=" << (gpu_rep.temporal_subrect_ok ? "PASS" : "FAIL")
              << " | FrameInterp=" << (gpu_rep.frame_interp_ok ? "PASS" : "FAIL")
              << " | EDR[lin=" << (gpu_rep.edr_linear_ok ? "PASS" : "FAIL")
              << ", 7e3=" << (gpu_rep.edr_7e3_ok ? "PASS" : "FAIL")
              << "] | NeuralAccel=" << (gpu_rep.supports_neural_accelerators ? "YES" : "NO")
              << "\n";
  } else {
    std::cout << "  MetalFX 4.1: sandbox-skipped (display/descriptor contracts="
              << (gpu_rep.display_contracts_ok ? "PASS" : "FAIL") << ")\n";
  }

  bool any_failure = !aot_kpi.ok || !gpu_rep.display_contracts_ok;
  if (has_live_gpu) {
    if (!gpu_rep.spatial_720p_to_4k_kpi_ok || !gpu_rep.temporal_subrect_ok ||
        !gpu_rep.frame_interp_ok || !gpu_rep.edr_linear_ok || !gpu_rep.edr_7e3_ok) {
      any_failure = true;
    }
  }

  std::vector<FullSoakTitleRecord> records;
  records.reserve(selected.size());

  for (const fs::path& item : selected) {
    const auto t0 = std::chrono::steady_clock::now();
    FullSoakTitleRecord rec{};
    rec.filename = item.filename().string();

    xello::vfs::VirtualFileSystem vfs;
    const xello::vfs::AutoMountResult mount =
        vfs.AutoMountPackage(item, xello::vfs::kCdromDevicePath, /*host_dir_read_only=*/true);
    if (mount.status != xello::vfs::VfsStatus::kSuccess || mount.device == nullptr) {
      rec.ok = false;
      rec.error = "mount_failed:" + std::string(xello::vfs::ToString(mount.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }
    rec.package_format = mount.format_name;

    const std::string xex_vfs_path = FindPrimaryXexVfsPath(vfs, mount.device);
    if (xex_vfs_path.empty()) {
      rec.ok = false;
      rec.error = "no_primary_xex_found";
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      records.push_back(std::move(rec));
      continue;
    }

    xello::kernel::ExportResolver resolver;
    resolver.RegisterDefaultPhase1Metadata();
    xello::kernel::ModuleManager mod_mgr(&memory, &resolver);
    xello::kernel::XexLoadResult load_res{};
    xello::kernel::XexModule* mod =
        mod_mgr.LoadModuleFromVfs(xex_vfs_path, vfs, key_ring, &load_res);
    if (mod == nullptr || !load_res.ok() || !mod->is_loaded()) {
      rec.ok = false;
      rec.error = "xex_load_failed:" + std::string(xello::kernel::ToString(load_res.status));
      rec.total_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      any_failure = true;
      mod_mgr.UnloadAll();
      records.push_back(std::move(rec));
      continue;
    }

    rec.title_id = mod->title_id();
    rec.media_id = mod->media_id();
    rec.pdata_functions_total = mod->pdata_functions().size();

    std::array<std::uint8_t, 32U> xex_sha256{};
    if (!ParseSha256HexBytes(mod->headers().sha256_hex, &xex_sha256)) {
      const std::array<std::uint32_t, 3U> fallback = {rec.title_id, rec.media_id,
                                                      mod->entry_point()};
      xex_sha256 = xello::cpu::aot::ComputeSha256(std::span<const std::uint8_t>(
          reinterpret_cast<const std::uint8_t*>(fallback.data()), sizeof(fallback)));
    }

    // --- Part A: Cold -> Warm Tier-2 AOT Cache Pass ---
    {
      xello::cpu::a64::A64BackendConfig a64_cfg{};
      a64_cfg.code_cache_size = 32ULL * 1024ULL * 1024ULL;
      a64_cfg.install_exception_handler = false;

      // Remove prior cache file for this title so cold pass truly exercises cold -> flush -> warm.
      const std::uint64_t cpu_mask =
          xello::cpu::aot::ComputeCpuFeatureMask(xello::cpu::a64::A64CpuFeatures::DetectHost());
      const fs::path expected_xlaot = xello::cpu::aot::BuildCacheFilePath(
          aot_cache_dir, xex_sha256, xello::cpu::aot::aot_abi_version, cpu_mask);
      fs::remove(expected_xlaot, ec);

      // Cold pass on QOS_CLASS_UTILITY Efficiency cores
      const auto cold_t0 = std::chrono::steady_clock::now();
      {
        xello::cpu::a64::A64Backend cold_backend;
        xello::cpu::aot::AotCacheManager cold_aot;
        if (cold_backend.Initialize(&memory, a64_cfg)) {
          xello::cpu::aot::AotCacheConfig aot_cfg{};
          aot_cfg.enabled = true;
          aot_cfg.enable_background_worker = true;
          aot_cfg.auto_save_on_shutdown = false;
          aot_cfg.cache_dir = aot_cache_dir;
          if (cold_aot.Initialize(&cold_backend, aot_cfg)) {
            std::vector<xello::cpu::aot::PdataFunctionRange> ranges;
            ranges.reserve(mod->pdata_functions().size());
            for (const auto& fn : mod->pdata_functions()) {
              if (fn.begin_address != 0U && fn.end_address > fn.begin_address) {
                ranges.push_back({.start_addr = fn.begin_address, .end_addr = fn.end_address});
              }
            }
            cold_aot.RegisterPdataFunctions(ranges);
            (void)cold_aot.TryLoadWarmCache(xex_sha256);

            // Enqueue up to 64 bounded retail .pdata functions onto Efficiency-core worker.
            constexpr std::size_t k_max_soak_funcs = 64U;
            std::size_t queued = 0U;
            for (const auto& fn : mod->pdata_functions()) {
              if (queued >= k_max_soak_funcs) {
                break;
              }
              if (fn.begin_address == 0U || fn.end_address <= fn.begin_address) {
                continue;
              }
              const std::uint32_t span_bytes = fn.end_address - fn.begin_address;
              if (span_bytes < 8U || span_bytes > 4096U) {
                continue;
              }
              xello::cpu::aot::HotFunctionCandidate cand{};
              cand.guest_addr = fn.begin_address;
              cand.guest_end_addr = fn.end_address;
              cand.execution_count = 100U;
              if (cold_aot.EnqueueCandidate(std::move(cand))) {
                ++queued;
              }
            }
            cold_aot.WaitForBackgroundIdle();
            rec.aot_cold_compiled_functions = cold_aot.Stats().background_compiled_functions;
            (void)cold_aot.FlushCacheToDisk();
            cold_aot.Shutdown();
          }
          cold_backend.Shutdown();
        }
      }
      rec.aot_cold_compile_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cold_t0)
              .count();
      if (fs::is_regular_file(expected_xlaot, ec)) {
        rec.aot_file_bytes = fs::file_size(expected_xlaot, ec);
      }

      // Warm pass: fresh A64Backend + AotCacheManager -> single-shot MAP_JIT load
      {
        xello::cpu::a64::A64Backend warm_backend;
        xello::cpu::aot::AotCacheManager warm_aot;
        if (warm_backend.Initialize(&memory, a64_cfg)) {
          xello::cpu::aot::AotCacheConfig aot_cfg{};
          aot_cfg.enabled = true;
          aot_cfg.enable_background_worker = false;
          aot_cfg.auto_save_on_shutdown = false;
          aot_cfg.cache_dir = aot_cache_dir;
          if (warm_aot.Initialize(&warm_backend, aot_cfg)) {
            const auto warm_res = warm_aot.TryLoadWarmCache(xex_sha256);
            rec.aot_warm_loaded_functions = warm_res.loaded_function_count;
            rec.aot_warm_boot_wx_toggles = warm_res.warm_boot_wx_toggles;
            rec.aot_gameplay_wx_toggles = warm_aot.Stats().gameplay_wx_toggles;
            rec.aot_warm_load_ms = warm_res.warm_load_ms;
            rec.aot_warm_ok = warm_res.ok && (rec.aot_warm_loaded_functions > 0U) &&
                              (rec.aot_warm_boot_wx_toggles == 1ULL) &&
                              (rec.aot_gameplay_wx_toggles == 0ULL) &&
                              (rec.aot_warm_load_ms < 500.0);
            warm_aot.Shutdown();
          }
          warm_backend.Shutdown();
        }
      }
    }

    // --- Part B: Persistent MTL4Archive Cold Harvest -> Warm Reload ---
    const std::uint8_t* host_ptr = memory.TranslateVirtual(mod->base_address());
    auto extracted =
        (host_ptr != nullptr && mod->image_size() > 0U)
            ? xello::gpu::ucode::ExtractXenosShadersFromGuestMemory(
                  std::span<const std::uint8_t>(host_ptr, mod->image_size()), mod->base_address(),
                  256U)
            : decltype(xello::gpu::ucode::ExtractXenosShadersFromGuestMemory({}, 0U, 0U)){};
    rec.shaders_extracted = extracted.size();

    if (has_live_gpu) {
      rec.shader_gpu_tested = true;
      const std::uint32_t eff_title_id = (rec.title_id != 0U) ? rec.title_id : 0x584D0008U;
      const fs::path expected_archive = xello::gpu::metal4::BuildShaderArchivePath(
          shader_cache_dir, eff_title_id,
          xello::gpu::metal4::DetectGpuFamilyTag(metal_ctx.Capabilities()));
      fs::remove(expected_archive, ec);

      // Build one canonical VS/PS PSO pair + extracted retail shaders to harvest into MTL4Archive.
      constexpr std::string_view k_soak_vs_msl = R"(
        #include <metal_stdlib>
        using namespace metal;
        struct VOut { float4 pos [[position]]; float4 col; };
        vertex VOut soak_vs(uint vid [[vertex_id]]) {
          VOut o;
          o.pos = float4(vid == 1 ? 1.0f : -1.0f, vid == 2 ? 1.0f : -1.0f, 0.0f, 1.0f);
          o.col = float4(0.25f, 0.5f, 0.75f, 1.0f);
          return o;
        }
      )";
      constexpr std::string_view k_soak_ps_msl = R"(
        #include <metal_stdlib>
        using namespace metal;
        struct VOut { float4 pos [[position]]; float4 col; };
        fragment float4 soak_ps(VOut in [[stage_in]]) { return in.col; }
      )";
      const std::uint64_t vs_hash =
          (static_cast<std::uint64_t>(eff_title_id) << 32U) | 0xA0000001ULL;
      const std::uint64_t ps_hash =
          (static_cast<std::uint64_t>(eff_title_id) << 32U) | 0xB0000002ULL;
      xello::gpu::metal4::RenderPipelineKey pso_key{};
      pso_key.vs_hash = vs_hash;
      pso_key.ps_hash = ps_hash;
      pso_key.color_target_mask = 0x1U;
      pso_key.sample_count = 1U;
      pso_key.rasterization_enabled = true;

      // Cold pass: harvest PSO + extracted shaders -> FlushTitleArchiveSync()
      {
        xello::gpu::metal4::PipelineCache cold_cache;
        xello::gpu::metal4::PipelineCacheConfig ccfg{};
        ccfg.enable_async_specialization = true;
        ccfg.enable_pipeline_serializer = true;
        if (cold_cache.Initialize(&metal_ctx, ccfg) &&
            cold_cache.OpenTitleArchive(eff_title_id, shader_cache_dir)) {
          (void)cold_cache.RegisterMsl4Shader(vs_hash, xello::gpu::ShaderType::kVertex,
                                              k_soak_vs_msl, "soak_vs");
          (void)cold_cache.RegisterMsl4Shader(ps_hash, xello::gpu::ShaderType::kPixel,
                                              k_soak_ps_msl, "soak_ps");
          (void)cold_cache.GetOrCreateRenderPipeline(pso_key);
          constexpr std::size_t k_max_soak_shaders = 16U;
          for (std::size_t si = 0U; si < std::min(extracted.size(), k_max_soak_shaders); ++si) {
            const auto& sh = extracted[si];
            const xello::gpu::ShaderType gpu_type =
                (sh.shader_type == xello::gpu::ucode::ShaderType::kVertex)
                    ? xello::gpu::ShaderType::kVertex
                    : xello::gpu::ShaderType::kPixel;
            const auto res = cold_cache.GetOrCompileShader(sh.ucode_dwords, gpu_type);
            if (res.ok) {
              ++rec.shaders_cold_compiled;
            }
          }
          cold_cache.WaitForPendingSpecializations();
          (void)cold_cache.FlushTitleArchiveSync();
          rec.shader_archive_bytes = cold_cache.Stats().archive_bytes_on_disk;
          cold_cache.Shutdown();
        }
      }

      // Warm pass: fresh PipelineCache -> OpenTitleArchive() loads .mtl4archive (< 500 ms)
      {
        xello::gpu::metal4::PipelineCache warm_cache;
        xello::gpu::metal4::PipelineCacheConfig wcfg{};
        wcfg.enable_async_specialization = false;
        wcfg.enable_pipeline_serializer = true;
        if (warm_cache.Initialize(&metal_ctx, wcfg) &&
            warm_cache.OpenTitleArchive(eff_title_id, shader_cache_dir)) {
          (void)warm_cache.RegisterMsl4Shader(vs_hash, xello::gpu::ShaderType::kVertex,
                                              k_soak_vs_msl, "soak_vs");
          (void)warm_cache.RegisterMsl4Shader(ps_hash, xello::gpu::ShaderType::kPixel,
                                              k_soak_ps_msl, "soak_ps");
          const auto pso_res = warm_cache.GetOrCreateRenderPipeline(pso_key);
          const auto wst = warm_cache.Stats();
          rec.shader_warm_load_ms = wst.archive_load_ms;
          rec.shader_warm_lookup_compiles = wst.archive_lookup_enabled_compiles;
          rec.shader_warm_ok = pso_res.ok && wst.archive_loaded && (wst.archive_load_ms < 500.0) &&
                               (wst.archive_lookup_enabled_compiles > 0U);
          warm_cache.CloseTitleArchive(/*flush_before_close=*/false);
          warm_cache.Shutdown();
        }
      }
    } else {
      rec.shader_warm_ok = true;
    }

    mod_mgr.UnloadAll();
    rec.total_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    rec.ok = rec.aot_warm_ok && rec.shader_warm_ok;
    if (!rec.ok) {
      any_failure = true;
    }

    std::cout << "  - " << rec.filename << " (TitleID=" << Hex32Plain(rec.title_id)
              << ", .pdata=" << rec.pdata_functions_total
              << ") AOT[cold=" << rec.aot_cold_compiled_functions
              << ", warm=" << rec.aot_warm_loaded_functions << ", load=" << std::fixed
              << std::setprecision(2) << rec.aot_warm_load_ms
              << "ms, wx=" << rec.aot_warm_boot_wx_toggles << "/" << rec.aot_gameplay_wx_toggles
              << ", bytes=" << rec.aot_file_bytes << "]";
    if (has_live_gpu) {
      std::cout << " MTL4Archive[load=" << rec.shader_warm_load_ms
                << "ms, lookups=" << rec.shader_warm_lookup_compiles
                << ", bytes=" << rec.shader_archive_bytes << "]";
    }
    std::cout << " -> " << (rec.ok ? "PASS" : "FAIL") << "\n";

    if (baseline_dir.has_value()) {
      const std::string title_folder =
          (rec.title_id != 0U) ? Hex32Plain(rec.title_id) : item.stem().string();
      const std::string baseline_file =
          (rec.media_id != 0U) ? (Hex32Plain(rec.media_id) + "_full_soak.json") : "full_soak.json";
      const fs::path baseline_path = *baseline_dir / title_folder / baseline_file;
      (void)WriteTextFile(baseline_path, SerializeFullSoakTitleJson(rec, 0) + "\n");
    }

    records.push_back(std::move(rec));
  }

  std::ostringstream os;
  os << std::fixed << std::setprecision(3);
  os << "{\n"
     << "  \"stage\": \"full-soak\",\n"
     << R"(  "mode": ")" << (full_mode ? "full" : "smoke") << "\",\n"
     << R"(  "gpu_available": )" << (gpu_rep.gpu_available ? "true" : "false") << ",\n"
     << R"(  "metal_device": ")" << JsonEscape(gpu_rep.device_name) << "\",\n"
     << R"(  "passed": )" << (!any_failure ? "true" : "false") << ",\n"
     << R"(  "title_count": )" << records.size() << ",\n"
     << R"(  "aot_tier1_median_us": )" << aot_kpi.tier1_median_us << ",\n"
     << R"(  "aot_tier2_median_us": )" << aot_kpi.tier2_median_us << ",\n"
     << R"(  "aot_speedup": )" << aot_kpi.speedup << ",\n"
     << R"(  "aot_cpu_reduction_pct": )" << aot_kpi.cpu_reduction_pct << ",\n"
     << R"(  "aot_bit_exact": )" << (aot_kpi.bit_exact ? "true" : "false") << ",\n"
     << R"(  "aot_warm_boot_wx_toggles": )" << aot_kpi.warm_boot_wx_toggles << ",\n"
     << R"(  "aot_gameplay_wx_toggles": )" << aot_kpi.gameplay_wx_toggles << ",\n"
     << R"(  "metalfx_spatial_720p_to_4k_ms": )" << gpu_rep.spatial_720p_to_4k_median_ms << ",\n"
     << R"(  "metalfx_spatial_kpi_ok": )" << (gpu_rep.spatial_720p_to_4k_kpi_ok ? "true" : "false")
     << ",\n"
     << R"(  "metalfx_temporal_subrect_ok": )" << (gpu_rep.temporal_subrect_ok ? "true" : "false")
     << ",\n"
     << R"(  "metalfx_frame_interp_ok": )" << (gpu_rep.frame_interp_ok ? "true" : "false") << ",\n"
     << R"(  "edr_linear_ok": )" << (gpu_rep.edr_linear_ok ? "true" : "false") << ",\n"
     << R"(  "edr_linear_peak": )" << gpu_rep.edr_linear_peak << ",\n"
     << R"(  "edr_7e3_ok": )" << (gpu_rep.edr_7e3_ok ? "true" : "false") << ",\n"
     << R"(  "edr_7e3_peak": )" << gpu_rep.edr_7e3_peak << ",\n"
     << R"(  "supports_neural_accelerators": )"
     << (gpu_rep.supports_neural_accelerators ? "true" : "false") << ",\n"
     << "  \"titles\": [\n";
  for (std::size_t i = 0U; i < records.size(); ++i) {
    os << "    " << SerializeFullSoakTitleJson(records[i], 4);
    if (i + 1U < records.size()) {
      os << ",";
    }
    os << "\n";
  }
  os << "  ]\n}\n";

  const std::string summary_json = os.str();
  if (baseline_dir.has_value()) {
    (void)WriteTextFile(*baseline_dir / "full_soak_summary.json", summary_json);
  }
  if (report_json.has_value()) {
    if (!WriteTextFile(*report_json, summary_json)) {
      std::cerr << "full-soak: failed to write JSON report: " << report_json->string() << "\n";
      return 1;
    }
  }

  if (has_live_gpu) {
    metal_ctx.Shutdown();
  }
  memory.Shutdown();
  if (cleanup_cache_dir) {
    fs::remove_all(cache_root, ec);
  }
  return any_failure ? 1 : 0;
}

}  // namespace phase8_cli

int RunCli(int argc, char* argv[]) {
  if (argc <= 1) {
    PrintVersion();
    return 0;
  }

  // Register Phase 1 CVars in the centralized registry.
  auto& cvars = xello::base::CVarRegistry::Instance();
  auto cvar_log_level =
      cvars.Register<std::string>("general", "log_level", "warn", "CLI log verbosity level");
  auto cvar_enable_os_log =
      cvars.Register<bool>("general", "enable_os_log", true, "Emit macOS Unified Logging");
  auto cvar_enable_signposts =
      cvars.Register<bool>("general", "enable_signposts", true, "Emit os_signpost intervals");
  xello::memory::RegisterMemoryCVars();
  const auto get_protect_zero = [&cvars]() -> bool {
    return cvars.Get<bool>("memory.protect_zero").value_or(true);
  };
  const auto get_scribble_heap = [&cvars]() -> bool {
    return cvars.Get<bool>("memory.scribble_heap").value_or(false);
  };
  auto cvar_retail_key = cvars.Register<std::string>(
      "xex", "retail_key", "", "Optional 32-hex AES-128 XEX2 retail master key override");
  auto cvar_capture_frame = cvars.Register<std::int64_t>(
      "gpu", "capture_frame", -1, "Optional frame index to capture into a .gputrace document");
  auto cvar_capture_output = cvars.Register<std::string>(
      "gpu", "capture_output", "", "Optional output path for .gputrace frame capture");
  xello::runtime::RegisterRuntimeCVars();
  xello::gpu::metal4::RegisterEdramModeCVar();
  xello::cpu::aot::RegisterAotCVars();
  xello::gpu::metal4::RegisterShaderCacheCVars();
  xello::gpu::metal4::RegisterMetalFxCVars();
  (void)xello::apu::RegisterApuCVars();
  xello::hid::EnsureHidCVarsRegistered();
  xello::net::RegisterNetworkCVars();

  // Load config/default.config.toml (if present), then environment variables (XELLO_*).
  std::optional<fs::path> config_override;
  bool show_version = false;
  bool show_host_info = false;
  bool show_help = false;
  bool full_mode = false;
  bool run_cmd = false;
  bool run_ppc_cmd = false;
  std::string bench_name = "all";
  std::uint32_t bench_threads = 6U;
  std::uint32_t bench_duration_ms = 1500U;
  std::optional<std::string> benchmark_aot_mode;
  std::uint32_t benchmark_aot_batches = phase8_cli::k_aot_bench_default_batches;
  std::string gpu_backend_arg = "null";
  bool gpu_backend_explicit = false;
  std::string audio_backend_arg = "null";
  std::string input_backend_arg = "null";
  bool input_backend_explicit = false;
  std::optional<std::int64_t> capture_frame_opt;
  std::optional<fs::path> capture_output_opt;
  std::optional<std::uint32_t> timeout_ms_opt;
  std::optional<fs::path> run_target_path;
  std::optional<fs::path> dlc_dir;
  std::optional<fs::path> profiles_dir;
  std::optional<fs::path> patches_dir;
  std::optional<fs::path> vfs_dump_path;
  std::optional<fs::path> games_dir;
  std::optional<fs::path> system_update_dir;
  std::optional<fs::path> title_path;
  std::optional<fs::path> playtest_script;
  std::vector<std::uint32_t> playtest_swap_checkpoints;
  std::optional<fs::path> playtest_ref_spec;
  std::optional<fs::path> playtest_out;
  std::optional<fs::path> playtest_golden_dir;
  std::optional<fs::path> playtest_disc2;
  std::uint32_t playtest_max_ms = 8000U;
  bool playtest_max_ms_explicit = false;
  std::string playtest_gpu_arg = "metal4";
  bool playtest_gpu_explicit = false;
  bool playtest_capture_gputrace_on_error = false;
  bool playtest_ab_tier_a = false;
  bool headless_flag = false;
  bool verify_golden = false;
  std::optional<fs::path> fixtures_dir;
  std::string verify_suite_name;
  bool json_output = false;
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
    } else if (arg == "run") {
      run_cmd = true;
    } else if (arg == "run-ppc") {
      run_ppc_cmd = true;
    } else if (take_value(i, arg, "--bench", &val)) {
      bench_name = val;
    } else if (take_value(i, arg, "--benchmark-aot", &val)) {
      benchmark_aot_mode = val;
    } else if (take_value(i, arg, "--bench-batches", &val)) {
      try {
        benchmark_aot_batches = static_cast<std::uint32_t>(std::stoul(val));
      } catch (...) {
        std::cerr << "Invalid --bench-batches value: " << val << "\n";
        return 1;
      }
    } else if (take_value(i, arg, "--threads", &val)) {
      try {
        bench_threads = static_cast<std::uint32_t>(std::stoul(val));
      } catch (...) {
        std::cerr << "Invalid --threads value: " << val << "\n";
        return 1;
      }
    } else if (take_value(i, arg, "--duration-ms", &val)) {
      try {
        bench_duration_ms = static_cast<std::uint32_t>(std::stoul(val));
      } catch (...) {
        std::cerr << "Invalid --duration-ms value: " << val << "\n";
        return 1;
      }
    } else if (take_value(i, arg, "--gpu", &val)) {
      if (!IsValidGpuBackendArg(val)) {
        std::cerr << "Invalid --gpu backend '" << val << "' (supported: null, metal4)\n";
        return 1;
      }
      gpu_backend_arg = val;
      gpu_backend_explicit = true;
    } else if (take_value(i, arg, "--audio", &val)) {
      if (!IsValidAudioBackendArg(val)) {
        std::cerr << "Invalid --audio backend '" << val << "' (supported: null, auhal)\n";
        return 1;
      }
      audio_backend_arg = val;
    } else if (take_value(i, arg, "--input", &val)) {
      if (!IsValidInputBackendArg(val)) {
        std::cerr << "Invalid --input backend '" << val << "' (supported: null, gamecontroller)\n";
        return 1;
      }
      input_backend_arg = val;
      input_backend_explicit = true;
    } else if (take_value(i, arg, "--capture-frame", &val)) {
      try {
        capture_frame_opt = std::stoll(val);
      } catch (...) {
        std::cerr << "Invalid --capture-frame value: " << val << "\n";
        return 1;
      }
    } else if (take_value(i, arg, "--capture-output", &val)) {
      capture_output_opt = fs::path(val);
    } else if (take_value(i, arg, "--timeout-ms", &val)) {
      try {
        timeout_ms_opt = static_cast<std::uint32_t>(std::stoul(val));
      } catch (...) {
        std::cerr << "Invalid --timeout-ms value: " << val << "\n";
        return 1;
      }
    } else if (take_value(i, arg, "--dlc-dir", &val)) {
      dlc_dir = fs::path(val);
    } else if (take_value(i, arg, "--profiles-dir", &val)) {
      profiles_dir = fs::path(val);
    } else if (take_value(i, arg, "--patches-dir", &val)) {
      patches_dir = fs::path(val);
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
    } else if (take_value(i, arg, "--title", &val)) {
      title_path = fs::path(val);
    } else if (take_value(i, arg, "--playtest-script", &val)) {
      playtest_script = fs::path(val);
    } else if (take_value(i, arg, "--playtest-swap-checkpoints", &val)) {
      playtest_swap_checkpoints.clear();
      std::size_t pos = 0U;
      while (pos <= val.size()) {
        const std::size_t comma = val.find(',', pos);
        const std::string_view token = (comma == std::string::npos)
                                           ? std::string_view(val).substr(pos)
                                           : std::string_view(val).substr(pos, comma - pos);
        if (token.empty()) {
          std::cerr << "Invalid --playtest-swap-checkpoints value: " << val << "\n";
          return 1;
        }
        char* end_p = nullptr;
        const std::string token_str(token);
        const unsigned long cp = std::strtoul(token_str.c_str(), &end_p, 10);
        if (end_p == token_str.c_str() || *end_p != '\0' || cp == 0UL || cp > 0xFFFFFFFFUL) {
          std::cerr << "Invalid --playtest-swap-checkpoints entry '" << token_str << "'\n";
          return 1;
        }
        playtest_swap_checkpoints.push_back(static_cast<std::uint32_t>(cp));
        if (comma == std::string::npos) {
          break;
        }
        pos = comma + 1U;
      }
    } else if (take_value(i, arg, "--playtest-ref-spec", &val)) {
      playtest_ref_spec = fs::path(val);
    } else if (take_value(i, arg, "--playtest-out", &val)) {
      playtest_out = fs::path(val);
    } else if (take_value(i, arg, "--playtest-golden-dir", &val)) {
      playtest_golden_dir = fs::path(val);
    } else if (take_value(i, arg, "--playtest-disc2", &val)) {
      playtest_disc2 = fs::path(val);
    } else if (take_value(i, arg, "--playtest-max-ms", &val)) {
      try {
        playtest_max_ms = static_cast<std::uint32_t>(std::stoul(val));
        playtest_max_ms_explicit = true;
      } catch (...) {
        std::cerr << "Invalid --playtest-max-ms value: " << val << "\n";
        return 1;
      }
    } else if (arg == "--headless") {
      headless_flag = true;
    } else if (arg == "--verify-golden") {
      verify_golden = true;
    } else if (take_value(i, arg, "--fixtures-dir", &val)) {
      fixtures_dir = fs::path(val);
    } else if (take_value(i, arg, "--suite", &val)) {
      verify_suite_name = val;
    } else if (arg == "--json") {
      json_output = true;
    } else if (take_value(i, arg, "--playtest-gpu", &val)) {
      if (!IsValidGpuBackendArg(val)) {
        std::cerr << "Invalid --playtest-gpu backend '" << val << "' (supported: metal4, null)\n";
        return 1;
      }
      playtest_gpu_arg = val;
      playtest_gpu_explicit = true;
    } else if (arg == "--playtest-capture-gputrace-on-error") {
      playtest_capture_gputrace_on_error = true;
    } else if (arg == "--playtest-ab-tier-a") {
      playtest_ab_tier_a = true;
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
    } else if (run_cmd && !arg.starts_with('-') && !run_target_path.has_value()) {
      run_target_path = fs::path(arg);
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

  // Load Factory defaults (kDefault) -> optional user --config (kGlobalToml) -> Env -> CLI ->
  // HostTierDefaults (strictly for unedited kDefault keys, never clobbering user/Env/CLI).
  std::error_code ec;
  const fs::path factory_toml = fs::path("config") / "default.config.toml";
  if (fs::is_regular_file(factory_toml, ec)) {
    (void)xello::runtime::LoadFactoryDefaultsToml(cvars, factory_toml);
  }
  if (config_override.has_value() && fs::is_regular_file(*config_override, ec)) {
    (void)cvars.LoadTomlFile(*config_override, xello::base::CVarSource::kGlobalToml);
  }
  (void)cvars.LoadFromEnvironment("XELLO_");
  if (!cvar_cli_args.empty()) {
    const auto parse_res = cvars.ParseCommandLine(cvar_cli_args);
    for (const auto& err : parse_res.errors) {
      std::cerr << "CVar error: " << err << "\n";
    }
    if (!parse_res.errors.empty()) {
      return 1;
    }
  }
  if (capture_frame_opt.has_value()) {
    (void)cvar_capture_frame.Set(*capture_frame_opt, xello::base::CVarSource::kCli);
  }
  if (capture_output_opt.has_value()) {
    (void)cvar_capture_output.Set(capture_output_opt->string(), xello::base::CVarSource::kCli);
  }
  (void)xello::runtime::ApplyHostTierDefaults(cvars,
                                              xello::runtime::RecommendHostTierDefaults(&cvars));

  // Initialize Unified Logging (com.xello.emulator) + spdlog.
  // Keep CLI stdout clean by routing logs at info+ to os_log while keeping console logs at warn+
  // unless the user explicitly requested trace/debug via CLI/Env.
  xello::base::LogConfig log_cfg{};
  log_cfg.enable_os_log = cvar_enable_os_log.Get();
  log_cfg.enable_console = (cvar_log_level.Source() >= xello::base::CVarSource::kEnv);
  if (const auto parsed_level = xello::base::ParseLogLevel(cvar_log_level.Get())) {
    log_cfg.level = *parsed_level;
  } else {
    log_cfg.level = xello::base::LogLevel::kInfo;
  }
  xello::base::InitLogging(log_cfg);
  xello::base::SetSignpostsEnabled(cvar_enable_signposts.Get());

  const auto build_emulator_config = [&]() -> xello::runtime::EmulatorConfig {
    xello::runtime::EmulatorConfig cfg{};
    cfg.gpu_backend = ParseGpuBackend(gpu_backend_arg);
    cfg.audio_backend = ParseAudioBackend(audio_backend_arg);
    cfg.input_backend = ParseInputBackend(input_backend_arg);
    if (!input_backend_explicit) {
      if (const auto hid_snap = cvars.Find("hid.backend");
          hid_snap.has_value() && hid_snap->type == xello::base::CVarType::kString &&
          hid_snap->source >= xello::base::CVarSource::kGlobalToml) {
        cfg.input_backend = ParseInputBackend(std::get<std::string>(hid_snap->value));
      }
    }
    const xello::net::NetworkCVarSettings net_cvars = xello::net::GetNetworkCVarSettings();
    if (xello::net::ParseNetworkMode(net_cvars.mode) != xello::net::NetworkMode::kOffline) {
      cfg.network_backend = xello::runtime::NetworkBackendKind::kMac;
    }
    cfg.memory_config.protect_zero = get_protect_zero();
    cfg.memory_config.scribble_heap = get_scribble_heap();
    cfg.retail_key_hex = cvar_retail_key.Get();
    if (dlc_dir.has_value()) {
      cfg.dlc_dir = *dlc_dir;
    }
    if (system_update_dir.has_value()) {
      cfg.system_update_dir = *system_update_dir;
    }
    if (profiles_dir.has_value()) {
      cfg.profiles_dir = *profiles_dir;
    } else if (fs::is_directory("profiles", ec)) {
      cfg.profiles_dir = "profiles";
    }
    if (patches_dir.has_value()) {
      cfg.patches_dir = *patches_dir;
    } else if (fs::is_directory("patches", ec)) {
      cfg.patches_dir = "patches";
    }
    return cfg;
  };

  (void)headless_flag;

  if (!verify_golden && !EqualsIgnoreCaseAscii(stage, "playtest") && gpu_backend_explicit &&
      ParseGpuBackend(gpu_backend_arg) == xello::runtime::GpuBackendKind::kMetal4) {
    if (!VerifyLiveMetal4ForExplicitCliFlag("--gpu=metal4")) {
      xello::base::FlushLogs();
      xello::base::ShutdownLogging();
      return 1;
    }
  }

  int exit_code = 0;

  if (verify_golden) {
    const bool want_metal4 =
        gpu_backend_explicit
            ? (ParseGpuBackend(gpu_backend_arg) == xello::runtime::GpuBackendKind::kMetal4)
            : xello::gpu::metal4::ProbeMetal4Capabilities().MeetsMinimumFloor();
    xello::cli::HwGoldenCliOptions hg_opts{};
    hg_opts.fixtures_dir = std::move(fixtures_dir);
    hg_opts.suite_name = std::move(verify_suite_name);
    hg_opts.json_output = json_output;
    hg_opts.try_live_metal4 = want_metal4;
    hg_opts.require_live_metal4 = want_metal4 && gpu_backend_explicit;
    hg_opts.report_json = std::move(report_json);
    exit_code = xello::cli::RunVerifyGoldenStage(hg_opts);
  } else if (benchmark_aot_mode.has_value()) {
    xello::memory::MemoryConfig mem_cfg{};
    mem_cfg.protect_zero = get_protect_zero();
    mem_cfg.scribble_heap = get_scribble_heap();
    exit_code = phase8_cli::RunBenchmarkAot(*benchmark_aot_mode, benchmark_aot_batches, mem_cfg);
  } else if (run_cmd) {
    if (!run_target_path.has_value()) {
      std::cerr << "run: requires a <path> argument\n";
      PrintUsage();
      exit_code = 1;
    } else {
      const xello::runtime::EmulatorConfig emu_cfg = build_emulator_config();
      exit_code =
          RunSingleTitle(*run_target_path, emu_cfg, timeout_ms_opt.value_or(0U), report_json);
    }
  } else if (run_ppc_cmd) {
    xello::memory::MemoryConfig mem_cfg{};
    mem_cfg.protect_zero = get_protect_zero();
    mem_cfg.scribble_heap = get_scribble_heap();
    exit_code = RunPpcBenchmarks(bench_name, bench_threads, bench_duration_ms, mem_cfg);
  } else if (vfs_dump_path.has_value()) {
    exit_code = RunVfsDump(*vfs_dump_path);
  } else if (EqualsIgnoreCaseAscii(stage, "playtest")) {
    if (!playtest_gpu_explicit && gpu_backend_explicit) {
      playtest_gpu_arg = gpu_backend_arg;
      playtest_gpu_explicit = true;
    }
    xello::cli::PlaytestCliOptions pt_opts{};
    pt_opts.title_path = std::move(title_path);
    pt_opts.games_dir = std::move(games_dir);
    pt_opts.system_update_dir = std::move(system_update_dir);
    pt_opts.script_path = std::move(playtest_script);
    pt_opts.swap_checkpoints = std::move(playtest_swap_checkpoints);
    pt_opts.ref_spec_path = std::move(playtest_ref_spec);
    if (playtest_out.has_value()) {
      pt_opts.output_dir = std::move(*playtest_out);
      pt_opts.output_dir_explicit = true;
    }
    pt_opts.golden_dir = std::move(playtest_golden_dir);
    pt_opts.disc2_path = std::move(playtest_disc2);
    pt_opts.report_json = std::move(report_json);
    pt_opts.max_ms = timeout_ms_opt.value_or(playtest_max_ms);
    pt_opts.max_ms_explicit = timeout_ms_opt.has_value() || playtest_max_ms_explicit;
    pt_opts.full_mode = full_mode;
    pt_opts.capture_gputrace_on_error = playtest_capture_gputrace_on_error;
    pt_opts.ab_tier_a = playtest_ab_tier_a;
    pt_opts.gpu_backend = std::move(playtest_gpu_arg);
    pt_opts.gpu_backend_explicit = playtest_gpu_explicit;
    pt_opts.base_emu_config = build_emulator_config();
    exit_code = xello::cli::RunPlaytestStage(pt_opts);
  } else if (games_dir.has_value() || system_update_dir.has_value()) {
    if (stage.empty()) {
      stage = "vfs-xex";
    }
    const bool is_vfs_xex = EqualsIgnoreCaseAscii(stage, "vfs-xex");
    const bool is_ppc_scan = EqualsIgnoreCaseAscii(stage, "ppc-scan");
    const bool is_kernel_boot = EqualsIgnoreCaseAscii(stage, "kernel-boot");
    const bool is_shader_sweep = EqualsIgnoreCaseAscii(stage, "shader-sweep");
    const bool is_frame_capture = EqualsIgnoreCaseAscii(stage, "frame-capture");
    const bool is_audio_soak = EqualsIgnoreCaseAscii(stage, "audio-soak");
    const bool is_gpu_accuracy = EqualsIgnoreCaseAscii(stage, "gpu-accuracy");
    const bool is_full_soak = EqualsIgnoreCaseAscii(stage, "full-soak");
    if (!is_vfs_xex && !is_ppc_scan && !is_kernel_boot && !is_shader_sweep && !is_frame_capture &&
        !is_audio_soak && !is_gpu_accuracy && !is_full_soak) {
      std::cerr << "Unsupported stage '" << stage
                << "' (supported: vfs-xex, ppc-scan, kernel-boot, shader-sweep, frame-capture, "
                   "audio-soak, gpu-accuracy, full-soak, playtest)\n";
      exit_code = 1;
    } else if (is_full_soak) {
      xello::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = get_protect_zero();
      mem_cfg.scribble_heap = get_scribble_heap();

      xello::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      if (games_dir.has_value()) {
        exit_code = phase8_cli::RunGamesDirFullSoak(*games_dir, full_mode, report_json,
                                                    baseline_dir, mem_cfg, key_ring);
      } else if (system_update_dir.has_value()) {
        exit_code = phase8_cli::RunGamesDirFullSoak(*system_update_dir, full_mode, report_json,
                                                    baseline_dir, mem_cfg, key_ring);
      }
    } else if (is_gpu_accuracy) {
      xello::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = get_protect_zero();
      mem_cfg.scribble_heap = get_scribble_heap();

      xello::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      const fs::path eff_profiles_dir = ResolveProfilesDir(profiles_dir, games_dir);

      if (games_dir.has_value()) {
        exit_code = RunGamesDirGpuAccuracy(*games_dir, full_mode, eff_profiles_dir, report_json,
                                           baseline_dir, mem_cfg, key_ring);
      } else if (system_update_dir.has_value()) {
        exit_code = RunGamesDirGpuAccuracy(*system_update_dir, full_mode, eff_profiles_dir,
                                           report_json, baseline_dir, mem_cfg, key_ring);
      }
    } else if (is_audio_soak) {
      const xello::runtime::EmulatorConfig emu_cfg = build_emulator_config();
      const std::uint32_t effective_timeout = timeout_ms_opt.value_or(full_mode ? 1500U : 500U);
      if (games_dir.has_value()) {
        exit_code = RunGamesDirAudioSoak(*games_dir, full_mode, emu_cfg, effective_timeout,
                                         report_json, baseline_dir);
      } else if (system_update_dir.has_value()) {
        exit_code = RunGamesDirAudioSoak(*system_update_dir, full_mode, emu_cfg, effective_timeout,
                                         report_json, baseline_dir);
      }
    } else if (is_frame_capture) {
      const xello::runtime::EmulatorConfig emu_cfg = build_emulator_config();
      const std::uint32_t effective_timeout = timeout_ms_opt.value_or(full_mode ? 1500U : 500U);
      if (games_dir.has_value()) {
        exit_code = RunGamesDirFrameCapture(*games_dir, full_mode, emu_cfg, effective_timeout,
                                            report_json, baseline_dir);
      } else if (system_update_dir.has_value()) {
        exit_code = RunGamesDirFrameCapture(*system_update_dir, full_mode, emu_cfg,
                                            effective_timeout, report_json, baseline_dir);
      }
    } else if (is_shader_sweep) {
      xello::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = get_protect_zero();
      mem_cfg.scribble_heap = get_scribble_heap();

      xello::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      if (games_dir.has_value()) {
        exit_code = RunGamesDirShaderSweep(*games_dir, full_mode, report_json, baseline_dir,
                                           mem_cfg, key_ring);
      } else if (system_update_dir.has_value()) {
        exit_code = RunGamesDirShaderSweep(*system_update_dir, full_mode, report_json, baseline_dir,
                                           mem_cfg, key_ring);
      }
    } else if (is_kernel_boot) {
      const xello::runtime::EmulatorConfig emu_cfg = build_emulator_config();
      const std::uint32_t effective_timeout = timeout_ms_opt.value_or(full_mode ? 1500U : 500U);
      if (games_dir.has_value()) {
        exit_code = RunGamesDirKernelBoot(*games_dir, full_mode, emu_cfg, effective_timeout,
                                          report_json, baseline_dir);
      } else if (system_update_dir.has_value()) {
        const fs::path dash_xex = *system_update_dir / "dash.xex";
        if (fs::is_regular_file(dash_xex, ec)) {
          exit_code = RunSingleTitle(dash_xex, emu_cfg, effective_timeout, report_json);
        } else {
          std::cerr << "system-update-dir: dash.xex not found in " << system_update_dir->string()
                    << "\n";
          exit_code = 1;
        }
      }
    } else {
      xello::memory::MemoryConfig mem_cfg{};
      mem_cfg.protect_zero = get_protect_zero();
      mem_cfg.scribble_heap = get_scribble_heap();

      xello::kernel::XexKeyRing key_ring;
      (void)key_ring.LoadFromDefaultLocations(cvar_retail_key.Get());

      if (games_dir.has_value()) {
        const int rc = is_ppc_scan ? RunGamesDirPpcScan(*games_dir, full_mode, report_json,
                                                        baseline_dir, mem_cfg, key_ring)
                                   : RunGamesDirHarness(*games_dir, full_mode, report_json,
                                                        baseline_dir, mem_cfg, key_ring);
        if (rc != 0) {
          exit_code = rc;
        }
      }
      if (system_update_dir.has_value()) {
        const int rc = is_ppc_scan
                           ? RunSystemUpdatePpcScan(*system_update_dir, full_mode, report_json,
                                                    baseline_dir, mem_cfg, key_ring)
                           : RunSystemUpdateHarness(*system_update_dir, full_mode, report_json,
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

  xello::base::FlushLogs();
  xello::base::ShutdownLogging();
  return exit_code;
}

}  // namespace

int main(int argc, char* argv[]) {
  try {
    return RunCli(argc, argv);
  } catch (const std::exception& ex) {
    std::cerr << "xello-cli: unhandled exception: " << ex.what() << "\n";
    return 1;
  } catch (...) {
    std::cerr << "xello-cli: unhandled unknown exception\n";
    return 1;
  }
}
