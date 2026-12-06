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

#include "cli_internal.h"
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

namespace xello::cli {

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
      << "             [--playtest-max-ms=8000] [--playtest-gpu=metal4|null] [--audio=auhal|null]\n"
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

CliParseResult ParseCliArgs(std::span<const std::string_view> argv_no_prog) {
  CliParseResult res{};
  CliParsedArgs& out = res.args;

  const auto take_value = [&](std::size_t& idx, std::string_view flag, std::string_view prefix,
                              std::string* val_out) -> bool {
    if (flag == prefix) {
      if (idx + 1U >= argv_no_prog.size()) {
        res.error_message = "Missing value for " + std::string(prefix);
        return true;
      }
      *val_out = std::string(argv_no_prog[++idx]);
      return true;
    }
    if (flag.starts_with(prefix) && flag.size() > prefix.size() && flag[prefix.size()] == '=') {
      *val_out = std::string(flag.substr(prefix.size() + 1U));
      return true;
    }
    return false;
  };

  for (std::size_t i = 0U; i < argv_no_prog.size(); ++i) {
    const std::string_view arg = argv_no_prog[i];
    std::string val;

    if (arg == "--version" || arg == "-v") {
      out.show_version = true;
    } else if (arg == "--host-info") {
      out.show_host_info = true;
    } else if (arg == "--help" || arg == "-h") {
      out.show_help = true;
    } else if (arg == "--smoke") {
      out.full_mode = false;
    } else if (arg == "--full") {
      out.full_mode = true;
    } else if (arg == "run") {
      out.run_cmd = true;
    } else if (arg == "run-ppc") {
      out.run_ppc_cmd = true;
    } else if (take_value(i, arg, "--bench", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.bench_name = val;
    } else if (take_value(i, arg, "--benchmark-aot", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.benchmark_aot_mode = val;
    } else if (take_value(i, arg, "--bench-batches", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      try {
        out.benchmark_aot_batches = static_cast<std::uint32_t>(std::stoul(val));
      } catch (...) {
        res.error_message = "Invalid --bench-batches value: " + val;
        return res;
      }
    } else if (take_value(i, arg, "--threads", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      try {
        out.bench_threads = static_cast<std::uint32_t>(std::stoul(val));
      } catch (...) {
        res.error_message = "Invalid --threads value: " + val;
        return res;
      }
    } else if (take_value(i, arg, "--duration-ms", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      try {
        out.bench_duration_ms = static_cast<std::uint32_t>(std::stoul(val));
      } catch (...) {
        res.error_message = "Invalid --duration-ms value: " + val;
        return res;
      }
    } else if (take_value(i, arg, "--gpu", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      if (!IsValidGpuBackendArg(val)) {
        res.error_message = "Invalid --gpu backend '" + val + "' (supported: null, metal4)";
        return res;
      }
      out.gpu_backend_arg = val;
      out.gpu_backend_explicit = true;
    } else if (take_value(i, arg, "--audio", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      if (!IsValidAudioBackendArg(val)) {
        res.error_message = "Invalid --audio backend '" + val + "' (supported: null, auhal)";
        return res;
      }
      out.audio_backend_arg = val;
      out.audio_backend_explicit = true;
    } else if (take_value(i, arg, "--input", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      if (!IsValidInputBackendArg(val)) {
        res.error_message =
            "Invalid --input backend '" + val + "' (supported: null, gamecontroller)";
        return res;
      }
      out.input_backend_arg = val;
      out.input_backend_explicit = true;
    } else if (take_value(i, arg, "--capture-frame", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      try {
        out.capture_frame_opt = std::stoll(val);
      } catch (...) {
        res.error_message = "Invalid --capture-frame value: " + val;
        return res;
      }
    } else if (take_value(i, arg, "--capture-output", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.capture_output_opt = fs::path(val);
    } else if (take_value(i, arg, "--timeout-ms", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      try {
        out.timeout_ms_opt = static_cast<std::uint32_t>(std::stoul(val));
      } catch (...) {
        res.error_message = "Invalid --timeout-ms value: " + val;
        return res;
      }
    } else if (take_value(i, arg, "--dlc-dir", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.dlc_dir = fs::path(val);
    } else if (take_value(i, arg, "--profiles-dir", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.profiles_dir = fs::path(val);
    } else if (take_value(i, arg, "--patches-dir", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.patches_dir = fs::path(val);
    } else if (arg == "vfs-dump") {
      if (i + 1U >= argv_no_prog.size()) {
        res.error_message = "vfs-dump requires a <path> argument";
        return res;
      }
      out.vfs_dump_path = fs::path(argv_no_prog[++i]);
    } else if (take_value(i, arg, "--games-dir", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.games_dir = fs::path(val);
    } else if (take_value(i, arg, "--system-update-dir", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.system_update_dir = fs::path(val);
    } else if (take_value(i, arg, "--title", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.title_path = fs::path(val);
    } else if (take_value(i, arg, "--playtest-script", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.playtest_script = fs::path(val);
    } else if (take_value(i, arg, "--playtest-swap-checkpoints", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.playtest_swap_checkpoints.clear();
      std::size_t pos = 0U;
      while (pos <= val.size()) {
        const std::size_t comma = val.find(',', pos);
        const std::string_view token = (comma == std::string::npos)
                                           ? std::string_view(val).substr(pos)
                                           : std::string_view(val).substr(pos, comma - pos);
        if (token.empty()) {
          res.error_message = "Invalid --playtest-swap-checkpoints value: " + val;
          return res;
        }
        char* end_p = nullptr;
        const std::string token_str(token);
        const unsigned long cp = std::strtoul(token_str.c_str(), &end_p, 10);
        if (end_p == token_str.c_str() || *end_p != '\0' || cp == 0UL || cp > 0xFFFFFFFFUL) {
          res.error_message = "Invalid --playtest-swap-checkpoints entry '" + token_str + "'";
          return res;
        }
        out.playtest_swap_checkpoints.push_back(static_cast<std::uint32_t>(cp));
        if (comma == std::string::npos) {
          break;
        }
        pos = comma + 1U;
      }
    } else if (take_value(i, arg, "--playtest-ref-spec", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.playtest_ref_spec = fs::path(val);
    } else if (take_value(i, arg, "--playtest-out", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.playtest_out = fs::path(val);
    } else if (take_value(i, arg, "--playtest-golden-dir", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.playtest_golden_dir = fs::path(val);
    } else if (take_value(i, arg, "--playtest-disc2", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.playtest_disc2 = fs::path(val);
    } else if (take_value(i, arg, "--playtest-max-ms", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      try {
        out.playtest_max_ms = static_cast<std::uint32_t>(std::stoul(val));
        out.playtest_max_ms_explicit = true;
      } catch (...) {
        res.error_message = "Invalid --playtest-max-ms value: " + val;
        return res;
      }
    } else if (arg == "--headless") {
      out.headless_flag = true;
    } else if (arg == "--verify-golden") {
      out.verify_golden = true;
    } else if (take_value(i, arg, "--fixtures-dir", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.fixtures_dir = fs::path(val);
    } else if (take_value(i, arg, "--suite", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.verify_suite_name = val;
    } else if (arg == "--json") {
      out.json_output = true;
    } else if (take_value(i, arg, "--playtest-gpu", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      if (!IsValidGpuBackendArg(val)) {
        res.error_message =
            "Invalid --playtest-gpu backend '" + val + "' (supported: metal4, null)";
        return res;
      }
      out.playtest_gpu_arg = val;
      out.playtest_gpu_explicit = true;
    } else if (arg == "--playtest-capture-gputrace-on-error") {
      out.playtest_capture_gputrace_on_error = true;
    } else if (arg == "--playtest-ab-tier-a") {
      out.playtest_ab_tier_a = true;
    } else if (take_value(i, arg, "--stage", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.stage = val;
    } else if (take_value(i, arg, "--report-json", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.report_json = fs::path(val);
    } else if (take_value(i, arg, "--baseline-dir", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.baseline_dir = fs::path(val);
    } else if (take_value(i, arg, "--config", &val)) {
      if (!res.error_message.empty()) {
        return res;
      }
      out.config_override = fs::path(val);
    } else if (arg.starts_with("--") && arg.find('.') != std::string_view::npos) {
      out.cvar_cli_args.push_back(arg);
      if (arg.find('=') == std::string_view::npos && i + 1U < argv_no_prog.size() &&
          !argv_no_prog[i + 1U].starts_with("--")) {
        out.cvar_cli_args.push_back(argv_no_prog[++i]);
      }
    } else if (out.run_cmd && !arg.starts_with('-') && !out.run_target_path.has_value()) {
      out.run_target_path = fs::path(arg);
    } else {
      res.error_message = "Unknown option: " + std::string(arg);
      res.print_usage_on_error = true;
      return res;
    }
  }

  res.ok = true;
  return res;
}

}  // namespace xello::cli
