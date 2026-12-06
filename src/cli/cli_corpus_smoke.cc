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

namespace {

namespace fs = std::filesystem;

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

}  // namespace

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

}  // namespace xello::cli
