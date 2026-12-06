// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/xma_context.h"
#include "xello/apu/xma_decoder.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/gpu/common/command_processor.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/common/pm4.h"
#include "xello/gpu/common/primitive_processor.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/gpu/common/xenos.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/edram_rov.h"
#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/gpu/metal4/metal4_barrier_tracker.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/gpu/ucode/ucode_analyzer.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/input_system.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xex_module.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"
#include "xello/vfs/zarchive_device.h"

#include "playtest_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bitset>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <iomanip>
#include <limits>
#include <mach/mach.h>
#include <memory>
#include <mutex>
#include <sstream>
#include <thread>
#include <toml++/toml.hpp>
#include <utility>

namespace xello::runtime {

namespace {

namespace fs = std::filesystem;

using detail::ComputeCrc32;
using detail::EqualsIgnoreCaseAscii;
using detail::FormatHex32;
using detail::JsonEscape;
using detail::UpdateCrc32;

}  // namespace

// ============================================================================
// P2-1 / Sprint #10: 10-Suite Clean-Room Hardware Micro-Test ROM & Golden Verifier
// ============================================================================

namespace {

constexpr std::array<std::string_view, 10U> k_canonical_hw_golden_suites = {
    "hw_vmx128_d3d_pack",     "hw_ppc_llsc_mem",        "hw_xenos_edram_alias",
    "hw_xenos_msaa_centroid", "hw_xenos_alu_cube_kill", "hw_xenos_memexport_tess",
    "hw_xma2_loop_straddle",  "hw_xenos_tess_patches",  "hw_xenos_cube_array_resolve",
    "hw_krnl_dll_tls_seh",
};

[[nodiscard]] std::uint32_t ComputeBigEndianWordsCrc32(
    std::span<const std::uint32_t> words) noexcept {
  std::uint32_t crc = 0xFFFFFFFFU;
  for (const std::uint32_t w : words) {
    const std::array<std::uint8_t, 4U> be = {
        static_cast<std::uint8_t>((w >> 24U) & 0xFFU),
        static_cast<std::uint8_t>((w >> 16U) & 0xFFU),
        static_cast<std::uint8_t>((w >> 8U) & 0xFFU),
        static_cast<std::uint8_t>(w & 0xFFU),
    };
    crc = UpdateCrc32(crc, be);
  }
  return crc ^ 0xFFFFFFFFU;
}

[[nodiscard]] bool ParseU32Node(const toml::node& node, std::uint32_t* out_val) noexcept {
  if (const auto* iv = node.as_integer()) {
    const std::int64_t raw = iv->get();
    constexpr std::int64_t k_max_u32 = 0xFFFFFFFFLL;
    if (raw < 0 || raw > k_max_u32) {
      return false;
    }
    *out_val = static_cast<std::uint32_t>(raw);
    return true;
  }
  if (const auto* sv = node.as_string()) {
    const std::string& s = sv->get();
    if (s.empty()) {
      return false;
    }
    char* end_ptr = nullptr;
    const unsigned long parsed = std::strtoul(s.c_str(), &end_ptr, 0);
    if (end_ptr == s.c_str() || *end_ptr != '\0' || parsed > 0xFFFFFFFFUL) {
      return false;
    }
    *out_val = static_cast<std::uint32_t>(parsed);
    return true;
  }
  return false;
}

[[nodiscard]] bool ParseRequiredU32(const toml::table& tbl, std::string_view key,
                                    std::uint32_t* out_val, std::string* err) {
  const toml::node* n = tbl.get(key);
  if (n == nullptr || !ParseU32Node(*n, out_val)) {
    *err = "Missing or invalid uint32 key '" + std::string(key) + "'";
    return false;
  }
  return true;
}

[[nodiscard]] bool ParseRequiredU32Array(const toml::table& tbl, std::string_view key,
                                         std::vector<std::uint32_t>* out_words, std::string* err) {
  const auto* arr = tbl[key].as_array();
  if (arr == nullptr || arr->empty()) {
    *err = "Missing or empty uint32 array '" + std::string(key) + "'";
    return false;
  }
  out_words->clear();
  out_words->reserve(arr->size());
  for (std::size_t i = 0U; i < arr->size(); ++i) {
    std::uint32_t v = 0U;
    if (!ParseU32Node((*arr)[i], &v)) {
      *err = "Invalid uint32 element at " + std::string(key) + "[" + std::to_string(i) + "]";
      return false;
    }
    out_words->push_back(v);
  }
  return true;
}

// ----------------------------------------------------------------------------
// Suite 1: hw_vmx128_d3d_pack (Tier-1 JIT + Tier-2 .xlaot AOT Parity)
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteVmx128D3dPack(const toml::table& manifest,
                                         HwGoldenSuiteResult* suite_res,
                                         std::vector<std::uint32_t>* out_words, std::string* err) {
  std::uint32_t code_base_va = 0U;
  std::uint32_t input_base_va = 0U;
  std::uint32_t output_base_va = 0U;
  std::vector<std::uint32_t> rom_words;
  std::vector<std::uint32_t> input_words;
  if (!ParseRequiredU32(manifest, "code_base_va", &code_base_va, err) ||
      !ParseRequiredU32(manifest, "input_base_va", &input_base_va, err) ||
      !ParseRequiredU32(manifest, "output_base_va", &output_base_va, err) ||
      !ParseRequiredU32Array(manifest, "ppc_rom_words", &rom_words, err) ||
      !ParseRequiredU32Array(manifest, "input_words", &input_words, err)) {
    return false;
  }

  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize 512 MiB UMA Memory";
    return false;
  }
  if (!mem.AllocateAt(0x82000000U, 0x00200000U, memory::PageAccess::kExecuteReadWrite)) {
    *err = "Failed to allocate guest code/data region [0x82000000, +2 MiB)";
    return false;
  }

  for (std::size_t i = 0U; i < rom_words.size(); ++i) {
    mem.Write<std::uint32_t>(code_base_va + static_cast<std::uint32_t>(i * 4U), rom_words[i]);
  }
  for (std::size_t i = 0U; i < input_words.size(); ++i) {
    mem.Write<std::uint32_t>(input_base_va + static_cast<std::uint32_t>(i * 4U), input_words[i]);
  }

  constexpr std::uint32_t k_ushort2_pc = 0x82010000U;
  const auto build_ushort2_hir = [](cpu::hir::HIRBuilder& ub) {
    auto* v_in = ub.LoadContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfVr(1U)),
                                cpu::hir::TypeName::kVec128);
    auto* v_pack_in = ub.LoadContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfVr(4U)),
                                     cpu::hir::TypeName::kVec128);
    auto* v_unpacked = ub.VecUnpack(v_in, cpu::hir::PackType::kUShort2);
    ub.StoreContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfVr(2U)), v_unpacked);
    auto* packed_rt = ub.VecPack(v_pack_in, ub.LoadZero(cpu::hir::TypeName::kVec128),
                                 cpu::hir::PackType::kUShort2);
    ub.StoreContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfVr(3U)), packed_rt);
    ub.Return();
    ub.Finalize();
  };

  const auto run_vmx_workload = [&](cpu::a64::A64Backend& exec_backend, std::string_view tier_name,
                                    std::vector<std::uint32_t>* dst_words) -> bool {
    mem.ZeroGuest(output_base_va, 64U * sizeof(std::uint32_t));
    cpu::ppc::PPCContext ctx{};
    ctx.r[3] = input_base_va;
    ctx.r[4] = output_base_va;
    ctx.r[5] = 0x0000000100000000ULL;
    ctx.r[6] = 1ULL;
    ctx.r[7] = 0x7FFFFFFFULL;
    ctx.r[8] = 1ULL;
    if (!exec_backend.Execute(&ctx, code_base_va)) {
      *err = std::string(tier_name) + " Execute failed on hw_vmx128_d3d_pack ROM";
      return false;
    }

    cpu::ppc::PPCContext uctx{};
    uctx.v[1].u32[3] = 0xABCD1234U;
    uctx.v[4].u32[0] = 0x4040ABCDU;
    uctx.v[4].u32[1] = 0x40401234U;
    if (!exec_backend.Execute(&uctx, k_ushort2_pc)) {
      *err = std::string(tier_name) + " Execute failed on PackType::kUShort2 probe";
      return false;
    }
    if (uctx.v[2].u32[2] != 0x00000000U || uctx.v[2].u32[3] != 0x3F800000U ||
        uctx.v[3].u32[3] != 0xABCD1234U) {
      *err = std::string(tier_name) + " PackType::kUShort2 Z/W or round-trip mismatch";
      return false;
    }
    mem.Write<std::uint32_t>(output_base_va + 62U * 4U, uctx.v[2].u32[0]);
    mem.Write<std::uint32_t>(output_base_va + 63U * 4U, uctx.v[2].u32[1]);

    dst_words->resize(64U);
    for (std::uint32_t i = 0U; i < 64U; ++i) {
      (*dst_words)[i] = mem.Read<std::uint32_t>(output_base_va + i * 4U);
    }

    std::array<std::uint8_t, 64U * sizeof(std::uint32_t)> raw_guest{};
    mem.CopyFromGuest(raw_guest.data(), output_base_va, raw_guest.size());
    if (ComputeCrc32(raw_guest) != ComputeBigEndianWordsCrc32(*dst_words)) {
      *err = std::string(tier_name) + " guest RAM big-endian layout mismatch at 0x82100000";
      return false;
    }
    return true;
  };

  // --- Tier-1 Baseline JIT Execution ---
  {
    cpu::a64::A64Backend backend;
    cpu::a64::A64BackendConfig cfg{};
    cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    if (!backend.Initialize(&mem, cfg)) {
      *err = "Failed to initialize Tier-1 A64Backend MAP_JIT";
      return false;
    }

    cpu::hir::HIRBuilder builder;
    cpu::ppc::PpcFrontendOptions fe_opts{};
    fe_opts.optimize = true;
    fe_opts.validate_hir = true;
    const auto tr = cpu::ppc::PpcFrontend::TranslateFunction(
        mem, code_base_va, code_base_va + static_cast<std::uint32_t>(rom_words.size() * 4U),
        builder, fe_opts);
    if (!tr.ok) {
      *err = "PpcFrontend::TranslateFunction failed: " + tr.error;
      return false;
    }
    const auto comp = backend.CompileHIR(builder.Module(), code_base_va, "hw_vmx128_d3d_pack.rom");
    if (!comp.ok) {
      *err = "A64Backend::CompileHIR failed: " + comp.error;
      return false;
    }

    cpu::hir::HIRBuilder ub;
    build_ushort2_hir(ub);
    if (!backend.CompileHIR(ub.Module(), k_ushort2_pc, "ushort2_probe").ok) {
      *err = "Failed to compile PackType::kUShort2 Tier-1 A64 probe";
      return false;
    }

    if (!run_vmx_workload(backend, "Tier-1 JIT", out_words)) {
      return false;
    }
    if (!backend.code_cache().AuditAllCommittedCode().IsClean()) {
      *err = "Tier-1 A64CodeCache::AuditAllCommittedCode detected forbidden ARM64 instructions";
      return false;
    }
  }

  // --- Tier-2 Optimizing .xlaot AOT Parity Execution ---
  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_checked = true;
    suite_res->tier2_aot_parity_passed = false;
  }
  {
    cpu::a64::A64Backend aot_backend;
    cpu::a64::A64BackendConfig aot_cfg{};
    aot_cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    aot_cfg.install_exception_handler = false;
    if (!aot_backend.Initialize(&mem, aot_cfg)) {
      *err = "Failed to initialize Tier-2 AOT A64Backend";
      return false;
    }

    cpu::aot::AotCompileOptions aot_opts{};
    aot_opts.validate_hir = true;
    aot_opts.guest_code_base = aot_backend.code_cache().guest_code_base();
    aot_opts.guest_code_size = aot_backend.code_cache().guest_code_size();
    cpu::aot::AotCompiler compiler(aot_backend.features(), aot_opts);

    const auto aot_rom = compiler.CompileGuestFunction(
        mem, code_base_va, code_base_va + static_cast<std::uint32_t>(rom_words.size() * 4U));
    if (!aot_rom.ok || !aot_rom.audit_report.IsClean()) {
      *err = "Tier-2 AotCompiler::CompileGuestFunction failed for hw_vmx128_d3d_pack: " +
             aot_rom.error;
      return false;
    }

    cpu::hir::HIRBuilder ub_aot;
    build_ushort2_hir(ub_aot);
    const auto aot_ushort2 = compiler.CompileHIR(ub_aot.Module(), k_ushort2_pc, 4U);
    if (!aot_ushort2.ok || !aot_ushort2.audit_report.IsClean()) {
      *err = "Tier-2 AotCompiler::CompileHIR failed for ushort2_probe: " + aot_ushort2.error;
      return false;
    }

    cpu::aot::AotArchive archive{};
    const std::span<const std::uint8_t> rom_bytes(
        reinterpret_cast<const std::uint8_t*>(rom_words.data()),
        rom_words.size() * sizeof(std::uint32_t));
    archive.xex_sha256 = cpu::aot::ComputeSha256(rom_bytes);
    archive.cpu_feature_mask = cpu::aot::ComputeCpuFeatureMask(aot_backend.features());
    archive.functions.push_back(aot_rom.function);
    archive.functions.push_back(aot_ushort2.function);

    std::vector<std::uint8_t> xlaot_bytes;
    if (cpu::aot::SerializeArchive(archive, xlaot_bytes) != cpu::aot::AotFormatStatus::kOk) {
      *err = "Tier-2 .xlaot SerializeArchive failed for hw_vmx128_d3d_pack";
      return false;
    }
    cpu::aot::AotArchive decoded_archive{};
    if (cpu::aot::DeserializeArchive(xlaot_bytes, archive.xex_sha256, archive.cpu_feature_mask,
                                     decoded_archive) != cpu::aot::AotFormatStatus::kOk) {
      *err = "Tier-2 .xlaot DeserializeArchive failed for hw_vmx128_d3d_pack";
      return false;
    }

    cpu::aot::AotLoader loader;
    const auto load_res = loader.LoadArchive(
        decoded_archive, cpu::aot::AotRuntimeSymbols::FromBackend(aot_backend),
        aot_backend.code_cache(), &mem.shadow_page_table(), &aot_backend.symbol_table());
    if (!load_res.ok || !load_res.audit_report.IsClean() || load_res.loaded_function_count != 2U) {
      *err = "Tier-2 AotLoader::LoadArchive failed for hw_vmx128_d3d_pack: " + load_res.error;
      loader.Unload();
      return false;
    }
    void* const aot_rom_entry = loader.LookupAotEntry(code_base_va);
    void* const aot_u2_entry = loader.LookupAotEntry(k_ushort2_pc);
    if (aot_rom_entry == nullptr || aot_u2_entry == nullptr ||
        aot_backend.code_cache().LookupCompiledEntry(code_base_va) != aot_rom_entry ||
        aot_backend.code_cache().LookupCompiledEntry(k_ushort2_pc) != aot_u2_entry) {
      *err = "Tier-2 .xlaot entries did not bind into A64CodeCache indirection table";
      loader.Unload();
      return false;
    }

    std::vector<std::uint32_t> tier2_words;
    const bool t2_ok = run_vmx_workload(aot_backend, "Tier-2 .xlaot AOT", &tier2_words);
    const std::uint64_t gameplay_wx = loader.gameplay_wx_toggles();
    loader.Unload();
    if (!t2_ok) {
      return false;
    }
    if (gameplay_wx != 0U) {
      *err = "Tier-2 .xlaot execution triggered non-zero gameplay MAP_JIT W^X toggles";
      return false;
    }
    const std::uint32_t tier1_crc = ComputeBigEndianWordsCrc32(*out_words);
    const std::uint32_t tier2_crc = ComputeBigEndianWordsCrc32(tier2_words);
    if (tier2_words != *out_words || tier2_crc != tier1_crc) {
      *err = "Tier-1 JIT vs Tier-2 .xlaot AOT CRC32 parity mismatch (Tier-1=" +
             FormatHex32(tier1_crc) + ", Tier-2=" + FormatHex32(tier2_crc) + ")";
      return false;
    }
  }

  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_passed = true;
  }
  return true;
}

// ----------------------------------------------------------------------------
// Suite 2: hw_ppc_llsc_mem (Tier-1 JIT + Tier-2 .xlaot AOT Parity)
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuitePpcLlscMem(const toml::table& manifest, HwGoldenSuiteResult* suite_res,
                                      std::vector<std::uint32_t>* out_words, std::string* err) {
  std::uint32_t output_base_va = 0U;
  std::vector<std::uint32_t> llsc_inc32_rom;
  std::vector<std::uint32_t> llsc_inc64_rom;
  std::vector<std::uint32_t> mirror_dcbz_rom;
  if (!ParseRequiredU32(manifest, "output_base_va", &output_base_va, err) ||
      !ParseRequiredU32Array(manifest, "llsc_inc32_rom_words", &llsc_inc32_rom, err) ||
      !ParseRequiredU32Array(manifest, "llsc_inc64_rom_words", &llsc_inc64_rom, err) ||
      !ParseRequiredU32Array(manifest, "mirror_dcbz_rom_words", &mirror_dcbz_rom, err)) {
    return false;
  }

  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize 512 MiB UMA Memory";
    return false;
  }
  if (!mem.AllocateAt(0x82000000U, 0x00200000U, memory::PageAccess::kExecuteReadWrite)) {
    *err = "Failed to allocate guest code/output region";
    return false;
  }
  const std::uint32_t phys_mirror_64k = mem.AllocatePhysical(
      0x10000U, 0x10000U, memory::PageAccess::kReadWrite, memory::PhysicalMirror::kMirror64K);
  if (phys_mirror_64k == 0U) {
    *err = "Failed to allocate 64 KiB physical RAM block";
    return false;
  }

  constexpr std::uint32_t pc_inc32 = 0x82000000U;
  constexpr std::uint32_t pc_inc64 = 0x82000100U;
  constexpr std::uint32_t pc_mirror_dcbz = 0x82000200U;
  constexpr std::uint32_t pc_lse_add = 0x82000300U;

  const auto write_rom = [&](std::uint32_t pc, std::span<const std::uint32_t> words) {
    for (std::size_t i = 0U; i < words.size(); ++i) {
      mem.Write<std::uint32_t>(pc + static_cast<std::uint32_t>(i * 4U), words[i]);
    }
  };
  write_rom(pc_inc32, llsc_inc32_rom);
  write_rom(pc_inc64, llsc_inc64_rom);
  write_rom(pc_mirror_dcbz, mirror_dcbz_rom);

  const auto build_lse_add_hir = [](cpu::hir::HIRBuilder& lb) {
    auto* ea = lb.LoadContext(static_cast<std::uint32_t>(cpu::ppc::OffsetOfGpr(3U)),
                              cpu::hir::TypeName::kInt32);
    (void)lb.AtomicAdd(ea, lb.LoadConstantUint32(1U), cpu::hir::MemFlags::kBigEndian);
    lb.Return();
    lb.Finalize();
  };

  const auto run_llsc_workload = [&](cpu::a64::A64Backend& exec_backend, std::string_view tier_name,
                                     std::array<std::uint32_t, 20U>* out_results) -> bool {
    mem.ZeroGuest(phys_mirror_64k, 0x10000U);
    mem.ZeroGuest(output_base_va, 20U * sizeof(std::uint32_t));

    const auto init_ctx_ptrs = [&](cpu::ppc::PPCContext* ctx) noexcept {
      ctx->virtual_membase = mem.virtual_membase();
      ctx->physical_membase = mem.physical_ram_backing_rw();
      ctx->dirty_table_base = mem.dirty_table_base();
    };

    // 1. Uncontended 32-bit lwarx/stwcx. + 4-thread lwarx/stwcx. + 4-thread 64-bit ldarx/stdcx.
    const std::uint32_t cnt32_single_addr = phys_mirror_64k + 0x000U;
    const std::uint32_t cnt32_mt_addr = phys_mirror_64k + 0x080U;
    const std::uint32_t cnt64_mt_addr = phys_mirror_64k + 0x100U;
    {
      cpu::ppc::PPCContext ctx{};
      ctx.r[3] = cnt32_single_addr;
      ctx.r[4] = 1ULL;
      if (!exec_backend.Execute(&ctx, pc_inc32)) {
        *err = std::string(tier_name) + " single-thread llsc_inc32 failed";
        return false;
      }
    }
    {
      constexpr std::uint32_t k_threads = 4U;
      constexpr std::uint64_t k_iters32 = 2500ULL;
      std::vector<std::thread> threads;
      threads.reserve(k_threads);
      for (std::uint32_t t = 0U; t < k_threads; ++t) {
        threads.emplace_back([&, t]() {
          cpu::ppc::PPCContext ctx{};
          ctx.thread_id = t;
          ctx.r[3] = cnt32_mt_addr;
          ctx.r[4] = k_iters32;
          (void)exec_backend.Execute(&ctx, pc_inc32);
        });
      }
      for (auto& th : threads) {
        th.join();
      }
    }
    {
      constexpr std::uint32_t k_threads = 4U;
      constexpr std::uint64_t k_iters64 = 500ULL;
      std::vector<std::thread> threads;
      threads.reserve(k_threads);
      for (std::uint32_t t = 0U; t < k_threads; ++t) {
        threads.emplace_back([&, t]() {
          cpu::ppc::PPCContext ctx{};
          ctx.thread_id = t;
          ctx.r[3] = cnt64_mt_addr;
          ctx.r[4] = k_iters64;
          ctx.r[6] = 0x0000000100000003ULL;
          (void)exec_backend.Execute(&ctx, pc_inc64);
        });
      }
      for (auto& th : threads) {
        th.join();
      }
    }

    const auto cnt32_single = mem.Read<std::uint32_t>(cnt32_single_addr);
    const auto cnt32_mt = mem.Read<std::uint32_t>(cnt32_mt_addr);
    const auto cnt64_mt = mem.Read<std::uint64_t>(cnt64_mt_addr);

    // 2. Cross-offset 128 B granule LL/SC vs FEAT_LSE & raw atomic RMW (P2-3)
    const std::uint32_t granule_base = phys_mirror_64k + 0x200U;
    mem.Write<std::uint32_t>(granule_base + 0U, 0xAAAA0001U);
    mem.Write<std::uint32_t>(granule_base + 4U, 0xBBBB0002U);
    cpu::ppc::PPCContext c_uncontended{};
    init_ctx_ptrs(&c_uncontended);
    (void)exec_backend.reservation_table().LoadAcquireReserve32(&c_uncontended, granule_base + 0U,
                                                                true);
    const std::uint32_t cross_uncontended_ok =
        exec_backend.reservation_table().StoreReleaseConditional32(
            &c_uncontended, granule_base + 4U, 0xCAFE0001U, true);
    const auto cross_uncontended_val = mem.Read<std::uint32_t>(granule_base + 4U);

    mem.Write<std::uint32_t>(granule_base + 0U, 0x00000010U);
    mem.Write<std::uint32_t>(granule_base + 4U, 0x11112222U);
    cpu::ppc::PPCContext c_lse_victim{};
    init_ctx_ptrs(&c_lse_victim);
    (void)exec_backend.reservation_table().LoadAcquireReserve32(&c_lse_victim, granule_base + 0U,
                                                                true);
    {
      cpu::ppc::PPCContext c_lse_writer{};
      c_lse_writer.r[3] = granule_base + 0U;
      if (!exec_backend.Execute(&c_lse_writer, pc_lse_add)) {
        *err = std::string(tier_name) + " FEAT_LSE AtomicAdd execution failed";
        return false;
      }
    }
    const std::uint32_t cross_lse_committed =
        exec_backend.reservation_table().StoreReleaseConditional32(&c_lse_victim, granule_base + 4U,
                                                                   0xBAD00001U, true);
    const auto cross_lse_preserved = mem.Read<std::uint32_t>(granule_base + 4U);

    mem.Write<std::uint32_t>(granule_base + 16U, 0x55556666U);
    mem.Write<std::uint32_t>(granule_base + 20U, 0x33334444U);
    cpu::ppc::PPCContext c_p23_32{};
    init_ctx_ptrs(&c_p23_32);
    (void)exec_backend.reservation_table().LoadAcquireReserve32(&c_p23_32, granule_base + 16U,
                                                                true);
    {
      auto* raw_x = reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(granule_base + 16U));
      (void)__atomic_fetch_xor(raw_x, std::byteswap(0x00000001U), __ATOMIC_ACQ_REL);
    }
    const std::uint32_t p23_cross32_committed =
        exec_backend.reservation_table().StoreReleaseConditional32(&c_p23_32, granule_base + 20U,
                                                                   0xBAD00002U, true);

    mem.Write<std::uint64_t>(granule_base + 32U, 0x0102030405060708ULL);
    mem.Write<std::uint64_t>(granule_base + 40U, 0x1122334455667788ULL);
    cpu::ppc::PPCContext c_p23_64{};
    init_ctx_ptrs(&c_p23_64);
    (void)exec_backend.reservation_table().LoadAcquireReserve64(&c_p23_64, granule_base + 32U,
                                                                true);
    {
      auto* raw_x64 = reinterpret_cast<std::uint64_t*>(mem.TranslateVirtual(granule_base + 32U));
      (void)__atomic_fetch_xor(raw_x64, std::byteswap(0x1ULL), __ATOMIC_ACQ_REL);
    }
    const std::uint32_t p23_cross64_committed =
        exec_backend.reservation_table().StoreReleaseConditional64(&c_p23_64, granule_base + 40U,
                                                                   0xBAD0BAD0BAD0BAD0ULL, true);

    cpu::ppc::PPCContext c_diff_granule{};
    init_ctx_ptrs(&c_diff_granule);
    (void)exec_backend.reservation_table().LoadAcquireReserve32(&c_diff_granule, granule_base,
                                                                true);
    const std::uint32_t cross_granule_committed =
        exec_backend.reservation_table().StoreReleaseConditional32(
            &c_diff_granule, granule_base + 128U, 0xBAD00003U, true);

    // 3 & 4 & 5. Physical mirrors (0xA, 0xC, +0x1000 0xE) + dcbz/dcbz128 + 4 KiB DirtyTracker
    const std::uint32_t phys_off = memory::Memory::PhysicalMirrorToPhysical(phys_mirror_64k);
    const std::uint32_t page0_phys = phys_off + 0x2000U;
    const std::uint32_t page1_phys = phys_off + 0x3000U;
    const std::uint32_t mirror_a = memory::physical_mirror_64k_base | page0_phys;
    const std::uint32_t mirror_c = memory::physical_mirror_16m_base | page0_phys;
    const std::uint32_t mirror_e =
        memory::physical_mirror_4k_base | (page0_phys - memory::physical_mirror_4k_offset);

    const std::uint32_t dcbz_region = memory::physical_mirror_64k_base | page1_phys;
    mem.FillGuest(dcbz_region, 0xAAU, 384U);

    mem.dirty_tracker().ResetAllClean();
    const std::uint32_t clean_before =
        mem.dirty_tracker().HasDirtyPagesInRange(page0_phys, 0x2000U) ? 1U : 0U;

    const std::uint32_t mirror_probe_out = output_base_va + 11U * 4U;
    {
      cpu::ppc::PPCContext mctx{};
      mctx.r[3] = mirror_a;
      mctx.r[4] = mirror_c;
      mctx.r[5] = mirror_e;
      mctx.r[6] = 0xA55A1337U;
      mctx.r[7] = dcbz_region + 128U + 37U;
      mctx.r[8] = dcbz_region + 256U + 99U;
      mctx.r[9] = mirror_probe_out;
      if (!exec_backend.Execute(&mctx, pc_mirror_dcbz)) {
        *err = std::string(tier_name) + " mirror_dcbz PPC ROM execution failed";
        return false;
      }
    }

    const auto read_c = mem.Read<std::uint32_t>(mirror_probe_out + 0U);
    const auto read_e = mem.Read<std::uint32_t>(mirror_probe_out + 4U);
    const auto e_shift_delta = static_cast<std::uint32_t>(
        memory::Memory::TranslateVirtualOffset(0xE0000000U) - 0xE0000000ULL);

    const auto count_nonzero_128 = [&](std::uint32_t base_va) -> std::uint32_t {
      std::array<std::uint8_t, 128U> buf{};
      mem.CopyFromGuest(buf.data(), base_va, buf.size());
      std::uint32_t nz = 0U;
      for (const std::uint8_t b : buf) {
        if (b != 0U) {
          ++nz;
        }
      }
      return nz;
    };
    const std::uint32_t l0_nz = count_nonzero_128(dcbz_region + 0U);
    const std::uint32_t l1_nz = count_nonzero_128(dcbz_region + 128U);
    const std::uint32_t l2_nz = count_nonzero_128(dcbz_region + 256U);

    const std::uint32_t page0_idx = page0_phys >> memory::guest_page_shift_4k;
    const std::uint32_t page1_idx = page1_phys >> memory::guest_page_shift_4k;
    const bool dirty_both_consumers =
        mem.dirty_tracker().IsPageDirty(page0_idx, memory::DirtyConsumer::kTextureCache) &&
        mem.dirty_tracker().IsPageDirty(page0_idx, memory::DirtyConsumer::kVertexBufferCache) &&
        mem.dirty_tracker().IsPageDirty(page1_idx, memory::DirtyConsumer::kTextureCache) &&
        mem.dirty_tracker().IsPageDirty(page1_idx, memory::DirtyConsumer::kVertexBufferCache);
    const std::uint32_t consumed_pages = mem.dirty_tracker().ConsumeDirtyPagesInRange(
        page0_phys, 0x2000U, [](std::uint32_t) noexcept {}, memory::DirtyConsumer::kTextureCache);

    *out_results = {
        cnt32_single,
        cnt32_mt,
        static_cast<std::uint32_t>(cnt64_mt >> 32U),
        static_cast<std::uint32_t>(cnt64_mt & 0xFFFFFFFFULL),
        cross_uncontended_ok,
        cross_uncontended_val,
        cross_lse_committed,
        cross_lse_preserved,
        p23_cross32_committed,
        p23_cross64_committed,
        cross_granule_committed,
        read_c,
        read_e,
        e_shift_delta,
        l0_nz,
        l1_nz,
        l2_nz,
        clean_before,
        dirty_both_consumers ? 1U : 0U,
        consumed_pages,
    };
    return true;
  };

  std::array<std::uint32_t, 20U> tier1_results{};

  // --- Tier-1 Baseline JIT Execution ---
  {
    cpu::a64::A64Backend backend;
    cpu::a64::A64BackendConfig cfg{};
    cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    if (!backend.Initialize(&mem, cfg)) {
      *err = "Failed to initialize Tier-1 A64Backend";
      return false;
    }

    const auto compile_ppc_slice = [&](std::uint32_t pc, std::span<const std::uint32_t> words,
                                       bool disable_lse_fusion, std::string_view label) -> bool {
      cpu::hir::HIRBuilder b;
      cpu::ppc::PpcFrontendOptions fe_opts{};
      fe_opts.optimize = !disable_lse_fusion;
      fe_opts.validate_hir = true;
      const auto tr = cpu::ppc::PpcFrontend::TranslateFunction(
          mem, pc, pc + static_cast<std::uint32_t>(words.size() * 4U), b, fe_opts);
      if (!tr.ok) {
        *err = "TranslateFunction(" + std::string(label) + ") failed: " + tr.error;
        return false;
      }
      if (disable_lse_fusion) {
        cpu::hir::CompilerOptions copts = cpu::ppc::PpcFrontend::MakeCompilerOptions(fe_opts);
        copts.enable_memory_sequence_combination = false;
        if (!cpu::hir::PassManager::RunDefaultPipeline(b.Module(), copts).ok) {
          *err = "PassManager failed on " + std::string(label);
          return false;
        }
      }
      const auto comp = backend.CompileHIR(b.Module(), pc, label);
      if (!comp.ok) {
        *err = "CompileHIR(" + std::string(label) + ") failed: " + comp.error;
        return false;
      }
      return true;
    };

    if (!compile_ppc_slice(pc_inc32, llsc_inc32_rom, /*disable_lse_fusion=*/true, "llsc_inc32") ||
        !compile_ppc_slice(pc_inc64, llsc_inc64_rom, /*disable_lse_fusion=*/true, "llsc_inc64") ||
        !compile_ppc_slice(pc_mirror_dcbz, mirror_dcbz_rom, /*disable_lse_fusion=*/false,
                           "mirror_dcbz")) {
      return false;
    }

    cpu::hir::HIRBuilder lb;
    build_lse_add_hir(lb);
    if (!backend.CompileHIR(lb.Module(), pc_lse_add, "lse_atomic_add").ok) {
      *err = "Failed to compile Tier-1 FEAT_LSE AtomicAdd function";
      return false;
    }

    if (!run_llsc_workload(backend, "Tier-1 JIT", &tier1_results)) {
      return false;
    }
    if (!backend.code_cache().AuditAllCommittedCode().IsClean()) {
      *err = "Tier-1 A64CodeCache audit failed on hw_ppc_llsc_mem";
      return false;
    }
  }

  // --- Tier-2 Optimizing .xlaot AOT Parity Execution ---
  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_checked = true;
    suite_res->tier2_aot_parity_passed = false;
  }
  {
    cpu::a64::A64Backend aot_backend;
    cpu::a64::A64BackendConfig aot_cfg{};
    aot_cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    aot_cfg.install_exception_handler = false;
    if (!aot_backend.Initialize(&mem, aot_cfg)) {
      *err = "Failed to initialize Tier-2 AOT A64Backend for hw_ppc_llsc_mem";
      return false;
    }

    cpu::aot::AotCompileOptions aot_opts{};
    aot_opts.validate_hir = true;
    aot_opts.guest_code_base = aot_backend.code_cache().guest_code_base();
    aot_opts.guest_code_size = aot_backend.code_cache().guest_code_size();
    cpu::aot::AotCompiler compiler(aot_backend.features(), aot_opts);

    const auto aot_inc32 = compiler.CompileGuestFunction(
        mem, pc_inc32, pc_inc32 + static_cast<std::uint32_t>(llsc_inc32_rom.size() * 4U));
    const auto aot_inc64 = compiler.CompileGuestFunction(
        mem, pc_inc64, pc_inc64 + static_cast<std::uint32_t>(llsc_inc64_rom.size() * 4U));
    const auto aot_mirror = compiler.CompileGuestFunction(
        mem, pc_mirror_dcbz,
        pc_mirror_dcbz + static_cast<std::uint32_t>(mirror_dcbz_rom.size() * 4U));
    cpu::hir::HIRBuilder lb_aot;
    build_lse_add_hir(lb_aot);
    const auto aot_lse = compiler.CompileHIR(lb_aot.Module(), pc_lse_add, 4U);

    if (!aot_inc32.ok || !aot_inc32.audit_report.IsClean() || !aot_inc64.ok ||
        !aot_inc64.audit_report.IsClean() || !aot_mirror.ok || !aot_mirror.audit_report.IsClean() ||
        !aot_lse.ok || !aot_lse.audit_report.IsClean()) {
      *err = "Tier-2 AotCompiler failed compiling hw_ppc_llsc_mem functions";
      return false;
    }

    cpu::aot::AotArchive archive{};
    const std::span<const std::uint8_t> hash_seed(
        reinterpret_cast<const std::uint8_t*>(llsc_inc32_rom.data()),
        llsc_inc32_rom.size() * sizeof(std::uint32_t));
    archive.xex_sha256 = cpu::aot::ComputeSha256(hash_seed);
    archive.cpu_feature_mask = cpu::aot::ComputeCpuFeatureMask(aot_backend.features());
    archive.functions = {aot_inc32.function, aot_inc64.function, aot_mirror.function,
                         aot_lse.function};

    std::vector<std::uint8_t> xlaot_bytes;
    if (cpu::aot::SerializeArchive(archive, xlaot_bytes) != cpu::aot::AotFormatStatus::kOk) {
      *err = "Tier-2 .xlaot SerializeArchive failed for hw_ppc_llsc_mem";
      return false;
    }
    cpu::aot::AotArchive decoded_archive{};
    if (cpu::aot::DeserializeArchive(xlaot_bytes, archive.xex_sha256, archive.cpu_feature_mask,
                                     decoded_archive) != cpu::aot::AotFormatStatus::kOk) {
      *err = "Tier-2 .xlaot DeserializeArchive failed for hw_ppc_llsc_mem";
      return false;
    }

    cpu::aot::AotLoader loader;
    const auto load_res = loader.LoadArchive(
        decoded_archive, cpu::aot::AotRuntimeSymbols::FromBackend(aot_backend),
        aot_backend.code_cache(), &mem.shadow_page_table(), &aot_backend.symbol_table());
    if (!load_res.ok || !load_res.audit_report.IsClean() || load_res.loaded_function_count != 4U) {
      *err = "Tier-2 AotLoader::LoadArchive failed for hw_ppc_llsc_mem: " + load_res.error;
      loader.Unload();
      return false;
    }

    const std::array<std::uint32_t, 4U> aot_pcs = {pc_inc32, pc_inc64, pc_mirror_dcbz, pc_lse_add};
    for (const std::uint32_t pc : aot_pcs) {
      void* const entry = loader.LookupAotEntry(pc);
      if (entry == nullptr || aot_backend.code_cache().LookupCompiledEntry(pc) != entry) {
        *err = "Tier-2 .xlaot entry did not bind for PC " + FormatHex32(pc);
        loader.Unload();
        return false;
      }
    }

    std::array<std::uint32_t, 20U> tier2_results{};
    const bool t2_ok = run_llsc_workload(aot_backend, "Tier-2 .xlaot AOT", &tier2_results);
    const std::uint64_t gameplay_wx = loader.gameplay_wx_toggles();
    loader.Unload();
    if (!t2_ok) {
      return false;
    }
    if (gameplay_wx != 0U) {
      *err = "Tier-2 .xlaot execution triggered non-zero gameplay MAP_JIT W^X toggles";
      return false;
    }
    const std::uint32_t tier1_crc = ComputeBigEndianWordsCrc32(tier1_results);
    const std::uint32_t tier2_crc = ComputeBigEndianWordsCrc32(tier2_results);
    if (tier2_results != tier1_results || tier2_crc != tier1_crc) {
      *err = "Tier-1 JIT vs Tier-2 .xlaot AOT CRC32 parity mismatch on hw_ppc_llsc_mem (Tier-1=" +
             FormatHex32(tier1_crc) + ", Tier-2=" + FormatHex32(tier2_crc) + ")";
      return false;
    }
  }

  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_passed = true;
  }

  out_words->assign(tier1_results.begin(), tier1_results.end());
  for (std::uint32_t i = 0U; i < tier1_results.size(); ++i) {
    mem.Write<std::uint32_t>(output_base_va + i * 4U, tier1_results[i]);
  }
  return true;
}

// ----------------------------------------------------------------------------
// Shared Clean-Room PM4 & UCODE Helpers for Live Metal 4.1 Golden Verification
// ----------------------------------------------------------------------------
enum class LiveMetal4ProbeStatus : std::uint8_t {
  kSkipOffline = 0U,
  kUnavailableRequiredFail = 1U,
  kReady = 2U,
};

[[nodiscard]] LiveMetal4ProbeStatus ProbeLiveMetal4ForGolden(bool try_live_metal4,
                                                             bool require_live_metal4,
                                                             HwGoldenSuiteResult* suite_res,
                                                             std::string* err) {
  if (!try_live_metal4) {
    return LiveMetal4ProbeStatus::kSkipOffline;
  }
  const auto caps = gpu::metal4::ProbeMetal4Capabilities();
  if (!caps.MeetsMinimumFloor()) {
    if (require_live_metal4) {
      if (suite_res != nullptr) {
        suite_res->live_gpu_parity_checked = true;
        suite_res->live_gpu_parity_passed = false;
      }
      *err = "Live Apple9 + Metal 4.1 GPU unavailable in current environment";
      return LiveMetal4ProbeStatus::kUnavailableRequiredFail;
    }
    return LiveMetal4ProbeStatus::kSkipOffline;
  }
  if (suite_res != nullptr) {
    suite_res->live_gpu_parity_checked = true;
    suite_res->live_gpu_parity_passed = false;
  }
  return LiveMetal4ProbeStatus::kReady;
}

class GoldenUcodeBuilder {
 public:
  std::uint32_t AddCf(const gpu::ucode::ControlFlowInstruction& cf) {
    const auto idx = static_cast<std::uint32_t>(cfs_.size());
    cfs_.push_back(cf);
    return idx;
  }

  std::uint32_t AddAlu(const gpu::ucode::AluInstruction& alu) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(gpu::ucode::EncodeAlu(alu));
    return idx;
  }

  std::uint32_t AddVFetch(const gpu::ucode::VertexFetchInstruction& vf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(gpu::ucode::EncodeVertexFetch(vf));
    return idx;
  }

  std::uint32_t AddTFetch(const gpu::ucode::TextureFetchInstruction& tf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(gpu::ucode::EncodeTextureFetch(tf));
    return idx;
  }

  [[nodiscard]] std::vector<std::uint32_t> Build() const {
    std::vector<gpu::ucode::ControlFlowInstruction> padded = cfs_;
    if ((padded.size() % 2U) != 0U) {
      padded.push_back(
          gpu::ucode::ControlFlowInstruction{.opcode = gpu::ucode::ControlFlowOpcode::kNop});
    }
    const auto cf_slots = static_cast<std::uint32_t>(padded.size() / 2U);
    for (auto& cf : padded) {
      if (gpu::ucode::IsControlFlowExec(cf.opcode)) {
        cf.address += cf_slots;
      }
    }

    std::vector<std::uint32_t> out;
    out.reserve((cf_slots + body_.size()) * 3U);
    for (std::size_t i = 0U; i < padded.size(); i += 2U) {
      const gpu::ucode::RawInstructionSlot pair = gpu::ucode::PackControlFlowPair(
          gpu::ucode::EncodeControlFlow(padded[i]), gpu::ucode::EncodeControlFlow(padded[i + 1U]));
      out.push_back(pair.dword_0);
      out.push_back(pair.dword_1);
      out.push_back(pair.dword_2);
    }
    for (const auto& slot : body_) {
      out.push_back(slot.dword_0);
      out.push_back(slot.dword_1);
      out.push_back(slot.dword_2);
    }
    return out;
  }

 private:
  std::vector<gpu::ucode::ControlFlowInstruction> cfs_;
  std::vector<gpu::ucode::RawInstructionSlot> body_;
};

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenPosColorVsUcode(std::uint8_t fetch_slot = 0U) {
  GoldenUcodeBuilder b;
  const auto c_idx = static_cast<std::uint8_t>(fetch_slot / 3U);
  const auto c_sel = static_cast<std::uint8_t>(fetch_slot % 3U);
  const std::uint32_t f0 = b.AddVFetch(gpu::ucode::VertexFetchInstruction{
      .opcode = gpu::ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = gpu::ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = false,
      .stride = 8U,
      .offset = 0,
  });
  (void)b.AddVFetch(gpu::ucode::VertexFetchInstruction{
      .opcode = gpu::ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = gpu::ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  });
  const std::uint32_t pos_alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(gpu::ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  const std::uint32_t col_alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
  });
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec,
                 .address = f0,
                 .count = 2U,
                 .serialize = 0x5U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kPosition,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec, .address = pos_alu, .count = 1U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf(
      {.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = col_alu, .count = 1U});
  return b.Build();
}

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenPos3InterpVsUcode(
    std::uint8_t fetch_slot = 0U) {
  GoldenUcodeBuilder b;
  const auto c_idx = static_cast<std::uint8_t>(fetch_slot / 3U);
  const auto c_sel = static_cast<std::uint8_t>(fetch_slot % 3U);
  const std::uint32_t f0 = b.AddVFetch(gpu::ucode::VertexFetchInstruction{
      .opcode = gpu::ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = c_idx,
      .const_index_sel = c_sel,
      .format = gpu::ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = false,
      .stride = 16U,
      .offset = 0,
  });
  for (std::uint8_t k = 0U; k < 3U; ++k) {
    (void)b.AddVFetch(gpu::ucode::VertexFetchInstruction{
        .opcode = gpu::ucode::FetchOpcode::kVertexFetch,
        .src_reg = 0U,
        .dst_reg = static_cast<std::uint8_t>(2U + k),
        .dst_swiz = 0x688U,
        .const_index = c_idx,
        .const_index_sel = c_sel,
        .format = gpu::ucode::VertexFormat::k32_32_32_32Float,
        .is_mini_fetch = true,
        .stride = 16U,
        .offset = static_cast<std::int32_t>((k + 1U) * 4U),
    });
  }
  const std::uint32_t pos_alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = static_cast<std::uint8_t>(gpu::ucode::export_position),
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  const std::uint32_t interp_alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {2U, 2U, 0U},
  });
  (void)b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {3U, 3U, 0U},
  });
  (void)b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 2U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {4U, 4U, 0U},
  });
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec,
                 .address = f0,
                 .count = 4U,
                 .serialize = 0x55U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kPosition,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec, .address = pos_alu, .count = 1U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 2U});
  (void)b.AddCf(
      {.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = interp_alu, .count = 3U});
  return b.Build();
}

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenPassThroughPsUcode() {
  GoldenUcodeBuilder b;
  const std::uint32_t alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {0U, 0U, 0U},
  });
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = alu, .count = 1U});
  return b.Build();
}

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenTex2DSamplePsUcode(std::uint8_t tex_slot = 1U) {
  GoldenUcodeBuilder b;
  const std::uint32_t tf0 = b.AddTFetch(gpu::ucode::TextureFetchInstruction{
      .opcode = gpu::ucode::FetchOpcode::kTextureFetch,
      .src_reg = 0U,
      .src_swiz = 0x24U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = tex_slot,
      .dimension = gpu::ucode::TextureDimension::k2D,
      .use_computed_lod = true,
  });
  const std::uint32_t alu = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec,
                 .address = tf0,
                 .count = 1U,
                 .serialize = 0x1U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = alu, .count = 1U});
  return b.Build();
}

[[nodiscard]] std::vector<std::uint32_t> BuildGoldenCubeSamplePsUcode(std::uint8_t tex_slot = 1U) {
  using gpu::ucode::SwizzleChannel;
  GoldenUcodeBuilder b;
  const std::uint8_t swiz_zzxy = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kX, SwizzleChannel::kY});
  const std::uint8_t swiz_yxzz = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kZ, SwizzleChannel::kZ});
  const std::uint8_t swiz_xxxx = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX});
  const std::uint8_t swiz_zzzz = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kZ, SwizzleChannel::kZ});

  // 1. cube r1, r0.zzxy, r0.yxzz -> (tc, sc, 2*ma, face_id)
  const std::uint32_t s_cube = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kCube,
      .vector_dest = 1U,
      .vector_write_mask = 0xFU,
      .src_reg = {0U, 0U, 0U},
      .src_swiz = {swiz_zzxy, swiz_yxzz, 0U},
  });
  // 2. rcp r2.x, |r1.z|
  (void)b.AddAlu(gpu::ucode::AluInstruction{
      .scalar_opc = gpu::ucode::AluScalarOpcode::kRecipIeee,
      .scalar_dest = 2U,
      .scalar_write_mask = 0x1U,
      .src_reg = {0U, 0U, 1U},
      .src_abs = {false, false, true},
      .src_swiz = {0U, 0U, swiz_zzzz},
  });
  // 3. mad r1.xy, r1.xy, r2.xx, c[0].xx  (c[0] = (1.5, 1.5, 1.5, 1.5); preserves r1.w = face_id)
  (void)b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMulAdd,
      .vector_dest = 1U,
      .vector_write_mask = 0x3U,
      .src_reg = {1U, 2U, 0U},
      .src_is_const = {false, false, true},
      .src_swiz = {0x00U, swiz_xxxx, swiz_xxxx},
  });
  // 4. tfetchCube r3, r1.yxw, tf<tex_slot>
  gpu::ucode::TextureFetchInstruction tf_cube{};
  tf_cube.opcode = gpu::ucode::FetchOpcode::kTextureFetch;
  tf_cube.src_reg = 1U;
  tf_cube.src_swiz = gpu::ucode::EncodeTextureSrcSwizzle(
      {SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kW});
  tf_cube.dst_reg = 3U;
  tf_cube.dst_swiz = 0x688U;
  tf_cube.const_index = tex_slot;
  tf_cube.dimension = gpu::ucode::TextureDimension::kCube;
  tf_cube.use_computed_lod = true;
  const std::uint32_t s_tf = b.AddTFetch(tf_cube);
  // 5. oC0 = r3
  const std::uint32_t s_out = b.AddAlu(gpu::ucode::AluInstruction{
      .vector_opc = gpu::ucode::AluVectorOpcode::kMax,
      .vector_dest = 0U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {3U, 3U, 0U},
  });

  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec, .address = s_cube, .count = 3U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExec,
                 .address = s_tf,
                 .count = 1U,
                 .serialize = 0x1U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kAlloc,
                 .alloc_type = gpu::ucode::AllocType::kInterpolators,
                 .alloc_size = 0U});
  (void)b.AddCf({.opcode = gpu::ucode::ControlFlowOpcode::kExecEnd, .address = s_out, .count = 1U});
  return b.Build();
}

[[nodiscard]] bool VerifyGoldenHelperShadersCompile(std::string* err) {
  const auto vs1 = BuildGoldenPosColorVsUcode(0U);
  const auto vs3 = BuildGoldenPos3InterpVsUcode(3U);
  const auto ps = BuildGoldenPassThroughPsUcode();
  const auto ps_tex2d = BuildGoldenTex2DSamplePsUcode(1U);
  const auto ps_cube = BuildGoldenCubeSamplePsUcode(1U);
  const auto c_vs1 = gpu::ucode::CompileUcodeToMsl4(vs1, gpu::ucode::ShaderType::kVertex);
  const auto c_vs3 = gpu::ucode::CompileUcodeToMsl4(vs3, gpu::ucode::ShaderType::kVertex);
  const auto c_ps = gpu::ucode::CompileUcodeToMsl4(ps, gpu::ucode::ShaderType::kPixel);
  const auto c_tex2d = gpu::ucode::CompileUcodeToMsl4(ps_tex2d, gpu::ucode::ShaderType::kPixel);
  const auto c_cube = gpu::ucode::CompileUcodeToMsl4(ps_cube, gpu::ucode::ShaderType::kPixel);
  if (!c_vs1.ok || !c_vs3.ok || !c_ps.ok || !c_tex2d.ok || !c_cube.ok ||
      c_cube.msl_source.find("xenos_cube(") == std::string::npos ||
      c_cube.msl_source.find("xenos_cube_face_uv_to_dir(") == std::string::npos ||
      c_cube.msl_source.find("float_consts[0]") == std::string::npos) {
    *err = "CPU-side CompileUcodeToMsl4 check failed on golden helper shaders";
    return false;
  }
  return true;
}

void WriteBeWordsToPhysical(memory::Memory& mem, std::uint32_t phys_addr,
                            std::span<const std::uint32_t> words) noexcept {
  auto* dst = mem.TranslatePhysical(phys_addr);
  for (std::size_t i = 0U; i < words.size(); ++i) {
    base::StoreBigEndian<std::uint32_t>(dst + (i * 4U), words[i]);
  }
  mem.dirty_tracker().MarkRangeDirty(
      phys_addr, static_cast<std::uint32_t>(words.size() * sizeof(std::uint32_t)));
}

void WriteBeFloatsToPhysical(memory::Memory& mem, std::uint32_t phys_addr,
                             std::span<const float> vals) noexcept {
  auto* dst = mem.TranslatePhysical(phys_addr);
  for (std::size_t i = 0U; i < vals.size(); ++i) {
    base::StoreBigEndian<std::uint32_t>(dst + (i * 4U), std::bit_cast<std::uint32_t>(vals[i]));
  }
  mem.dirty_tracker().MarkRangeDirty(phys_addr,
                                     static_cast<std::uint32_t>(vals.size() * sizeof(float)));
}

class GoldenPm4StreamBuilder {
 public:
  void Clear() { words_.clear(); }

  void PushType3(gpu::Pm4Opcode op, std::span<const std::uint32_t> payload) {
    words_.push_back(gpu::Pm4MakeType3Header(op, static_cast<std::uint32_t>(payload.size())));
    words_.insert(words_.end(), payload.begin(), payload.end());
  }

  void WriteReg(gpu::Register reg, std::uint32_t value) {
    const std::uint32_t off = gpu::RegIndex(reg) - 0x2000U;
    const std::uint32_t hdr =
        (static_cast<std::uint32_t>(gpu::Pm4SetConstantType::kRegister) << 16U) | (off & 0x7FFU);
    const std::array<std::uint32_t, 2U> payload = {hdr, value};
    PushType3(gpu::Pm4Opcode::kSetConstant, payload);
  }

  void WriteAluConstRaw(std::uint32_t base_reg, std::uint32_t slot,
                        const std::array<std::uint32_t, 4U>& vals) {
    const std::uint32_t off = (base_reg - gpu::alu_const_base) + (slot * 4U);
    const std::uint32_t hdr =
        (static_cast<std::uint32_t>(gpu::Pm4SetConstantType::kAlu) << 16U) | (off & 0x7FFU);
    const std::array<std::uint32_t, 5U> payload = {hdr, vals[0], vals[1], vals[2], vals[3]};
    PushType3(gpu::Pm4Opcode::kSetConstant, payload);
  }

  void WriteAluConstFloat(std::uint32_t base_reg, std::uint32_t slot,
                          const std::array<float, 4U>& vals) {
    WriteAluConstRaw(
        base_reg, slot,
        {std::bit_cast<std::uint32_t>(vals[0]), std::bit_cast<std::uint32_t>(vals[1]),
         std::bit_cast<std::uint32_t>(vals[2]), std::bit_cast<std::uint32_t>(vals[3])});
  }

  void WriteVertexFetchConst(std::uint32_t slot, std::uint32_t phys_addr, std::uint32_t size_dwords,
                             gpu::Endian endian) {
    const std::uint32_t hdr = (static_cast<std::uint32_t>(gpu::Pm4SetConstantType::kFetch) << 16U) |
                              ((slot * 2U) & 0xFFU);
    const std::uint32_t w0 = (phys_addr & ~0x3U) | 3U;
    const std::uint32_t w1 =
        (static_cast<std::uint32_t>(endian) & 0x3U) | ((size_dwords & 0x00FFFFFFU) << 2U);
    const std::array<std::uint32_t, 3U> payload = {hdr, w0, w1};
    PushType3(gpu::Pm4Opcode::kSetConstant, payload);
  }

  void WriteTextureFetchConst(std::uint32_t tex_slot, const gpu::TextureFetchConstant& tfc) {
    const std::uint32_t hdr = (static_cast<std::uint32_t>(gpu::Pm4SetConstantType::kFetch) << 16U) |
                              ((tex_slot * 6U) & 0xFFU);
    const std::array<std::uint32_t, 7U> payload = {
        hdr, tfc.words[0], tfc.words[1], tfc.words[2], tfc.words[3], tfc.words[4], tfc.words[5]};
    PushType3(gpu::Pm4Opcode::kSetConstant, payload);
  }

  void ImLoad(gpu::ShaderType type, std::uint32_t phys_addr, std::uint32_t dword_count) {
    const std::array<std::uint32_t, 2U> payload = {
        (phys_addr & ~0x3U) | static_cast<std::uint32_t>(type),
        dword_count & 0xFFFFU,
    };
    PushType3(gpu::Pm4Opcode::kImLoad, payload);
  }

  void DrawAuto(gpu::PrimitiveType prim, std::uint32_t count) {
    gpu::VgtDrawInitiator init{};
    init.set_prim_type(prim);
    init.set_source_select(gpu::IndexSource::kAutoIndex);
    init.set_num_indices(count);
    const std::array<std::uint32_t, 1U> payload = {init.raw};
    PushType3(gpu::Pm4Opcode::kDrawIndx2, payload);
  }

  void DrawImmediateU32(gpu::PrimitiveType prim, std::span<const std::uint32_t> indices) {
    gpu::VgtDrawInitiator init{};
    init.set_prim_type(prim);
    init.set_source_select(gpu::IndexSource::kImmediate);
    init.set_index_size(gpu::IndexFormat::kInt32);
    init.set_num_indices(static_cast<std::uint32_t>(indices.size()));
    std::vector<std::uint32_t> payload;
    payload.reserve(1U + indices.size());
    payload.push_back(init.raw);
    payload.insert(payload.end(), indices.begin(), indices.end());
    PushType3(gpu::Pm4Opcode::kDrawIndx2, payload);
  }

  void WriteStandardPassState(std::uint32_t w, std::uint32_t h,
                              gpu::ColorRenderTargetFormat color_fmt, gpu::MsaaSamples msaa,
                              std::uint32_t color_base, std::uint32_t depth_base,
                              gpu::DepthRenderTargetFormat depth_fmt) {
    gpu::RbSurfaceInfo si{};
    si.set_surface_pitch(w);
    si.set_msaa_samples(msaa);
    WriteReg(gpu::Register::kRbSurfaceInfo, si.raw);

    gpu::RbColorInfo ci{};
    ci.set_color_base(color_base);
    ci.set_color_format(color_fmt);
    WriteReg(gpu::Register::kRbColorInfo, ci.raw);

    gpu::RbDepthInfo di{};
    di.set_depth_base(depth_base);
    di.set_depth_format(depth_fmt);
    WriteReg(gpu::Register::kRbDepthInfo, di.raw);

    gpu::RbModeControl mc{};
    mc.set_edram_mode(gpu::EdramMode::kColorDepth);
    WriteReg(gpu::Register::kRbModeControl, mc.raw);

    gpu::RbColorMask cm{};
    cm.set_write_mask(0U, 0xFU);
    WriteReg(gpu::Register::kRbColorMask, cm.raw);
    WriteReg(gpu::Register::kRbBlendControl0, 0x00010001U);
    WriteReg(gpu::Register::kRbClearColor, 0x00000000U);

    gpu::PaClVteCntl vte{};
    vte.set_vport_x_scale_ena(true);
    vte.set_vport_x_offset_ena(true);
    vte.set_vport_y_scale_ena(true);
    vte.set_vport_y_offset_ena(true);
    vte.set_vport_z_scale_ena(true);
    vte.set_vport_z_offset_ena(true);
    vte.set_vtx_w0_fmt(true);
    WriteReg(gpu::Register::kPaClVteCntl, vte.raw);

    gpu::PaClClipCntl clip{};
    clip.set_dx_clip_space_def(true);
    WriteReg(gpu::Register::kPaClClipCntl, clip.raw);

    WriteReg(gpu::Register::kPaScWindowScissorTl, 0U);
    WriteReg(gpu::Register::kPaScWindowScissorBr, ((h & 0x7FFFU) << 16U) | (w & 0x7FFFU));

    WriteReg(gpu::Register::kPaClVportXScale,
             std::bit_cast<std::uint32_t>(static_cast<float>(w) * 0.5F));
    WriteReg(gpu::Register::kPaClVportXOffset,
             std::bit_cast<std::uint32_t>(static_cast<float>(w) * 0.5F));
    WriteReg(gpu::Register::kPaClVportYScale,
             std::bit_cast<std::uint32_t>(-static_cast<float>(h) * 0.5F));
    WriteReg(gpu::Register::kPaClVportYOffset,
             std::bit_cast<std::uint32_t>(static_cast<float>(h) * 0.5F));
    WriteReg(gpu::Register::kPaClVportZScale, std::bit_cast<std::uint32_t>(1.0F));
    WriteReg(gpu::Register::kPaClVportZOffset, std::bit_cast<std::uint32_t>(0.0F));
  }

  void EmitResolveToGuest(std::uint32_t dest_phys, std::uint32_t w, std::uint32_t h,
                          gpu::ColorFormat dest_fmt, gpu::CopySampleSelect sample_sel,
                          std::int32_t exp_bias, bool clear_color, std::uint32_t clear_color_val,
                          bool copy_dest_array = false, std::uint32_t copy_dest_slice = 0U,
                          bool copy_dest_swap = true) {
    gpu::RbCopyControl cc{};
    cc.set_copy_command(gpu::CopyCommand::kRaw);
    cc.set_copy_src_select(0U);
    cc.set_copy_sample_select(sample_sel);
    cc.set_color_clear_enable(clear_color);
    cc.set_clear_mask(0xFU);
    WriteReg(gpu::Register::kRbCopyControl, cc.raw);

    WriteReg(gpu::Register::kRbCopyDestBase, dest_phys);

    gpu::RbCopyDestPitch dp{};
    dp.set_copy_dest_pitch(w);
    dp.set_copy_dest_height(h);
    WriteReg(gpu::Register::kRbCopyDestPitch, dp.raw);

    gpu::RbCopyDestInfo di{};
    di.set_copy_dest_endian(gpu::Endian::kNone);
    di.set_copy_dest_array(copy_dest_array);
    di.set_copy_dest_slice(copy_dest_slice);
    di.set_copy_dest_format(dest_fmt);
    di.set_copy_dest_exp_bias(exp_bias);
    di.set_copy_dest_swap(copy_dest_swap);
    WriteReg(gpu::Register::kRbCopyDestInfo, di.raw);

    WriteReg(gpu::Register::kRbClearColor, clear_color_val);

    gpu::RbModeControl mc{};
    mc.set_edram_mode(gpu::EdramMode::kCopy);
    WriteReg(gpu::Register::kRbModeControl, mc.raw);

    DrawAuto(gpu::PrimitiveType::kRectangleList, 3U);
  }

  void EmitXeSwapTiledRgba8(std::uint32_t fb_phys, std::uint32_t w, std::uint32_t h) {
    const std::array<std::uint32_t, gpu::pm4_xe_swap_fetch_words> fetch_words = {
        2U | ((w / 32U) << 22U) | (1U << 31U),
        static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (fb_phys & 0xFFFFF000U),
        ((w - 1U) & 0x1FFFU) | (((h - 1U) & 0x1FFFU) << 13U),
        gpu::PackTextureFetchSwizzle(0xA0AU),
        0U,
        static_cast<std::uint32_t>(gpu::TextureDimension::k2D) << 9U,
    };
    const auto pkt = gpu::Pm4MakeXeSwapPacket(fb_phys, w, h, fetch_words);
    words_.insert(words_.end(), pkt.begin(), pkt.end());
  }

  [[nodiscard]] bool Submit(memory::Memory& mem, gpu::CommandProcessor& cp,
                            std::uint32_t ib_phys) const {
    if (words_.empty()) {
      return false;
    }
    WriteBeWordsToPhysical(mem, ib_phys, words_);
    return cp.ExecuteIndirectBuffer(ib_phys, static_cast<std::uint32_t>(words_.size()));
  }

 private:
  std::vector<std::uint32_t> words_;
};

[[nodiscard]] std::array<std::uint8_t, 4U> SampleRgba8Golden(const std::vector<std::uint8_t>& rgba,
                                                             std::uint32_t w, std::uint32_t x,
                                                             std::uint32_t y) noexcept {
  const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4U;
  return {rgba[off + 0U], rgba[off + 1U], rgba[off + 2U], rgba[off + 3U]};
}

[[nodiscard]] bool PixelNearRgba(std::array<std::uint8_t, 4U> got, std::uint8_t er, std::uint8_t eg,
                                 std::uint8_t eb, std::uint8_t ea, int tol = 8) noexcept {
  return std::abs(static_cast<int>(got[0]) - static_cast<int>(er)) <= tol &&
         std::abs(static_cast<int>(got[1]) - static_cast<int>(eg)) <= tol &&
         std::abs(static_cast<int>(got[2]) - static_cast<int>(eb)) <= tol &&
         std::abs(static_cast<int>(got[3]) - static_cast<int>(ea)) <= tol;
}

[[nodiscard]] gpu::metal4::Metal4GraphicsConfig MakeLiveGoldenMetal4Config(std::uint32_t w,
                                                                           std::uint32_t h) {
  gpu::metal4::Metal4GraphicsConfig cfg{};
  cfg.default_width = w;
  cfg.default_height = h;
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  cfg.enable_async_specialization = false;
  cfg.enable_readback_capture = true;
  cfg.enable_tier_b_rov = true;
  cfg.enable_mesh_pipelines = true;
  cfg.readback_mode = gpu::metal4::ReadbackMode::kFull;
  cfg.edram_rov_config.enable_cpu_readback = true;
  return cfg;
}

// ----------------------------------------------------------------------------
// Suite 3: hw_xenos_edram_alias
// ----------------------------------------------------------------------------
class GoldenMockCommandBackend final : public gpu::ICommandBackend {
 public:
  std::vector<gpu::DrawCallInfo> draws;
  std::vector<gpu::ResolveInfo> resolves;

  void OnShaderLoad(gpu::ShaderType, std::uint32_t, std::span<const std::uint32_t>) override {}
  void OnDraw(const gpu::DrawCallInfo& info) override { draws.push_back(info); }
  void OnResolve(const gpu::ResolveInfo& info) override { resolves.push_back(info); }
  void OnMemoryWrite(std::uint32_t, std::uint64_t, bool, gpu::Endian) override {}
  void OnEventWrite(std::uint32_t) override {}
  void OnSwap(std::uint32_t, std::uint32_t, std::uint32_t) override {}
};

[[nodiscard]] bool RunSuiteXenosEdramAlias(const toml::table& manifest, bool try_live_metal4,
                                           bool require_live_metal4, HwGoldenSuiteResult* suite_res,
                                           std::vector<std::uint32_t>* out_words,
                                           std::string* err) {
  std::vector<std::uint32_t> pm4_words;
  if (!ParseRequiredU32Array(manifest, "pm4_words", &pm4_words, err)) {
    return false;
  }
  if (!VerifyGoldenHelperShadersCompile(err)) {
    return false;
  }

  // 1. 10 MiB 80x16 eDRAM tile addressing
  const std::uint32_t total_edram_bytes = gpu::edram_tile_count * gpu::edram_tile_bytes;
  const std::uint32_t wrapped_tile = gpu::EdramTileIndex(2040U, 16U, 10U, 0U);
  const std::uint32_t color_off_79_15 = gpu::EdramColorTileOffset(79U, 15U);
  const std::uint32_t sample_off_85_19 = gpu::metal4::EdramSampleOffsetBytes(
      0U, 16U, 85U, 19U, 0U, gpu::MsaaSamples::k1X, false, false);

  // 2. 7e3 exhaustive 1,024-value round-trip + HDR pack/unpack
  std::uint32_t rt_7e3_pass = 0U;
  for (std::uint16_t bits = 0U; bits <= gpu::float_7e3_max_bits; ++bits) {
    if (gpu::Float32To7e3(gpu::Float7e3To32(bits)) == bits) {
      ++rt_7e3_pass;
    }
  }
  const auto subnormal_7e3_bits = std::bit_cast<std::uint32_t>(gpu::Float7e3To32(0x001U));
  const auto max_7e3_bits = std::bit_cast<std::uint32_t>(gpu::Float7e3To32(0x3FFU));
  const std::uint32_t packed_7e3_hdr =
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 31.875F, .y = 1.0F, .z = 0.25F, .w = 1.0F});

  // 3. 20e4 (D24FS8) subnormal/normal round-trip + depth column 0..39 <-> 40..79 swap
  const std::uint32_t packed_d24fs8_norm = gpu::PackD24FS8(0.75F, 0xA5U);
  const float subnorm_20e4 = gpu::Float20e4To32(0x000001U);
  const std::uint32_t subnorm_20e4_rt = gpu::Float32To20e4(subnorm_20e4);
  const auto subnorm_20e4_f32_bits = std::bit_cast<std::uint32_t>(subnorm_20e4);
  const std::uint32_t depth_swap_col0_40 =
      (gpu::EdramDepthTileOffset(0U, 0U) << 16U) | gpu::EdramDepthTileOffset(40U, 0U);
  const std::uint32_t depth_swap_col39_79 =
      (gpu::EdramDepthTileOffset(39U, 15U) << 16U) | gpu::EdramDepthTileOffset(79U, 15U);

  // 4. 32-bpp AS_16_16_16_16 (10/12) vs 64-bpp (5/7/15) stride rules (Field Note #14)
  std::uint32_t bpp64_mask = 0U;
  for (std::uint32_t fmt = 0U; fmt < 16U; ++fmt) {
    if (gpu::IsColorRenderTargetFormat64Bpp(static_cast<gpu::ColorRenderTargetFormat>(fmt))) {
      bpp64_mask |= (1U << fmt);
    }
  }
  const std::uint32_t pitch_tiles_fmt10 =
      gpu::EdramSurfacePitchTiles(1280U, gpu::MsaaSamples::k1X,
                                  gpu::IsColorRenderTargetFormat64Bpp(
                                      gpu::ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16));
  const std::uint32_t pitch_tiles_fmt12 = gpu::EdramSurfacePitchTiles(
      1280U, gpu::MsaaSamples::k1X,
      gpu::IsColorRenderTargetFormat64Bpp(
          gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16));
  const std::uint32_t pitch_tiles_fmt7 = gpu::EdramSurfacePitchTiles(
      1280U, gpu::MsaaSamples::k1X,
      gpu::IsColorRenderTargetFormat64Bpp(gpu::ColorRenderTargetFormat::k_16_16_16_16_FLOAT));
  const std::uint32_t pitch_tiles_12_and_7 = (pitch_tiles_fmt12 << 16U) | pitch_tiles_fmt7;

  // 5. 10-bit 4-segment PWL gamma curve
  const auto pwl_knot_1_16 = std::bit_cast<std::uint32_t>(gpu::LinearToPwlGamma(0.0625F));
  const auto pwl_knot_1_8 = std::bit_cast<std::uint32_t>(gpu::LinearToPwlGamma(0.125F));
  const auto pwl_knot_1_2 = std::bit_cast<std::uint32_t>(gpu::LinearToPwlGamma(0.5F));
  std::array<std::uint32_t, 1024U> pwl_lut_q10{};
  for (std::uint32_t i = 0U; i < 1024U; ++i) {
    const float x = static_cast<float>(i) / 1023.0F;
    const float g = gpu::LinearToPwlGamma(x);
    const float lin_rt = gpu::PwlGammaToLinear(g);
    const auto q_g = static_cast<std::uint32_t>(std::lround(g * 1023.0F));
    const auto q_rt = static_cast<std::uint32_t>(std::lround(lin_rt * 1023.0F));
    pwl_lut_q10[i] = (q_g << 16U) | q_rt;
  }
  const std::uint32_t pwl_table_crc = ComputeBigEndianWordsCrc32(pwl_lut_q10);

  // 6. PM4 RB_MODECONTROL / RB_SURFACE_INFO / RB_COLOR_INFO / RB_COPY_CONTROL + Two-Tier tracker
  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for CommandProcessor";
    return false;
  }
  const std::uint32_t ib_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  if (ib_guest == 0U) {
    *err = "Failed to allocate guest PM4 indirect buffer";
    return false;
  }
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    mem.Write<std::uint32_t>(ib_guest + static_cast<std::uint32_t>(i * 4U), pm4_words[i]);
  }

  GoldenMockCommandBackend mock_backend;
  gpu::CommandProcessor cp(&mem, &mock_backend);
  const std::uint32_t ib_phys = memory::Memory::PhysicalMirrorToPhysical(ib_guest);
  if (!cp.ExecuteIndirectBuffer(ib_phys, static_cast<std::uint32_t>(pm4_words.size()))) {
    *err = "CommandProcessor::ExecuteIndirectBuffer failed on eDRAM PM4 stream";
    return false;
  }
  if (mock_backend.draws.size() != 1U || mock_backend.resolves.size() != 1U) {
    *err = "Expected 1 draw and 1 resolve from PM4 stream";
    return false;
  }

  gpu::EdramTileTracker tracker;
  gpu::EdramPassDesc pass_a{};
  pass_a.color_targets[0] = gpu::EdramSurfaceDesc{
      .active = true,
      .edram_base = 0U,
      .pitch_pixels = 1280U,
      .height_pixels = 720U,
      .msaa_samples = gpu::MsaaSamples::k1X,
      .color_format = gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT,
  };
  pass_a.depth_target = gpu::EdramSurfaceDesc{
      .active = true,
      .is_depth = true,
      .edram_base = 720U,
      .pitch_pixels = 1280U,
      .height_pixels = 720U,
      .msaa_samples = gpu::MsaaSamples::k1X,
      .depth_format = gpu::DepthRenderTargetFormat::kD24FS8,
  };
  const gpu::EdramTier tier1 = tracker.BeginRenderPass(pass_a);

  // Overlapping depth->color alias at base 720 escalates to Tier-B ROV!
  gpu::EdramPassDesc pass_alias{};
  pass_alias.color_targets[0] = pass_a.color_targets[0];
  pass_alias.color_targets[0].edram_base = 720U;
  gpu::EdramEscalationReason esc_reason = gpu::EdramEscalationReason::kNone;
  const gpu::EdramTier tier2 = tracker.BeginRenderPass(pass_alias, &esc_reason);
  tracker.ClearSurface(pass_alias.color_targets[0]);
  const gpu::EdramTier tier3 = tracker.BeginRenderPass(pass_a);

  const auto& res_info = mock_backend.resolves[0];
  const std::uint32_t cp_counts = (static_cast<std::uint32_t>(mock_backend.draws.size()) << 16U) |
                                  static_cast<std::uint32_t>(mock_backend.resolves.size());
  const std::uint32_t cp_formats =
      (static_cast<std::uint32_t>(res_info.source_color_info.color_format()) << 16U) |
      static_cast<std::uint32_t>(res_info.copy_dest_info.copy_dest_format());
  const std::uint32_t tier_transitions =
      (static_cast<std::uint32_t>(tier1) << 24U) | (static_cast<std::uint32_t>(tier2) << 16U) |
      (static_cast<std::uint32_t>(tier3) << 8U) | (static_cast<std::uint32_t>(esc_reason) & 0xFFU);

  // 7. Real PM4 -> Metal4GraphicsSystem live GPU verification (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 3: Metal4GraphicsSystem::Initialize failed";
      return false;
    }

    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x80000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 3: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_phys = base_phys + 0x00000U;
    const std::uint32_t ps_phys = base_phys + 0x01000U;
    const std::uint32_t vb_phys = base_phys + 0x02000U;
    const std::uint32_t ib1_phys = base_phys + 0x04000U;
    const std::uint32_t ib2_phys = base_phys + 0x06000U;
    const std::uint32_t fb_a_phys = base_phys + 0x10000U;
    const std::uint32_t fb_b_phys = base_phys + 0x20000U;

    const auto vs = BuildGoldenPosColorVsUcode(0U);
    const auto ps = BuildGoldenPassThroughPsUcode();
    WriteBeWordsToPhysical(mem, vs_phys, vs);
    WriteBeWordsToPhysical(mem, ps_phys, ps);

    const std::array<float, 24U> verts = {
        -1.0F, 1.0F,  0.5F,  1.0F, 0.75F, 0.50F, 0.25F, 1.0F, 3.0F,  1.0F,  0.5F,  1.0F,
        0.75F, 0.50F, 0.25F, 1.0F, -1.0F, -3.0F, 0.5F,  1.0F, 0.75F, 0.50F, 0.25F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_phys, verts);
    std::memset(mem.TranslatePhysical(fb_a_phys), 0, k_w * k_h * 4U);
    std::memset(mem.TranslatePhysical(fb_b_phys), 0, k_w * k_h * 4U);

    // PM4 Stream 1: Tier-A k_2_10_10_10_FLOAT (7e3) draw + RB_COPY_CONTROL resolve + PM4_XE_SWAP.
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_phys, static_cast<std::uint32_t>(vs.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_phys, static_cast<std::uint32_t>(ps.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT,
                               gpu::MsaaSamples::k1X, /*color_base=*/0U, /*depth_base=*/512U,
                               gpu::DepthRenderTargetFormat::kD24FS8);
    pm4.WriteVertexFetchConst(0U, vb_phys, static_cast<std::uint32_t>(verts.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_a_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_a_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_a;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib1_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_a)) {
      gpu.Shutdown();
      *err = "Suite 3: live Metal 4 PM4 Tier-A 7e3 draw/resolve failed";
      return false;
    }
    const auto px_a = SampleRgba8Golden(rgba_a, k_w, 32U, 32U);
    if (!PixelNearRgba(px_a, 191U, 128U, 64U, 255U, 10)) {
      gpu.Shutdown();
      *err = "Suite 3: live Metal 4 PM4 Tier-A 7e3 resolved pixel mismatch";
      return false;
    }

    // PM4 Stream 2: Overlapping color_base=0 & depth_base=0 escalates to Tier-B ROV!
    pm4.Clear();
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, /*color_base=*/0U, /*depth_base=*/0U,
                               gpu::DepthRenderTargetFormat::kD24FS8);
    gpu::RbDepthControl dc{};
    dc.set_z_enable(true);
    dc.set_z_write_enable(true);
    dc.set_z_func(gpu::CompareFunction::kAlways);
    pm4.WriteReg(gpu::Register::kRbDepthControl, dc.raw);
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_b_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_b_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_b;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib2_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_b)) {
      gpu.Shutdown();
      *err = "Suite 3: live Metal 4 PM4 Tier-B ROV alias draw/resolve failed";
      return false;
    }
    const auto px_b = SampleRgba8Golden(rgba_b, k_w, 32U, 32U);
    const auto stats = gpu.Stats();
    if (!PixelNearRgba(px_b, 191U, 128U, 64U, 255U, 10) || stats.draws_executed < 2U ||
        stats.resolves_executed < 2U || stats.tier_b_passes < 1U) {
      gpu.Shutdown();
      *err = "Suite 3: live Metal 4 PM4 Tier-B ROV escalation/pixel parity mismatch";
      return false;
    }

    // Verify bit-exact 7e3 HDR + 20e4 depth column-swap directly in Metal4GraphicsSystem's ROV!
    auto* mctx = gpu.context();
    auto* rov = gpu.edram_rov_engine();
    if (mctx == nullptr || rov == nullptr || !mctx->BeginFrame()) {
      gpu.Shutdown();
      *err = "Suite 3: failed to begin Metal 4 ROV bit-exact check frame";
      return false;
    }
    gpu.barrier_tracker()->BeginCommandBuffer();
    gpu::metal4::EdramRovClearRequest clr{};
    clr.rect_x = 0U;
    clr.rect_y = 0U;
    clr.rect_width = 80U;
    clr.rect_height = 16U;
    clr.msaa_samples = gpu::MsaaSamples::k1X;
    clr.clear_color = true;
    clr.color_edram_base = 0U;
    clr.color_pitch_tiles = 1U;
    clr.color_format = gpu::ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
    clr.clear_color_value = {31.875F, 1.0F, 0.25F, 1.0F};
    clr.clear_depth = true;
    clr.clear_stencil = true;
    clr.depth_edram_base = 1U;
    clr.depth_pitch_tiles = 1U;
    clr.depth_format = gpu::DepthRenderTargetFormat::kD24FS8;
    clr.clear_depth_value = 0.75F;
    clr.clear_stencil_value = 0xA5U;
    const bool enc_ok = rov->EncodeRovClear(clr);
    gpu.barrier_tracker()->EndCommandBuffer();
    const std::uint64_t fence = mctx->EndAndCommitFrame();
    const bool wait_ok = (fence != 0U) && mctx->WaitForFence(fence, 5000U);
    const std::uint32_t gpu_c0 = rov->ReadRawEdramWord(0U);
    const std::uint32_t gpu_d_col0 =
        rov->ReadRawEdramWord(gpu::edram_tile_bytes + gpu::EdramDepthTileOffset(0U, 0U));
    gpu.Shutdown();

    if (!enc_ok || !wait_ok || gpu_c0 != packed_7e3_hdr || gpu_d_col0 != packed_d24fs8_norm) {
      *err = "Suite 3: live Metal 4.1 ROV eDRAM 7e3 / 20e4 column-swap parity mismatch";
      return false;
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_a_phys), k_w * k_h * 4U));
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_b_phys), k_w * k_h * 4U));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 24U> results = {
      total_edram_bytes,
      wrapped_tile,
      color_off_79_15,
      sample_off_85_19,
      rt_7e3_pass,
      subnormal_7e3_bits,
      max_7e3_bits,
      packed_7e3_hdr,
      packed_d24fs8_norm,
      (subnorm_20e4_rt << 16U) | 0x005AU,
      subnorm_20e4_f32_bits,
      depth_swap_col0_40,
      depth_swap_col39_79,
      bpp64_mask,
      pitch_tiles_fmt10,
      pitch_tiles_12_and_7,
      pwl_knot_1_16,
      pwl_knot_1_8,
      pwl_knot_1_2,
      pwl_table_crc,
      cp_counts,
      res_info.copy_dest_base_phys,
      cp_formats,
      tier_transitions,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 4: hw_xenos_msaa_centroid
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteXenosMsaaCentroid(const toml::table& manifest, bool try_live_metal4,
                                             bool require_live_metal4,
                                             HwGoldenSuiteResult* suite_res,
                                             std::vector<std::uint32_t>* out_words,
                                             std::string* err) {
  std::vector<std::uint32_t> ps_ucode_words;
  if (!ParseRequiredU32Array(manifest, "ps_ucode_words", &ps_ucode_words, err)) {
    return false;
  }

  const auto pos1x = gpu::GetXenosMsaaSamplePositions(gpu::MsaaSamples::k1X);
  const auto pos2x = gpu::GetXenosMsaaSamplePositions(gpu::MsaaSamples::k2X);
  const auto pos4x = gpu::GetXenosMsaaSamplePositions(gpu::MsaaSamples::k4X);
  if (pos1x.size() != 1U || pos2x.size() != 2U || pos4x.size() != 4U) {
    *err = "Unexpected MSAA sample position table count";
    return false;
  }

  const auto q16 = [](float v) noexcept -> std::uint32_t {
    return static_cast<std::uint32_t>(std::lround(v * 16.0F)) & 0xFFU;
  };
  const std::uint32_t s1x_q16 = (q16(pos1x[0].x) << 8U) | q16(pos1x[0].y);
  const std::uint32_t s2x_q16 = (q16(pos2x[0].x) << 24U) | (q16(pos2x[0].y) << 16U) |
                                (q16(pos2x[1].x) << 8U) | q16(pos2x[1].y);
  const std::uint32_t s4x_01_q16 = (q16(pos4x[0].x) << 24U) | (q16(pos4x[0].y) << 16U) |
                                   (q16(pos4x[1].x) << 8U) | q16(pos4x[1].y);
  const std::uint32_t s4x_23_q16 = (q16(pos4x[2].x) << 24U) | (q16(pos4x[2].y) << 16U) |
                                   (q16(pos4x[3].x) << 8U) | q16(pos4x[3].y);

  const auto pack_dim = [](gpu::EdramTileSize d) noexcept -> std::uint32_t {
    return (d.width_px << 16U) | d.height_px;
  };
  const std::uint32_t dim_1x_32 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k1X, false));
  const std::uint32_t dim_1x_64 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k1X, true));
  const std::uint32_t dim_2x_32 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k2X, false));
  const std::uint32_t dim_4x_32 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k4X, false));
  const std::uint32_t dim_4x_64 = pack_dim(gpu::EdramTileDimensions(gpu::MsaaSamples::k4X, true));

  const std::uint32_t off_2x_s01 =
      (gpu::metal4::EdramSampleOffsetBytes(0U, 16U, 0U, 0U, 0U, gpu::MsaaSamples::k2X, false, false)
       << 16U) |
      gpu::metal4::EdramSampleOffsetBytes(0U, 16U, 0U, 0U, 1U, gpu::MsaaSamples::k2X, false, false);
  const std::uint32_t off_4x_s23 =
      (gpu::metal4::EdramSampleOffsetBytes(0U, 32U, 0U, 0U, 2U, gpu::MsaaSamples::k4X, false, false)
       << 16U) |
      gpu::metal4::EdramSampleOffsetBytes(0U, 32U, 0U, 0U, 3U, gpu::MsaaSamples::k4X, false, false);

  // SQ_INTERPOLATOR_CNTL + SQ_CONTEXT_MISC + RB_SURFACE_INFO qualifier derivation & MSL 4.1
  // ([31:16] = sampling_pattern, [15:0] = param_shade).
  gpu::RegisterFile regs;
  regs.Write(gpu::Register::kSqInterpolatorCntl, (0xFFFCU << 16U) | 0xFFFEU);
  const auto m_1x = gpu::ucode::ComputeInterpolatorQualifierMasks(regs);

  regs.Write(gpu::Register::kRbSurfaceInfo, static_cast<std::uint32_t>(gpu::MsaaSamples::k4X)
                                                << 16U);
  gpu::SqContextMisc misc{};
  misc.set_sc_sample_cntl(2U);  // kCentroidsAndCenters
  regs.Write(gpu::Register::kSqContextMisc, misc.raw);
  regs.Write(gpu::Register::kSqInterpolatorCntl, (0xFFFAU << 16U) | 0xFFFCU);
  const auto m_4x_mixed = gpu::ucode::ComputeInterpolatorQualifierMasks(regs);

  regs.Write(gpu::Register::kSqContextMisc, 0U);  // kCentroidsOnly
  const auto m_4x_all = gpu::ucode::ComputeInterpolatorQualifierMasks(regs);

  gpu::ucode::EmitOptions emit_opts{};
  emit_opts.interpolator_flat_mask = 0x0001U;
  emit_opts.interpolator_centroid_mask = 0x0002U;
  const auto compiled =
      gpu::ucode::CompileUcodeToMsl4(ps_ucode_words, gpu::ucode::ShaderType::kPixel, emit_opts);
  if (!compiled.ok) {
    *err = "CompileUcodeToMsl4 failed on Suite 4 PS: " + compiled.error;
    return false;
  }
  const bool has_flat_0 =
      compiled.msl_source.find("float4 interp0 [[user(interp0), flat]];") != std::string::npos;
  const bool has_centroid_1 =
      compiled.msl_source.find("float4 interp1 [[user(interp1), centroid_perspective]];") !=
      std::string::npos;
  const bool has_smooth_2 =
      compiled.msl_source.find("float4 interp2 [[user(interp2)]];") != std::string::npos;
  const std::uint32_t msl_qual_flags =
      (has_flat_0 ? 1U : 0U) | (has_centroid_1 ? 2U : 0U) | (has_smooth_2 ? 4U : 0U);

  // MSAA 7e3 resolve sample filter + exp_bias evaluation
  const std::array<std::uint32_t, 4U> raw_samples = {
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 0.5F, .y = 1.0F, .z = 2.0F, .w = 1.0F}),
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 1.5F, .y = 3.0F, .z = 4.0F, .w = 1.0F}),
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 2.5F, .y = 5.0F, .z = 6.0F, .w = 1.0F}),
      gpu::Pack7e3Rgb10A2(gpu::Float4{.x = 3.5F, .y = 7.0F, .z = 8.0F, .w = 1.0F}),
  };
  const auto eval_resolve_red = [&](gpu::CopySampleSelect sel, std::int32_t exp_bias) -> float {
    const auto s0 = gpu::Unpack7e3Rgb10A2(raw_samples[0]).x;
    const auto s1 = gpu::Unpack7e3Rgb10A2(raw_samples[1]).x;
    const auto s2 = gpu::Unpack7e3Rgb10A2(raw_samples[2]).x;
    const auto s3 = gpu::Unpack7e3Rgb10A2(raw_samples[3]).x;
    float v = s0;
    switch (sel) {
      case gpu::CopySampleSelect::kSample0:
        v = s0;
        break;
      case gpu::CopySampleSelect::kSample1:
        v = s1;
        break;
      case gpu::CopySampleSelect::kSample2:
        v = s2;
        break;
      case gpu::CopySampleSelect::kSample3:
        v = s3;
        break;
      case gpu::CopySampleSelect::kAverage2Samples01:
        v = 0.5F * (s0 + s1);
        break;
      case gpu::CopySampleSelect::kAverage2Samples23:
        v = 0.5F * (s2 + s3);
        break;
      case gpu::CopySampleSelect::kAverage4Samples:
        v = 0.25F * (s0 + s1 + s2 + s3);
        break;
    }
    return std::ldexp(v, exp_bias);
  };

  // Real PM4 -> Metal4GraphicsSystem live 4x MSAA + flat/centroid PS verification (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    memory::Memory mem;
    if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
      *err = "Suite 4: failed to initialize Memory for live Metal 4";
      return false;
    }
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 4: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x40000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 4: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_phys = base_phys + 0x00000U;
    const std::uint32_t ps_phys = base_phys + 0x01000U;
    const std::uint32_t vb_phys = base_phys + 0x02000U;
    const std::uint32_t ib_phys = base_phys + 0x04000U;
    const std::uint32_t fb_phys = base_phys + 0x10000U;

    const auto vs = BuildGoldenPos3InterpVsUcode(0U);
    WriteBeWordsToPhysical(mem, vs_phys, vs);
    WriteBeWordsToPhysical(mem, ps_phys, ps_ucode_words);

    // 3 vertices x 16 floats: pos + interp0(flat R=0.25) + interp1(centroid G=0.50) +
    // interp2(smooth B=0.75); manifest ps_ucode_words outputs oC0 = interp0 + interp1 + interp2.
    const std::array<float, 48U> verts = {
        -1.0F, 1.0F,  0.5F,  1.0F, 0.25F, 0.0F,  0.0F,  1.0F, 0.0F,  0.50F, 0.0F,  0.0F,
        0.0F,  0.0F,  0.75F, 0.0F, 3.0F,  1.0F,  0.5F,  1.0F, 0.25F, 0.0F,  0.0F,  1.0F,
        0.0F,  0.50F, 0.0F,  0.0F, 0.0F,  0.0F,  0.75F, 0.0F, -1.0F, -3.0F, 0.5F,  1.0F,
        0.25F, 0.0F,  0.0F,  1.0F, 0.0F,  0.50F, 0.0F,  0.0F, 0.0F,  0.0F,  0.75F, 0.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_phys, verts);
    std::memset(mem.TranslatePhysical(fb_phys), 0, k_w * k_h * 4U);

    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_phys, static_cast<std::uint32_t>(vs.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_phys, static_cast<std::uint32_t>(ps_ucode_words.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k4X, /*color_base=*/0U, /*depth_base=*/512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    gpu::SqContextMisc live_misc{};
    live_misc.set_sc_sample_cntl(2U);  // kCentroidsAndCenters
    pm4.WriteReg(gpu::Register::kSqContextMisc, live_misc.raw);
    pm4.WriteReg(gpu::Register::kSqInterpolatorCntl, (0xFFFCU << 16U) | 0xFFFEU);
    pm4.WriteVertexFetchConst(0U, vb_phys, static_cast<std::uint32_t>(verts.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kAverage4Samples, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba;
    const bool submit_ok = pm4.Submit(mem, *gpu.command_processor(), ib_phys);
    const bool read_ok = submit_ok && gpu.ReadbackLastFrameRGBA8(&rgba);
    const auto stats = gpu.Stats();
    gpu.Shutdown();

    if (!submit_ok || !read_ok || stats.draws_executed < 1U || stats.resolves_executed < 1U) {
      *err = "Suite 4: live Metal 4 PM4 4x MSAA draw/resolve failed";
      return false;
    }
    const auto px = SampleRgba8Golden(rgba, k_w, 32U, 32U);
    if (!PixelNearRgba(px, 64U, 128U, 191U, 255U, 10)) {
      *err = "Suite 4: live Metal 4 PM4 4x MSAA flat/centroid resolved pixel mismatch";
      return false;
    }
    suite_res->live_gpu_crc32 =
        ComputeCrc32(std::span<const std::uint8_t>(mem.TranslatePhysical(fb_phys), k_w * k_h * 4U));
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 20U> results = {
      s1x_q16,
      s2x_q16,
      s4x_01_q16,
      s4x_23_q16,
      dim_1x_32,
      dim_1x_64,
      dim_2x_32,
      dim_4x_32,
      dim_4x_64,
      off_2x_s01,
      off_4x_s23,
      (static_cast<std::uint32_t>(m_1x.flat_mask) << 16U) | m_1x.centroid_mask,
      (static_cast<std::uint32_t>(m_4x_mixed.flat_mask) << 16U) | m_4x_mixed.centroid_mask,
      (static_cast<std::uint32_t>(m_4x_all.flat_mask) << 16U) | m_4x_all.centroid_mask,
      msl_qual_flags,
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kSample1, 0)),
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kAverage2Samples01, 0)),
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kAverage2Samples23, 0)),
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kAverage4Samples, 0)),
      std::bit_cast<std::uint32_t>(eval_resolve_red(gpu::CopySampleSelect::kAverage4Samples, 1)),
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 5: hw_xenos_alu_cube_kill
// ----------------------------------------------------------------------------
[[nodiscard]] std::array<float, 4U> EvalXenosCubeRef(std::array<float, 4U> a,
                                                     std::array<float, 4U> b) noexcept {
  const float ax = std::fabs(a[2]);
  const float ay = std::fabs(a[3]);
  const float az = std::fabs(a[0]);
  if (az >= ax && az >= ay) {
    const float face = (a[0] < 0.0F) ? 5.0F : 4.0F;
    const float sc = (a[0] < 0.0F) ? -b[1] : b[1];
    return {-b[0], sc, 2.0F * a[0], face};
  }
  if (ay >= ax) {
    const float face = (a[3] < 0.0F) ? 3.0F : 2.0F;
    const float tc = (a[3] < 0.0F) ? -b[2] : b[2];
    return {tc, b[1], 2.0F * a[3], face};
  }
  const float face = (a[2] < 0.0F) ? 1.0F : 0.0F;
  const float sc = (a[2] < 0.0F) ? b[2] : -b[2];
  return {-b[0], sc, 2.0F * a[2], face};
}

[[nodiscard]] std::array<float, 3U> EvalXenosCubeFaceUvToDirRef(float s_biased, float t_biased,
                                                                float face_id) noexcept {
  const float u = (s_biased - 1.5F) * 2.0F;
  const float v = (t_biased - 1.5F) * 2.0F;
  const float safe_face = std::isfinite(face_id) ? face_id : 0.0F;
  const auto face =
      static_cast<std::uint32_t>(std::clamp(std::floor(safe_face + 0.5F), 0.0F, 5.0F));
  switch (face) {
    case 0U:
      return {1.0F, -v, -u};
    case 1U:
      return {-1.0F, -v, u};
    case 2U:
      return {u, 1.0F, v};
    case 3U:
      return {u, -1.0F, -v};
    case 4U:
      return {u, -v, 1.0F};
    default:
      return {-u, -v, -1.0F};
  }
}

[[nodiscard]] bool RunSuiteXenosAluCubeKill(const toml::table& manifest, bool try_live_metal4,
                                            bool require_live_metal4,
                                            HwGoldenSuiteResult* suite_res,
                                            std::vector<std::uint32_t>* out_words,
                                            std::string* err) {
  std::vector<std::uint32_t> cf_addr_vs_words;
  std::vector<std::uint32_t> alu_cube_kill_ps_words;
  if (!ParseRequiredU32Array(manifest, "cf_addr_vs_words", &cf_addr_vs_words, err) ||
      !ParseRequiredU32Array(manifest, "alu_cube_kill_ps_words", &alu_cube_kill_ps_words, err)) {
    return false;
  }

  // 1. Additive EncodeAluSwizzle invariants (Field Note #5)
  using gpu::ucode::SwizzleChannel;
  const std::uint8_t swiz_xyzw = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kY, SwizzleChannel::kZ, SwizzleChannel::kW});
  const std::uint8_t swiz_xxxx = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX, SwizzleChannel::kX});
  const std::uint8_t swiz_zyxw = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kZ, SwizzleChannel::kY, SwizzleChannel::kX, SwizzleChannel::kW});
  const std::uint8_t swiz_wwww = gpu::ucode::EncodeAluSwizzle(
      {SwizzleChannel::kW, SwizzleChannel::kW, SwizzleChannel::kW, SwizzleChannel::kW});
  const std::uint32_t swiz_packed = (static_cast<std::uint32_t>(swiz_xyzw) << 24U) |
                                    (static_cast<std::uint32_t>(swiz_xxxx) << 16U) |
                                    (static_cast<std::uint32_t>(swiz_zyxw) << 8U) |
                                    static_cast<std::uint32_t>(swiz_wwww);

  // 2. CF word 1 bit 11 AddressingMode (0 = kAbsolute, 1 = kRelative, Field Note #19)
  const auto cf_pair = gpu::ucode::UnpackControlFlowPair(gpu::ucode::RawInstructionSlot{
      .dword_0 = cf_addr_vs_words[3],
      .dword_1 = cf_addr_vs_words[4],
      .dword_2 = cf_addr_vs_words[5],
  });
  const auto cf_abs = gpu::ucode::DecodeControlFlow(cf_pair[0]);
  const auto cf_rel = gpu::ucode::DecodeControlFlow(gpu::ucode::RawControlFlowWord{
      .dword_0 = 0x00004007U,
      .dword_1 = static_cast<std::uint16_t>(0xB800U),
  });
  const auto vs_compiled =
      gpu::ucode::CompileUcodeToMsl4(cf_addr_vs_words, gpu::ucode::ShaderType::kVertex);
  if (!vs_compiled.ok) {
    *err = "CompileUcodeToMsl4 failed on raw XDK CF addressing VS: " + vs_compiled.error;
    return false;
  }
  const bool vs_structured_clean = (vs_compiled.msl_source.find("cf_pc") == std::string::npos) &&
                                   (vs_compiled.msl_source.find("else {") != std::string::npos);
  const std::uint32_t cf_addr_flags = (static_cast<std::uint32_t>(cf_abs.addressing_mode) << 16U) |
                                      (static_cast<std::uint32_t>(cf_rel.addressing_mode) << 8U) |
                                      (vs_structured_clean ? 1U : 0U);

  // 3. Decode -> Analyze -> EmitMsl4 on raw hex PS (cube + tfetchCube + addsc0/subsc0/mulsc1 +
  //    eM0..eM3 + zero-write-mask kill_gt) in both Tier-A and Tier-B ROV modes!
  const auto dec_res =
      gpu::ucode::DecodeShader(alu_cube_kill_ps_words, gpu::ucode::ShaderType::kPixel);
  if (!dec_res.ok) {
    *err = "UcodeDecoder::DecodeShader failed on Suite 5 PS: " + dec_res.error;
    return false;
  }
  const auto lift_no_opt = gpu::ucode::AnalyzeAndLiftShader(
      dec_res.shader, gpu::ucode::AnalyzeOptions{.run_optimizations = false});
  const auto lift_opt = gpu::ucode::AnalyzeAndLiftShader(
      dec_res.shader, gpu::ucode::AnalyzeOptions{.run_optimizations = true});
  if (!lift_no_opt.ok || !lift_opt.ok) {
    *err = "UcodeAnalyzer::AnalyzeAndLiftShader failed on Suite 5 PS";
    return false;
  }
  const auto emit_tier_a = gpu::ucode::EmitMsl4(lift_no_opt.module);
  const auto emit_tier_a_opt = gpu::ucode::EmitMsl4(lift_opt.module);
  gpu::ucode::EmitOptions rov_opts{};
  rov_opts.rov_edram_mode = true;
  const auto emit_tier_b = gpu::ucode::EmitMsl4(lift_opt.module, rov_opts);
  if (!emit_tier_a.ok || !emit_tier_a_opt.ok || !emit_tier_b.ok) {
    *err = "Msl4Emitter::EmitMsl4 failed on Suite 5 PS";
    return false;
  }

  // Verify scalar-const W/X lane convention (addsc0, subsc0, mulsc1)
  const bool has_addsc0 =
      emit_tier_a.msl_source.find("(float_consts[254].z + r[2].y)") != std::string::npos;
  const bool has_subsc0 =
      emit_tier_a.msl_source.find("(float_consts[255].x - r[0].y)") != std::string::npos;
  const bool has_mulsc1 =
      emit_tier_a.msl_source.find("xenos_mul(fabs(float_consts[10].w), r[5].x)") !=
          std::string::npos ||
      emit_tier_a.msl_source.find("(fabs(float_consts[10].w) * r[5].x)") != std::string::npos;
  const std::uint32_t scalar_const_flags =
      (has_addsc0 ? 1U : 0U) | (has_subsc0 ? 2U : 0U) | (has_mulsc1 ? 4U : 0U);

  // Verify cube + tfetchCube + killed-pixel XelloPsMemExportQueue suppression across eM0..eM3!
  const bool has_cube_helpers =
      emit_tier_a_opt.msl_source.find("inline float4 xenos_cube(") != std::string::npos &&
      emit_tier_a_opt.msl_source.find("inline float3 xenos_cube_face_uv_to_dir(") !=
          std::string::npos;
  const bool has_ps_memexport_guard =
      emit_tier_a_opt.memexport_info.active &&
      emit_tier_a_opt.memexport_info.data_register_mask == 0x0FU &&  // eM0..eM3!
      emit_tier_a_opt.msl_source.find("XelloPsMemExportQueue memexport_ps_q = {};") !=
          std::string::npos &&
      emit_tier_a_opt.msl_source.find("xenos_ps_memexport_stage(") != std::string::npos &&
      emit_tier_a_opt.msl_source.find("memexport_killed = true; memexport_ps_q.count = 0u;") !=
          std::string::npos &&
      emit_tier_a_opt.msl_source.find("!memexport_killed") != std::string::npos &&
      emit_tier_a_opt.msl_source.find("xenos_ps_memexport_commit_all(") != std::string::npos &&
      emit_tier_b.msl_source.find("!memexport_killed") != std::string::npos &&
      emit_tier_b.msl_source.find("!out.killed") != std::string::npos;
  const std::uint32_t ps_kill_memexport_flags =
      (has_cube_helpers ? 1U : 0U) | (has_ps_memexport_guard ? 2U : 0U) |
      (static_cast<std::uint32_t>(emit_tier_a_opt.memexport_info.data_register_mask) << 8U);

  // 4. CPU reference evaluation of Xenos CUBEv <-> xenos_cube_face_uv_to_dir across all 6 faces
  const std::array<std::array<float, 3U>, 6U> face_test_dirs = {{
      {2.0F, 0.5F, -1.0F},    // Face 0 (+X): normalized major = (1.0, +0.25, -0.5)
      {-4.0F, -1.0F, 2.0F},   // Face 1 (-X): normalized major = (-1.0, -0.25, +0.5)
      {1.5F, 3.0F, -0.75F},   // Face 2 (+Y): normalized major = (+0.5, 1.0, -0.25)
      {-1.5F, -3.0F, 0.75F},  // Face 3 (-Y): normalized major = (-0.5, -1.0, +0.25)
      {0.5F, -1.0F, 2.0F},    // Face 4 (+Z): normalized major = (+0.25, -0.5, 1.0)
      {-0.5F, 1.0F, -2.0F},   // Face 5 (-Z): normalized major = (-0.25, +0.5, -1.0)
  }};

  std::uint32_t face_ids_packed = 0U;
  std::uint32_t exact_roundtrip_mask = 0U;
  std::array<std::uint32_t, 6U> face_dir_hashes{};
  for (std::uint32_t f = 0U; f < 6U; ++f) {
    const float x = face_test_dirs[f][0];
    const float y = face_test_dirs[f][1];
    const float z = face_test_dirs[f][2];
    const auto cube_out = EvalXenosCubeRef({z, z, x, y}, {y, x, z, z});
    const auto face_id = static_cast<std::uint32_t>(std::lround(cube_out[3]));
    face_ids_packed |= ((face_id & 0xFU) << (f * 4U));

    const float inv_2ma = 1.0F / std::fabs(cube_out[2]);
    const float s_biased = (cube_out[1] * inv_2ma) + 1.5F;
    const float t_biased = (cube_out[0] * inv_2ma) + 1.5F;
    const auto recon = EvalXenosCubeFaceUvToDirRef(s_biased, t_biased, cube_out[3]);

    const float ma = std::max({std::fabs(x), std::fabs(y), std::fabs(z)});
    const float ex = x / ma;
    const float ey = y / ma;
    const float ez = z / ma;
    if (std::fabs(recon[0] - ex) <= 1e-6F && std::fabs(recon[1] - ey) <= 1e-6F &&
        std::fabs(recon[2] - ez) <= 1e-6F && face_id == f) {
      exact_roundtrip_mask |= (1U << f);
    }
    const std::array<std::uint32_t, 3U> dir_bits = {
        std::bit_cast<std::uint32_t>(recon[0]),
        std::bit_cast<std::uint32_t>(recon[1]),
        std::bit_cast<std::uint32_t>(recon[2]),
    };
    face_dir_hashes[f] = ComputeBigEndianWordsCrc32(dir_bits);
  }

  // 5. Real PM4 -> Metal4GraphicsSystem live cube + kill_gt memexport verification (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    memory::Memory mem;
    if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
      *err = "Suite 5: failed to initialize Memory for live Metal 4";
      return false;
    }
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 5: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x80000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 5: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_phys = base_phys + 0x00000U;
    const std::uint32_t ps_phys = base_phys + 0x01000U;
    const std::uint32_t vb_phys = base_phys + 0x02000U;
    const std::uint32_t ib_live_phys = base_phys + 0x04000U;
    const std::uint32_t ib_kill_phys = base_phys + 0x06000U;
    const std::uint32_t me_live_phys = base_phys + 0x08000U;
    const std::uint32_t me_kill_phys = base_phys + 0x09000U;
    const std::uint32_t fb_phys = base_phys + 0x10000U;
    const std::uint32_t cube_phys = base_phys + 0x20000U;  // 6 * 64 * 64 * 4 = 98,304 B

    // Use vfetch slot 3 so tfetchCube slot 0 (0x4800..0x4805) never aliases vertex fetch!
    const auto vs = BuildGoldenPos3InterpVsUcode(3U);
    WriteBeWordsToPhysical(mem, vs_phys, vs);
    WriteBeWordsToPhysical(mem, ps_phys, alu_cube_kill_ps_words);

    const std::array<float, 4U> r0_dir = {0.5F, 0.25F, 1.0F, 0.5F};
    const std::array<float, 48U> verts = {
        -1.0F, 1.0F,  0.5F, 1.0F, r0_dir[0], r0_dir[1], r0_dir[2], r0_dir[3],
        0.0F,  0.0F,  0.0F, 1.0F, 0.25F,     0.50F,     0.75F,     1.0F,
        3.0F,  1.0F,  0.5F, 1.0F, r0_dir[0], r0_dir[1], r0_dir[2], r0_dir[3],
        0.0F,  0.0F,  0.0F, 1.0F, 0.25F,     0.50F,     0.75F,     1.0F,
        -1.0F, -3.0F, 0.5F, 1.0F, r0_dir[0], r0_dir[1], r0_dir[2], r0_dir[3],
        0.0F,  0.0F,  0.0F, 1.0F, 0.25F,     0.50F,     0.75F,     1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_phys, verts);

    // Populate 6 distinct 64x64 linear RGBA8 cubemap faces (256 B/row aligned).
    const std::array<std::array<std::uint8_t, 4U>, 6U> face_colors = {{
        {240U, 64U, 64U, 255U},
        {64U, 240U, 64U, 255U},
        {64U, 64U, 240U, 255U},
        {240U, 240U, 64U, 255U},
        {240U, 64U, 240U, 255U},
        {64U, 240U, 240U, 255U},
    }};
    auto* cube_ram = mem.TranslatePhysical(cube_phys);
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      std::uint8_t* face_dst = cube_ram + (static_cast<std::size_t>(f) * k_w * k_h * 4U);
      for (std::uint32_t px = 0U; px < k_w * k_h; ++px) {
        std::memcpy(face_dst + (static_cast<std::size_t>(px) * 4U), face_colors[f].data(), 4U);
      }
    }
    mem.dirty_tracker().MarkRangeDirty(cube_phys, 6U * k_w * k_h * 4U);

    gpu::TextureFetchConstant cube_tfc{};
    cube_tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U);  // linear, clamp-to-edge
    cube_tfc.words[1] =
        static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (cube_phys & 0xFFFFF000U);
    cube_tfc.words[2] = ((k_w - 1U) & 0x1FFFU) | (((k_h - 1U) & 0x1FFFU) << 13U);
    cube_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
    cube_tfc.words[4] = 0U;
    cube_tfc.words[5] = static_cast<std::uint32_t>(gpu::TextureDimension::kCube) << 9U;

    std::memset(mem.TranslatePhysical(me_live_phys), 0, 256U);
    std::memset(mem.TranslatePhysical(me_kill_phys), 0, 256U);
    std::memset(mem.TranslatePhysical(fb_phys), 0, k_w * k_h * 4U);

    const gpu::ucode::MemExportStreamDesc live_stream{
        .base_address_bytes = me_live_phys,
        .max_elements = 4U,
        .format = gpu::ucode::MemExportFormat::k_32_32_32_32_FLOAT,
        .endian = gpu::ucode::Endian::k8in32,
        .element_stride_dwords = 4U,
    };

    // Draw A (live): c[1]=(0,0,0,0) -> kill_gt(c[1], r0) is FALSE -> commits eM0..eM3 + color!
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_phys, static_cast<std::uint32_t>(vs.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_phys,
               static_cast<std::uint32_t>(alu_cube_kill_ps_words.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteTextureFetchConst(0U, cube_tfc);
    pm4.WriteVertexFetchConst(3U, vb_phys, static_cast<std::uint32_t>(verts.size()),
                              gpu::Endian::k8in32);
    pm4.WriteAluConstRaw(gpu::ps_const_base, 0U,
                         gpu::metal4::PackXenosGpuMemExportConstant(live_stream));
    pm4.WriteAluConstFloat(gpu::ps_const_base, 1U, {0.0F, 0.0F, 0.0F, 0.0F});
    pm4.WriteAluConstFloat(gpu::ps_const_base, 2U, {0.0F, 0.0F, 0.0F, 0.0F});
    pm4.WriteAluConstFloat(gpu::ps_const_base, 10U, {1.0F, 1.0F, 1.0F, 1.0F});
    pm4.WriteAluConstFloat(gpu::ps_const_base, 254U, {0.1F, 0.1F, 0.1F, 0.1F});
    pm4.WriteAluConstFloat(gpu::ps_const_base, 255U, {1.0F, 1.0F, 1.0F, 1.0F});
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_live;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_live_phys) ||
        gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) == 0U ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_live)) {
      gpu.Shutdown();
      *err = "Suite 5: live Metal 4 PM4 cube+memexport draw failed";
      return false;
    }

    const std::uint32_t me_live_va = memory::physical_mirror_64k_base | me_live_phys;
    bool em3_matches = true;
    for (std::uint32_t c = 0U; c < 4U; ++c) {
      const auto got = std::bit_cast<float>(mem.Read<std::uint32_t>(me_live_va + 48U + (c * 4U)));
      if (!std::isfinite(got) || std::fabs(got - r0_dir[c]) > 1e-4F) {
        em3_matches = false;
      }
    }
    const auto live_px = SampleRgba8Golden(rgba_live, k_w, 32U, 32U);
    const bool live_color_nonzero = (live_px[0] > 0U || live_px[1] > 0U || live_px[2] > 0U);

    // Draw B (killed): c[1]=(2,2,2,2) -> kill_gt(c[1], r0) is TRUE -> eM0..eM3 MUST stay 0!
    gpu::ucode::MemExportStreamDesc kill_stream = live_stream;
    kill_stream.base_address_bytes = me_kill_phys;
    pm4.Clear();
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteAluConstRaw(gpu::ps_const_base, 0U,
                         gpu::metal4::PackXenosGpuMemExportConstant(kill_stream));
    pm4.WriteAluConstFloat(gpu::ps_const_base, 1U, {2.0F, 2.0F, 2.0F, 2.0F});
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);

    const bool kill_submit_ok = pm4.Submit(mem, *gpu.command_processor(), ib_kill_phys);
    const std::uint64_t kill_fence =
        kill_submit_ok ? gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) : 0U;
    gpu.Shutdown();

    if (!em3_matches || !live_color_nonzero || !kill_submit_ok || kill_fence == 0U) {
      *err = "Suite 5: live Metal 4 PM4 cube sample or live eM0..eM3 memexport mismatch";
      return false;
    }
    const std::uint8_t* kill_bytes = mem.TranslatePhysical(me_kill_phys);
    for (std::size_t i = 0U; i < 64U; ++i) {
      if (kill_bytes[i] != 0U) {
        *err = "Suite 5: killed pixel failed to suppress XelloPsMemExportQueue writes";
        return false;
      }
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(gpu_crc,
                          std::span<const std::uint8_t>(mem.TranslatePhysical(me_live_phys), 64U));
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_phys), k_w * k_h * 4U));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 12U> results = {
      swiz_packed,        cf_addr_flags,        scalar_const_flags, ps_kill_memexport_flags,
      face_ids_packed,    exact_roundtrip_mask, face_dir_hashes[0], face_dir_hashes[1],
      face_dir_hashes[2], face_dir_hashes[3],   face_dir_hashes[4], face_dir_hashes[5],
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 6: hw_xenos_memexport_tess
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteXenosMemexportTess(const toml::table& manifest, bool try_live_metal4,
                                              bool require_live_metal4,
                                              HwGoldenSuiteResult* suite_res,
                                              std::vector<std::uint32_t>* out_words,
                                              std::string* err) {
  std::vector<std::uint32_t> vs_memexport_words;
  std::vector<std::uint32_t> pm4_words;
  if (!ParseRequiredU32Array(manifest, "vs_memexport_words", &vs_memexport_words, err) ||
      !ParseRequiredU32Array(manifest, "pm4_words", &pm4_words, err)) {
    return false;
  }

  // 1. 0x4B000000 constant-bias eA + const0100 stream descriptor + dirty range clamping
  constexpr std::uint32_t ea_x_elem_42 = 0x4B000000U | 42U;
  constexpr std::uint32_t ea_y_const0100_c12 = 0x4B000000U | 12U;
  const std::uint32_t decoded_elem_idx = ea_x_elem_42 & 0x007FFFFFU;
  const std::uint32_t decoded_const_idx =
      ((ea_y_const0100_c12 & 0xFF800000U) == 0x4B000000U) ? (ea_y_const0100_c12 & 0xFFU) : 0U;

  const gpu::ucode::MemExportStreamDesc stream_desc{
      .base_address_bytes = 0x02400000U,
      .max_elements = 256U,
      .format = gpu::ucode::MemExportFormat::k_32_32_32_32_FLOAT,
      .endian = gpu::ucode::Endian::k8in32,
      .is_signed = false,
      .is_normalized = false,
      .swap_rb = false,
      .element_stride_dwords = 4U,
      .exp_adjust = 0,
  };
  const auto packed_stream = gpu::ucode::PackMemExportStreamConstant(stream_desc);
  const auto dirty_range = gpu::ucode::ComputeMemExportDirtyRange(packed_stream, 0U);

  // 2. Rasterization-disabled `vertex void xenos_vs_memexport_main` (Field Note #4) +
  //    compute memexport + tessellation domain + mesh callable VS
  gpu::ucode::EmitOptions void_vs_opts{};
  void_vs_opts.rasterization_disabled_memexport = true;
  const auto void_vs = gpu::ucode::CompileUcodeToMsl4(
      vs_memexport_words, gpu::ucode::ShaderType::kVertex, void_vs_opts);

  gpu::ucode::EmitOptions cs_opts{};
  cs_opts.compute_memexport_mode = true;
  const auto cs_vs =
      gpu::ucode::CompileUcodeToMsl4(vs_memexport_words, gpu::ucode::ShaderType::kVertex, cs_opts);

  gpu::ucode::EmitOptions tess_opts{};
  tess_opts.tessellation_domain_mode = true;
  const auto tess_vs = gpu::ucode::CompileUcodeToMsl4(vs_memexport_words,
                                                      gpu::ucode::ShaderType::kVertex, tess_opts);

  gpu::ucode::EmitOptions mesh_opts{};
  mesh_opts.emit_mesh_callable_vs = true;
  const auto mesh_vs = gpu::ucode::CompileUcodeToMsl4(vs_memexport_words,
                                                      gpu::ucode::ShaderType::kVertex, mesh_opts);

  if (!void_vs.ok || !cs_vs.ok || !tess_vs.ok || !mesh_vs.ok) {
    *err = "CompileUcodeToMsl4 failed on Suite 6 VS memexport/tessellation variants";
    return false;
  }

  const bool void_vs_sig_ok =
      void_vs.is_rasterization_disabled_memexport &&
      void_vs.entry_point_name == "xenos_vs_memexport_main" && void_vs.memexport_info.active &&
      void_vs.memexport_info.requires_device_alias_barrier &&
      void_vs.memexport_info.requires_shared_event_signal &&
      void_vs.memexport_info.stream_const_indices[0] == 12 &&
      void_vs.msl_source.find("vertex void xenos_vs_memexport_main(") != std::string::npos &&
      void_vs.msl_source.find("device uint* guest_ram [[buffer(3)]]") != std::string::npos &&
      void_vs.msl_source.find("[[position") == std::string::npos &&
      void_vs.msl_source.find("return out;") == std::string::npos;
  const bool other_modes_ok =
      cs_vs.is_compute_memexport &&
      cs_vs.msl_source.find("kernel void xenos_cs_memexport_main(") != std::string::npos &&
      tess_vs.is_tessellation_domain &&
      tess_vs.msl_source.find("xenos_domain_eval(") != std::string::npos &&
      mesh_vs.is_mesh_callable_vs &&
      mesh_vs.msl_source.find("[[mesh]] void xenos_vs_mesh_main(") != std::string::npos;
  const auto stream_c0 = static_cast<std::uint32_t>(
      static_cast<std::uint8_t>(void_vs.memexport_info.stream_const_indices[0]));
  const std::uint32_t msl_mode_flags =
      (void_vs_sig_ok ? 1U : 0U) | (other_modes_ok ? 2U : 0U) |
      (static_cast<std::uint32_t>(void_vs.memexport_info.data_register_mask) << 8U) |
      (stream_c0 << 16U);

  // 3. Primitive & tessellation index expansion + CommandProcessor dispatch
  std::vector<std::uint32_t> quad_indices;
  gpu::PrimitiveType quad_dst = gpu::PrimitiveType::kNone;
  const std::array<std::uint16_t, 4U> quad_src_be = {
      std::byteswap(static_cast<std::uint16_t>(10U)),
      std::byteswap(static_cast<std::uint16_t>(11U)),
      std::byteswap(static_cast<std::uint16_t>(12U)),
      std::byteswap(static_cast<std::uint16_t>(13U)),
  };
  const auto quad_conv = gpu::ConvertPrimitiveIndices(
      gpu::PrimitiveType::kQuadList, gpu::IndexFormat::kInt16, gpu::Endian::k8in16,
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(quad_src_be.data()),
                                    quad_src_be.size() * sizeof(std::uint16_t)),
      4U, false, 0xFFFFU, quad_indices, &quad_dst);
  const std::uint32_t quad_crc = ComputeBigEndianWordsCrc32(quad_indices);

  std::vector<std::uint32_t> rect_indices;
  std::vector<gpu::RectListSynthesisRecord> rect_records;
  gpu::PrimitiveType rect_dst = gpu::PrimitiveType::kNone;
  const std::array<std::uint16_t, 3U> rect_src_be = {
      std::byteswap(static_cast<std::uint16_t>(4U)),
      std::byteswap(static_cast<std::uint16_t>(5U)),
      std::byteswap(static_cast<std::uint16_t>(6U)),
  };
  const auto rect_conv = gpu::ConvertPrimitiveIndices(
      gpu::PrimitiveType::kRectangleList, gpu::IndexFormat::kInt16, gpu::Endian::k8in16,
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(rect_src_be.data()),
                                    rect_src_be.size() * sizeof(std::uint16_t)),
      3U, false, 0xFFFFU, rect_indices, &rect_dst, &rect_records);
  const std::uint32_t rect_crc = ComputeBigEndianWordsCrc32(rect_indices);
  const gpu::Float4 v3_extrap = gpu::ExtrapolateRectangleListVertex(
      gpu::Float4{.x = -1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F},
      gpu::Float4{.x = 1.0F, .y = 1.0F, .z = 0.5F, .w = 1.0F},
      gpu::Float4{.x = -1.0F, .y = -1.0F, .z = 0.5F, .w = 1.0F});

  // Non-restart 0xFFFF strip promotion vs restart 0xFFFF -> 0xFFFFFFFF
  const std::array<std::uint16_t, 4U> strip_src_be = {
      std::byteswap(static_cast<std::uint16_t>(1U)),
      std::byteswap(static_cast<std::uint16_t>(2U)),
      std::byteswap(static_cast<std::uint16_t>(0xFFFFU)),
      std::byteswap(static_cast<std::uint16_t>(3U)),
  };
  std::vector<std::uint32_t> strip_no_reset;
  std::vector<std::uint32_t> strip_with_reset;
  const auto strip_conv_no_rst = gpu::ConvertPrimitiveIndices(
      gpu::PrimitiveType::kTriangleStrip, gpu::IndexFormat::kInt16, gpu::Endian::k8in16,
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(strip_src_be.data()),
                                    strip_src_be.size() * sizeof(std::uint16_t)),
      4U, /*reset_enabled=*/false, 0xFFFFU, strip_no_reset, nullptr);
  const auto strip_conv_rst = gpu::ConvertPrimitiveIndices(
      gpu::PrimitiveType::kTriangleStrip, gpu::IndexFormat::kInt16, gpu::Endian::k8in16,
      std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(strip_src_be.data()),
                                    strip_src_be.size() * sizeof(std::uint16_t)),
      4U, /*reset_enabled=*/true, 0xFFFFU, strip_with_reset, nullptr);

  // Execute PM4 memexport + tessellation draw stream through CommandProcessor
  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for Suite 6 CommandProcessor";
    return false;
  }
  const std::uint32_t ib_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    mem.Write<std::uint32_t>(ib_guest + static_cast<std::uint32_t>(i * 4U), pm4_words[i]);
  }
  GoldenMockCommandBackend mock_backend;
  gpu::CommandProcessor cp(&mem, &mock_backend);
  if (!cp.ExecuteIndirectBuffer(memory::Memory::PhysicalMirrorToPhysical(ib_guest),
                                static_cast<std::uint32_t>(pm4_words.size()))) {
    *err = "CommandProcessor::ExecuteIndirectBuffer failed on Suite 6 PM4 stream";
    return false;
  }
  if (mock_backend.draws.size() != 3U) {
    *err = "Expected 3 draws (memexport point, rect list, quad patch) from Suite 6 PM4 stream";
    return false;
  }

  const auto mode_ctrl =
      gpu::RbModeControl{.raw = cp.register_file().Read(gpu::Register::kRbModeControl)};
  const std::uint32_t cp_draw_summary =
      (static_cast<std::uint32_t>(mode_ctrl.edram_mode()) << 24U) |
      (static_cast<std::uint32_t>(mock_backend.draws[0].primitive_type) << 16U) |
      (static_cast<std::uint32_t>(mock_backend.draws[1].primitive_type) << 8U) |
      static_cast<std::uint32_t>(mock_backend.draws[2].primitive_type);

  // 4. Real PM4 -> Metal4GraphicsSystem live memexport + Mesh + QuadPatch tess (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 6: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x80000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 6: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_me_phys = base_phys + 0x00000U;
    const std::uint32_t vs_rect_phys = base_phys + 0x01000U;
    const std::uint32_t ps_rect_phys = base_phys + 0x02000U;
    const std::uint32_t vb_rect_phys = base_phys + 0x03000U;
    const std::uint32_t vb_tess_phys = base_phys + 0x04000U;
    const std::uint32_t ib_me_phys = base_phys + 0x06000U;
    const std::uint32_t ib_rect_phys = base_phys + 0x08000U;
    const std::uint32_t ib_tess_phys = base_phys + 0x0A000U;
    const std::uint32_t me_out_phys = base_phys + 0x10000U;
    const std::uint32_t tess_out_phys = base_phys + 0x12000U;
    const std::uint32_t fb_rect_phys = base_phys + 0x20000U;

    // 4A: Manifest vs_memexport_words (`vertex void`, EdramMode::kNop, stream c[12], 4 verts)
    WriteBeWordsToPhysical(mem, vs_me_phys, vs_memexport_words);
    std::memset(mem.TranslatePhysical(me_out_phys), 0, 256U);
    mem.dirty_tracker().ResetAllClean();

    const gpu::ucode::MemExportStreamDesc live_me_stream{
        .base_address_bytes = me_out_phys,
        .max_elements = 16U,
        .format = gpu::ucode::MemExportFormat::k_32_32_32_32_FLOAT,
        .endian = gpu::ucode::Endian::k8in32,
        .element_stride_dwords = 4U,
    };
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_me_phys,
               static_cast<std::uint32_t>(vs_memexport_words.size()));
    pm4.WriteAluConstFloat(gpu::vs_const_base, 0U, {2.0F, 0.0F, 0.0F, 0.0F});
    pm4.WriteAluConstFloat(gpu::vs_const_base, 1U, {10.0F, 20.0F, 30.0F, 40.0F});
    pm4.WriteAluConstFloat(gpu::vs_const_base, 2U, {3.0F, 5.0F, 7.0F, 9.0F});
    pm4.WriteAluConstFloat(gpu::vs_const_base, 3U, {0.0F, 0.0F, 0.0F, 1.0F});
    pm4.WriteAluConstRaw(gpu::vs_const_base, 12U,
                         gpu::metal4::PackXenosGpuMemExportConstant(live_me_stream));
    gpu::RbModeControl nop_mc{};
    nop_mc.set_edram_mode(gpu::EdramMode::kNop);
    pm4.WriteReg(gpu::Register::kRbModeControl, nop_mc.raw);
    pm4.DrawAuto(gpu::PrimitiveType::kPointList, 4U);

    if (!pm4.Submit(mem, *gpu.command_processor(), ib_me_phys) ||
        gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) == 0U ||
        !mem.dirty_tracker().HasDirtyPagesInRange(me_out_phys, 128U)) {
      gpu.Shutdown();
      *err = "Suite 6: live Metal 4 PM4 vertex-void memexport draw failed";
      return false;
    }

    const std::uint32_t me_out_va = memory::physical_mirror_64k_base | me_out_phys;
    for (std::uint32_t vid = 0U; vid < 4U; ++vid) {
      const std::uint32_t em0_off = (vid * 2U) * 16U;
      const std::uint32_t em1_off = (vid * 2U + 1U) * 16U;
      const auto em0_x = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em0_off + 0U));
      const auto em0_y = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em0_off + 4U));
      const auto em0_z = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em0_off + 8U));
      const auto em0_w = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em0_off + 12U));
      const auto em1_x = std::bit_cast<float>(mem.Read<std::uint32_t>(me_out_va + em1_off + 0U));
      if (std::fabs(em0_x - (static_cast<float>(vid) + 10.0F)) > 1e-4F ||
          std::fabs(em0_y - 20.0F) > 1e-4F || std::fabs(em0_z - 30.0F) > 1e-4F ||
          std::fabs(em0_w - 40.0F) > 1e-4F ||
          std::fabs(em1_x - (static_cast<float>(vid) * 3.0F)) > 1e-4F) {
        gpu.Shutdown();
        *err = "Suite 6: live Metal 4 PM4 vertex-void memexport payload mismatch";
        return false;
      }
    }

    // 4B: PM4 kRectangleList Mesh Shader draw (extrapolated v3 corner) + resolve + swap
    const auto vs_rect = BuildGoldenPosColorVsUcode(0U);
    const auto ps_rect = BuildGoldenPassThroughPsUcode();
    WriteBeWordsToPhysical(mem, vs_rect_phys, vs_rect);
    WriteBeWordsToPhysical(mem, ps_rect_phys, ps_rect);
    const std::array<float, 24U> rect_verts = {
        -1.0F, 1.0F,  0.5F,  1.0F, 0.25F, 0.75F, 0.50F, 1.0F, 1.0F,  1.0F,  0.5F,  1.0F,
        0.25F, 0.75F, 0.50F, 1.0F, -1.0F, -1.0F, 0.5F,  1.0F, 0.25F, 0.75F, 0.50F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_rect_phys, rect_verts);
    std::memset(mem.TranslatePhysical(fb_rect_phys), 0, k_w * k_h * 4U);

    pm4.Clear();
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_rect_phys, static_cast<std::uint32_t>(vs_rect.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_rect_phys, static_cast<std::uint32_t>(ps_rect.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteVertexFetchConst(0U, vb_rect_phys, static_cast<std::uint32_t>(rect_verts.size()),
                              gpu::Endian::k8in32);
    const std::array<std::uint32_t, 3U> rect_imm = {0U, 1U, 2U};
    pm4.DrawImmediateU32(gpu::PrimitiveType::kRectangleList, rect_imm);
    pm4.EmitResolveToGuest(fb_rect_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, false, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_rect_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_rect;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_rect_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_rect)) {
      gpu.Shutdown();
      *err = "Suite 6: live Metal 4 PM4 kRectangleList mesh draw/resolve failed";
      return false;
    }
    const auto p_tl = SampleRgba8Golden(rgba_rect, k_w, 8U, 8U);
    const auto p_v3 = SampleRgba8Golden(rgba_rect, k_w, 56U, 56U);
    if (!PixelNearRgba(p_tl, 64U, 191U, 128U, 255U, 10) ||
        !PixelNearRgba(p_v3, 64U, 191U, 128U, 255U, 10)) {
      gpu.Shutdown();
      *err = "Suite 6: live Metal 4 PM4 kRectangleList extrapolated v3 pixel mismatch";
      return false;
    }

    // 4C: PM4 kQuadPatch Compute Tessellation + zero-copy UMA memexport
    const std::array<float, 32U> quad_cps = {
        -0.5F, -0.5F, 0.25F, 1.0F, 1.0F,  0.0F, 0.0F, 1.0F,  0.5F, -0.5F, 0.25F,
        1.0F,  0.0F,  1.0F,  0.0F, 1.0F,  0.5F, 0.5F, 0.25F, 1.0F, 0.0F,  0.0F,
        1.0F,  1.0F,  -0.5F, 0.5F, 0.25F, 1.0F, 1.0F, 1.0F,  0.0F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_tess_phys, quad_cps);
    std::memset(mem.TranslatePhysical(tess_out_phys), 0, 1024U);

    gpu.SetMemExportStreamOverride(0U,
                                   gpu::ucode::MemExportStreamDesc{
                                       .base_address_bytes = tess_out_phys,
                                       .max_elements = 16U,
                                       .format = gpu::ucode::MemExportFormat::k_32_32_32_32_FLOAT,
                                       .endian = gpu::ucode::Endian::k8in32,
                                       .element_stride_dwords = 8U,
                                   });
    pm4.Clear();
    pm4.WriteVertexFetchConst(0U, vb_tess_phys, static_cast<std::uint32_t>(quad_cps.size()),
                              gpu::Endian::k8in32);
    pm4.WriteReg(gpu::Register::kVgtHosCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
    pm4.WriteReg(gpu::Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(2.0F));
    pm4.WriteReg(gpu::Register::kRbModeControl, nop_mc.raw);
    pm4.DrawAuto(gpu::PrimitiveType::kQuadPatch, 4U);

    const bool tess_ok = pm4.Submit(mem, *gpu.command_processor(), ib_tess_phys);
    gpu.ClearMemExportStreamOverrides();
    const std::uint64_t tess_fence =
        tess_ok ? gpu.FlushMemExportForCpuRead(/*wait_for_gpu=*/true) : 0U;
    const auto stats = gpu.Stats();
    gpu.Shutdown();

    if (!tess_ok || tess_fence == 0U || stats.memexport_draws < 2U ||
        stats.guest_mesh_shader_draws < 1U || stats.tess_draws < 1U) {
      *err = "Suite 6: live Metal 4 PM4 kQuadPatch tessellation memexport failed";
      return false;
    }
    const std::uint32_t tess_va = memory::physical_mirror_64k_base | tess_out_phys;
    const auto v0x = std::bit_cast<float>(mem.Read<std::uint32_t>(tess_va + 0U));
    const auto v0y = std::bit_cast<float>(mem.Read<std::uint32_t>(tess_va + 4U));
    const auto v0z = std::bit_cast<float>(mem.Read<std::uint32_t>(tess_va + 8U));
    const auto v0w = std::bit_cast<float>(mem.Read<std::uint32_t>(tess_va + 12U));
    if (std::fabs(v0x - (-0.5F)) > 1e-4F || std::fabs(v0y - (-0.5F)) > 1e-4F ||
        std::fabs(v0z - 0.25F) > 1e-4F || std::fabs(v0w - 1.0F) > 1e-4F) {
      *err = "Suite 6: live Metal 4 PM4 kQuadPatch exported CP0 mismatch";
      return false;
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(gpu_crc,
                          std::span<const std::uint8_t>(mem.TranslatePhysical(me_out_phys), 128U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(
                                       mem.TranslatePhysical(fb_rect_phys), k_w * k_h * 4U));
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(tess_out_phys), 256U));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 16U> results = {
      (decoded_elem_idx << 16U) | decoded_const_idx,
      packed_stream[0],
      dirty_range.physical_base_bytes,
      dirty_range.size_bytes,
      msl_mode_flags,
      (quad_conv.output_index_count << 16U) | quad_conv.primitive_count,
      quad_crc,
      (rect_conv.output_index_count << 16U) | rect_conv.rect_v3_base_index,
      rect_crc,
      std::bit_cast<std::uint32_t>(v3_extrap.x),
      std::bit_cast<std::uint32_t>(v3_extrap.y),
      strip_no_reset[2],
      strip_with_reset[2],
      (strip_conv_no_rst.primitive_count << 16U) | strip_conv_rst.primitive_count,
      gpu::IsPatchPrimitiveType(mock_backend.draws[2].primitive_type) ? 1U : 0U,
      cp_draw_summary,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 7: hw_xma2_loop_straddle
// ----------------------------------------------------------------------------
class XmaBitWriter {
 public:
  void WriteBits(std::uint32_t value, std::uint32_t count) {
    for (std::uint32_t i = 0U; i < count; ++i) {
      const std::uint32_t shift = count - 1U - i;
      WriteBit((value >> shift) & 1U);
    }
  }

  void WriteBit(std::uint32_t bit) {
    const std::size_t byte_idx = bit_pos_ >> 3U;
    const std::uint32_t bit_shift = 7U - (bit_pos_ & 7U);
    if (byte_idx >= bytes_.size()) {
      bytes_.resize(byte_idx + 1U, 0U);
    }
    if ((bit & 1U) != 0U) {
      bytes_[byte_idx] |= static_cast<std::uint8_t>(1U << bit_shift);
    }
    ++bit_pos_;
  }

  [[nodiscard]] std::uint32_t bit_count() const noexcept { return bit_pos_; }
  [[nodiscard]] std::uint32_t ReadBit(std::uint32_t idx) const noexcept {
    return (static_cast<std::uint32_t>(bytes_[idx >> 3U]) >> (7U - (idx & 7U))) & 1U;
  }

 private:
  std::vector<std::uint8_t> bytes_;
  std::uint32_t bit_pos_ = 0U;
};

[[nodiscard]] XmaBitWriter BuildCleanRoomXma2MonoFrame(bool more_frames) {
  XmaBitWriter bw;
  bw.WriteBits(31U, 15U);  // 15-bit frame length prefix (31 bits total)
  bw.WriteBit(1U);         // fixed_channel_layout = 1
  bw.WriteBit(0U);         // max_subframe_len_bit = 0 -> 512 samples
  bw.WriteBits(0U, 8U);    // drc_gain = 0
  bw.WriteBit(0U);         // has_trim = 0
  bw.WriteBit(0U);         // ext_header = 0
  bw.WriteBit(0U);         // reserved = 0
  bw.WriteBit(0U);         // transmit_coefs[0] = 0
  bw.WriteBit(0U);         // 1-bit frame pad
  bw.WriteBit(more_frames ? 1U : 0U);
  return bw;
}

void WriteXmaPacketBit(std::array<std::uint8_t, apu::xma_packet_size_bytes>* pkt,
                       std::uint32_t bit_index, std::uint32_t bit_val) noexcept {
  const std::uint32_t byte_idx = bit_index >> 3U;
  const std::uint32_t shift = 7U - (bit_index & 7U);
  if (bit_val != 0U) {
    (*pkt)[byte_idx] |= static_cast<std::uint8_t>(1U << shift);
  } else {
    (*pkt)[byte_idx] &= static_cast<std::uint8_t>(~(1U << shift));
  }
}

void WriteXmaPacketBits(std::array<std::uint8_t, apu::xma_packet_size_bytes>* pkt,
                        std::uint32_t start_bit, std::uint32_t value,
                        std::uint32_t count) noexcept {
  for (std::uint32_t i = 0U; i < count; ++i) {
    WriteXmaPacketBit(pkt, start_bit + i, (value >> (count - 1U - i)) & 1U);
  }
}

[[nodiscard]] bool RunSuiteXma2LoopStraddle(const toml::table& manifest,
                                            std::vector<std::uint32_t>* out_words,
                                            std::string* err) {
  std::uint32_t inf_loop_ticks = 0U;
  std::uint32_t inf_subframe_start = 0U;
  std::uint32_t inf_subframe_end = 0U;
  std::uint32_t fin_loop_count = 0U;
  std::uint32_t fin_subframe_start = 0U;
  std::uint32_t fin_subframe_end = 0U;
  if (!ParseRequiredU32(manifest, "infinite_loop_ticks", &inf_loop_ticks, err) ||
      !ParseRequiredU32(manifest, "infinite_loop_subframe_start", &inf_subframe_start, err) ||
      !ParseRequiredU32(manifest, "infinite_loop_subframe_end", &inf_subframe_end, err) ||
      !ParseRequiredU32(manifest, "finite_loop_count", &fin_loop_count, err) ||
      !ParseRequiredU32(manifest, "finite_loop_subframe_start", &fin_subframe_start, err) ||
      !ParseRequiredU32(manifest, "finite_loop_subframe_end", &fin_subframe_end, err)) {
    return false;
  }

  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for XMA2 loop straddle suite";
    return false;
  }

  const std::uint32_t ctx_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  const std::uint32_t in_buf0 =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  const std::uint32_t in_buf1 =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  const std::uint32_t out_buf =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  if (ctx_guest == 0U || in_buf0 == 0U || in_buf1 == 0U || out_buf == 0U) {
    *err = "Failed to allocate guest XMA2 buffers";
    return false;
  }

  // Build 2 packets in input_buffer_0 + 1 packet in input_buffer_1:
  // - buf0 pkt0: Frame 0 at bit 32 (loop_start = 32), followed by 0x7FFF -> advances to pkt1.
  // - buf0 pkt1: Frame 1 starts at bit 16368 of pkt1 (bit 32752 of buf0: 16 bits in buf0 +
  //   15 continuation bits at bit 32..46 of buf1 pkt0 -> straddling input_buffer_0 ->
  //   input_buffer_1!).
  // - buf1 pkt0: 15 continuation bits of Frame 1 at bits 32..46, then Frame 2 at bits 47..77,
  //   then 0x7FFF with packet_skip_count = 0xFF (EOS).
  std::array<std::uint8_t, apu::xma_packet_size_bytes> b0_p0{};
  std::array<std::uint8_t, apu::xma_packet_size_bytes> b0_p1{};
  std::array<std::uint8_t, apu::xma_packet_size_bytes> b1_p0{};

  const XmaBitWriter frame0 = BuildCleanRoomXma2MonoFrame(false);
  const XmaBitWriter frame1 = BuildCleanRoomXma2MonoFrame(false);
  const XmaBitWriter frame2 = BuildCleanRoomXma2MonoFrame(false);

  const apu::XmaPacketHeader h_b0_p0{
      .frame_count = 1U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 1U,
      .packet_skip_count = 0U,
  };
  base::StoreBigEndian<std::uint32_t>(b0_p0.data(), apu::PackXmaPacketHeader(h_b0_p0));
  for (std::uint32_t b = 0U; b < frame0.bit_count(); ++b) {
    WriteXmaPacketBit(&b0_p0, apu::xma_packet_header_bits + b, frame0.ReadBit(b));
  }
  WriteXmaPacketBits(&b0_p0, apu::xma_packet_header_bits + frame0.bit_count(), 0x7FFFU, 15U);

  constexpr std::uint32_t p1_straddle_bit = apu::xma_packet_size_bits - 16U;  // 16368
  constexpr std::uint32_t buf0_straddle_start_bit =
      apu::xma_packet_size_bits + p1_straddle_bit;  // 32752
  const apu::XmaPacketHeader h_b0_p1{
      .frame_count = 1U,
      .frame_offset_in_bits =
          static_cast<std::uint16_t>(p1_straddle_bit - apu::xma_packet_header_bits),
      .packet_metadata = 1U,
      .packet_skip_count = 0U,
  };
  base::StoreBigEndian<std::uint32_t>(b0_p1.data(), apu::PackXmaPacketHeader(h_b0_p1));
  for (std::uint32_t b = 0U; b < 16U; ++b) {
    WriteXmaPacketBit(&b0_p1, p1_straddle_bit + b, frame1.ReadBit(b));
  }

  constexpr std::uint32_t tail_bits_in_b1 = 31U - 16U;  // 15 bits
  const apu::XmaPacketHeader h_b1_p0{
      .frame_count = 1U,
      .frame_offset_in_bits = static_cast<std::uint16_t>(tail_bits_in_b1),
      .packet_metadata = 1U,
      .packet_skip_count = apu::xma_packet_skip_eos,
  };
  base::StoreBigEndian<std::uint32_t>(b1_p0.data(), apu::PackXmaPacketHeader(h_b1_p0));
  for (std::uint32_t b = 16U; b < 31U; ++b) {
    WriteXmaPacketBit(&b1_p0, apu::xma_packet_header_bits + (b - 16U), frame1.ReadBit(b));
  }
  const std::uint32_t frame2_start_in_b1 = apu::xma_packet_header_bits + tail_bits_in_b1;  // 47
  for (std::uint32_t b = 0U; b < frame2.bit_count(); ++b) {
    WriteXmaPacketBit(&b1_p0, frame2_start_in_b1 + b, frame2.ReadBit(b));
  }
  WriteXmaPacketBits(&b1_p0, frame2_start_in_b1 + frame2.bit_count(), 0x7FFFU, 15U);

  mem.CopyToGuest(in_buf0, b0_p0.data(), b0_p0.size());
  mem.CopyToGuest(in_buf0 + apu::xma_packet_size_bytes, b0_p1.data(), b0_p1.size());
  mem.CopyToGuest(in_buf1, b1_p0.data(), b1_p0.size());
  mem.ZeroGuest(out_buf, 0x4000U);

  apu::XmaDecoder decoder;
  if (!decoder.Initialize(&mem, apu::XmaDecoderConfig{.enable_worker_thread = false})) {
    *err = "Failed to initialize XmaDecoder";
    return false;
  }

  // Case A: Infinite loop (loop_count == 255) straddling input_buffer_0 -> input_buffer_1
  // with loop_end = 32752 (start of straddling frame in buf0) + 128-sample seam trim!
  apu::XmaContextData inf_ctx{};
  inf_ctx.input_buffer_0_ptr = in_buf0;
  inf_ctx.input_buffer_0_packet_count = 2U;
  inf_ctx.input_buffer_0_valid = true;
  inf_ctx.input_buffer_1_ptr = in_buf1;
  inf_ctx.input_buffer_1_packet_count = 1U;
  inf_ctx.input_buffer_1_valid = true;
  inf_ctx.output_buffer_ptr = out_buf;
  inf_ctx.output_buffer_block_count = 31U;
  inf_ctx.output_buffer_valid = true;
  inf_ctx.subframe_decode_count = 4U;  // Decode ~1 frame worth of subframes per tick
  inf_ctx.loop_start = apu::xma_packet_header_bits;
  inf_ctx.loop_end = buf0_straddle_start_bit;
  inf_ctx.loop_count = apu::xma_infinite_loop_count;
  inf_ctx.loop_subframe_start = static_cast<std::uint8_t>(inf_subframe_start);
  inf_ctx.loop_subframe_end = static_cast<std::uint8_t>(inf_subframe_end);
  inf_ctx.sample_rate = 3U;
  inf_ctx.StoreToGuest(mem, ctx_guest);

  if (!decoder.BindContextGuestPtr(0U, ctx_guest) || !decoder.EnableContext(0U)) {
    *err = "Failed to bind/enable XMA context 0";
    return false;
  }

  std::uint32_t inf_loops_taken = 0U;
  std::uint32_t inf_frames_decoded = 0U;
  std::uint32_t inf_subframes_written = 0U;
  for (std::uint32_t tick = 0U; tick < inf_loop_ticks; ++tick) {
    apu::XmaContextData cur = apu::XmaContextData::LoadFromGuest(mem, ctx_guest);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_guest);

    const auto r = decoder.ProcessContext(0U);
    inf_loops_taken += r.loops_taken;
    inf_frames_decoded += r.frames_decoded;
    inf_subframes_written += r.subframes_written;
  }
  const apu::XmaContextData inf_after = apu::XmaContextData::LoadFromGuest(mem, ctx_guest);

  // Case B: Finite loop (loop_count == 2) with loop_end = 40 (inside straddled tail in buf1!)
  // running to completion through Frame 2 EOS, verifying exact decoded & trimmed sample counts!
  const std::uint32_t ctx_guest_fin = ctx_guest + 128U;
  const std::uint32_t out_buf_fin = out_buf + 0x4000U;
  mem.ZeroGuest(out_buf_fin, 0x4000U);

  apu::XmaContextData fin_ctx{};
  fin_ctx.input_buffer_0_ptr = in_buf0;
  fin_ctx.input_buffer_0_packet_count = 2U;
  fin_ctx.input_buffer_0_valid = true;
  fin_ctx.input_buffer_1_ptr = in_buf1;
  fin_ctx.input_buffer_1_packet_count = 1U;
  fin_ctx.input_buffer_1_valid = true;
  fin_ctx.output_buffer_ptr = out_buf_fin;
  fin_ctx.output_buffer_block_count = 31U;
  fin_ctx.output_buffer_valid = true;
  fin_ctx.subframe_decode_count = 15U;
  fin_ctx.loop_start = apu::xma_packet_header_bits;
  fin_ctx.loop_end = 40U;  // Inside Frame 1's straddled 15-bit tail in input_buffer_1!
  fin_ctx.loop_count = static_cast<std::uint8_t>(fin_loop_count);
  fin_ctx.loop_subframe_start = static_cast<std::uint8_t>(fin_subframe_start);
  fin_ctx.loop_subframe_end = static_cast<std::uint8_t>(fin_subframe_end);
  fin_ctx.sample_rate = 3U;
  fin_ctx.StoreToGuest(mem, ctx_guest_fin);

  if (!decoder.BindContextGuestPtr(1U, ctx_guest_fin) || !decoder.EnableContext(1U)) {
    *err = "Failed to bind/enable XMA context 1";
    return false;
  }

  std::uint32_t fin_loops_taken = 0U;
  std::uint32_t fin_frames_decoded = 0U;
  std::uint32_t fin_subframes_written = 0U;
  for (std::uint32_t tick = 0U; tick < 8U; ++tick) {
    apu::XmaContextData cur = apu::XmaContextData::LoadFromGuest(mem, ctx_guest_fin);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_guest_fin);

    const auto r = decoder.ProcessContext(1U);
    fin_loops_taken += r.loops_taken;
    fin_frames_decoded += r.frames_decoded;
    fin_subframes_written += r.subframes_written;
  }
  const apu::XmaContextData fin_after = apu::XmaContextData::LoadFromGuest(mem, ctx_guest_fin);

  const std::uint32_t fin_decoded_samples = fin_subframes_written * apu::xma_samples_per_subframe;
  const std::uint32_t fin_untrimmed_samples = fin_frames_decoded * apu::xma_samples_per_frame;
  const std::uint32_t fin_trimmed_samples = (fin_untrimmed_samples >= fin_decoded_samples)
                                                ? (fin_untrimmed_samples - fin_decoded_samples)
                                                : 0U;

  std::array<std::uint8_t, 31U * 256U> pcm_ring_bytes{};
  mem.CopyFromGuest(pcm_ring_bytes.data(), out_buf_fin, pcm_ring_bytes.size());
  const std::uint32_t fin_pcm_crc32 = ComputeCrc32(pcm_ring_bytes);

  decoder.Shutdown();

  const std::array<std::uint32_t, 12U> results = {
      inf_after.loop_count,   inf_loops_taken,
      inf_frames_decoded,     inf_subframes_written * apu::xma_samples_per_subframe,
      inf_after.error_status, fin_loops_taken,
      fin_after.loop_count,   fin_frames_decoded,
      fin_decoded_samples,    fin_trimmed_samples,
      fin_after.error_status, fin_pcm_crc32,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 8: hw_xenos_tess_patches
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteXenosTessPatches(const toml::table& manifest, bool try_live_metal4,
                                            bool require_live_metal4,
                                            HwGoldenSuiteResult* suite_res,
                                            std::vector<std::uint32_t>* out_words,
                                            std::string* err) {
  std::vector<std::uint32_t> pm4_words;
  std::vector<std::uint32_t> domain_vs_words;
  if (!ParseRequiredU32Array(manifest, "pm4_words", &pm4_words, err) ||
      !ParseRequiredU32Array(manifest, "domain_vs_words", &domain_vs_words, err)) {
    return false;
  }
  if (!VerifyGoldenHelperShadersCompile(err)) {
    return false;
  }

  // 1. VGT_HOS_CNTL mode decode & tessellation factor clamping across DISCRETE/CONTINUOUS/ADAPTIVE
  const auto m_disc = gpu::metal4::DecodeVgtHosTessMode(0U);
  const auto m_cont = gpu::metal4::DecodeVgtHosTessMode(1U);
  const auto m_adap = gpu::metal4::DecodeVgtHosTessMode(2U);
  const auto m_masked = gpu::metal4::DecodeVgtHosTessMode(0xFFFFFC02U);
  const std::uint32_t hos_modes_packed =
      (static_cast<std::uint32_t>(m_disc) << 24U) | (static_cast<std::uint32_t>(m_cont) << 16U) |
      (static_cast<std::uint32_t>(m_adap) << 8U) | static_cast<std::uint32_t>(m_masked);

  const auto d_lo =
      gpu::metal4::ComputeTessFactor(0.25F, gpu::metal4::TessellationMode::kDiscrete, 1.0F, 16.0F);
  const auto d_mid =
      gpu::metal4::ComputeTessFactor(3.95F, gpu::metal4::TessellationMode::kDiscrete, 1.0F, 16.0F);
  const auto d_hi =
      gpu::metal4::ComputeTessFactor(25.0F, gpu::metal4::TessellationMode::kDiscrete, 2.0F, 8.0F);
  const auto d_nan =
      gpu::metal4::ComputeTessFactor(std::numeric_limits<float>::quiet_NaN(),
                                     gpu::metal4::TessellationMode::kDiscrete, 3.0F, 12.0F);
  const std::uint32_t disc_segs_packed = ((d_lo.segments & 0xFFU) << 24U) |
                                         ((d_mid.segments & 0xFFU) << 16U) |
                                         ((d_hi.segments & 0xFFU) << 8U) | (d_nan.segments & 0xFFU);
  const auto disc_mid_f32_bits = std::bit_cast<std::uint32_t>(d_mid.clamped_factor);

  const auto c_1 =
      gpu::metal4::ComputeTessFactor(1.0F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  const auto c_105 = gpu::metal4::ComputeTessFactor(
      1.05F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  const auto c_201 = gpu::metal4::ComputeTessFactor(
      2.01F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  const auto c_55 =
      gpu::metal4::ComputeTessFactor(5.5F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  const std::uint32_t cont_segs_packed = ((c_1.segments & 0xFFU) << 24U) |
                                         ((c_105.segments & 0xFFU) << 16U) |
                                         ((c_201.segments & 0xFFU) << 8U) | (c_55.segments & 0xFFU);

  const auto a_25 =
      gpu::metal4::ComputeTessFactor(2.5F, gpu::metal4::TessellationMode::kAdaptive, 1.0F, 16.0F);
  const auto a_40 =
      gpu::metal4::ComputeTessFactor(4.0F, gpu::metal4::TessellationMode::kAdaptive, 1.0F, 16.0F);
  const auto a_45 =
      gpu::metal4::ComputeTessFactor(4.5F, gpu::metal4::TessellationMode::kAdaptive, 1.0F, 16.0F);
  const auto a_152 =
      gpu::metal4::ComputeTessFactor(15.2F, gpu::metal4::TessellationMode::kAdaptive, 1.0F, 16.0F);
  const std::uint32_t adap_segs_packed = ((a_25.segments & 0xFFU) << 24U) |
                                         ((a_40.segments & 0xFFU) << 16U) |
                                         ((a_45.segments & 0xFFU) << 8U) | (a_152.segments & 0xFFU);

  // 2. C0 continuous symmetry + barycentric / UV domain-coordinate invariance
  std::vector<std::uint32_t> coord_words;
  const auto record_spacing_curve = [&](float factor, gpu::metal4::TessellationMode mode) -> bool {
    const auto tf = gpu::metal4::ComputeTessFactor(factor, mode, 1.0F, 16.0F);
    std::vector<float> vals(tf.segments + 1U, 0.0F);
    for (std::uint32_t i = 0U; i <= tf.segments; ++i) {
      vals[i] = gpu::metal4::EvaluateTessCoord(i, tf.segments, tf.clamped_factor, mode);
      coord_words.push_back(std::bit_cast<std::uint32_t>(vals[i]));
      if (i > 0U && vals[i] < vals[i - 1U]) {
        return false;
      }
    }
    if (std::fabs(vals.front()) > 1e-6F || std::fabs(vals.back() - 1.0F) > 1e-6F) {
      return false;
    }
    for (std::uint32_t i = 0U; i <= tf.segments; ++i) {
      const float mirror_sum = vals[i] + vals[tf.segments - i];
      if (std::fabs(mirror_sum - 1.0F) > 1e-5F) {
        return false;
      }
    }
    return true;
  };
  if (!record_spacing_curve(2.5F, gpu::metal4::TessellationMode::kContinuous) ||
      !record_spacing_curve(4.0F, gpu::metal4::TessellationMode::kContinuous) ||
      !record_spacing_curve(5.5F, gpu::metal4::TessellationMode::kAdaptive) ||
      !record_spacing_curve(5.0F, gpu::metal4::TessellationMode::kDiscrete)) {
    *err = "Tessellation EvaluateTessCoord symmetry or monotonicity invariant failed";
    return false;
  }
  const std::uint32_t coord_curve_crc = ComputeBigEndianWordsCrc32(coord_words);

  std::vector<std::uint32_t> domain_words;
  // Triangle patch N=4 barycentric coordinates: u + v + w == 1.0 for all 15 vertices.
  constexpr std::uint32_t k_tri_n = 4U;
  for (std::uint32_t row = 0U; row <= k_tri_n; ++row) {
    for (std::uint32_t col = 0U; col <= (k_tri_n - row); ++col) {
      const std::uint32_t a_idx = k_tri_n - row - col;
      const float w = gpu::metal4::EvaluateTessCoord(row, k_tri_n, static_cast<float>(k_tri_n),
                                                     gpu::metal4::TessellationMode::kDiscrete);
      const float v = gpu::metal4::EvaluateTessCoord(col, k_tri_n, static_cast<float>(k_tri_n),
                                                     gpu::metal4::TessellationMode::kDiscrete);
      const float u = gpu::metal4::EvaluateTessCoord(a_idx, k_tri_n, static_cast<float>(k_tri_n),
                                                     gpu::metal4::TessellationMode::kDiscrete);
      if (std::fabs((u + v + w) - 1.0F) > 1e-6F) {
        *err = "Triangle patch barycentric partition-of-unity failed";
        return false;
      }
      domain_words.push_back(std::bit_cast<std::uint32_t>(u));
      domain_words.push_back(std::bit_cast<std::uint32_t>(v));
      domain_words.push_back(std::bit_cast<std::uint32_t>(w));
    }
  }
  // Quad patch continuous T=3.5 -> 4x4 grid (25 vertices) UV symmetry check.
  const auto quad_tf =
      gpu::metal4::ComputeTessFactor(3.5F, gpu::metal4::TessellationMode::kContinuous, 1.0F, 16.0F);
  for (std::uint32_t iy = 0U; iy <= quad_tf.segments; ++iy) {
    const float v = gpu::metal4::EvaluateTessCoord(iy, quad_tf.segments, quad_tf.clamped_factor,
                                                   gpu::metal4::TessellationMode::kContinuous);
    for (std::uint32_t ix = 0U; ix <= quad_tf.segments; ++ix) {
      const float u = gpu::metal4::EvaluateTessCoord(ix, quad_tf.segments, quad_tf.clamped_factor,
                                                     gpu::metal4::TessellationMode::kContinuous);
      domain_words.push_back(std::bit_cast<std::uint32_t>(u));
      domain_words.push_back(std::bit_cast<std::uint32_t>(v));
    }
  }
  const std::uint32_t domain_invariance_crc = ComputeBigEndianWordsCrc32(domain_words);

  // 3. Exact topology vertex / primitive / mesh-threadgroup counts across tri, quad, and line
  const auto tri4 = gpu::metal4::ComputeTessTopologyCounts(gpu::PrimitiveType::kTrianglePatch,
                                                           gpu::metal4::TessellationMode::kDiscrete,
                                                           {4.0F, 4.0F, 4.0F, 4.0F}, {4.0F, 4.0F});
  const auto tri16 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kTrianglePatch, gpu::metal4::TessellationMode::kDiscrete,
      {16.0F, 16.0F, 16.0F, 16.0F}, {16.0F, 16.0F});
  const auto quad8 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kQuadPatch, gpu::metal4::TessellationMode::kDiscrete,
      {8.0F, 8.0F, 8.0F, 8.0F}, {8.0F, 8.0F});
  const auto quad16 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kQuadPatch, gpu::metal4::TessellationMode::kDiscrete,
      {16.0F, 16.0F, 16.0F, 16.0F}, {16.0F, 16.0F});
  const auto line6 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kLinePatch, gpu::metal4::TessellationMode::kDiscrete,
      {6.0F, 1.0F, 1.0F, 1.0F}, {1.0F, 1.0F});
  const auto line55 = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kLinePatch, gpu::metal4::TessellationMode::kContinuous,
      {5.5F, 1.0F, 1.0F, 1.0F}, {1.0F, 1.0F});
  const auto atri_ring = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kTrianglePatch, gpu::metal4::TessellationMode::kAdaptive,
      {2.0F, 4.0F, 6.0F, 1.0F}, {4.0F, 4.0F});
  const auto aquad = gpu::metal4::ComputeTessTopologyCounts(
      gpu::PrimitiveType::kQuadPatch, gpu::metal4::TessellationMode::kAdaptive,
      {2.0F, 4.0F, 6.0F, 8.0F}, {4.0F, 4.0F});

  // 4. MTL4MeshRenderPipelineDescriptor domain/mesh MSL 4.1 invariance (zero legacy drawPatches)
  gpu::ucode::EmitOptions dom_opts{};
  dom_opts.tessellation_domain_mode = true;
  const auto dom_vs =
      gpu::ucode::CompileUcodeToMsl4(domain_vs_words, gpu::ucode::ShaderType::kVertex, dom_opts);

  gpu::ucode::EmitOptions mesh_opts{};
  mesh_opts.emit_mesh_callable_vs = true;
  const auto mesh_vs =
      gpu::ucode::CompileUcodeToMsl4(domain_vs_words, gpu::ucode::ShaderType::kVertex, mesh_opts);
  if (!dom_vs.ok || !mesh_vs.ok) {
    *err = "CompileUcodeToMsl4 failed on Suite 8 domain/mesh VS";
    return false;
  }

  const bool supports_all_patches =
      gpu::metal4::SupportsPrimitiveType(gpu::PrimitiveType::kTrianglePatch) &&
      gpu::metal4::SupportsPrimitiveType(gpu::PrimitiveType::kQuadPatch) &&
      gpu::metal4::SupportsPrimitiveType(gpu::PrimitiveType::kLinePatch) &&
      gpu::IsPatchPrimitiveType(gpu::PrimitiveType::kTrianglePatch) &&
      gpu::IsPatchPrimitiveType(gpu::PrimitiveType::kQuadPatch) &&
      gpu::IsPatchPrimitiveType(gpu::PrimitiveType::kLinePatch);
  const bool dom_sig_ok = dom_vs.is_tessellation_domain &&
                          dom_vs.msl_source.find("xenos_domain_eval(") != std::string::npos &&
                          dom_vs.msl_source.find("[[patch(") == std::string::npos &&
                          dom_vs.msl_source.find("drawPatches") == std::string::npos;
  const bool mesh_sig_ok =
      mesh_vs.is_mesh_callable_vs &&
      mesh_vs.msl_source.find("[[mesh]] void xenos_vs_mesh_main(") != std::string::npos &&
      mesh_vs.msl_source.find("[[patch(") == std::string::npos;
  const std::uint32_t mesh_msl4_flags =
      (supports_all_patches ? 1U : 0U) | (dom_sig_ok ? 2U : 0U) | (mesh_sig_ok ? 4U : 0U);

  // 5. Execute PM4 VGT_HOS_* + triangle/quad/line patch draws through CommandProcessor
  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for Suite 8 CommandProcessor";
    return false;
  }
  const std::uint32_t ib_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  if (ib_guest == 0U) {
    *err = "Failed to allocate guest PM4 indirect buffer for Suite 8";
    return false;
  }
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    mem.Write<std::uint32_t>(ib_guest + static_cast<std::uint32_t>(i * 4U), pm4_words[i]);
  }
  GoldenMockCommandBackend mock_backend;
  gpu::CommandProcessor cp(&mem, &mock_backend);
  if (!cp.ExecuteIndirectBuffer(memory::Memory::PhysicalMirrorToPhysical(ib_guest),
                                static_cast<std::uint32_t>(pm4_words.size()))) {
    *err = "CommandProcessor::ExecuteIndirectBuffer failed on Suite 8 PM4 stream";
    return false;
  }
  if (mock_backend.draws.size() != 3U) {
    *err = "Expected 3 patch draws (tri, quad, line) from Suite 8 PM4 stream";
    return false;
  }
  const std::uint32_t pm4_draws_packed =
      (static_cast<std::uint32_t>(mock_backend.draws.size()) << 24U) |
      (static_cast<std::uint32_t>(mock_backend.draws[0].primitive_type) << 16U) |
      (static_cast<std::uint32_t>(mock_backend.draws[1].primitive_type) << 8U) |
      static_cast<std::uint32_t>(mock_backend.draws[2].primitive_type);
  const std::uint32_t final_hos_cntl = cp.register_file().Read(gpu::Register::kVgtHosCntl);
  const std::uint32_t final_hos_max = cp.register_file().Read(gpu::Register::kVgtHosMaxTessLevel);
  const std::uint32_t final_hos_min = cp.register_file().Read(gpu::Register::kVgtHosMinTessLevel);
  const std::uint32_t final_hos_reuse = cp.register_file().Read(gpu::Register::kVgtHosReuseDepth);

  // 6. Real PM4 -> Metal4GraphicsSystem live Mesh-shader tessellation verification (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 8: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x80000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 8: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t ps_phys = base_phys + 0x00000U;
    const std::uint32_t vb_tri_phys = base_phys + 0x01000U;
    const std::uint32_t vb_quad_phys = base_phys + 0x02000U;
    const std::uint32_t vb_line_phys = base_phys + 0x03000U;
    const std::uint32_t ib_tri_phys = base_phys + 0x04000U;
    const std::uint32_t ib_quad_phys = base_phys + 0x06000U;
    const std::uint32_t ib_line_phys = base_phys + 0x08000U;
    const std::uint32_t fb_tri_phys = base_phys + 0x10000U;
    const std::uint32_t fb_quad_phys = base_phys + 0x20000U;
    const std::uint32_t fb_line_phys = base_phys + 0x30000U;

    const auto ps = BuildGoldenPassThroughPsUcode();
    WriteBeWordsToPhysical(mem, ps_phys, ps);

    // 32-byte control points: pos(float4) + color(float4).
    const std::array<float, 24U> tri_cps = {
        -1.0F, 1.0F, 0.5F, 1.0F, 1.0F, 0.0F,  0.0F, 1.0F, -1.0F, -1.0F, 0.5F, 1.0F,
        1.0F,  0.0F, 0.0F, 1.0F, 1.0F, -1.0F, 0.5F, 1.0F, 1.0F,  0.0F,  0.0F, 1.0F,
    };
    const std::array<float, 32U> quad_cps = {
        -1.0F, -1.0F, 0.5F,  1.0F, 0.0F, 1.0F, 0.0F, 1.0F, 1.0F, -1.0F, 0.5F,
        1.0F,  0.0F,  1.0F,  0.0F, 1.0F, 1.0F, 1.0F, 0.5F, 1.0F, 0.0F,  1.0F,
        0.0F,  1.0F,  -1.0F, 1.0F, 0.5F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F,
    };
    const std::array<float, 16U> line_cps = {
        -1.0F, 0.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F,
        1.0F,  0.0F, 0.5F, 1.0F, 0.0F, 0.0F, 1.0F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_tri_phys, tri_cps);
    WriteBeFloatsToPhysical(mem, vb_quad_phys, quad_cps);
    WriteBeFloatsToPhysical(mem, vb_line_phys, line_cps);
    std::memset(mem.TranslatePhysical(fb_tri_phys), 0, k_w * k_h * 4U);
    std::memset(mem.TranslatePhysical(fb_quad_phys), 0, k_w * k_h * 4U);
    std::memset(mem.TranslatePhysical(fb_line_phys), 0, k_w * k_h * 4U);

    // Pass A: Discrete Triangle Patch (N=4) via MTL4MeshRenderPipelineDescriptor + guest PS
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_phys, static_cast<std::uint32_t>(ps.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteReg(gpu::Register::kPaSuScModeCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
    pm4.WriteReg(gpu::Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(4.0F));
    pm4.WriteReg(gpu::Register::kVgtHosReuseDepth, 16U);
    pm4.WriteVertexFetchConst(0U, vb_tri_phys, static_cast<std::uint32_t>(tri_cps.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kTrianglePatch, 3U);
    pm4.EmitResolveToGuest(fb_tri_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_tri_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_tri;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_tri_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_tri)) {
      gpu.Shutdown();
      *err = "Suite 8: live Metal 4 PM4 discrete kTrianglePatch mesh draw/resolve failed";
      return false;
    }
    const auto p_tri_in = SampleRgba8Golden(rgba_tri, k_w, 12U, 52U);
    const auto p_tri_out = SampleRgba8Golden(rgba_tri, k_w, 52U, 12U);
    if (!PixelNearRgba(p_tri_in, 255U, 0U, 0U, 255U, 8) || p_tri_out[0] > 8U || p_tri_out[1] > 8U ||
        p_tri_out[2] > 8U) {
      gpu.Shutdown();
      *err = "Suite 8: live Metal 4 PM4 kTrianglePatch pixel coverage mismatch";
      return false;
    }

    // Pass B: Continuous Quad Patch (T=5.5 -> fractional-even 6x6, 100% watertight!)
    pm4.Clear();
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteReg(gpu::Register::kPaSuScModeCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosCntl, 1U);
    pm4.WriteReg(gpu::Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(1.0F));
    pm4.WriteReg(gpu::Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(5.5F));
    pm4.WriteReg(gpu::Register::kVgtHosReuseDepth, 16U);
    pm4.WriteVertexFetchConst(0U, vb_quad_phys, static_cast<std::uint32_t>(quad_cps.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kQuadPatch, 4U);
    pm4.EmitResolveToGuest(fb_quad_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_quad_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_quad;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_quad_phys) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_quad)) {
      gpu.Shutdown();
      *err = "Suite 8: live Metal 4 PM4 continuous kQuadPatch mesh draw/resolve failed";
      return false;
    }
    for (std::uint32_t y = 0U; y < k_h; ++y) {
      for (std::uint32_t x = 0U; x < k_w; ++x) {
        const auto px = SampleRgba8Golden(rgba_quad, k_w, x, y);
        if (!PixelNearRgba(px, 0U, 255U, 0U, 255U, 8)) {
          gpu.Shutdown();
          *err = "Suite 8: live Metal 4 PM4 continuous kQuadPatch crack/coverage mismatch";
          return false;
        }
      }
    }
    // Verify bit-exact resolved guest RAM matches CPU mathematical reference (all 0xFF00FF00).
    const auto* quad_raw =
        reinterpret_cast<const std::uint32_t*>(mem.TranslatePhysical(fb_quad_phys));
    for (std::size_t i = 0U; i < static_cast<std::size_t>(k_w) * k_h; ++i) {
      if (quad_raw[i] != 0xFF00FF00U) {
        gpu.Shutdown();
        *err = "Suite 8: live Metal 4 PM4 kQuadPatch resolved guest RAM word mismatch";
        return false;
      }
    }

    // Pass C: Adaptive Line Patch (min=2.0, max=8.0) along horizontal center y=0
    pm4.Clear();
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteReg(gpu::Register::kPaSuScModeCntl, 0U);
    pm4.WriteReg(gpu::Register::kVgtHosCntl, 2U);
    pm4.WriteReg(gpu::Register::kVgtHosMinTessLevel, std::bit_cast<std::uint32_t>(2.0F));
    pm4.WriteReg(gpu::Register::kVgtHosMaxTessLevel, std::bit_cast<std::uint32_t>(8.0F));
    pm4.WriteReg(gpu::Register::kVgtHosReuseDepth, 16U);
    pm4.WriteVertexFetchConst(0U, vb_line_phys, static_cast<std::uint32_t>(line_cps.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kLinePatch, 2U);
    pm4.EmitResolveToGuest(fb_line_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_line_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_line;
    const bool line_submit_ok = pm4.Submit(mem, *gpu.command_processor(), ib_line_phys);
    const bool line_read_ok = line_submit_ok && gpu.ReadbackLastFrameRGBA8(&rgba_line);
    const auto stats = gpu.Stats();
    gpu.Shutdown();

    if (!line_submit_ok || !line_read_ok || stats.tess_draws < 3U || stats.mesh_shader_draws < 3U ||
        stats.resolves_executed < 3U) {
      *err = "Suite 8: live Metal 4 PM4 adaptive kLinePatch mesh draw/resolve failed";
      return false;
    }
    std::uint32_t lit_line_cols = 0U;
    for (std::uint32_t x = 4U; x < k_w - 4U; ++x) {
      bool col_lit = false;
      for (std::uint32_t y = 30U; y <= 34U; ++y) {
        const auto px = SampleRgba8Golden(rgba_line, k_w, x, y);
        if (px[2] >= 240U && px[0] <= 8U && px[1] <= 8U) {
          col_lit = true;
          break;
        }
      }
      if (col_lit) {
        ++lit_line_cols;
      }
    }
    const auto p_line_top = SampleRgba8Golden(rgba_line, k_w, 32U, 8U);
    const auto p_line_bot = SampleRgba8Golden(rgba_line, k_w, 32U, 56U);
    if (lit_line_cols < 50U || p_line_top[2] > 8U || p_line_bot[2] > 8U) {
      *err = "Suite 8: live Metal 4 PM4 adaptive kLinePatch rasterized line coverage mismatch";
      return false;
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_tri_phys), k_w * k_h * 4U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(
                                       mem.TranslatePhysical(fb_quad_phys), k_w * k_h * 4U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(
                                       mem.TranslatePhysical(fb_line_phys), k_w * k_h * 4U));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 20U> results = {
      hos_modes_packed,
      disc_segs_packed,
      disc_mid_f32_bits,
      cont_segs_packed,
      adap_segs_packed,
      coord_curve_crc,
      domain_invariance_crc,
      (tri4.vertex_count << 16U) | (tri4.primitive_count << 8U) | tri4.mesh_threadgroups,
      (tri16.vertex_count << 16U) | (tri16.primitive_count << 4U) | tri16.mesh_threadgroups,
      (quad8.vertex_count << 16U) | (quad8.primitive_count << 4U) | quad8.mesh_threadgroups,
      (quad16.vertex_count << 16U) | (quad16.primitive_count << 4U) | quad16.mesh_threadgroups,
      (line6.vertex_count << 24U) | (line6.primitive_count << 16U) | (line55.vertex_count << 8U) |
          line55.primitive_count,
      (atri_ring.vertex_count << 16U) | (atri_ring.primitive_count << 8U) |
          atri_ring.mesh_threadgroups,
      (aquad.vertex_count << 16U) | (aquad.primitive_count << 8U) | aquad.mesh_threadgroups,
      mesh_msl4_flags,
      pm4_draws_packed,
      final_hos_cntl,
      final_hos_max,
      final_hos_min,
      final_hos_reuse,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 9: hw_xenos_cube_array_resolve
// ----------------------------------------------------------------------------
[[nodiscard]] bool RunSuiteXenosCubeArrayResolve(const toml::table& manifest, bool try_live_metal4,
                                                 bool require_live_metal4,
                                                 HwGoldenSuiteResult* suite_res,
                                                 std::vector<std::uint32_t>* out_words,
                                                 std::string* err) {
  std::vector<std::uint32_t> pm4_words;
  std::vector<std::uint32_t> ps_cube_lod_words;
  if (!ParseRequiredU32Array(manifest, "pm4_words", &pm4_words, err) ||
      !ParseRequiredU32Array(manifest, "ps_cube_lod_words", &ps_cube_lod_words, err)) {
    return false;
  }
  if (!VerifyGoldenHelperShadersCompile(err)) {
    return false;
  }

  // 1. All 6 cubemap faces (+X/-X/+Y/-Y/+Z/-Z): xenos_cube <-> xenos_cube_face_uv_to_dir
  const std::array<std::array<float, 3U>, 6U> offcenter_dirs = {{
      {4.0F, -1.5F, 2.5F},    // Face 0 (+X)
      {-4.0F, 1.5F, -2.5F},   // Face 1 (-X)
      {-1.0F, 4.0F, 2.0F},    // Face 2 (+Y)
      {1.0F, -4.0F, -2.0F},   // Face 3 (-Y)
      {2.0F, 1.0F, 4.0F},     // Face 4 (+Z)
      {-2.0F, -1.0F, -4.0F},  // Face 5 (-Z)
  }};
  std::uint32_t face_ids_packed = 0U;
  std::uint32_t exact_rt_mask = 0U;
  std::array<std::uint32_t, 18U> recon_dir_words{};
  for (std::uint32_t f = 0U; f < 6U; ++f) {
    const float x = offcenter_dirs[f][0];
    const float y = offcenter_dirs[f][1];
    const float z = offcenter_dirs[f][2];
    const auto cube_out = EvalXenosCubeRef({z, z, x, y}, {y, x, z, z});
    const auto face_id = static_cast<std::uint32_t>(std::lround(cube_out[3]));
    face_ids_packed |= ((face_id & 0xFU) << (f * 4U));

    const float inv_2ma = 1.0F / std::fabs(cube_out[2]);
    const float s_biased = (cube_out[1] * inv_2ma) + 1.5F;
    const float t_biased = (cube_out[0] * inv_2ma) + 1.5F;
    const auto recon = EvalXenosCubeFaceUvToDirRef(s_biased, t_biased, cube_out[3]);

    const float ma = std::max({std::fabs(x), std::fabs(y), std::fabs(z)});
    if (std::fabs(recon[0] - (x / ma)) <= 1e-6F && std::fabs(recon[1] - (y / ma)) <= 1e-6F &&
        std::fabs(recon[2] - (z / ma)) <= 1e-6F && face_id == f) {
      exact_rt_mask |= (1U << f);
    }
    recon_dir_words[f * 3U + 0U] = std::bit_cast<std::uint32_t>(recon[0]);
    recon_dir_words[f * 3U + 1U] = std::bit_cast<std::uint32_t>(recon[1]);
    recon_dir_words[f * 3U + 2U] = std::bit_cast<std::uint32_t>(recon[2]);
  }
  const std::uint32_t cube_ids_and_mask = (face_ids_packed << 8U) | exact_rt_mask;
  const std::uint32_t cube_dirs_crc = ComputeBigEndianWordsCrc32(recon_dir_words);

  // 2. SQ_TEX Cube & 2D-Array fetch descriptors, mip packing, and 64x64 2D tiling bijectivity
  gpu::TextureFetchConstant cube_tfc{};
  cube_tfc.words[0] = 2U | (1U << 31U);  // type=2, tiled=1
  cube_tfc.words[1] = static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | 0x02000000U;
  cube_tfc.words[2] = (63U & 0x1FFFU) | ((63U & 0x1FFFU) << 13U);
  cube_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
  cube_tfc.words[4] = (6U << 6U);  // mip_max_level = 6 (7 mips: 64..1)
  cube_tfc.words[5] =
      (static_cast<std::uint32_t>(gpu::TextureDimension::kCube) << 9U) | (1U << 11U);

  const gpu::TextureMipLayout cube_layout = gpu::CalculateTextureMipLayout(gpu::TextureLayoutDesc{
      .format = gpu::TextureFormat::k_8_8_8_8,
      .dimension = gpu::TextureDimension::kCube,
      .width = 64U,
      .height = 64U,
      .depth = 6U,
      .mip_levels = 7U,
      .tiled = true,
      .packed_mips = true,
  });
  const std::uint32_t cube_dim_and_base =
      (static_cast<std::uint32_t>(cube_tfc.dimension()) << 24U) |
      (cube_layout.base_level_bytes & 0xFFFFFFU);
  const std::uint32_t cube_mip_summary = (cube_layout.mip_count << 16U) |
                                         (cube_layout.packed_mip_level << 8U) |
                                         (cube_layout.levels[2].packed_offset.x_blocks & 0xFFU);

  std::vector<std::uint32_t> packed_mip_words;
  for (std::uint32_t lv = cube_layout.packed_mip_level; lv < cube_layout.mip_count; ++lv) {
    const auto off = cube_layout.levels[lv].packed_offset;
    packed_mip_words.push_back((off.x_blocks << 16U) | (off.y_blocks << 8U) | off.z_slices);
  }
  std::bitset<4096U> seen_tiled_blocks{};
  for (std::uint32_t y = 0U; y < 64U; ++y) {
    for (std::uint32_t x = 0U; x < 64U; ++x) {
      const std::uint32_t blk = gpu::TiledBlockIndex2D(x, y, 64U, 4U);
      if (blk < 4096U) {
        seen_tiled_blocks.set(blk);
      }
    }
  }
  packed_mip_words.push_back(static_cast<std::uint32_t>(seen_tiled_blocks.count()));
  const std::uint32_t packed_mips_and_tiling_crc = ComputeBigEndianWordsCrc32(packed_mip_words);

  gpu::TextureFetchConstant arr_tfc{};
  arr_tfc.words[0] = 2U | (1U << 31U);
  arr_tfc.words[1] =
      static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (1U << 10U) | 0x02100000U;
  arr_tfc.words[2] = (63U & 0x1FFFU) | ((63U & 0x1FFFU) << 13U) | ((3U & 0x3FU) << 26U);  // depth=4
  arr_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
  arr_tfc.words[4] = 0U;
  arr_tfc.words[5] = static_cast<std::uint32_t>(gpu::TextureDimension::k2D) << 9U;

  const gpu::TextureMipLayout arr_layout = gpu::CalculateTextureMipLayout(gpu::TextureLayoutDesc{
      .format = gpu::TextureFormat::k_8_8_8_8,
      .dimension = gpu::TextureDimension::k2D,
      .width = 64U,
      .height = 64U,
      .depth = 4U,
      .mip_levels = 1U,
      .tiled = true,
      .packed_mips = false,
  });
  const std::uint32_t arr_tfc_dims = ((arr_tfc.stacked() ? 1U : 0U) << 28U) |
                                     (arr_tfc.depth_stack() << 20U) |
                                     (arr_tfc.width_stack() << 10U) | arr_tfc.height_stack();
  const std::uint32_t arr_layout_kib = ((arr_layout.base_level_bytes / 1024U) << 16U) |
                                       (arr_layout.levels[0].slice_pitch_bytes / 1024U);

  // 3. Execute PM4 stream: 6 cubemap face resolves (64x64) + 4 2D-array slice resolves (48x48)
  memory::Memory mem;
  if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
    *err = "Failed to initialize Memory for Suite 9 CommandProcessor";
    return false;
  }
  const std::uint32_t ib_guest =
      mem.AllocatePhysical(0x10000U, 4096U, memory::PageAccess::kReadWrite);
  if (ib_guest == 0U) {
    *err = "Failed to allocate guest PM4 indirect buffer for Suite 9";
    return false;
  }
  for (std::size_t i = 0U; i < pm4_words.size(); ++i) {
    mem.Write<std::uint32_t>(ib_guest + static_cast<std::uint32_t>(i * 4U), pm4_words[i]);
  }
  GoldenMockCommandBackend mock_backend;
  gpu::CommandProcessor cp(&mem, &mock_backend);
  if (!cp.ExecuteIndirectBuffer(memory::Memory::PhysicalMirrorToPhysical(ib_guest),
                                static_cast<std::uint32_t>(pm4_words.size()))) {
    *err = "CommandProcessor::ExecuteIndirectBuffer failed on Suite 9 PM4 stream";
    return false;
  }
  if (mock_backend.resolves.size() != 10U) {
    *err = "Expected 10 resolves (6 cube faces + 4 array slices) from Suite 9 PM4 stream";
    return false;
  }

  std::array<std::uint32_t, 6U> cube_face_bases{};
  for (std::uint32_t f = 0U; f < 6U; ++f) {
    const auto creq =
        gpu::metal4::EdramManager::BuildColorResolveRequest(mock_backend.resolves[f], 64U, 64U);
    cube_face_bases[f] = creq.dest_base_bytes;
  }
  const auto face3_dreq =
      gpu::metal4::EdramManager::BuildDepthResolveRequest(mock_backend.resolves[3], 64U, 64U);

  gpu::ResolveInfo non_array_info = mock_backend.resolves[3];
  non_array_info.copy_dest_info.set_copy_dest_array(false);
  const auto non_array_creq =
      gpu::metal4::EdramManager::BuildColorResolveRequest(non_array_info, 64U, 64U);

  std::array<std::uint32_t, 4U> arr_slice_bases{};
  for (std::uint32_t s = 0U; s < 4U; ++s) {
    const auto creq = gpu::metal4::EdramManager::BuildColorResolveRequest(
        mock_backend.resolves[6U + s], 48U, 48U);
    arr_slice_bases[s] = creq.dest_base_bytes;
  }

  const std::uint32_t cube_resolve_summary =
      (6U << 24U) | ((cube_face_bases[1] - cube_face_bases[0]) & 0xFFFFFFU);
  const std::uint32_t cube_f0_f5_delta = cube_face_bases[5] - cube_face_bases[0];
  const std::uint32_t non_array_delta = non_array_creq.dest_base_bytes - 0x02000000U;
  const std::uint32_t arr_48x48_stride = arr_slice_bases[1] - arr_slice_bases[0];
  const std::uint32_t arr_bases_crc = ComputeBigEndianWordsCrc32(arr_slice_bases);

  // 4. SQ_TEX_4 mip_min_level [5:2], mip_max_level [9:6], S5.5 lod_bias [21:12] + MSL 4.1 emission
  gpu::TextureFetchConstant tfc_lod_pos{};
  // mip_min=2 (2<<2), mip_max=5 (5<<6), lod_bias_raw=+48 (+1.5f) at [21:12]
  tfc_lod_pos.words[4] = (2U << 2U) | (5U << 6U) | ((48U & 0x3FFU) << 12U);

  gpu::TextureFetchConstant tfc_lod_neg{};
  // mip_min=6, mip_max=2 (inverted -> effective max clamps to 6!), lod_bias_raw=-32 (-1.0f)
  tfc_lod_neg.words[4] =
      (6U << 2U) | (2U << 6U) | ((static_cast<std::uint32_t>(-32) & 0x3FFU) << 12U);

  gpu::TextureFetchConstant tfc_lod_min_ext{};
  tfc_lod_min_ext.words[4] = (static_cast<std::uint32_t>(-512) & 0x3FFU) << 12U;  // -16.0f
  gpu::TextureFetchConstant tfc_lod_max_ext{};
  tfc_lod_max_ext.words[4] = (511U & 0x3FFU) << 12U;  // +15.96875f

  const std::uint32_t mip_normal_packed =
      (tfc_lod_pos.mip_min_level() << 16U) | tfc_lod_pos.mip_max_level();
  const std::uint32_t mip_inverted_clamped =
      (tfc_lod_neg.mip_min_level() << 16U) |
      std::max(tfc_lod_neg.mip_min_level(), tfc_lod_neg.mip_max_level());
  const auto lod_pos_bits = std::bit_cast<std::uint32_t>(tfc_lod_pos.lod_bias());
  const auto lod_neg_bits = std::bit_cast<std::uint32_t>(tfc_lod_neg.lod_bias());
  const std::array<std::uint32_t, 2U> lod_extreme_bits = {
      std::bit_cast<std::uint32_t>(tfc_lod_min_ext.lod_bias()),
      std::bit_cast<std::uint32_t>(tfc_lod_max_ext.lod_bias()),
  };
  const std::uint32_t lod_extremes_crc = ComputeBigEndianWordsCrc32(lod_extreme_bits);

  const std::uint32_t packed_meta_neg =
      gpu::ucode::PackTextureFetchMetaWord(0x688U, tfc_lod_neg.lod_bias_raw(), 2U, 2U, 2U, false);
  const std::int32_t signed_bias_raw = base::SignExtend<10U>((packed_meta_neg >> 12U) & 0x3FFU);
  if (signed_bias_raw != -32) {
    *err = "PackTextureFetchMetaWord S5.5 lod_bias round-trip mismatch";
    return false;
  }

  const auto compiled_ps =
      gpu::ucode::CompileUcodeToMsl4(ps_cube_lod_words, gpu::ucode::ShaderType::kPixel);
  if (!compiled_ps.ok) {
    *err = "CompileUcodeToMsl4 failed on Suite 9 cube+lod PS: " + compiled_ps.error;
    return false;
  }
  const bool has_cube_fn =
      compiled_ps.msl_source.find("xenos_cube(") != std::string::npos &&
      compiled_ps.msl_source.find("xenos_cube_face_uv_to_dir(") != std::string::npos;
  const bool has_tex_types =
      compiled_ps.msl_source.find("texturecube<float, access::sample>") != std::string::npos &&
      compiled_ps.msl_source.find("texture2d<float, access::sample>") != std::string::npos;
  const bool has_cube_lod_bias =
      compiled_ps.msl_source.find("bias(1.0f + xenos_sampler_lod_bias(fetch_consts, 1u))") !=
      std::string::npos;
  const bool has_2d_lod_bias =
      compiled_ps.msl_source.find("bias(xenos_sampler_lod_bias(fetch_consts, 2u))") !=
      std::string::npos;
  const std::uint32_t msl_cube_lod_flags = (has_cube_fn ? 1U : 0U) | (has_tex_types ? 2U : 0U) |
                                           (has_cube_lod_bias ? 4U : 0U) |
                                           (has_2d_lod_bias ? 8U : 0U);

  // 5. Real PM4 -> Metal4GraphicsSystem live 6-face cubemap + 2D-array + mip clamp (--gpu=metal4)
  const LiveMetal4ProbeStatus probe =
      ProbeLiveMetal4ForGolden(try_live_metal4, require_live_metal4, suite_res, err);
  if (probe == LiveMetal4ProbeStatus::kUnavailableRequiredFail) {
    return false;
  }
  if (probe == LiveMetal4ProbeStatus::kReady) {
    constexpr std::uint32_t k_w = 64U;
    constexpr std::uint32_t k_h = 64U;
    constexpr std::uint32_t k_slice_bytes = k_w * k_h * 4U;  // 16,384 B
    gpu::metal4::Metal4GraphicsSystem gpu(MakeLiveGoldenMetal4Config(k_w, k_h));
    if (!gpu.Initialize(&mem)) {
      *err = "Suite 9: Metal4GraphicsSystem::Initialize failed";
      return false;
    }
    const std::uint32_t scratch_va =
        mem.AllocatePhysical(0x100000U, 4096U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      gpu.Shutdown();
      *err = "Suite 9: failed to allocate live Metal 4 guest buffers";
      return false;
    }
    const std::uint32_t base_phys = memory::Memory::PhysicalMirrorToPhysical(scratch_va);
    const std::uint32_t vs_phys = base_phys + 0x00000U;
    const std::uint32_t ps_pass_phys = base_phys + 0x01000U;
    const std::uint32_t ps_cube_phys = base_phys + 0x02000U;
    const std::uint32_t ps_2d_phys = base_phys + 0x03000U;
    const std::uint32_t vb_pool_phys = base_phys + 0x04000U;
    const std::uint32_t ib_pool_phys = base_phys + 0x08000U;
    const std::uint32_t cube_phys = base_phys + 0x20000U;  // 6 * 16 KiB = 96 KiB
    const std::uint32_t arr_phys = base_phys + 0x40000U;   // 4 * 16 KiB = 64 KiB
    const std::uint32_t mip_phys = base_phys + 0x60000U;   // 32x32 base + mip chain
    const std::uint32_t fb_cube_sample_phys = base_phys + 0x80000U;
    const std::uint32_t fb_mip_phys = base_phys + 0x90000U;

    const auto vs = BuildGoldenPosColorVsUcode(0U);
    const auto ps_pass = BuildGoldenPassThroughPsUcode();
    const auto ps_cube = BuildGoldenCubeSamplePsUcode(1U);
    const auto ps_2d = BuildGoldenTex2DSamplePsUcode(1U);
    WriteBeWordsToPhysical(mem, vs_phys, vs);
    WriteBeWordsToPhysical(mem, ps_pass_phys, ps_pass);
    WriteBeWordsToPhysical(mem, ps_cube_phys, ps_cube);
    WriteBeWordsToPhysical(mem, ps_2d_phys, ps_2d);
    std::memset(mem.TranslatePhysical(cube_phys), 0, k_slice_bytes * 6U);
    std::memset(mem.TranslatePhysical(arr_phys), 0, k_slice_bytes * 4U);
    std::memset(mem.TranslatePhysical(fb_cube_sample_phys), 0, k_slice_bytes);
    std::memset(mem.TranslatePhysical(fb_mip_phys), 0, k_slice_bytes);

    // 6 distinct bit-exact primary/secondary RGBA8 colors (copy_dest_swap=false -> LE 0xAABBGGRR).
    const std::array<std::array<float, 4U>, 6U> face_rgb_f = {{
        {1.0F, 0.0F, 0.0F, 1.0F},  // Face 0 (+X): Red     0xFF0000FF
        {0.0F, 1.0F, 0.0F, 1.0F},  // Face 1 (-X): Green   0xFF00FF00
        {0.0F, 0.0F, 1.0F, 1.0F},  // Face 2 (+Y): Blue    0xFFFF0000
        {1.0F, 1.0F, 0.0F, 1.0F},  // Face 3 (-Y): Yellow  0xFF00FFFF
        {1.0F, 0.0F, 1.0F, 1.0F},  // Face 4 (+Z): Magenta 0xFFFF00FF
        {0.0F, 1.0F, 1.0F, 1.0F},  // Face 5 (-Z): Cyan    0xFFFFFF00
    }};
    const std::array<std::uint32_t, 6U> expected_face_u32 = {
        0xFF0000FFU, 0xFF00FF00U, 0xFFFF0000U, 0xFF00FFFFU, 0xFFFF00FFU, 0xFFFFFF00U,
    };

    // 5A: Dynamic 6-face cubemap resolve via PM4 (copy_dest_array=true, copy_dest_slice=0..5)
    GoldenPm4StreamBuilder pm4;
    pm4.ImLoad(gpu::ShaderType::kVertex, vs_phys, static_cast<std::uint32_t>(vs.size()));
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_pass_phys, static_cast<std::uint32_t>(ps_pass.size()));
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      const std::uint32_t vb_f = vb_pool_phys + (f * 256U);
      const auto& c = face_rgb_f[f];
      const std::array<float, 24U> tri = {
          -1.0F, 1.0F, 0.5F, 1.0F, c[0],  c[1],  c[2], c[3], 3.0F, 1.0F, 0.5F, 1.0F,
          c[0],  c[1], c[2], c[3], -1.0F, -3.0F, 0.5F, 1.0F, c[0], c[1], c[2], c[3],
      };
      WriteBeFloatsToPhysical(mem, vb_f, tri);
      pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                                 gpu::MsaaSamples::k1X, 0U, 512U,
                                 gpu::DepthRenderTargetFormat::kD24S8);
      pm4.WriteVertexFetchConst(0U, vb_f, static_cast<std::uint32_t>(tri.size()),
                                gpu::Endian::k8in32);
      pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
      pm4.EmitResolveToGuest(cube_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                             gpu::CopySampleSelect::kSample0, 0, true, 0U,
                             /*copy_dest_array=*/true, /*copy_dest_slice=*/f,
                             /*copy_dest_swap=*/false);
    }
    // 5B: Dynamic 4-slice 2D-array resolve via PM4 (copy_dest_array=true, copy_dest_slice=0..3)
    for (std::uint32_t s = 0U; s < 4U; ++s) {
      const std::uint32_t vb_s = vb_pool_phys + (((s + 2U) % 6U) * 256U);
      pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                                 gpu::MsaaSamples::k1X, 0U, 512U,
                                 gpu::DepthRenderTargetFormat::kD24S8);
      pm4.WriteVertexFetchConst(0U, vb_s, 24U, gpu::Endian::k8in32);
      pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
      pm4.EmitResolveToGuest(arr_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                             gpu::CopySampleSelect::kSample0, 0, true, 0U,
                             /*copy_dest_array=*/true, /*copy_dest_slice=*/s,
                             /*copy_dest_swap=*/false);
    }
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_pool_phys)) {
      gpu.Shutdown();
      *err = "Suite 9: live Metal 4 PM4 6-face cube + 4-slice array resolves failed";
      return false;
    }
    gpu.OnFlushPendingWork();

    const std::uint32_t center_off = gpu::TiledOffset2D(32U, 32U, k_w, 4U);
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      const auto* base_u8 = mem.TranslatePhysical(cube_phys + (f * k_slice_bytes));
      std::uint32_t w0 = 0U;
      std::uint32_t wc = 0U;
      std::memcpy(&w0, base_u8, sizeof(w0));
      std::memcpy(&wc, base_u8 + center_off, sizeof(wc));
      if (w0 != expected_face_u32[f] || wc != expected_face_u32[f]) {
        gpu.Shutdown();
        *err = "Suite 9: live Metal 4 PM4 resolved cubemap face " + std::to_string(f) + " mismatch";
        return false;
      }
    }
    for (std::uint32_t s = 0U; s < 4U; ++s) {
      const auto* base_u8 = mem.TranslatePhysical(arr_phys + (s * k_slice_bytes));
      std::uint32_t w0 = 0U;
      std::memcpy(&w0, base_u8, sizeof(w0));
      if (w0 != expected_face_u32[(s + 2U) % 6U]) {
        gpu.Shutdown();
        *err =
            "Suite 9: live Metal 4 PM4 resolved 2D-array slice " + std::to_string(s) + " mismatch";
        return false;
      }
    }

    // 5C: Sample all 6 GPU-resolved cubemap faces in 6 vertical strips via cube + tfetchCube!
    gpu::TextureFetchConstant live_cube_tfc{};
    live_cube_tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U) | (1U << 31U);
    live_cube_tfc.words[1] =
        static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (cube_phys & 0xFFFFF000U);
    live_cube_tfc.words[2] = ((k_w - 1U) & 0x1FFFU) | (((k_h - 1U) & 0x1FFFU) << 13U);
    live_cube_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
    live_cube_tfc.words[4] = 0U;
    live_cube_tfc.words[5] = static_cast<std::uint32_t>(gpu::TextureDimension::kCube) << 9U;

    const std::array<std::array<float, 3U>, 6U> sample_dirs = {{
        {1.0F, 0.0F, 0.0F},   // +X -> Face 0 (Red)
        {-1.0F, 0.0F, 0.0F},  // -X -> Face 1 (Green)
        {0.0F, 1.0F, 0.0F},   // +Y -> Face 2 (Blue)
        {0.0F, -1.0F, 0.0F},  // -Y -> Face 3 (Yellow)
        {0.0F, 0.0F, 1.0F},   // +Z -> Face 4 (Magenta)
        {0.0F, 0.0F, -1.0F},  // -Z -> Face 5 (Cyan)
    }};
    // Build 6 vertical strips (10 px wide each: x in [f*10 .. f*10+10)) as 6 quads = 36 vertices.
    const std::uint32_t vb_strips_phys = vb_pool_phys + 0x1000U;
    std::vector<float> strip_verts;
    strip_verts.reserve(36U * 8U);
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      const float x0 = -1.0F + (static_cast<float>(f * 10U) / 32.0F);
      const float x1 = -1.0F + (static_cast<float>((f + 1U) * 10U) / 32.0F);
      const auto& d = sample_dirs[f];
      const std::array<std::array<float, 2U>, 6U> corners = {{
          {x0, 1.0F},
          {x1, 1.0F},
          {x0, -1.0F},
          {x1, 1.0F},
          {x1, -1.0F},
          {x0, -1.0F},
      }};
      for (const auto& xy : corners) {
        strip_verts.insert(strip_verts.end(), {xy[0], xy[1], 0.5F, 1.0F, d[0], d[1], d[2], 1.0F});
      }
    }
    WriteBeFloatsToPhysical(mem, vb_strips_phys, strip_verts);

    pm4.Clear();
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_cube_phys, static_cast<std::uint32_t>(ps_cube.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteTextureFetchConst(1U, live_cube_tfc);
    pm4.WriteVertexFetchConst(0U, vb_strips_phys, static_cast<std::uint32_t>(strip_verts.size()),
                              gpu::Endian::k8in32);
    pm4.WriteAluConstFloat(gpu::ps_const_base, 0U, {1.5F, 1.5F, 1.5F, 1.5F});
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 36U);
    pm4.EmitResolveToGuest(fb_cube_sample_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_cube_sample_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_cube;
    if (!pm4.Submit(mem, *gpu.command_processor(), ib_pool_phys + 0x2000U) ||
        !gpu.ReadbackLastFrameRGBA8(&rgba_cube)) {
      gpu.Shutdown();
      *err = "Suite 9: live Metal 4 PM4 6-face cubemap sample draw failed";
      return false;
    }
    for (std::uint32_t f = 0U; f < 6U; ++f) {
      const auto px = SampleRgba8Golden(rgba_cube, k_w, (f * 10U) + 5U, 32U);
      const auto er = static_cast<std::uint8_t>(face_rgb_f[f][0] * 255.0F);
      const auto eg = static_cast<std::uint8_t>(face_rgb_f[f][1] * 255.0F);
      const auto eb = static_cast<std::uint8_t>(face_rgb_f[f][2] * 255.0F);
      if (!PixelNearRgba(px, er, eg, eb, 255U, 10)) {
        gpu.Shutdown();
        *err = "Suite 9: live Metal 4 PM4 sampled cubemap face " + std::to_string(f) + " mismatch";
        return false;
      }
    }

    // 5D: Verify TextureCache MTLTextureType2DArray (depth=4) + Mip minLOD/lodMaxClamp live draw!
    gpu::TextureFetchConstant live_arr_tfc{};
    live_arr_tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U) | (1U << 31U);
    live_arr_tfc.words[1] = static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) |
                            (1U << 10U) | (arr_phys & 0xFFFFF000U);
    live_arr_tfc.words[2] =
        ((k_w - 1U) & 0x1FFFU) | (((k_h - 1U) & 0x1FFFU) << 13U) | ((3U & 0x3FU) << 26U);
    live_arr_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);
    live_arr_tfc.words[4] = 0U;
    live_arr_tfc.words[5] = static_cast<std::uint32_t>(gpu::TextureDimension::k2D) << 9U;

    const gpu::TextureMipLayout mip_layout = gpu::CalculateTextureMipLayout(gpu::TextureLayoutDesc{
        .format = gpu::TextureFormat::k_8_8_8_8,
        .dimension = gpu::TextureDimension::k2D,
        .width = 32U,
        .height = 32U,
        .depth = 1U,
        .mip_levels = 3U,
        .tiled = true,
        .packed_mips = false,
    });
    const std::uint32_t mip_chain_phys = mip_phys + mip_layout.base_level_bytes;
    std::memset(mem.TranslatePhysical(mip_phys), 0, mip_layout.total_bytes);
    const std::array<std::uint32_t, 3U> mip_colors_u32 = {
        0xFF0000FFU,  // Mip 0 (32x32): Red
        0xFF00FF00U,  // Mip 1 (16x16): Green
        0xFFFF0000U,  // Mip 2 (8x8):   Blue
    };
    for (std::uint32_t lv = 0U; lv < 3U; ++lv) {
      const auto& l = mip_layout.levels[lv];
      const std::uint32_t lv_base = (lv == 0U) ? mip_phys : (mip_chain_phys + l.byte_offset);
      auto* dst = mem.TranslatePhysical(lv_base);
      for (std::uint32_t y = 0U; y < l.height_texels; ++y) {
        for (std::uint32_t x = 0U; x < l.width_texels; ++x) {
          const std::uint32_t off = gpu::TiledOffset2D(x, y, l.storage_width_blocks, 4U);
          std::memcpy(dst + off, &mip_colors_u32[lv], sizeof(std::uint32_t));
        }
      }
    }
    mem.dirty_tracker().MarkRangeDirty(mip_phys, mip_layout.total_bytes);

    gpu::TextureFetchConstant live_mip_tfc{};
    live_mip_tfc.words[0] = 2U | (2U << 10U) | (2U << 13U) | (2U << 16U) | (1U << 31U);
    live_mip_tfc.words[1] =
        static_cast<std::uint32_t>(gpu::TextureFormat::k_8_8_8_8) | (mip_phys & 0xFFFFF000U);
    live_mip_tfc.words[2] = (31U & 0x1FFFU) | ((31U & 0x1FFFU) << 13U);
    live_mip_tfc.words[3] = gpu::PackTextureFetchSwizzle(0x688U);  // point mag/min/mip
    live_mip_tfc.words[4] = (2U << 2U) | (2U << 6U);  // minLOD = 2, maxLOD = 2 -> Blue!
    live_mip_tfc.words[5] = (static_cast<std::uint32_t>(gpu::TextureDimension::k2D) << 9U) |
                            (mip_chain_phys & 0xFFFFF000U);

    // Confirm TextureCache resolves stacked 2DArray (depth=4) and mip minLOD=2/maxLOD=2!
    auto* mctx = gpu.context();
    auto* tc = gpu.texture_cache();
    auto* bt = gpu.barrier_tracker();
    if (mctx == nullptr || tc == nullptr || bt == nullptr || !mctx->BeginFrame()) {
      gpu.Shutdown();
      *err = "Suite 9: failed to begin Metal 4 frame for TextureCache 2DArray/LOD check";
      return false;
    }
    bt->BeginCommandBuffer();
    const auto arr_res = tc->ResolveTexture(live_arr_tfc, bt);
    const auto mip_res = tc->ResolveTexture(live_mip_tfc, bt);
    bt->EndCommandBuffer();
    const std::uint64_t tc_fence = mctx->EndAndCommitFrame();
    const bool tc_wait_ok = (tc_fence != 0U) && mctx->WaitForFence(tc_fence, 5000U);
    if (!tc_wait_ok || !arr_res.ok || !arr_res.is_2d_array || arr_res.depth != 4U || !mip_res.ok ||
        mip_res.mip_levels != 3U || std::fabs(mip_res.applied_min_lod - 2.0F) > 1e-4F ||
        std::fabs(mip_res.applied_max_lod - 2.0F) > 1e-4F) {
      gpu.Shutdown();
      *err = "Suite 9: live Metal 4 TextureCache 2DArray or minLOD/lodMaxClamp mismatch";
      return false;
    }

    // Live PM4 draw sampling live_mip_tfc -> minLOD=2 MUST sample Mip 2 (Blue), not Mip 0 (Red)!
    const std::uint32_t vb_uv_phys = vb_pool_phys + 0x2000U;
    const std::array<float, 24U> uv_tri = {
        -1.0F, 1.0F, 0.5F, 1.0F, 0.0F,  0.0F,  0.0F, 1.0F, 3.0F, 1.0F, 0.5F, 1.0F,
        2.0F,  0.0F, 0.0F, 1.0F, -1.0F, -3.0F, 0.5F, 1.0F, 0.0F, 2.0F, 0.0F, 1.0F,
    };
    WriteBeFloatsToPhysical(mem, vb_uv_phys, uv_tri);

    pm4.Clear();
    pm4.ImLoad(gpu::ShaderType::kPixel, ps_2d_phys, static_cast<std::uint32_t>(ps_2d.size()));
    pm4.WriteStandardPassState(k_w, k_h, gpu::ColorRenderTargetFormat::k_8_8_8_8,
                               gpu::MsaaSamples::k1X, 0U, 512U,
                               gpu::DepthRenderTargetFormat::kD24S8);
    pm4.WriteTextureFetchConst(1U, live_mip_tfc);
    pm4.WriteVertexFetchConst(0U, vb_uv_phys, static_cast<std::uint32_t>(uv_tri.size()),
                              gpu::Endian::k8in32);
    pm4.DrawAuto(gpu::PrimitiveType::kTriangleList, 3U);
    pm4.EmitResolveToGuest(fb_mip_phys, k_w, k_h, gpu::ColorFormat::k_8_8_8_8,
                           gpu::CopySampleSelect::kSample0, 0, true, 0U);
    pm4.EmitXeSwapTiledRgba8(fb_mip_phys, k_w, k_h);

    std::vector<std::uint8_t> rgba_mip;
    const bool mip_submit_ok = pm4.Submit(mem, *gpu.command_processor(), ib_pool_phys + 0x4000U);
    const bool mip_read_ok = mip_submit_ok && gpu.ReadbackLastFrameRGBA8(&rgba_mip);
    gpu.Shutdown();

    if (!mip_submit_ok || !mip_read_ok) {
      *err = "Suite 9: live Metal 4 PM4 mip minLOD/lodMaxClamp draw failed";
      return false;
    }
    const auto p_mip = SampleRgba8Golden(rgba_mip, k_w, 32U, 32U);
    if (!PixelNearRgba(p_mip, 0U, 0U, 255U, 255U, 10)) {
      *err = "Suite 9: live Metal 4 PM4 mip minLOD=2 draw did not sample Mip 2 (Blue)";
      return false;
    }

    std::uint32_t gpu_crc = 0xFFFFFFFFU;
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(cube_phys),
                                                                 k_slice_bytes * 6U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(arr_phys),
                                                                 k_slice_bytes * 4U));
    gpu_crc = UpdateCrc32(gpu_crc, std::span<const std::uint8_t>(
                                       mem.TranslatePhysical(fb_cube_sample_phys), k_slice_bytes));
    gpu_crc = UpdateCrc32(
        gpu_crc, std::span<const std::uint8_t>(mem.TranslatePhysical(fb_mip_phys), k_slice_bytes));
    suite_res->live_gpu_crc32 = ~gpu_crc;
    suite_res->live_gpu_parity_passed = true;
  }

  const std::array<std::uint32_t, 20U> results = {
      cube_ids_and_mask,
      cube_dirs_crc,
      cube_dim_and_base,
      cube_mip_summary,
      packed_mips_and_tiling_crc,
      cube_resolve_summary,
      cube_f0_f5_delta,
      face3_dreq.guest_base_bytes,
      non_array_delta,
      arr_tfc_dims,
      arr_layout_kib,
      arr_48x48_stride,
      arr_bases_crc,
      mip_normal_packed,
      mip_inverted_clamped,
      lod_pos_bits,
      lod_neg_bits,
      lod_extremes_crc,
      packed_meta_neg,
      msl_cube_lod_flags,
  };
  out_words->assign(results.begin(), results.end());
  return true;
}

// ----------------------------------------------------------------------------
// Suite 10: hw_krnl_dll_tls_seh (Tier-1 JIT + Tier-2 .xlaot AOT Parity)
// ----------------------------------------------------------------------------
struct GoldenXexCodeBlock {
  std::uint32_t rva = 0U;
  std::vector<std::uint32_t> words;
};

struct GoldenXexPdataSpec {
  std::uint32_t begin_rva = 0U;
  std::uint8_t prolog_insns = 0U;
  std::uint32_t func_insns = 0U;
  bool has_exception_handler = false;
  std::uint32_t handler_va = 0U;
  std::uint32_t handler_data = 0U;
};

struct GoldenXexExportSpec {
  std::uint16_t ordinal = 1U;
  std::string name;
  std::uint32_t rva = 0U;
};

struct GoldenXexImportSpec {
  std::string library;
  std::uint16_t ordinal = 0U;
};

struct GoldenSyntheticXexSpec {
  std::uint32_t base_address = 0x82000000U;
  std::uint32_t image_size = 0x5000U;
  kernel::Xex2ModuleFlags module_flags =
      kernel::Xex2ModuleFlags::kTitle | kernel::Xex2ModuleFlags::kUserMode;
  std::uint32_t entry_rva = 0x1000U;
  std::uint32_t title_id = 0x584D0010U;
  std::uint32_t tls_template_rva = 0x3000U;
  std::array<std::uint32_t, 2U> tls_init_words = {0U, 0U};
  std::uint32_t tls_index_rva = 0U;  // 0 => stripped PE DataDirectory[9]
  std::vector<std::uint32_t> tls_callback_rvas;
  std::vector<GoldenXexCodeBlock> code_blocks;
  std::vector<GoldenXexPdataSpec> pdata_entries;
  std::vector<GoldenXexExportSpec> exports;
  std::vector<GoldenXexImportSpec> imports;
};

[[nodiscard]] std::vector<std::byte> BuildGoldenSyntheticXex2(const GoldenSyntheticXexSpec& spec) {
  std::vector<std::byte> pe(spec.image_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  // 1. DOS + PE32 headers (big-endian PowerPC Xbox 360 image).
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);

  const std::size_t opt_off = k_pe_off + 24U;
  base::StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, spec.entry_rva);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, spec.base_address);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, spec.image_size);
  base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t rva,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    const std::size_t n = std::min<std::size_t>(name.size(), 8U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()), n, s);
    base::StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    base::StoreLittleEndian<std::uint32_t>(s + 12U, rva);
    base::StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    base::StoreLittleEndian<std::uint32_t>(s + 20U, rva);
    base::StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x1000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x2000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x3000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x4000U, 0x1000U, 0x40000040U);

  // 2. Write PPC64 code blocks + static .tls template bytes.
  for (const auto& blk : spec.code_blocks) {
    for (std::size_t i = 0U; i < blk.words.size(); ++i) {
      base::StoreBigEndian<std::uint32_t>(pe_u8 + blk.rva + (i * 4U), blk.words[i]);
    }
  }
  base::StoreBigEndian<std::uint32_t>(pe_u8 + spec.tls_template_rva + 0U, spec.tls_init_words[0]);
  base::StoreBigEndian<std::uint32_t>(pe_u8 + spec.tls_template_rva + 4U, spec.tls_init_words[1]);

  // 3. Write .pdata (DataDirectory[3]) and inline [fn_begin - 8] / [fn_begin - 4] handler records.
  if (!spec.pdata_entries.empty()) {
    const auto pdata_sz = static_cast<std::uint32_t>(spec.pdata_entries.size() * 8U);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x4000U);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, pdata_sz);
    for (std::size_t i = 0U; i < spec.pdata_entries.size(); ++i) {
      const auto& p = spec.pdata_entries[i];
      const std::uint32_t begin_va = spec.base_address + p.begin_rva;
      const std::uint32_t packed = static_cast<std::uint32_t>(p.prolog_insns) |
                                   ((p.func_insns & 0x3FFFFFU) << 8U) | (1U << 30U) |
                                   (p.has_exception_handler ? (1U << 31U) : 0U);
      base::StoreBigEndian<std::uint32_t>(pe_u8 + 0x4000U + (i * 8U) + 0U, begin_va);
      base::StoreBigEndian<std::uint32_t>(pe_u8 + 0x4000U + (i * 8U) + 4U, packed);
      if (p.has_exception_handler && p.begin_rva >= 8U) {
        base::StoreBigEndian<std::uint32_t>(pe_u8 + p.begin_rva - 8U, p.handler_va);
        base::StoreBigEndian<std::uint32_t>(pe_u8 + p.begin_rva - 4U, p.handler_data);
      }
    }
  }

  // 4. Write XEX2 Export Table (RVA 0x2200) + PE32 DataDirectory[0] Export Directory (RVA 0x2400).
  std::uint32_t xex_export_table_va = 0U;
  if (!spec.exports.empty()) {
    constexpr std::uint32_t k_xex_exp_rva = 0x2200U;
    xex_export_table_va = spec.base_address + k_xex_exp_rva;
    base::StoreBigEndian<std::uint32_t>(pe_u8 + k_xex_exp_rva + 0x20U, spec.base_address >> 16U);
    base::StoreBigEndian<std::uint32_t>(pe_u8 + k_xex_exp_rva + 0x24U,
                                        static_cast<std::uint32_t>(spec.exports.size()));
    base::StoreBigEndian<std::uint32_t>(pe_u8 + k_xex_exp_rva + 0x28U, 1U);
    for (std::size_t i = 0U; i < spec.exports.size(); ++i) {
      base::StoreBigEndian<std::uint32_t>(pe_u8 + k_xex_exp_rva + 0x2CU + (i * 4U),
                                          spec.exports[i].rva);
    }

    constexpr std::uint32_t k_pe_exp_rva = 0x2400U;
    constexpr std::uint32_t k_funcs_rva = 0x2430U;
    constexpr std::uint32_t k_names_rva = 0x2450U;
    constexpr std::uint32_t k_ords_rva = 0x2470U;
    std::uint32_t name_cursor = 0x2490U;
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + 0U, k_pe_exp_rva);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + 4U, 0x180U);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 16U, 1U);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 20U,
                                           static_cast<std::uint32_t>(spec.exports.size()));
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 24U,
                                           static_cast<std::uint32_t>(spec.exports.size()));
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 28U, k_funcs_rva);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 32U, k_names_rva);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_exp_rva + 36U, k_ords_rva);
    for (std::size_t i = 0U; i < spec.exports.size(); ++i) {
      base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_funcs_rva + (i * 4U), spec.exports[i].rva);
      base::StoreLittleEndian<std::uint32_t>(pe_u8 + k_names_rva + (i * 4U), name_cursor);
      base::StoreLittleEndian<std::uint16_t>(
          pe_u8 + k_ords_rva + (i * 2U), static_cast<std::uint16_t>(spec.exports[i].ordinal - 1U));
      std::memcpy(pe_u8 + name_cursor, spec.exports[i].name.c_str(),
                  spec.exports[i].name.size() + 1U);
      name_cursor += static_cast<std::uint32_t>(spec.exports[i].name.size() + 1U);
    }
  }

  // 5. Optional PE32 DataDirectory[9] IMAGE_TLS_DIRECTORY32 (RVA 0x2600, AddressOfIndex in RO
  // rdata).
  if (spec.tls_index_rva != 0U || !spec.tls_callback_rvas.empty()) {
    constexpr std::uint32_t k_tls_dir_rva = 0x2600U;
    constexpr std::uint32_t k_tls_cbs_rva = 0x2640U;
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (9U * 8U) + 0U, k_tls_dir_rva);
    base::StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (9U * 8U) + 4U, 24U);
    if (spec.tls_index_rva != 0U) {
      base::StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x08U,
                                          spec.base_address + spec.tls_index_rva);
    }
    if (!spec.tls_callback_rvas.empty()) {
      base::StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_dir_rva + 0x0CU,
                                          spec.base_address + k_tls_cbs_rva);
      for (std::size_t i = 0U; i < spec.tls_callback_rvas.size(); ++i) {
        base::StoreBigEndian<std::uint32_t>(pe_u8 + k_tls_cbs_rva + (i * 4U),
                                            spec.base_address + spec.tls_callback_rvas[i]);
      }
      base::StoreBigEndian<std::uint32_t>(
          pe_u8 + k_tls_cbs_rva + (spec.tls_callback_rvas.size() * 4U), 0U);
    }
  }

  // 6. Populate import records (IAT @ 0x2000 + i*4, thunk @ 0x1800 + i*16).
  std::vector<std::string> unique_libs;
  const auto get_lib_idx = [&](const std::string& lib) -> std::uint16_t {
    for (std::size_t i = 0U; i < unique_libs.size(); ++i) {
      if (unique_libs[i] == lib) {
        return static_cast<std::uint16_t>(i);
      }
    }
    unique_libs.push_back(lib);
    return static_cast<std::uint16_t>(unique_libs.size() - 1U);
  };
  std::vector<std::vector<std::uint32_t>> records_by_lib;
  std::uint32_t next_iat_rva = 0x2000U;
  std::uint32_t next_thunk_rva = 0x1800U;
  for (const auto& imp : spec.imports) {
    const std::uint16_t lib_idx = get_lib_idx(imp.library);
    if (records_by_lib.size() <= lib_idx) {
      records_by_lib.resize(static_cast<std::size_t>(lib_idx) + 1U);
    }
    const std::uint32_t iat_va = spec.base_address + next_iat_rva;
    const std::uint32_t thunk_va = spec.base_address + next_thunk_rva;
    base::StoreBigEndian<std::uint32_t>(
        pe_u8 + next_iat_rva,
        (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    base::StoreBigEndian<std::uint32_t>(
        pe_u8 + next_thunk_rva,
        (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    records_by_lib[lib_idx].push_back(iat_va);
    records_by_lib[lib_idx].push_back(thunk_va);
    next_iat_rva += 4U;
    next_thunk_rva += 16U;
  }

  // 7. Wrap PE inside a clean-room unencrypted, uncompressed XEX2 header.
  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(base::AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  const std::uint32_t opt_count = spec.imports.empty() ? 6U : 7U;
  (void)append_zeros(sizeof(kernel::Xex2RawHeader) +
                     (opt_count * sizeof(kernel::Xex2RawOptHeader)));
  std::vector<kernel::Xex2OptHeader> opts;
  const auto add_opt = [&](kernel::Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(kernel::Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(8U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
  base::StoreBigEndian<std::uint16_t>(
      hdr.data() + fmt_off + 4U,
      static_cast<std::uint16_t>(kernel::Xex2EncryptionType::kNotEncrypted));
  base::StoreBigEndian<std::uint16_t>(
      hdr.data() + fmt_off + 6U, static_cast<std::uint16_t>(kernel::Xex2CompressionType::kNone));
  add_opt(kernel::Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  add_opt(kernel::Xex2OptHeaderKey::kEntryPoint, spec.base_address + spec.entry_rva);
  add_opt(kernel::Xex2OptHeaderKey::kImageBaseAddress, spec.base_address);
  add_opt(kernel::Xex2OptHeaderKey::kDefaultStackSize, 0x10000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(kernel::Xex2RawExecutionInfo));
  constexpr std::uint32_t k_ver_raw = (2U << 28U) | (17559U << 8U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, 0x10101010U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, k_ver_raw);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, k_ver_raw);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, spec.title_id);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, spec.title_id);
  add_opt(kernel::Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto tls_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(kernel::Xex2RawTlsInfo));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x00U, 8U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x04U,
                                      spec.base_address + spec.tls_template_rva);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x08U, 0x20U);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + tls_off + 0x0CU, 0x08U);
  add_opt(kernel::Xex2OptHeaderKey::kTlsInfo, tls_off);

  if (!spec.imports.empty()) {
    align_hdr(4U);
    const auto imp_off = static_cast<std::uint32_t>(hdr.size());
    std::vector<std::byte> str_tbl;
    for (const std::string& lib : unique_libs) {
      const std::size_t off = str_tbl.size();
      const auto padded = base::AlignUp<std::size_t>(lib.size() + 1U, 4U);
      str_tbl.resize(off + padded, std::byte{0});
      std::memcpy(str_tbl.data() + off, lib.c_str(), lib.size() + 1U);
    }
    std::vector<std::byte> lib_entries;
    for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
      const auto& recs = records_by_lib[li];
      const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
      const std::size_t off = lib_entries.size();
      lib_entries.resize(off + entry_sz, std::byte{0});
      base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
      base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U,
                                          static_cast<std::uint32_t>(li));
      base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, k_ver_raw);
      base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, k_ver_raw);
      base::StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x24U,
                                          static_cast<std::uint16_t>(li));
      base::StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x26U,
                                          static_cast<std::uint16_t>(recs.size()));
      for (std::size_t r = 0U; r < recs.size(); ++r) {
        base::StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x28U + (r * 4U), recs[r]);
      }
    }
    const auto imp_total = static_cast<std::uint32_t>(12U + str_tbl.size() + lib_entries.size());
    (void)append_zeros(imp_total);
    base::StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 0U, imp_total);
    base::StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 4U,
                                        static_cast<std::uint32_t>(str_tbl.size()));
    base::StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 8U,
                                        static_cast<std::uint32_t>(unique_libs.size()));
    std::memcpy(hdr.data() + imp_off + 12U, str_tbl.data(), str_tbl.size());
    std::memcpy(hdr.data() + imp_off + 12U + str_tbl.size(), lib_entries.data(),
                lib_entries.size());
    add_opt(kernel::Xex2OptHeaderKey::kImportLibraries, imp_off);
  }

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(kernel::Xex2RawSecurityInfo));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U,
                                      sizeof(kernel::Xex2RawSecurityInfo));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, spec.image_size);
  base::StoreBigEndian<std::uint32_t>(
      hdr.data() + sec_off + 0x10CU,
      static_cast<std::uint32_t>(kernel::Xex2ImageFlags::kPageSize4KB));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, spec.base_address);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x128U,
                                      static_cast<std::uint32_t>(unique_libs.size()));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x160U, xex_export_table_va);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kernel::kXex2Magic);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x04U,
                                      static_cast<std::uint32_t>(spec.module_flags));
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
  base::StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(kernel::Xex2RawHeader) + (i * sizeof(kernel::Xex2RawOptHeader));
    base::StoreBigEndian<std::uint32_t>(hdr.data() + off + 0U, opts[i].key);
    base::StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opts[i].value);
  }
  hdr.insert(hdr.end(), pe.begin(), pe.end());
  return hdr;
}

[[nodiscard]] bool RunSuiteKrnlDllTlsSeh(const toml::table& manifest,
                                         HwGoldenSuiteResult* suite_res,
                                         std::vector<std::uint32_t>* out_words, std::string* err) {
  std::vector<std::uint32_t> default_main_tls_words;
  std::vector<std::uint32_t> default_outer_seh_words;
  std::vector<std::uint32_t> default_middle_seh_words;
  std::vector<std::uint32_t> default_seh_handler_words;
  std::vector<std::uint32_t> dll_main_words;
  std::vector<std::uint32_t> dll_tls_cb_words;
  std::vector<std::uint32_t> dll_math_add_tls_words;
  std::vector<std::uint32_t> dll_trigger_unwind_words;
  std::vector<std::uint32_t> dll_seh_handler_words;
  std::vector<std::uint32_t> stripped_dll_main_words;
  std::vector<std::uint32_t> stripped_ping_words;
  if (!ParseRequiredU32Array(manifest, "default_main_tls_words", &default_main_tls_words, err) ||
      !ParseRequiredU32Array(manifest, "default_outer_seh_words", &default_outer_seh_words, err) ||
      !ParseRequiredU32Array(manifest, "default_middle_seh_words", &default_middle_seh_words,
                             err) ||
      !ParseRequiredU32Array(manifest, "default_seh_handler_words", &default_seh_handler_words,
                             err) ||
      !ParseRequiredU32Array(manifest, "dll_main_words", &dll_main_words, err) ||
      !ParseRequiredU32Array(manifest, "dll_tls_cb_words", &dll_tls_cb_words, err) ||
      !ParseRequiredU32Array(manifest, "dll_math_add_tls_words", &dll_math_add_tls_words, err) ||
      !ParseRequiredU32Array(manifest, "dll_trigger_unwind_words", &dll_trigger_unwind_words,
                             err) ||
      !ParseRequiredU32Array(manifest, "dll_seh_handler_words", &dll_seh_handler_words, err) ||
      !ParseRequiredU32Array(manifest, "stripped_dll_main_words", &stripped_dll_main_words, err) ||
      !ParseRequiredU32Array(manifest, "stripped_ping_words", &stripped_ping_words, err)) {
    return false;
  }

  constexpr std::uint32_t k_exe_base = 0x82000000U;
  constexpr std::uint32_t k_dll_base = 0x83000000U;
  constexpr std::uint32_t k_stripped_base = 0x83100000U;
  constexpr std::uint32_t k_attach_log_va = k_dll_base + 0x3100U;
  constexpr std::uint32_t k_unwind_log_va = k_exe_base + 0x3200U;
  constexpr std::uint32_t k_dll_tls_index_va = k_dll_base + 0x2620U;

  // Build 3 clean-room synthetic XEX2 binaries:
  //   1. default.xex      (0x82000000): main title + .tls + .pdata + imports math_helper.xex
  //   2. math_helper.xex  (0x83000000): DLL + PE/XEX exports + RO _tls_index + TLS cb + .pdata
  //   3. tls_stripped.xex (0x83100000): dynamically loaded DLL with stripped PE DataDirectory[9]
  const auto exe_xex = BuildGoldenSyntheticXex2(GoldenSyntheticXexSpec{
      .base_address = k_exe_base,
      .image_size = 0x5000U,
      .module_flags = kernel::Xex2ModuleFlags::kTitle | kernel::Xex2ModuleFlags::kUserMode,
      .entry_rva = 0x1000U,
      .title_id = 0x584D0010U,
      .tls_template_rva = 0x3000U,
      .tls_init_words = {0x11223344U, 0x55667788U},
      .tls_index_rva = 0U,
      .tls_callback_rvas = {},
      .code_blocks =
          {
              {.rva = 0x1000U, .words = default_main_tls_words},
              {.rva = 0x1100U, .words = default_outer_seh_words},
              {.rva = 0x1200U, .words = default_middle_seh_words},
              {.rva = 0x1300U, .words = default_seh_handler_words},
          },
      .pdata_entries =
          {
              {
                  .begin_rva = 0x1200U,
                  .prolog_insns = 5U,
                  .func_insns = static_cast<std::uint32_t>(default_middle_seh_words.size()),
                  .has_exception_handler = true,
                  .handler_va = k_exe_base + 0x1300U,
                  .handler_data = 0xDEFA5E42U,
              },
          },
      .exports = {},
      .imports =
          {
              {.library = "math_helper.xex", .ordinal = 1U},
              {.library = "math_helper.xex", .ordinal = 2U},
          },
  });

  const auto math_dll_xex = BuildGoldenSyntheticXex2(GoldenSyntheticXexSpec{
      .base_address = k_dll_base,
      .image_size = 0x5000U,
      .module_flags =
          kernel::Xex2ModuleFlags::kDllModule | kernel::Xex2ModuleFlags::kExportsToTitle,
      .entry_rva = 0x1000U,
      .title_id = 0x584D0011U,
      .tls_template_rva = 0x3000U,
      .tls_init_words = {0xAABB0001U, 0xCCDD0002U},
      .tls_index_rva = 0x2620U,
      .tls_callback_rvas = {0x1080U},
      .code_blocks =
          {
              {.rva = 0x1000U, .words = dll_main_words},
              {.rva = 0x1080U, .words = dll_tls_cb_words},
              {.rva = 0x1100U, .words = dll_math_add_tls_words},
              {.rva = 0x1200U, .words = dll_trigger_unwind_words},
              {.rva = 0x1300U, .words = dll_seh_handler_words},
          },
      .pdata_entries =
          {
              {
                  .begin_rva = 0x1200U,
                  .prolog_insns = 5U,
                  .func_insns = static_cast<std::uint32_t>(dll_trigger_unwind_words.size()),
                  .has_exception_handler = true,
                  .handler_va = k_dll_base + 0x1300U,
                  .handler_data = 0xD1105E41U,
              },
          },
      .exports =
          {
              {.ordinal = 1U, .name = "MathAddTls", .rva = 0x1100U},
              {.ordinal = 2U, .name = "MathTriggerUnwind", .rva = 0x1200U},
          },
      .imports =
          {
              {.library = "xboxkrnl.exe", .ordinal = 0x0147U},  // RtlUnwind
          },
  });

  const auto stripped_dll_xex = BuildGoldenSyntheticXex2(GoldenSyntheticXexSpec{
      .base_address = k_stripped_base,
      .image_size = 0x5000U,
      .module_flags =
          kernel::Xex2ModuleFlags::kDllModule | kernel::Xex2ModuleFlags::kExportsToTitle,
      .entry_rva = 0x1000U,
      .title_id = 0x584D0012U,
      .tls_template_rva = 0x3000U,
      .tls_init_words = {0x55AA1234U, 0x99887766U},
      .tls_index_rva = 0U,  // Intentionally stripped PE DataDirectory[9]!
      .tls_callback_rvas = {},
      .code_blocks =
          {
              {.rva = 0x1000U, .words = stripped_dll_main_words},
              {.rva = 0x1100U, .words = stripped_ping_words},
          },
      .pdata_entries = {},
      .exports =
          {
              {.ordinal = 1U, .name = "StrippedPing", .rva = 0x1100U},
          },
      .imports = {},
  });

  const auto run_kernel_tier = [&](bool use_tier2_aot, std::string_view tier_name,
                                   std::array<std::uint32_t, 20U>* out_results) -> bool {
    memory::Memory mem;
    if (!mem.Initialize(memory::MemoryConfig{.protect_zero = true})) {
      *err = std::string(tier_name) + ": failed to initialize Memory";
      return false;
    }
    cpu::a64::A64Backend backend;
    cpu::a64::A64BackendConfig bcfg{};
    bcfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    bcfg.install_exception_handler = !use_tier2_aot;
    if (!backend.Initialize(&mem, bcfg)) {
      *err = std::string(tier_name) + ": failed to initialize A64Backend";
      return false;
    }
    kernel::KernelState ks;
    kernel::KernelConfig kcfg{};
    kcfg.memory = &mem;
    kcfg.a64_backend = &backend;
    if (!ks.Initialize(kcfg)) {
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to initialize KernelState";
      return false;
    }
    kernel::xboxkrnl::RegisterXboxkrnlExports(ks);

    kernel::XexKeyRing keys{};
    kernel::XexLoadResult exe_res{};
    kernel::XexModule* exe_mod =
        ks.module_manager().LoadModuleFromBuffer("default.xex", exe_xex, keys, &exe_res);
    kernel::XexLoadResult math_res{};
    kernel::XexModule* math_mod =
        ks.module_manager().LoadModuleFromBuffer("math_helper.xex", math_dll_xex, keys, &math_res);
    if (exe_mod == nullptr || !exe_res.ok() || math_mod == nullptr || !math_res.ok()) {
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to load synthetic default.xex / math_helper.xex";
      return false;
    }
    ks.set_executable_module(exe_mod);

    const kernel::ImportResolutionReport math_imp =
        ks.module_manager().ResolveImports(*math_mod, nullptr, &keys);
    const kernel::ImportResolutionReport exe_imp =
        ks.module_manager().ResolveImports(*exe_mod, nullptr, &keys);
    const std::uint32_t imp_counts =
        (static_cast<std::uint32_t>(exe_imp.resolved_guest_dll) << 16U) |
        (static_cast<std::uint32_t>(math_imp.resolved_hle + exe_imp.resolved_hle) << 8U) |
        static_cast<std::uint32_t>(math_imp.unresolved + exe_imp.unresolved);

    // Verify math_helper.xex's _tls_index lives on a strictly read-only .rdata page before sync,
    // gets patched to slot 1, and preserves PageAccess::kReadOnly afterwards (Field Note #24/28)!
    if (math_mod->tls_index_guest_addr() != k_dll_tls_index_va ||
        mem.shadow_page_table().LoadAddress(k_dll_tls_index_va).Access() !=
            memory::PageAccess::kReadOnly) {
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": math_helper _tls_index not on read-only page";
      return false;
    }
    ks.SyncModuleTlsAcrossThreads(math_mod);
    const auto math_tls_idx = mem.Read<std::uint32_t>(k_dll_tls_index_va);
    const bool ro_preserved = (mem.shadow_page_table().LoadAddress(k_dll_tls_index_va).Access() ==
                               memory::PageAccess::kReadOnly);

    // Stage stripped_dll_xex in guest RAM for real XexLoadImageFromMemory loading!
    const std::uint32_t scratch_va =
        mem.AllocateVirtual(0x10000U, 0x1000U, memory::PageAccess::kReadWrite);
    if (scratch_va == 0U) {
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to allocate scratch guest region";
      return false;
    }
    mem.ZeroGuest(scratch_va, 0x10000U);
    const std::uint32_t stripped_buf_va = scratch_va + 0x0000U;
    const std::uint32_t str_math_name_va = scratch_va + 0x8000U;
    const std::uint32_t str_stripped_name_va = scratch_va + 0x8040U;
    const std::uint32_t str_exp_add_va = scratch_va + 0x8080U;
    const std::uint32_t str_exp_ping_va = scratch_va + 0x80C0U;
    const std::uint32_t out_handle_math_va = scratch_va + 0x8100U;
    const std::uint32_t out_handle_stripped_va = scratch_va + 0x8104U;
    const std::uint32_t out_proc_va = scratch_va + 0x8108U;
    const std::uint32_t out_t0_va = scratch_va + 0x8200U;
    const std::uint32_t out_t1_va = scratch_va + 0x8300U;

    mem.CopyToGuest(stripped_buf_va, stripped_dll_xex.data(), stripped_dll_xex.size());
    (void)kernel::WriteGuestString(mem, str_math_name_va, "math_helper.xex", 32U);
    (void)kernel::WriteGuestString(mem, str_stripped_name_va, "tls_stripped.xex", 32U);
    (void)kernel::WriteGuestString(mem, str_exp_add_va, "MathAddTls", 32U);
    (void)kernel::WriteGuestString(mem, str_exp_ping_va, "StrippedPing", 32U);

    // Pre-compile all guest functions under Tier-1 MAP_JIT or Tier-2 .xlaot AOT!
    const auto make_fn = [](std::uint32_t start, std::uint32_t end) {
      cpu::aot::AotBatchFunctionInput f{};
      f.start_addr = start;
      f.end_addr = end;
      return f;
    };
    const std::vector<cpu::aot::AotBatchFunctionInput> mapped_funcs = {
        make_fn(
            k_exe_base + 0x1000U,
            k_exe_base + 0x1000U + static_cast<std::uint32_t>(default_main_tls_words.size() * 4U)),
        make_fn(
            k_exe_base + 0x1100U,
            k_exe_base + 0x1100U + static_cast<std::uint32_t>(default_outer_seh_words.size() * 4U)),
        make_fn(k_exe_base + 0x1200U,
                k_exe_base + 0x1200U +
                    static_cast<std::uint32_t>(default_middle_seh_words.size() * 4U)),
        make_fn(k_exe_base + 0x1300U,
                k_exe_base + 0x1300U +
                    static_cast<std::uint32_t>(default_seh_handler_words.size() * 4U)),
        make_fn(k_exe_base + 0x1800U, k_exe_base + 0x1810U),
        make_fn(k_exe_base + 0x1810U, k_exe_base + 0x1820U),
        make_fn(k_dll_base + 0x1000U,
                k_dll_base + 0x1000U + static_cast<std::uint32_t>(dll_main_words.size() * 4U)),
        make_fn(k_dll_base + 0x1080U,
                k_dll_base + 0x1080U + static_cast<std::uint32_t>(dll_tls_cb_words.size() * 4U)),
        make_fn(
            k_dll_base + 0x1100U,
            k_dll_base + 0x1100U + static_cast<std::uint32_t>(dll_math_add_tls_words.size() * 4U)),
        make_fn(k_dll_base + 0x1200U,
                k_dll_base + 0x1200U +
                    static_cast<std::uint32_t>(dll_trigger_unwind_words.size() * 4U)),
        make_fn(
            k_dll_base + 0x1300U,
            k_dll_base + 0x1300U + static_cast<std::uint32_t>(dll_seh_handler_words.size() * 4U)),
        make_fn(k_dll_base + 0x1800U, k_dll_base + 0x1810U),
    };

    cpu::aot::AotLoader aot_loader;
    if (!use_tier2_aot) {
      for (const auto& fn : mapped_funcs) {
        cpu::hir::HIRBuilder hb;
        cpu::ppc::PpcFrontendOptions fe_opts{};
        fe_opts.optimize = true;
        fe_opts.validate_hir = true;
        const auto tr =
            cpu::ppc::PpcFrontend::TranslateFunction(mem, fn.start_addr, fn.end_addr, hb, fe_opts);
        if (!tr.ok || !backend.CompileHIR(hb.Module(), fn.start_addr, "s10_krnl_t1").ok) {
          kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
          ks.Shutdown();
          backend.Shutdown();
          *err = std::string(tier_name) + ": Tier-1 CompileHIR failed at " +
                 FormatHex32(fn.start_addr);
          return false;
        }
      }
    } else {
      cpu::aot::AotCompileOptions aot_opts{};
      aot_opts.validate_hir = true;
      aot_opts.guest_code_base = backend.code_cache().guest_code_base();
      aot_opts.guest_code_size = backend.code_cache().guest_code_size();
      cpu::aot::AotCompiler compiler(backend.features(), aot_opts);

      const auto batch = compiler.CompileGuestFunctionBatch(mem, mapped_funcs);
      const auto aot_smain =
          compiler.CompileInstructionSlice(stripped_dll_main_words, k_stripped_base + 0x1000U);
      const auto aot_sping =
          compiler.CompileInstructionSlice(stripped_ping_words, k_stripped_base + 0x1100U);

      cpu::aot::AotArchive archive{};
      const std::span<const std::uint8_t> hash_seed(
          reinterpret_cast<const std::uint8_t*>(default_main_tls_words.data()),
          default_main_tls_words.size() * sizeof(std::uint32_t));
      archive.xex_sha256 = cpu::aot::ComputeSha256(hash_seed);
      archive.cpu_feature_mask = cpu::aot::ComputeCpuFeatureMask(backend.features());
      for (const auto& r : batch.results) {
        if (!r.ok || !r.audit_report.IsClean()) {
          kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
          ks.Shutdown();
          backend.Shutdown();
          *err = std::string(tier_name) + ": AotCompiler batch failed: " + r.error;
          return false;
        }
        archive.functions.push_back(r.function);
      }
      if (!aot_smain.ok || !aot_smain.audit_report.IsClean() || !aot_sping.ok ||
          !aot_sping.audit_report.IsClean()) {
        kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
        ks.Shutdown();
        backend.Shutdown();
        *err = std::string(tier_name) + ": AotCompiler failed on tls_stripped.xex functions";
        return false;
      }
      archive.functions.push_back(aot_smain.function);
      archive.functions.push_back(aot_sping.function);

      std::vector<std::uint8_t> xlaot_bytes;
      if (cpu::aot::SerializeArchive(archive, xlaot_bytes) != cpu::aot::AotFormatStatus::kOk) {
        kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
        ks.Shutdown();
        backend.Shutdown();
        *err = std::string(tier_name) + ": SerializeArchive failed";
        return false;
      }
      cpu::aot::AotArchive decoded{};
      if (cpu::aot::DeserializeArchive(xlaot_bytes, archive.xex_sha256, archive.cpu_feature_mask,
                                       decoded) != cpu::aot::AotFormatStatus::kOk) {
        kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
        ks.Shutdown();
        backend.Shutdown();
        *err = std::string(tier_name) + ": DeserializeArchive failed";
        return false;
      }
      const auto load_res = aot_loader.LoadArchive(
          decoded, cpu::aot::AotRuntimeSymbols::FromBackend(backend), backend.code_cache(),
          &mem.shadow_page_table(), &backend.symbol_table());
      if (!load_res.ok || !load_res.audit_report.IsClean() ||
          load_res.loaded_function_count != archive.functions.size()) {
        aot_loader.Unload();
        kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
        ks.Shutdown();
        backend.Shutdown();
        *err = std::string(tier_name) + ": AotLoader::LoadArchive failed: " + load_res.error;
        return false;
      }
      for (const auto& fn : archive.functions) {
        void* const entry = aot_loader.LookupAotEntry(fn.guest_addr);
        if (entry == nullptr || backend.code_cache().LookupCompiledEntry(fn.guest_addr) != entry) {
          aot_loader.Unload();
          kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
          ks.Shutdown();
          backend.Shutdown();
          *err = std::string(tier_name) + ": .xlaot entry did not bind at " +
                 FormatHex32(fn.guest_addr);
          return false;
        }
      }
    }

    // Run DLL attach, XexLoadImageFromMemory, XexGetProcedureAddress, dynamic KeTlsAlloc,
    // 2-thread isolated per-module TLS execution, nested cross-module .pdata RtlUnwind, and
    // XexUnloadImage inside real XHostThread guest threads!
    std::uint32_t stripped_tls_idx = 0U;
    std::uint32_t dyn_slot = 0U;
    std::uint32_t proc_flags = 0U;
    std::uint32_t attach_order_word = 0U;
    std::uint32_t stripped_ping_ret = 0U;
    std::uint32_t detach_log_word = 0U;
    bool workload_ok = true;
    std::string workload_err;

    auto make_hle_ctx = [&](std::initializer_list<std::uint64_t> args) {
      cpu::ppc::PPCContext ctx{};
      ctx.virtual_membase = mem.virtual_membase();
      ctx.physical_membase = mem.physical_ram_backing_rw();
      ctx.dirty_table_base = mem.dirty_table_base();
      ctx.kernel_state = &ks;
      std::size_t idx = 0U;
      for (const std::uint64_t a : args) {
        ctx.r[3U + idx] = a;
        ++idx;
      }
      return ctx;
    };

    // Main guest driver thread: exercises XexLoadImage + XexLoadImageFromMemory +
    // XexGetProcedureAddress (ordinal & ANSI name) + nested cross-module .pdata RtlUnwind!
    std::uint32_t stripped_handle = 0U;
    auto driver_thr = kernel::MakeObject<kernel::XHostThread>(
        &ks, "s10-golden-driver", [&](kernel::XHostThread& self) -> std::uint32_t {
          // 1. XexLoadImage("math_helper.xex") invokes TlsCallback(0x11) -> DllMain(0x31).
          auto c1 = make_hle_ctx({str_math_name_va, 0x8U, 0U, out_handle_math_va});
          kernel::xboxkrnl::XexLoadImage(ks, c1);
          const auto math_handle = mem.Read<std::uint32_t>(out_handle_math_va);
          if (static_cast<std::uint32_t>(c1.r[3]) != kernel::x_status_success ||
              math_handle == 0U) {
            workload_ok = false;
            workload_err = "XexLoadImage(math_helper.xex) failed";
            return 1U;
          }

          // 2. XexLoadImageFromMemory("tls_stripped.xex") invokes StrippedDllMain(0x51) and
          //    assigns fresh negative-offset TLS slot 2 despite stripped PE DataDirectory[9]!
          auto c2 =
              make_hle_ctx({stripped_buf_va, static_cast<std::uint32_t>(stripped_dll_xex.size()),
                            str_stripped_name_va, 0x8U, 0U, out_handle_stripped_va});
          kernel::xboxkrnl::XexLoadImageFromMemory(ks, c2);
          stripped_handle = mem.Read<std::uint32_t>(out_handle_stripped_va);
          kernel::XexModule* stripped_mod = ks.module_manager().FindModule("tls_stripped.xex");
          if (static_cast<std::uint32_t>(c2.r[3]) != kernel::x_status_success ||
              stripped_handle == 0U || stripped_mod == nullptr ||
              stripped_mod->tls_index_guest_addr() != 0U) {
            workload_ok = false;
            workload_err = "XexLoadImageFromMemory(tls_stripped.xex) failed";
            return 1U;
          }
          stripped_tls_idx = ks.GetOrAssignModuleTlsIndex(stripped_mod);
          dyn_slot = ks.tls_allocator().AllocateSlot();

          const auto attach_cnt = mem.Read<std::uint32_t>(k_attach_log_va + 0U);
          attach_order_word = ((attach_cnt & 0xFFU) << 24U) |
                              ((mem.Read<std::uint32_t>(k_attach_log_va + 4U) & 0xFFU) << 16U) |
                              ((mem.Read<std::uint32_t>(k_attach_log_va + 8U) & 0xFFU) << 8U) |
                              (mem.Read<std::uint32_t>(k_attach_log_va + 12U) & 0xFFU);

          // 3. XexGetProcedureAddress(handle, ordinal_or_name, out_addr) across both DLLs.
          auto check_proc = [&](std::uint32_t h, std::uint32_t ord, std::uint32_t name_va,
                                std::uint32_t expected_va) -> bool {
            mem.Write<std::uint32_t>(out_proc_va, 0U);
            auto cp_ctx = make_hle_ctx({h, (name_va != 0U) ? name_va : ord, out_proc_va});
            kernel::xboxkrnl::XexGetProcedureAddress(ks, cp_ctx);
            return static_cast<std::uint32_t>(cp_ctx.r[3]) == kernel::x_status_success &&
                   mem.Read<std::uint32_t>(out_proc_va) == expected_va;
          };
          if (check_proc(math_handle, 1U, 0U, k_dll_base + 0x1100U)) {
            proc_flags |= 1U;
          }
          if (check_proc(math_handle, 0U, str_exp_add_va, k_dll_base + 0x1100U)) {
            proc_flags |= 2U;
          }
          if (check_proc(math_handle, 2U, 0U, k_dll_base + 0x1200U)) {
            proc_flags |= 4U;
          }
          if (check_proc(stripped_handle, 1U, 0U, k_stripped_base + 0x1100U)) {
            proc_flags |= 8U;
          }
          if (check_proc(stripped_handle, 0U, str_exp_ping_va, k_stripped_base + 0x1100U)) {
            proc_flags |= 16U;
          }
          stripped_ping_ret =
              static_cast<std::uint32_t>(self.ExecuteGuestCallback(k_stripped_base + 0x1100U));

          // 4. Nested cross-module .pdata SEH RtlUnwind:
          //    default.xex::outer_seh_entry -> default.xex::middle_seh_frame (.pdata)
          //      -> math_helper.xex::MathTriggerUnwind (.pdata) -> xboxkrnl.exe!RtlUnwind
          (void)self.ExecuteGuestCallback(k_exe_base + 0x1100U, k_unwind_log_va);
          return 0U;
        });
    if (!driver_thr->Create(/*register_in_kernel=*/true)) {
      aot_loader.Unload();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to create driver XHostThread";
      return false;
    }
    driver_thr->Join();
    if (!workload_ok) {
      aot_loader.Unload();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": " + workload_err;
      return false;
    }

    // 5. Two concurrent guest threads verifying per-module KPCR+0x00 & negative-offset TLS
    //    isolation across default.xex, math_helper.xex (slot 1), tls_stripped.xex (slot 2),
    //    and dynamic KeTlsAlloc (slot 3)!
    std::promise<void> t0_done_mutate;
    std::promise<void> t1_done_mutate;
    auto t0_mut_f = t0_done_mutate.get_future();
    auto t1_mut_f = t1_done_mutate.get_future();
    std::atomic<bool> tls_iso_ok{true};

    auto run_tls_thread =
        [&](std::uint32_t tid_idx, std::uint32_t out_va, std::uint32_t dyn_val,
            std::promise<void>& my_done,
            std::future<void>& peer_done) -> kernel::ObjectRef<kernel::XHostThread> {
      return kernel::MakeObject<kernel::XHostThread>(
          &ks, tid_idx == 0U ? "s10-tls-t0" : "s10-tls-t1",
          [&, tid_idx, out_va, dyn_val](kernel::XHostThread& self) -> std::uint32_t {
            if (!self.SetTlsValue(dyn_slot, dyn_val)) {
              tls_iso_ok.store(false, std::memory_order_release);
            }
            (void)self.ExecuteGuestCallback(k_exe_base + 0x1000U, tid_idx, out_va, dyn_slot,
                                            stripped_tls_idx);
            my_done.set_value();
            peer_done.wait();
            // After peer thread mutated its own default.xex + math_helper.xex TLS, verify ours
            // remained 100% isolated!
            const auto my_tls_base = mem.Read<std::uint32_t>(self.kpcr_guest_addr());
            const auto my_def_tls2 = mem.Read<std::uint32_t>(my_tls_base + 8U);
            const auto my_math_ptr = mem.Read<std::uint32_t>(my_tls_base - 4U);
            const auto my_math_tls0 = mem.Read<std::uint32_t>(my_math_ptr);
            const std::uint32_t expected_def_tls2 = 0xA0001234U | (tid_idx << 16U);
            const std::uint32_t expected_math_tls0 = 0xAABB0001U + tid_idx + 1U;
            if (my_def_tls2 != expected_def_tls2 || my_math_tls0 != expected_math_tls0 ||
                self.GetTlsValue(dyn_slot) != dyn_val) {
              tls_iso_ok.store(false, std::memory_order_release);
            }
            return 0U;
          });
    };

    auto t0 = run_tls_thread(0U, out_t0_va, 0x3000BEEFU, t0_done_mutate, t1_mut_f);
    auto t1 = run_tls_thread(1U, out_t1_va, 0x3001CAFEU, t1_done_mutate, t0_mut_f);
    const bool t0_ok = t0->Create(/*register_in_kernel=*/true);
    const bool t1_ok = t0_ok && t1->Create(/*register_in_kernel=*/true);
    if (!t0_ok || !t1_ok) {
      if (t0_ok) {
        t1_done_mutate.set_value();
        t0->Join();
      }
      if (t1_ok) {
        t0_done_mutate.set_value();
        t1->Join();
      }
      aot_loader.Unload();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to create TLS isolation worker threads";
      return false;
    }
    t0->Join();
    t1->Join();

    // 6. Detach tls_stripped.xex via XexUnloadImage (verifying DLL_PROCESS_DETACH callback 0x50).
    auto unload_thr = kernel::MakeObject<kernel::XHostThread>(
        &ks, "s10-golden-unload", [&](kernel::XHostThread& /*self*/) -> std::uint32_t {
          auto cu = make_hle_ctx({stripped_handle});
          kernel::xboxkrnl::XexUnloadImage(ks, cu);
          const auto cnt = mem.Read<std::uint32_t>(k_attach_log_va + 0U);
          if (cnt >= 4U) {
            detach_log_word = mem.Read<std::uint32_t>(k_attach_log_va + (cnt * 4U));
          }
          return 0U;
        });
    if (!unload_thr->Create(/*register_in_kernel=*/true)) {
      aot_loader.Unload();
      kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
      ks.Shutdown();
      backend.Shutdown();
      *err = std::string(tier_name) + ": failed to create unload thread";
      return false;
    }
    unload_thr->Join();

    const auto t0_def0 = mem.Read<std::uint32_t>(out_t0_va + 0U);
    const auto t0_def2 = mem.Read<std::uint32_t>(out_t0_va + 4U);
    const auto t0_dyn = mem.Read<std::uint32_t>(out_t0_va + 8U);
    const auto t0_strip = mem.Read<std::uint32_t>(out_t0_va + 12U);
    const auto t0_math = mem.Read<std::uint32_t>(out_t0_va + 16U);

    const auto t1_def2 = mem.Read<std::uint32_t>(out_t1_va + 4U);
    const auto t1_dyn = mem.Read<std::uint32_t>(out_t1_va + 8U);
    const auto t1_math = mem.Read<std::uint32_t>(out_t1_va + 16U);

    const auto seh_cnt = mem.Read<std::uint32_t>(k_unwind_log_va + 0x00U);
    const auto inner_flags = mem.Read<std::uint32_t>(k_unwind_log_va + 0x04U);
    const auto inner_data = mem.Read<std::uint32_t>(k_unwind_log_va + 0x08U);
    const auto inner_base = mem.Read<std::uint32_t>(k_unwind_log_va + 0x0CU);
    const auto outer_flags = mem.Read<std::uint32_t>(k_unwind_log_va + 0x10U);
    const auto outer_data = mem.Read<std::uint32_t>(k_unwind_log_va + 0x14U);
    const auto outer_base = mem.Read<std::uint32_t>(k_unwind_log_va + 0x18U);
    const auto seh_ret = mem.Read<std::uint32_t>(k_unwind_log_va + 0x40U);
    const auto seh_r30 = mem.Read<std::uint32_t>(k_unwind_log_va + 0x44U);
    const auto seh_r31 = mem.Read<std::uint32_t>(k_unwind_log_va + 0x48U);
    const auto seh_sp_delta = mem.Read<std::uint32_t>(k_unwind_log_va + 0x4CU);

    const std::uint64_t gameplay_wx = use_tier2_aot ? aot_loader.gameplay_wx_toggles() : 0U;
    const bool t1_audit_clean =
        use_tier2_aot || backend.code_cache().AuditAllCommittedCode().IsClean();

    // Release thread refs before checking ActiveHandleCount() == 0 and tearing down!
    driver_thr.Reset();
    t0.Reset();
    t1.Reset();
    unload_thr.Reset();
    const auto active_handles = static_cast<std::uint32_t>(ks.object_table().ActiveHandleCount());

    aot_loader.Unload();
    kernel::xboxkrnl::ShutdownXboxkrnlExports(ks);
    ks.Shutdown();
    backend.Shutdown();

    if (!tls_iso_ok.load(std::memory_order_acquire)) {
      *err = std::string(tier_name) + ": cross-thread or cross-module TLS isolation violated";
      return false;
    }
    if (!t1_audit_clean) {
      *err = std::string(tier_name) + ": A64CodeCache audit failed";
      return false;
    }
    if (use_tier2_aot && gameplay_wx != 0U) {
      *err = "Tier-2 .xlaot execution triggered non-zero gameplay MAP_JIT W^X toggles";
      return false;
    }

    const std::array<std::uint32_t, 4U> tail_words = {
        inner_data,
        outer_data,
        detach_log_word,
        active_handles,
    };
    const std::uint32_t tail_crc = ComputeBigEndianWordsCrc32(tail_words);

    *out_results = {
        imp_counts,
        ((math_tls_idx & 0xFFFFU) << 16U) | ((stripped_tls_idx & 0xFFU) << 8U) |
            (ro_preserved ? 1U : 0U),
        ((dyn_slot & 0xFFFFU) << 16U) | (proc_flags & 0xFFFFU),
        attach_order_word,
        stripped_ping_ret,
        t0_def0,
        t0_def2,
        t0_dyn,
        t0_strip,
        t0_math,
        t1_def2,
        t1_dyn,
        t1_math,
        seh_ret,
        seh_r30,
        seh_r31,
        ((seh_cnt & 0xFFFFU) << 16U) | (seh_sp_delta & 0xFFFFU),
        ((inner_flags & 0xFFFFU) << 16U) | ((inner_base >> 16U) & 0xFFFFU),
        ((outer_flags & 0xFFFFU) << 16U) | ((outer_base >> 16U) & 0xFFFFU),
        tail_crc,
    };
    return true;
  };

  // --- Tier-1 Baseline MAP_JIT Execution ---
  std::array<std::uint32_t, 20U> tier1_results{};
  if (!run_kernel_tier(/*use_tier2_aot=*/false, "Tier-1 JIT", &tier1_results)) {
    return false;
  }

  // --- Tier-2 Optimizing .xlaot AOT Parity Execution ---
  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_checked = true;
    suite_res->tier2_aot_parity_passed = false;
  }
  std::array<std::uint32_t, 20U> tier2_results{};
  if (!run_kernel_tier(/*use_tier2_aot=*/true, "Tier-2 .xlaot AOT", &tier2_results)) {
    return false;
  }

  const std::uint32_t tier1_crc = ComputeBigEndianWordsCrc32(tier1_results);
  const std::uint32_t tier2_crc = ComputeBigEndianWordsCrc32(tier2_results);
  if (tier2_results != tier1_results || tier2_crc != tier1_crc) {
    *err = "Tier-1 JIT vs Tier-2 .xlaot AOT CRC32 parity mismatch on hw_krnl_dll_tls_seh (Tier-1=" +
           FormatHex32(tier1_crc) + ", Tier-2=" + FormatHex32(tier2_crc) + ")";
    return false;
  }
  if (suite_res != nullptr) {
    suite_res->tier2_aot_parity_passed = true;
  }

  out_words->assign(tier1_results.begin(), tier1_results.end());
  return true;
}

[[nodiscard]] HwGoldenSuiteResult ExecuteSingleHwSuite(std::string_view suite_id,
                                                       const HwGoldenVerifyOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  HwGoldenSuiteResult res{};
  res.suite_id = std::string(suite_id);
  const fs::path manifest_path = options.fixtures_dir / (std::string(suite_id) + ".golden.toml");
  res.manifest_path = manifest_path.string();

  std::error_code ec;
  if (!fs::is_regular_file(manifest_path, ec)) {
    res.error_message = "Manifest file not found: " + manifest_path.string();
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  toml::table tbl;
  try {
    tbl = toml::parse_file(manifest_path.string());
  } catch (const toml::parse_error& pe) {
    res.error_message = std::string("TOML parse error: ") + std::string(pe.description());
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  const std::string manifest_id = tbl["suite_id"].value_or(std::string{});
  if (manifest_id != suite_id) {
    res.error_message =
        "Manifest suite_id '" + manifest_id + "' does not match '" + std::string(suite_id) + "'";
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  res.subsystem = tbl["subsystem"].value_or(std::string{"unknown"});
  res.description = tbl["description"].value_or(std::string{});

  std::string err;
  if (!ParseRequiredU32(tbl, "output_word_count", &res.output_word_count, &err) ||
      !ParseRequiredU32(tbl, "expected_crc32", &res.expected_crc32, &err)) {
    res.error_message = err;
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  std::vector<std::uint32_t> actual_words;
  bool run_ok = false;
  if (suite_id == "hw_vmx128_d3d_pack") {
    run_ok = RunSuiteVmx128D3dPack(tbl, &res, &actual_words, &err);
  } else if (suite_id == "hw_ppc_llsc_mem") {
    run_ok = RunSuitePpcLlscMem(tbl, &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_edram_alias") {
    run_ok = RunSuiteXenosEdramAlias(tbl, options.try_live_metal4, options.require_live_metal4,
                                     &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_msaa_centroid") {
    run_ok = RunSuiteXenosMsaaCentroid(tbl, options.try_live_metal4, options.require_live_metal4,
                                       &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_alu_cube_kill") {
    run_ok = RunSuiteXenosAluCubeKill(tbl, options.try_live_metal4, options.require_live_metal4,
                                      &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_memexport_tess") {
    run_ok = RunSuiteXenosMemexportTess(tbl, options.try_live_metal4, options.require_live_metal4,
                                        &res, &actual_words, &err);
  } else if (suite_id == "hw_xma2_loop_straddle") {
    run_ok = RunSuiteXma2LoopStraddle(tbl, &actual_words, &err);
  } else if (suite_id == "hw_xenos_tess_patches") {
    run_ok = RunSuiteXenosTessPatches(tbl, options.try_live_metal4, options.require_live_metal4,
                                      &res, &actual_words, &err);
  } else if (suite_id == "hw_xenos_cube_array_resolve") {
    run_ok = RunSuiteXenosCubeArrayResolve(tbl, options.try_live_metal4,
                                           options.require_live_metal4, &res, &actual_words, &err);
  } else if (suite_id == "hw_krnl_dll_tls_seh") {
    run_ok = RunSuiteKrnlDllTlsSeh(tbl, &res, &actual_words, &err);
  } else {
    err = "Unknown hardware golden suite '" + std::string(suite_id) + "'";
  }

  if (!run_ok) {
    res.error_message = err;
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  if (actual_words.size() != res.output_word_count) {
    res.error_message = "Output word count mismatch (expected " +
                        std::to_string(res.output_word_count) + ", got " +
                        std::to_string(actual_words.size()) + ")";
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  res.ok = true;
  res.computed_crc32 = ComputeBigEndianWordsCrc32(actual_words);

  const auto* checks_arr = tbl["checks"].as_array();
  if (checks_arr == nullptr || checks_arr->empty()) {
    res.ok = false;
    res.error_message = "Manifest contains zero [[checks]] entries";
    res.elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return res;
  }

  res.checks_total = checks_arr->size();
  for (std::size_t i = 0U; i < checks_arr->size(); ++i) {
    const auto* ctbl = (*checks_arr)[i].as_table();
    if (ctbl == nullptr) {
      res.ok = false;
      res.error_message = "Invalid table in [[checks]] at index " + std::to_string(i);
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }
    HwGoldenCaseCheck chk{};
    chk.name = (*ctbl)["name"].value_or("check_" + std::to_string(i));
    if (!ParseRequiredU32(*ctbl, "word_index", &chk.word_index, &err) ||
        !ParseRequiredU32(*ctbl, "expected", &chk.expected_u32, &err)) {
      res.ok = false;
      res.error_message = "Check '" + chk.name + "': " + err;
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }
    if (chk.word_index >= actual_words.size()) {
      res.ok = false;
      res.error_message = "Check '" + chk.name + "' word_index out of range";
      res.elapsed_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      return res;
    }
    chk.actual_u32 = actual_words[chk.word_index];
    chk.passed = (chk.actual_u32 == chk.expected_u32);
    if (chk.passed) {
      ++res.checks_passed;
    } else {
      res.failed_checks.push_back(chk);
    }
  }

  const bool crc_ok = (res.computed_crc32 == res.expected_crc32);
  const bool aot_ok = (!res.tier2_aot_parity_checked || res.tier2_aot_parity_passed);
  const bool gpu_ok = (!res.live_gpu_parity_checked || res.live_gpu_parity_passed);
  res.passed = res.ok && (res.checks_passed == res.checks_total) && crc_ok && aot_ok && gpu_ok;
  if (!res.passed && res.error_message.empty()) {
    if (!res.failed_checks.empty()) {
      const auto& f0 = res.failed_checks.front();
      res.error_message = "Check '" + f0.name + "' (word[" + std::to_string(f0.word_index) +
                          "]) expected " + FormatHex32(f0.expected_u32) + ", got " +
                          FormatHex32(f0.actual_u32);
    } else if (!crc_ok) {
      res.error_message = "Golden CRC32 mismatch: expected " + FormatHex32(res.expected_crc32) +
                          ", computed " + FormatHex32(res.computed_crc32);
    }
  }

  res.elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return res;
}

}  // namespace

std::span<const std::string_view> HwGoldenVerifier::CanonicalSuiteIds() noexcept {
  return k_canonical_hw_golden_suites;
}

HwGoldenVerifySummary HwGoldenVerifier::Verify(const HwGoldenVerifyOptions& options) {
  const auto t0 = std::chrono::steady_clock::now();
  HwGoldenVerifySummary summary{};
  summary.fixtures_dir = options.fixtures_dir.string();

  std::error_code ec;
  if (!fs::is_directory(options.fixtures_dir, ec)) {
    summary.ok = false;
    summary.passed = false;
    summary.error_message = "Fixtures directory not found: " + options.fixtures_dir.string();
    return summary;
  }

  std::vector<std::string_view> selected;
  if (options.suite_filter.empty() || EqualsIgnoreCaseAscii(options.suite_filter, "all")) {
    selected.assign(k_canonical_hw_golden_suites.begin(), k_canonical_hw_golden_suites.end());
  } else {
    for (const std::string_view id : k_canonical_hw_golden_suites) {
      if (EqualsIgnoreCaseAscii(id, options.suite_filter)) {
        selected.push_back(id);
        break;
      }
    }
    if (selected.empty()) {
      summary.ok = false;
      summary.passed = false;
      summary.error_message = "Unknown suite '" + options.suite_filter + "'";
      return summary;
    }
  }

  summary.ok = true;
  summary.suites_requested = selected.size();
  summary.suites.reserve(selected.size());

  for (const std::string_view id : selected) {
    HwGoldenSuiteResult r = ExecuteSingleHwSuite(id, options);
    if (r.passed) {
      ++summary.suites_passed;
    } else {
      ++summary.suites_failed;
    }
    summary.suites.push_back(std::move(r));
  }

  summary.passed = summary.ok && (summary.suites_failed == 0U) &&
                   (summary.suites_passed == summary.suites_requested);
  summary.total_elapsed_ms =
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return summary;
}

std::string HwGoldenVerifier::FormatTableReport(const HwGoldenVerifySummary& summary) {
  std::ostringstream os;
  os << "Xello Clean-Room Hardware Micro-Test ROM & Golden Verification (BSD-3-Clause)\n";
  os << "Fixtures: " << summary.fixtures_dir << "\n";
  if (!summary.ok) {
    os << "ERROR: " << summary.error_message << "\n";
    return os.str();
  }

  os << "+------------------------------+--------------------------+---------+------------+--------"
        "----"
        "+---------+--------+\n";
  os << "| Suite                        | Subsystem                | Checks  | Exp CRC32  | Cmp "
        "CRC32  "
        "| Time ms | Status |\n";
  os << "+------------------------------+--------------------------+---------+------------+--------"
        "----"
        "+---------+--------+\n";
  for (const auto& s : summary.suites) {
    std::string checks_col = std::to_string(s.checks_passed) + "/" + std::to_string(s.checks_total);
    std::string sub = s.subsystem;
    if (sub.size() > 24U) {
      sub.resize(24U);
    }
    os << "| " << std::left << std::setw(28) << s.suite_id << " | " << std::setw(24) << sub << " | "
       << std::right << std::setw(7) << checks_col << " | " << std::setw(10)
       << FormatHex32(s.expected_crc32) << " | " << std::setw(10) << FormatHex32(s.computed_crc32)
       << " | " << std::setw(7) << std::fixed << std::setprecision(2) << s.elapsed_ms << " | "
       << std::left << std::setw(6) << (s.passed ? "PASS" : "FAIL") << " |\n";
  }
  os << "+------------------------------+--------------------------+---------+------------+--------"
        "----"
        "+---------+--------+\n";
  os << "Result: " << summary.suites_passed << "/" << summary.suites_requested << " suites "
     << (summary.passed ? "PASSED" : "FAILED") << " in " << std::fixed << std::setprecision(2)
     << summary.total_elapsed_ms << " ms\n";

  std::size_t aot_checked = 0U;
  std::size_t aot_passed = 0U;
  std::size_t gpu_checked = 0U;
  std::size_t gpu_passed = 0U;
  std::size_t gpu_skipped = 0U;
  for (const auto& s : summary.suites) {
    if (s.tier2_aot_parity_checked) {
      ++aot_checked;
      if (s.tier2_aot_parity_passed) {
        ++aot_passed;
      }
    }
    if (s.live_gpu_parity_checked) {
      ++gpu_checked;
      if (s.live_gpu_parity_passed) {
        ++gpu_passed;
      }
    } else if (s.suite_id.starts_with("hw_xenos_")) {
      ++gpu_skipped;
    }
  }
  if (aot_checked > 0U || gpu_checked > 0U || gpu_skipped > 0U) {
    os << "Parity:";
    if (aot_checked > 0U) {
      os << " Tier-2 .xlaot AOT " << aot_passed << "/" << aot_checked
         << (aot_passed == aot_checked ? " PASS" : " FAIL");
    }
    if (gpu_checked > 0U) {
      os << (aot_checked > 0U ? " |" : "") << " Live Metal 4.1 PM4 " << gpu_passed << "/"
         << gpu_checked << (gpu_passed == gpu_checked ? " PASS" : " FAIL");
    }
    if (gpu_skipped > 0U) {
      os << ((aot_checked > 0U || gpu_checked > 0U) ? " |" : "") << " " << gpu_skipped
         << " GPU suites (NullGraphicsSystem — GPU draw verification skipped)";
    }
    os << "\n";
  }

  for (const auto& s : summary.suites) {
    if (s.suite_id.starts_with("hw_xenos_") && !s.live_gpu_parity_checked) {
      os << "  [SKIP-GPU] " << s.suite_id
         << " (NullGraphicsSystem — GPU draw verification skipped)\n";
    }
  }

  for (const auto& s : summary.suites) {
    if (!s.passed && !s.error_message.empty()) {
      os << "  [FAIL] " << s.suite_id << ": " << s.error_message << "\n";
      for (const auto& fc : s.failed_checks) {
        os << "         word[" << fc.word_index << "] " << fc.name << ": expected "
           << FormatHex32(fc.expected_u32) << ", got " << FormatHex32(fc.actual_u32) << "\n";
      }
    }
  }
  return os.str();
}

std::string HwGoldenVerifier::SerializeJsonReport(const HwGoldenVerifySummary& summary) {
  std::ostringstream os;
  os << std::fixed << std::setprecision(2);
  os << "{\n"
     << R"(  "ok": )" << (summary.ok ? "true" : "false") << ",\n"
     << R"(  "passed": )" << (summary.passed ? "true" : "false") << ",\n"
     << R"(  "fixtures_dir": ")" << JsonEscape(summary.fixtures_dir) << "\",\n"
     << R"(  "suites_requested": )" << summary.suites_requested << ",\n"
     << R"(  "suites_passed": )" << summary.suites_passed << ",\n"
     << R"(  "suites_failed": )" << summary.suites_failed << ",\n"
     << R"(  "total_elapsed_ms": )" << summary.total_elapsed_ms;
  if (!summary.error_message.empty()) {
    os << ",\n" << R"(  "error_message": ")" << JsonEscape(summary.error_message) << "\"";
  }
  os << ",\n  \"suites\": [\n";
  for (std::size_t i = 0U; i < summary.suites.size(); ++i) {
    const auto& s = summary.suites[i];
    os << "    {\n"
       << R"(      "suite_id": ")" << JsonEscape(s.suite_id) << "\",\n"
       << R"(      "manifest_path": ")" << JsonEscape(s.manifest_path) << "\",\n"
       << R"(      "subsystem": ")" << JsonEscape(s.subsystem) << "\",\n"
       << R"(      "description": ")" << JsonEscape(s.description) << "\",\n"
       << R"(      "ok": )" << (s.ok ? "true" : "false") << ",\n"
       << R"(      "passed": )" << (s.passed ? "true" : "false") << ",\n"
       << R"(      "output_word_count": )" << s.output_word_count << ",\n"
       << R"(      "expected_crc32": ")" << FormatHex32(s.expected_crc32) << "\",\n"
       << R"(      "computed_crc32": ")" << FormatHex32(s.computed_crc32) << "\",\n"
       << R"(      "checks_passed": )" << s.checks_passed << ",\n"
       << R"(      "checks_total": )" << s.checks_total << ",\n"
       << R"(      "tier2_aot_parity_checked": )" << (s.tier2_aot_parity_checked ? "true" : "false")
       << ",\n"
       << R"(      "tier2_aot_parity_passed": )" << (s.tier2_aot_parity_passed ? "true" : "false")
       << ",\n"
       << R"(      "live_gpu_parity_checked": )" << (s.live_gpu_parity_checked ? "true" : "false")
       << ",\n"
       << R"(      "live_gpu_parity_passed": )" << (s.live_gpu_parity_passed ? "true" : "false")
       << ",\n";
    if (s.live_gpu_parity_checked && s.live_gpu_crc32 != 0U) {
      os << R"(      "live_gpu_crc32": ")" << FormatHex32(s.live_gpu_crc32) << "\",\n";
    }
    os << R"(      "elapsed_ms": )" << s.elapsed_ms;
    if (!s.error_message.empty()) {
      os << ",\n" << R"(      "error_message": ")" << JsonEscape(s.error_message) << "\"";
    }
    os << "\n    }" << ((i + 1U < summary.suites.size()) ? "," : "") << "\n";
  }
  os << "  ]\n}\n";
  return os.str();
}

}  // namespace xello::runtime
