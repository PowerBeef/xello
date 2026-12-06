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

// =============================================================================
// Phase 8: Tier-1 JIT vs Tier-2 AOT Benchmark & Full-Soak Compatibility Stage
// =============================================================================

namespace phase8_cli {

constexpr std::uint32_t k_aot_bench_addr = 0x82050000U;
constexpr std::uint64_t k_aot_bench_inner_iters = 100000ULL;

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

}  // namespace phase8_cli

}  // namespace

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

int RunBenchmarkAot(std::string_view mode, std::uint32_t batches,
                    const xello::memory::MemoryConfig& mem_cfg) {
  using namespace phase8_cli;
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

int RunGamesDirFullSoak(const fs::path& games_dir, bool full_mode,
                        const std::optional<fs::path>& report_json,
                        const std::optional<fs::path>& baseline_dir,
                        const xello::memory::MemoryConfig& mem_config,
                        const xello::kernel::XexKeyRing& key_ring) {
  using namespace phase8_cli;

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

}  // namespace xello::cli
