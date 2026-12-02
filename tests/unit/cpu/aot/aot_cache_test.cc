// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/aot/aot_cache_manager.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/aot/cfg_profiler.h"
#include "xello/cpu/aot/module_info.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <pthread/qos.h>
#include <thread>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::aot;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;

// ============================================================================
// Xenon PPC64 + VMX128 Mini-Assembler Helpers
// ============================================================================

constexpr std::uint32_t k_blr = 0x4E800020U;
constexpr std::uint32_t k_bctrl = 0x4E800421U;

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

constexpr std::uint32_t EncB(std::int32_t rel_bytes, bool aa = false, bool lk = false) noexcept {
  return (18U << 26U) | (static_cast<std::uint32_t>(rel_bytes) & 0x03FFFFFCU) | (aa ? 2U : 0U) |
         (lk ? 1U : 0U);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes,
                              bool aa = false, bool lk = false) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU) | (aa ? 2U : 0U) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncSpr(std::uint32_t reg, std::uint32_t spr, std::uint32_t xo) noexcept {
  const std::uint32_t lo5 = spr & 0x1FU;
  const std::uint32_t hi5 = (spr >> 5U) & 0x1FU;
  return (31U << 26U) | ((reg & 0x1FU) << 21U) | (lo5 << 16U) | (hi5 << 11U) |
         ((xo & 0x3FFU) << 1U);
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
         ((static_cast<std::uint32_t>(perm) & 0xE0U) << 1U) |
         ((static_cast<std::uint32_t>(perm) & 0x1FU) << 16U) | 0x210U;
}

// Common PPC instructions
constexpr std::uint32_t PpcAddi(std::uint32_t rt, std::uint32_t ra, std::int32_t imm) noexcept {
  return EncD(14U, rt, ra, imm);
}
constexpr std::uint32_t PpcAdd(std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                               bool rc = false) noexcept {
  return EncXo(rt, ra, rb, 266U, false, rc);
}
constexpr std::uint32_t PpcSubf(std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                                bool rc = false) noexcept {
  return EncXo(rt, ra, rb, 40U, false, rc);
}
constexpr std::uint32_t PpcMullw(std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                                 bool rc = false) noexcept {
  return EncXo(rt, ra, rb, 235U, false, rc);
}
constexpr std::uint32_t PpcXor(std::uint32_t ra, std::uint32_t rs, std::uint32_t rb,
                               bool rc = false) noexcept {
  return EncX(31U, rs, ra, rb, 316U, rc);
}
constexpr std::uint32_t PpcCmpwi(std::uint32_t bf, std::uint32_t ra, std::int32_t imm) noexcept {
  return EncD(11U, (bf & 7U) << 2U, ra, imm);
}
constexpr std::uint32_t PpcMtctr(std::uint32_t rs) noexcept {
  return EncSpr(rs, 9U, 467U);
}
constexpr std::uint32_t PpcMflr(std::uint32_t rt) noexcept {
  return EncSpr(rt, 8U, 339U);
}
constexpr std::uint32_t PpcMtlr(std::uint32_t rs) noexcept {
  return EncSpr(rs, 8U, 467U);
}
// Vector float add: vaddfp vd, va, vb (opcode 4, xo=10)
constexpr std::uint32_t PpcVaddfp(std::uint32_t vd, std::uint32_t va, std::uint32_t vb) noexcept {
  return EncVx(vd, va, vb, 10U);
}
// Vector float multiply-add: vmaddfp vd, va, vc, vb (opcode 4, xo=46): vd = va * vc + vb
constexpr std::uint32_t PpcVmaddfp(std::uint32_t vd, std::uint32_t va, std::uint32_t vc,
                                   std::uint32_t vb) noexcept {
  return EncVa(vd, va, vb, vc, 46U);
}
// VMX128 4D dot product: vdot4fp128 vd, va, vb (opcode 5, xop=0x110)
constexpr std::uint32_t PpcVdot4fp128(std::uint32_t vd, std::uint32_t va,
                                      std::uint32_t vb) noexcept {
  return EncVx128P5(vd, va, vb, 0x110U);
}

struct ScopedTempDir {
  std::filesystem::path path;
  explicit ScopedTempDir(std::string_view tag) {
    const auto stamp =
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    path = std::filesystem::temp_directory_path() /
           ("xello_aot_test_" + std::string(tag) + "_" + std::to_string(stamp));
    std::filesystem::create_directories(path);
  }
  ~ScopedTempDir() {
    std::error_code ec;
    std::filesystem::remove_all(path, ec);
  }
};

struct TestBackendEnv {
  Memory mem;
  A64Backend backend;

  TestBackendEnv() {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(0x82000000U, 0x00400000U, PageAccess::kExecuteReadWrite));
    REQUIRE(mem.AllocateAt(0x70000000U, 0x00040000U, PageAccess::kReadWrite));
    A64BackendConfig cfg{};
    cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
    cfg.install_exception_handler = false;
    REQUIRE(backend.Initialize(&mem, cfg));
  }

  void WriteGuestCode(std::uint32_t addr, std::span<const std::uint32_t> words) {
    for (std::size_t i = 0U; i < words.size(); ++i) {
      mem.Write<std::uint32_t>(addr + static_cast<std::uint32_t>(i * 4U), words[i]);
    }
  }
};

std::array<std::uint8_t, 32> MakeTestXexSha256(std::uint8_t seed) {
  std::array<std::uint8_t, 32> buf{};
  for (std::size_t i = 0U; i < buf.size(); ++i) {
    buf[i] = static_cast<std::uint8_t>((seed + i * 17U) & 0xFFU);
  }
  return ComputeSha256(buf);
}

}  // namespace

// ============================================================================
// 1. Module Info & CfgProfiler Tests
// ============================================================================

TEST_CASE("xello-cpu-aot module info and CfgProfiler hotness & indirect targets", "[aot]") {
  REQUIRE(ModuleName() == "xello-cpu-aot");

  CfgProfiler profiler(/*hot_threshold=*/64U, /*function_table_slots=*/256U,
                       /*indirect_table_slots=*/128U);
  REQUIRE(profiler.HotThreshold() == 64U);
  REQUIRE(profiler.RecordFunctionEntry(0U) == 0U);

  // Register XEX2 .pdata bounds.
  const std::array<PdataFunctionRange, 3> pdata = {{
      {.start_addr = 0x82001000U, .end_addr = 0x82001100U},
      {.start_addr = 0x82002000U, .end_addr = 0x82002200U},
      {.start_addr = 0x82003000U, .end_addr = 0x82003080U},
  }};
  profiler.RegisterPdataFunctions(pdata);
  profiler.RegisterFunctionBounds(0x82001000U, 0x82001180U);  // Extended bound wins.
  REQUIRE(profiler.LookupFunctionEnd(0x82001000U) == 0x82001180U);
  REQUIRE(profiler.LookupFunctionEnd(0x82009999U) == 0U);

  // Multi-threaded lock-free entry recording.
  std::thread t1([&]() {
    for (int i = 0; i < 40; ++i) {
      (void)profiler.RecordFunctionEntry(0x82001000U);
    }
    for (int i = 0; i < 100; ++i) {
      (void)profiler.RecordFunctionEntry(0x82002000U);
    }
  });
  std::thread t2([&]() {
    for (int i = 0; i < 30; ++i) {
      (void)profiler.RecordFunctionEntry(0x82001000U);
    }
    for (int i = 0; i < 50; ++i) {
      (void)profiler.RecordFunctionEntry(0x82003000U);  // Below threshold (50 < 64)
    }
  });
  t1.join();
  t2.join();

  REQUIRE(profiler.GetExecutionCount(0x82001000U) == 70U);
  REQUIRE(profiler.GetExecutionCount(0x82002000U) == 100U);
  REQUIRE(profiler.GetExecutionCount(0x82003000U) == 50U);

  // Record > 16 distinct indirect targets at a bctr switch site inside 0x82002000 (tests both
  // lock-free inline storage and overflow merging!).
  std::vector<std::uint32_t> switch_targets;
  for (std::uint32_t i = 0U; i < 20U; ++i) {
    switch_targets.push_back(0x82002040U + i * 8U);
  }
  profiler.RecordSwitchTable(0x82002020U, switch_targets);
  // Duplicate record must be deduplicated cleanly.
  profiler.RecordIndirectTarget(0x82002020U, 0x82002040U);
  const auto observed = profiler.GetObservedIndirectTargets(0x82002020U);
  REQUIRE(observed.size() == 20U);
  REQUIRE(observed.front() == 0x82002040U);
  REQUIRE(observed.back() == 0x82002040U + 19U * 8U);

  // CollectHotCandidates returns descending frequency order, excludes below-threshold functions,
  // and attaches merged .pdata bounds + observed switch targets.
  const auto hot = profiler.CollectHotCandidates(16U);
  REQUIRE(hot.size() == 2U);
  REQUIRE(hot[0].guest_addr == 0x82002000U);
  REQUIRE(hot[0].guest_end_addr == 0x82002200U);
  REQUIRE(hot[0].execution_count == 100U);
  REQUIRE(hot[0].indirect_sites.size() == 1U);
  REQUIRE(hot[0].indirect_sites[0].site_addr == 0x82002020U);
  REQUIRE(hot[0].indirect_sites[0].targets.size() == 20U);

  REQUIRE(hot[1].guest_addr == 0x82001000U);
  REQUIRE(hot[1].guest_end_addr == 0x82001180U);
  REQUIRE(hot[1].execution_count == 70U);

  // MarkCompiled excludes from future collection; ClearCompiledMark restores eligibility.
  profiler.MarkCompiled(0x82002000U);
  REQUIRE(profiler.IsCompiled(0x82002000U));
  const auto hot_after = profiler.CollectHotCandidates(16U);
  REQUIRE(hot_after.size() == 1U);
  REQUIRE(hot_after[0].guest_addr == 0x82001000U);

  const CfgProfilerStats st = profiler.Stats();
  REQUIRE(st.tracked_functions == 3U);
  REQUIRE(st.hot_functions == 2U);
  REQUIRE(st.compiled_functions == 1U);
  REQUIRE(st.tracked_indirect_sites == 1U);
  REQUIRE(st.registered_pdata_ranges == 3U);

  profiler.ClearCompiledMark(0x82002000U);
  REQUIRE_FALSE(profiler.IsCompiled(0x82002000U));
  profiler.Reset();
  REQUIRE(profiler.Stats().tracked_functions == 0U);
}

// ============================================================================
// 2. Content-Addressed .xlaot Format, zstd, SHA-256 Tamper & Mask Rejection
// ============================================================================

TEST_CASE("xello-cpu-aot .xlaot serialization, zstd compression, tamper & mismatch rejection",
          "[aot]") {
  const auto xex_hash = MakeTestXexSha256(0x42U);
  const auto wrong_xex_hash = MakeTestXexSha256(0x99U);
  const std::uint64_t cpu_mask = ComputeCpuFeatureMask(A64CpuFeatures::DetectHost());
  REQUIRE((cpu_mask & cpu_mask_bits::lse) != 0ULL);
  REQUIRE((cpu_mask & cpu_mask_bits::frintts) != 0ULL);
  REQUIRE((cpu_mask & cpu_mask_bits::dczid_bs_mask) != 0ULL);

  // Deterministic filename contract: <xex_sha256>_v<abi>_<cpu_mask>.xlaot
  const std::string fname = FormatCacheFileName(xex_hash, aot_abi_version, cpu_mask);
  REQUIRE(fname.size() == 64U + 3U + 1U + 16U + 6U);
  REQUIRE(fname.ends_with(".xlaot"));
  REQUIRE(fname.find("_v1_") == 64U);

  // Build synthetic archive with relocations & covered pages.
  AotArchive archive{};
  archive.xex_sha256 = xex_hash;
  archive.cpu_feature_mask = cpu_mask;
  archive.abi_version = aot_abi_version;
  archive.functions.push_back(AotCompiledFunction{
      .guest_addr = 0x82001000U,
      .guest_size = 32U,
      .block_hash = 0xCAFEBABE12345678ULL,
      .code_words = {0xD50324DFU, 0xD2800010U, 0xF2A00010U, 0xF2C00010U, 0xF2E00010U, 0xD65F03C0U},
      .relocations = {AotRelocation{
          .code_word_offset = 1U,
          .kind = AotRelocKind::kRelocCallExtern,
          .reg_index = 16U,
          .reserved = 0U,
          .target = 0ULL,
      }},
      .covered_guest_pages = {0x82001U},
  });

  std::vector<std::uint8_t> encoded;
  REQUIRE(SerializeArchive(archive, encoded) == AotFormatStatus::kOk);
  REQUIRE(encoded.size() >= aot_file_header_bytes);
  REQUIRE(std::memcmp(encoded.data(), aot_file_magic.data(), aot_file_magic.size()) == 0);

  // Valid round-trip deserialization.
  AotArchive decoded{};
  REQUIRE(DeserializeArchive(encoded, xex_hash, cpu_mask, decoded) == AotFormatStatus::kOk);
  REQUIRE(decoded.xex_sha256 == xex_hash);
  REQUIRE(decoded.cpu_feature_mask == cpu_mask);
  REQUIRE(decoded.functions.size() == 1U);
  REQUIRE(decoded.functions[0].code_words == archive.functions[0].code_words);
  REQUIRE(decoded.functions[0].relocations.size() == 1U);
  REQUIRE(decoded.functions[0].relocations[0].kind == AotRelocKind::kRelocCallExtern);
  REQUIRE(decoded.functions[0].covered_guest_pages == std::vector<std::uint32_t>{0x82001U});

  // 1-bit payload tamper MUST fail SHA-256 integrity verification BEFORE zstd decompress!
  {
    auto tampered = encoded;
    tampered.back() ^= 0x01U;
    AotArchive bad{};
    REQUIRE(DeserializeArchive(tampered, xex_hash, cpu_mask, bad) ==
            AotFormatStatus::kIntegrityMismatch);
  }

  // Bad magic rejection.
  {
    auto bad_magic = encoded;
    bad_magic[0] = 'Z';
    AotArchive bad{};
    REQUIRE(DeserializeArchive(bad_magic, xex_hash, cpu_mask, bad) == AotFormatStatus::kBadMagic);
  }

  // ABI version mismatch rejection.
  {
    auto bad_abi = encoded;
    bad_abi[8] = 99U;
    AotArchive bad{};
    REQUIRE(DeserializeArchive(bad_abi, xex_hash, cpu_mask, bad) == AotFormatStatus::kAbiMismatch);
  }

  // CPU feature mask mismatch rejection.
  {
    AotArchive bad{};
    REQUIRE(DeserializeArchive(encoded, xex_hash, cpu_mask ^ cpu_mask_bits::cssc, bad) ==
            AotFormatStatus::kCpuMaskMismatch);
  }

  // XEX SHA-256 mismatch rejection.
  {
    AotArchive bad{};
    REQUIRE(DeserializeArchive(encoded, wrong_xex_hash, cpu_mask, bad) ==
            AotFormatStatus::kXexHashMismatch);
  }

  // Truncated file rejection.
  {
    AotArchive bad{};
    REQUIRE(DeserializeArchive(std::span<const std::uint8_t>(encoded.data(), 32U), xex_hash,
                               cpu_mask, bad) == AotFormatStatus::kTruncatedFile);
  }

  // Atomic file write & read round-trip + missing file check.
  ScopedTempDir tmp("format");
  const auto file_path = BuildCacheFilePath(tmp.path, xex_hash, aot_abi_version, cpu_mask);
  REQUIRE(ReadArchiveFromFile(file_path, xex_hash, cpu_mask, decoded) ==
          AotFormatStatus::kNotFound);
  REQUIRE(WriteArchiveToFile(file_path, archive) == AotFormatStatus::kOk);
  REQUIRE(std::filesystem::exists(file_path));
  REQUIRE(ReadArchiveFromFile(file_path, xex_hash, cpu_mask, decoded) == AotFormatStatus::kOk);
  REQUIRE(decoded.functions.size() == 1U);
  REQUIRE(AotFormatStatusName(AotFormatStatus::kOk) == "ok");
  REQUIRE(AotFormatStatusName(AotFormatStatus::kIntegrityMismatch) == "integrity_mismatch");
}

// ============================================================================
// 3. Single-Shot MAP_JIT Warm-Boot (< 500 ms on 256+ Functions, 0 Gameplay W^X)
// ============================================================================

TEST_CASE(
    "xello-cpu-aot warm-boot loads 260 cached functions in < 500 ms with 1 warm & 0 "
    "gameplay W^X toggles",
    "[aot]") {
  TestBackendEnv env;
  const auto xex_hash = MakeTestXexSha256(0x77U);
  const std::uint64_t cpu_mask = ComputeCpuFeatureMask(env.backend.features());
  AotCompiler compiler(env.backend.features());

  AotArchive archive{};
  archive.xex_sha256 = xex_hash;
  archive.cpu_feature_mask = cpu_mask;

  constexpr std::uint32_t k_func_count = 260U;
  for (std::uint32_t i = 0U; i < k_func_count; ++i) {
    const std::uint32_t addr = 0x82000000U + i * 0x40U;
    // Each function computes r3 = (r3 + (i + 1)) * 2 + r4; blr
    const std::array<std::uint32_t, 5> code = {
        PpcAddi(5U, 3U, static_cast<std::int32_t>(i + 1U)),
        PpcAdd(5U, 5U, 5U, /*rc=*/true),  // Dead CR0 update eliminated by Tier-2!
        PpcAdd(3U, 5U, 4U, /*rc=*/false),
        PpcAddi(6U, 0U, static_cast<std::int32_t>(i)),
        k_blr,
    };
    env.WriteGuestCode(addr, code);
    AotCompileResult compiled = compiler.CompileGuestFunction(
        env.mem, addr, addr + static_cast<std::uint32_t>(code.size() * 4U));
    REQUIRE(compiled.ok);
    REQUIRE(compiled.audit_report.IsClean());
    archive.functions.push_back(std::move(compiled.function));
  }

  ScopedTempDir tmp("warm260");
  const auto cache_path = BuildCacheFilePath(tmp.path, xex_hash, aot_abi_version, cpu_mask);
  REQUIRE(WriteArchiveToFile(cache_path, archive) == AotFormatStatus::kOk);

  // Warm-boot on a fresh A64Backend instance (simulating second launch with ASLR!).
  TestBackendEnv warm_env;
  AotLoader loader;
  const AotRuntimeSymbols symbols = AotRuntimeSymbols::FromBackend(warm_env.backend);
  const AotLoadResult load_res =
      loader.LoadWarmCache(cache_path, xex_hash, cpu_mask, symbols, warm_env.backend.code_cache(),
                           &warm_env.mem.shadow_page_table(), &warm_env.backend.symbol_table());

  REQUIRE(load_res.ok);
  REQUIRE(load_res.loaded_function_count == k_func_count);
  REQUIRE(load_res.warm_boot_wx_toggles == 1ULL);
  REQUIRE(load_res.gameplay_wx_toggles == 0ULL);
  REQUIRE(loader.warm_boot_wx_toggles() == 1ULL);
  REQUIRE(loader.gameplay_wx_toggles() == 0ULL);
  REQUIRE(load_res.audit_report.IsClean());
  REQUIRE(load_res.warm_load_ms < 500.0);

  std::fprintf(stderr,
               "[aot-kpi] Warm-boot 260 functions: %.2f ms (limit < 500 ms), code=%zu B, "
               "W^X warm=%llu gameplay=%llu\n",
               load_res.warm_load_ms, load_res.total_code_bytes,
               static_cast<unsigned long long>(load_res.warm_boot_wx_toggles),
               static_cast<unsigned long long>(load_res.gameplay_wx_toggles));

  // Execute sampled AOT functions directly from warm-loaded MAP_JIT arena and verify exact math
  // + JIT symbol table mapping + 0 gameplay W^X toggles.
  for (std::uint32_t i : {0U, 17U, 128U, 259U}) {
    const std::uint32_t addr = 0x82000000U + i * 0x40U;
    void* host_ptr = warm_env.backend.code_cache().LookupCompiledEntry(addr);
    REQUIRE(host_ptr != nullptr);
    REQUIRE(loader.ContainsHostPc(reinterpret_cast<std::uintptr_t>(host_ptr)));
    const auto sym =
        warm_env.backend.symbol_table().LookupHostPc(reinterpret_cast<std::uintptr_t>(host_ptr));
    REQUIRE(sym.has_value());
    REQUIRE(sym->guest_addr == addr);
    REQUIRE(sym->module_name == "aot");

    PPCContext ctx{};
    ctx.r[3] = 100ULL;
    ctx.r[4] = 7ULL;
    REQUIRE(warm_env.backend.Execute(&ctx, addr));
    const std::uint64_t expected_r3 = ((100ULL + (i + 1ULL)) * 2ULL) + 7ULL;
    REQUIRE(ctx.r[3] == expected_r3);
    REQUIRE(ctx.r[6] == i);
  }
  REQUIRE(loader.gameplay_wx_toggles() == 0ULL);
}

// ============================================================================
// 4. 4 KiB SMC Single-Function Invalidation (Zero Gameplay W^X Toggles)
// ============================================================================

TEST_CASE(
    "xello-cpu-aot 4 KiB SMC invalidates ONLY affected functions while keeping untouched "
    "AOT functions accelerated",
    "[aot]") {
  TestBackendEnv env;
  ScopedTempDir tmp("smc");

  AotCacheConfig cfg{};
  cfg.cache_dir = tmp.path;
  cfg.enable_background_worker = false;
  cfg.auto_save_on_shutdown = false;

  AotCacheManager manager;
  REQUIRE(manager.Initialize(&env.backend, cfg));
  const auto xex_hash = MakeTestXexSha256(0xA5U);

  // Place 3 independent functions on 3 distinct 4 KiB pages + 1 direct caller->callee pair.
  constexpr std::uint32_t k_fn_a = 0x82010000U;       // Page 0x82010 (untouched)
  constexpr std::uint32_t k_fn_b = 0x82011000U;       // Page 0x82011 (will be SMC-modified!)
  constexpr std::uint32_t k_fn_c = 0x82012000U;       // Page 0x82012 (untouched)
  constexpr std::uint32_t k_fn_caller = 0x82013000U;  // Page 0x82013 (direct BL -> k_fn_b)

  const std::array<std::uint32_t, 2> code_a = {PpcAddi(3U, 0U, 111), k_blr};
  const std::array<std::uint32_t, 2> code_b_v1 = {PpcAddi(3U, 0U, 222), k_blr};
  const std::array<std::uint32_t, 2> code_c = {PpcAddi(3U, 0U, 333), k_blr};
  // Caller saves LR, calls k_fn_b (rel = 0x82011000 - 0x82013004 = -0x2004), adds 1, returns.
  const std::array<std::uint32_t, 5> code_caller = {
      PpcMflr(10U),
      EncB(static_cast<std::int32_t>(k_fn_b) - static_cast<std::int32_t>(k_fn_caller + 4U), false,
           true),
      PpcAddi(3U, 3U, 1),
      PpcMtlr(10U),
      k_blr,
  };

  env.WriteGuestCode(k_fn_a, code_a);
  env.WriteGuestCode(k_fn_b, code_b_v1);
  env.WriteGuestCode(k_fn_c, code_c);
  env.WriteGuestCode(k_fn_caller, code_caller);

  for (std::uint32_t addr : {k_fn_a, k_fn_b, k_fn_c, k_fn_caller}) {
    const std::uint32_t len = (addr == k_fn_caller) ? 20U : 8U;
    AotCompileResult c = manager.CompileFunctionSync(addr, addr + len);
    REQUIRE(c.ok);
    manager.StageCompiledFunction(std::move(c.function));
  }

  // Flush and warm-load into MAP_JIT AOT arena.
  (void)manager.TryLoadWarmCache(xex_hash);  // Sets active_cache_path_ (kNotFound initially).
  REQUIRE(manager.FlushCacheToDisk() == AotFormatStatus::kOk);
  const AotLoadResult load = manager.TryLoadWarmCache(xex_hash);
  REQUIRE(load.ok);
  REQUIRE(load.loaded_function_count == 4U);
  REQUIRE(load.warm_boot_wx_toggles == 1ULL);
  REQUIRE(load.gameplay_wx_toggles == 0ULL);

  void* const aot_ptr_a = env.backend.code_cache().LookupCompiledEntry(k_fn_a);
  void* const aot_ptr_c = env.backend.code_cache().LookupCompiledEntry(k_fn_c);
  REQUIRE(aot_ptr_a != nullptr);
  REQUIRE(aot_ptr_c != nullptr);

  // Verify initial AOT execution (including direct devirtualized BL caller -> k_fn_b!).
  {
    PPCContext ctx{};
    REQUIRE(env.backend.Execute(&ctx, k_fn_a));
    REQUIRE(ctx.r[3] == 111ULL);
    REQUIRE(env.backend.Execute(&ctx, k_fn_b));
    REQUIRE(ctx.r[3] == 222ULL);
    REQUIRE(env.backend.Execute(&ctx, k_fn_caller));
    REQUIRE(ctx.r[3] == 223ULL);
  }

  // Register Tier-1 lazy resolver for re-compiling SMC-modified code.
  env.backend.SetResolveCallback([&](std::uint32_t addr) -> void* {
    HIRBuilder builder;
    if (!PpcFrontend::TranslateFunction(env.mem, addr, 0U, builder).ok) {
      return nullptr;
    }
    const A64CompileResult res = env.backend.CompileHIR(builder.Module(), addr, "tier1_smc");
    return res.ok ? res.host_code : nullptr;
  });

  // Self-modifying code writes new instruction on page 0x82011000 (k_fn_b returns 999 instead).
  const std::array<std::uint32_t, 2> code_b_v2 = {PpcAddi(3U, 0U, 999), k_blr};
  env.WriteGuestCode(k_fn_b, code_b_v2);
  const std::size_t inv = manager.InvalidateGuestRange(k_fn_b, 4U);
  // Both k_fn_b AND its direct-branching caller k_fn_caller are safely invalidated!
  REQUIRE(inv == 2U);
  REQUIRE(manager.loader().gameplay_wx_toggles() == 0ULL);

  // Untouched functions A and C MUST remain accelerated in the exact same AOT MAP_JIT pointers!
  REQUIRE(manager.loader().LookupAotEntry(k_fn_a) == aot_ptr_a);
  REQUIRE(manager.loader().LookupAotEntry(k_fn_c) == aot_ptr_c);
  REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn_a) == aot_ptr_a);
  REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn_c) == aot_ptr_c);

  // Affected functions k_fn_b and k_fn_caller fall back cleanly to Tier-1 JIT with new code!
  REQUIRE(manager.loader().LookupAotEntry(k_fn_b) == nullptr);
  REQUIRE(manager.loader().LookupAotEntry(k_fn_caller) == nullptr);
  {
    PPCContext ctx{};
    REQUIRE(env.backend.Execute(&ctx, k_fn_b));
    REQUIRE(ctx.r[3] == 999ULL);
    REQUIRE(env.backend.Execute(&ctx, k_fn_caller));
    REQUIRE(ctx.r[3] == 1000ULL);
    // Untouched AOT functions still work cleanly.
    REQUIRE(env.backend.Execute(&ctx, k_fn_a));
    REQUIRE(ctx.r[3] == 111ULL);
    REQUIRE(env.backend.Execute(&ctx, k_fn_c));
    REQUIRE(ctx.r[3] == 333ULL);
  }
  REQUIRE(manager.loader().gameplay_wx_toggles() == 0ULL);
}

// ============================================================================
// 5. Efficiency-Core Background Worker (QOS_CLASS_UTILITY) + Reboot Persistence
// ============================================================================

TEST_CASE(
    "xello-cpu-aot background QOS_CLASS_UTILITY worker compiles hot functions and persists "
    "across warm reboot",
    "[aot]") {
  ScopedTempDir tmp("bg_worker");
  const auto xex_hash = MakeTestXexSha256(0x33U);
  constexpr std::uint32_t k_fn_addr = 0x82020000U;
  const std::array<std::uint32_t, 5> code = {
      PpcAdd(3U, 3U, 4U, /*rc=*/true),
      PpcMullw(3U, 3U, 5U, /*rc=*/false),
      PpcAddi(3U, 3U, 42),
      PpcXor(6U, 3U, 4U, /*rc=*/false),
      k_blr,
  };

  // --- Cold session: profile hot function -> background QOS_CLASS_UTILITY compile -> flush ---
  {
    TestBackendEnv cold_env;
    cold_env.WriteGuestCode(k_fn_addr, code);

    RegisterAotCVars();
    AotCacheConfig cfg = AotCacheConfig::FromCVars();
    cfg.cache_dir = tmp.path;
    cfg.hot_threshold = 8ULL;
    cfg.enable_background_worker = true;
    cfg.auto_save_on_shutdown = true;

    AotCacheManager manager;
    REQUIRE(manager.Initialize(&cold_env.backend, cfg));
    const AotLoadResult cold_load = manager.TryLoadWarmCache(xex_hash);
    REQUIRE_FALSE(cold_load.ok);
    REQUIRE(cold_load.format_status == AotFormatStatus::kNotFound);

    const std::array<PdataFunctionRange, 1> pdata = {{
        {.start_addr = k_fn_addr, .end_addr = k_fn_addr + 20U},
    }};
    manager.RegisterPdataFunctions(pdata);
    for (int i = 0; i < 10; ++i) {
      (void)manager.RecordFunctionEntry(k_fn_addr);
    }

    REQUIRE(manager.EnqueueHotFunctions(8U) == 1U);
    manager.WaitForBackgroundIdle();

    const AotCacheStats st = manager.Stats();
    REQUIRE(st.background_compiled_functions == 1U);
    REQUIRE(st.background_compile_failures == 0U);
    REQUIRE(st.worker_qos_class == QOS_CLASS_UTILITY);

    manager.Shutdown();  // Auto-flushes atomically to disk!
  }

  // --- Warm session: zero cold compile, single-shot MAP_JIT load & bit-exact execution ---
  {
    TestBackendEnv warm_env;
    AotCacheConfig cfg{};
    cfg.cache_dir = tmp.path;
    cfg.enable_background_worker = false;
    cfg.auto_save_on_shutdown = false;

    AotCacheManager manager;
    REQUIRE(manager.Initialize(&warm_env.backend, cfg));
    const AotLoadResult warm_load = manager.TryLoadWarmCache(xex_hash);
    REQUIRE(warm_load.ok);
    REQUIRE(warm_load.loaded_function_count == 1U);
    REQUIRE(warm_load.warm_boot_wx_toggles == 1ULL);
    REQUIRE(warm_load.gameplay_wx_toggles == 0ULL);

    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.r[4] = 5ULL;
    ctx.r[5] = 3ULL;
    REQUIRE(warm_env.backend.Execute(&ctx, k_fn_addr));
    REQUIRE(ctx.r[3] == 87ULL);  // (10 + 5) * 3 + 42
    REQUIRE(ctx.r[6] == (87ULL ^ 5ULL));
  }
}

// ============================================================================
// 6. Comprehensive HIR Opcode, Relocation & Bit-Exact Parity vs Tier-1 JIT
// ============================================================================

TEST_CASE(
    "xello-cpu-aot relocations (extern, resolve veneer, indirect cache, helpers) and full "
    "HIR opcode bit-exactness",
    "[aot]") {
  TestBackendEnv tier1_env;
  TestBackendEnv aot_env;

  // Register an MMIO handler at 0x7F001000 to verify kRelocHelperAddr MMIO read/write paths.
  std::uint32_t mmio_reg_t1 = 0x12345678U;
  std::uint32_t mmio_reg_aot = 0x12345678U;
  auto attach_mmio = [](Memory& mem, std::uint32_t& reg) {
    (void)mem.mmio_registry().RegisterRange(
        0x7F001000U, 0x100U, [&reg](std::uint32_t) -> std::uint32_t { return reg; },
        [&reg](std::uint32_t, std::uint32_t val) { reg = val; }, "test_mmio");
  };
  attach_mmio(tier1_env.mem, mmio_reg_t1);
  attach_mmio(aot_env.mem, mmio_reg_aot);

  // Register extern syscall handler to verify kRelocCallExtern.
  std::uint64_t last_ext_t1 = 0ULL;
  std::uint64_t last_ext_aot = 0ULL;
  tier1_env.backend.SetExternCallHandler([&](PPCContext* ctx, std::uint64_t id) {
    last_ext_t1 = id;
    ctx->r[3] += 77ULL;
  });
  aot_env.backend.SetExternCallHandler([&](PPCContext* ctx, std::uint64_t id) {
    last_ext_aot = id;
    ctx->r[3] += 77ULL;
  });

  // Build a comprehensive HIR module exercising ALU, FPU, VMX128 (dot, fma, permute, swizzle,
  // shift128, log2/exp2, pack/unpack, cr6), memory, dcbz128, atomics, reservation, clock,
  // MMIO, extern call, and unresolved external veneer call!
  auto build_comprehensive_hir = [](HIRBuilder& b) {
    b.Reset();
    b.SetFunctionName("comprehensive_aot");
    b.SetGuestRange(0x82030000U, 0x82030100U);

    // ALU + strength reduction + constant reassociation
    HIRValue* r3 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    HIRValue* r4 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    HIRValue* mul8 = b.Mul(r3, b.LoadConstantUint64(8ULL));  // Strength-reduced -> Shl 3
    HIRValue* div4 = b.Div(mul8, b.LoadConstantUint64(4ULL), /*is_unsigned=*/true);  // -> Shr 2
    HIRValue* re1 = b.Add(b.Add(div4, b.LoadConstantUint64(10ULL)), b.LoadConstantUint64(20ULL));
    HIRValue* pop = b.ZeroExtend(b.PopCount(re1), TypeName::kInt64);
    HIRValue* clz = b.ZeroExtend(b.CountLeadingZeros(re1), TypeName::kInt64);
    HIRValue* absv = b.Abs(b.Neg(r4));
    HIRValue* rot = b.RotateLeft(re1, b.LoadConstantUint8(5U));
    HIRValue* mhi = b.MulHi(r3, r4, true);
    HIRValue* adc = b.AddWithCarry(r3, r4, b.LoadConstantUint8(1U));
    HIRValue* carry = b.ZeroExtend(b.DidCarry(adc), TypeName::kInt64);
    HIRValue* bit = b.ZeroExtend(b.ExtractBit(re1, b.LoadConstantUint8(2U)), TypeName::kInt64);
    HIRValue* setb = b.SetBit(re1, b.LoadConstantUint8(1U), b.LoadConstantUint8(1U));
    HIRValue* alu_sum =
        b.Add(b.Add(b.Add(pop, clz), b.Add(absv, rot)), b.Add(b.Add(mhi, carry), b.Add(bit, setb)));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), alu_sum);

    // Scalar FPU + Convert (FEAT_FRINTTS) + Round
    HIRValue* f0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), TypeName::kFloat64);
    HIRValue* f1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat64);
    HIRValue* fma = b.FpMulAdd(f0, f1, b.LoadConstantFloat64(2.5));
    HIRValue* fsq = b.FpSqrt(b.FpAbs(fma));
    HIRValue* frnd = b.Round(fsq, RoundingMode::kToZero);
    HIRValue* f2i =
        b.Convert(frnd, TypeName::kInt64, RoundingMode::kToZero, ConvertFlags::kSaturate);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), frnd);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), f2i);

    // VMX128: VecDotProduct4, VecMulAdd, VecSwizzle, VecPermute, VecLog2, VecExp2, VecShift128,
    // VecPack/Unpack (native + D3D helper), VecCompareCr6
    HIRValue* v0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
    HIRValue* v1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
    HIRValue* vdot = b.VecDotProduct4(v0, v1);
    HIRValue* vfma = b.VecMulAdd(v0, v1, vdot, VecLaneType::kFloat32);
    HIRValue* vswz = b.VecSwizzle(vfma, 0xB1U);  // Pair swap fast path
    HIRValue* vperm = b.VecPermute(v0, v1,
                                   b.LoadConstantVec128(xello::cpu::hir::Vec128::FromBytes(
                                       {0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 6, 7, 20, 21, 22, 23})));
    HIRValue* vsh =
        b.VecShiftLeft(vperm, b.LoadConstantUint8(2U), VecLaneType::kUint8, VecShiftMode::kByte128);
    HIRValue* vlog = b.VecLog2(b.VecLoadConst(xello::cpu::hir::Vec128::SplatF32(8.0F)));
    HIRValue* vexp = b.VecExp2(vlog);
    HIRValue* vd3d_p = b.VecPack(v0, v1, PackType::kD3dColor);
    HIRValue* vd3d_u = b.VecUnpack(vd3d_p, PackType::kD3dColor);
    HIRValue* vcmp = b.VecCompareGt(v0, v1, VecLaneType::kFloat32);
    HIRValue* cr6 = b.ZeroExtend(b.VecCompareCr6(vcmp), TypeName::kInt32);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), vswz);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(3U)), vsh);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(4U)), vexp);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(5U)), vd3d_u);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfCrField(6U)), cr6);

    // Guest RAM + dcbz128 (DC ZVA) + FEAT_LSE Atomics + Reservation + MMIO + Clock + Extern
    HIRValue* buf_ea = b.LoadConstantUint32(0x70001000U);
    b.MemsetZero128(buf_ea);
    b.Store(buf_ea, b.LoadConstantUint32(10U), MemFlags::kBigEndian);
    HIRValue* old_add = b.AtomicAdd(buf_ea, b.LoadConstantUint32(5U), MemFlags::kBigEndian);
    HIRValue* old_cas = b.AtomicCompareExchange(buf_ea, b.LoadConstantUint32(15U),
                                                b.LoadConstantUint32(42U), MemFlags::kBigEndian);
    HIRValue* old_xchg = b.AtomicExchange(buf_ea, b.LoadConstantUint32(99U), MemFlags::kBigEndian);
    HIRValue* ll = b.LoadAcquireReserve(buf_ea, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* sc_ok =
        b.StoreReleaseConditional(buf_ea, b.LoadConstantUint32(123U), MemFlags::kBigEndian);
    b.StoreContext(
        static_cast<std::uint32_t>(OffsetOfGpr(7U)),
        b.ZeroExtend(b.Add(b.Add(old_add, old_cas), b.Add(old_xchg, ll)), TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(8U)),
                   b.ZeroExtend(sc_ok, TypeName::kInt64));

    // MMIO read & write
    HIRValue* mmio_ea = b.LoadConstantUint32(0x7F001000U);
    HIRValue* mmio_v = b.Load(mmio_ea, TypeName::kInt32, MemFlags::kBigEndian);
    b.Store(mmio_ea, b.Add(mmio_v, b.LoadConstantUint32(1U)), MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(9U)),
                   b.ZeroExtend(mmio_v, TypeName::kInt64));

    // Fence + LoadClock + Extern call
    b.Fence(FenceKind::kFull);
    HIRValue* clk = b.LoadClock();
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)), clk);
    b.CallExtern(0x53430001ULL);
    b.Return();
    b.Finalize();
  };

  HIRBuilder b_t1;
  build_comprehensive_hir(b_t1);
  const A64CompileResult t1_res = tier1_env.backend.CompileHIR(b_t1.Module(), 0x82030000U, "t1");
  REQUIRE(t1_res.ok);

  HIRBuilder b_aot;
  build_comprehensive_hir(b_aot);
  AotCompileOptions opts{};
  opts.validate_hir = true;
  AotCompiler compiler(aot_env.backend.features(), opts);
  AotCompileResult aot_res = compiler.CompileHIR(b_aot.Module(), 0x82030000U, 0x100U);
  REQUIRE(aot_res.ok);
  REQUIRE(aot_res.audit_report.IsClean());
  REQUIRE(aot_res.audit_report.dc_zva_count >= 1U);
  REQUIRE(aot_res.audit_report.lse_atomic_count >= 2U);
  REQUIRE_FALSE(aot_res.function.relocations.empty());

  // Load AOT via archive round-trip into aot_env.
  AotArchive arch{};
  arch.xex_sha256 = MakeTestXexSha256(0x55U);
  arch.cpu_feature_mask = ComputeCpuFeatureMask(aot_env.backend.features());
  arch.functions.push_back(std::move(aot_res.function));
  AotLoader loader;
  const AotLoadResult lres = loader.LoadArchive(
      arch, AotRuntimeSymbols::FromBackend(aot_env.backend), aot_env.backend.code_cache(),
      &aot_env.mem.shadow_page_table(), &aot_env.backend.symbol_table());
  REQUIRE(lres.ok);
  REQUIRE(lres.relocations_applied >= 6U);

  auto make_ctx = []() {
    PPCContext c{};
    c.r[3] = 25ULL;
    c.r[4] = 9ULL;
    c.f[0] = 3.5;
    c.f[1] = 4.0;
    c.v[0] = {.f32 = {1.0F, 0.5F, 0.25F, 1.0F}};
    c.v[1] = {.f32 = {2.0F, 0.25F, 0.5F, 0.75F}};
    return c;
  };

  PPCContext ctx_t1 = make_ctx();
  PPCContext ctx_aot = make_ctx();
  REQUIRE(tier1_env.backend.Execute(&ctx_t1, 0x82030000U));
  REQUIRE(aot_env.backend.Execute(&ctx_aot, 0x82030000U));

  REQUIRE(ctx_aot.r[3] == ctx_t1.r[3]);
  REQUIRE(ctx_aot.r[5] == ctx_t1.r[5]);
  REQUIRE(ctx_aot.r[7] == ctx_t1.r[7]);
  REQUIRE(ctx_aot.r[8] == 1ULL);
  REQUIRE(ctx_aot.r[8] == ctx_t1.r[8]);
  REQUIRE(ctx_aot.r[9] == 0x12345678ULL);
  REQUIRE(ctx_aot.r[10] > 0ULL);
  REQUIRE(ctx_aot.f[0] == ctx_t1.f[0]);
  REQUIRE(ctx_aot.cr_fields[6] == ctx_t1.cr_fields[6]);
  REQUIRE(std::memcmp(&ctx_aot.v[2], &ctx_t1.v[2], sizeof(ctx_aot.v[2])) == 0);
  REQUIRE(std::memcmp(&ctx_aot.v[3], &ctx_t1.v[3], sizeof(ctx_aot.v[3])) == 0);
  REQUIRE(std::memcmp(&ctx_aot.v[4], &ctx_t1.v[4], sizeof(ctx_aot.v[4])) == 0);
  REQUIRE(std::memcmp(&ctx_aot.v[5], &ctx_t1.v[5], sizeof(ctx_aot.v[5])) == 0);
  REQUIRE(mmio_reg_aot == 0x12345679U);
  REQUIRE(mmio_reg_aot == mmio_reg_t1);
  REQUIRE(last_ext_aot == 0x53430001ULL);
  REQUIRE(last_ext_aot == last_ext_t1);
  REQUIRE(aot_env.mem.Read<std::uint32_t>(0x70001000U) == 123U);

  // Also verify external-target resolve veneer + CfgProfiler inline indirect target
  // devirtualization.
  constexpr std::uint32_t k_ind_caller = 0x82040000U;
  constexpr std::uint32_t k_target_in_aot = 0x82040100U;
  constexpr std::uint32_t k_target_tier1_only = 0x82040200U;

  // Indirect caller: mtctr r4; bctrl; bl k_target_tier1_only; blr (via saved LR in r11)
  const std::array<std::uint32_t, 6> ind_code = {
      PpcMflr(11U),
      PpcMtctr(4U),
      k_bctrl,  // PC = k_ind_caller + 8 -> observed target k_target_in_aot!
      EncB(static_cast<std::int32_t>(k_target_tier1_only) -
               static_cast<std::int32_t>(k_ind_caller + 12U),
           false, true),  // Direct BL to target NOT in archive -> uses resolve veneer!
      PpcMtlr(11U),
      k_blr,
  };
  const std::array<std::uint32_t, 2> tgt_aot_code = {PpcAddi(3U, 3U, 100), k_blr};
  const std::array<std::uint32_t, 2> tgt_t1_code = {PpcAddi(3U, 3U, 50), k_blr};

  aot_env.WriteGuestCode(k_ind_caller, ind_code);
  aot_env.WriteGuestCode(k_target_in_aot, tgt_aot_code);
  aot_env.WriteGuestCode(k_target_tier1_only, tgt_t1_code);

  aot_env.backend.SetResolveCallback([&](std::uint32_t addr) -> void* {
    HIRBuilder b;
    if (!PpcFrontend::TranslateFunction(aot_env.mem, addr, 0U, b).ok) {
      return nullptr;
    }
    const A64CompileResult r = aot_env.backend.CompileHIR(b.Module(), addr, "tier1_veneer");
    return r.ok ? r.host_code : nullptr;
  });

  const std::array<ObservedIndirectSite, 1> obs = {{
      {.site_addr = k_ind_caller + 8U, .targets = {k_target_in_aot}},
  }};
  AotCompileResult c_caller =
      compiler.CompileGuestFunction(aot_env.mem, k_ind_caller, k_ind_caller + 24U, obs);
  AotCompileResult c_tgt =
      compiler.CompileGuestFunction(aot_env.mem, k_target_in_aot, k_target_in_aot + 8U);
  REQUIRE(c_caller.ok);
  REQUIRE(c_tgt.ok);

  AotArchive arch2{};
  arch2.xex_sha256 = MakeTestXexSha256(0x66U);
  arch2.cpu_feature_mask = ComputeCpuFeatureMask(aot_env.backend.features());
  arch2.functions.push_back(std::move(c_caller.function));
  arch2.functions.push_back(std::move(c_tgt.function));

  AotLoader loader2;
  const AotLoadResult lres2 = loader2.LoadArchive(
      arch2, AotRuntimeSymbols::FromBackend(aot_env.backend), aot_env.backend.code_cache());
  REQUIRE(lres2.ok);
  REQUIRE(lres2.veneer_count == 1U);  // Veneer created for k_target_tier1_only!

  PPCContext ctx_ind{};
  ctx_ind.r[3] = 7ULL;
  ctx_ind.r[4] = k_target_in_aot;
  REQUIRE(aot_env.backend.Execute(&ctx_ind, k_ind_caller));
  REQUIRE(ctx_ind.r[3] == 157ULL);  // 7 + 100 (inline-cached AOT) + 50 (Tier-1 via veneer)
}

// ============================================================================
// 7. Tier-2 AOT vs Tier-1 JIT Speedup Benchmark KPI (>= 25% CPU Time Reduction!)
// ============================================================================

TEST_CASE(
    "xello-cpu-aot Tier-2 AOT achieves >= 25% CPU time reduction (>= 1.25x speedup) vs "
    "Tier-1 JIT with bit-exact outputs",
    "[aot]") {
  TestBackendEnv tier1_env;
  TestBackendEnv aot_env;

  constexpr std::uint32_t k_bench_addr = 0x82050000U;

  // Compute-heavy PPC64 + VMX128 hot kernel:
  //   - Repeated GPR arithmetic with dead CR0 dot-record updates (`add.`, `subf.`, `xor.`)
  //   - Loop-invariant GPRs (`r7`, `r8`) & VMX128 constants (`v3`, `v4`)
  //   - VMX128 dot-product (`vdot4fp128`), FMA (`vmaddfp`), swizzle (`vpermwi128`), add (`vaddfp`)
  //   - Loop counter decrement (`addi r6, r6, -1`) + `cmpwi cr0, r6, 0` + `bne loop`
  //
  // Setup block (before loop):
  //   0: addi  r9, r7, 3          (loop-invariant setup)
  // Loop block (PC = k_bench_addr + 4, 13 instructions):
  //   1: add.  r3, r3, r7         (dead CR0 update!)
  //   2: xor.  r4, r4, r3         (dead CR0 update!)
  //   3: add.  r5, r5, r8         (dead CR0 update!)
  //   4: subf. r3, r9, r3         (dead CR0 update!)
  //   5: add.  r3, r3, r4         (dead CR0 update!)
  //   6: vmaddfp   v0, v0, v3, v4
  //   7: vdot4fp128 v2, v0, v1
  //   8: vpermwi128 v2, v2, 0x00  (splat lane 0 fast path!)
  //   9: vaddfp    v1, v1, v2
  //  10: vaddfp    v0, v0, v4
  //  11: addi  r6, r6, -1
  //  12: cmpwi cr0, r6, 0
  //  13: bne   cr0, -48           (branch back to instruction 1!)
  //  14: blr
  const std::array<std::uint32_t, 15> bench_code = {
      PpcAddi(9U, 7U, 3),
      PpcAdd(3U, 3U, 7U, /*rc=*/true),
      PpcXor(4U, 4U, 3U, /*rc=*/true),
      PpcAdd(5U, 5U, 8U, /*rc=*/true),
      PpcSubf(3U, 9U, 3U, /*rc=*/true),
      PpcAdd(3U, 3U, 4U, /*rc=*/true),
      PpcVmaddfp(0U, 0U, 3U, 4U),
      PpcVdot4fp128(2U, 0U, 1U),
      EncVpermwi128(2U, 2U, 0x00U),
      PpcVaddfp(1U, 1U, 2U),
      PpcVaddfp(0U, 0U, 4U),
      PpcAddi(6U, 6U, -1),
      PpcCmpwi(0U, 6U, 0),
      // Branch if CR0.EQ == 0 (BO=4, BI=2): from instr 13 (+52) back to instr 1 (+4) -> rel = -48.
      EncBc(4U, 2U, -48),
      k_blr,
  };

  tier1_env.WriteGuestCode(k_bench_addr, bench_code);
  aot_env.WriteGuestCode(k_bench_addr, bench_code);

  // Compile with Tier-1 JIT.
  HIRBuilder t1_builder;
  REQUIRE(PpcFrontend::TranslateFunction(
              tier1_env.mem, k_bench_addr,
              k_bench_addr + static_cast<std::uint32_t>(bench_code.size() * 4U), t1_builder)
              .ok);
  const A64CompileResult t1_compiled =
      tier1_env.backend.CompileHIR(t1_builder.Module(), k_bench_addr, "bench_tier1");
  REQUIRE(t1_compiled.ok);

  // Compile with Tier-2 AOT -> .xlaot round-trip -> single-shot MAP_JIT warm-boot load!
  AotCompileOptions aot_opts{};
  aot_opts.validate_hir = true;
  AotCompiler aot_compiler(aot_env.backend.features(), aot_opts);
  AotCompileResult aot_compiled = aot_compiler.CompileGuestFunction(
      aot_env.mem, k_bench_addr, k_bench_addr + static_cast<std::uint32_t>(bench_code.size() * 4U));
  REQUIRE(aot_compiled.ok);
  REQUIRE(aot_compiled.audit_report.IsClean());
  REQUIRE(aot_compiled.optimize_stats.dead_context_stores_eliminated >= 4U);
  REQUIRE(aot_compiled.optimize_stats.cr_bits_folded >= 1U);
  REQUIRE(aot_compiled.optimize_stats.promoted_gpr_slots >= 4U);
  REQUIRE(aot_compiled.optimize_stats.promoted_vec_slots >= 3U);

  const auto xex_hash = MakeTestXexSha256(0xBBU);
  const std::uint64_t cpu_mask = ComputeCpuFeatureMask(aot_env.backend.features());
  AotArchive arch{};
  arch.xex_sha256 = xex_hash;
  arch.cpu_feature_mask = cpu_mask;
  arch.functions.push_back(std::move(aot_compiled.function));

  ScopedTempDir tmp("bench");
  const auto cache_path = BuildCacheFilePath(tmp.path, xex_hash, aot_abi_version, cpu_mask);
  REQUIRE(WriteArchiveToFile(cache_path, arch) == AotFormatStatus::kOk);

  AotLoader aot_loader;
  const AotLoadResult load_res = aot_loader.LoadWarmCache(
      cache_path, xex_hash, cpu_mask, AotRuntimeSymbols::FromBackend(aot_env.backend),
      aot_env.backend.code_cache());
  REQUIRE(load_res.ok);
  REQUIRE(load_res.warm_boot_wx_toggles == 1ULL);
  REQUIRE(load_res.gameplay_wx_toggles == 0ULL);

  void* const aot_host_code = aot_env.backend.code_cache().LookupCompiledEntry(k_bench_addr);
  REQUIRE(aot_host_code != nullptr);

  auto make_bench_ctx = [](std::uint64_t iterations) {
    PPCContext ctx{};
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
  };

  // 1. Verify 100% BIT-EXACT register equivalence between Tier-1 JIT and Tier-2 AOT!
  PPCContext verify_t1 = make_bench_ctx(4096ULL);
  PPCContext verify_aot = make_bench_ctx(4096ULL);
  REQUIRE(tier1_env.backend.ExecuteHostCode(&verify_t1, t1_compiled.host_code));
  REQUIRE(aot_env.backend.ExecuteHostCode(&verify_aot, aot_host_code));

  for (std::uint32_t r = 0U; r < num_gprs; ++r) {
    REQUIRE(verify_aot.r[r] == verify_t1.r[r]);
  }
  for (std::uint32_t c = 0U; c < num_cr_fields; ++c) {
    REQUIRE(verify_aot.cr_fields[c] == verify_t1.cr_fields[c]);
  }
  REQUIRE(verify_aot.xer_so == verify_t1.xer_so);
  REQUIRE(verify_aot.xer_ca == verify_t1.xer_ca);
  for (std::uint32_t vr = 0U; vr < 8U; ++vr) {
    REQUIRE(std::memcmp(&verify_aot.v[vr], &verify_t1.v[vr], sizeof(verify_aot.v[vr])) == 0);
  }

  // 2. Benchmark median execution time over 9 interleaved trials (each 100,000 guest loop iters).
  constexpr std::uint64_t k_loop_iters = 100000ULL;
  constexpr int k_trials = 9;
  std::vector<double> t1_us;
  std::vector<double> aot_us;
  t1_us.reserve(k_trials);
  aot_us.reserve(k_trials);

  // Warmup
  for (int w = 0; w < 2; ++w) {
    PPCContext c1 = make_bench_ctx(20000ULL);
    PPCContext c2 = make_bench_ctx(20000ULL);
    REQUIRE(tier1_env.backend.ExecuteHostCode(&c1, t1_compiled.host_code));
    REQUIRE(aot_env.backend.ExecuteHostCode(&c2, aot_host_code));
  }

  for (int t = 0; t < k_trials; ++t) {
    PPCContext c1 = make_bench_ctx(k_loop_iters);
    const auto s1 = std::chrono::steady_clock::now();
    REQUIRE(tier1_env.backend.ExecuteHostCode(&c1, t1_compiled.host_code));
    const auto e1 = std::chrono::steady_clock::now();
    t1_us.push_back(
        static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(e1 - s1).count()) /
        1000.0);

    PPCContext c2 = make_bench_ctx(k_loop_iters);
    const auto s2 = std::chrono::steady_clock::now();
    REQUIRE(aot_env.backend.ExecuteHostCode(&c2, aot_host_code));
    const auto e2 = std::chrono::steady_clock::now();
    aot_us.push_back(
        static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(e2 - s2).count()) /
        1000.0);

    REQUIRE(c2.r[3] == c1.r[3]);
    REQUIRE(std::memcmp(&c2.v[0], &c1.v[0], sizeof(c2.v[0])) == 0);
  }

  std::ranges::sort(t1_us);
  std::ranges::sort(aot_us);
  const double median_t1_us = t1_us[k_trials / 2];
  const double median_aot_us = aot_us[k_trials / 2];
  const double speedup = median_t1_us / median_aot_us;
  const double cpu_reduction_pct = (1.0 - (median_aot_us / median_t1_us)) * 100.0;

  std::fprintf(
      stderr,
      "[aot-kpi] Benchmark (100k PPC64+VMX128 loop iters): Tier-1=%.1f us (%zu B) vs "
      "Tier-2 AOT=%.1f us (%zu B) -> %.2fx speedup (%.1f%% CPU time reduction; "
      "dead_stores=%zu cr_folded=%zu promoted_gpr=%zu promoted_vec=%zu)\n",
      median_t1_us, t1_compiled.host_code_bytes, median_aot_us, load_res.total_code_bytes, speedup,
      cpu_reduction_pct, aot_compiled.optimize_stats.dead_context_stores_eliminated,
      aot_compiled.optimize_stats.cr_bits_folded, aot_compiled.optimize_stats.promoted_gpr_slots,
      aot_compiled.optimize_stats.promoted_vec_slots);

  REQUIRE(speedup >= 1.25);
  REQUIRE(cpu_reduction_pct >= 25.0);
  REQUIRE(aot_loader.gameplay_wx_toggles() == 0ULL);
}

// ============================================================================
// Shared Helper for Bit-Exact Tier-1 JIT vs Tier-2 AOT HIR Parity
// ============================================================================

namespace {

template <typename BuildFn, typename ResetAotFn = decltype([]() {})>
void VerifyHirBitExactParity(TestBackendEnv& t1_env, TestBackendEnv& aot_env,
                             std::uint32_t guest_addr, const PPCContext& init_ctx,
                             BuildFn&& build_fn, bool also_verify_m3_fallback = false,
                             bool check_fp = true, bool check_vec = true,
                             std::uint32_t check_mem_addr = 0U, std::uint32_t check_mem_bytes = 0U,
                             ResetAotFn&& reset_aot_state = {}) {
  // 1. Compile & run Tier-1 JIT.
  HIRBuilder b1;
  b1.SetGuestRange(guest_addr, guest_addr + 0x100U);
  b1.SetGuestPc(guest_addr);
  build_fn(b1);
  b1.Finalize();
  const A64CompileResult t1_res = t1_env.backend.CompileHIR(b1.Module(), guest_addr, "t1_parity");
  REQUIRE(t1_res.ok);

  PPCContext ctx_t1 = init_ctx;
  REQUIRE(t1_env.backend.ExecuteHostCode(&ctx_t1, t1_res.host_code));

  // 2. Compile & run Tier-2 AOT (host Apple Silicon features).
  auto run_aot_variant = [&](const A64CpuFeatures& features, bool enable_tier2) {
    HIRBuilder b2;
    b2.SetGuestRange(guest_addr, guest_addr + 0x100U);
    b2.SetGuestPc(guest_addr);
    build_fn(b2);
    b2.Finalize();

    AotCompileOptions opts{};
    opts.enable_tier2_hir_passes = enable_tier2;
    AotCompiler compiler(features, opts);
    const AotCompileResult comp = compiler.CompileHIR(b2.Module(), guest_addr, 0x100U);
    REQUIRE(comp.ok);

    AotArchive archive{};
    archive.xex_sha256 = MakeTestXexSha256(0xA1U);
    archive.cpu_feature_mask = ComputeCpuFeatureMask(features);
    archive.functions.push_back(comp.function);

    AotLoader loader;
    const AotLoadResult loaded = loader.LoadArchive(
        archive, AotRuntimeSymbols::FromBackend(aot_env.backend), aot_env.backend.code_cache());
    REQUIRE(loaded.ok);
    REQUIRE(loaded.warm_boot_wx_toggles == 1ULL);
    REQUIRE(loaded.gameplay_wx_toggles == 0ULL);

    void* const host_code = aot_env.backend.code_cache().LookupCompiledEntry(guest_addr);
    REQUIRE(host_code != nullptr);

    PPCContext ctx_aot = init_ctx;
    REQUIRE(aot_env.backend.ExecuteHostCode(&ctx_aot, host_code));

    for (std::uint32_t i = 0U; i < num_gprs; ++i) {
      INFO("GPR r[" << i << "]");
      REQUIRE(ctx_aot.r[i] == ctx_t1.r[i]);
    }
    if (check_fp) {
      for (std::uint32_t i = 0U; i < num_fprs; ++i) {
        INFO("FPR f[" << i << "]");
        REQUIRE(std::memcmp(&ctx_aot.f[i], &ctx_t1.f[i], sizeof(double)) == 0);
      }
    }
    if (check_vec) {
      for (std::uint32_t i = 0U; i < 32U; ++i) {
        INFO("VR v[" << i << "]");
        REQUIRE(std::memcmp(&ctx_aot.v[i], &ctx_t1.v[i], sizeof(ctx_aot.v[i])) == 0);
      }
    }
    for (std::uint32_t c = 0U; c < num_cr_fields; ++c) {
      REQUIRE(ctx_aot.cr_fields[c] == ctx_t1.cr_fields[c]);
    }
    REQUIRE(ctx_aot.xer_so == ctx_t1.xer_so);
    REQUIRE(ctx_aot.xer_ca == ctx_t1.xer_ca);
    if (check_mem_bytes > 0U) {
      for (std::uint32_t off = 0U; off < check_mem_bytes; ++off) {
        REQUIRE(aot_env.mem.Read<std::uint8_t>(check_mem_addr + off) ==
                t1_env.mem.Read<std::uint8_t>(check_mem_addr + off));
      }
    }
  };

  reset_aot_state();
  run_aot_variant(aot_env.backend.features(), /*enable_tier2=*/true);

  if (also_verify_m3_fallback) {
    reset_aot_state();
    A64CpuFeatures m3_fallback = aot_env.backend.features();
    m3_fallback.feat_frintts = false;
    m3_fallback.feat_cssc = false;
    m3_fallback.feat_afp = false;
    m3_fallback.dczid_prohibited = true;
    run_aot_variant(m3_fallback, /*enable_tier2=*/false);
  }
}

}  // namespace

// ============================================================================
// 8. Complete HIR Integer ALU, Conversions, Bit-Ops, Spill & M3 Fallback Parity
// ============================================================================

TEST_CASE("AotCompiler complete ALU, conversions, rounding, bit-ops & M3 fallback parity",
          "[aot][hir][alu]") {
  TestBackendEnv t1_env;
  TestBackendEnv aot_env;

  PPCContext init{};
  init.r[1] = 0x123456789ABCDEF0ULL;
  init.r[2] = 0xFFFFFFFFFFFFFFFBULL;  // -5
  init.r[3] = 37ULL;
  init.r[4] = 5ULL;
  init.r[5] = 0x0000000080000000ULL;
  init.r[6] = 0x8000000000000000ULL;
  init.r[7] = 0ULL;
  init.r[8] = 0x00000000FFFFFFFFULL;
  init.f[0] = 42.75;
  init.f[1] = -19.25;
  init.f[2] = 1e12;
  init.v[0] = {.u32 = {0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF00U}};
  init.v[1] = {.u32 = {0x01020304U, 0x05060708U, 0x090A0B0CU, 0x0D0E0F10U}};

  // 8a. Integer ALU, widths (i8/i16/i32/i64), MulHi, Div, AddWithCarry, Shifts, Rotates, Bit-ops,
  //     Select, all 10 Compares, ByteSwap, Cast, Zero/SignExtend, Truncate, Assign.
  VerifyHirBitExactParity(
      t1_env, aot_env, 0x82010000U, init,
      [](HIRBuilder& b) {
        b.Comment("alu_comprehensive");
        b.Nop();
        HIRValue* r1 = b.LoadContext(OffsetOfGpr(1U), TypeName::kInt64);
        HIRValue* r2 = b.LoadContext(OffsetOfGpr(2U), TypeName::kInt64);
        HIRValue* r3 = b.LoadContext(OffsetOfGpr(3U), TypeName::kInt64);
        HIRValue* r4 = b.LoadContext(OffsetOfGpr(4U), TypeName::kInt64);
        HIRValue* r5 = b.LoadContext(OffsetOfGpr(5U), TypeName::kInt64);
        HIRValue* r6 = b.LoadContext(OffsetOfGpr(6U), TypeName::kInt64);
        HIRValue* r7 = b.LoadContext(OffsetOfGpr(7U), TypeName::kInt64);
        HIRValue* r8 = b.LoadContext(OffsetOfGpr(8U), TypeName::kInt64);

        HIRValue* w1 = b.Truncate(r1, TypeName::kInt32);
        HIRValue* w2 = b.Truncate(r2, TypeName::kInt32);
        HIRValue* w3 = b.Truncate(r3, TypeName::kInt32);
        HIRValue* w4 = b.Truncate(r4, TypeName::kInt32);
        HIRValue* w5 = b.Truncate(r5, TypeName::kInt32);
        HIRValue* w7 = b.Truncate(r7, TypeName::kInt32);
        HIRValue* h1 = b.Truncate(r1, TypeName::kInt16);
        HIRValue* b1 = b.Truncate(r1, TypeName::kInt8);

        // Assign, ZeroExtend, SignExtend, ByteSwap across i8/i16/i32/i64.
        HIRValue* a1 = b.Assign(r1);
        HIRValue* zx_b = b.ZeroExtend(b1, TypeName::kInt64);
        HIRValue* sx_b = b.SignExtend(b1, TypeName::kInt64);
        HIRValue* zx_h = b.ZeroExtend(h1, TypeName::kInt64);
        HIRValue* sx_h = b.SignExtend(h1, TypeName::kInt64);
        HIRValue* zx_w = b.ZeroExtend(w2, TypeName::kInt64);
        HIRValue* sx_w = b.SignExtend(w2, TypeName::kInt64);
        HIRValue* bs16 = b.ZeroExtend(b.ByteSwap(h1), TypeName::kInt64);
        HIRValue* bs32 = b.ZeroExtend(b.ByteSwap(w1), TypeName::kInt64);
        HIRValue* bs64 = b.ByteSwap(r1);
        b.StoreContext(OffsetOfGpr(10U), b.Xor(b.Add(a1, b.Add(zx_b, sx_b)),
                                               b.Add(zx_h, b.Add(sx_h, b.Add(zx_w, sx_w)))));
        b.StoreContext(OffsetOfGpr(11U), b.Xor(bs64, b.Xor(bs32, bs16)));

        // Cast int<->float32 & int64<->float64.
        HIRValue* f32_c = b.Cast(w1, TypeName::kFloat32);
        HIRValue* w_back = b.Cast(f32_c, TypeName::kInt32);
        HIRValue* f64_c = b.Cast(r1, TypeName::kFloat64);
        HIRValue* r_back = b.Cast(f64_c, TypeName::kInt64);
        b.StoreContext(OffsetOfGpr(12U), b.Xor(r_back, b.ZeroExtend(w_back, TypeName::kInt64)));

        // Sub, Mul, MulHi (signed/unsigned 32+64), Div (signed/unsigned 32+64 + div0 + INT_MIN/-1).
        HIRValue* sub32 = b.Sub(w3, w4);
        HIRValue* sub64 = b.Sub(r1, r2);
        HIRValue* mul32 = b.Mul(w3, w2);
        HIRValue* mul64 = b.Mul(r3, r2);
        HIRValue* mulhi_s32 = b.MulHi(w1, w2, false);
        HIRValue* mulhi_u32 = b.MulHi(w1, w2, true);
        HIRValue* mulhi_s64 = b.MulHi(r1, r2, false);
        HIRValue* mulhi_u64 = b.MulHi(r1, r2, true);
        HIRValue* div_s32 = b.Div(w1, w4, false);
        HIRValue* div_u32 = b.Div(w1, w4, true);
        HIRValue* div_z32 = b.Div(w1, w7, false);
        HIRValue* div_ov32 = b.Div(w5, b.LoadConstantInt32(-1), false);
        HIRValue* div_s64 = b.Div(r1, r4, false);
        HIRValue* div_u64 = b.Div(r1, r4, true);
        HIRValue* div_z64 = b.Div(r1, r7, true);
        HIRValue* div_ov64 = b.Div(r6, b.LoadConstantInt64(-1), false);
        HIRValue* acc13 = b.Add(sub64, mul64);
        acc13 = b.Xor(acc13, b.Add(mulhi_s64, mulhi_u64));
        acc13 = b.Xor(acc13, b.Add(div_s64, b.Add(div_u64, b.Add(div_z64, div_ov64))));
        HIRValue* acc32 = b.Add(
            sub32,
            b.Add(mul32, b.Add(mulhi_s32,
                               b.Add(mulhi_u32,
                                     b.Add(div_s32, b.Add(div_u32, b.Add(div_z32, div_ov32)))))));
        b.StoreContext(OffsetOfGpr(13U), b.Xor(acc13, b.ZeroExtend(acc32, TypeName::kInt64)));

        // AddWithCarry + DidCarry (32 + 64), Neg, Abs (32 + 64), Not, And, Or, Xor.
        HIRValue* c_in = b.LoadConstantUint8(1U);
        HIRValue* awc32 = b.AddWithCarry(w2, w3, c_in);
        HIRValue* carry32 = b.DidCarry(awc32);
        HIRValue* awc64 = b.AddWithCarry(r8, r3, c_in);
        HIRValue* carry64 = b.DidCarry(awc64);
        HIRValue* neg32 = b.Neg(w2);
        HIRValue* neg64 = b.Neg(r2);
        HIRValue* abs32 = b.Abs(w2);
        HIRValue* abs64 = b.Abs(r2);
        HIRValue* not32 = b.Not(w1);
        HIRValue* not64 = b.Not(r1);
        HIRValue* bit_mix =
            b.Or(b.And(r1, r2), b.Xor(not64, b.ZeroExtend(not32, TypeName::kInt64)));
        b.StoreContext(
            OffsetOfGpr(14U),
            b.Add(awc64,
                  b.Add(neg64,
                        b.Add(abs64, b.Xor(bit_mix, b.ZeroExtend(b.Add(awc32, b.Add(neg32, abs32)),
                                                                 TypeName::kInt64))))));
        b.StoreContext(OffsetOfGpr(15U), b.Add(b.ZeroExtend(carry32, TypeName::kInt64),
                                               b.Shl(b.ZeroExtend(carry64, TypeName::kInt64),
                                                     b.LoadConstantUint8(4U))));

        // ExtractBit & SetBit (const + reg index, 32 + 64, OOB index).
        HIRValue* sh_reg = b.Truncate(r4, TypeName::kInt8);
        HIRValue* eb1 = b.ExtractBit(w1, b.LoadConstantUint8(5U));
        HIRValue* eb2 = b.ExtractBit(w1, b.LoadConstantUint8(40U));  // OOB -> 0
        HIRValue* eb3 = b.ExtractBit(w1, sh_reg);
        HIRValue* eb4 = b.ExtractBit(r1, b.LoadConstantUint8(41U));
        HIRValue* eb5 = b.ExtractBit(r1, sh_reg);
        HIRValue* sb1 = b.SetBit(w1, b.LoadConstantUint8(3U), b.LoadConstantUint8(1U));
        HIRValue* sb2 = b.SetBit(w1, sh_reg, b.LoadConstantUint8(0U));
        HIRValue* sb3 = b.SetBit(r1, b.LoadConstantUint8(45U), b.LoadConstantUint8(1U));
        HIRValue* sb4 = b.SetBit(r1, sh_reg, b.LoadConstantUint8(1U));
        HIRValue* sb_oob = b.SetBit(w1, b.LoadConstantUint8(40U), b.LoadConstantUint8(1U));
        b.StoreContext(
            OffsetOfGpr(17U),
            b.Xor(b.Xor(sb3, sb4), b.ZeroExtend(b.Xor(sb1, b.Xor(sb2, sb_oob)), TypeName::kInt64)));
        b.StoreContext(
            OffsetOfGpr(18U),
            b.ZeroExtend(b.Add(eb1, b.Add(eb2, b.Add(eb3, b.Add(eb4, eb5)))), TypeName::kInt64));

        // All 10 integer Compares (32 & 64) + Select (i32, i64, f32, f64, v128).
        HIRValue* c_acc = b.LoadConstantUint8(0U);
        auto add_cmp = [&](HIRValue* cv, std::uint8_t bit) {
          c_acc = b.Or(c_acc, b.Shl(cv, b.LoadConstantUint8(bit)));
        };
        add_cmp(b.CompareEq(w3, w4), 0U);
        add_cmp(b.CompareNe(w3, w4), 1U);
        add_cmp(b.CompareSlt(w2, w3), 2U);
        add_cmp(b.CompareSle(w2, w3), 3U);
        add_cmp(b.CompareSgt(w3, w2), 4U);
        add_cmp(b.CompareSge(w3, w2), 5U);
        add_cmp(b.CompareUlt(w3, w2), 6U);
        add_cmp(b.CompareUle(w3, w2), 7U);
        HIRValue* c_hi =
            b.Add(b.ZeroExtend(b.CompareUgt(w2, w3), TypeName::kInt64),
                  b.Add(b.Shl(b.ZeroExtend(b.CompareUge(w2, w3), TypeName::kInt64),
                              b.LoadConstantUint8(1U)),
                        b.Add(b.Shl(b.ZeroExtend(b.CompareSlt(r2, r3), TypeName::kInt64),
                                    b.LoadConstantUint8(2U)),
                              b.Shl(b.ZeroExtend(b.CompareUgt(r2, r3), TypeName::kInt64),
                                    b.LoadConstantUint8(3U)))));
        b.StoreContext(OffsetOfGpr(19U), b.Or(b.ZeroExtend(c_acc, TypeName::kInt64),
                                              b.Shl(c_hi, b.LoadConstantUint8(8U))));

        HIRValue* cond_t = b.CompareNe(w3, w4);
        HIRValue* cond_f = b.CompareEq(w3, w4);
        HIRValue* sel32 = b.Select(cond_t, w1, w2);
        HIRValue* sel64 = b.Select(cond_f, r1, r2);
        HIRValue* f0 = b.LoadContext(OffsetOfFpr(0U), TypeName::kFloat64);
        HIRValue* f1 = b.LoadContext(OffsetOfFpr(1U), TypeName::kFloat64);
        HIRValue* sel_f64 = b.Select(cond_t, f0, f1);
        HIRValue* sel_f32 =
            b.Select(cond_f, b.Convert(f0, TypeName::kFloat32), b.Convert(f1, TypeName::kFloat32));
        HIRValue* v0 = b.LoadContext(OffsetOfVr(0U), TypeName::kVec128);
        HIRValue* v1 = b.LoadContext(OffsetOfVr(1U), TypeName::kVec128);
        HIRValue* sel_v = b.Select(cond_t, v0, v1);
        b.StoreContext(OffsetOfGpr(20U), b.Xor(sel64, b.ZeroExtend(sel32, TypeName::kInt64)));
        b.StoreContext(OffsetOfFpr(10U), sel_f64);
        b.StoreContext(OffsetOfFpr(11U), b.Convert(sel_f32, TypeName::kFloat64));
        b.StoreContext(OffsetOfVr(10U), sel_v);

        // Algebraic strength reduction: mul by pow2, add 0, xor self, and 0, or self.
        HIRValue* sr1 = b.Mul(r3, b.LoadConstantInt64(16));
        HIRValue* sr2 = b.Add(r3, b.LoadConstantInt64(0));
        HIRValue* sr3 = b.Xor(r3, r3);
        HIRValue* sr4 = b.Or(r3, r3);
        b.StoreContext(OffsetOfGpr(21U), b.Add(sr1, b.Add(sr2, b.Add(sr3, sr4))));

        b.Return();
      },
      /*also_verify_m3_fallback=*/true);

  // 8a-2. Shl, Shr, Sha, RotateLeft (i8/i16/i32/i64, const & reg shift, 0 & >=width clamps),
  //       CountLeadingZeros (i8/i16/i32/i64) & PopCount (32/64, CSSC + NEON fallback).
  VerifyHirBitExactParity(
      t1_env, aot_env, 0x82010800U, init,
      [](HIRBuilder& b) {
        HIRValue* r1 = b.LoadContext(OffsetOfGpr(1U), TypeName::kInt64);
        HIRValue* r2 = b.LoadContext(OffsetOfGpr(2U), TypeName::kInt64);
        HIRValue* r4 = b.LoadContext(OffsetOfGpr(4U), TypeName::kInt64);
        HIRValue* w1 = b.Truncate(r1, TypeName::kInt32);
        HIRValue* w2 = b.Truncate(r2, TypeName::kInt32);
        HIRValue* h1 = b.Truncate(r1, TypeName::kInt16);
        HIRValue* b1 = b.Truncate(r1, TypeName::kInt8);
        HIRValue* sh_reg = b.Truncate(r4, TypeName::kInt8);
        HIRValue* sh_c = b.LoadConstantUint8(3U);

        HIRValue* sh_i8 = b.Xor(b.Shl(b1, sh_c), b.Xor(b.Shr(b1, sh_reg), b.Sha(b1, sh_reg)));
        HIRValue* sh_i16 = b.Xor(b.Shl(h1, sh_reg), b.Xor(b.Shr(h1, sh_c), b.Sha(h1, sh_c)));
        HIRValue* sh_i32 =
            b.Xor(b.Shl(w1, sh_reg),
                  b.Xor(b.Shl(w1, sh_c),
                        b.Xor(b.Shr(w1, sh_reg),
                              b.Xor(b.Shr(w1, sh_c),
                                    b.Xor(b.Sha(w2, sh_reg),
                                          b.Xor(b.Sha(w2, sh_c),
                                                b.Xor(b.Sha(w2, b.LoadConstantUint8(40U)),
                                                      b.Shl(w1, b.LoadConstantUint8(40U)))))))));
        HIRValue* sh_i64 =
            b.Xor(b.Shl(r1, sh_reg),
                  b.Xor(b.Shl(r1, sh_c),
                        b.Xor(b.Shr(r1, sh_reg),
                              b.Xor(b.Shr(r1, sh_c),
                                    b.Xor(b.Sha(r2, sh_reg),
                                          b.Xor(b.Sha(r2, sh_c),
                                                b.Xor(b.Sha(r2, b.LoadConstantUint8(70U)),
                                                      b.Shr(r1, b.LoadConstantUint8(70U)))))))));
        HIRValue* rot_i32 = b.Xor(b.RotateLeft(w1, sh_c), b.RotateLeft(w1, sh_reg));
        HIRValue* rot_i64 = b.Xor(b.RotateLeft(r1, sh_c), b.RotateLeft(r1, sh_reg));
        HIRValue* clz_pop =
            b.Add(b.ZeroExtend(b.CountLeadingZeros(b1), TypeName::kInt64),
                  b.Add(b.ZeroExtend(b.CountLeadingZeros(h1), TypeName::kInt64),
                        b.Add(b.ZeroExtend(b.CountLeadingZeros(w1), TypeName::kInt64),
                              b.Add(b.ZeroExtend(b.CountLeadingZeros(r1), TypeName::kInt64),
                                    b.Add(b.ZeroExtend(b.PopCount(w1), TypeName::kInt64),
                                          b.ZeroExtend(b.PopCount(r1), TypeName::kInt64))))));
        b.StoreContext(
            OffsetOfGpr(16U),
            b.Xor(
                sh_i64,
                b.Xor(rot_i64,
                      b.Xor(clz_pop,
                            b.ZeroExtend(
                                b.Xor(sh_i32,
                                      b.Xor(rot_i32, b.Xor(b.ZeroExtend(sh_i16, TypeName::kInt32),
                                                           b.ZeroExtend(sh_i8, TypeName::kInt32)))),
                                TypeName::kInt64)))));
        b.Return();
      },
      /*also_verify_m3_fallback=*/true);

  // 8b. All kConvert & kRound variants (f32<->f64, i32/u32/i64/u64->f32/f64,
  //     f32/f64->i32/u32/i64/u64 with all 5 RoundingModes + kSaturate on FRINTTS & fallback!).
  VerifyHirBitExactParity(
      t1_env, aot_env, 0x82011000U, init,
      [](HIRBuilder& b) {
        HIRValue* r1 = b.LoadContext(OffsetOfGpr(1U), TypeName::kInt64);
        HIRValue* r2 = b.LoadContext(OffsetOfGpr(2U), TypeName::kInt64);
        HIRValue* w2 = b.Truncate(r2, TypeName::kInt32);
        HIRValue* f0 = b.LoadContext(OffsetOfFpr(0U), TypeName::kFloat64);
        HIRValue* f1 = b.LoadContext(OffsetOfFpr(1U), TypeName::kFloat64);
        HIRValue* f0s = b.Convert(f0, TypeName::kFloat32);
        HIRValue* f1s = b.Convert(f1, TypeName::kFloat32);

        // Int -> Float (signed/unsigned, 32/64 -> f32/f64).
        HIRValue* i2f_a =
            b.Convert(r2, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kNone);
        HIRValue* i2f_b =
            b.Convert(r1, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
        HIRValue* i2f_c =
            b.Convert(r2, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kNone);
        HIRValue* i2f_d =
            b.Convert(r1, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
        HIRValue* i2f_e =
            b.Convert(w2, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kNone);
        HIRValue* i2f_f =
            b.Convert(w2, TypeName::kFloat64, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
        HIRValue* i2f_g =
            b.Convert(w2, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kNone);
        HIRValue* i2f_h =
            b.Convert(w2, TypeName::kFloat32, RoundingMode::kToNearest, ConvertFlags::kUnsigned);
        b.StoreContext(OffsetOfFpr(12U), b.FpAdd(b.FpAdd(i2f_a, i2f_b), b.FpAdd(i2f_e, i2f_f)));
        b.StoreContext(
            OffsetOfFpr(13U),
            b.Convert(b.FpAdd(b.FpAdd(i2f_c, i2f_d), b.FpAdd(i2f_g, i2f_h)), TypeName::kFloat64));

        // Float -> Int (FRINTTS saturating + all 5 rounding modes + unsigned, f32 & f64 -> i32 &
        // i64).
        HIRValue* sum = b.LoadConstantInt64(0);
        auto add64 = [&](HIRValue* v) {
          sum = b.Add(sum, v->type == TypeName::kInt64 ? v : b.SignExtend(v, TypeName::kInt64));
        };
        for (RoundingMode rm :
             {RoundingMode::kToNearest, RoundingMode::kToZero, RoundingMode::kToPosInf,
              RoundingMode::kToNegInf, RoundingMode::kDynamic}) {
          add64(b.Convert(f0, TypeName::kInt32, rm, ConvertFlags::kNone));
          add64(b.Convert(f0, TypeName::kInt64, rm, ConvertFlags::kUnsigned));
          add64(b.Convert(f0s, TypeName::kInt32, rm, ConvertFlags::kUnsigned));
          add64(b.Convert(f1s, TypeName::kInt64, rm, ConvertFlags::kNone));
        }
        // FRINTTS saturating paths (f64/f32 -> i32/i64, kToZero & kToNearest).
        add64(b.Convert(f0, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate));
        add64(b.Convert(f1, TypeName::kInt32, RoundingMode::kToNearest, ConvertFlags::kSaturate));
        add64(b.Convert(f0, TypeName::kInt64, RoundingMode::kToZero, ConvertFlags::kSaturate));
        add64(b.Convert(f1, TypeName::kInt64, RoundingMode::kToNearest, ConvertFlags::kSaturate));
        add64(b.Convert(f0s, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate));
        add64(b.Convert(f1s, TypeName::kInt32, RoundingMode::kToNearest, ConvertFlags::kSaturate));
        add64(b.Convert(f0s, TypeName::kInt64, RoundingMode::kToZero, ConvertFlags::kSaturate));
        add64(b.Convert(f1s, TypeName::kInt64, RoundingMode::kToNearest, ConvertFlags::kSaturate));
        b.StoreContext(OffsetOfGpr(22U), sum);

        // kRound across all 5 rounding modes for f64 and f32.
        HIRValue* rsum64 = b.LoadConstantFloat64(0.0);
        HIRValue* rsum32 = b.LoadConstantFloat32(0.0F);
        for (RoundingMode rm :
             {RoundingMode::kToNearest, RoundingMode::kToZero, RoundingMode::kToPosInf,
              RoundingMode::kToNegInf, RoundingMode::kDynamic}) {
          rsum64 = b.FpAdd(rsum64, b.Round(f0, rm));
          rsum32 = b.FpAdd(rsum32, b.Round(f1s, rm));
        }
        b.StoreContext(OffsetOfFpr(14U), rsum64);
        b.StoreContext(OffsetOfFpr(15U), b.Convert(rsum32, TypeName::kFloat64));
        b.Return();
      },
      /*also_verify_m3_fallback=*/true);

  // 8c. High register pressure (forces GPR + Vec spilling -> covers SpillSlotOffset &
  // Stack64/128!).
  VerifyHirBitExactParity(t1_env, aot_env, 0x82012000U, init, [](HIRBuilder& b) {
    HIRValue* base = b.LoadContext(OffsetOfGpr(3U), TypeName::kInt64);
    HIRValue* vbase = b.LoadContext(OffsetOfVr(0U), TypeName::kVec128);
    std::vector<HIRValue*> gprs;
    std::vector<HIRValue*> vecs;
    for (int i = 0; i < 24; ++i) {
      gprs.push_back(b.Add(base, b.LoadConstantInt64(i * 13 + 7)));
      vecs.push_back(b.VecAdd(
          vbase,
          b.VecLoadConst(xello::cpu::hir::Vec128::SplatU32(static_cast<std::uint32_t>(i + 1))),
          VecLaneType::kUint32));
    }
    HIRValue* gacc = b.LoadConstantInt64(0);
    HIRValue* vacc = b.VecLoadConst(xello::cpu::hir::Vec128::Zero());
    for (int i = 0; i < 24; ++i) {
      gacc = b.Xor(gacc, gprs[static_cast<std::size_t>(i)]);
      vacc = b.VecXor(vacc, vecs[static_cast<std::size_t>(i)]);
    }
    b.StoreContext(OffsetOfGpr(25U), gacc);
    b.StoreContext(OffsetOfVr(12U), vacc);
    b.Return();
  });
}

// ============================================================================
// 9. Complete Scalar FPU Suite (f32 & f64) Bit-Exact Parity
// ============================================================================

TEST_CASE("AotCompiler complete scalar FPU f32 and f64 parity", "[aot][hir][fpu]") {
  TestBackendEnv t1_env;
  TestBackendEnv aot_env;

  PPCContext init{};
  init.f[0] = 6.25;
  init.f[1] = 2.5;
  init.f[2] = -3.75;
  init.f[3] = std::numeric_limits<double>::quiet_NaN();

  VerifyHirBitExactParity(t1_env, aot_env, 0x82013000U, init, [](HIRBuilder& b) {
    HIRValue* d0 = b.LoadContext(OffsetOfFpr(0U), TypeName::kFloat64);
    HIRValue* d1 = b.LoadContext(OffsetOfFpr(1U), TypeName::kFloat64);
    HIRValue* d2 = b.LoadContext(OffsetOfFpr(2U), TypeName::kFloat64);
    HIRValue* dnan = b.LoadContext(OffsetOfFpr(3U), TypeName::kFloat64);

    HIRValue* s0 = b.Convert(d0, TypeName::kFloat32);
    HIRValue* s1 = b.Convert(d1, TypeName::kFloat32);
    HIRValue* s2 = b.Convert(d2, TypeName::kFloat32);
    HIRValue* snan = b.Convert(dnan, TypeName::kFloat32);

    // f64 operations.
    HIRValue* d_acc = b.FpAdd(d0, d1);
    d_acc = b.FpSub(d_acc, d2);
    d_acc = b.FpMul(d_acc, d1);
    d_acc = b.FpDiv(d_acc, d0);
    d_acc = b.FpMulAdd(d_acc, d1, d2);
    d_acc = b.FpMulSub(d_acc, d0, d1);
    d_acc = b.FpNeg(b.FpAbs(d_acc));
    HIRValue* d_sq = b.FpSqrt(d0);
    HIRValue* d_rcp = b.FpRecip(d0);
    HIRValue* d_rsq = b.FpRsqrt(d0);
    HIRValue* d_mn = b.FpMin(d0, d2);
    HIRValue* d_mx = b.FpMax(d1, d2);
    HIRValue* d_sel = b.FpSelect(d2, d0, d1);
    b.StoreContext(OffsetOfFpr(10U), b.FpAdd(d_acc, b.FpAdd(d_sq, b.FpAdd(d_rcp, d_rsq))));
    b.StoreContext(OffsetOfFpr(11U), b.FpAdd(d_mn, b.FpAdd(d_mx, d_sel)));

    // f32 operations.
    HIRValue* s_acc = b.FpAdd(s0, s1);
    s_acc = b.FpSub(s_acc, s2);
    s_acc = b.FpMul(s_acc, s1);
    s_acc = b.FpDiv(s_acc, s0);
    s_acc = b.FpMulAdd(s_acc, s1, s2);
    s_acc = b.FpMulSub(s_acc, s0, s1);
    s_acc = b.FpNeg(b.FpAbs(s_acc));
    HIRValue* s_sq = b.FpSqrt(s0);
    HIRValue* s_rcp = b.FpRecip(s0);
    HIRValue* s_rsq = b.FpRsqrt(s0);
    HIRValue* s_mn = b.FpMin(s0, s2);
    HIRValue* s_mx = b.FpMax(s1, s2);
    HIRValue* s_sel = b.FpSelect(s0, s1, s2);
    b.StoreContext(OffsetOfFpr(12U), b.Convert(b.FpAdd(s_acc, b.FpAdd(s_sq, b.FpAdd(s_rcp, s_rsq))),
                                               TypeName::kFloat64));
    b.StoreContext(OffsetOfFpr(13U),
                   b.Convert(b.FpAdd(s_mn, b.FpAdd(s_mx, s_sel)), TypeName::kFloat64));

    // All FP compares + FpIsNan (f64 & f32).
    HIRValue* flags = b.LoadConstantInt64(0);
    auto bit = [&](HIRValue* v, std::uint8_t sh) {
      flags = b.Or(flags, b.Shl(b.ZeroExtend(v, TypeName::kInt64), b.LoadConstantUint8(sh)));
    };
    bit(b.FpCompareEq(d0, d0), 0U);
    bit(b.FpCompareLt(d2, d0), 1U);
    bit(b.FpCompareLe(d1, d0), 2U);
    bit(b.FpCompareGt(d0, d1), 3U);
    bit(b.FpCompareGe(d0, d0), 4U);
    bit(b.FpCompareUnordered(d0, dnan), 5U);
    bit(b.FpIsNan(dnan), 6U);
    bit(b.FpIsNan(d0), 7U);
    bit(b.FpCompareEq(s0, s1), 8U);
    bit(b.FpCompareLt(s2, s0), 9U);
    bit(b.FpCompareLe(s1, s0), 10U);
    bit(b.FpCompareGt(s0, s1), 11U);
    bit(b.FpCompareGe(s0, s0), 12U);
    bit(b.FpCompareUnordered(s0, snan), 13U);
    bit(b.FpIsNan(snan), 14U);
    bit(b.FpIsNan(s0), 15U);
    b.StoreContext(OffsetOfGpr(10U), flags);
    b.Return();
  });
}

// ============================================================================
// 10. Complete 128-bit VMX128/NEON SIMD + All 19 PackTypes & Shift Modes Parity
// ============================================================================

TEST_CASE("AotCompiler complete VMX128/NEON SIMD, all 19 PackTypes & shift modes parity",
          "[aot][hir][vec]") {
  TestBackendEnv t1_env;
  TestBackendEnv aot_env;

  PPCContext init{};
  init.r[3] = 0x123456789ABCDEF0ULL;
  init.r[4] = 3ULL;
  init.f[0] = 2.25;
  init.v[0] = {.f32 = {0.25F, 0.5F, -0.75F, 1.0F}};
  init.v[1] = {.f32 = {1.5F, -2.5F, 3.25F, 0.125F}};
  init.v[2] = {.u32 = {0x80010002U, 0x7FFF0003U, 0xFFFE0004U, 0x00018005U}};
  init.v[3] = {.u32 = {0x00020001U, 0x00030002U, 0x00010003U, 0x00040001U}};
  init.v[4] = {.u8 = {0, 1, 2, 3, 16, 17, 18, 19, 4, 5, 20, 21, 15, 31, 8, 24}};
  init.v[5] = {.u32 = {0x02020202U, 0x03030303U, 0x01010101U, 0x04040404U}};

  // 10a. Splat, Extract, Insert, Permute, Swizzle, Bitwise, Select, Compares + CR6,
  //      Float math (Dot3/4, Floor/Ceil/Trunc/Round/Recip/Rsqrt/Log2/Exp2/I2F/F2I).
  VerifyHirBitExactParity(t1_env, aot_env, 0x82014000U, init, [](HIRBuilder& b) {
    HIRValue* r3 = b.LoadContext(OffsetOfGpr(3U), TypeName::kInt64);
    HIRValue* w3 = b.Truncate(r3, TypeName::kInt32);
    HIRValue* h3 = b.Truncate(r3, TypeName::kInt16);
    HIRValue* b3 = b.Truncate(r3, TypeName::kInt8);
    HIRValue* f0 = b.LoadContext(OffsetOfFpr(0U), TypeName::kFloat64);
    HIRValue* f0s = b.Convert(f0, TypeName::kFloat32);
    HIRValue* v0 = b.LoadContext(OffsetOfVr(0U), TypeName::kVec128);
    HIRValue* v1 = b.LoadContext(OffsetOfVr(1U), TypeName::kVec128);
    HIRValue* v2 = b.LoadContext(OffsetOfVr(2U), TypeName::kVec128);
    HIRValue* v3 = b.LoadContext(OffsetOfVr(3U), TypeName::kVec128);
    HIRValue* v4 = b.LoadContext(OffsetOfVr(4U), TypeName::kVec128);

    // VecSplat (scalar & vector across i8/i16/i32/i64/f32).
    HIRValue* sp = b.VecXor(b.VecSplat(b3, VecLaneType::kInt8),
                            b.VecXor(b.VecSplat(h3, VecLaneType::kInt16),
                                     b.VecXor(b.VecSplat(w3, VecLaneType::kInt32),
                                              b.VecXor(b.VecSplat(r3, VecLaneType::kInt64),
                                                       b.VecSplat(f0s, VecLaneType::kFloat32)))));
    sp = b.VecXor(sp, b.VecXor(b.VecSplat(v2, VecLaneType::kInt8, 3U),
                               b.VecXor(b.VecSplat(v2, VecLaneType::kInt16, 2U),
                                        b.VecXor(b.VecSplat(v2, VecLaneType::kInt32, 1U),
                                                 b.VecSplat(v2, VecLaneType::kInt64, 1U)))));

    // VecInsert & VecExtract across all lane types.
    HIRValue* ins = b.VecInsert(sp, b3, 5U, VecLaneType::kInt8);
    ins = b.VecInsert(ins, h3, 3U, VecLaneType::kInt16);
    ins = b.VecInsert(ins, w3, 2U, VecLaneType::kInt32);
    ins = b.VecInsert(ins, r3, 1U, VecLaneType::kInt64);
    ins = b.VecInsert(ins, f0s, 0U, VecLaneType::kFloat32);
    ins = b.VecInsert(ins, f0, 1U, VecLaneType::kFloat64);

    HIRValue* ex_acc = b.LoadConstantInt64(0);
    ex_acc =
        b.Add(ex_acc, b.SignExtend(b.VecExtract(ins, 5U, VecLaneType::kInt8), TypeName::kInt64));
    ex_acc =
        b.Add(ex_acc, b.ZeroExtend(b.VecExtract(ins, 5U, VecLaneType::kUint8), TypeName::kInt64));
    ex_acc =
        b.Add(ex_acc, b.SignExtend(b.VecExtract(ins, 3U, VecLaneType::kInt16), TypeName::kInt64));
    ex_acc =
        b.Add(ex_acc, b.ZeroExtend(b.VecExtract(ins, 3U, VecLaneType::kUint16), TypeName::kInt64));
    ex_acc =
        b.Add(ex_acc, b.SignExtend(b.VecExtract(ins, 2U, VecLaneType::kInt32), TypeName::kInt64));
    ex_acc =
        b.Add(ex_acc, b.ZeroExtend(b.VecExtract(ins, 2U, VecLaneType::kUint32), TypeName::kInt64));
    ex_acc = b.Add(ex_acc, b.VecExtract(ins, 1U, VecLaneType::kInt64));
    HIRValue* ex_f32 = b.VecExtract(ins, 0U, VecLaneType::kFloat32);
    HIRValue* ex_f64 = b.VecExtract(ins, 1U, VecLaneType::kFloat64);
    b.StoreContext(OffsetOfGpr(10U), ex_acc);
    b.StoreContext(OffsetOfFpr(10U), b.FpAdd(ex_f64, b.Convert(ex_f32, TypeName::kFloat64)));

    // VecPermute, VecSwizzle, VecAnd/AndNot/Or/Xor/Not/Select.
    HIRValue* perm = b.VecPermute(v2, v3, v4);
    HIRValue* swiz = b.VecSwizzle(perm, 0x1BU);
    HIRValue* bitv =
        b.VecSelect(v3, b.VecAndNot(b.VecOr(swiz, v2), v3), b.VecNot(b.VecAnd(v2, v3)));
    b.StoreContext(OffsetOfVr(10U), bitv);

    // VecFloat ops: Dot3, Dot4, Floor, Ceil, Trunc, Round, Recip, Rsqrt, Log2, Exp2, I2F, F2I.
    HIRValue* vp = b.VecAbs(v0, VecLaneType::kFloat32);
    HIRValue* vf =
        b.VecAdd(b.VecDotProduct3(v0, v1), b.VecDotProduct4(v0, v1), VecLaneType::kFloat32);
    vf = b.VecAdd(vf, b.VecAdd(b.VecFloor(v1), b.VecCeil(v1), VecLaneType::kFloat32),
                  VecLaneType::kFloat32);
    vf = b.VecAdd(vf, b.VecAdd(b.VecTrunc(v1), b.VecRound(v1), VecLaneType::kFloat32),
                  VecLaneType::kFloat32);
    vf = b.VecAdd(vf, b.VecAdd(b.VecRecip(vp), b.VecRsqrt(vp), VecLaneType::kFloat32),
                  VecLaneType::kFloat32);
    vf = b.VecAdd(vf, b.VecAdd(b.VecLog2(vp), b.VecExp2(v0), VecLaneType::kFloat32),
                  VecLaneType::kFloat32);
    HIRValue* i2f_s = b.VecConvertI2F(v2, ArithFlags::kNone, 2U);
    HIRValue* i2f_u = b.VecConvertI2F(v3, ArithFlags::kUnsigned, 0U);
    HIRValue* f2i_s = b.VecConvertF2I(v1, ArithFlags::kSaturate, 3U);
    HIRValue* f2i_u = b.VecConvertF2I(vp, ArithFlags::kUnsigned | ArithFlags::kSaturate, 0U);
    b.StoreContext(OffsetOfVr(11U), b.VecAdd(vf, b.VecAdd(i2f_s, i2f_u, VecLaneType::kFloat32),
                                             VecLaneType::kFloat32));
    b.StoreContext(OffsetOfVr(12U), b.VecXor(f2i_s, f2i_u));

    // VecCompareEq/Gt/Ge across all lane types + VecCompareCr6.
    HIRValue* cmask = b.VecLoadConst(xello::cpu::hir::Vec128::Zero());
    for (VecLaneType lt : {VecLaneType::kInt8, VecLaneType::kUint8, VecLaneType::kInt16,
                           VecLaneType::kUint16, VecLaneType::kInt32, VecLaneType::kUint32}) {
      cmask = b.VecXor(cmask, b.VecCompareEq(v2, v3, lt));
      cmask = b.VecXor(cmask, b.VecCompareGt(v2, v3, lt));
      cmask = b.VecXor(cmask, b.VecCompareGe(v2, v3, lt));
    }
    HIRValue* fcmp = b.VecXor(b.VecCompareEq(v0, v1, VecLaneType::kFloat32),
                              b.VecXor(b.VecCompareGt(v0, v1, VecLaneType::kFloat32),
                                       b.VecCompareGe(v0, v1, VecLaneType::kFloat32)));
    HIRValue* cr6 = b.VecCompareCr6(fcmp, VecLaneType::kUint32);
    b.StoreContext(OffsetOfVr(13U), b.VecXor(cmask, fcmp));
    b.StoreContext(OffsetOfGpr(11U), b.ZeroExtend(cr6, TypeName::kInt64));
    b.Return();
  });

  // 10b. VecAdd/Sub/Mul/MulAdd/Neg/Abs/Min/Max across all integer & float lane types + saturation +
  //      DidSaturate!
  VerifyHirBitExactParity(t1_env, aot_env, 0x82015000U, init, [](HIRBuilder& b) {
    HIRValue* v0 = b.LoadContext(OffsetOfVr(0U), TypeName::kVec128);
    HIRValue* v1 = b.LoadContext(OffsetOfVr(1U), TypeName::kVec128);
    HIRValue* v2 = b.LoadContext(OffsetOfVr(2U), TypeName::kVec128);
    HIRValue* v3 = b.LoadContext(OffsetOfVr(3U), TypeName::kVec128);
    HIRValue* acc = b.VecLoadConst(xello::cpu::hir::Vec128::Zero());
    HIRValue* sat_bits = b.LoadConstantInt64(0);

    for (VecLaneType lt : {VecLaneType::kInt8, VecLaneType::kUint8, VecLaneType::kInt16,
                           VecLaneType::kUint16, VecLaneType::kInt32, VecLaneType::kUint32}) {
      acc = b.VecXor(acc, b.VecAdd(v2, v3, lt, ArithFlags::kNone));
      HIRValue* asat = b.VecAdd(v2, v3, lt, ArithFlags::kSaturate);
      sat_bits = b.Add(sat_bits, b.ZeroExtend(b.DidSaturate(asat), TypeName::kInt64));
      acc = b.VecXor(acc, asat);
      acc = b.VecXor(acc, b.VecSub(v2, v3, lt, ArithFlags::kNone));
      HIRValue* ssat = b.VecSub(v2, v3, lt, ArithFlags::kSaturate);
      sat_bits = b.Add(sat_bits, b.ZeroExtend(b.DidSaturate(ssat), TypeName::kInt64));
      acc = b.VecXor(acc, ssat);
      acc = b.VecXor(acc, b.VecMin(v2, v3, lt));
      acc = b.VecXor(acc, b.VecMax(v2, v3, lt));
    }
    for (VecLaneType lt : {VecLaneType::kInt8, VecLaneType::kInt16, VecLaneType::kInt32}) {
      acc = b.VecXor(acc, b.VecMul(v2, v3, lt));
      acc = b.VecXor(acc, b.VecNeg(v2, lt));
      acc = b.VecXor(acc, b.VecAbs(v2, lt));
    }
    acc = b.VecXor(acc, b.VecAdd(v2, v3, VecLaneType::kInt64));
    acc = b.VecXor(acc, b.VecSub(v2, v3, VecLaneType::kInt64));
    acc = b.VecXor(acc, b.VecMulAdd(v2, v3, v2, VecLaneType::kInt16));
    acc = b.VecXor(acc, b.VecMulAdd(v2, v3, v2, VecLaneType::kInt32));

    // Float32 vector arithmetic.
    HIRValue* facc = b.VecSub(v0, v1, VecLaneType::kFloat32);
    facc = b.VecMul(facc, v0, VecLaneType::kFloat32);
    facc = b.VecMulAdd(facc, v1, v0, VecLaneType::kFloat32);
    facc = b.VecNeg(b.VecAbs(facc, VecLaneType::kFloat32), VecLaneType::kFloat32);
    facc = b.VecMin(facc, b.VecMax(v0, v1, VecLaneType::kFloat32), VecLaneType::kFloat32);

    b.StoreContext(OffsetOfVr(14U), acc);
    b.StoreContext(OffsetOfVr(15U), facc);
    b.StoreContext(OffsetOfGpr(12U), sat_bits);
    b.Return();
  });

  // 10c. All VecShiftLeft/Right/ArithRight (PerLane i8/i16/i32 + Byte128 + Bit128) & all 19
  // PackTypes!
  VerifyHirBitExactParity(t1_env, aot_env, 0x82016000U, init, [](HIRBuilder& b) {
    HIRValue* v0 = b.LoadContext(OffsetOfVr(0U), TypeName::kVec128);
    HIRValue* v1 = b.LoadContext(OffsetOfVr(1U), TypeName::kVec128);
    HIRValue* v2 = b.LoadContext(OffsetOfVr(2U), TypeName::kVec128);
    HIRValue* v5 = b.LoadContext(OffsetOfVr(5U), TypeName::kVec128);
    HIRValue* sh_const = b.LoadConstantUint8(5U);
    HIRValue* sh_reg =
        b.Truncate(b.LoadContext(OffsetOfGpr(4U), TypeName::kInt64), TypeName::kInt8);
    HIRValue* acc = b.VecLoadConst(xello::cpu::hir::Vec128::Zero());

    // Per-lane shifts (i8, i16, i32) with vector shift amounts.
    for (VecLaneType lt : {VecLaneType::kInt8, VecLaneType::kInt16, VecLaneType::kInt32}) {
      acc = b.VecXor(acc, b.VecShiftLeft(v2, v5, lt, VecShiftMode::kPerLane));
      acc = b.VecXor(acc, b.VecShiftRight(v2, v5, lt, VecShiftMode::kPerLane));
      acc = b.VecXor(acc, b.VecShiftArithRight(v2, v5, lt, VecShiftMode::kPerLane));
    }
    // 128-bit Byte & Bit shifts (left, logical right, arithmetic right — both const & reg + >=16B).
    for (VecShiftMode sm : {VecShiftMode::kByte128, VecShiftMode::kBit128}) {
      acc = b.VecXor(acc, b.VecShiftLeft(v2, sh_const, VecLaneType::kUint8, sm));
      acc = b.VecXor(acc, b.VecShiftRight(v2, sh_reg, VecLaneType::kUint8, sm));
      acc = b.VecXor(acc, b.VecShiftArithRight(v2, sh_const, VecLaneType::kInt8, sm));
      acc =
          b.VecXor(acc, b.VecShiftArithRight(v2, b.LoadConstantUint8(20U), VecLaneType::kInt8, sm));
    }
    b.StoreContext(OffsetOfVr(16U), acc);

    // Native + D3D VecPack (15 formats + DidSaturate).
    HIRValue* pack_acc = b.VecLoadConst(xello::cpu::hir::Vec128::Zero());
    HIRValue* sat_sum = b.LoadConstantInt64(0);
    for (PackType pt : {PackType::kInt8Saturate, PackType::kUint8Saturate, PackType::kInt16Saturate,
                        PackType::kUint16Saturate, PackType::kUint8Wrap, PackType::kUint16Wrap,
                        PackType::kFloat16_4}) {
      HIRValue* pv = b.VecPack(v2, v5, pt);
      sat_sum = b.Add(sat_sum, b.ZeroExtend(b.DidSaturate(pv), TypeName::kInt64));
      pack_acc = b.VecXor(pack_acc, pv);
    }
    for (PackType pt :
         {PackType::kD3dColor, PackType::kFloat16_2, PackType::kUint2101010, PackType::kSint2101010,
          PackType::kShort2, PackType::kShort4, PackType::kUShort2, PackType::kUShort4}) {
      pack_acc = b.VecXor(pack_acc, b.VecPack(v0, v1, pt));
    }
    b.StoreContext(OffsetOfVr(17U), pack_acc);
    b.StoreContext(OffsetOfGpr(13U), sat_sum);

    // Native + D3D VecUnpack (13 formats).
    HIRValue* unp_acc = b.VecLoadConst(xello::cpu::hir::Vec128::Zero());
    for (PackType pt :
         {PackType::kSbyteHi, PackType::kSbyteLo, PackType::kShortHi, PackType::kShortLo,
          PackType::kFloat16_4, PackType::kD3dColor, PackType::kFloat16_2, PackType::kUint2101010,
          PackType::kSint2101010, PackType::kShort2, PackType::kShort4, PackType::kUShort2,
          PackType::kUShort4}) {
      unp_acc = b.VecXor(unp_acc, b.VecUnpack(v2, pt));
    }
    b.StoreContext(OffsetOfVr(18U), unp_acc);
    b.Return();
  });
}

// ============================================================================
// 11. Complete Memory (All Widths/Endian/MMIO/Dirty/Atomics/LL-SC/Fences) & Ctrl
// ============================================================================

TEST_CASE("AotCompiler complete memory, atomics, barriers, context widths & control flow",
          "[aot][hir][mem][ctrl]") {
  TestBackendEnv t1_env;
  TestBackendEnv aot_env;

  constexpr std::uint32_t k_data_base = 0x70001000U;
  constexpr std::uint32_t k_mmio_base = 0x7F000000U;
  std::uint32_t t1_mmio_val = 0xCAFE0001U;
  std::uint32_t aot_mmio_val = 0xCAFE0001U;

  REQUIRE(t1_env.mem.mmio_registry().RegisterRange(
      k_mmio_base, 0x1000U, [&](std::uint32_t) { return t1_mmio_val; },
      [&](std::uint32_t, std::uint32_t val) { t1_mmio_val = val; }, "t1_mmio"));
  REQUIRE(aot_env.mem.mmio_registry().RegisterRange(
      k_mmio_base, 0x1000U, [&](std::uint32_t) { return aot_mmio_val; },
      [&](std::uint32_t, std::uint32_t val) { aot_mmio_val = val; }, "aot_mmio"));

  // Seed guest memory identically in both environments.
  for (std::uint32_t i = 0U; i < 64U; ++i) {
    const std::uint32_t v = 0x10203040U + i * 0x01010101U;
    t1_env.mem.Write<std::uint32_t>(k_data_base + i * 4U, v);
    aot_env.mem.Write<std::uint32_t>(k_data_base + i * 4U, v);
  }

  PPCContext init{};
  init.r[3] = k_data_base;
  init.r[4] = k_mmio_base + 0x10U;
  init.r[5] = 0x0123456789ABCDEFULL;
  init.f[0] = 3.5;
  init.v[0] = {.u32 = {0x11112222U, 0x33334444U, 0x55556666U, 0x77778888U}};

  // 11a. All Load/Store widths (i8/i16/i32/i64/f32/f64/v128) in LE & BE, dirty-mark & non-low EA,
  //      MMIO volatile read/write, MemsetZero128 (hardware DC ZVA & M3 fallback), LL/SC 32+64,
  //      AtomicCompareExchange/Add/Exchange 32+64 (LE & BE), all 4 FenceKinds, LoadClock,
  //      and all Context widths (i8/i16/i32/i64/f32/f64/v128).
  VerifyHirBitExactParity(
      t1_env, aot_env, 0x82017000U, init,
      [](HIRBuilder& b) {
        HIRValue* base =
            b.Truncate(b.LoadContext(OffsetOfGpr(3U), TypeName::kInt64), TypeName::kInt32);
        HIRValue* mmio =
            b.Truncate(b.LoadContext(OffsetOfGpr(4U), TypeName::kInt64), TypeName::kInt32);
        HIRValue* r5 = b.LoadContext(OffsetOfGpr(5U), TypeName::kInt64);
        HIRValue* f0 = b.LoadContext(OffsetOfFpr(0U), TypeName::kFloat64);
        HIRValue* f0s = b.Convert(f0, TypeName::kFloat32);
        HIRValue* v0 = b.LoadContext(OffsetOfVr(0U), TypeName::kVec128);

        // Context load/store i8/i16/i32/f32/f64 (including non-promoted small context offsets).
        b.StoreContext(OffsetOfCrField(3U), b.LoadConstantUint8(0x0AU));
        HIRValue* c8 = b.LoadContext(OffsetOfCrField(3U), TypeName::kInt8);
        b.StoreContext(OffsetOfGpr(26U), b.Truncate(r5, TypeName::kInt16));
        HIRValue* c16 = b.LoadContext(OffsetOfGpr(26U), TypeName::kInt16);
        b.StoreContext(OffsetOfGpr(27U), b.Truncate(r5, TypeName::kInt32));
        HIRValue* c32 = b.LoadContext(OffsetOfGpr(27U), TypeName::kInt32);
        b.StoreContext(OffsetOfFpr(20U), f0s);
        HIRValue* cf32 = b.LoadContext(OffsetOfFpr(20U), TypeName::kFloat32);
        b.StoreContext(OffsetOfFpr(21U), b.Convert(cf32, TypeName::kFloat64));

        // Store & Load all 7 types with both MemFlags::kNone (exercises dirty-mark + EA
        // translation) and MemFlags::kBigEndian | MemFlags::kKnownVirtualLow.
        auto at = [&](std::uint32_t off) { return b.Add(base, b.LoadConstantUint32(off)); };
        b.Store(at(0x00U), b.Truncate(r5, TypeName::kInt8), MemFlags::kNone);
        b.Store(at(0x02U), b.Truncate(r5, TypeName::kInt16), MemFlags::kNone);
        b.Store(at(0x04U), b.Truncate(r5, TypeName::kInt32), MemFlags::kNone);
        b.Store(at(0x08U), r5, MemFlags::kNone);
        b.Store(at(0x10U), f0s, MemFlags::kNone);
        b.Store(at(0x18U), f0, MemFlags::kNone);
        b.Store(at(0x20U), v0, MemFlags::kNone);

        b.Store(at(0x30U), b.Truncate(r5, TypeName::kInt8),
                MemFlags::kBigEndian | MemFlags::kKnownVirtualLow);
        b.Store(at(0x32U), b.Truncate(r5, TypeName::kInt16),
                MemFlags::kBigEndian | MemFlags::kKnownVirtualLow);
        b.Store(at(0x34U), b.Truncate(r5, TypeName::kInt32),
                MemFlags::kBigEndian | MemFlags::kKnownVirtualLow);
        b.Store(at(0x38U), r5, MemFlags::kBigEndian | MemFlags::kKnownVirtualLow);
        b.Store(at(0x40U), f0s, MemFlags::kBigEndian | MemFlags::kKnownVirtualLow);
        b.Store(at(0x48U), f0, MemFlags::kBigEndian | MemFlags::kKnownVirtualLow);
        b.Store(at(0x50U), v0, MemFlags::kBigEndian | MemFlags::kKnownVirtualLow);

        HIRValue* lsum = b.ZeroExtend(c8, TypeName::kInt64);
        lsum = b.Add(lsum, b.ZeroExtend(c16, TypeName::kInt64));
        lsum = b.Add(lsum, b.ZeroExtend(c32, TypeName::kInt64));
        lsum = b.Add(lsum, b.ZeroExtend(b.Load(at(0x00U), TypeName::kInt8, MemFlags::kNone),
                                        TypeName::kInt64));
        lsum = b.Add(lsum, b.ZeroExtend(b.Load(at(0x02U), TypeName::kInt16, MemFlags::kNone),
                                        TypeName::kInt64));
        lsum = b.Add(lsum, b.ZeroExtend(b.Load(at(0x04U), TypeName::kInt32, MemFlags::kNone),
                                        TypeName::kInt64));
        lsum = b.Add(lsum, b.Load(at(0x08U), TypeName::kInt64, MemFlags::kNone));
        lsum = b.Add(lsum, b.ZeroExtend(b.Load(at(0x30U), TypeName::kInt8, MemFlags::kBigEndian),
                                        TypeName::kInt64));
        lsum = b.Add(lsum, b.ZeroExtend(b.Load(at(0x32U), TypeName::kInt16, MemFlags::kBigEndian),
                                        TypeName::kInt64));
        lsum = b.Add(lsum, b.ZeroExtend(b.Load(at(0x34U), TypeName::kInt32, MemFlags::kBigEndian),
                                        TypeName::kInt64));
        lsum = b.Add(lsum, b.Load(at(0x38U), TypeName::kInt64, MemFlags::kBigEndian));

        HIRValue* lf32_le = b.Load(at(0x10U), TypeName::kFloat32, MemFlags::kNone);
        HIRValue* lf64_le = b.Load(at(0x18U), TypeName::kFloat64, MemFlags::kNone);
        HIRValue* lf32_be = b.Load(at(0x40U), TypeName::kFloat32, MemFlags::kBigEndian);
        HIRValue* lf64_be = b.Load(at(0x48U), TypeName::kFloat64, MemFlags::kBigEndian);
        HIRValue* lv_le = b.Load(at(0x20U), TypeName::kVec128, MemFlags::kNone);
        HIRValue* lv_be = b.Load(at(0x50U), TypeName::kVec128, MemFlags::kBigEndian);
        b.StoreContext(OffsetOfFpr(15U),
                       b.FpAdd(b.FpAdd(lf64_le, lf64_be),
                               b.Convert(b.FpAdd(lf32_le, lf32_be), TypeName::kFloat64)));
        b.StoreContext(OffsetOfVr(15U), b.VecXor(lv_le, lv_be));

        // MMIO volatile read & write.
        HIRValue* mv = b.Load(mmio, TypeName::kInt32, MemFlags::kVolatile);
        b.Store(mmio, b.Add(mv, b.LoadConstantUint32(7U)), MemFlags::kVolatile);
        lsum = b.Add(lsum, b.ZeroExtend(mv, TypeName::kInt64));

        // MemsetZero128 (aligned 128-byte block at +0x80).
        b.MemsetZero128(at(0x80U), MemFlags::kNone);

        // LL/SC 32-bit & 64-bit (LE & BE).
        HIRValue* res32 = b.LoadAcquireReserve(at(0x60U), TypeName::kInt32, MemFlags::kBigEndian);
        HIRValue* ok32 = b.StoreReleaseConditional(
            at(0x60U), b.Add(res32, b.LoadConstantUint32(1U)), MemFlags::kBigEndian);
        HIRValue* res64 = b.LoadAcquireReserve(at(0x68U), TypeName::kInt64, MemFlags::kNone);
        HIRValue* ok64 = b.StoreReleaseConditional(
            at(0x68U), b.Add(res64, b.LoadConstantUint64(1ULL)), MemFlags::kNone);
        lsum = b.Add(lsum, b.Add(b.ZeroExtend(ok32, TypeName::kInt64),
                                 b.ZeroExtend(ok64, TypeName::kInt64)));

        // Atomics: CompareExchange, Add, Exchange (32-bit & 64-bit, LE & BE).
        HIRValue* old_cmpx32 = b.AtomicCompareExchange(
            at(0x70U), b.Load(at(0x70U), TypeName::kInt32, MemFlags::kBigEndian),
            b.LoadConstantUint32(0x55AA1234U), MemFlags::kBigEndian);
        HIRValue* old_cmpx64 =
            b.AtomicCompareExchange(at(0x78U), b.Load(at(0x78U), TypeName::kInt64, MemFlags::kNone),
                                    b.LoadConstantUint64(0x1122334455667788ULL), MemFlags::kNone);
        HIRValue* old_add32 =
            b.AtomicAdd(at(0x70U), b.LoadConstantUint32(5U), MemFlags::kBigEndian);
        HIRValue* old_add64 = b.AtomicAdd(at(0x78U), b.LoadConstantUint64(9ULL), MemFlags::kNone);
        HIRValue* old_xchg32 =
            b.AtomicExchange(at(0x70U), b.LoadConstantUint32(0xDEADBEEFU), MemFlags::kBigEndian);
        HIRValue* old_xchg64 = b.AtomicExchange(
            at(0x78U), b.LoadConstantUint64(0xFEEDFACECAFEBABEULL), MemFlags::kBigEndian);
        lsum = b.Xor(lsum, b.Add(old_cmpx64, b.Add(old_add64, old_xchg64)));
        lsum = b.Xor(
            lsum, b.ZeroExtend(b.Add(old_cmpx32, b.Add(old_add32, old_xchg32)), TypeName::kInt64));

        // All 4 FenceKinds.
        b.Fence(FenceKind::kFull);
        b.Fence(FenceKind::kLight);
        b.Fence(FenceKind::kDevice);
        b.Fence(FenceKind::kInstruction);

        b.StoreContext(OffsetOfGpr(10U), lsum);
        b.Return();
      },
      /*also_verify_m3_fallback=*/true, /*check_fp=*/true, /*check_vec=*/true,
      /*check_mem_addr=*/k_data_base, /*check_mem_bytes=*/0x100U,
      [&]() {
        aot_mmio_val = 0xCAFE0001U;
        for (std::uint32_t i = 0U; i < 64U; ++i) {
          aot_env.mem.Write<std::uint32_t>(k_data_base + i * 4U, 0x10203040U + i * 0x01010101U);
        }
      });

  REQUIRE(aot_mmio_val == t1_mmio_val);

  // 11b. LoadClock, Control Flow (Branch, BranchTrue/False, Call + Tail Call, CallIndirect cached
  //      hit + miss + Tail, CallExtern + Tail, Trap, DebugBreak, CompileInstructionSlice).
  std::uint64_t extern_hits = 0ULL;
  aot_env.backend.SetExternCallHandler([&](PPCContext* ctx, std::uint64_t sym_id) {
    ++extern_hits;
    ctx->r[3] += sym_id;
  });
  auto test_trap_dispatch =
      +[](void* /*backend_ptr*/, PPCContext* ctx, std::uint32_t trap_code) noexcept {
        ctx->r[29] += 1ULL;
        ctx->r[30] = trap_code;
      };

  // Callee function at 0x82018200: r3 = r3 + 100.
  const std::array<std::uint32_t, 2> callee_ppc = {{PpcAddi(3U, 3U, 100), k_blr}};
  aot_env.WriteGuestCode(0x82018200U, callee_ppc);

  AotCompiler compiler(aot_env.backend.features());
  AotCompileResult callee_comp = compiler.CompileInstructionSlice(callee_ppc, 0x82018200U);
  REQUIRE(callee_comp.ok);

  // Caller HIR testing Call (direct + tail), CallIndirect (cached hit + cached miss), CallExtern,
  // LoadClock, BranchTrue/False (both fused compare & non-fused value), Trap, DebugBreak.
  HIRBuilder bc;
  bc.SetGuestRange(0x82018000U, 0x82018180U);
  bc.SetGuestPc(0x82018000U);
  {
    HIRValue* clk = bc.LoadClock();
    bc.StoreContext(OffsetOfGpr(28U), clk);

    HIRLabel* lbl_mid = bc.NewLabel("mid");
    HIRLabel* lbl_done = bc.NewLabel("done");
    HIRValue* r3 = bc.LoadContext(OffsetOfGpr(3U), TypeName::kInt64);
    HIRValue* is_nz = bc.CompareNe(r3, bc.LoadConstantInt64(0));
    bc.BranchFalse(is_nz, lbl_done);  // fused BranchFalse
    bc.Branch(lbl_mid);

    bc.MarkLabel(lbl_mid);
    bc.Call(0x82018200U, CallFlags::kNone);  // direct AOT call
    bc.CallExtern(42ULL, CallFlags::kNone);  // extern call
    HIRValue* target =
        bc.Truncate(bc.LoadContext(OffsetOfGpr(4U), TypeName::kInt64), TypeName::kInt32);
    bc.CallIndirect(target, CallFlags::kNone);  // indirect call (tests inline CfgProfiler cache!)
    bc.DebugBreak();                            // non-terminating debug break
    // Non-fused BranchTrue (condition used twice): r5 != 0 -> lbl_done, r5 == 0 -> Trap!
    HIRValue* flg = bc.LoadContext(OffsetOfGpr(5U), TypeName::kInt64);
    bc.StoreContext(OffsetOfGpr(6U), flg);
    bc.BranchTrue(bc.Truncate(flg, TypeName::kInt8), lbl_done);
    bc.Trap(0x1234U);  // terminating trap when r5 == 0

    bc.MarkLabel(lbl_done);
    bc.CallExtern(7ULL, CallFlags::kTail);  // tail CallExtern
    bc.Return();
  }
  bc.Finalize();

  const std::array<ObservedIndirectSite, 1> indirect_sites = {{
      {.site_addr = 0x82018000U, .targets = {0x82018200U}},
  }};
  const AotCompileResult caller_comp =
      compiler.CompileHIR(bc.Module(), 0x82018000U, 0x180U, indirect_sites);
  REQUIRE(caller_comp.ok);

  // Also test hardware trap + tail direct call + tail indirect call + non-devirtualized direct
  // call.
  HIRBuilder bt;
  bt.SetGuestRange(0x82018400U, 0x82018480U);
  bt.SetGuestPc(0x82018400U);
  {
    bt.Call(0x82018200U, CallFlags::kTail);
  }
  bt.Finalize();
  AotCompileOptions non_devirt_opts{};
  non_devirt_opts.devirtualize_direct_calls = false;
  non_devirt_opts.use_hardware_trap_instruction = true;
  AotCompiler non_devirt_compiler(aot_env.backend.features(), non_devirt_opts);
  const AotCompileResult tail_comp =
      non_devirt_compiler.CompileHIR(bt.Module(), 0x82018400U, 0x80U);
  REQUIRE(tail_comp.ok);

  HIRBuilder bi;
  bi.SetGuestRange(0x82018500U, 0x82018580U);
  bi.SetGuestPc(0x82018500U);
  {
    HIRValue* t = bi.Truncate(bi.LoadContext(OffsetOfGpr(4U), TypeName::kInt64), TypeName::kInt32);
    bi.CallIndirect(t, CallFlags::kTail);
  }
  bi.Finalize();
  const std::array<ObservedIndirectSite, 1> tail_ind_sites = {{
      {.site_addr = 0x82018500U, .targets = {0x82018200U}},
  }};
  const AotCompileResult ind_tail_comp =
      compiler.CompileHIR(bi.Module(), 0x82018500U, 0x80U, tail_ind_sites);
  REQUIRE(ind_tail_comp.ok);

  // Also test hardware Trap/DebugBreak codegen (compile + audit only; don't execute brk).
  HIRBuilder btrap;
  btrap.SetGuestRange(0x82018600U, 0x82018640U);
  btrap.SetGuestPc(0x82018600U);
  btrap.Trap(1U);
  btrap.DebugBreak();
  btrap.Return();
  btrap.Finalize();
  const AotCompileResult hw_trap_comp =
      non_devirt_compiler.CompileHIR(btrap.Module(), 0x82018600U, 0x40U);
  REQUIRE(hw_trap_comp.ok);

  AotArchive ctrl_archive{};
  ctrl_archive.xex_sha256 = MakeTestXexSha256(0xB2U);
  ctrl_archive.cpu_feature_mask = ComputeCpuFeatureMask(aot_env.backend.features());
  ctrl_archive.functions = {callee_comp.function, caller_comp.function, tail_comp.function,
                            ind_tail_comp.function};

  AotLoader ctrl_loader;
  AotRuntimeSymbols ctrl_syms = AotRuntimeSymbols::FromBackend(aot_env.backend);
  ctrl_syms.trap_dispatch_fn = test_trap_dispatch;
  const AotLoadResult ctrl_load =
      ctrl_loader.LoadArchive(ctrl_archive, ctrl_syms, aot_env.backend.code_cache());
  REQUIRE(ctrl_load.ok);

  // Prime GuestClock::Global() past tick 0 (~42 ns on 24 MHz CNTVCT_EL0) so standalone -O3
  // CTest subprocesses never observe 0 on the very first LoadClock call.
  while (xello::base::GuestClock::Global().QueryGuestTickCount() == 0ULL) {
    std::this_thread::yield();
  }

  PPCContext cctx{};
  cctx.r[3] = 10ULL;
  cctx.r[4] = 0x82018200U;  // hits inline observed indirect target cache!
  cctx.r[5] = 1ULL;         // takes BranchTrue -> lbl_done -> CallExtern(7, kTail)
  REQUIRE(aot_env.backend.ExecuteHostCode(
      &cctx, aot_env.backend.code_cache().LookupCompiledEntry(0x82018000U)));
  // 10 + 100 (direct) + 42 (extern) + 100 (indirect) + 7 (tail extern) = 259.
  REQUIRE(cctx.r[3] == 259ULL);
  REQUIRE(cctx.r[28] != 0ULL);  // LoadClock returned non-zero CNTVCT-scaled ticks.
  REQUIRE(cctx.r[29] == 1ULL);  // DebugBreak dispatched once.
  REQUIRE(cctx.r[30] == 0xF000U);
  REQUIRE(extern_hits == 2ULL);

  // Second invocation with r5 == 0 falls through to Trap(0x1234U)!
  cctx.r[5] = 0ULL;
  REQUIRE(aot_env.backend.ExecuteHostCode(
      &cctx, aot_env.backend.code_cache().LookupCompiledEntry(0x82018000U)));
  REQUIRE(cctx.r[29] == 3ULL);  // +DebugBreak +Trap
  REQUIRE(cctx.r[30] == 0x1234U);

  // Execute tail direct & tail indirect entries.
  PPCContext tctx{};
  tctx.r[3] = 5ULL;
  tctx.r[4] = 0x82018200U;
  REQUIRE(aot_env.backend.ExecuteHostCode(
      &tctx, aot_env.backend.code_cache().LookupCompiledEntry(0x82018400U)));
  REQUIRE(tctx.r[3] == 105ULL);
  REQUIRE(aot_env.backend.ExecuteHostCode(
      &tctx, aot_env.backend.code_cache().LookupCompiledEntry(0x82018500U)));
  REQUIRE(tctx.r[3] == 205ULL);
}

// ============================================================================
// 12. Complete Format, Loader, Manager & Profiler Edge-Case / Error-Path Tests
// ============================================================================

TEST_CASE("AOT format, loader, manager & profiler error paths and edge cases", "[aot][edge]") {
  // 12a. AotFormatStatusName across all enum values, DefaultCacheDirectory, ComputeCpuFeatureMask.
  for (AotFormatStatus st :
       {AotFormatStatus::kOk, AotFormatStatus::kNotFound, AotFormatStatus::kIoError,
        AotFormatStatus::kTruncatedFile, AotFormatStatus::kBadMagic, AotFormatStatus::kAbiMismatch,
        AotFormatStatus::kIntegrityMismatch, AotFormatStatus::kXexHashMismatch,
        AotFormatStatus::kCpuMaskMismatch, AotFormatStatus::kCompressError,
        AotFormatStatus::kDecompressError, AotFormatStatus::kCorruptPayload}) {
    REQUIRE_FALSE(AotFormatStatusName(st).empty());
  }
  REQUIRE(AotFormatStatusName(static_cast<AotFormatStatus>(255U)) == "unknown");

  A64CpuFeatures prohib_feats{};
  prohib_feats.dczid_prohibited = true;
  prohib_feats.dczid_block_bytes = 64U;
  REQUIRE((ComputeCpuFeatureMask(prohib_feats) & cpu_mask_bits::dczid_prohibited) != 0ULL);

  // Exercise DefaultCacheDirectory() with both default empty CVar and explicit CVar override.
  RegisterAotCVars();
  const std::filesystem::path default_dir = DefaultCacheDirectory();
  REQUIRE_FALSE(default_dir.empty());
  ScopedTempDir tmp("edge");
  auto& cvar_reg = xello::base::CVarRegistry::Instance();
  (void)cvar_reg.SetFromString("cpu.aot_cache_dir", tmp.path.string(),
                               xello::base::CVarSource::kRuntimeOverride);
  REQUIRE(DefaultCacheDirectory() == tmp.path);
  const AotCacheConfig cfg_from_cvar = AotCacheConfig::FromCVars();
  REQUIRE(cfg_from_cvar.cache_dir == tmp.path);
  (void)cvar_reg.SetFromString("cpu.aot_cache_dir", "", xello::base::CVarSource::kRuntimeOverride);

  // 12b. DeserializeArchive & ReadArchiveFromFile / WriteArchiveToFile error branches.
  const auto xex = MakeTestXexSha256(0xC3U);
  AotArchive empty_arch{};
  empty_arch.xex_sha256 = xex;
  empty_arch.cpu_feature_mask = 0x55ULL;
  std::vector<std::uint8_t> bytes;
  REQUIRE(SerializeArchive(empty_arch, bytes) == AotFormatStatus::kOk);
  REQUIRE(bytes.size() >= aot_file_header_bytes);

  AotArchive decoded{};
  // Truncated buffer (< header).
  std::vector<std::uint8_t> tiny(16U, 0U);
  REQUIRE(DeserializeArchive(tiny, xex, 0x55ULL, decoded) == AotFormatStatus::kTruncatedFile);

  // Bad magic.
  auto bad_magic = bytes;
  bad_magic[0] = 'Z';
  REQUIRE(DeserializeArchive(bad_magic, xex, 0x55ULL, decoded) == AotFormatStatus::kBadMagic);

  // Unsupported format version.
  auto bad_ver = bytes;
  bad_ver[8] = 99U;
  REQUIRE(DeserializeArchive(bad_ver, xex, 0x55ULL, decoded) == AotFormatStatus::kAbiMismatch);

  // XEX hash mismatch.
  REQUIRE(DeserializeArchive(bytes, MakeTestXexSha256(0xFFU), 0x55ULL, decoded) ==
          AotFormatStatus::kXexHashMismatch);

  // Missing file & bad write path.
  REQUIRE(ReadArchiveFromFile(tmp.path / "does_not_exist.xlaot", xex, 0x55ULL, decoded) ==
          AotFormatStatus::kNotFound);
  // Creating a file whose parent is an existing regular file forces IO error.
  const std::filesystem::path blocker = tmp.path / "not_a_dir";
  {
    std::ofstream f(blocker);
    f << "x";
  }
  REQUIRE(WriteArchiveToFile(blocker / "child.xlaot", empty_arch) == AotFormatStatus::kIoError);

  // 12c. AotLoader error paths & AotRuntimeSymbols::ResolveHelper all IDs.
  TestBackendEnv env;
  const AotRuntimeSymbols syms = AotRuntimeSymbols::FromBackend(env.backend);
  REQUIRE(syms.ResolveHelper(AotHelperId::kTrapDispatchFn) != 0ULL);
  REQUIRE(syms.ResolveHelper(AotHelperId::kReserveLoad64Fn) != 0ULL);
  REQUIRE(syms.ResolveHelper(AotHelperId::kReserveStore64Fn) != 0ULL);
  REQUIRE(syms.ResolveHelper(AotHelperId::kCount) == 0ULL);

  AotLoader loader;
  REQUIRE(loader.active_function_count() == 0U);
  REQUIRE(loader.InvalidateGuestRange(0x82000000U, 0x1000U, env.backend.code_cache()) == 0U);

  // Empty archive loads cleanly with 0 functions.
  const AotLoadResult empty_res = loader.LoadArchive(empty_arch, syms, env.backend.code_cache());
  REQUIRE(empty_res.ok);
  REQUIRE(empty_res.loaded_function_count == 0U);

  // LoadWarmCache missing file -> error.
  const AotLoadResult missing_warm = loader.LoadWarmCache(tmp.path / "missing.xlaot", xex, 0x55ULL,
                                                          syms, env.backend.code_cache());
  REQUIRE_FALSE(missing_warm.ok);

  // Empty function code_words -> kCorruptPayload.
  AotArchive bad_fn_arch = empty_arch;
  AotCompiledFunction bad_fn{};
  bad_fn.guest_addr = 0x82020000U;
  bad_fn.guest_size = 4U;
  bad_fn_arch.functions.push_back(bad_fn);
  REQUIRE_FALSE(loader.LoadArchive(bad_fn_arch, syms, env.backend.code_cache()).ok);

  // Out-of-bounds relocation -> kCorruptPayload.
  bad_fn.code_words = {0xD65F03C0U};  // RET
  bad_fn.relocations = {{.code_word_offset = 64U,
                         .kind = AotRelocKind::kRelocHelperAddr,
                         .reg_index = 16U,
                         .target = 1ULL}};
  bad_fn_arch.functions = {bad_fn};
  REQUIRE_FALSE(loader.LoadArchive(bad_fn_arch, syms, env.backend.code_cache()).ok);

  // Invalid helper ID -> kCorruptPayload.
  bad_fn.code_words = {0xD2800010U, 0xF2A00010U, 0xF2C00010U, 0xF2E00010U, 0xD65F03C0U};
  bad_fn.relocations = {{.code_word_offset = 0U,
                         .kind = AotRelocKind::kRelocHelperAddr,
                         .reg_index = 16U,
                         .target = static_cast<std::uint64_t>(AotHelperId::kCount)}};
  bad_fn_arch.functions = {bad_fn};
  REQUIRE_FALSE(loader.LoadArchive(bad_fn_arch, syms, env.backend.code_cache()).ok);

  // Binary audit failure (synthetic instruction writing Apple platform register x18!).
  // `mov x18, x0` = 0xAA0003F2.
  bad_fn.relocations.clear();
  bad_fn.code_words = {0xAA0003F2U, 0xD65F03C0U};
  bad_fn_arch.functions = {bad_fn};
  REQUIRE_FALSE(loader.LoadArchive(bad_fn_arch, syms, env.backend.code_cache()).ok);

  // 12d. AotCacheManager uninitialized, disabled, sync fallback, RecordIndirectTarget & Shutdown.
  AotCacheManager uninit_mgr;
  REQUIRE_FALSE(uninit_mgr.TryLoadWarmCache(xex).ok);
  REQUIRE(uninit_mgr.RecordFunctionEntry(0x82001000U) == 0ULL);
  uninit_mgr.RecordIndirectTarget(0x82001004U, 0x82002000U);
  uninit_mgr.RegisterPdataFunctions({});
  REQUIRE(uninit_mgr.EnqueueHotFunctions(4U) == 0U);
  REQUIRE_FALSE(uninit_mgr.EnqueueCandidate({.guest_addr = 0x82001000U}));
  uninit_mgr.WaitForBackgroundIdle();
  REQUIRE(uninit_mgr.FlushCacheToDisk() == AotFormatStatus::kIoError);
  REQUIRE(uninit_mgr.InvalidateGuestRange(0x82001000U, 4U) == 0U);
  REQUIRE_FALSE(uninit_mgr.CompileFunctionSync(0x82001000U, 4U).ok);

  // Disabled config & null backend.
  AotCacheManager disabled_mgr;
  AotCacheConfig dis_cfg{};
  dis_cfg.enabled = false;
  REQUIRE(disabled_mgr.Initialize(&env.backend, dis_cfg));
  REQUIRE_FALSE(disabled_mgr.TryLoadWarmCache(xex).ok);
  disabled_mgr.Shutdown();

  AotCacheManager null_mgr;
  AotCacheConfig en_cfg{};
  en_cfg.enabled = true;
  en_cfg.cache_dir = tmp.path;
  en_cfg.enable_background_worker = false;  // exercises synchronous EnqueueCandidate path!
  REQUIRE_FALSE(null_mgr.Initialize(nullptr, en_cfg));

  // Synchronous worker-off mode: Initialize -> RecordIndirectTarget -> EnqueueCandidate -> Flush.
  AotCacheManager sync_mgr;
  REQUIRE(sync_mgr.Initialize(&env.backend, en_cfg));
  (void)sync_mgr.TryLoadWarmCache(xex);
  const std::array<std::uint32_t, 2> sync_fn = {{PpcAddi(3U, 3U, 1), k_blr}};
  env.WriteGuestCode(0x82022000U, sync_fn);
  sync_mgr.RecordIndirectTarget(0x82022004U, 0x82022000U);
  REQUIRE(sync_mgr.EnqueueCandidate({.guest_addr = 0x82022000U, .guest_end_addr = 0x82022008U}));
  REQUIRE(sync_mgr.FlushCacheToDisk() == AotFormatStatus::kOk);
  sync_mgr.Shutdown();

  // 12e. CfgProfiler hash collisions, overflow (>16 indirect targets), max_count cap, unknown keys.
  CfgProfiler small_prof(/*hot_threshold=*/2U, /*function_table_slots=*/8U,
                         /*indirect_table_slots=*/8U);
  REQUIRE(small_prof.GetExecutionCount(0x82099990U) == 0ULL);
  REQUIRE_FALSE(small_prof.IsCompiled(0x82099990U));
  small_prof.RecordIndirectTarget(0U, 0x82001000U);  // ignored
  small_prof.RecordIndirectTarget(0x82001000U, 0U);  // ignored
  small_prof.RegisterFunctionBounds(0U, 0x100U);     // ignored

  // Fill > 8 functions to exercise probe collisions and table-full fallback.
  for (std::uint32_t i = 0U; i < 10U; ++i) {
    const std::uint32_t addr = 0x82030000U + i * 0x100U;
    (void)small_prof.RecordFunctionEntry(addr);
    (void)small_prof.RecordFunctionEntry(addr);
  }
  REQUIRE(small_prof.CollectHotCandidates(0U).empty());
  REQUIRE(small_prof.CollectHotCandidates(3U).size() == 3U);

  // Fill > 16 indirect targets on one site + duplicates + probe collisions across > 8 sites.
  for (std::uint32_t t = 0U; t < 20U; ++t) {
    small_prof.RecordIndirectTarget(0x82030010U, 0x82040000U + t * 4U);
    small_prof.RecordIndirectTarget(0x82030010U, 0x82040000U + t * 4U);  // duplicate
  }
  const auto ind_sites = small_prof.GetIndirectTargetsInRange(0x82030010U, 0x82030014U);
  REQUIRE(ind_sites.size() == 1U);
  REQUIRE(ind_sites[0].targets.size() == 20U);
  for (std::uint32_t s = 1U; s < 10U; ++s) {
    small_prof.RecordIndirectTarget(0x82030010U + s * 4U, 0x82050000U);
  }

  // 12f. Corrupt zstd payload (valid SHA-256 over corrupted zstd stream -> kDecompressError) &
  //      truncated decompressed function table (valid zstd + SHA-256 -> kCorruptPayload).
  {
    auto recompute_sha256_and_deserialize = [&](std::vector<std::uint8_t>& blob) {
      std::vector<std::uint8_t> hashed;
      hashed.reserve(80U + (blob.size() - aot_file_header_bytes));
      hashed.insert(hashed.end(), blob.begin(), blob.begin() + 80);
      hashed.insert(hashed.end(), blob.begin() + static_cast<std::ptrdiff_t>(aot_file_header_bytes),
                    blob.end());
      const auto digest = ComputeSha256(hashed);
      std::memcpy(blob.data() + 80U, digest.data(), digest.size());
      AotArchive out{};
      return DeserializeArchive(blob, xex, 0x55ULL, out);
    };

    auto bad_zstd = bytes;
    if (bad_zstd.size() > aot_file_header_bytes + 4U) {
      bad_zstd[aot_file_header_bytes + 2U] ^= 0xFFU;
      REQUIRE(recompute_sha256_and_deserialize(bad_zstd) == AotFormatStatus::kDecompressError);
    }

    // Valid archive with 1 function header count claimed, but 0 bytes of function data inside zstd!
    auto bad_payload = bytes;
    bad_payload[56U] = 1U;  // function_count = 1 while decompressed payload is 0 bytes!
    REQUIRE(recompute_sha256_and_deserialize(bad_payload) == AotFormatStatus::kCorruptPayload);
  }
}

// ============================================================================
// 13. Targeted Tier-2 Optimizer, Vector i64/Scalar-Shift, Cast, Loop & Branch Parity
// ============================================================================

TEST_CASE("AotCompiler Tier-2 optimizer, Cast, i64 SIMD, scalar vec-shifts & multi-block loops",
          "[aot][hir][opt]") {
  TestBackendEnv t1_env;
  TestBackendEnv aot_env;

  constexpr std::uint32_t k_atom_addr = 0x70002000U;
  t1_env.mem.Write<std::uint64_t>(k_atom_addr, 0x0102030405060708ULL);
  aot_env.mem.Write<std::uint64_t>(k_atom_addr, 0x0102030405060708ULL);

  PPCContext init{};
  init.r[1] = 0x123456789ABCDEF0ULL;
  init.r[2] = 0x0000000000000004ULL;
  init.r[3] = 5ULL;
  init.r[4] = k_atom_addr;
  init.r[5] = 0x0000000000000020ULL;
  init.f[0] = 3.25;
  init.f[1] = -1.5;
  init.v[0] = {.u64 = {0x0001000200030004ULL, 0x8001000200030004ULL}};
  init.v[1] = {.u64 = {0x0000000100000002ULL, 0x0000000300000004ULL}};
  init.v[2] = {.f32 = {1.0F, 2.0F, 3.0F, 4.0F}};
  init.v[3] = {.u8 = {1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23, 8, 24}};

  // 13a. Cast (int<->fp direct stores), Select with kInt64 cond, Vec64 lanes, scalar VecShift,
  //      non-adjacent VecPermute, AtomicAdd 64-bit BE, negative-imm Add, algebraic reassociation,
  //      unsigned Div by power-of-2, redundant VecSwizzle of DotProduct4/VecSplat.
  VerifyHirBitExactParity(
      t1_env, aot_env, 0x82019000U, init,
      [](HIRBuilder& b) {
        HIRValue* r1 = b.LoadContext(OffsetOfGpr(1U), TypeName::kInt64);
        HIRValue* r2 = b.LoadContext(OffsetOfGpr(2U), TypeName::kInt64);
        HIRValue* r3 = b.LoadContext(OffsetOfGpr(3U), TypeName::kInt64);
        HIRValue* r4 =
            b.Truncate(b.LoadContext(OffsetOfGpr(4U), TypeName::kInt64), TypeName::kInt32);
        HIRValue* r5 = b.LoadContext(OffsetOfGpr(5U), TypeName::kInt64);
        HIRValue* w1 = b.Truncate(r1, TypeName::kInt32);
        HIRValue* f0 = b.LoadContext(OffsetOfFpr(0U), TypeName::kFloat64);
        HIRValue* f0s = b.Convert(f0, TypeName::kFloat32);
        HIRValue* v0 = b.LoadContext(OffsetOfVr(0U), TypeName::kVec128);
        HIRValue* v1 = b.LoadContext(OffsetOfVr(1U), TypeName::kVec128);
        HIRValue* v2 = b.LoadContext(OffsetOfVr(2U), TypeName::kVec128);
        HIRValue* v3 = b.LoadContext(OffsetOfVr(3U), TypeName::kVec128);

        // Non-eliminated kCast in all 4 directions (i32->f32, f32->i32, i64->f64, f64->i64).
        b.StoreContext(OffsetOfFpr(16U),
                       b.Convert(b.Cast(w1, TypeName::kFloat32), TypeName::kFloat64));
        b.StoreContext(OffsetOfGpr(16U),
                       b.ZeroExtend(b.Cast(f0s, TypeName::kInt32), TypeName::kInt64));
        b.StoreContext(OffsetOfFpr(17U), b.Cast(r1, TypeName::kFloat64));
        b.StoreContext(OffsetOfGpr(17U), b.Cast(f0, TypeName::kInt64));

        // Select with kInt64 condition (int32, int64, f32, f64, vec128).
        HIRValue* s64 = b.Select(r2, r1, r5);
        HIRValue* s32 = b.Select(r2, w1, b.Truncate(r5, TypeName::kInt32));
        HIRValue* sf64 = b.Select(r2, f0, b.LoadContext(OffsetOfFpr(1U), TypeName::kFloat64));
        HIRValue* sf32 = b.Select(r2, f0s, b.LoadConstantFloat32(9.5F));
        HIRValue* sv = b.Select(r2, v0, v1);
        b.StoreContext(OffsetOfGpr(18U), b.Xor(s64, b.ZeroExtend(s32, TypeName::kInt64)));
        b.StoreContext(OffsetOfFpr(18U), b.FpAdd(sf64, b.Convert(sf32, TypeName::kFloat64)));

        // VecLaneType::kInt64 / kUint64 across VecAdd/Sub/Mul/Min/Max/CompareEq/Gt/Ge +
        // per-lane scalar shift amounts (i8/i16/i32) + non-adjacent VecPermute!
        HIRValue* sh_sc = b.Truncate(r2, TypeName::kInt8);
        HIRValue* v64 =
            b.VecXor(b.VecAdd(v0, v1, VecLaneType::kInt64), b.VecSub(v0, v1, VecLaneType::kUint64));
        v64 = b.VecXor(v64, b.VecMul(v0, v1, VecLaneType::kInt64));
        v64 = b.VecXor(v64, b.VecMin(v0, v1, VecLaneType::kInt64));
        v64 = b.VecXor(v64, b.VecMax(v0, v1, VecLaneType::kUint64));
        v64 = b.VecXor(v64, b.VecCompareEq(v0, v1, VecLaneType::kInt64));
        v64 = b.VecXor(v64, b.VecCompareGt(v0, v1, VecLaneType::kInt64));
        v64 = b.VecXor(v64, b.VecCompareGe(v0, v1, VecLaneType::kUint64));
        for (VecLaneType lt : {VecLaneType::kInt8, VecLaneType::kInt16, VecLaneType::kInt32}) {
          v64 = b.VecXor(v64, b.VecShiftLeft(v0, sh_sc, lt, VecShiftMode::kPerLane));
          v64 = b.VecXor(v64, b.VecShiftRight(v0, sh_sc, lt, VecShiftMode::kPerLane));
          v64 = b.VecXor(v64, b.VecShiftArithRight(v0, sh_sc, lt, VecShiftMode::kPerLane));
        }
        // Non-adjacent VecPermute + redundant VecSwizzle of DotProduct4 & VecSplat(f32).
        HIRValue* perm_na = b.VecPermute(v0, v2, v3);
        HIRValue* dot_swiz = b.VecSwizzle(b.VecDotProduct4(v2, v2), 0x00U);
        HIRValue* splat_swiz = b.VecSwizzle(b.VecSplat(f0s, VecLaneType::kFloat32), 0x55U);
        b.StoreContext(
            OffsetOfVr(10U),
            b.VecXor(sv, b.VecXor(v64, b.VecXor(perm_na, b.VecAdd(dot_swiz, splat_swiz,
                                                                  VecLaneType::kFloat32)))));

        // AtomicAdd 64-bit Big-Endian.
        HIRValue* old_be64 = b.AtomicAdd(r4, b.LoadConstantUint64(0x11ULL), MemFlags::kBigEndian);

        // Tier-2 algebraic rules: Div by pow2, constant reassociation (&, |, ^, +), negative imm
        // Add.
        HIRValue* d_pow2 = b.Div(r5, b.LoadConstantUint64(8ULL), true);
        HIRValue* re_and =
            b.And(b.And(r1, b.LoadConstantUint64(0xFF00ULL)), b.LoadConstantUint64(0x0FF0ULL));
        HIRValue* re_or =
            b.Or(b.Or(r3, b.LoadConstantUint64(0x10ULL)), b.LoadConstantUint64(0x20ULL));
        HIRValue* re_xor =
            b.Xor(b.Xor(r3, b.LoadConstantUint64(0xAAULL)), b.LoadConstantUint64(0x55ULL));
        HIRValue* neg_add = b.Add(r3, b.LoadConstantInt64(-3));
        b.StoreContext(
            OffsetOfGpr(19U),
            b.Xor(old_be64, b.Add(d_pow2, b.Add(re_and, b.Add(re_or, b.Add(re_xor, neg_add))))));
        b.Return();
      },
      /*also_verify_m3_fallback=*/true, /*check_fp=*/true, /*check_vec=*/true,
      /*check_mem_addr=*/k_atom_addr, /*check_mem_bytes=*/8U,
      [&]() { aot_env.mem.Write<std::uint64_t>(k_atom_addr, 0x0102030405060708ULL); });

  // 13b. Multi-block natural loop with LICM hoistable expr, non-fallthrough Branch, fused 32-bit
  //      BranchTrue/False (covering CompareSlt/Sle/Sgt/Sge/Ult/Ule/Ugt/Uge + InvertIntCompare),
  //      and kInt64 condition BranchTrue/BranchFalse!
  VerifyHirBitExactParity(t1_env, aot_env, 0x8201A000U, init, [](HIRBuilder& b) {
    HIRLabel* lbl_loop = b.NewLabel("loop");
    HIRLabel* lbl_then = b.NewLabel("then");
    HIRLabel* lbl_else = b.NewLabel("else");
    HIRLabel* lbl_latch = b.NewLabel("latch");
    HIRLabel* lbl_exit = b.NewLabel("exit");

    HIRValue* cnt0 = b.LoadContext(OffsetOfGpr(3U), TypeName::kInt64);
    b.StoreContext(OffsetOfGpr(20U), b.LoadConstantInt64(0));
    b.StoreContext(OffsetOfGpr(21U), cnt0);
    b.Branch(lbl_loop);

    b.MarkLabel(lbl_loop);
    HIRValue* i64 = b.LoadContext(OffsetOfGpr(21U), TypeName::kInt64);
    HIRValue* inv = b.Mul(b.LoadContext(OffsetOfGpr(2U), TypeName::kInt64),
                          b.LoadConstantInt64(7));  // loop-invariant -> LICM hoist!
    HIRValue* i32 = b.Truncate(i64, TypeName::kInt32);
    // Fused 32-bit CompareSgt -> BranchTrue (also exercises non-fallthrough Branch!).
    b.BranchTrue(b.CompareSgt(i32, b.LoadConstantInt32(2)), lbl_then);
    b.Branch(lbl_else);

    b.MarkLabel(lbl_then);
    b.StoreContext(OffsetOfGpr(20U), b.Add(b.LoadContext(OffsetOfGpr(20U), TypeName::kInt64), inv));
    b.Branch(lbl_latch);

    b.MarkLabel(lbl_else);
    b.StoreContext(OffsetOfGpr(20U), b.Add(b.LoadContext(OffsetOfGpr(20U), TypeName::kInt64),
                                           b.LoadConstantInt64(3)));
    b.Branch(lbl_latch);

    b.MarkLabel(lbl_latch);
    HIRValue* next_i = b.Sub(i64, b.LoadConstantInt64(1));
    b.StoreContext(OffsetOfGpr(21U), next_i);
    // kInt64 condition on BranchTrue / BranchFalse!
    b.BranchFalse(next_i, lbl_exit);
    b.Branch(lbl_loop);

    b.MarkLabel(lbl_exit);
    // Exercise inverted CR-bit branch: !(w1 < w2) via CompareEq(CompareSlt(...), 0) -> BranchTrue!
    HIRValue* w_a = b.Truncate(b.LoadContext(OffsetOfGpr(20U), TypeName::kInt64), TypeName::kInt32);
    HIRValue* w_b = b.LoadConstantInt32(10);
    HIRLabel* lbl_fin = b.NewLabel("fin");
    HIRValue* lt = b.CompareSlt(w_a, w_b);
    HIRValue* inv_lt = b.CompareEq(lt, b.LoadConstantUint8(0U));
    b.BranchTrue(inv_lt, lbl_fin);
    b.StoreContext(OffsetOfGpr(20U), b.LoadConstantInt64(999));

    b.MarkLabel(lbl_fin);
    b.Return();
  });
}

// ============================================================================
// 14. Sprint 9 Track 2: Zero-Stall E-Core Live Background Promotion & SMC Safety
// ============================================================================

TEST_CASE(
    "Sprint 9 Track 2: AotCacheManager live-promotes hot functions on QOS_CLASS_UTILITY via "
    "batched JitCodeWriter without stalling executing guest PPC threads",
    "[aot][sprint9]") {
  ScopedTempDir tmp("s9_live_promo");
  TestBackendEnv env;

  // Install lazy Tier-1 JIT resolver so initial guest executions run Tier-1 while background
  // QOS_CLASS_UTILITY workers compile & batch-promote Tier-2 AOT functions live!
  env.backend.SetResolveCallback([&](std::uint32_t addr) -> void* {
    HIRBuilder builder;
    if (!PpcFrontend::TranslateFunction(env.mem, addr, 0U, builder).ok) {
      return nullptr;
    }
    const A64CompileResult res = env.backend.CompileHIR(builder.Module(), addr, "tier1_initial");
    return res.ok ? res.host_code : nullptr;
  });

  constexpr std::uint32_t k_base_addr = 0x82040000U;
  constexpr std::uint32_t k_leaf_count = 7U;
  // Write 7 independent hot leaf functions on separate 4 KiB pages + 1 direct BL caller -> leaf 0.
  std::vector<PdataFunctionRange> pdata;
  for (std::uint32_t i = 0U; i < k_leaf_count; ++i) {
    const std::uint32_t fn_addr = k_base_addr + i * 0x1000U;
    const std::array<std::uint32_t, 4U> code = {
        PpcAddi(5U, 3U, static_cast<std::int32_t>(i + 3U)),
        PpcMullw(5U, 5U, 4U, /*rc=*/true),
        PpcAddi(3U, 5U, static_cast<std::int32_t>(i * 7U + 1U)),
        k_blr,
    };
    env.WriteGuestCode(fn_addr, code);
    pdata.push_back(PdataFunctionRange{.start_addr = fn_addr, .end_addr = fn_addr + 16U});
  }

  constexpr std::uint32_t k_caller_addr = k_base_addr + k_leaf_count * 0x1000U;
  const std::array<std::uint32_t, 5U> caller_code = {
      PpcMflr(10U),
      EncB(static_cast<std::int32_t>(k_base_addr) - static_cast<std::int32_t>(k_caller_addr + 4U),
           false, true),
      PpcAddi(3U, 3U, 9),
      PpcMtlr(10U),
      k_blr,
  };
  env.WriteGuestCode(k_caller_addr, caller_code);
  pdata.push_back(PdataFunctionRange{.start_addr = k_caller_addr, .end_addr = k_caller_addr + 20U});

  AotCacheConfig cfg{};
  cfg.cache_dir = tmp.path;
  cfg.hot_threshold = 4ULL;
  cfg.worker_thread_count = 2U;
  cfg.enable_background_worker = true;
  cfg.enable_live_promotion = true;
  cfg.auto_save_on_shutdown = true;

  AotCacheManager manager;
  REQUIRE(manager.Initialize(&env.backend, cfg));
  (void)manager.TryLoadWarmCache(MakeTestXexSha256(0x99U));
  manager.RegisterPdataFunctions(pdata);

  // Execute all 8 functions once via Tier-1 JIT and verify none are in AOT promotion arena yet.
  for (std::uint32_t i = 0U; i < k_leaf_count; ++i) {
    const std::uint32_t fn_addr = k_base_addr + i * 0x1000U;
    CHECK(manager.LookupEntry(fn_addr) == nullptr);
    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.r[4] = 2ULL;
    REQUIRE(env.backend.Execute(&ctx, fn_addr));
    const std::uint64_t expected = (10ULL + i + 3ULL) * 2ULL + (i * 7ULL + 1ULL);
    REQUIRE(ctx.r[3] == expected);
  }
  {
    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.r[4] = 2ULL;
    REQUIRE(env.backend.Execute(&ctx, k_caller_addr));
    REQUIRE(ctx.r[3] == 36ULL);  // ((10 + 3) * 2 + 1) + 9
  }

  // Spawn a concurrent guest execution & LookupEntry thread while background QOS_CLASS_UTILITY
  // workers compile and batch-promote all 8 functions live into MAP_JIT!
  std::atomic<bool> stop_guest{false};
  std::atomic<std::uint64_t> guest_iters{0ULL};
  std::thread guest_thread([&]() {
    while (!stop_guest.load(std::memory_order_acquire) ||
           guest_iters.load(std::memory_order_relaxed) < 256ULL) {
      for (std::uint32_t i = 0U; i < k_leaf_count; ++i) {
        const std::uint32_t fn_addr = k_base_addr + i * 0x1000U;
        (void)manager.LookupEntry(fn_addr);
        PPCContext ctx{};
        ctx.r[3] = 10ULL;
        ctx.r[4] = 2ULL;
        if (!env.backend.Execute(&ctx, fn_addr)) {
          return;
        }
      }
      guest_iters.fetch_add(1ULL, std::memory_order_relaxed);
    }
  });

  for (const auto& r : pdata) {
    for (int hit = 0; hit < 5; ++hit) {
      (void)manager.RecordFunctionEntry(r.start_addr);
    }
  }
  REQUIRE(manager.EnqueueHotFunctions(16U) == pdata.size());
  manager.WaitForBackgroundIdle();

  stop_guest.store(true, std::memory_order_release);
  guest_thread.join();
  CHECK(guest_iters.load() >= 256ULL);

  const AotCacheStats st = manager.Stats();
  CHECK(st.worker_qos_class == QOS_CLASS_UTILITY);
  CHECK(st.background_compiled_functions == pdata.size());
  CHECK(st.background_promotions == pdata.size());
  CHECK(st.active_aot_functions == pdata.size());
  CHECK(st.gameplay_wx_toggles == 0ULL);
  CHECK(st.max_lookup_us > 0.0);
  CHECK(st.max_lookup_us < 100000.0);

  // Verify every promoted function now resolves directly inside the live promotion arena (without
  // warm reboot!), registers in JitSymbolTable as "aot_promoted", and executes bit-identically!
  for (std::uint32_t i = 0U; i < k_leaf_count; ++i) {
    const std::uint32_t fn_addr = k_base_addr + i * 0x1000U;
    void* const promo_ptr = manager.LookupEntry(fn_addr);
    REQUIRE(promo_ptr != nullptr);
    CHECK(manager.ContainsPromotedHostPc(reinterpret_cast<std::uintptr_t>(promo_ptr)));
    const auto sym =
        env.backend.symbol_table().LookupHostPc(reinterpret_cast<std::uintptr_t>(promo_ptr));
    REQUIRE(sym.has_value());
    CHECK(sym->guest_addr == fn_addr);
    CHECK(sym->module_name == "aot_promoted");
  }
  {
    void* const caller_promo = manager.LookupEntry(k_caller_addr);
    REQUIRE(caller_promo != nullptr);
    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.r[4] = 2ULL;
    REQUIRE(env.backend.Execute(&ctx, k_caller_addr));
    CHECK(ctx.r[3] == 36ULL);
  }

  // SMC patch leaf 0 -> must transitively evict BOTH leaf 0 and direct-BL caller k_caller_addr
  // while leaving leaves 1..6 live-promoted!
  const std::array<std::uint32_t, 2U> patched_leaf0 = {PpcAddi(3U, 0U, 777), k_blr};
  env.WriteGuestCode(k_base_addr, patched_leaf0);
  (void)env.backend.InvalidateGuestRange(k_base_addr, 4U);

  CHECK(manager.LookupEntry(k_base_addr) == nullptr);
  CHECK(manager.LookupEntry(k_caller_addr) == nullptr);
  CHECK(manager.LookupEntry(k_base_addr + 0x1000U) != nullptr);
  CHECK(manager.Stats().smc_invalidations >= 2U);
  {
    PPCContext ctx{};
    REQUIRE(env.backend.Execute(&ctx, k_caller_addr));
    CHECK(ctx.r[3] == 786ULL);  // 777 + 9
  }

  // DeactivateLiveSession retires the promotion arena without unmapping until Shutdown()!
  manager.DeactivateLiveSession();
  CHECK(manager.retired_promotion_arena_count() == 1U);
  CHECK(env.backend.code_cache().LookupCompiledEntry(k_base_addr + 0x1000U) == nullptr);
  manager.Shutdown();
  CHECK(manager.retired_promotion_arena_count() == 0U);
}
