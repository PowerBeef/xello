// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <pthread.h>
#include <span>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::aot;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;

constexpr std::uint32_t GprOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfGpr(idx));
}
constexpr std::uint32_t VrOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfVr(idx));
}
constexpr std::uint32_t LrOff() noexcept {
  return static_cast<std::uint32_t>(OffsetOfLr());
}

std::size_t CountFrecpe4s(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFFFFC00U) == 0x4EA1D800U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountFrsqrte4s(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFFFFC00U) == 0x6EA1D800U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountFdiv4s(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFE0FC00U) == 0x6E20FC00U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountFsqrt4s(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFFFFC00U) == 0x6EA1F800U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountUbfm(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0x7F800000U) == 0x53000000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountBfm(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0x7F800000U) == 0x33000000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountTbzTbnz(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0x7E000000U) == 0x36000000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountCbzCbnz(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0x7E000000U) == 0x34000000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountStlrbWzr(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFFFFC1FU) == 0x089FFC1FU) {
      ++n;
    }
  }
  return n;
}

std::size_t CountCsscMinMax(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0x7FE0F000U) == 0x1AC06000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountLdsetal(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xBFE0FC00U) == 0xB8E03000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountLdclral(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xBFE0FC00U) == 0xB8E01000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountLdeoral(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xBFE0FC00U) == 0xB8E02000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountCasal(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xBFE0FC00U) == 0x88E0FC00U) {
      ++n;
    }
  }
  return n;
}

constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

constexpr std::uint32_t EncPpcM(std::uint32_t op, std::uint32_t rs, std::uint32_t ra,
                                std::uint32_t sh, std::uint32_t mb, std::uint32_t me,
                                bool rc = false) noexcept {
  return (op << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh & 0x1FU) << 11U) |
         ((mb & 0x1FU) << 6U) | ((me & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncPpcMd(std::uint32_t rs, std::uint32_t ra, std::uint32_t sh,
                                 std::uint32_t m, std::uint32_t md_xo, bool rc = false) noexcept {
  const std::uint32_t sh_bits = ((sh & 0x1FU) << 11U) | (((sh >> 5U) & 1U) << 1U);
  const std::uint32_t m_bits = ((m & 0x1FU) << 6U) | (m & 0x20U);
  return (30U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | sh_bits | m_bits |
         ((md_xo & 7U) << 2U) | (rc ? 1U : 0U);
}

struct AotSprint3Env {
  Memory mem;
  A64Backend backend;

  explicit AotSprint3Env(const A64BackendConfig& cfg = {}) {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(0x82000000U, 0x00400000U, PageAccess::kExecuteReadWrite));
    A64BackendConfig effective = cfg;
    if (effective.code_cache_size == default_jit_pool_bytes) {
      effective.code_cache_size = 16ULL * 1024ULL * 1024ULL;
    }
    effective.install_exception_handler = false;
    REQUIRE(backend.Initialize(&mem, effective));
  }
};

AotCompileOptions MakeAotOpts(const A64Backend& backend) {
  AotCompileOptions opts{};
  opts.guest_code_base = backend.code_cache().guest_code_base();
  opts.guest_code_size = backend.code_cache().guest_code_size();
  return opts;
}

std::array<std::uint8_t, 32> MakeSha(std::uint8_t seed) {
  std::array<std::uint8_t, 32> buf{};
  for (std::size_t i = 0U; i < buf.size(); ++i) {
    buf[i] = static_cast<std::uint8_t>((seed + i * 31U) & 0xFFU);
  }
  return ComputeSha256(buf);
}

AotLoadResult LoadFunctions(AotLoader& loader, AotSprint3Env& env,
                            std::vector<AotCompiledFunction> funcs) {
  AotArchive arch{};
  arch.xex_sha256 = MakeSha(0x55U);
  arch.cpu_feature_mask = ComputeCpuFeatureMask(env.backend.features());
  arch.functions = std::move(funcs);
  const AotRuntimeSymbols syms = AotRuntimeSymbols::FromBackend(env.backend);
  return loader.LoadArchive(arch, syms, env.backend.code_cache(), &env.mem.shadow_page_table(),
                            &env.backend.symbol_table());
}

struct AotTailThreadArgs {
  A64Backend* backend = nullptr;
  PPCContext* ctx = nullptr;
  std::uint32_t entry_pc = 0U;
  bool ok = false;
};

void* RunAotTailThread(void* raw) {
  auto* args = static_cast<AotTailThreadArgs*>(raw);
  args->ok = args->backend->Execute(args->ctx, args->entry_pc);
  return nullptr;
}

}  // namespace

// ============================================================================
// CPU-OPT-11: Tier-2 FEAT_RPRES, .xlaot rpres mask bit, and FEAT_CSSC min/max
// ============================================================================

TEST_CASE("AOT CPU-OPT-11: Tier-2 FEAT_RPRES, .xlaot mask bit, M3 fallback, and FEAT_CSSC min/max",
          "[cpu][aot][sprint3]") {
  const A64CpuFeatures& host = A64CpuFeatures::DetectHost();
  CHECK(host.feat_rpres);
  CHECK((ComputeCpuFeatureMask(host) & cpu_mask_bits::rpres) != 0ULL);

  // 1. Verify .xlaot rejects archives compiled with a different FEAT_RPRES bit!
  {
    A64CpuFeatures m3 = host;
    m3.feat_rpres = false;
    CHECK((ComputeCpuFeatureMask(m3) & cpu_mask_bits::rpres) == 0ULL);

    AotArchive arch{};
    arch.xex_sha256 = MakeSha(0x77U);
    arch.cpu_feature_mask = ComputeCpuFeatureMask(host);
    std::vector<std::uint8_t> blob;
    REQUIRE(SerializeArchive(arch, blob) == AotFormatStatus::kOk);

    AotArchive decoded{};
    CHECK(DeserializeArchive(blob, arch.xex_sha256, ComputeCpuFeatureMask(m3), decoded) ==
          AotFormatStatus::kCpuMaskMismatch);
    CHECK(DeserializeArchive(blob, arch.xex_sha256, ComputeCpuFeatureMask(host), decoded) ==
          AotFormatStatus::kOk);
  }

  // 2. Tier-2 FEAT_RPRES FRECPE / FRSQRTE + 1-NR 24-bit IEEE + M3 fallback.
  {
    AotSprint3Env env;
    AotCompiler compiler(host, MakeAotOpts(env.backend));
    constexpr std::uint32_t k_recip_pc = 0x82010000U;
    constexpr std::uint32_t k_rsqrt_pc = 0x82010100U;

    HIRBuilder b_recip;
    b_recip.SetGuestRange(k_recip_pc, k_recip_pc + 16U);
    b_recip.StoreContext(VrOff(2U),
                         b_recip.VecRecip(b_recip.LoadContext(VrOff(1U), TypeName::kVec128)));
    b_recip.Return();
    b_recip.Finalize();
    const AotCompileResult cr_recip = compiler.CompileHIR(b_recip.Module(), k_recip_pc, 16U);
    REQUIRE(cr_recip.ok);
    CHECK(cr_recip.audit_report.IsClean());
    CHECK(CountFrecpe4s(cr_recip.function.code_words) == 1U);
    CHECK(CountFdiv4s(cr_recip.function.code_words) == 0U);

    HIRBuilder b_rsqrt;
    b_rsqrt.SetGuestRange(k_rsqrt_pc, k_rsqrt_pc + 16U);
    b_rsqrt.StoreContext(VrOff(2U),
                         b_rsqrt.VecRsqrt(b_rsqrt.LoadContext(VrOff(1U), TypeName::kVec128)));
    b_rsqrt.Return();
    b_rsqrt.Finalize();
    const AotCompileResult cr_rsqrt = compiler.CompileHIR(b_rsqrt.Module(), k_rsqrt_pc, 16U);
    REQUIRE(cr_rsqrt.ok);
    CHECK(cr_rsqrt.audit_report.IsClean());
    CHECK(CountFrsqrte4s(cr_rsqrt.function.code_words) == 1U);
    CHECK(CountFsqrt4s(cr_rsqrt.function.code_words) == 0U);
    CHECK(CountFdiv4s(cr_rsqrt.function.code_words) == 0U);

    AotLoader loader;
    REQUIRE(LoadFunctions(loader, env, {cr_recip.function, cr_rsqrt.function}).ok);

    for (const std::uint32_t vscr : {vscr_non_java_mask, 0U}) {
      PPCContext ctx{};
      ctx.vscr = vscr;
      ctx.v[1].f32[0] = 1.5f;
      ctx.v[1].f32[1] = 3.0f;
      ctx.v[1].f32[2] = 7.0f;
      ctx.v[1].f32[3] = 16.0f;
      REQUIRE(env.backend.Execute(&ctx, k_recip_pc));
      for (std::size_t i = 0U; i < 4U; ++i) {
        const float x = ctx.v[1].f32[i];
        const float y0 = ctx.v[2].f32[i];
        const float exact = 1.0f / x;
        CHECK(std::fabs(y0 - exact) / exact <= (1.0f / 4096.0f) + 1.0e-7f);
        const float y1 = y0 * (2.0f - x * y0);
        CHECK(std::fabs(y1 - exact) / exact < 2.5e-7f);
      }
      REQUIRE(env.backend.Execute(&ctx, k_rsqrt_pc));
      for (std::size_t i = 0U; i < 4U; ++i) {
        const float x = ctx.v[1].f32[i];
        const float y0 = ctx.v[2].f32[i];
        const float exact = 1.0f / std::sqrt(x);
        CHECK(std::fabs(y0 - exact) / exact <= 3.5e-4f);
        const float y1 = y0 * (1.5f - 0.5f * x * y0 * y0);
        CHECK(std::fabs(y1 - exact) / exact < 3.5e-7f);
      }
    }

    // M3 compiler (!feat_rpres) must emit FDIV / FSQRT+FDIV fallback.
    A64CpuFeatures m3 = host;
    m3.feat_rpres = false;
    AotCompiler m3_compiler(m3, MakeAotOpts(env.backend));
    HIRBuilder b_m3;
    b_m3.SetGuestRange(0x82010200U, 0x82010210U);
    b_m3.StoreContext(VrOff(2U), b_m3.VecRsqrt(b_m3.LoadContext(VrOff(1U), TypeName::kVec128)));
    b_m3.Return();
    b_m3.Finalize();
    const AotCompileResult cr_m3 = m3_compiler.CompileHIR(b_m3.Module(), 0x82010200U, 16U);
    REQUIRE(cr_m3.ok);
    CHECK(CountFrsqrte4s(cr_m3.function.code_words) == 0U);
    CHECK(CountFsqrt4s(cr_m3.function.code_words) == 1U);
    CHECK(CountFdiv4s(cr_m3.function.code_words) == 1U);
  }

  // 3. Tier-2 FEAT_CSSC SMIN/SMAX/UMIN/UMAX with promoted register coalescing.
  if (host.feat_cssc) {
    AotSprint3Env env;
    AotCompiler compiler(host, MakeAotOpts(env.backend));
    constexpr std::uint32_t k_pc = 0x82010500U;

    HIRBuilder b;
    b.SetGuestRange(k_pc, k_pc + 64U);
    auto* a = b.LoadContext(GprOff(3U), TypeName::kInt64);
    auto* c = b.LoadContext(GprOff(4U), TypeName::kInt64);
    b.StoreContext(GprOff(10U), b.Select(b.CompareSlt(a, c), a, c));
    b.StoreContext(GprOff(11U), b.Select(b.CompareSgt(a, c), a, c));
    b.StoreContext(GprOff(12U), b.Select(b.CompareUlt(a, c), a, c));
    b.StoreContext(GprOff(13U), b.Select(b.CompareUgt(a, c), a, c));
    b.Return();
    b.Finalize();

    const AotCompileResult cr = compiler.CompileHIR(b.Module(), k_pc, 64U);
    REQUIRE(cr.ok);
    CHECK(cr.audit_report.IsClean());
    CHECK(CountCsscMinMax(cr.function.code_words) == 4U);
    CHECK(cr.audit_report.cssc_count >= 4U);

    AotLoader loader;
    REQUIRE(LoadFunctions(loader, env, {cr.function}).ok);
    PPCContext ctx{};
    ctx.r[3] = static_cast<std::uint64_t>(-100LL);
    ctx.r[4] = 50ULL;
    REQUIRE(env.backend.Execute(&ctx, k_pc));
    CHECK(ctx.r[10] == static_cast<std::uint64_t>(-100LL));
    CHECK(ctx.r[11] == 50ULL);
    CHECK(ctx.r[12] == 50ULL);
    CHECK(ctx.r[13] == static_cast<std::uint64_t>(-100LL));
  }
}

// ============================================================================
// CPU-OPT-5: Tier-2 TBZ/TBNZ fusion + non-adjacent reschedule + alias safety
// ============================================================================

TEST_CASE("AOT CPU-OPT-5: Tier-2 TBZ/TBNZ fusion, non-adjacent reschedule, and alias safety",
          "[cpu][aot][sprint3]") {
  AotSprint3Env env;
  AotCompiler compiler(env.backend.features(), MakeAotOpts(env.backend));

  // 1. Non-adjacent ExtractBit + intervening pure ALU -> rescheduled & fused into single TBNZ!
  constexpr std::uint32_t k_resched_pc = 0x82011000U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_resched_pc, k_resched_pc + 32U);
    auto* taken = b.NewLabel("taken");
    auto* done = b.NewLabel("done");
    auto* r3 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    auto* r4 = b.LoadContext(GprOff(4U), TypeName::kInt64);
    auto* bit41 = b.ExtractBit(r3, b.LoadConstantUint64(41U));
    // Intervening pure ALU instruction between ExtractBit and BranchTrue.
    auto* sum = b.Add(r3, r4);
    b.BranchTrue(bit41, taken);
    b.StoreContext(GprOff(10U), sum);
    b.Branch(done);
    b.MarkLabel(taken);
    b.StoreContext(GprOff(10U), b.Add(sum, b.LoadConstantUint64(1000ULL)));
    b.MarkLabel(done);
    b.Return();
    b.Finalize();

    const AotCompileResult cr = compiler.CompileHIR(b.Module(), k_resched_pc, 32U);
    REQUIRE(cr.ok);
    CHECK(cr.audit_report.IsClean());
    CHECK(CountTbzTbnz(cr.function.code_words) == 1U);
    CHECK(CountUbfm(cr.function.code_words) == 0U);
    CHECK(CountCbzCbnz(cr.function.code_words) == 0U);

    AotLoader loader;
    REQUIRE(LoadFunctions(loader, env, {cr.function}).ok);
    PPCContext ctx{};
    ctx.r[3] = (1ULL << 41U) | 5ULL;
    ctx.r[4] = 7ULL;
    REQUIRE(env.backend.Execute(&ctx, k_resched_pc));
    CHECK(ctx.r[10] == ((1ULL << 41U) + 1012ULL));

    ctx.r[3] = 5ULL;
    ctx.r[4] = 7ULL;
    REQUIRE(env.backend.Execute(&ctx, k_resched_pc));
    CHECK(ctx.r[10] == 12ULL);
  }

  // 2. Promoted-alias safety: StoreContext mutates r3 AFTER ExtractBit(r3, 5) BEFORE BranchTrue!
  // PrepareBlockPromotedAliases MUST NOT alias the mutated promoted slot into the fused TBZ/TBNZ!
  constexpr std::uint32_t k_alias_pc = 0x82011100U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_alias_pc, k_alias_pc + 32U);
    auto* loop = b.NewLabel("loop");
    auto* taken = b.NewLabel("taken");
    auto* done = b.NewLabel("done");
    b.Branch(loop);
    b.MarkLabel(loop);
    auto* old_r3 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    auto* bit5 = b.ExtractBit(old_r3, b.LoadConstantUint64(5U));
    // Overwrite r3 with 0 before branching on old_r3's bit 5!
    b.StoreContext(GprOff(3U), b.LoadConstantUint64(0ULL));
    b.BranchTrue(bit5, taken);
    b.StoreContext(GprOff(10U), b.LoadConstantUint64(0x1111ULL));
    b.Branch(done);
    b.MarkLabel(taken);
    b.StoreContext(GprOff(10U), b.LoadConstantUint64(0x2222ULL));
    b.MarkLabel(done);
    b.Return();
    b.Finalize();

    const AotCompileResult cr = compiler.CompileHIR(b.Module(), k_alias_pc, 32U);
    REQUIRE(cr.ok);
    AotLoader loader;
    REQUIRE(LoadFunctions(loader, env, {cr.function}).ok);
    PPCContext ctx{};
    ctx.r[3] = (1ULL << 5U);
    REQUIRE(env.backend.Execute(&ctx, k_alias_pc));
    CHECK(ctx.r[3] == 0ULL);
    CHECK(ctx.r[10] == 0x2222ULL);
  }
}

// ============================================================================
// CPU-OPT-1: Tier-2 single-instruction UBFM/BFM with promoted reg coalescing
// ============================================================================

TEST_CASE("AOT CPU-OPT-1: Tier-2 UBFM/BFM single-insn lowering and PPC rotate-mask E2E",
          "[cpu][aot][sprint3]") {
  AotSprint3Env env;
  AotCompiler compiler(env.backend.features(), MakeAotOpts(env.backend));

  constexpr std::uint32_t k_pc = 0x82012000U;
  const std::array<std::uint32_t, 5> ppc_code = {
      EncPpcM(21U, 3U, 10U, 24U, 24U, 31U, false),  // rlwinm r10, r3, 24, 24, 31 -> UBFX
      EncPpcM(20U, 4U, 11U, 8U, 16U, 23U, false),   // rlwimi r11, r4, 8, 16, 23 -> BFI
      EncPpcMd(5U, 12U, 48U, 48U, 0U, false),       // rldicl r12, r5, 48, 48 -> UBFX
      EncPpcMd(6U, 13U, 32U, 16U, 3U, false),       // rldimi r13, r6, 32, 16 -> BFI
      k_ppc_blr,
  };
  const AotCompileResult cr = compiler.CompileInstructionSlice(ppc_code, k_pc);
  REQUIRE(cr.ok);
  CHECK(cr.audit_report.IsClean());
  CHECK(CountUbfm(cr.function.code_words) >= 2U);
  CHECK(CountBfm(cr.function.code_words) >= 2U);

  AotLoader loader;
  REQUIRE(LoadFunctions(loader, env, {cr.function}).ok);
  PPCContext ctx{};
  ctx.r[3] = 0x12345678ULL;
  ctx.r[4] = 0x000000ABULL;
  ctx.r[5] = 0xFEDCBA9876543210ULL;
  ctx.r[6] = 0x000000000000CAFEULL;
  ctx.r[11] = 0xDEADBEEFULL;
  ctx.r[13] = 0x1111222233334444ULL;
  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.r[10] == 0x56ULL);
  CHECK(ctx.r[11] == 0xDEADABEFULL);
  CHECK(ctx.r[12] == 0x7654ULL);
  CHECK(ctx.r[13] == 0x1111CAFE33334444ULL);
}

// ============================================================================
// CPU-OPT-2: Tier-2 FEAT_LSE BE AtomicAdd/Or/And/Xor 6-thread contention
// ============================================================================

TEST_CASE(
    "AOT CPU-OPT-2: Tier-2 FEAT_LSE BE AtomicAdd/Or/And/Xor 6-thread contention & DirtyTracker",
    "[cpu][aot][sprint3]") {
  AotSprint3Env env;
  AotCompiler compiler(env.backend.features(), MakeAotOpts(env.backend));

  const std::uint32_t phys_base = env.mem.AllocatePhysical(0x4000U, 0x1000U, PageAccess::kReadWrite,
                                                           PhysicalMirror::kMirror64K);
  REQUIRE(phys_base >= 0xA0000000U);
  const std::uint32_t phys_page =
      (Memory::PhysicalMirrorToPhysical(phys_base) >> DirtyTracker::page_shift);

  constexpr std::uint32_t k_or_pc = 0x82013000U;
  constexpr std::uint32_t k_and_pc = 0x82013100U;
  constexpr std::uint32_t k_xor_pc = 0x82013200U;
  constexpr std::uint32_t k_add_pc = 0x82013300U;

  auto compile_aot_atomic = [&](std::uint32_t pc, int kind) -> AotCompileResult {
    HIRBuilder b;
    b.SetGuestRange(pc, pc + 16U);
    auto* ea = b.LoadContext(GprOff(3U), TypeName::kInt32);
    auto* arg = b.LoadContext(GprOff(4U), TypeName::kInt32);
    HIRValue* old_val = nullptr;
    if (kind == 0) {
      old_val = b.AtomicOr(ea, arg, MemFlags::kBigEndian);
    } else if (kind == 1) {
      old_val = b.AtomicAnd(ea, arg, MemFlags::kBigEndian);
    } else if (kind == 2) {
      old_val = b.AtomicXor(ea, arg, MemFlags::kBigEndian);
    } else {
      old_val = b.AtomicAdd(ea, arg, MemFlags::kBigEndian);
    }
    b.StoreContext(GprOff(5U), b.ZeroExtend(old_val, TypeName::kInt64));
    b.Return();
    b.Finalize();
    return compiler.CompileHIR(b.Module(), pc, 16U);
  };

  const AotCompileResult cr_or = compile_aot_atomic(k_or_pc, 0);
  const AotCompileResult cr_and = compile_aot_atomic(k_and_pc, 1);
  const AotCompileResult cr_xor = compile_aot_atomic(k_xor_pc, 2);
  const AotCompileResult cr_add = compile_aot_atomic(k_add_pc, 3);
  REQUIRE(cr_or.ok);
  REQUIRE(cr_and.ok);
  REQUIRE(cr_xor.ok);
  REQUIRE(cr_add.ok);

  CHECK(CountLdsetal(cr_or.function.code_words) == 1U);
  CHECK(CountLdclral(cr_and.function.code_words) == 1U);
  CHECK(CountLdeoral(cr_xor.function.code_words) == 1U);
  CHECK(CountCasal(cr_add.function.code_words) >= 1U);
  CHECK(cr_or.audit_report.lse_atomic_count >= 1U);
  CHECK(cr_and.audit_report.lse_atomic_count >= 1U);
  CHECK(cr_xor.audit_report.lse_atomic_count >= 1U);

  AotLoader loader;
  REQUIRE(LoadFunctions(loader, env,
                        {cr_or.function, cr_and.function, cr_xor.function, cr_add.function})
              .ok);

  const std::uint32_t addr_or = phys_base + 0x00U;
  const std::uint32_t addr_and = phys_base + 0x80U;
  const std::uint32_t addr_xor = phys_base + 0x100U;
  const std::uint32_t addr_add = phys_base + 0x180U;

  env.mem.Write<std::uint32_t>(addr_or, 0U);
  env.mem.Write<std::uint32_t>(addr_and, 0xFFFFFFFFU);
  env.mem.Write<std::uint32_t>(addr_xor, 0U);
  env.mem.Write<std::uint32_t>(addr_add, 0U);
  env.mem.dirty_tracker().ResetAllClean();

  constexpr std::uint32_t k_threads = 6U;
  constexpr std::uint32_t k_iters = 5000U;
  std::atomic<std::uint32_t> ready{0U};
  std::atomic<bool> go{false};

  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (std::uint32_t t = 0U; t < k_threads; ++t) {
    workers.emplace_back([&, t]() {
      PPCContext ctx{};
      ctx.thread_id = t;
      ready.fetch_add(1U, std::memory_order_release);
      while (!go.load(std::memory_order_acquire)) {
      }
      const std::uint32_t or_mask = 0xFU << (t * 4U);
      const std::uint32_t and_mask = ~(0xFU << (t * 4U));
      const std::uint32_t xor_pat = (0xA1U + t * 0x11U) << (t * 4U);
      for (std::uint32_t i = 0U; i < k_iters; ++i) {
        ctx.r[3] = addr_add;
        ctx.r[4] = 1U;
        REQUIRE(env.backend.Execute(&ctx, k_add_pc));

        ctx.r[3] = addr_or;
        ctx.r[4] = or_mask;
        REQUIRE(env.backend.Execute(&ctx, k_or_pc));

        ctx.r[3] = addr_and;
        ctx.r[4] = and_mask;
        REQUIRE(env.backend.Execute(&ctx, k_and_pc));

        ctx.r[3] = addr_xor;
        ctx.r[4] = xor_pat;
        REQUIRE(env.backend.Execute(&ctx, k_xor_pc));
      }
      ctx.r[3] = addr_xor;
      ctx.r[4] = xor_pat;
      REQUIRE(env.backend.Execute(&ctx, k_xor_pc));
    });
  }

  while (ready.load(std::memory_order_acquire) < k_threads) {
  }
  go.store(true, std::memory_order_release);
  for (auto& w : workers) {
    w.join();
  }

  std::uint32_t expected_xor = 0U;
  for (std::uint32_t t = 0U; t < k_threads; ++t) {
    expected_xor ^= (0xA1U + t * 0x11U) << (t * 4U);
  }
  CHECK(env.mem.Read<std::uint32_t>(addr_add) == k_threads * k_iters);
  CHECK(env.mem.Read<std::uint32_t>(addr_or) == 0x00FFFFFFU);
  CHECK(env.mem.Read<std::uint32_t>(addr_and) == 0xFF000000U);
  CHECK(env.mem.Read<std::uint32_t>(addr_xor) == expected_xor);
  CHECK(env.mem.dirty_tracker().IsPageDirty(phys_page));
}

// ============================================================================
// CPU-OPT-3: Tier-2 100k mutual tail calls (direct B + indirect BR, 0 stack growth)
// ============================================================================

TEST_CASE(
    "AOT CPU-OPT-3: Tier-2 100k mutual tail calls via direct B & indirect BR (0 stack growth)",
    "[cpu][aot][sprint3]") {
  AotSprint3Env env;
  AotCompiler compiler(env.backend.features(), MakeAotOpts(env.backend));

  constexpr std::uint32_t k_fn_a = 0x82014000U;
  constexpr std::uint32_t k_fn_b = 0x82014100U;
  const CallFlags k_tail = CallFlags::kTail | CallFlags::kNoReturn;

  // fn_a -> direct relocatable tail B to k_fn_b.
  HIRBuilder ba;
  ba.SetGuestRange(k_fn_a, k_fn_a + 32U);
  auto* done_a = ba.NewLabel("done_a");
  auto* na = ba.LoadContext(GprOff(3U), TypeName::kInt64);
  ba.BranchTrue(ba.CompareEq(na, ba.LoadConstantUint64(0ULL)), done_a);
  ba.StoreContext(GprOff(3U), ba.Sub(na, ba.LoadConstantUint64(1ULL)));
  ba.StoreContext(GprOff(4U), ba.Add(ba.LoadContext(GprOff(4U), TypeName::kInt64),
                                     ba.LoadConstantUint64(1ULL)));
  ba.Call(k_fn_b, k_tail);
  ba.MarkLabel(done_a);
  ba.Return();
  ba.Finalize();
  const AotCompileResult cra = compiler.CompileHIR(ba.Module(), k_fn_a, 32U);
  REQUIRE(cra.ok);
  CHECK(cra.audit_report.IsClean());

  // Confirm fn_a emits a tail direct B relocation (reg_index == 1U)!
  bool found_tail_b_reloc = false;
  for (const auto& rel : cra.function.relocations) {
    if (rel.kind == AotRelocKind::kRelocDirectAotTarget && rel.target == k_fn_b &&
        rel.reg_index == 1U) {
      found_tail_b_reloc = true;
    }
  }
  CHECK(found_tail_b_reloc);

  // fn_b -> indirect tail BR through r5 (k_fn_a).
  HIRBuilder bb;
  bb.SetGuestRange(k_fn_b, k_fn_b + 32U);
  auto* done_b = bb.NewLabel("done_b");
  auto* nb = bb.LoadContext(GprOff(3U), TypeName::kInt64);
  bb.BranchTrue(bb.CompareEq(nb, bb.LoadConstantUint64(0ULL)), done_b);
  bb.StoreContext(GprOff(3U), bb.Sub(nb, bb.LoadConstantUint64(1ULL)));
  bb.StoreContext(GprOff(4U), bb.Add(bb.LoadContext(GprOff(4U), TypeName::kInt64),
                                     bb.LoadConstantUint64(1ULL)));
  bb.CallIndirect(bb.LoadContext(GprOff(5U), TypeName::kInt32), k_tail);
  bb.MarkLabel(done_b);
  bb.Return();
  bb.Finalize();
  const AotCompileResult crb = compiler.CompileHIR(bb.Module(), k_fn_b, 32U);
  REQUIRE(crb.ok);
  CHECK(crb.audit_report.IsClean());

  AotLoader loader;
  REQUIRE(LoadFunctions(loader, env, {cra.function, crb.function}).ok);

  // Run 100,000 mutual tail calls on a constrained 512 KiB pthread stack.
  PPCContext ctx{};
  ctx.r[3] = 100000ULL;
  ctx.r[4] = 0ULL;
  ctx.r[5] = k_fn_a;

  AotTailThreadArgs args{.backend = &env.backend, .ctx = &ctx, .entry_pc = k_fn_a, .ok = false};
  pthread_attr_t attr{};
  REQUIRE(pthread_attr_init(&attr) == 0);
  REQUIRE(pthread_attr_setstacksize(&attr, 512U * 1024U) == 0);
  pthread_t tid{};
  REQUIRE(pthread_create(&tid, &attr, &RunAotTailThread, &args) == 0);
  REQUIRE(pthread_join(tid, nullptr) == 0);
  pthread_attr_destroy(&attr);

  REQUIRE(args.ok);
  CHECK(ctx.r[3] == 0ULL);
  CHECK(ctx.r[4] == 100000ULL);

  // Verify BUG-03 dynamic LR redirection across a Tier-2 direct tail call!
  constexpr std::uint32_t k_alt_ret = 0x82014200U;
  constexpr std::uint32_t k_tail_mid = 0x82014300U;
  constexpr std::uint32_t k_tail_leaf = 0x82014400U;
  HIRBuilder b_alt;
  b_alt.SetGuestRange(k_alt_ret, k_alt_ret + 16U);
  b_alt.StoreContext(GprOff(3U), b_alt.LoadConstantUint64(0x7777ULL));
  b_alt.Return();
  b_alt.Finalize();
  const AotCompileResult cr_alt = compiler.CompileHIR(b_alt.Module(), k_alt_ret, 16U);
  REQUIRE(cr_alt.ok);

  HIRBuilder b_leaf;
  b_leaf.SetGuestRange(k_tail_leaf, k_tail_leaf + 16U);
  b_leaf.StoreContext(LrOff(), b_leaf.LoadConstantUint64(k_alt_ret));
  b_leaf.CallIndirect(b_leaf.LoadContext(LrOff(), TypeName::kInt32), k_tail);
  b_leaf.Finalize();
  const AotCompileResult cr_leaf = compiler.CompileHIR(b_leaf.Module(), k_tail_leaf, 16U);
  REQUIRE(cr_leaf.ok);

  HIRBuilder b_mid;
  b_mid.SetGuestRange(k_tail_mid, k_tail_mid + 16U);
  b_mid.Call(k_tail_leaf, k_tail);
  b_mid.Finalize();
  const AotCompileResult cr_mid = compiler.CompileHIR(b_mid.Module(), k_tail_mid, 16U);
  REQUIRE(cr_mid.ok);

  AotLoader lr_loader;
  REQUIRE(LoadFunctions(lr_loader, env, {cr_alt.function, cr_leaf.function, cr_mid.function}).ok);
  PPCContext lr_ctx{};
  lr_ctx.lr = 0x82014900U;
  REQUIRE(env.backend.Execute(&lr_ctx, k_tail_mid));
  CHECK(lr_ctx.r[3] == 0x7777ULL);
}

// ============================================================================
// CPU-OPT-12: Tier-2 single-page dirty mark elision (1 STLRB vs 2 STLRB)
// ============================================================================

TEST_CASE("AOT CPU-OPT-12: Tier-2 single-page dirty mark elides second STLRB",
          "[cpu][aot][sprint3]") {
  AotSprint3Env env;
  AotCompiler compiler(env.backend.features(), MakeAotOpts(env.backend));

  const std::uint32_t phys_base = env.mem.AllocatePhysical(0x4000U, 0x1000U, PageAccess::kReadWrite,
                                                           PhysicalMirror::kMirror64K);
  REQUIRE(phys_base >= 0xA0000000U);
  const std::uint32_t page0 =
      (Memory::PhysicalMirrorToPhysical(phys_base) >> DirtyTracker::page_shift);

  // 1. 16-byte aligned stvx (And(r3, ~0xF)) -> 1 STLRB.
  HIRBuilder b_vec;
  b_vec.SetGuestRange(0x82015000U, 0x82015010U);
  b_vec.Store(b_vec.And(b_vec.LoadContext(GprOff(3U), TypeName::kInt32),
                        b_vec.LoadConstantUint32(0xFFFFFFF0U)),
              b_vec.LoadContext(VrOff(1U), TypeName::kVec128), MemFlags::kBigEndian);
  b_vec.Return();
  b_vec.Finalize();
  const AotCompileResult cr_vec = compiler.CompileHIR(b_vec.Module(), 0x82015000U, 16U);
  REQUIRE(cr_vec.ok);
  CHECK(CountStlrbWzr(cr_vec.function.code_words) == 1U);

  // 2. dcbz128 -> 1 STLRB.
  HIRBuilder b_dcbz;
  b_dcbz.SetGuestRange(0x82015100U, 0x82015110U);
  b_dcbz.MemsetZero128(b_dcbz.LoadContext(GprOff(3U), TypeName::kInt32));
  b_dcbz.Return();
  b_dcbz.Finalize();
  const AotCompileResult cr_dcbz = compiler.CompileHIR(b_dcbz.Module(), 0x82015100U, 16U);
  REQUIRE(cr_dcbz.ok);
  CHECK(CountStlrbWzr(cr_dcbz.function.code_words) == 1U);

  // 3. Constant in-page 4-byte store (0x0FFC) -> 1 STLRB.
  HIRBuilder b_in;
  b_in.SetGuestRange(0x82015200U, 0x82015210U);
  b_in.Store(b_in.LoadConstantUint32(phys_base + 0x0FFCU),
             b_in.LoadContext(GprOff(4U), TypeName::kInt32), MemFlags::kBigEndian);
  b_in.Return();
  b_in.Finalize();
  const AotCompileResult cr_in = compiler.CompileHIR(b_in.Module(), 0x82015200U, 16U);
  REQUIRE(cr_in.ok);
  CHECK(CountStlrbWzr(cr_in.function.code_words) == 1U);

  // 4. Constant cross-page 4-byte store (0x0FFE) -> 2 STLRBs.
  HIRBuilder b_cross;
  b_cross.SetGuestRange(0x82015300U, 0x82015310U);
  b_cross.Store(b_cross.LoadConstantUint32(phys_base + 0x0FFEU),
                b_cross.LoadContext(GprOff(4U), TypeName::kInt32), MemFlags::kBigEndian);
  b_cross.Return();
  b_cross.Finalize();
  const AotCompileResult cr_cross = compiler.CompileHIR(b_cross.Module(), 0x82015300U, 16U);
  REQUIRE(cr_cross.ok);
  CHECK(CountStlrbWzr(cr_cross.function.code_words) == 2U);

  AotLoader loader;
  REQUIRE(LoadFunctions(loader, env, {cr_in.function, cr_cross.function}).ok);

  PPCContext ctx{};
  ctx.r[4] = 0xCAFEBABEULL;
  env.mem.dirty_tracker().ResetAllClean();
  REQUIRE(env.backend.Execute(&ctx, 0x82015200U));
  CHECK(env.mem.dirty_tracker().IsPageDirty(page0));
  CHECK(!env.mem.dirty_tracker().IsPageDirty(page0 + 1U));

  env.mem.dirty_tracker().ResetAllClean();
  REQUIRE(env.backend.Execute(&ctx, 0x82015300U));
  CHECK(env.mem.dirty_tracker().IsPageDirty(page0));
  CHECK(env.mem.dirty_tracker().IsPageDirty(page0 + 1U));
}

// ============================================================================
// CPU-OPT-5 (Large Function): Tier-2 >32 KiB TBZ/TBNZ without Xbyak err=3
// ============================================================================

TEST_CASE("AOT CPU-OPT-5: Tier-2 >32 KiB function widens TBZ/TBNZ without throwing Xbyak err=3",
          "[cpu][aot][sprint3]") {
  AotSprint3Env env;
  AotCompiler compiler(env.backend.features(), MakeAotOpts(env.backend));
  constexpr std::uint32_t k_pc = 0x82016000U;
  constexpr std::uint32_t k_steps = 1600U;

  HIRBuilder b;
  b.SetGuestRange(k_pc, k_pc + 0x4000U);
  auto* far_taken_true = b.NewLabel("far_taken_true");
  auto* far_taken_false = b.NewLabel("far_taken_false");
  auto* far_zero = b.NewLabel("far_zero");

  auto* src = b.LoadContext(GprOff(3U), TypeName::kInt64);
  auto* zflag = b.LoadContext(GprOff(4U), TypeName::kInt64);
  auto* acc = b.LoadContext(GprOff(5U), TypeName::kInt64);

  b.BranchTrue(b.ExtractBit(src, b.LoadConstantUint64(7U)), far_taken_true);
  b.BranchFalse(b.ExtractBit(src, b.LoadConstantUint64(19U)), far_taken_false);
  b.BranchTrue(b.CompareEq(zflag, b.LoadConstantUint64(0ULL)), far_zero);

  for (std::uint32_t i = 0U; i < k_steps; ++i) {
    const std::uint64_t c1 = 0x9E3779B97F4A7C15ULL + (static_cast<std::uint64_t>(i) * 0x10001ULL);
    const std::uint64_t c2 = 0xBF58476D1CE4E5B9ULL + (static_cast<std::uint64_t>(i) * 0x20003ULL);
    acc = b.Xor(b.Add(acc, b.LoadConstantUint64(c1)), b.LoadConstantUint64(c2));
  }
  b.StoreContext(GprOff(10U), acc);
  b.Return();

  b.MarkLabel(far_taken_true);
  b.StoreContext(GprOff(10U), b.LoadConstantUint64(0x1111ULL));
  b.Return();

  b.MarkLabel(far_taken_false);
  b.StoreContext(GprOff(10U), b.LoadConstantUint64(0x2222ULL));
  b.Return();

  b.MarkLabel(far_zero);
  b.StoreContext(GprOff(10U), b.LoadConstantUint64(0x3333ULL));
  b.Return();
  b.Finalize();

  int pipe_fds[2] = {-1, -1};
  REQUIRE(::pipe(pipe_fds) == 0);
  std::fflush(stderr);
  const int saved_stderr = ::dup(STDERR_FILENO);
  REQUIRE(saved_stderr >= 0);
  REQUIRE(::dup2(pipe_fds[1], STDERR_FILENO) >= 0);
  ::close(pipe_fds[1]);

  const AotCompileResult cr = compiler.CompileHIR(b.Module(), k_pc, 0x4000U);

  std::fflush(stderr);
  REQUIRE(::dup2(saved_stderr, STDERR_FILENO) >= 0);
  ::close(saved_stderr);

  std::string captured_stderr;
  std::array<char, 256> read_buf{};
  for (;;) {
    const ssize_t n = ::read(pipe_fds[0], read_buf.data(), read_buf.size());
    if (n <= 0) {
      break;
    }
    captured_stderr.append(read_buf.data(), static_cast<std::size_t>(n));
  }
  ::close(pipe_fds[0]);

  REQUIRE(cr.ok);
  const std::size_t code_bytes = cr.function.code_words.size() * sizeof(std::uint32_t);
  CHECK(code_bytes > 32768U);
  CHECK(code_bytes < 512ULL * 1024ULL);
  CHECK(captured_stderr.find("bad err=3") == std::string::npos);
  CHECK(cr.audit_report.IsClean());

  AotLoader loader;
  REQUIRE(LoadFunctions(loader, env, {cr.function}).ok);

  PPCContext ctx{};
  ctx.r[3] = (1ULL << 7U) | (1ULL << 19U);
  ctx.r[4] = 1ULL;
  ctx.r[5] = 0x42ULL;
  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.r[10] == 0x1111ULL);

  ctx.r[3] = 0ULL;
  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.r[10] == 0x2222ULL);

  ctx.r[3] = (1ULL << 19U);
  ctx.r[4] = 0ULL;
  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.r[10] == 0x3333ULL);

  ctx.r[4] = 1ULL;
  ctx.r[5] = 0x123456789ABCDEF0ULL;
  std::uint64_t expected = ctx.r[5];
  for (std::uint32_t i = 0U; i < k_steps; ++i) {
    const std::uint64_t c1 = 0x9E3779B97F4A7C15ULL + (static_cast<std::uint64_t>(i) * 0x10001ULL);
    const std::uint64_t c2 = 0xBF58476D1CE4E5B9ULL + (static_cast<std::uint64_t>(i) * 0x20003ULL);
    expected = (expected + c1) ^ c2;
  }
  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.r[10] == expected);
}

// ============================================================================
// VMX128 vupkd3d128 / vpkd3d128: Tier-2 FLOAT16_4 (rev32+fcvtl2) & D3DCOLOR
// ============================================================================

TEST_CASE("AOT VMX128: Tier-2 FLOAT16_4 words 2..3 BE halfword unpack and D3DCOLOR 1.0f bias",
          "[cpu][aot][sprint3]") {
  AotSprint3Env env;
  AotCompiler compiler(env.backend.features(), MakeAotOpts(env.backend));
  constexpr std::uint32_t k_pc = 0x82017000U;

  HIRBuilder b;
  b.SetGuestRange(k_pc, k_pc + 32U);
  auto* v_f16 = b.LoadContext(VrOff(1U), TypeName::kVec128);
  auto* v_col = b.LoadContext(VrOff(2U), TypeName::kVec128);
  auto* u_f16 = b.VecUnpack(v_f16, PackType::kFloat16_4);
  auto* p_f16 = b.VecPack(u_f16, b.LoadZero(TypeName::kVec128), PackType::kFloat16_4);
  auto* u_col = b.VecUnpack(v_col, PackType::kD3dColor);
  b.StoreContext(VrOff(10U), u_f16);
  b.StoreContext(VrOff(11U), p_f16);
  b.StoreContext(VrOff(12U), u_col);
  b.Return();
  b.Finalize();

  const AotCompileResult cr = compiler.CompileHIR(b.Module(), k_pc, 32U);
  REQUIRE(cr.ok);
  CHECK(cr.audit_report.IsClean());

  AotLoader loader;
  REQUIRE(LoadFunctions(loader, env, {cr.function}).ok);

  PPCContext ctx{};
  // Put garbage in words 0..1 to prove Tier-2 inline rev32+fcvtl2 reads ONLY words 2..3!
  ctx.v[1].u32[0] = 0x7C00FC00U;
  ctx.v[1].u32[1] = 0xDEADCAFEU;
  ctx.v[1].u32[2] = (0x3C00U << 16U) | 0x4000U;  // [1.0, 2.0]
  ctx.v[1].u32[3] = (0xC200U << 16U) | 0x4400U;  // [-3.0, 4.0]
  ctx.v[2].u32[0] = 0x11223344U;
  ctx.v[2].u32[3] = 0xFF008040U;  // A=255, R=0, G=128, B=64

  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.v[10].f32[0] == 1.0F);
  CHECK(ctx.v[10].f32[1] == 2.0F);
  CHECK(ctx.v[10].f32[2] == -3.0F);
  CHECK(ctx.v[10].f32[3] == 4.0F);
  CHECK(ctx.v[11].u32[0] == 0U);
  CHECK(ctx.v[11].u32[1] == 0U);
  CHECK(ctx.v[11].u32[2] == ctx.v[1].u32[2]);
  CHECK(ctx.v[11].u32[3] == ctx.v[1].u32[3]);
  CHECK(ctx.v[12].u32[0] == 0x3F800000U);  // R = 0
  CHECK(ctx.v[12].u32[1] == 0x3F800080U);  // G = 128
  CHECK(ctx.v[12].u32[2] == 0x3F800040U);  // B = 64
  CHECK(ctx.v[12].u32[3] == 0x3F8000FFU);  // A = 255
}
