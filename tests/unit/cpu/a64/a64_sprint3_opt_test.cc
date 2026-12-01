// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <pthread.h>
#include <span>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;
using HirVec128 = xello::cpu::hir::Vec128;

constexpr std::uint32_t GprOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfGpr(idx));
}
constexpr std::uint32_t VrOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfVr(idx));
}
constexpr std::uint32_t LrOff() noexcept {
  return static_cast<std::uint32_t>(OffsetOfLr());
}

std::span<const std::uint32_t> CodeWordsOf(const A64CompileResult& res) noexcept {
  return {static_cast<const std::uint32_t*>(res.host_code),
          res.host_code_bytes / sizeof(std::uint32_t)};
}

// Verified Apple Clang 21 ARM64 instruction word counters.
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

std::size_t CountBr(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFFFFC1FU) == 0xD61F0000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountBlr(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFFFFC1FU) == 0xD63F0000U) {
      ++n;
    }
  }
  return n;
}

// Minimal PPC instruction encoders for E2E bitfield & atomic tests.
constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

constexpr std::uint32_t EncPpcD(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                                std::int32_t imm) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(imm) & 0xFFFFU);
}

constexpr std::uint32_t EncPpcX(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                                std::uint32_t rb, std::uint32_t xo, bool rc = false) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncPpcBc(std::uint32_t bo, std::uint32_t bi,
                                 std::int32_t rel_bytes) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU);
}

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

struct Sprint3Env {
  Memory mem;
  A64Backend backend;

  explicit Sprint3Env(const A64BackendConfig& cfg = {}) {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(0x82000000U, 0x00200000U, PageAccess::kExecuteReadWrite));
    A64BackendConfig effective = cfg;
    if (effective.code_cache_size == default_jit_pool_bytes) {
      effective.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    }
    effective.install_exception_handler = false;
    REQUIRE(backend.Initialize(&mem, effective));
  }
};

}  // namespace

// ============================================================================
// CPU-OPT-11: FEAT_RPRES 12-bit FRECPE/FRSQRTE + M3 fallback
// ============================================================================

TEST_CASE("A64 CPU-OPT-11: FEAT_RPRES 12-bit FRECPE/FRSQRTE, 1-NR 24-bit IEEE, and M3 fallback",
          "[cpu][a64][sprint3]") {
  const A64CpuFeatures& host = A64CpuFeatures::DetectHost();
  INFO("Host FEAT_RPRES=" << host.feat_rpres << " FEAT_AFP=" << host.feat_afp);
  CHECK(host.feat_afp);
  CHECK(host.feat_rpres);

  // 1. Live Apple Silicon FEAT_RPRES path (single-instruction FRECPE / FRSQRTE).
  {
    Sprint3Env env;
    constexpr std::uint32_t k_recip_pc = 0x82001000U;
    constexpr std::uint32_t k_rsqrt_pc = 0x82001100U;
    constexpr std::uint32_t k_denorm_pc = 0x82001200U;

    HIRBuilder b_recip;
    b_recip.SetGuestRange(k_recip_pc, k_recip_pc + 16U);
    b_recip.StoreContext(VrOff(2U),
                         b_recip.VecRecip(b_recip.LoadContext(VrOff(1U), TypeName::kVec128)));
    b_recip.Return();
    b_recip.Finalize();
    const A64CompileResult res_recip = env.backend.CompileHIR(b_recip.Module(), k_recip_pc);
    REQUIRE(res_recip.ok);
    const auto recip_words = CodeWordsOf(res_recip);
    CHECK(AuditArm64Instructions(recip_words).IsClean());
    CHECK(CountFrecpe4s(recip_words) == 1U);
    CHECK(CountFdiv4s(recip_words) == 0U);

    HIRBuilder b_rsqrt;
    b_rsqrt.SetGuestRange(k_rsqrt_pc, k_rsqrt_pc + 16U);
    b_rsqrt.StoreContext(VrOff(2U),
                         b_rsqrt.VecRsqrt(b_rsqrt.LoadContext(VrOff(1U), TypeName::kVec128)));
    b_rsqrt.Return();
    b_rsqrt.Finalize();
    const A64CompileResult res_rsqrt = env.backend.CompileHIR(b_rsqrt.Module(), k_rsqrt_pc);
    REQUIRE(res_rsqrt.ok);
    const auto rsqrt_words = CodeWordsOf(res_rsqrt);
    CHECK(AuditArm64Instructions(rsqrt_words).IsClean());
    CHECK(CountFrsqrte4s(rsqrt_words) == 1U);
    CHECK(CountFsqrt4s(rsqrt_words) == 0U);
    CHECK(CountFdiv4s(rsqrt_words) == 0U);

    // Denormal check function in Java mode (VSCR.NJ == 0) with AH=1 active.
    HIRBuilder b_denorm;
    b_denorm.SetGuestRange(k_denorm_pc, k_denorm_pc + 16U);
    auto* v1 = b_denorm.LoadContext(VrOff(1U), TypeName::kVec128);
    auto* v2 = b_denorm.LoadContext(VrOff(2U), TypeName::kVec128);
    b_denorm.StoreContext(VrOff(3U), b_denorm.VecAdd(v1, v2, VecLaneType::kFloat32));
    b_denorm.Return();
    b_denorm.Finalize();
    const A64CompileResult res_denorm = env.backend.CompileHIR(b_denorm.Module(), k_denorm_pc);
    REQUIRE(res_denorm.ok);

    // Verify 12-bit precision + 1 NR step -> 24-bit IEEE in BOTH NJ=1 and NJ=0 (Java) modes!
    const std::array<float, 12> k_inputs = {
        1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 7.0f, 9.0f, 16.0f, 0.25f, 0.75f, 100.0f, 1024.0f,
    };
    for (const std::uint32_t vscr : {vscr_non_java_mask, 0U}) {
      for (std::size_t base = 0U; base < k_inputs.size(); base += 4U) {
        PPCContext ctx{};
        ctx.vscr = vscr;
        for (std::size_t lane = 0U; lane < 4U; ++lane) {
          ctx.v[1].f32[lane] = k_inputs[base + lane];
        }
        REQUIRE(env.backend.Execute(&ctx, k_recip_pc));
        for (std::size_t lane = 0U; lane < 4U; ++lane) {
          const float x = k_inputs[base + lane];
          const float y0 = ctx.v[2].f32[lane];
          const float exact = 1.0f / x;
          const float rel0 = std::fabs(y0 - exact) / exact;
          CHECK(rel0 <= (1.0f / 4096.0f) + 1.0e-7f);
          // 1 Newton-Raphson step must reach full 24-bit IEEE single precision.
          const float y1 = y0 * (2.0f - x * y0);
          const float rel1 = std::fabs(y1 - exact) / exact;
          CHECK(rel1 < 2.5e-7f);
        }

        REQUIRE(env.backend.Execute(&ctx, k_rsqrt_pc));
        for (std::size_t lane = 0U; lane < 4U; ++lane) {
          const float x = k_inputs[base + lane];
          const float y0 = ctx.v[2].f32[lane];
          const float exact = 1.0f / std::sqrt(x);
          const float rel0 = std::fabs(y0 - exact) / exact;
          CHECK(rel0 <= 3.5e-4f);
          // 1 Newton-Raphson step must reach full 24-bit IEEE single precision.
          const float y1 = y0 * (1.5f - 0.5f * x * y0 * y0);
          const float rel1 = std::fabs(y1 - exact) / exact;
          CHECK(rel1 < 3.5e-7f);
        }
      }
    }

    // Verify Java mode (VSCR.NJ == 0) preserves denormals bit-exact even with FPCR.AH == 1.
    PPCContext dctx{};
    dctx.vscr = 0U;
    dctx.v[1].u32[0] = 0x00400000U;  // largest subnormal / 2
    dctx.v[1].u32[1] = 0x00000001U;  // smallest positive subnormal
    dctx.v[1].u32[2] = 0x80000001U;  // smallest negative subnormal
    dctx.v[1].u32[3] = 0x007FFFFFU;  // largest subnormal
    dctx.v[2] = {};
    REQUIRE(env.backend.Execute(&dctx, k_denorm_pc));
    CHECK(dctx.v[3].u32[0] == 0x00400000U);
    CHECK(dctx.v[3].u32[1] == 0x00000001U);
    CHECK(dctx.v[3].u32[2] == 0x80000001U);
    CHECK(dctx.v[3].u32[3] == 0x007FFFFFU);
  }

  // 2. M3 fallback (!feat_rpres): must emit full-precision FDIV / FSQRT+FDIV and 0 FRECPE/FRSQRTE.
  {
    A64CpuFeatures m3 = host;
    m3.feat_rpres = false;
    A64BackendConfig cfg{};
    cfg.feature_overrides = m3;
    Sprint3Env env(cfg);

    constexpr std::uint32_t k_recip_pc = 0x82002000U;
    constexpr std::uint32_t k_rsqrt_pc = 0x82002100U;

    HIRBuilder b_recip;
    b_recip.SetGuestRange(k_recip_pc, k_recip_pc + 16U);
    b_recip.StoreContext(VrOff(2U),
                         b_recip.VecRecip(b_recip.LoadContext(VrOff(1U), TypeName::kVec128)));
    b_recip.Return();
    b_recip.Finalize();
    const A64CompileResult res_recip = env.backend.CompileHIR(b_recip.Module(), k_recip_pc);
    REQUIRE(res_recip.ok);
    CHECK(CountFrecpe4s(CodeWordsOf(res_recip)) == 0U);
    CHECK(CountFdiv4s(CodeWordsOf(res_recip)) == 1U);

    HIRBuilder b_rsqrt;
    b_rsqrt.SetGuestRange(k_rsqrt_pc, k_rsqrt_pc + 16U);
    b_rsqrt.StoreContext(VrOff(2U),
                         b_rsqrt.VecRsqrt(b_rsqrt.LoadContext(VrOff(1U), TypeName::kVec128)));
    b_rsqrt.Return();
    b_rsqrt.Finalize();
    const A64CompileResult res_rsqrt = env.backend.CompileHIR(b_rsqrt.Module(), k_rsqrt_pc);
    REQUIRE(res_rsqrt.ok);
    CHECK(CountFrsqrte4s(CodeWordsOf(res_rsqrt)) == 0U);
    CHECK(CountFsqrt4s(CodeWordsOf(res_rsqrt)) == 1U);
    CHECK(CountFdiv4s(CodeWordsOf(res_rsqrt)) == 1U);

    PPCContext ctx{};
    ctx.v[1].f32[0] = 3.0f;
    ctx.v[1].f32[1] = 7.0f;
    ctx.v[1].f32[2] = 9.0f;
    ctx.v[1].f32[3] = 16.0f;
    REQUIRE(env.backend.Execute(&ctx, k_recip_pc));
    CHECK(ctx.v[2].f32[0] == 1.0f / 3.0f);
    CHECK(ctx.v[2].f32[1] == 1.0f / 7.0f);
    REQUIRE(env.backend.Execute(&ctx, k_rsqrt_pc));
    CHECK(std::fabs(ctx.v[2].f32[2] - (1.0f / 3.0f)) < 1.0e-6f);
    CHECK(ctx.v[2].f32[3] == 0.25f);
  }
}

// ============================================================================
// CPU-OPT-11: FEAT_CSSC SMIN/SMAX/UMIN/UMAX fusion & M3 fallback
// ============================================================================

TEST_CASE("A64 CPU-OPT-11: FEAT_CSSC SMIN/SMAX/UMIN/UMAX fusion and M3 fallback",
          "[cpu][a64][sprint3]") {
  const A64CpuFeatures& host = A64CpuFeatures::DetectHost();

  auto run_minmax_suite = [](const A64CpuFeatures& feat, bool expect_cssc) {
    A64BackendConfig cfg{};
    cfg.feature_overrides = feat;
    Sprint3Env env(cfg);

    constexpr std::uint32_t k_pc = 0x82003000U;
    HIRBuilder b;
    b.SetGuestRange(k_pc, k_pc + 64U);
    auto* a64 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    auto* b64 = b.LoadContext(GprOff(4U), TypeName::kInt64);
    auto* a32 = b.LoadContext(GprOff(5U), TypeName::kInt32);
    auto* b32 = b.LoadContext(GprOff(6U), TypeName::kInt32);

    // Direct & swapped single-use Compare + Select patterns.
    auto* smin64 = b.Select(b.CompareSlt(a64, b64), a64, b64);
    auto* smax64 = b.Select(b.CompareSlt(a64, b64), b64, a64);
    auto* umin64 = b.Select(b.CompareUle(a64, b64), a64, b64);
    auto* umax64 = b.Select(b.CompareUgt(a64, b64), a64, b64);
    auto* smin32 = b.Select(b.CompareSle(a32, b32), a32, b32);
    auto* smax32 = b.Select(b.CompareSge(a32, b32), a32, b32);
    auto* umin32 = b.Select(b.CompareUlt(a32, b32), a32, b32);
    auto* umax32 = b.Select(b.CompareUge(a32, b32), a32, b32);

    // Multi-use Compare must NOT be elided while Select still computes exact max.
    auto* shared_cmp = b.CompareSgt(a64, b64);
    auto* shared_max = b.Select(shared_cmp, a64, b64);

    b.StoreContext(GprOff(10U), smin64);
    b.StoreContext(GprOff(11U), smax64);
    b.StoreContext(GprOff(12U), umin64);
    b.StoreContext(GprOff(13U), umax64);
    b.StoreContext(GprOff(14U), b.ZeroExtend(smin32, TypeName::kInt64));
    b.StoreContext(GprOff(15U), b.ZeroExtend(smax32, TypeName::kInt64));
    b.StoreContext(GprOff(16U), b.ZeroExtend(umin32, TypeName::kInt64));
    b.StoreContext(GprOff(17U), b.ZeroExtend(umax32, TypeName::kInt64));
    b.StoreContext(GprOff(18U), b.ZeroExtend(shared_cmp, TypeName::kInt64));
    b.StoreContext(GprOff(19U), shared_max);
    b.Return();
    b.Finalize();

    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_pc);
    REQUIRE(res.ok);
    const auto words = CodeWordsOf(res);
    const CodeAuditReport audit = AuditArm64Instructions(words);
    CHECK(audit.IsClean());
    if (expect_cssc) {
      CHECK(CountCsscMinMax(words) >= 8U);
      CHECK(audit.cssc_count >= 8U);
    } else {
      CHECK(CountCsscMinMax(words) == 0U);
    }

    PPCContext ctx{};
    ctx.r[3] = static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::min());
    ctx.r[4] = 42ULL;
    ctx.r[5] = 0xFFFFFFFFU;  // -1 signed, UINT32_MAX unsigned
    ctx.r[6] = 100U;
    REQUIRE(env.backend.Execute(&ctx, k_pc));
    CHECK(ctx.r[10] == static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::min()));
    CHECK(ctx.r[11] == 42ULL);
    CHECK(ctx.r[12] == 42ULL);
    CHECK(ctx.r[13] == static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::min()));
    CHECK(ctx.r[14] == 0xFFFFFFFFULL);
    CHECK(ctx.r[15] == 100ULL);
    CHECK(ctx.r[16] == 100ULL);
    CHECK(ctx.r[17] == 0xFFFFFFFFULL);
    CHECK(ctx.r[18] == 0ULL);
    CHECK(ctx.r[19] == 42ULL);

    // Swap order: r3 > r4 both signed & unsigned.
    ctx.r[3] = 900ULL;
    ctx.r[4] = 100ULL;
    REQUIRE(env.backend.Execute(&ctx, k_pc));
    CHECK(ctx.r[10] == 100ULL);
    CHECK(ctx.r[11] == 900ULL);
    CHECK(ctx.r[18] == 1ULL);
    CHECK(ctx.r[19] == 900ULL);
  };

  if (host.feat_cssc) {
    run_minmax_suite(host, true);
  }
  A64CpuFeatures no_cssc = host;
  no_cssc.feat_cssc = false;
  run_minmax_suite(no_cssc, false);
}

// ============================================================================
// CPU-OPT-5: Tier-1 constant ExtractBit UBFX + TBZ/TBNZ branch fusion
// ============================================================================

TEST_CASE("A64 CPU-OPT-5: Tier-1 constant ExtractBit UBFX and single-instruction TBZ/TBNZ fusion",
          "[cpu][a64][sprint3]") {
  Sprint3Env env;

  // 1. Standalone constant ExtractBit -> single UBFX (no LSRV/CSEL).
  {
    constexpr std::uint32_t k_pc = 0x82004000U;
    HIRBuilder b;
    b.SetGuestRange(k_pc, k_pc + 16U);
    auto* v64 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    auto* bit47 = b.ExtractBit(v64, b.LoadConstantUint64(47U));
    // Store directly to a 1-byte context slot (xer_ca) so no extra ZeroExtend uxtb UBFM is emitted.
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfXerCa()), bit47);
    b.Return();
    b.Finalize();

    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_pc);
    REQUIRE(res.ok);
    const auto words = CodeWordsOf(res);
    CHECK(AuditArm64Instructions(words).IsClean());
    CHECK(CountUbfm(words) == 1U);

    PPCContext ctx{};
    ctx.r[3] = (1ULL << 47U);
    REQUIRE(env.backend.Execute(&ctx, k_pc));
    CHECK(ctx.xer_ca == 1U);
    ctx.r[3] = ~(1ULL << 47U);
    REQUIRE(env.backend.Execute(&ctx, k_pc));
    CHECK(ctx.xer_ca == 0U);
  }

  // 2. Single-use ExtractBit + BranchTrue -> single TBNZ (0 UBFX, 0 CBZ/CBNZ).
  for (const bool branch_true : {true, false}) {
    for (const std::uint64_t bit_idx : {0ULL, 3ULL, 31ULL, 47ULL, 63ULL}) {
      const std::uint32_t pc =
          0x82004100U + (branch_true ? 0U : 0x200U) + static_cast<std::uint32_t>(bit_idx) * 4U;
      HIRBuilder b;
      b.SetGuestRange(pc, pc + 16U);
      auto* taken_lbl = b.NewLabel("taken");
      auto* done_lbl = b.NewLabel("done");
      auto* src = b.LoadContext(GprOff(3U), TypeName::kInt64);
      auto* bit = b.ExtractBit(src, b.LoadConstantUint64(bit_idx));
      if (branch_true) {
        b.BranchTrue(bit, taken_lbl);
      } else {
        b.BranchFalse(bit, taken_lbl);
      }
      b.StoreContext(GprOff(10U), b.LoadConstantUint64(0x1111ULL));
      b.Branch(done_lbl);
      b.MarkLabel(taken_lbl);
      b.StoreContext(GprOff(10U), b.LoadConstantUint64(0x2222ULL));
      b.MarkLabel(done_lbl);
      b.Return();
      b.Finalize();

      const A64CompileResult res = env.backend.CompileHIR(b.Module(), pc);
      REQUIRE(res.ok);
      const auto words = CodeWordsOf(res);
      CHECK(AuditArm64Instructions(words).IsClean());
      CHECK(CountTbzTbnz(words) == 1U);
      CHECK(CountUbfm(words) == 0U);
      CHECK(CountCbzCbnz(words) == 0U);

      PPCContext ctx{};
      ctx.r[3] = (1ULL << bit_idx);
      REQUIRE(env.backend.Execute(&ctx, pc));
      CHECK(ctx.r[10] == (branch_true ? 0x2222ULL : 0x1111ULL));

      ctx.r[3] = ~(1ULL << bit_idx);
      REQUIRE(env.backend.Execute(&ctx, pc));
      CHECK(ctx.r[10] == (branch_true ? 0x1111ULL : 0x2222ULL));
    }
  }
}

// ============================================================================
// CPU-OPT-1: Single-instruction UBFM / BFM + PPC rotate-mask E2E
// ============================================================================

TEST_CASE("A64 CPU-OPT-1: Tier-1 single-instruction UBFM/BFM and PPC rotate-mask E2E",
          "[cpu][a64][sprint3]") {
  Sprint3Env env;

  // 1. Minimal HIR kBitfieldExtract (ubfx & ubfiz, 32-bit & 64-bit) -> exactly 1 UBFM.
  {
    struct ExtractCase {
      bool is64;
      std::uint8_t src_lsb;
      std::uint8_t dst_lsb;
      std::uint8_t width;
      std::uint64_t input;
      std::uint64_t expected;
    };
    const std::array<ExtractCase, 4> cases = {{
        {.is64 = false,
         .src_lsb = 8U,
         .dst_lsb = 0U,
         .width = 12U,
         .input = 0x12345678ULL,
         .expected = 0x00000456ULL},  // 32-bit ubfx
        {.is64 = false,
         .src_lsb = 0U,
         .dst_lsb = 10U,
         .width = 8U,
         .input = 0x000000ABULL,
         .expected = 0x0002AC00ULL},  // 32-bit ubfiz
        {.is64 = true,
         .src_lsb = 20U,
         .dst_lsb = 0U,
         .width = 16U,
         .input = 0x1122334455667788ULL,
         .expected = 0x4556ULL},  // 64-bit ubfx
        {.is64 = true,
         .src_lsb = 0U,
         .dst_lsb = 36U,
         .width = 12U,
         .input = 0x0000000000000DEFULL,
         .expected = 0x0000DEF000000000ULL},  // 64-bit ubfiz
    }};

    for (std::size_t i = 0U; i < cases.size(); ++i) {
      const auto& c = cases[i];
      const std::uint32_t pc = 0x82005000U + static_cast<std::uint32_t>(i * 0x40U);
      HIRBuilder b;
      b.SetGuestRange(pc, pc + 16U);
      const TypeName ty = c.is64 ? TypeName::kInt64 : TypeName::kInt32;
      auto* src = b.LoadContext(GprOff(3U), ty);
      auto* res_val = b.BitfieldExtract(src, c.src_lsb, c.dst_lsb, c.width);
      b.StoreContext(GprOff(4U), c.is64 ? res_val : b.ZeroExtend(res_val, TypeName::kInt64));
      b.Return();
      b.Finalize();

      const A64CompileResult res = env.backend.CompileHIR(b.Module(), pc);
      REQUIRE(res.ok);
      const auto words = CodeWordsOf(res);
      CHECK(AuditArm64Instructions(words).IsClean());
      CHECK(CountUbfm(words) == 1U);

      PPCContext ctx{};
      ctx.r[3] = c.input;
      REQUIRE(env.backend.Execute(&ctx, pc));
      CHECK(ctx.r[4] == c.expected);
    }
  }

  // 2. Minimal HIR kBitfieldInsert (bfi & bfxil, 32-bit & 64-bit, incl. dst == src aliasing).
  {
    struct InsertCase {
      bool is64;
      std::uint8_t src_lsb;
      std::uint8_t dst_lsb;
      std::uint8_t width;
      std::uint64_t base;
      std::uint64_t src;
      std::uint64_t expected;
    };
    const std::array<InsertCase, 4> cases = {{
        {.is64 = false,
         .src_lsb = 0U,
         .dst_lsb = 8U,
         .width = 12U,
         .base = 0xAABBCCDDULL,
         .src = 0x00000123ULL,
         .expected = 0xAAB123DDULL},  // 32-bit bfi
        {.is64 = false,
         .src_lsb = 16U,
         .dst_lsb = 0U,
         .width = 8U,
         .base = 0xAABBCCDDULL,
         .src = 0x00550000ULL,
         .expected = 0xAABBCC55ULL},  // 32-bit bfxil
        {.is64 = true,
         .src_lsb = 0U,
         .dst_lsb = 32U,
         .width = 16U,
         .base = 0x1111222233334444ULL,
         .src = 0x000000000000CAFEULL,
         .expected = 0x1111CAFE33334444ULL},
        {.is64 = true,
         .src_lsb = 40U,
         .dst_lsb = 0U,
         .width = 16U,
         .base = 0x1111222233334444ULL,
         .src = 0x00BEEF0000000000ULL,
         .expected = 0x111122223333BEEFULL},
    }};

    for (std::size_t i = 0U; i < cases.size(); ++i) {
      const auto& c = cases[i];
      const std::uint32_t pc = 0x82005200U + static_cast<std::uint32_t>(i * 0x40U);
      HIRBuilder b;
      b.SetGuestRange(pc, pc + 16U);
      const TypeName ty = c.is64 ? TypeName::kInt64 : TypeName::kInt32;
      auto* base = b.LoadContext(GprOff(3U), ty);
      auto* src = b.LoadContext(GprOff(4U), ty);
      auto* ins = b.BitfieldInsert(base, src, c.src_lsb, c.dst_lsb, c.width);
      b.StoreContext(GprOff(5U), c.is64 ? ins : b.ZeroExtend(ins, TypeName::kInt64));
      b.StoreContext(GprOff(6U), c.is64 ? src : b.ZeroExtend(src, TypeName::kInt64));
      b.Return();
      b.Finalize();

      const A64CompileResult res = env.backend.CompileHIR(b.Module(), pc);
      REQUIRE(res.ok);
      const auto words = CodeWordsOf(res);
      CHECK(AuditArm64Instructions(words).IsClean());
      CHECK(CountBfm(words) == 1U);

      PPCContext ctx{};
      ctx.r[3] = c.base;
      ctx.r[4] = c.src;
      REQUIRE(env.backend.Execute(&ctx, pc));
      CHECK(ctx.r[5] == c.expected);
      CHECK(ctx.r[6] == (c.is64 ? c.src : (c.src & 0xFFFFFFFFULL)));
    }
  }

  // 3. Real PPC rlwinm / rlwimi / rldicl / rldicr / rldimi end-to-end.
  {
    constexpr std::uint32_t k_pc = 0x82005500U;
    // rlwinm r10, r3, 24, 24, 31  -> extract byte 2 (>> 8 & 0xFF) -> UBFX
    // rlwimi r11, r4, 8, 16, 23   -> insert low 8 bits of r4 into bits [15:8] of r11 -> BFI
    // rldicl r12, r5, 48, 48      -> extract bits [31:16] of r5 (>> 16 & 0xFFFF) -> UBFX
    // rldimi r13, r6, 32, 16      -> insert low 16 bits of r6 into bits [47:32] of r13 -> BFI
    // rlwinm r14, r3, 4, 28, 3    -> wrapping mask (mb=28 > me=3): keeps bits [31:28] & [3:0]
    const std::array<std::uint32_t, 6> ppc_code = {
        EncPpcM(21U, 3U, 10U, 24U, 24U, 31U, false), EncPpcM(20U, 4U, 11U, 8U, 16U, 23U, false),
        EncPpcMd(5U, 12U, 48U, 48U, 0U, false),      EncPpcMd(6U, 13U, 32U, 16U, 3U, false),
        EncPpcM(21U, 3U, 14U, 4U, 28U, 3U, false),   k_ppc_blr,
    };

    HIRBuilder b;
    const PpcTranslateResult tr = PpcFrontend::TranslateInstructionSlice(ppc_code, k_pc, b);
    REQUIRE(tr.ok);
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_pc);
    REQUIRE(res.ok);
    const auto words = CodeWordsOf(res);
    CHECK(AuditArm64Instructions(words).IsClean());
    CHECK(CountUbfm(words) >= 2U);
    CHECK(CountBfm(words) >= 2U);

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
    // Per PowerISA 2.02 64-bit rlwinm with wrapping MB > ME (mb=28, me=3):
    // mask = MASK(60, 35) = 0xFFFFFFFFF000000F applied to (rot4 || rot4).
    const std::uint32_t rot4 = std::rotl(static_cast<std::uint32_t>(0x12345678U), 4);
    const std::uint64_t expected_wrap =
        (static_cast<std::uint64_t>(rot4) << 32U) | static_cast<std::uint64_t>(rot4 & 0xF000000FU);
    CHECK(ctx.r[14] == expected_wrap);
  }
}

// ============================================================================
// CPU-OPT-2: FEAT_LSE BE/LE AtomicAdd/Or/And/Xor 6-thread contention + DirtyTracker
// ============================================================================

TEST_CASE("A64 CPU-OPT-2: FEAT_LSE BE AtomicAdd/Or/And/Xor 6-thread contention & DirtyTracker",
          "[cpu][a64][sprint3]") {
  Sprint3Env env;

  // Allocate physical-backed RAM at 0xA0010000 (page 0x10).
  const std::uint32_t phys_base = env.mem.AllocatePhysical(0x4000U, 0x1000U, PageAccess::kReadWrite,
                                                           PhysicalMirror::kMirror64K);
  REQUIRE(phys_base >= 0xA0000000U);
  const std::uint32_t phys_page =
      (Memory::PhysicalMirrorToPhysical(phys_base) >> DirtyTracker::page_shift);

  constexpr std::uint32_t k_or_pc = 0x82006000U;
  constexpr std::uint32_t k_and_pc = 0x82006100U;
  constexpr std::uint32_t k_xor_pc = 0x82006200U;
  constexpr std::uint32_t k_add_pc = 0x82006300U;
  constexpr std::uint32_t k_ppc_or_pc = 0x82006400U;

  const MemFlags k_be = MemFlags::kBigEndian;

  // Compile BE AtomicOr, AtomicAnd, AtomicXor, AtomicAdd.
  auto compile_atomic = [&](std::uint32_t pc, int kind) -> A64CompileResult {
    HIRBuilder b;
    b.SetGuestRange(pc, pc + 16U);
    auto* ea = b.LoadContext(GprOff(3U), TypeName::kInt32);
    auto* arg = b.LoadContext(GprOff(4U), TypeName::kInt32);
    HIRValue* old_val = nullptr;
    if (kind == 0) {
      old_val = b.AtomicOr(ea, arg, k_be);
    } else if (kind == 1) {
      old_val = b.AtomicAnd(ea, arg, k_be);
    } else if (kind == 2) {
      old_val = b.AtomicXor(ea, arg, k_be);
    } else {
      old_val = b.AtomicAdd(ea, arg, k_be);
    }
    b.StoreContext(GprOff(5U), b.ZeroExtend(old_val, TypeName::kInt64));
    b.Return();
    b.Finalize();
    return env.backend.CompileHIR(b.Module(), pc);
  };

  const A64CompileResult res_or = compile_atomic(k_or_pc, 0);
  const A64CompileResult res_and = compile_atomic(k_and_pc, 1);
  const A64CompileResult res_xor = compile_atomic(k_xor_pc, 2);
  const A64CompileResult res_add = compile_atomic(k_add_pc, 3);
  REQUIRE(res_or.ok);
  REQUIRE(res_and.ok);
  REQUIRE(res_xor.ok);
  REQUIRE(res_add.ok);

  CHECK(AuditArm64Instructions(CodeWordsOf(res_or)).IsClean());
  CHECK(CountLdsetal(CodeWordsOf(res_or)) == 1U);
  CHECK(AuditArm64Instructions(CodeWordsOf(res_or)).lse_atomic_count >= 1U);

  CHECK(AuditArm64Instructions(CodeWordsOf(res_and)).IsClean());
  CHECK(CountLdclral(CodeWordsOf(res_and)) == 1U);
  CHECK(AuditArm64Instructions(CodeWordsOf(res_and)).lse_atomic_count >= 1U);

  CHECK(AuditArm64Instructions(CodeWordsOf(res_xor)).IsClean());
  CHECK(CountLdeoral(CodeWordsOf(res_xor)) == 1U);
  CHECK(AuditArm64Instructions(CodeWordsOf(res_xor)).lse_atomic_count >= 1U);

  CHECK(AuditArm64Instructions(CodeWordsOf(res_add)).IsClean());
  CHECK(CountCasal(CodeWordsOf(res_add)) >= 1U);

  // Verify single-thread BE old-value semantics AND DirtyTracker marks after each op.
  const std::uint32_t addr_or = phys_base + 0x00U;
  const std::uint32_t addr_and = phys_base + 0x80U;
  const std::uint32_t addr_xor = phys_base + 0x100U;
  const std::uint32_t addr_add = phys_base + 0x180U;

  env.mem.Write<std::uint32_t>(addr_or, 0x12000034U);
  env.mem.Write<std::uint32_t>(addr_and, 0xFF00FF00U);
  env.mem.Write<std::uint32_t>(addr_xor, 0xA5A55A5AU);
  env.mem.Write<std::uint32_t>(addr_add, 1000U);

  auto verify_dirty_after = [&](std::uint32_t pc, std::uint32_t addr, std::uint32_t arg,
                                std::uint32_t expected_old, std::uint32_t expected_new) {
    env.mem.dirty_tracker().ResetAllClean();
    REQUIRE(!env.mem.dirty_tracker().IsPageDirty(phys_page));
    PPCContext ctx{};
    ctx.r[3] = addr;
    ctx.r[4] = arg;
    REQUIRE(env.backend.Execute(&ctx, pc));
    CHECK(ctx.r[5] == expected_old);
    CHECK(env.mem.Read<std::uint32_t>(addr) == expected_new);
    CHECK(env.mem.dirty_tracker().IsPageDirty(phys_page));
    CHECK(!env.mem.dirty_tracker().IsPageDirty(phys_page + 1U));
  };

  verify_dirty_after(k_or_pc, addr_or, 0x00AB0000U, 0x12000034U, 0x12AB0034U);
  verify_dirty_after(k_and_pc, addr_and, 0x0F0FFFF0U, 0xFF00FF00U, 0x0F00FF00U);
  verify_dirty_after(k_xor_pc, addr_xor, 0xFFFF0000U, 0xA5A55A5AU, 0x5A5A5A5AU);
  verify_dirty_after(k_add_pc, addr_add, 234U, 1000U, 1234U);

  // Real PPC64 `lwarx r5, 0, r3; or r6, r5, r4; stwcx. r6, 0, r3; bne- -12; blr` -> LSE fused!
  {
    const std::array<std::uint32_t, 5> ppc_atomic_or = {
        EncPpcX(31U, 5U, 0U, 3U, 20U, false),   // lwarx r5, 0, r3
        EncPpcX(31U, 5U, 6U, 4U, 444U, false),  // or r6, r5, r4
        EncPpcX(31U, 6U, 0U, 3U, 150U, true),   // stwcx. r6, 0, r3
        EncPpcBc(4U, 2U, -12),                  // bne cr0, -12
        k_ppc_blr,
    };
    HIRBuilder b;
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(ppc_atomic_or, k_ppc_or_pc, b);
    REQUIRE(tr.ok);
    const A64CompileResult res_ppc = env.backend.CompileHIR(b.Module(), k_ppc_or_pc);
    REQUIRE(res_ppc.ok);
    CHECK(AuditArm64Instructions(CodeWordsOf(res_ppc)).IsClean());
    CHECK(CountLdsetal(CodeWordsOf(res_ppc)) >= 1U);
  }

  // Real PPC64 `lwarx r5, 0, r3; addi r6, r5, 1; stwcx. r6, 0, r3; bne- -12; blr` -> CASAL fused!
  constexpr std::uint32_t k_ppc_add_pc = 0x82006500U;
  {
    const std::array<std::uint32_t, 5> ppc_atomic_add = {
        EncPpcX(31U, 5U, 0U, 3U, 20U, false),  // lwarx r5, 0, r3
        EncPpcD(14U, 6U, 5U, 1),               // addi r6, r5, 1
        EncPpcX(31U, 6U, 0U, 3U, 150U, true),  // stwcx. r6, 0, r3
        EncPpcBc(4U, 2U, -12),                 // bne cr0, -12
        k_ppc_blr,
    };
    HIRBuilder b;
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(ppc_atomic_add, k_ppc_add_pc, b);
    REQUIRE(tr.ok);
    const A64CompileResult res_ppc = env.backend.CompileHIR(b.Module(), k_ppc_add_pc);
    REQUIRE(res_ppc.ok);
    CHECK(AuditArm64Instructions(CodeWordsOf(res_ppc)).IsClean());
    CHECK(CountCasal(CodeWordsOf(res_ppc)) >= 1U);
  }

  // 6-thread concurrent contention test on BE AtomicAdd / Or / And / Xor + PPC lwarx/stwcx.
  env.mem.Write<std::uint32_t>(addr_add, 0U);
  env.mem.Write<std::uint32_t>(addr_or, 0U);
  env.mem.Write<std::uint32_t>(addr_and, 0xFFFFFFFFU);
  env.mem.Write<std::uint32_t>(addr_xor, 0U);
  const std::uint32_t addr_ppc_or = phys_base + 0x200U;
  const std::uint32_t addr_ppc_add = phys_base + 0x280U;
  env.mem.Write<std::uint32_t>(addr_ppc_or, 0U);
  env.mem.Write<std::uint32_t>(addr_ppc_add, 0U);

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

        ctx.r[3] = addr_ppc_or;
        ctx.r[4] = or_mask;
        REQUIRE(env.backend.Execute(&ctx, k_ppc_or_pc));

        ctx.r[3] = addr_ppc_add;
        REQUIRE(env.backend.Execute(&ctx, k_ppc_add_pc));
      }
      // One extra XOR so total count per thread is odd (k_iters + 1 = 5001).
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
  CHECK(env.mem.Read<std::uint32_t>(addr_ppc_or) == 0x00FFFFFFU);
  CHECK(env.mem.Read<std::uint32_t>(addr_ppc_add) == k_threads * k_iters);
}

// ============================================================================
// CPU-OPT-3: Frame-unwound tail calls (100k iters, 0 stack growth) & direct kCall
// ============================================================================

namespace {
struct TailThreadArgs {
  A64Backend* backend = nullptr;
  PPCContext* ctx = nullptr;
  std::uint32_t entry_pc = 0U;
  bool ok = false;
};

void* RunTailCallThread(void* raw) {
  auto* args = static_cast<TailThreadArgs*>(raw);
  args->ok = args->backend->Execute(args->ctx, args->entry_pc);
  return nullptr;
}
}  // namespace

TEST_CASE("A64 CPU-OPT-3: 100k mutual tail calls with zero stack growth, direct kCall SMC & BUG-03",
          "[cpu][a64][sprint3]") {
  Sprint3Env env;

  constexpr std::uint32_t k_fn_a = 0x82007000U;
  constexpr std::uint32_t k_fn_b = 0x82007100U;
  const CallFlags k_tail = CallFlags::kTail | CallFlags::kNoReturn;

  // fn_a: if (r3 == 0) return; r3 -= 1; r4 += 1; tail-call direct k_fn_b.
  {
    HIRBuilder b;
    b.SetGuestRange(k_fn_a, k_fn_a + 32U);
    auto* done = b.NewLabel("done");
    auto* n = b.LoadContext(GprOff(3U), TypeName::kInt64);
    b.BranchTrue(b.CompareEq(n, b.LoadConstantUint64(0ULL)), done);
    b.StoreContext(GprOff(3U), b.Sub(n, b.LoadConstantUint64(1ULL)));
    auto* acc = b.LoadContext(GprOff(4U), TypeName::kInt64);
    b.StoreContext(GprOff(4U), b.Add(acc, b.LoadConstantUint64(1ULL)));
    b.Call(k_fn_b, k_tail);
    b.MarkLabel(done);
    b.Return();
    b.Finalize();
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_fn_a);
    REQUIRE(res.ok);
    CHECK(AuditArm64Instructions(CodeWordsOf(res)).IsClean());
    CHECK(CountBr(CodeWordsOf(res)) >= 1U);
    CHECK(CountBlr(CodeWordsOf(res)) == 0U);
  }

  // fn_b: if (r3 == 0) return; r3 -= 1; r4 += 1; tail-call indirect r5 (k_fn_a).
  {
    HIRBuilder b;
    b.SetGuestRange(k_fn_b, k_fn_b + 32U);
    auto* done = b.NewLabel("done");
    auto* n = b.LoadContext(GprOff(3U), TypeName::kInt64);
    b.BranchTrue(b.CompareEq(n, b.LoadConstantUint64(0ULL)), done);
    b.StoreContext(GprOff(3U), b.Sub(n, b.LoadConstantUint64(1ULL)));
    auto* acc = b.LoadContext(GprOff(4U), TypeName::kInt64);
    b.StoreContext(GprOff(4U), b.Add(acc, b.LoadConstantUint64(1ULL)));
    b.CallIndirect(b.LoadContext(GprOff(5U), TypeName::kInt32), k_tail);
    b.MarkLabel(done);
    b.Return();
    b.Finalize();
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_fn_b);
    REQUIRE(res.ok);
    CHECK(AuditArm64Instructions(CodeWordsOf(res)).IsClean());
    CHECK(CountBr(CodeWordsOf(res)) >= 1U);
    CHECK(CountBlr(CodeWordsOf(res)) == 0U);
  }

  // Execute 100,000 mutual tail calls on a constrained 512 KiB pthread stack:
  // any host frame leak (>= 16 B/call = 1.6 MiB) would deterministically overflow!
  PPCContext ctx{};
  ctx.r[3] = 100000ULL;
  ctx.r[4] = 0ULL;
  ctx.r[5] = k_fn_a;

  TailThreadArgs args{.backend = &env.backend, .ctx = &ctx, .entry_pc = k_fn_a, .ok = false};
  pthread_attr_t attr{};
  REQUIRE(pthread_attr_init(&attr) == 0);
  REQUIRE(pthread_attr_setstacksize(&attr, 512U * 1024U) == 0);
  pthread_t tid{};
  REQUIRE(pthread_create(&tid, &attr, &RunTailCallThread, &args) == 0);
  REQUIRE(pthread_join(tid, nullptr) == 0);
  pthread_attr_destroy(&attr);

  REQUIRE(args.ok);
  CHECK(ctx.r[3] == 0ULL);
  CHECK(ctx.r[4] == 100000ULL);

  // Direct kCall fast path SMC coherence + BUG-03 dynamic LR across tail call.
  // Place k_caller and k_callee on distinct 4 KiB pages so invalidating k_callee does not also
  // invalidate k_caller.
  constexpr std::uint32_t k_caller = 0x82008000U;
  constexpr std::uint32_t k_callee = 0x8200B000U;
  constexpr std::uint32_t k_alt_ret = 0x8200C000U;
  constexpr std::uint32_t k_tail_mid = 0x8200D000U;
  constexpr std::uint32_t k_tail_leaf = 0x8200E000U;

  auto compile_const_ret = [&](std::uint32_t pc, std::uint64_t val) {
    HIRBuilder b;
    b.SetGuestRange(pc, pc + 16U);
    b.StoreContext(GprOff(3U), b.LoadConstantUint64(val));
    b.Return();
    b.Finalize();
    REQUIRE(env.backend.CompileHIR(b.Module(), pc).ok);
  };
  compile_const_ret(k_callee, 0x1111ULL);
  {
    HIRBuilder b;
    b.SetGuestRange(k_caller, k_caller + 16U);
    b.Call(k_callee);
    b.Return();
    b.Finalize();
    REQUIRE(env.backend.CompileHIR(b.Module(), k_caller).ok);
  }
  PPCContext smc_ctx{};
  REQUIRE(env.backend.Execute(&smc_ctx, k_caller));
  CHECK(smc_ctx.r[3] == 0x1111ULL);

  // Invalidate callee via SMC and recompile to 0x2222 -> direct fast path MUST pick up new entry.
  CHECK(env.backend.InvalidateGuestRange(k_callee, 16U) >= 1U);
  compile_const_ret(k_callee, 0x2222ULL);
  REQUIRE(env.backend.Execute(&smc_ctx, k_caller));
  CHECK(smc_ctx.r[3] == 0x2222ULL);

  // BUG-03 dynamic LR across tail call: entry calls mid -> mid tail-calls leaf -> leaf redirects
  // LR to alt_ret via CallIndirect(lr, kTail) -> returns cleanly to entry.
  compile_const_ret(k_alt_ret, 0x9999ULL);
  {
    HIRBuilder b;
    b.SetGuestRange(k_tail_leaf, k_tail_leaf + 16U);
    b.StoreContext(LrOff(), b.LoadConstantUint64(k_alt_ret));
    b.CallIndirect(b.LoadContext(LrOff(), TypeName::kInt32), k_tail);
    b.Finalize();
    REQUIRE(env.backend.CompileHIR(b.Module(), k_tail_leaf).ok);
  }
  {
    HIRBuilder b;
    b.SetGuestRange(k_tail_mid, k_tail_mid + 16U);
    b.Call(k_tail_leaf, k_tail);
    b.Finalize();
    REQUIRE(env.backend.CompileHIR(b.Module(), k_tail_mid).ok);
  }
  PPCContext lr_ctx{};
  lr_ctx.lr = 0x82009000U;
  REQUIRE(env.backend.Execute(&lr_ctx, k_tail_mid));
  CHECK(lr_ctx.r[3] == 0x9999ULL);
}

// ============================================================================
// CPU-OPT-12: Single-page dirty mark elision (1 STLRB vs 2 STLRB)
// ============================================================================

TEST_CASE("A64 CPU-OPT-12: Single-page dirty mark elides redundant second STLRB",
          "[cpu][a64][sprint3]") {
  Sprint3Env env;
  const std::uint32_t phys_base = env.mem.AllocatePhysical(0x4000U, 0x1000U, PageAccess::kReadWrite,
                                                           PhysicalMirror::kMirror64K);
  REQUIRE(phys_base >= 0xA0000000U);
  const std::uint32_t page0 =
      (Memory::PhysicalMirrorToPhysical(phys_base) >> DirtyTracker::page_shift);

  // 1. 1-byte store -> 1 STLRB.
  constexpr std::uint32_t k_u8_pc = 0x82009000U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_u8_pc, k_u8_pc + 16U);
    b.Store(b.LoadContext(GprOff(3U), TypeName::kInt32), b.LoadContext(GprOff(4U), TypeName::kInt8),
            MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_u8_pc);
    REQUIRE(res.ok);
    CHECK(CountStlrbWzr(CodeWordsOf(res)) == 1U);
  }

  // 2. 16-byte aligned vector store (EA = And(r3, ~0xF), matches stvx) -> 1 STLRB.
  constexpr std::uint32_t k_vec_pc = 0x82009100U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_vec_pc, k_vec_pc + 16U);
    auto* aligned_ea =
        b.And(b.LoadContext(GprOff(3U), TypeName::kInt32), b.LoadConstantUint32(0xFFFFFFF0U));
    b.Store(aligned_ea, b.LoadContext(VrOff(1U), TypeName::kVec128), MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_vec_pc);
    REQUIRE(res.ok);
    CHECK(CountStlrbWzr(CodeWordsOf(res)) == 1U);
  }

  // 3. dcbz128 (kMemsetZero128) -> always 128-byte aligned -> 1 STLRB.
  constexpr std::uint32_t k_dcbz_pc = 0x82009200U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_dcbz_pc, k_dcbz_pc + 16U);
    b.MemsetZero128(b.LoadContext(GprOff(3U), TypeName::kInt32));
    b.Return();
    b.Finalize();
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_dcbz_pc);
    REQUIRE(res.ok);
    CHECK(CountStlrbWzr(CodeWordsOf(res)) == 1U);
  }

  // 4. Constant in-page 4-byte store (offset 0x0FFC) -> 1 STLRB.
  constexpr std::uint32_t k_const_in_pc = 0x82009300U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_const_in_pc, k_const_in_pc + 16U);
    b.Store(b.LoadConstantUint32(phys_base + 0x0FFCU), b.LoadContext(GprOff(4U), TypeName::kInt32),
            MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_const_in_pc);
    REQUIRE(res.ok);
    CHECK(CountStlrbWzr(CodeWordsOf(res)) == 1U);
  }

  // 5. Constant cross-page 4-byte store (offset 0x0FFE -> spans page0 and page0+1) -> 2 STLRBs.
  constexpr std::uint32_t k_const_cross_pc = 0x82009400U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_const_cross_pc, k_const_cross_pc + 16U);
    b.Store(b.LoadConstantUint32(phys_base + 0x0FFEU), b.LoadContext(GprOff(4U), TypeName::kInt32),
            MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_const_cross_pc);
    REQUIRE(res.ok);
    CHECK(CountStlrbWzr(CodeWordsOf(res)) == 2U);
  }

  // 6. Unproven dynamic 4-byte store -> 2 STLRBs.
  constexpr std::uint32_t k_dyn_pc = 0x82009500U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_dyn_pc, k_dyn_pc + 16U);
    b.Store(b.LoadContext(GprOff(3U), TypeName::kInt32),
            b.LoadContext(GprOff(4U), TypeName::kInt32), MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_dyn_pc);
    REQUIRE(res.ok);
    CHECK(CountStlrbWzr(CodeWordsOf(res)) == 2U);
  }

  // Verify runtime dirty tracking on both single-page and cross-page stores!
  env.mem.dirty_tracker().ResetAllClean();
  PPCContext ctx{};
  ctx.r[4] = 0xDEADBEEFULL;
  REQUIRE(env.backend.Execute(&ctx, k_const_in_pc));
  CHECK(env.mem.dirty_tracker().IsPageDirty(page0));
  CHECK(!env.mem.dirty_tracker().IsPageDirty(page0 + 1U));

  env.mem.dirty_tracker().ResetAllClean();
  REQUIRE(env.backend.Execute(&ctx, k_const_cross_pc));
  CHECK(env.mem.dirty_tracker().IsPageDirty(page0));
  CHECK(env.mem.dirty_tracker().IsPageDirty(page0 + 1U));
}

// ============================================================================
// CPU-OPT-14: Batched MAP_JIT commit (CommitCodeBatch & ScopedBatchCommit)
// ============================================================================

TEST_CASE("A64 CPU-OPT-14: CommitCodeBatch and ScopedBatchCommit coalesce W^X & ICache flush",
          "[cpu][a64][sprint3]") {
  A64CodeCache cache;
  A64CodeCacheConfig cfg{};
  cfg.pool_size_bytes = 2ULL * 1024ULL * 1024ULL;
  REQUIRE(cache.Initialize(cfg));

  constexpr std::size_t k_count = 32U;
  std::array<std::array<std::uint32_t, 2>, k_count> blocks{};
  std::array<std::span<const std::uint32_t>, k_count> spans{};
  for (std::size_t i = 0U; i < k_count; ++i) {
    // movz x0, #i; ret
    blocks[i][0] = 0xD2800000U | (static_cast<std::uint32_t>(i) << 5U);
    blocks[i][1] = 0xD65F03C0U;
    spans[i] = blocks[i];
  }

  // 1. CommitCodeBatch: 32 blocks under 1 W^X toggle and 1 sys_icache_invalidate.
  {
    const std::uint64_t wx_before = ScopedJitWriteLock::WxToggleCount();
    const std::uint64_t ic_before = ScopedJitWriteLock::ICacheFlushCount();
    const std::vector<void*> ptrs = cache.CommitCodeBatch(spans);
    const std::uint64_t wx_after = ScopedJitWriteLock::WxToggleCount();
    const std::uint64_t ic_after = ScopedJitWriteLock::ICacheFlushCount();

    REQUIRE(ptrs.size() == k_count);
    CHECK(wx_after - wx_before == 1U);
    CHECK(ic_after - ic_before == 1U);

    using RetU64Fn = std::uint64_t (*)();
    for (std::size_t i = 0U; i < k_count; ++i) {
      REQUIRE(ptrs[i] != nullptr);
      auto fn = reinterpret_cast<RetU64Fn>(ptrs[i]);
      CHECK(fn() == static_cast<std::uint64_t>(i));
    }
  }

  // 2. ScopedBatchCommit: 32 individual CommitCode calls coalesced into 1 W^X + 1 flush.
  {
    std::array<std::array<std::uint32_t, 2>, k_count> blocks2{};
    std::array<void*, k_count> ptrs{};
    for (std::size_t i = 0U; i < k_count; ++i) {
      blocks2[i][0] = 0xD2800000U | (static_cast<std::uint32_t>(i + 100U) << 5U);
      blocks2[i][1] = 0xD65F03C0U;
    }

    const std::uint64_t wx_before = ScopedJitWriteLock::WxToggleCount();
    const std::uint64_t ic_before = ScopedJitWriteLock::ICacheFlushCount();
    {
      A64CodeCache::ScopedBatchCommit batch(cache);
      for (std::size_t i = 0U; i < k_count; ++i) {
        ptrs[i] = batch.CommitCode(blocks2[i]);
      }
    }
    const std::uint64_t wx_after = ScopedJitWriteLock::WxToggleCount();
    const std::uint64_t ic_after = ScopedJitWriteLock::ICacheFlushCount();

    CHECK(wx_after - wx_before == 1U);
    CHECK(ic_after - ic_before == 1U);

    using RetU64Fn = std::uint64_t (*)();
    for (std::size_t i = 0U; i < k_count; ++i) {
      REQUIRE(ptrs[i] != nullptr);
      auto fn = reinterpret_cast<RetU64Fn>(ptrs[i]);
      CHECK(fn() == static_cast<std::uint64_t>(i + 100U));
    }
  }
}

// ============================================================================
// CPU-OPT-5 (Large Function): >32 KiB TBZ/TBNZ long branch without Xbyak err=3
// ============================================================================

TEST_CASE("A64 CPU-OPT-5: >32 KiB function widens TBZ/TBNZ without throwing Xbyak err=3",
          "[cpu][a64][sprint3]") {
  Sprint3Env env;
  constexpr std::uint32_t k_pc = 0x8200F000U;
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

  // Emit >32 KiB (<512 KiB) of live non-foldable arithmetic between branch and targets.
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

  // Capture stderr to prove Xbyak::Error(ERR_LABEL_IS_TOO_FAR = 3) is NEVER thrown.
  int pipe_fds[2] = {-1, -1};
  REQUIRE(::pipe(pipe_fds) == 0);
  std::fflush(stderr);
  const int saved_stderr = ::dup(STDERR_FILENO);
  REQUIRE(saved_stderr >= 0);
  REQUIRE(::dup2(pipe_fds[1], STDERR_FILENO) >= 0);
  ::close(pipe_fds[1]);

  const A64CompileResult res = env.backend.CompileHIR(b.Module(), k_pc);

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

  REQUIRE(res.ok);
  CHECK(res.host_code_bytes > 32768U);
  CHECK(res.host_code_bytes < 512ULL * 1024ULL);
  CHECK(captured_stderr.find("bad err=3") == std::string::npos);
  CHECK(AuditArm64Instructions(CodeWordsOf(res)).IsClean());

  // Verify all 4 control-flow paths execute cleanly across >32 KiB.
  PPCContext ctx{};
  ctx.r[3] = (1ULL << 7U) | (1ULL << 19U);
  ctx.r[4] = 1ULL;
  ctx.r[5] = 0x42ULL;
  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.r[10] == 0x1111ULL);

  ctx.r[3] = 0ULL;  // bit7=0, bit19=0 -> far_taken_false
  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.r[10] == 0x2222ULL);

  ctx.r[3] = (1ULL << 19U);  // bit7=0, bit19=1, zflag=0 -> far_zero
  ctx.r[4] = 0ULL;
  REQUIRE(env.backend.Execute(&ctx, k_pc));
  CHECK(ctx.r[10] == 0x3333ULL);

  ctx.r[4] = 1ULL;  // fallthrough across >32 KiB body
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
