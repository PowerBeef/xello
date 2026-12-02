// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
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
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <pthread.h>
#include <span>
#include <thread>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::aot;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;
using HirVec128 = xello::cpu::hir::Vec128;

constexpr std::uint32_t GprOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfGpr(idx));
}
constexpr std::uint32_t FprOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfFpr(idx));
}
constexpr std::uint32_t VrOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfVr(idx));
}

constexpr std::uint32_t k_ppc_nop = 0x60000000U;
constexpr std::uint32_t k_ppc_blr = 0x4E800020U;
constexpr std::uint32_t k_ppc_bctr = 0x4E800420U;

constexpr std::uint32_t EncD(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                             std::int32_t imm) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(imm) & 0xFFFFU);
}

constexpr std::uint32_t EncDs(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                              std::int32_t disp, std::uint32_t xo) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(disp) & 0xFFFCU) | (xo & 3U);
}

constexpr std::uint32_t EncX(std::uint32_t op, std::uint32_t rt, std::uint32_t ra, std::uint32_t rb,
                             std::uint32_t xo, bool rc = false) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncA(std::uint32_t op, std::uint32_t frt, std::uint32_t fra,
                             std::uint32_t frb, std::uint32_t frc, std::uint32_t xo,
                             bool rc = false) noexcept {
  return (op << 26U) | ((frt & 0x1FU) << 21U) | ((fra & 0x1FU) << 16U) | ((frb & 0x1FU) << 11U) |
         ((frc & 0x1FU) << 6U) | ((xo & 0x1FU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncB(std::int32_t rel_bytes, bool lk = false) noexcept {
  return (18U << 26U) | (static_cast<std::uint32_t>(rel_bytes) & 0x03FFFFFCU) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int32_t rel_bytes,
                              bool lk = false) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint32_t>(rel_bytes) & 0xFFFCU) | (lk ? 1U : 0U);
}

constexpr std::uint32_t EncRlwinm(std::uint32_t ra, std::uint32_t rs, std::uint32_t sh,
                                  std::uint32_t mb, std::uint32_t me) noexcept {
  return (21U << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((sh & 0x1FU) << 11U) |
         ((mb & 0x1FU) << 6U) | ((me & 0x1FU) << 1U);
}

constexpr std::uint32_t EncMtctr(std::uint32_t rs) noexcept {
  return (31U << 26U) | ((rs & 0x1FU) << 21U) | (9U << 16U) | (467U << 1U);
}

constexpr std::uint32_t EncMflr(std::uint32_t rt) noexcept {
  return (31U << 26U) | ((rt & 0x1FU) << 21U) | (8U << 16U) | (339U << 1U);
}

constexpr std::uint32_t EncMtlr(std::uint32_t rs) noexcept {
  return (31U << 26U) | ((rs & 0x1FU) << 21U) | (8U << 16U) | (467U << 1U);
}

xello::cpu::ppc::Vec128 PpcVecU32(std::uint32_t a, std::uint32_t b, std::uint32_t c,
                                  std::uint32_t d) noexcept {
  xello::cpu::ppc::Vec128 v{};
  v.u32[0] = a;
  v.u32[1] = b;
  v.u32[2] = c;
  v.u32[3] = d;
  return v;
}

xello::cpu::ppc::Vec128 PpcVecF32(float a, float b, float c, float d) noexcept {
  xello::cpu::ppc::Vec128 v{};
  v.f32[0] = a;
  v.f32[1] = b;
  v.f32[2] = c;
  v.f32[3] = d;
  return v;
}

bool VecU32Equals(const xello::cpu::ppc::Vec128& v, std::uint32_t a, std::uint32_t b,
                  std::uint32_t c, std::uint32_t d) noexcept {
  return v.u32[0] == a && v.u32[1] == b && v.u32[2] == c && v.u32[3] == d;
}

void WriteGuestWords(Memory& mem, std::uint32_t base, std::span<const std::uint32_t> words) {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    mem.Write<std::uint32_t>(base + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
}

struct Sprint5AotEnv {
  Memory mem;
  A64Backend backend;

  explicit Sprint5AotEnv(bool install_handler = false) {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(0x82000000U, 0x00400000U, PageAccess::kExecuteReadWrite));
    REQUIRE(mem.AllocateAt(0x70000000U, 0x00080000U, PageAccess::kReadWrite));
    A64BackendConfig cfg{};
    cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
    cfg.install_exception_handler = install_handler;
    REQUIRE(backend.Initialize(&mem, cfg));
  }
};

AotCompileOptions MakeOpts(const A64Backend& backend) {
  AotCompileOptions opts{};
  opts.guest_code_base = backend.code_cache().guest_code_base();
  opts.guest_code_size = backend.code_cache().guest_code_size();
  return opts;
}

std::array<std::uint8_t, 32> MakeSha(std::uint8_t seed) {
  std::array<std::uint8_t, 32> buf{};
  for (std::size_t i = 0U; i < buf.size(); ++i) {
    buf[i] = static_cast<std::uint8_t>((seed + i * 37U) & 0xFFU);
  }
  return ComputeSha256(buf);
}

AotLoadResult LoadArchiveFuncs(AotLoader& loader, Sprint5AotEnv& env,
                               std::vector<AotCompiledFunction> funcs,
                               std::uint64_t feature_mask_override = ~0ULL) {
  AotArchive arch{};
  arch.xex_sha256 = MakeSha(0x55U);
  arch.cpu_feature_mask = (feature_mask_override == ~0ULL)
                              ? ComputeCpuFeatureMask(env.backend.features())
                              : feature_mask_override;
  arch.functions = std::move(funcs);
  return loader.LoadArchive(arch, AotRuntimeSymbols::FromBackend(env.backend),
                            env.backend.code_cache(), &env.mem.shadow_page_table(),
                            &env.backend.symbol_table());
}

// Counts scalar REV / REV16 / REV32 and NEON REV16 / REV32 / REV64 across ARM64 words.
std::size_t CountAnyRev(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    // Scalar data-processing 1-source REV16/REV32/REV64: (w & 0x7FFFF000) == 0x5AC00000 and
    // opcode2==0, opcode in {1, 2, 3}.
    if ((w & 0x7FFFF000U) == 0x5AC00000U) {
      const std::uint32_t opc = (w >> 10U) & 0x3U;
      if (opc >= 1U && opc <= 3U) {
        ++n;
        continue;
      }
    }
    // NEON REV64 / REV32 / REV16: 0_Q_U_01110_size_10000_000_op_10_Rn_Rd
    // REV64 (U=0, op=00 -> 0x0E200800), REV16 (U=0, op=01 -> 0x0E201800),
    // REV32 (U=1, op=00 -> 0x2E200800).
    if ((w & 0xBF3FFC00U) == 0x0E200800U || (w & 0xBF3FFC00U) == 0x0E201800U) {
      ++n;
    }
  }
  return n;
}

// Counts scalar FCVT Sd, Dn (0x1E624000) and FCVT Dd, Sn (0x1E22C000).
std::size_t CountScalarFcvtDtoS(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFFFFC00U) == 0x1E624000U) {
      ++n;
    }
  }
  return n;
}

std::size_t CountScalarFcvtSD(std::span<const std::uint32_t> words) noexcept {
  std::size_t n = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFFFFC00U) == 0x1E624000U || (w & 0xFFFFFC00U) == 0x1E22C000U) {
      ++n;
    }
  }
  return n;
}

std::size_t FindFirstRetWord(std::span<const std::uint32_t> words) noexcept {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    if (words[i] == 0xD65F03C0U) {  // RET x30
      return i;
    }
  }
  return words.size();
}

}  // namespace

// ============================================================================
// 1. CPU-OPT-7: Rosetta-1 BE Swap Elimination & Loop REV Hoisting in Tier-2
// ============================================================================

TEST_CASE("CPU-OPT-7: Tier-2 eliminates redundant REV/REV32 on copies, cmp, bitwise DAGs & loops",
          "[cpu][aot][sprint5]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  SECTION("lwz->stw, lhz->sth, ld->std, lvx->stvx emit ZERO REV instructions and copy BE intact") {
    constexpr std::uint32_t k_fn = 0x82010000U;
    // r3 = src, r4 = dst, r5 = offset 32 for lvx/stvx; scratch r6..r8 and v2 are cleared before blr
    // so they are not live-out host-endian PPCContext outputs.
    constexpr std::uint32_t k_vxor_v2 =
        (4U << 26U) | (2U << 21U) | (2U << 16U) | (2U << 11U) | 1220U;
    const std::array<std::uint32_t, 13> code = {
        EncD(32U, 6U, 3U, 0),         // lwz  r6, 0(r3)
        EncD(36U, 6U, 4U, 0),         // stw  r6, 0(r4)
        EncD(40U, 7U, 3U, 4),         // lhz  r7, 4(r3)
        EncD(44U, 7U, 4U, 4),         // sth  r7, 4(r4)
        EncDs(58U, 8U, 3U, 8, 0U),    // ld   r8, 8(r3)
        EncDs(62U, 8U, 4U, 8, 0U),    // std  r8, 8(r4)
        EncX(31U, 2U, 3U, 5U, 103U),  // lvx  v2, r3, r5
        EncX(31U, 2U, 4U, 5U, 231U),  // stvx v2, r4, r5
        EncD(14U, 6U, 0U, 0),         // li   r6, 0
        EncD(14U, 7U, 0U, 0),         // li   r7, 0
        EncD(14U, 8U, 0U, 0),         // li   r8, 0
        k_vxor_v2,                    // vxor v2, v2, v2
        k_ppc_blr,
    };
    WriteGuestWords(env.mem, k_fn, code);

    const AotCompileResult res = compiler.CompileGuestFunction(
        env.mem, k_fn, k_fn + static_cast<std::uint32_t>(code.size() * 4U));
    REQUIRE(res.ok);
    const std::size_t ret_idx = FindFirstRetWord(res.function.code_words);
    REQUIRE(ret_idx < res.function.code_words.size());
    CHECK(CountAnyRev(std::span<const std::uint32_t>(res.function.code_words.data(), ret_idx)) ==
          0U);

    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {res.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    constexpr std::uint32_t k_src = 0x70001000U;
    constexpr std::uint32_t k_dst = 0x70002000U;
    env.mem.Write<std::uint32_t>(k_src + 0U, 0xCAFEBABEU);
    env.mem.Write<std::uint16_t>(k_src + 4U, 0xBEEFU);
    env.mem.Write<std::uint64_t>(k_src + 8U, 0x0123456789ABCDEFULL);
    env.mem.Write<std::uint32_t>(k_src + 32U, 0x11223344U);
    env.mem.Write<std::uint32_t>(k_src + 36U, 0x55667788U);
    env.mem.Write<std::uint32_t>(k_src + 40U, 0x99AABBCCU);
    env.mem.Write<std::uint32_t>(k_src + 44U, 0xDDEEFF00U);

    PPCContext ctx{};
    ctx.r[3] = k_src;
    ctx.r[4] = k_dst;
    ctx.r[5] = 32ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));

    CHECK(env.mem.Read<std::uint32_t>(k_dst + 0U) == 0xCAFEBABEU);
    CHECK(env.mem.Read<std::uint16_t>(k_dst + 4U) == 0xBEEFU);
    CHECK(env.mem.Read<std::uint64_t>(k_dst + 8U) == 0x0123456789ABCDEFULL);
    CHECK(env.mem.Read<std::uint32_t>(k_dst + 32U) == 0x11223344U);
    CHECK(env.mem.Read<std::uint32_t>(k_dst + 36U) == 0x55667788U);
    CHECK(env.mem.Read<std::uint32_t>(k_dst + 40U) == 0x99AABBCCU);
    CHECK(env.mem.Read<std::uint32_t>(k_dst + 44U) == 0xDDEEFF00U);
  }

  SECTION("Equality test against constant and bitwise lwz+ori+xori+stw emit ZERO REV insns") {
    constexpr std::uint32_t k_fn = 0x82010200U;
    // lwz r5, 0(r3); ori r5, r5, 0x00F0; xori r5, r5, 0x1234; stw r5, 0(r4); li r5, 0;
    // lwz r6, 4(r3); cmpwi cr0, r6, 0x1357; li r6, 0; beq +16;
    // cmpwi cr0, r5, 0; li r3, 0; blr;
    // cmpwi cr0, r5, 0; li r3, 1; blr
    const std::array<std::uint32_t, 15> code = {
        EncD(32U, 5U, 3U, 0),       // 0x00: lwz   r5, 0(r3)
        EncD(24U, 5U, 5U, 0x00F0),  // 0x04: ori   r5, r5, 0x00F0
        EncD(26U, 5U, 5U, 0x1234),  // 0x08: xori  r5, r5, 0x1234
        EncD(36U, 5U, 4U, 0),       // 0x0C: stw   r5, 0(r4)
        EncD(14U, 5U, 0U, 0),       // 0x10: li    r5, 0
        EncD(32U, 6U, 3U, 4),       // 0x14: lwz   r6, 4(r3)
        EncD(11U, 0U, 6U, 0x1357),  // 0x18: cmpwi cr0, r6, 0x1357
        EncD(14U, 6U, 0U, 0),       // 0x1C: li    r6, 0
        EncBc(12U, 2U, 16),         // 0x20: beq   -> 0x30
        EncD(11U, 0U, 5U, 0),       // 0x24: cmpwi cr0, r5, 0 (kills dead CR0.LT/GT!)
        EncD(14U, 3U, 0U, 0),       // 0x28: li    r3, 0
        k_ppc_blr,                  // 0x2C: blr
        EncD(11U, 0U, 5U, 0),       // 0x30: cmpwi cr0, r5, 0 (kills dead CR0.LT/GT!)
        EncD(14U, 3U, 0U, 1),       // 0x34: li    r3, 1
        k_ppc_blr,                  // 0x38: blr
    };
    WriteGuestWords(env.mem, k_fn, code);

    const AotCompileResult res = compiler.CompileGuestFunction(
        env.mem, k_fn, k_fn + static_cast<std::uint32_t>(code.size() * 4U));
    REQUIRE(res.ok);
    const std::size_t ret_idx = FindFirstRetWord(res.function.code_words);
    CHECK(CountAnyRev(std::span<const std::uint32_t>(res.function.code_words.data(), ret_idx)) ==
          0U);

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}).ok);

    constexpr std::uint32_t k_src = 0x70003000U;
    constexpr std::uint32_t k_dst = 0x70003100U;
    env.mem.Write<std::uint32_t>(k_src + 0U, 0xAABBCC01U);
    env.mem.Write<std::uint32_t>(k_src + 4U, 0x00001357U);

    PPCContext ctx{};
    ctx.r[3] = k_src;
    ctx.r[4] = k_dst;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(ctx.r[3] == 1ULL);
    CHECK(env.mem.Read<std::uint32_t>(k_dst + 0U) == ((0xAABBCC01U | 0x00F0U) ^ 0x1234U));

    env.mem.Write<std::uint32_t>(k_src + 4U, 0x00001358U);
    ctx.r[3] = k_src;
    ctx.r[4] = k_dst;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(ctx.r[3] == 0ULL);
  }

  SECTION("Natural loop BE fill hoists REV out of loop body into preheader (<= 1 REV total)") {
    constexpr std::uint32_t k_fn = 0x82010400U;
    // Fill r5 words at r3 with loop-invariant BE value r4:
    //   0x00: li r6, 0
    //   0x04: rlwinm r7, r6, 2, 0, 29   (loop header)
    //   0x08: stwx r4, r3, r7
    //   0x0C: addi r6, r6, 1
    //   0x10: cmplw cr0, r6, r5
    //   0x14: bc 12, 0, -0x10           (blt -> 0x04)
    //   0x18: blr
    const std::array<std::uint32_t, 7> code = {
        EncD(14U, 6U, 0U, 0),        EncRlwinm(7U, 6U, 2U, 0U, 29U),
        EncX(31U, 4U, 3U, 7U, 151U),                              // stwx r4, r3, r7
        EncD(14U, 6U, 6U, 1),        EncX(31U, 0U, 6U, 5U, 32U),  // cmplw cr0, r6, r5
        EncBc(12U, 0U, -16),         k_ppc_blr,
    };
    WriteGuestWords(env.mem, k_fn, code);

    const AotCompileResult res = compiler.CompileGuestFunction(
        env.mem, k_fn, k_fn + static_cast<std::uint32_t>(code.size() * 4U));
    REQUIRE(res.ok);
    const std::size_t ret_idx = FindFirstRetWord(res.function.code_words);
    // Exactly 1 hoisted REV in the preheader (0 inside the loop body)!
    CHECK(CountAnyRev(std::span<const std::uint32_t>(res.function.code_words.data(), ret_idx)) ==
          1U);

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}).ok);

    constexpr std::uint32_t k_buf = 0x70004000U;
    PPCContext ctx{};
    ctx.r[3] = k_buf;
    ctx.r[4] = 0xDEADC0DEULL;
    ctx.r[5] = 16ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    for (std::uint32_t i = 0U; i < 16U; ++i) {
      CHECK(env.mem.Read<std::uint32_t>(k_buf + i * 4U) == 0xDEADC0DEU);
    }
  }
}

// ============================================================================
// 2. CPU-OPT-8: Xbox 360 ABI Cross-Call Promotion & d8..d15 Callee-Saves
// ============================================================================

TEST_CASE("CPU-OPT-8: Batch interprocedural Xbox 360 ABI promotion and d8..d15 helper survival",
          "[cpu][aot][sprint5]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  SECTION("CompileGuestFunctionBatch elides untouched & stack-saved r14..r31 flushes/reloads") {
    constexpr std::uint32_t k_leaf = 0x82020000U;
    constexpr std::uint32_t k_nv_callee = 0x82020100U;
    constexpr std::uint32_t k_clobber_callee = 0x82020200U;
    constexpr std::uint32_t k_caller = 0x82020300U;

    // 1. leaf_callee: r3 = r3 + 10; blr (touches ONLY r3).
    const std::array<std::uint32_t, 2> leaf_code = {
        EncD(14U, 3U, 3U, 10),
        k_ppc_blr,
    };
    WriteGuestWords(env.mem, k_leaf, leaf_code);

    // 2. nv_callee: Xbox 360 ABI stack frame saving/mutating/restoring r14 at -8(sp):
    //    addi r1, r1, -64; std r14, 48(r1); li r14, 777; add r3, r3, r14;
    //    ld r14, 48(r1); addi r1, r1, 64; blr
    const std::array<std::uint32_t, 7> nv_code = {
        EncD(14U, 1U, 1U, -64),
        EncDs(62U, 14U, 1U, 48, 0U),
        EncD(14U, 14U, 0U, 777),
        EncX(31U, 3U, 3U, 14U, 266U),
        EncDs(58U, 14U, 1U, 48, 0U),
        EncD(14U, 1U, 1U, 64),
        k_ppc_blr,
    };
    WriteGuestWords(env.mem, k_nv_callee, nv_code);

    // 3. clobber_callee: intentionally overwrites volatile r5 = 0x1234 without restoring!
    const std::array<std::uint32_t, 2> clobber_code = {
        EncD(14U, 5U, 0U, 0x1234),
        k_ppc_blr,
    };
    WriteGuestWords(env.mem, k_clobber_callee, clobber_code);

    // 4. caller: promotes r4, r5, r14, f2 across direct calls to leaf, nv_callee, clobber_callee:
    //    mflr r15 (saved in stack frame)
    //    r4 += 1; r5 += 2; r14 += 3; f2 += f2
    //    bl leaf; bl nv_callee; bl clobber_callee
    //    r6 = r4 + r5 + r14 + r3; f1 = f2
    //    mtlr r15; blr
    const std::array<std::uint32_t, 19> caller_code = {
        EncMflr(0U),                     // 0x00
        EncDs(62U, 0U, 1U, 16, 0U),      // 0x04: std r0, 16(r1)
        EncD(14U, 1U, 1U, -64),          // 0x08: stdu-equiv frame
        EncD(14U, 4U, 4U, 1),            // 0x0C: r4 += 1
        EncD(14U, 5U, 5U, 2),            // 0x10: r5 += 2
        EncD(14U, 14U, 14U, 3),          // 0x14: r14 += 3
        EncA(63U, 2U, 2U, 2U, 0U, 21U),  // 0x18: fadd f2, f2, f2
        EncB(static_cast<std::int32_t>(k_leaf - (k_caller + 0x1CU)), true),            // 0x1C: bl
        EncB(static_cast<std::int32_t>(k_nv_callee - (k_caller + 0x20U)), true),       // 0x20: bl
        EncB(static_cast<std::int32_t>(k_clobber_callee - (k_caller + 0x24U)), true),  // 0x24: bl
        EncX(31U, 6U, 4U, 5U, 266U),   // 0x28: r6 = r4 + r5
        EncX(31U, 6U, 6U, 14U, 266U),  // 0x2C: r6 += r14
        EncX(31U, 6U, 6U, 3U, 266U),   // 0x30: r6 += r3
        EncX(63U, 1U, 0U, 2U, 72U),    // 0x34: fmr f1, f2
        EncD(14U, 1U, 1U, 64),         // 0x38: pop frame
        EncDs(58U, 0U, 1U, 16, 0U),    // 0x3C: ld r0, 16(r1)
        EncMtlr(0U),                   // 0x40
        k_ppc_blr,                     // 0x44
        k_ppc_nop,
    };
    WriteGuestWords(env.mem, k_caller, caller_code);

    // Compare standalone caller code size vs batch-compiled caller with ABI summaries!
    const AotCompileResult solo_caller = compiler.CompileGuestFunction(
        env.mem, k_caller, k_caller + static_cast<std::uint32_t>(caller_code.size() * 4U));
    REQUIRE(solo_caller.ok);

    const std::array<AotBatchFunctionInput, 4> batch_inputs = {{
        {k_leaf, k_leaf + static_cast<std::uint32_t>(leaf_code.size() * 4U), {}},
        {k_nv_callee, k_nv_callee + static_cast<std::uint32_t>(nv_code.size() * 4U), {}},
        {k_clobber_callee,
         k_clobber_callee + static_cast<std::uint32_t>(clobber_code.size() * 4U),
         {}},
        {k_caller, k_caller + static_cast<std::uint32_t>(caller_code.size() * 4U), {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, batch_inputs);
    REQUIRE(batch.results.size() == 4U);
    for (const auto& r : batch.results) {
      REQUIRE(r.ok);
    }

    // Verify nv_callee's summary marked r14 preserved (NOT clobbered and NOT live-in read!).
    const auto nv_sum_it = batch.summaries.find(k_nv_callee);
    REQUIRE(nv_sum_it != batch.summaries.end());
    CHECK(((nv_sum_it->second.gpr_write_mask >> 14U) & 1U) == 0U);
    CHECK(((nv_sum_it->second.gpr_read_mask >> 14U) & 1U) == 0U);

    const AotCompileResult& opt_caller = batch.results[3];
    CHECK(opt_caller.optimize_stats.cross_call_flushes_elided > 0U);
    CHECK(opt_caller.optimize_stats.cross_call_reloads_elided > 0U);
    CHECK(opt_caller.function.code_words.size() < solo_caller.function.code_words.size());

    AotLoader loader;
    const AotLoadResult loaded =
        LoadArchiveFuncs(loader, env,
                         {batch.results[0].function, batch.results[1].function,
                          batch.results[2].function, opt_caller.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    PPCContext ctx{};
    ctx.r[1] = 0x70040000ULL;  // Guest stack pointer
    ctx.r[3] = 5ULL;           // -> +10 (15) -> +777 (792)
    ctx.r[4] = 100ULL;         // -> +1 (101), untouched by all 3 callees
    ctx.r[5] = 200ULL;         // -> +2 (202), then clobbered to 0x1234 by clobber_callee!
    ctx.r[14] = 300ULL;        // -> +3 (303), saved & restored on guest stack by nv_callee!
    ctx.f[2] = 6.25;           // -> 12.5, untouched by all 3 callees
    REQUIRE(env.backend.Execute(&ctx, k_caller));

    CHECK(ctx.r[3] == 792ULL);
    CHECK(ctx.r[4] == 101ULL);
    CHECK(ctx.r[5] == 0x1234ULL);
    CHECK(ctx.r[14] == 303ULL);
    CHECK(ctx.r[6] == (101ULL + 0x1234ULL + 303ULL + 792ULL));
    CHECK(ctx.f[1] == 12.5);
  }

  SECTION("Scalar f32/f64 values live across C++ helper calls allocate to callee-saved d8..d15") {
    constexpr std::uint32_t k_fn = 0x82020500U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 64U);

    // Keep 6 distinct scalar f64/f32 SSA values live across LoadClock() (C++ helper call).
    std::array<HIRValue*, 6> vals{};
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      vals[i] = b.FpAdd(b.LoadContext(FprOff(i + 1U), TypeName::kFloat64),
                        b.LoadConstantFloat64(static_cast<double>(i + 1U)));
    }
    vals[4] = b.FpMul(b.Convert(b.LoadContext(FprOff(5U), TypeName::kFloat64), TypeName::kFloat32),
                      b.LoadConstantFloat32(2.0F));
    vals[5] = b.FpSub(b.Convert(b.LoadContext(FprOff(6U), TypeName::kFloat64), TypeName::kFloat32),
                      b.LoadConstantFloat32(0.5F));

    HIRValue* tb = b.LoadClock();  // Invokes C++ ReadTimebaseFn helper!
    b.StoreContext(GprOff(3U), tb);

    HIRValue* sum64 = b.FpAdd(b.FpAdd(vals[0], vals[1]), b.FpAdd(vals[2], vals[3]));
    HIRValue* sum32 = b.FpAdd(vals[4], vals[5]);
    b.StoreContext(FprOff(10U), b.FpAdd(sum64, b.Convert(sum32, TypeName::kFloat64)));
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 64U);
    REQUIRE(res.ok);
    CHECK(res.optimize_stats.helper_d8_d15_saves_elided >= 6U);

    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {res.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    PPCContext ctx{};
    ctx.f[1] = 1.0;  // +1 = 2
    ctx.f[2] = 2.0;  // +2 = 4
    ctx.f[3] = 3.0;  // +3 = 6
    ctx.f[4] = 4.0;  // +4 = 8  (sum64 = 20.0)
    ctx.f[5] = 3.5;  // *2 = 7.0f
    ctx.f[6] = 2.5;  // -0.5 = 2.0f (sum32 = 9.0f)
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(ctx.f[10] == 29.0);
  }
}

// ============================================================================
// 3. CPU-OPT-10: Single-Precision f32-Exact FPU Fusion & IEEE-754 Edge Cases
// ============================================================================

TEST_CASE("CPU-OPT-10: Contiguous PPC single-precision FPU chain emits 0 FCVT & handles edge cases",
          "[cpu][aot][sprint5]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  constexpr std::uint32_t k_fn = 0x82030000U;
  // lfs f1, 0(r3); lfs f2, 4(r3); lfs f3, 8(r3);
  // fmadds f4, f1, f2, f3; stfs f4, 12(r3);
  // fadds f5, f4, f1; stfs f5, 16(r3);
  // fnmsubs f6, f5, f2, f3; stfs f6, 20(r3);
  // lfs f7, 24(r3); stfs f7, 28(r3);
  // Clear scratch f1..f7 with lfd from 32(r3) before blr so zero epilogue f32->f64 FCVTs remain!
  const std::array<std::uint32_t, 19> code = {
      EncD(48U, 1U, 3U, 0),            // lfs     f1, 0(r3)
      EncD(48U, 2U, 3U, 4),            // lfs     f2, 4(r3)
      EncD(48U, 3U, 3U, 8),            // lfs     f3, 8(r3)
      EncA(59U, 4U, 1U, 3U, 2U, 29U),  // fmadds  f4, f1, f2, f3
      EncD(52U, 4U, 3U, 12),           // stfs    f4, 12(r3)
      EncA(59U, 5U, 4U, 1U, 0U, 21U),  // fadds   f5, f4, f1
      EncD(52U, 5U, 3U, 16),           // stfs    f5, 16(r3)
      EncA(59U, 6U, 5U, 3U, 2U, 30U),  // fnmsubs f6, f5, f2, f3  (-(f5 * f2 - f3))
      EncD(52U, 6U, 3U, 20),           // stfs    f6, 20(r3)
      EncD(48U, 7U, 3U, 24),           // lfs     f7, 24(r3)
      EncD(52U, 7U, 3U, 28),           // stfs    f7, 28(r3)
      EncD(50U, 1U, 3U, 32),           // lfd     f1, 32(r3)
      EncD(50U, 2U, 3U, 32),           // lfd     f2, 32(r3)
      EncD(50U, 3U, 3U, 32),           // lfd     f3, 32(r3)
      EncD(50U, 4U, 3U, 32),           // lfd     f4, 32(r3)
      EncD(50U, 5U, 3U, 32),           // lfd     f5, 32(r3)
      EncD(50U, 6U, 3U, 32),           // lfd     f6, 32(r3)
      EncD(50U, 7U, 3U, 32),           // lfd     f7, 32(r3)
      k_ppc_blr,
  };
  WriteGuestWords(env.mem, k_fn, code);

  const AotCompileResult res = compiler.CompileGuestFunction(
      env.mem, k_fn, k_fn + static_cast<std::uint32_t>(code.size() * 4U));
  REQUIRE(res.ok);
  const std::size_t ret_idx = FindFirstRetWord(res.function.code_words);
  CHECK(CountScalarFcvtDtoS(
            std::span<const std::uint32_t>(res.function.code_words.data(), ret_idx)) == 0U);
  CHECK(CountScalarFcvtSD(
            std::span<const std::uint32_t>(res.function.code_words.data(), ret_idx)) == 0U);

  AotLoader loader;
  const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {res.function});
  REQUIRE(loaded.ok);
  REQUIRE(loaded.audit_report.IsClean());

  constexpr std::uint32_t k_buf = 0x70005000U;
  auto write_f32 = [&](std::uint32_t off, float v) {
    env.mem.Write<std::uint32_t>(k_buf + off, std::bit_cast<std::uint32_t>(v));
  };
  auto read_u32 = [&](std::uint32_t off) { return env.mem.Read<std::uint32_t>(k_buf + off); };
  auto read_f32 = [&](std::uint32_t off) { return std::bit_cast<float>(read_u32(off)); };

  // 1. Normal values
  {
    write_f32(0U, 1.5F);
    write_f32(4U, -2.0F);
    write_f32(8U, 0.5F);
    write_f32(24U, -0.0F);
    PPCContext ctx{};
    ctx.r[3] = k_buf;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(read_f32(12U) == -2.5F);        // 1.5 * -2.0 + 0.5 = -2.5
    CHECK(read_f32(16U) == -1.0F);        // -2.5 + 1.5 = -1.0
    CHECK(read_f32(20U) == -1.5F);        // -(-1.0 * -2.0 - 0.5) = -1.5
    CHECK(read_u32(28U) == 0x80000000U);  // -0.0f sign bit preserved!
  }

  // 2. Signed -0.0f arithmetic, +Inf, -Inf, QNaN, and f32 subnormals
  {
    write_f32(0U, -0.0F);
    write_f32(4U, 1.0F);
    write_f32(8U, -0.0F);
    const float subnorm = std::numeric_limits<float>::denorm_min();
    write_f32(24U, subnorm);
    PPCContext ctx{};
    ctx.r[3] = k_buf;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(read_u32(12U) == 0x80000000U);  // (-0.0f * 1.0f) + (-0.0f) == -0.0f
    CHECK(read_u32(16U) == 0x80000000U);  // -0.0f + -0.0f == -0.0f
    CHECK(read_u32(28U) == std::bit_cast<std::uint32_t>(subnorm));
  }

  {
    const float inf = std::numeric_limits<float>::infinity();
    const float qnan = std::bit_cast<float>(0x7FC01234U);
    write_f32(0U, inf);
    write_f32(4U, 2.0F);
    write_f32(8U, 1.0F);
    write_f32(24U, qnan);
    PPCContext ctx{};
    ctx.r[3] = k_buf;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(std::isinf(read_f32(12U)));
    CHECK(read_f32(12U) > 0.0F);
    CHECK(std::isinf(read_f32(20U)));
    CHECK(read_f32(20U) < 0.0F);
    CHECK(std::isnan(read_f32(28U)));
  }
}

// ============================================================================
// 4. CPU-OPT-9 & CPU-OPT-6: NEON cmpb, Inline D3D Pack/Unpack, TBL Shifts & Far Stubs
// ============================================================================

TEST_CASE("CPU-OPT-9 & CPU-OPT-6: NEON cmpb, inline vpkd3d/vupkd3d, TBL shifts, CNT, and far stubs",
          "[cpu][aot][sprint5]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  SECTION("NEON cmpb executes accurately across all 8 byte lanes") {
    constexpr std::uint32_t k_fn = 0x82040000U;
    const std::array<std::uint32_t, 2> code = {
        EncX(31U, 3U, 5U, 4U, 508U),  // cmpb r5, r3, r4
        k_ppc_blr,
    };
    WriteGuestWords(env.mem, k_fn, code);

    const AotCompileResult res = compiler.CompileGuestFunction(
        env.mem, k_fn, k_fn + static_cast<std::uint32_t>(code.size() * 4U));
    REQUIRE(res.ok);
    // Verify CMEQ Vd.16B, Vn.16B, Vm.16B (0x6E208C00) is emitted inline!
    bool has_cmeq16b = false;
    for (const std::uint32_t w : res.function.code_words) {
      if ((w & 0xFFE0FC00U) == 0x6E208C00U) {
        has_cmeq16b = true;
      }
    }
    CHECK(has_cmeq16b);

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}).ok);

    PPCContext ctx{};
    ctx.r[3] = 0x00FF807F12345678ULL;
    ctx.r[4] = 0x00FE807E12005600ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(ctx.r[5] == 0xFF00FF00FF00FF00ULL);
  }

  SECTION("Inline NEON kByte128 shifts (left/right/arith-right) emit 0 helper relocations") {
    constexpr std::uint32_t k_fn = 0x82040100U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 64U);
    HIRValue* v = b.LoadContext(VrOff(1U), TypeName::kVec128);
    HIRValue* sh = b.LoadContext(GprOff(3U), TypeName::kInt32);
    b.StoreContext(VrOff(2U), b.VecShiftLeft(v, sh, VecLaneType::kUint8, VecShiftMode::kByte128));
    b.StoreContext(VrOff(3U), b.VecShiftRight(v, sh, VecLaneType::kUint8, VecShiftMode::kByte128));
    b.StoreContext(VrOff(4U),
                   b.VecShiftArithRight(v, sh, VecLaneType::kInt8, VecShiftMode::kByte128));
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 64U);
    REQUIRE(res.ok);
    CHECK(res.function.relocations.empty());

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}).ok);

    PPCContext ctx{};
    ctx.v[1] = PpcVecU32(0x04030201U, 0x08070605U, 0x0C0B0A09U, 0x8F0E0D0CU);

    // Shift by 0: identity
    ctx.r[3] = 0ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(VecU32Equals(ctx.v[2], 0x04030201U, 0x08070605U, 0x0C0B0A09U, 0x8F0E0D0CU));
    CHECK(VecU32Equals(ctx.v[3], 0x04030201U, 0x08070605U, 0x0C0B0A09U, 0x8F0E0D0CU));
    CHECK(VecU32Equals(ctx.v[4], 0x04030201U, 0x08070605U, 0x0C0B0A09U, 0x8F0E0D0CU));

    // Shift by 4 bytes (MSB byte[15] == 0x8F < 0 -> arith-right fills top word with 0xFFFFFFFF!)
    ctx.r[3] = 4ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(VecU32Equals(ctx.v[2], 0U, 0x04030201U, 0x08070605U, 0x0C0B0A09U));
    CHECK(VecU32Equals(ctx.v[3], 0x08070605U, 0x0C0B0A09U, 0x8F0E0D0CU, 0U));
    CHECK(VecU32Equals(ctx.v[4], 0x08070605U, 0x0C0B0A09U, 0x8F0E0D0CU, 0xFFFFFFFFU));

    // Shift >= 16 bytes -> all zeros for left/logical-right, all 0xFF for negative arith-right!
    ctx.r[3] = 20ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(VecU32Equals(ctx.v[2], 0U, 0U, 0U, 0U));
    CHECK(VecU32Equals(ctx.v[3], 0U, 0U, 0U, 0U));
    CHECK(VecU32Equals(ctx.v[4], 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU, 0xFFFFFFFFU));
  }

  SECTION(
      "Inline NEON vpkd3d128 & vupkd3d128 match Xenon biases & FP16 saturation with 0 helpers") {
    constexpr std::uint32_t k_fn = 0x82040200U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 128U);
    HIRValue* base = b.LoadContext(VrOff(0U), TypeName::kVec128);
    HIRValue* src_f16 = b.LoadContext(VrOff(1U), TypeName::kVec128);
    HIRValue* src_col = b.LoadContext(VrOff(2U), TypeName::kVec128);
    HIRValue* src_sh = b.LoadContext(VrOff(3U), TypeName::kVec128);
    HIRValue* src_ush = b.LoadContext(VrOff(4U), TypeName::kVec128);

    HIRValue* pk_f16_4 = b.VecPack(src_f16, base, PackType::kFloat16_4);
    HIRValue* pk_f16_2 = b.VecPack(src_f16, base, PackType::kFloat16_2);
    HIRValue* pk_col = b.VecPack(src_col, base, PackType::kD3dColor);
    HIRValue* pk_sh4 = b.VecPack(src_sh, base, PackType::kShort4);
    HIRValue* pk_ush4 = b.VecPack(src_ush, base, PackType::kUShort4);

    b.StoreContext(VrOff(10U), pk_f16_4);
    b.StoreContext(VrOff(11U), pk_f16_2);
    b.StoreContext(VrOff(12U), pk_col);
    b.StoreContext(VrOff(13U), pk_sh4);
    b.StoreContext(VrOff(14U), pk_ush4);

    b.StoreContext(VrOff(20U), b.VecUnpack(pk_f16_4, PackType::kFloat16_4));
    b.StoreContext(VrOff(21U), b.VecUnpack(pk_f16_2, PackType::kFloat16_2));
    b.StoreContext(VrOff(22U), b.VecUnpack(pk_col, PackType::kD3dColor));
    b.StoreContext(VrOff(23U), b.VecUnpack(pk_sh4, PackType::kShort4));
    b.StoreContext(VrOff(24U), b.VecUnpack(pk_ush4, PackType::kUShort4));
    b.StoreContext(VrOff(25U), b.VecUnpack(pk_sh4, PackType::kShort2));
    b.StoreContext(VrOff(26U), b.VecUnpack(pk_ush4, PackType::kUShort2));
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 128U);
    REQUIRE(res.ok);
    CHECK(res.function.relocations.empty());  // 100% inline NEON, 0 C++ helper calls!

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}).ok);

    PPCContext ctx{};
    ctx.v[0] = PpcVecU32(0xAAAAAAAAU, 0xBBBBBBBBU, 0xCCCCCCCCU, 0xDDDDDDDDU);
    // FLOAT16 edge cases: +100000.0f -> +65504 (0x7BFF), -100000.0f -> -65504 (0xFBFF),
    //                     QNaN -> 0x0000, -0.0f -> 0x8000!
    ctx.v[1] = PpcVecF32(100000.0F, -100000.0F, std::bit_cast<float>(0x7FC00001U), -0.0F);
    // D3DCOLOR (3.0f-biased RGBA): R=0x12, G=0x34, B=2.5f(<=3.0 -> 0x00), A=0x40500000(>max -> FF)
    ctx.v[2] = PpcVecU32(0x40400012U, 0x40400034U, std::bit_cast<std::uint32_t>(2.5F), 0x40500000U);
    // SHORT4 (3.0f-biased signed): +100 (0x40400064), -2 (0x403FFFFE), underflow 1.0f -> 0x8000,
    //                              overflow 4.0f -> 0x7FFF
    ctx.v[3] = PpcVecU32(0x40400064U, 0x403FFFFEU, 0x3F800000U, 0x40800000U);
    // USHORT4 (3.0f-biased unsigned): 0x1234, <=3.0f -> 0, >max -> 0xFFFF, 0xABCD
    ctx.v[4] = PpcVecU32(0x40401234U, 0x40400000U, 0x40800000U, 0x4040ABCDU);

    REQUIRE(env.backend.Execute(&ctx, k_fn));

    // Verify packed words (BE halfword layout in words 2..3 / word 3):
    CHECK(VecU32Equals(ctx.v[10], 0xAAAAAAAAU, 0xBBBBBBBBU, 0x7BFFFBFFU, 0x00008000U));
    CHECK(VecU32Equals(ctx.v[11], 0xAAAAAAAAU, 0xBBBBBBBBU, 0xCCCCCCCCU, 0x7BFFFBFFU));
    CHECK(VecU32Equals(ctx.v[12], 0xAAAAAAAAU, 0xBBBBBBBBU, 0xCCCCCCCCU, 0xFF123400U));
    CHECK(VecU32Equals(ctx.v[13], 0xAAAAAAAAU, 0xBBBBBBBBU, 0x0064FFFEU, 0x80007FFFU));
    CHECK(VecU32Equals(ctx.v[14], 0xAAAAAAAAU, 0xBBBBBBBBU, 0x12340000U, 0xFFFFABCDU));

    // Verify unpacked vectors (exact Xenon 1.0f unsigned / 3.0f signed biases + BE halfwords):
    CHECK(ctx.v[20].f32[0] == 65504.0F);
    CHECK(ctx.v[20].f32[1] == -65504.0F);
    CHECK(ctx.v[20].u32[2] == 0x00000000U);
    CHECK(ctx.v[20].u32[3] == 0x80000000U);
    CHECK(ctx.v[21].f32[0] == 65504.0F);
    CHECK(ctx.v[21].f32[1] == -65504.0F);
    CHECK(ctx.v[21].f32[2] == 0.0F);
    CHECK(ctx.v[21].f32[3] == 1.0F);
    CHECK(VecU32Equals(ctx.v[22], 0x3F800012U, 0x3F800034U, 0x3F800000U, 0x3F8000FFU));
    CHECK(VecU32Equals(ctx.v[23], 0x40400064U, 0x403FFFFEU, 0x403F8000U, 0x40407FFFU));
    CHECK(VecU32Equals(ctx.v[24], 0x3F801234U, 0x3F800000U, 0x3F80FFFFU, 0x3F80ABCDU));
    // SHORT2 & USHORT2 unpack PPC word 3 into X, Y and set Z = 0.0f, W = 1.0f!
    CHECK(VecU32Equals(ctx.v[25], 0x403F8000U, 0x40407FFFU, 0x00000000U, 0x3F800000U));
    CHECK(VecU32Equals(ctx.v[26], 0x3F80FFFFU, 0x3F80ABCDU, 0x00000000U, 0x3F800000U));
  }

  SECTION("!feat_cssc inline CNT V.8B popcount and CPU-OPT-6 post-RET far-code MMIO stubs") {
    A64CpuFeatures no_cssc = env.backend.features();
    no_cssc.feat_cssc = false;
    AotCompileOptions no_cssc_opts = MakeOpts(env.backend);
    no_cssc_opts.fastmem_mmio_enabled = false;
    AotCompiler no_cssc_compiler(no_cssc, no_cssc_opts);

    constexpr std::uint32_t k_fn = 0x82040400U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 64U);
    HIRValue* x64 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    HIRValue* ea = b.LoadContext(GprOff(4U), TypeName::kInt32);
    HIRValue* loaded32 = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
    b.Store(b.Add(ea, b.LoadConstantUint32(4U)),
            b.Add(loaded32, b.PopCount(b.Truncate(x64, TypeName::kInt32))), MemFlags::kBigEndian);
    b.StoreContext(GprOff(5U), b.PopCount(x64));
    b.Return();

    const AotCompileResult res = no_cssc_compiler.CompileHIR(b.Module(), k_fn, 64U);
    REQUIRE(res.ok);
    CHECK(res.optimize_stats.far_stubs_emitted >= 2U);

    const std::size_t ret_idx = FindFirstRetWord(res.function.code_words);
    REQUIRE(ret_idx < res.function.code_words.size());
    // Every MMIO helper relocation must reside in the cold far-code tail AFTER RET!
    REQUIRE_FALSE(res.function.relocations.empty());
    for (const AotRelocation& rel : res.function.relocations) {
      CHECK(rel.code_word_offset > ret_idx);
    }
    // Verify NEON CNT Vn.8B (0x0E205800) was emitted inline for !feat_cssc!
    bool has_cnt8b = false;
    for (const std::uint32_t w : res.function.code_words) {
      if ((w & 0xFFFFFC00U) == 0x0E205800U) {
        has_cnt8b = true;
      }
    }
    CHECK(has_cnt8b);

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}, ComputeCpuFeatureMask(no_cssc)).ok);

    constexpr std::uint32_t k_ram = 0x70006000U;
    env.mem.Write<std::uint32_t>(k_ram, 100U);
    PPCContext ctx{};
    ctx.r[3] = 0xF0F0F0F00F0F0F0FULL;  // 32 set bits total, 16 set bits in low 32
    ctx.r[4] = k_ram;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(ctx.r[5] == 32ULL);
    CHECK(env.mem.Read<std::uint32_t>(k_ram + 4U) == 116U);
  }
}

// ============================================================================
// 5. CPU-OPT-13: O(1) PC-Relative ARM64 Jump Tables & O(log2 N) Sparse Switches
// ============================================================================

TEST_CASE("CPU-OPT-13: Dense switch emits O(1) PIC ARM64 jump table and sparse emits O(log2 N)",
          "[cpu][aot][sprint5]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  SECTION("Dense 8-case PPC switch emits O(1) ADR+LDRSW+BR jump table with 0 relocations") {
    constexpr std::uint32_t k_fn = 0x82050000U;
    constexpr std::uint32_t k_tbl = 0x82050200U;

    // 8-entry Xbox 360 32-bit switch table (indices 0..7; index 3 intentionally routes to default
    // to exercise gap slots in the dense jump table!):
    std::vector<std::uint32_t> code = {
        EncD(10U, 0U, 3U, 7),             // 0x00: cmplwi cr0, r3, 7
        EncBc(12U, 1U, 0x60),             // 0x04: bgt -> default at 0x64
        EncD(15U, 10U, 0U, -0x7DFB),      // 0x08: lis r10, 0x8205
        EncD(24U, 10U, 10U, 0x0200),      // 0x0C: ori r10, r10, 0x0200
        EncRlwinm(11U, 3U, 2U, 0U, 29U),  // 0x10: r11 = r3 << 2
        EncX(31U, 12U, 10U, 11U, 23U),    // 0x14: lwzx r12, r10, r11
        EncMtctr(12U),                    // 0x18: mtctr r12
        k_ppc_bctr,                       // 0x1C: bctr
    };
    const std::uint32_t default_pc = k_fn + 0x64U;
    std::vector<std::uint32_t> tbl_entries;
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      const std::uint32_t case_pc = k_fn + 0x20U + i * 8U;
      tbl_entries.push_back((i == 3U) ? default_pc : case_pc);
      code.push_back(EncD(14U, 3U, 0U, static_cast<std::int32_t>(1000U + i * 11U)));
      code.push_back(k_ppc_blr);
    }
    code.push_back(k_ppc_nop);               // 0x60
    code.push_back(EncD(14U, 3U, 0U, -77));  // 0x64: default
    code.push_back(k_ppc_blr);               // 0x68

    WriteGuestWords(env.mem, k_fn, code);
    WriteGuestWords(env.mem, k_tbl, tbl_entries);

    const AotCompileResult res = compiler.CompileGuestFunction(env.mem, k_fn, k_tbl);
    REQUIRE(res.ok);
    CHECK(res.optimize_stats.jump_tables_emitted == 1U);

    // Verify ADR + LDRSW [Xn, Xm, LSL #2] + BR Xn appear in the emitted machine code, and ZERO
    // relocations appear in the hot body (only lwzx's far-code MMIO helper relocs after RET)!
    bool has_adr = false;
    bool has_ldrsw_reg = false;
    bool has_br = false;
    const std::size_t ret_idx = FindFirstRetWord(res.function.code_words);
    for (const AotRelocation& rel : res.function.relocations) {
      CHECK(rel.code_word_offset > ret_idx);
      CHECK((rel.kind == AotRelocKind::kRelocHelperAddr ||
             rel.kind == AotRelocKind::kRelocResolveThunk));
    }
    for (std::size_t i = 0U; i < ret_idx; ++i) {
      const std::uint32_t w = res.function.code_words[i];
      if ((w & 0x9F000000U) == 0x10000000U) {
        has_adr = true;
      }
      if ((w & 0xFFE0EC00U) == 0xB8A06800U) {
        has_ldrsw_reg = true;
      }
      if ((w & 0xFFFFFC1FU) == 0xD61F0000U) {
        has_br = true;
      }
    }
    CHECK(has_adr);
    CHECK(has_ldrsw_reg);
    CHECK(has_br);

    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {res.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    for (std::uint32_t i = 0U; i < 8U; ++i) {
      PPCContext ctx{};
      ctx.r[3] = i;
      REQUIRE(env.backend.Execute(&ctx, k_fn));
      if (i == 3U) {
        CHECK(ctx.r[3] == 0xFFFFFFFFFFFFFFB3ULL);  // -77 default
      } else {
        CHECK(ctx.r[3] == 1000ULL + i * 11ULL);
      }
    }
    for (const std::uint64_t oob : {8ULL, 99ULL, 0xFFFFFFFFULL}) {
      PPCContext ctx{};
      ctx.r[3] = oob;
      REQUIRE(env.backend.Execute(&ctx, k_fn));
      CHECK(ctx.r[3] == 0xFFFFFFFFFFFFFFB3ULL);
    }
  }

  SECTION("Direct HIR dense jump table rejects misaligned, below-min, gap, and above-max targets") {
    constexpr std::uint32_t k_fn = 0x82050600U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 128U);
    HIRValue* target = b.LoadContext(GprOff(3U), TypeName::kInt32);

    std::array<HIRLabel*, 6> case_lbls{};
    std::array<HIRLabel*, 5> next_lbls{};
    for (std::size_t i = 0U; i < 6U; ++i) {
      case_lbls[i] = b.NewLabel("case");
      if (i < 5U) {
        next_lbls[i] = b.NewLabel("next");
      }
    }
    HIRLabel* def_lbl = b.NewLabel("default");

    // Dense targets: 0x82051000 + {0, 4, 8, 16, 20, 24} (note gap at +12!).
    constexpr std::array<std::uint32_t, 6> pcs = {
        0x82051000U, 0x82051004U, 0x82051008U, 0x82051010U, 0x82051014U, 0x82051018U,
    };
    for (std::size_t i = 0U; i < 6U; ++i) {
      b.BranchTrue(b.CompareEq(target, b.LoadConstantUint32(pcs[i])), case_lbls[i]);
      b.Branch((i < 5U) ? next_lbls[i] : def_lbl);
      if (i < 5U) {
        b.MarkLabel(next_lbls[i]);
      }
    }
    for (std::size_t i = 0U; i < 6U; ++i) {
      b.MarkLabel(case_lbls[i]);
      b.StoreContext(GprOff(4U), b.LoadConstantUint64(500ULL + i));
      b.Return();
    }
    b.MarkLabel(def_lbl);
    b.StoreContext(GprOff(4U), b.LoadConstantUint64(999ULL));
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 128U);
    REQUIRE(res.ok);
    CHECK(res.optimize_stats.jump_tables_emitted == 1U);
    CHECK(res.function.relocations.empty());  // 100% PIC signed 32-bit offsets!

    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {res.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    for (std::size_t i = 0U; i < 6U; ++i) {
      PPCContext ctx{};
      ctx.r[3] = pcs[i];
      REQUIRE(env.backend.Execute(&ctx, k_fn));
      CHECK(ctx.r[4] == 500ULL + i);
    }
    // Probe below-min, gap (+12), misaligned (+2), and above-max!
    for (const std::uint32_t bad_pc :
         {0x82050FFCU, 0x8205100CU, 0x82051002U, 0x8205101CU, 0x00000002U}) {
      PPCContext ctx{};
      ctx.r[3] = bad_pc;
      REQUIRE(env.backend.Execute(&ctx, k_fn));
      CHECK(ctx.r[4] == 999ULL);
    }
  }

  SECTION("Sparse 8-case PPC switch falls back to O(log2 N) binary search and executes cleanly") {
    constexpr std::uint32_t k_fn = 0x82060000U;
    constexpr std::uint32_t k_tbl = 0x82062000U;

    // 8 cases spaced by 0x100 bytes (span_words = 7 * 64 = 448 > 4 * 8 = 32 -> sparse!).
    const std::array<std::uint32_t, 10> header = {
        EncD(10U, 0U, 3U, 7),             // 0x00: cmplwi cr0, r3, 7
        EncBc(12U, 1U, 0x20),             // 0x04: bgt -> default at 0x24
        EncD(15U, 10U, 0U, -0x7DFA),      // 0x08: lis r10, 0x8206
        EncD(24U, 10U, 10U, 0x2000),      // 0x0C: ori r10, r10, 0x2000
        EncRlwinm(11U, 3U, 2U, 0U, 29U),  // 0x10: r11 = r3 << 2
        EncX(31U, 12U, 10U, 11U, 23U),    // 0x14: lwzx r12, r10, r11
        EncMtctr(12U),                    // 0x18: mtctr r12
        k_ppc_bctr,                       // 0x1C: bctr
        k_ppc_nop,                        // 0x20
        EncD(14U, 3U, 0U, -99),           // 0x24: default
    };
    WriteGuestWords(env.mem, k_fn, header);
    env.mem.Write<std::uint32_t>(k_fn + 0x28U, k_ppc_blr);

    std::vector<std::uint32_t> tbl_entries;
    for (std::uint32_t i = 0U; i < 8U; ++i) {
      const std::uint32_t case_pc = k_fn + 0x100U + i * 0x100U;
      tbl_entries.push_back(case_pc);
      env.mem.Write<std::uint32_t>(case_pc + 0U,
                                   EncD(14U, 3U, 0U, static_cast<std::int32_t>(2000U + i * 7U)));
      env.mem.Write<std::uint32_t>(case_pc + 4U, k_ppc_blr);
    }
    WriteGuestWords(env.mem, k_tbl, tbl_entries);

    const AotCompileResult res = compiler.CompileGuestFunction(env.mem, k_fn, k_tbl);
    REQUIRE(res.ok);
    CHECK(res.optimize_stats.jump_tables_emitted == 0U);

    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {res.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    for (std::uint32_t i = 0U; i < 8U; ++i) {
      PPCContext ctx{};
      ctx.r[3] = i;
      REQUIRE(env.backend.Execute(&ctx, k_fn));
      CHECK(ctx.r[3] == 2000ULL + i * 7ULL);
    }
    PPCContext oob_ctx{};
    oob_ctx.r[3] = 42ULL;
    REQUIRE(env.backend.Execute(&oob_ctx, k_fn));
    CHECK(oob_ctx.r[3] == 0xFFFFFFFFFFFFFF9DULL);  // -99
  }
}

// ============================================================================
// 6. Sprint #5 Wave 2 Audit Remediations (CPU-NEW-01 .. CPU-NEW-04)
// ============================================================================

TEST_CASE("CPU-NEW-01: Outlined __restgprlr dynamic blr, multi-frame unwind & O(1) sibling loop",
          "[cpu][aot][ppc][sprint5][wave2]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  SECTION("Outlined __restgprlr epilogue (no local mtlr) + multi-frame r1 > caller_sp unwind") {
    constexpr std::uint32_t k_top = 0x82070000U;
    constexpr std::uint32_t k_mid = 0x82070100U;
    constexpr std::uint32_t k_cal = 0x82070200U;
    constexpr std::uint32_t k_rest = 0x82070300U;
    constexpr std::uint32_t k_jmpbuf = 0x70010000U;
    constexpr std::uint32_t k_stack_top = 0x70020000U;

    // __restgprlr_14 (0x82070300): ZERO local `mtlr`! Restores r14 and executes `blr`.
    const std::array<std::uint32_t, 2> rest_code = {
        EncD(32U, 14U, 1U, -8),  // lwz r14, -8(r1)
        k_ppc_blr,               // blr (must dynamically check lr_aligned == host_return_lr!)
    };

    // Callee (0x82070200):
    //   0x00: mflr r0
    //   0x04: stw r0, 4(r1)
    //   0x08: stw r14, -8(r1)
    //   0x0C: stwu r1, -64(r1)
    //   0x10: cmpwi cr0, r3, 0   (11=cmpi, cr0, L=0, r3, 0)
    //   0x14: bne +0x18          (-> 0x2C unwind path!)
    //   0x18: lwz r0, 68(r1)
    //   0x1C: addi r1, r1, 64
    //   0x20: mtlr r0
    //   0x24: b __restgprlr_14   (+0xDC -> 0x82070300)
    //   0x28: nop
    //   0x2C: lwz r1, 0(r4)      (restore Top's r1 -> r1 > Middle's caller_sp!)
    //   0x30: lwz r0, 4(r4)      (load Top's post-call resume PC)
    //   0x34: mtlr r0
    //   0x38: b __restgprlr_14   (+0xC8 -> 0x82070300)
    const std::array<std::uint32_t, 15> cal_code = {
        EncMflr(0U),
        EncD(36U, 0U, 1U, 4),
        EncD(36U, 14U, 1U, -8),
        EncD(37U, 1U, 1U, -64),
        EncD(11U, 0U, 3U, 0),
        EncBc(4U, 2U, 0x18),
        EncD(32U, 0U, 1U, 68),
        EncD(14U, 1U, 1U, 64),
        EncMtlr(0U),
        EncB(0xDC),
        k_ppc_nop,
        EncD(32U, 1U, 4U, 0),
        EncD(32U, 0U, 4U, 4),
        EncMtlr(0U),
        EncB(0xC8),
    };

    // Middle (0x82070100):
    //   0x00: mflr r0
    //   0x04: stw r0, 4(r1)
    //   0x08: stwu r1, -64(r1)
    //   0x0C: bl Callee          (+0xF4 -> 0x82070200)
    //   0x10: li r5, 0x1234      (MUST be skipped on multi-frame unwind!)
    //   0x14: lwz r0, 68(r1)
    //   0x18: addi r1, r1, 64
    //   0x1C: mtlr r0
    //   0x20: blr
    const std::array<std::uint32_t, 9> mid_code = {
        EncMflr(0U),
        EncD(36U, 0U, 1U, 4),
        EncD(37U, 1U, 1U, -64),
        EncB(0xF4, /*lk=*/true),
        EncD(14U, 5U, 0U, 0x1234),
        EncD(32U, 0U, 1U, 68),
        EncD(14U, 1U, 1U, 64),
        EncMtlr(0U),
        k_ppc_blr,
    };

    // Top (0x82070000):
    //   0x00: mflr r0
    //   0x04: stw r0, 4(r1)
    //   0x08: stwu r1, -64(r1)
    //   0x0C: stw r1, 0(r4)      (jmp_buf.sp = Top's frame sp)
    //   0x10: lis r6, 0x8207     (-0x7DF9)
    //   0x14: ori r6, r6, 0x0020 (jmp_buf.pc = Top + 0x20, right after `bl Middle`!)
    //   0x18: stw r6, 4(r4)
    //   0x1C: bl Middle          (+0xE4 -> 0x82070100)
    //   0x20: li r7, 0x7777      (executed on BOTH normal return AND multi-frame unwind!)
    //   0x24: lwz r0, 68(r1)
    //   0x28: addi r1, r1, 64
    //   0x2C: mtlr r0
    //   0x30: blr
    const std::array<std::uint32_t, 13> top_code = {
        EncMflr(0U),
        EncD(36U, 0U, 1U, 4),
        EncD(37U, 1U, 1U, -64),
        EncD(36U, 1U, 4U, 0),
        EncD(15U, 6U, 0U, -0x7DF9),
        EncD(24U, 6U, 6U, 0x0020),
        EncD(36U, 6U, 4U, 4),
        EncB(0xE4, /*lk=*/true),
        EncD(14U, 7U, 0U, 0x7777),
        EncD(32U, 0U, 1U, 68),
        EncD(14U, 1U, 1U, 64),
        EncMtlr(0U),
        k_ppc_blr,
    };

    WriteGuestWords(env.mem, k_top, top_code);
    WriteGuestWords(env.mem, k_mid, mid_code);
    WriteGuestWords(env.mem, k_cal, cal_code);
    WriteGuestWords(env.mem, k_rest, rest_code);

    const std::array<AotBatchFunctionInput, 4> batch_inputs = {{
        {k_top, k_top + static_cast<std::uint32_t>(top_code.size() * 4U), {}},
        {k_mid, k_mid + static_cast<std::uint32_t>(mid_code.size() * 4U), {}},
        {k_cal, k_cal + static_cast<std::uint32_t>(cal_code.size() * 4U), {}},
        {k_rest, k_rest + static_cast<std::uint32_t>(rest_code.size() * 4U), {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, batch_inputs);
    REQUIRE(batch.results.size() == 4U);
    std::vector<AotCompiledFunction> funcs;
    for (const auto& r : batch.results) {
      REQUIRE(r.ok);
      funcs.push_back(r.function);
    }

    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, std::move(funcs));
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    // 1. Normal return path (r3 == 0): Middle runs `li r5, 0x1234` and Top runs `li r7, 0x7777`.
    {
      PPCContext ctx{};
      ctx.r[1] = k_stack_top;
      ctx.r[3] = 0ULL;
      ctx.r[4] = k_jmpbuf;
      ctx.r[5] = 0ULL;
      ctx.r[14] = 0xCAFEULL;
      REQUIRE(env.backend.Execute(&ctx, k_top));
      CHECK(ctx.r[1] == k_stack_top);
      CHECK(ctx.r[5] == 0x1234ULL);
      CHECK(ctx.r[7] == 0x7777ULL);
      CHECK(ctx.r[14] == 0xCAFEULL);
      CHECK(ctx.dynamic_blr_target_pc == 0U);
    }

    // 2. Multi-frame unwind path (r3 == 1): Callee jumps to outlined __restgprlr_14 with Top's r1
    //    and Top+0x20 in LR -> unwinds cleanly past Middle without executing `li r5, 0x1234`!
    {
      PPCContext ctx{};
      ctx.r[1] = k_stack_top;
      ctx.r[3] = 1ULL;
      ctx.r[4] = k_jmpbuf;
      ctx.r[5] = 0ULL;
      ctx.r[14] = 0xBEEFULL;
      env.mem.Write<std::uint32_t>(k_stack_top - 64U - 8U, 0x11223344U);
      REQUIRE(env.backend.Execute(&ctx, k_top));
      CHECK(ctx.r[1] == k_stack_top);
      CHECK(ctx.r[5] == 0ULL);  // Middle's post-call instruction was bypassed!
      CHECK(ctx.r[7] == 0x7777ULL);
      CHECK(ctx.r[14] == 0x11223344ULL);  // Outlined __restgprlr_14 restored r14 from Top's frame!
      CHECK(ctx.dynamic_blr_target_pc == 0U);
    }
  }

  SECTION("20,000 chained `mtlr Thunk; blr` sibling hops run in O(1) stack on 512 KiB pthread") {
    constexpr std::uint32_t k_caller = 0x82070400U;
    constexpr std::uint32_t k_thunk_a = 0x82070500U;
    constexpr std::uint32_t k_thunk_b = 0x82070580U;
    constexpr std::uint32_t k_leaf = 0x82070600U;
    constexpr std::uint32_t k_stack_top = 0x70030000U;

    // Caller (0x82070400):
    //   mflr r0; stw r0, 4(r1); stwu r1, -32(r1); bl ThunkA (+0xF4);
    //   addi r3, r3, 100; lwz r0, 36(r1); addi r1, r1, 32; mtlr r0; blr
    const std::array<std::uint32_t, 9> caller_code = {
        EncMflr(0U),
        EncD(36U, 0U, 1U, 4),
        EncD(37U, 1U, 1U, -32),
        EncB(0xF4, /*lk=*/true),
        EncD(14U, 3U, 3U, 100),
        EncD(32U, 0U, 1U, 36),
        EncD(14U, 1U, 1U, 32),
        EncMtlr(0U),
        k_ppc_blr,
    };

    // Ping-pong sibling thunks ThunkA (0x82070500) <-> ThunkB (0x82070580) at same r1:
    // while (r4 != 0) { --r4; ++r3; mtlr PeerThunk; blr; }
    // when r4 == 0: mtlr Leaf (0x82070600); blr!
    // Leaf (0x82070600): NO mtlr! Just `addi r3, r3, 7; blr;` (verifies StoreHostReturnLr(lr)!).
    auto make_thunk = [](std::uint16_t peer_low16) -> std::array<std::uint32_t, 13> {
      return {
          EncD(11U, 0U, 4U, 0),                                        // 0x00: cmpwi cr0, r4, 0
          EncBc(12U, 2U, 0x20),                                        // 0x04: beq -> 0x24
          EncD(14U, 4U, 4U, -1),                                       // 0x08: subi r4, r4, 1
          EncD(14U, 3U, 3U, 1),                                        // 0x0C: addi r3, r3, 1
          EncD(15U, 12U, 0U, -0x7DF9),                                 // 0x10: lis r12, 0x8207
          EncD(24U, 12U, 12U, static_cast<std::int32_t>(peer_low16)),  // 0x14: ori r12, peer
          EncMtlr(12U),                                                // 0x18: mtlr r12
          k_ppc_blr,                                                   // 0x1C: blr (sibling hop!)
          k_ppc_nop,                                                   // 0x20
          EncD(15U, 12U, 0U, -0x7DF9),                                 // 0x24: lis r12, 0x8207
          EncD(24U, 12U, 12U, 0x0600),  // 0x28: ori r12, 0x0600 (Leaf)
          EncMtlr(12U),                 // 0x2C: mtlr r12
          k_ppc_blr,                    // 0x30: blr
      };
    };
    const auto thunk_a_code = make_thunk(0x0580U);
    const auto thunk_b_code = make_thunk(0x0500U);
    WriteGuestWords(env.mem, k_caller, caller_code);
    WriteGuestWords(env.mem, k_thunk_a, thunk_a_code);
    WriteGuestWords(env.mem, k_thunk_b, thunk_b_code);
    const std::array<std::uint32_t, 2> leaf_code = {
        EncD(14U, 3U, 3U, 7),
        k_ppc_blr,
    };
    WriteGuestWords(env.mem, k_leaf, leaf_code);

    const std::array<AotBatchFunctionInput, 4> batch_inputs = {{
        {k_caller, k_caller + static_cast<std::uint32_t>(caller_code.size() * 4U), {}},
        {k_thunk_a, k_thunk_a + static_cast<std::uint32_t>(thunk_a_code.size() * 4U), {}},
        {k_thunk_b, k_thunk_b + static_cast<std::uint32_t>(thunk_b_code.size() * 4U), {}},
        {k_leaf, k_leaf + 8U, {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, batch_inputs);
    REQUIRE(batch.results.size() == 4U);
    std::vector<AotCompiledFunction> funcs;
    for (const auto& r : batch.results) {
      REQUIRE(r.ok);
      funcs.push_back(r.function);
    }

    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, std::move(funcs));
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    struct ThreadArgs {
      A64Backend* backend = nullptr;
      std::uint32_t entry = 0U;
      std::uint32_t stack_top = 0U;
      bool ok = false;
      std::uint64_t out_r3 = 0ULL;
      std::uint32_t out_dyn_blr = 1U;
    } args{.backend = &env.backend, .entry = k_caller, .stack_top = k_stack_top};

    pthread_attr_t attr{};
    REQUIRE(pthread_attr_init(&attr) == 0);
    REQUIRE(pthread_attr_setstacksize(&attr, 512ULL * 1024ULL) == 0);
    pthread_t tid{};
    auto runner = +[](void* raw) -> void* {
      auto* a = static_cast<ThreadArgs*>(raw);
      PPCContext ctx{};
      ctx.r[1] = a->stack_top;
      ctx.r[3] = 0ULL;
      ctx.r[4] = 20000ULL;
      a->ok = a->backend->Execute(&ctx, a->entry);
      a->out_r3 = ctx.r[3];
      a->out_dyn_blr = ctx.dynamic_blr_target_pc;
      return nullptr;
    };
    REQUIRE(pthread_create(&tid, &attr, runner, &args) == 0);
    REQUIRE(pthread_join(tid, nullptr) == 0);
    pthread_attr_destroy(&attr);

    // Verify Caller's translated HIR has ZERO kCallIndirect (removed sibling_thunk [S6-CPU-02]).
    {
      HIRBuilder chk_b;
      PpcFrontendOptions fe_opts{};
      fe_opts.optimize = false;
      REQUIRE(PpcFrontend::TranslateFunction(
                  env.mem, k_caller, k_caller + static_cast<std::uint32_t>(caller_code.size() * 4U),
                  chk_b, fe_opts)
                  .ok);
      std::size_t indirect_calls = 0U;
      for (const HIRBlock* blk = chk_b.Module().EntryBlock(); blk != nullptr; blk = blk->next) {
        for (const HIRInstr* ins = blk->instr_head; ins != nullptr; ins = ins->next) {
          if (ins->opcode == Opcode::kCallIndirect) {
            ++indirect_calls;
          }
        }
      }
      CHECK(indirect_calls == 0U);
    }

    REQUIRE(args.ok);
    // ThunkA overwrote LR (`mtlr ThunkB; blr`) destroying Caller's return address, so Caller pops
    // its Darwin frame cleanly via RET -> HostToGuestThunk runs all 20,000 hops in O(1) stack ->
    // Leaf (`addi r3, r3, 7; blr`) exits with 20,007 (never executing Caller's unreachable +100!).
    CHECK(args.out_r3 == 20007ULL);
    CHECK(args.out_dyn_blr == 0U);
  }
}

TEST_CASE("CPU-NEW-02: AotLoader marks ShadowPageTable translated-code bits on out-of-line pages",
          "[cpu][aot][sprint5][wave2]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  constexpr std::uint32_t k_fn = 0x82082000U;
  constexpr std::uint32_t k_ool_low_page = 0x82080U;  // < fn.guest_addr!
  constexpr std::uint32_t k_untouched_page = 0x82081U;
  constexpr std::uint32_t k_entry_page = 0x82082U;
  constexpr std::uint32_t k_ool_high_page = 0x82085U;  // >= fn.guest_addr + fn.guest_size!

  HIRBuilder b;
  b.SetGuestRange(k_fn, k_fn + 16U);
  b.StoreContext(GprOff(3U), b.LoadConstantUint64(42ULL));
  b.Return();

  AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 16U);
  REQUIRE(res.ok);
  res.function.covered_guest_pages.push_back(k_ool_low_page);
  res.function.covered_guest_pages.push_back(k_ool_high_page);

  AotLoader loader;
  const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {res.function});
  REQUIRE(loaded.ok);
  REQUIRE(loaded.audit_report.IsClean());

  CHECK(env.mem.shadow_page_table().Load(k_ool_low_page).HasTranslatedCode());
  CHECK_FALSE(env.mem.shadow_page_table().Load(k_untouched_page).HasTranslatedCode());
  CHECK(env.mem.shadow_page_table().Load(k_entry_page).HasTranslatedCode());
  CHECK(env.mem.shadow_page_table().Load(k_ool_high_page).HasTranslatedCode());

  // Verify SMC invalidation on the out-of-line low page evicts k_fn and clears its translated bit!
  CHECK(loader.LookupAotEntry(k_fn) != nullptr);
  CHECK(loader.InvalidateGuestRange(k_ool_low_page << guest_page_shift_4k, 4U,
                                    env.backend.code_cache(), &env.mem.shadow_page_table(),
                                    &env.backend.symbol_table()) == 1U);
  CHECK(loader.LookupAotEntry(k_fn) == nullptr);
  CHECK_FALSE(env.mem.shadow_page_table().Load(k_ool_low_page).HasTranslatedCode());
}

TEST_CASE("CPU-NEW-03: Tier-2 LSE atomics bracket lse_in_flight & skip dirty/epoch on failed CAS",
          "[cpu][aot][sprint5][wave2]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  const std::uint32_t phys_mirror =
      env.mem.AllocatePhysical(0x10000U, 0x10000U, PageAccess::kReadWrite);
  REQUIRE(phys_mirror != 0U);
  const std::uint32_t phys_page =
      Memory::PhysicalMirrorToPhysical(phys_mirror) >> guest_page_shift_4k;

  auto read_in_flight = [&](std::uint32_t addr) -> std::uint32_t {
    const auto& g = env.backend.reservation_table().GranuleFor(addr);
    std::uint32_t val = 0U;
    std::memcpy(&val, reinterpret_cast<const std::byte*>(&g) + 4U, sizeof(val));
    return val;
  };

  constexpr std::uint32_t k_cas32_fn = 0x82090000U;
  constexpr std::uint32_t k_cas64_fn = 0x82090100U;
  constexpr std::uint32_t k_rmw_fn = 0x82090200U;

  // 1. 32-bit BE AtomicCompareExchange: r3 = CAS(addr=r4, exp=r5, des=r6)
  {
    HIRBuilder b;
    b.SetGuestRange(k_cas32_fn, k_cas32_fn + 32U);
    HIRValue* addr = b.Truncate(b.LoadContext(GprOff(4U), TypeName::kInt64), TypeName::kInt32);
    HIRValue* exp = b.Truncate(b.LoadContext(GprOff(5U), TypeName::kInt64), TypeName::kInt32);
    HIRValue* des = b.Truncate(b.LoadContext(GprOff(6U), TypeName::kInt64), TypeName::kInt32);
    HIRValue* old = b.AtomicCompareExchange(addr, exp, des, MemFlags::kBigEndian);
    b.StoreContext(GprOff(3U), b.ZeroExtend(old, TypeName::kInt64));
    b.Return();
    const AotCompileResult r32 = compiler.CompileHIR(b.Module(), k_cas32_fn, 32U);
    REQUIRE(r32.ok);

    // 2. 64-bit BE AtomicCompareExchange: r3 = CAS64(addr=r4, exp=r5, des=r6)
    HIRBuilder b64;
    b64.SetGuestRange(k_cas64_fn, k_cas64_fn + 32U);
    HIRValue* a64 = b64.Truncate(b64.LoadContext(GprOff(4U), TypeName::kInt64), TypeName::kInt32);
    HIRValue* e64 = b64.LoadContext(GprOff(5U), TypeName::kInt64);
    HIRValue* d64 = b64.LoadContext(GprOff(6U), TypeName::kInt64);
    HIRValue* o64 = b64.AtomicCompareExchange(a64, e64, d64, MemFlags::kBigEndian);
    b64.StoreContext(GprOff(3U), o64);
    b64.Return();
    const AotCompileResult r64 = compiler.CompileHIR(b64.Module(), k_cas64_fn, 32U);
    REQUIRE(r64.ok);

    // 3. Combined LSE RMWs (AtomicAdd, AtomicExchange, AtomicOr, AtomicAnd, AtomicXor) on BE u32
    HIRBuilder brmw;
    brmw.SetGuestRange(k_rmw_fn, k_rmw_fn + 64U);
    HIRValue* armw =
        brmw.Truncate(brmw.LoadContext(GprOff(4U), TypeName::kInt64), TypeName::kInt32);
    (void)brmw.AtomicAdd(armw, brmw.LoadConstantUint32(4U), MemFlags::kBigEndian);
    (void)brmw.AtomicOr(armw, brmw.LoadConstantUint32(0x100U), MemFlags::kBigEndian);
    (void)brmw.AtomicAnd(armw, brmw.LoadConstantUint32(0xFFFF0FF7U), MemFlags::kBigEndian);
    (void)brmw.AtomicXor(armw, brmw.LoadConstantUint32(0x0020U), MemFlags::kBigEndian);
    HIRValue* prev =
        brmw.AtomicExchange(armw, brmw.LoadConstantUint32(0x778899AAU), MemFlags::kBigEndian);
    brmw.StoreContext(GprOff(3U), brmw.ZeroExtend(prev, TypeName::kInt64));
    brmw.Return();
    const AotCompileResult rrmw = compiler.CompileHIR(brmw.Module(), k_rmw_fn, 64U);
    REQUIRE(rrmw.ok);

    AotLoader loader;
    const AotLoadResult loaded =
        LoadArchiveFuncs(loader, env, {r32.function, r64.function, rrmw.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    // Test 32-bit failed CAS -> ZERO dirty mark, ZERO epoch bump, lse_in_flight == 0!
    env.mem.Write<std::uint32_t>(phys_mirror, 0x11223344U);
    env.mem.dirty_tracker().ResetAllClean();
    REQUIRE_FALSE(env.mem.dirty_tracker().IsPageDirty(phys_page));
    const std::uint64_t ep0 = env.backend.reservation_table().GranuleFor(phys_mirror).epoch.load();

    PPCContext ctx{};
    ctx.r[4] = phys_mirror;
    ctx.r[5] = 0xDEADBEEFULL;  // mismatch!
    ctx.r[6] = 0x55667788ULL;
    REQUIRE(env.backend.Execute(&ctx, k_cas32_fn));
    CHECK(ctx.r[3] == 0x11223344ULL);
    CHECK(env.mem.Read<std::uint32_t>(phys_mirror) == 0x11223344U);
    CHECK_FALSE(env.mem.dirty_tracker().IsPageDirty(phys_page));
    CHECK(env.backend.reservation_table().GranuleFor(phys_mirror).epoch.load() == ep0);
    CHECK(read_in_flight(phys_mirror) == 0U);

    // Test 32-bit succeeding CAS -> marks page dirty, bumps epoch by +1, lse_in_flight == 0!
    ctx.r[5] = 0x11223344ULL;
    ctx.r[6] = 0x55667788ULL;
    REQUIRE(env.backend.Execute(&ctx, k_cas32_fn));
    CHECK(ctx.r[3] == 0x11223344ULL);
    CHECK(env.mem.Read<std::uint32_t>(phys_mirror) == 0x55667788U);
    CHECK(env.mem.dirty_tracker().IsPageDirty(phys_page));
    CHECK(env.backend.reservation_table().GranuleFor(phys_mirror).epoch.load() == ep0 + 1ULL);
    CHECK(read_in_flight(phys_mirror) == 0U);

    // Test 64-bit failed vs succeeding CAS on +128 B granule!
    const std::uint32_t addr64 = phys_mirror + 0x1000U;
    const std::uint32_t page64 = Memory::PhysicalMirrorToPhysical(addr64) >> guest_page_shift_4k;
    env.mem.Write<std::uint64_t>(addr64, 0x0102030405060708ULL);
    env.mem.dirty_tracker().ResetAllClean();
    const std::uint64_t ep64 = env.backend.reservation_table().GranuleFor(addr64).epoch.load();

    ctx.r[4] = addr64;
    ctx.r[5] = 0xCAFEBABE00000000ULL;  // mismatch!
    ctx.r[6] = 0xAABBCCDDEEFF0011ULL;
    REQUIRE(env.backend.Execute(&ctx, k_cas64_fn));
    CHECK(ctx.r[3] == 0x0102030405060708ULL);
    CHECK_FALSE(env.mem.dirty_tracker().IsPageDirty(page64));
    CHECK(env.backend.reservation_table().GranuleFor(addr64).epoch.load() == ep64);
    CHECK(read_in_flight(addr64) == 0U);

    ctx.r[5] = 0x0102030405060708ULL;
    REQUIRE(env.backend.Execute(&ctx, k_cas64_fn));
    CHECK(ctx.r[3] == 0x0102030405060708ULL);
    CHECK(env.mem.Read<std::uint64_t>(addr64) == 0xAABBCCDDEEFF0011ULL);
    CHECK(env.mem.dirty_tracker().IsPageDirty(page64));
    CHECK(env.backend.reservation_table().GranuleFor(addr64).epoch.load() == ep64 + 1ULL);
    CHECK(read_in_flight(addr64) == 0U);

    // Test all 5 unconditional LSE RMW ops increment epoch by +5 and leave lse_in_flight == 0!
    const std::uint32_t addr_rmw = phys_mirror + 0x2000U;
    env.mem.Write<std::uint32_t>(addr_rmw, 0x0000000AU);
    const std::uint64_t ep_rmw = env.backend.reservation_table().GranuleFor(addr_rmw).epoch.load();
    ctx.r[4] = addr_rmw;
    REQUIRE(env.backend.Execute(&ctx, k_rmw_fn));
    // (((0x0A + 4) | 0x100) & 0xFFFF0FF7) ^ 0x20 = ((0x10E) & 0xFFFF0FF7) ^ 0x20 = 0x106 ^ 0x20 =
    // 0x126
    CHECK(ctx.r[3] == 0x126ULL);
    CHECK(env.mem.Read<std::uint32_t>(addr_rmw) == 0x778899AAU);
    CHECK(env.backend.reservation_table().GranuleFor(addr_rmw).epoch.load() == ep_rmw + 5ULL);
    CHECK(read_in_flight(addr_rmw) == 0U);
  }
}

TEST_CASE("CPU-NEW-04: Tier-2 VMX Java mode clears FPCR.AH=0 & preserves VMX FPCR across helpers",
          "[cpu][aot][sprint5][wave2]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  constexpr std::uint32_t k_java_fn = 0x820A0000U;
  constexpr std::uint32_t k_nj_fn = 0x820A0100U;

  // 1. Java mode (VSCR.NJ == 0): FPCR.AH MUST be 0 (matching Tier-1 ComputeHostVmxFpcr), even
  //    immediately after `vrefp` / `vrsqrtefp` (which temporarily toggle AH=1 on M6 FEAT_RPRES)!
  //    Verify signed-zero & QNaN behavior of VecMax/VecMin matches Tier-1 bit-for-bit!
  {
    auto build_java_mod = [](HIRBuilder& b, std::uint32_t fn_addr) {
      b.SetGuestRange(fn_addr, fn_addr + 64U);
      HIRValue* v1 = b.LoadContext(VrOff(1U), TypeName::kVec128);
      HIRValue* v2 = b.LoadContext(VrOff(2U), TypeName::kVec128);
      HIRValue* v3 = b.LoadContext(VrOff(3U), TypeName::kVec128);
      // Execute VecRecip + VecRsqrt first so any leaked AH=1 from FEAT_RPRES would corrupt VecMax!
      HIRValue* rcp = b.VecRecip(v3);
      HIRValue* rsq = b.VecRsqrt(v3);
      HIRValue* vmax = b.VecMax(v1, v2, VecLaneType::kFloat32);
      HIRValue* vmin = b.VecMin(v1, v2, VecLaneType::kFloat32);
      b.StoreContext(VrOff(4U), rcp);
      b.StoreContext(VrOff(5U), rsq);
      b.StoreContext(VrOff(6U), vmax);
      b.StoreContext(VrOff(7U), vmin);
      b.Return();
    };

    HIRBuilder b_aot;
    build_java_mod(b_aot, k_java_fn);
    const AotCompileResult aot_res = compiler.CompileHIR(b_aot.Module(), k_java_fn, 64U);
    REQUIRE(aot_res.ok);

    HIRBuilder b_jit;
    build_java_mod(b_jit, k_java_fn + 0x400U);
    const A64CompileResult jit_res = env.backend.CompileHIR(b_jit.Module(), k_java_fn + 0x400U);
    REQUIRE(jit_res.ok);
    REQUIRE(jit_res.host_code != nullptr);

    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {aot_res.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    PPCContext ctx_aot{};
    ctx_aot.vscr = 0U;  // VSCR.NJ == 0 (Java IEEE mode!)
    ctx_aot.v[1] = PpcVecU32(0x80000000U, 0x00000000U, 0x3F800000U, 0x7FC01234U);  // -0, +0, 1, NaN
    ctx_aot.v[2] = PpcVecU32(0x00000000U, 0x80000000U, 0x7FC05678U, 0x40000000U);  // +0, -0, NaN, 2
    ctx_aot.v[3] = PpcVecF32(4.0f, 16.0f, 0.25f, 1.0f);
    PPCContext ctx_jit = ctx_aot;

    REQUIRE(env.backend.Execute(&ctx_aot, k_java_fn));
    REQUIRE(env.backend.Execute(&ctx_jit, k_java_fn + 0x400U));

    for (const std::size_t vr_idx : {4UZ, 5UZ, 6UZ, 7UZ}) {
      CHECK(ctx_aot.v[vr_idx].u32[0] == ctx_jit.v[vr_idx].u32[0]);
      CHECK(ctx_aot.v[vr_idx].u32[1] == ctx_jit.v[vr_idx].u32[1]);
      CHECK(ctx_aot.v[vr_idx].u32[2] == ctx_jit.v[vr_idx].u32[2]);
      CHECK(ctx_aot.v[vr_idx].u32[3] == ctx_jit.v[vr_idx].u32[3]);
    }
    // Under AH == 0 (standard IEEE FMAX/FMIN), max(-0.0f, +0.0f) == +0.0f (0x00000000) and
    // min(+0.0f, -0.0f) == -0.0f (0x80000000), whereas leaked AH == 1 returns the second operand!
    CHECK(ctx_aot.v[6].u32[1] == 0x00000000U);
    CHECK(ctx_aot.v[7].u32[0] == 0x80000000U);
  }

  // 2. Non-Java mode (VSCR.NJ == 1 -> FZ=1) preserved across `kLoadClock` and C++ `kVecPack`
  //    helper (`kSint2101010`), so subsequent VMX `VecAdd` still flushes subnormals to +0.0f!
  {
    HIRBuilder b;
    b.SetGuestRange(k_nj_fn, k_nj_fn + 64U);
    HIRValue* v_sub = b.LoadContext(VrOff(1U), TypeName::kVec128);
    HIRValue* v_zero = b.LoadContext(VrOff(2U), TypeName::kVec128);
    // Enter kVmx FPCR mode before calling helpers:
    HIRValue* pre = b.VecAdd(v_sub, v_zero, VecLaneType::kFloat32);
    // Call kLoadClock + C++ kVecPack/kVecUnpack(kSint2101010) + kBit128 VecShiftLeft helpers:
    HIRValue* clk = b.LoadClock();
    HIRValue* packed = b.VecPack(pre, v_zero, PackType::kSint2101010);
    HIRValue* unpacked = b.VecUnpack(packed, PackType::kSint2101010);
    HIRValue* sh128 = b.VecShiftLeft(unpacked, v_zero, VecLaneType::kUint8, VecShiftMode::kBit128);
    // Subsequent VMX VecAdd MUST still run with VMX FZ=1 (flushing subnormal to 0)!
    HIRValue* post = b.VecAdd(v_sub, v_zero, VecLaneType::kFloat32);
    b.StoreContext(GprOff(3U), clk);
    b.StoreContext(VrOff(3U), sh128);
    b.StoreContext(VrOff(4U), post);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_nj_fn, 64U);
    REQUIRE(res.ok);
    AotLoader loader;
    const AotLoadResult loaded = LoadArchiveFuncs(loader, env, {res.function});
    REQUIRE(loaded.ok);
    REQUIRE(loaded.audit_report.IsClean());

    PPCContext ctx{};
    ctx.vscr = 0x00010000U;  // VSCR.NJ == 1 (Non-Java flush-to-zero!)
    ctx.v[1] = PpcVecU32(0x00000001U, 0x00400000U, 0x80000001U, 0x3F800000U);  // subnormals + 1.0f
    ctx.v[2] = PpcVecU32(0U, 0U, 0U, 0U);
    REQUIRE(env.backend.Execute(&ctx, k_nj_fn));
    CHECK(ctx.v[4].u32[0] == 0x00000000U);  // Subnormal flushed to zero -> VMX FPCR preserved!
    CHECK(ctx.v[4].u32[1] == 0x00000000U);
    CHECK((ctx.v[4].u32[2] & 0x7FFFFFFFU) == 0x00000000U);
    CHECK(ctx.v[4].u32[3] == 0x3F800000U);
  }
}

// ============================================================================
// 8. Sprint #7 Audit Closure Tests (S6-CPU-02, S6-CPU-03, S6-CPU-05, S6-CPU-06)
// ============================================================================

TEST_CASE(
    "S6-CPU-02: Intra-frame, recursive, & frameless setjmp/longjmp unwind without CallIndirect",
    "[cpu][aot][ppc][sprint7]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  // Helpers:
  //   k_setjmp (0x82090000): saves r1 at 0(r3), LR at 4(r3), r14 at 8(r3); returns r3 = 0.
  //   k_longjmp (0x82090100): restores r14 from 8(r3), r1 from 0(r3), LR from 4(r3), r3 = r4; blr!
  constexpr std::uint32_t k_setjmp = 0x82090000U;
  constexpr std::uint32_t k_longjmp = 0x82090100U;
  constexpr std::uint32_t k_jmp_buf = 0x70020000U;
  constexpr std::uint32_t k_stack_top = 0x70028000U;

  const std::array<std::uint32_t, 7> setjmp_code = {
      EncD(36U, 1U, 3U, 0),   // stw r1, 0(r3)
      EncMflr(0U),            // mflr r0
      EncD(36U, 0U, 3U, 4),   // stw r0, 4(r3)
      EncD(36U, 14U, 3U, 8),  // stw r14, 8(r3)
      EncD(14U, 3U, 0U, 0),   // li r3, 0
      k_ppc_blr,
      k_ppc_nop,
  };
  const std::array<std::uint32_t, 8> longjmp_code = {
      EncD(32U, 14U, 3U, 8),        // lwz r14, 8(r3)
      EncD(32U, 0U, 3U, 4),         // lwz r0, 4(r3)
      EncD(32U, 1U, 3U, 0),         // lwz r1, 0(r3)
      EncX(31U, 4U, 3U, 4U, 444U),  // mr r3, r4 (or r3, r4, r4: rS=4, rA=3, rB=4)
      EncMtlr(0U),                  // mtlr r0
      k_ppc_blr,
      k_ppc_nop,
      k_ppc_nop,
  };
  WriteGuestWords(env.mem, k_setjmp, setjmp_code);
  WriteGuestWords(env.mem, k_longjmp, longjmp_code);

  SECTION("Intra-frame setjmp/longjmp resumes done_call with 0 phantom compiles & O(1) stack") {
    constexpr std::uint32_t k_driver = 0x82090200U;
    constexpr std::uint32_t k_setjmp_ret_pc = k_driver + 0x1CU;  // PC immediately after `bl setjmp`

    // Driver (0x82090200):
    //   0x00: mflr r0; stw r0, 4(r1); stwu r1, -48(r1);
    //   0x0C: mr r15, r3 (jmp_buf); li r14, 0x1111;
    //   0x14: mr r3, r15;
    //   0x18: bl setjmp   -> return PC = 0x8209021C!
    //   0x1C: cmpwi cr0, r3, 0; bne +0x18 (0x38: resumed!)
    //   0x24: li r14, 0x2222 (clobber r14 before longjmp);
    //   0x28: mr r3, r15; li r4, 42;
    //   0x30: bl longjmp  -> unwinds straight back to 0x8209021C (`done_call`)!
    //   0x34: li r3, 0xBAD (unreachable!)
    //   0x38: add r3, r3, r14  (42 + 0x1111 = 0x113B);
    //   0x3C: lwz r0, 52(r1); addi r1, r1, 48; mtlr r0; blr
    const std::array<std::uint32_t, 19> driver_code = {
        EncMflr(0U),                                                            // 0x00
        EncD(36U, 0U, 1U, 4),                                                   // 0x04
        EncD(37U, 1U, 1U, -48),                                                 // 0x08
        EncX(31U, 3U, 15U, 3U, 444U),                                           // 0x0C: mr r15, r3
        EncD(14U, 14U, 0U, 0x1111),                                             // 0x10: li r14
        EncX(31U, 15U, 3U, 15U, 444U),                                          // 0x14: mr r3, r15
        EncB(static_cast<std::int32_t>(k_setjmp - (k_driver + 0x18U)), true),   // 0x18: bl setjmp
        EncD(11U, 0U, 3U, 0),                                                   // 0x1C: cmpwi r3, 0
        EncBc(4U, 2U, 0x18),                                                    // 0x20: bne -> 0x38
        EncD(14U, 14U, 0U, 0x2222),                                             // 0x24: li r14
        EncX(31U, 15U, 3U, 15U, 444U),                                          // 0x28: mr r3, r15
        EncD(14U, 4U, 0U, 42),                                                  // 0x2C: li r4, 42
        EncB(static_cast<std::int32_t>(k_longjmp - (k_driver + 0x30U)), true),  // 0x30: bl longjmp
        EncD(14U, 3U, 0U, 0x0BAD),                                              // 0x34: unreachable
        EncX(31U, 3U, 3U, 14U, 266U),  // 0x38: add r3,r3,r14
        EncD(32U, 0U, 1U, 52),         // 0x3C: lwz r0, 52(r1)
        EncD(14U, 1U, 1U, 48),         // 0x40: addi r1,r1,48
        EncMtlr(0U),                   // 0x44
        k_ppc_blr,                     // 0x48
    };
    WriteGuestWords(env.mem, k_driver, driver_code);

    // Run both Tier-1 JIT AND Tier-2 AOT!
    for (const bool use_aot : {false, true}) {
      AotLoader loader;
      std::atomic<std::uint32_t> phantom_resolve_calls{0U};
      env.backend.SetResolveCallback([&](std::uint32_t addr) -> void* {
        if (addr == k_setjmp_ret_pc) {
          phantom_resolve_calls.fetch_add(1U, std::memory_order_relaxed);
        }
        return nullptr;
      });
      if (!use_aot) {
        auto compile_t1 = [&](std::uint32_t start_pc, std::size_t words) {
          HIRBuilder b;
          PpcFrontendOptions fe_opts{};
          fe_opts.optimize = true;
          fe_opts.validate_hir = true;
          REQUIRE(PpcFrontend::TranslateFunction(env.mem, start_pc,
                                                 start_pc + static_cast<std::uint32_t>(words * 4U),
                                                 b, fe_opts)
                      .ok);
          REQUIRE(env.backend.CompileHIR(b.Module(), start_pc).ok);
        };
        compile_t1(k_setjmp, setjmp_code.size());
        compile_t1(k_longjmp, longjmp_code.size());
        compile_t1(k_driver, driver_code.size());
      } else {
        const std::array<AotBatchFunctionInput, 3> inputs = {{
            {k_setjmp, k_setjmp + static_cast<std::uint32_t>(setjmp_code.size() * 4U), {}},
            {k_longjmp, k_longjmp + static_cast<std::uint32_t>(longjmp_code.size() * 4U), {}},
            {k_driver, k_driver + static_cast<std::uint32_t>(driver_code.size() * 4U), {}},
        }};
        const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, inputs);
        std::vector<AotCompiledFunction> fns;
        for (const auto& r : batch.results) {
          REQUIRE(r.ok);
          fns.push_back(r.function);
        }
        REQUIRE(LoadArchiveFuncs(loader, env, std::move(fns)).ok);
      }

      // 1,000 intra-frame setjmp/longjmp cycles on a 512 KiB pthread -> 0 Darwin stack leak!
      struct LoopArgs {
        A64Backend* backend = nullptr;
        std::uint32_t entry = 0U;
        bool ok = true;
        std::uint64_t last_r3 = 0ULL;
        std::uint64_t last_r1 = 0ULL;
        std::uint32_t last_dyn = 1U;
      } args{.backend = &env.backend, .entry = k_driver};

      pthread_attr_t attr{};
      REQUIRE(pthread_attr_init(&attr) == 0);
      REQUIRE(pthread_attr_setstacksize(&attr, 512ULL * 1024ULL) == 0);
      pthread_t tid{};
      auto runner = +[](void* raw) -> void* {
        auto* a = static_cast<LoopArgs*>(raw);
        for (int iter = 0; iter < 1000; ++iter) {
          PPCContext ctx{};
          ctx.r[1] = k_stack_top;
          ctx.r[3] = k_jmp_buf;
          if (!a->backend->Execute(&ctx, a->entry)) {
            a->ok = false;
            break;
          }
          a->last_r3 = ctx.r[3];
          a->last_r1 = ctx.r[1];
          a->last_dyn = ctx.dynamic_blr_target_pc;
        }
        return nullptr;
      };
      REQUIRE(pthread_create(&tid, &attr, runner, &args) == 0);
      REQUIRE(pthread_join(tid, nullptr) == 0);
      pthread_attr_destroy(&attr);

      REQUIRE(args.ok);
      CHECK(args.last_r3 == (42ULL + 0x1111ULL));
      CHECK(args.last_r1 == k_stack_top);
      CHECK(args.last_dyn == 0U);
      // Mid-function return PC `k_setjmp_ret_pc` must NEVER be compiled as a phantom function!
      CHECK(phantom_resolve_calls.load(std::memory_order_relaxed) == 0U);
      CHECK(env.backend.code_cache().LookupCompiledEntry(k_setjmp_ret_pc) == nullptr);
      env.backend.SetResolveCallback({});
    }
  }

  SECTION("Recursive setjmp/longjmp skips inner frames via cur_sp == caller_sp guard") {
    constexpr std::uint32_t k_rec = 0x82090400U;
    // Rec(r3 = jmp_buf, r4 = depth):
    //   0x00: mflr r0; stw r0, 4(r1); stwu r1, -64(r1);
    //   0x0C: stw r14, 16(r1); stw r15, 20(r1); stw r16, 24(r1);
    //   0x18: mr r15, r3 (jmp_buf); mr r16, r4 (depth);
    //   0x20: cmpwi cr0, r16, 3; bne +0x20 (0x44: not top frame)
    //   0x28: li r14, 0x333;
    //   0x2C: mr r3, r15;
    //   0x30: bl setjmp
    //   0x34: cmpwi cr0, r3, 0; bne +0x34 (0x6C: unwound back to depth==3!)
    //   0x3C: addi r14, r14, 1  (0x334 in depth==3 before recursing!)
    //   0x40: b +0x04 (0x44)
    //   0x44: cmpwi cr0, r16, 0; bne +0x14 (0x5C: recurse)
    //   0x4C: mr r3, r15; li r4, 77;
    //   0x54: bl longjmp  (jumps from depth 0 -> depth 3, skipping depths 1 & 2!)
    //   0x58: li r3, 0xBAD (unreachable)
    //   0x5C: mr r3, r15; addi r4, r16, -1;
    //   0x64: bl Rec
    //   0x68: li r3, 0xBAD2 (unreachable for inner frames)
    //   0x6C: add r3, r3, r14 (77 + 0x333 = 0x380!)
    //   0x70: lwz r16, 24(r1); lwz r15, 20(r1); lwz r14, 16(r1);
    //   0x7C: lwz r0, 68(r1); addi r1, r1, 64; mtlr r0; blr
    const std::array<std::uint32_t, 35> rec_code = {
        EncMflr(0U),                                                         // 0x00
        EncD(36U, 0U, 1U, 4),                                                // 0x04
        EncD(37U, 1U, 1U, -64),                                              // 0x08
        EncD(36U, 14U, 1U, 16),                                              // 0x0C
        EncD(36U, 15U, 1U, 20),                                              // 0x10
        EncD(36U, 16U, 1U, 24),                                              // 0x14
        EncX(31U, 3U, 15U, 3U, 444U),                                        // 0x18: mr r15, r3
        EncX(31U, 4U, 16U, 4U, 444U),                                        // 0x1C: mr r16, r4
        EncD(11U, 0U, 16U, 3),                                               // 0x20: cmpwi r16, 3
        EncBc(4U, 2U, 0x20),                                                 // 0x24: bne -> 0x44
        EncD(14U, 14U, 0U, 0x333),                                           // 0x28: li r14, 0x333
        EncX(31U, 15U, 3U, 15U, 444U),                                       // 0x2C: mr r3, r15
        EncB(static_cast<std::int32_t>(k_setjmp - (k_rec + 0x30U)), true),   // 0x30: bl setjmp
        EncD(11U, 0U, 3U, 0),                                                // 0x34: cmpwi r3, 0
        EncBc(4U, 2U, 0x34),                                                 // 0x38: bne -> 0x6C
        EncD(14U, 14U, 14U, 1),                                              // 0x3C: r14++
        EncB(4, false),                                                      // 0x40: b -> 0x44
        EncD(11U, 0U, 16U, 0),                                               // 0x44: cmpwi r16, 0
        EncBc(4U, 2U, 0x14),                                                 // 0x48: bne -> 0x5C
        EncX(31U, 15U, 3U, 15U, 444U),                                       // 0x4C: mr r3, r15
        EncD(14U, 4U, 0U, 77),                                               // 0x50: li r4, 77
        EncB(static_cast<std::int32_t>(k_longjmp - (k_rec + 0x54U)), true),  // 0x54: bl longjmp
        EncD(14U, 3U, 0U, 0x0BAD),                                           // 0x58
        EncX(31U, 15U, 3U, 15U, 444U),                                       // 0x5C: mr r3, r15
        EncD(14U, 4U, 16U, -1),                                          // 0x60: addi r4, r16,-1
        EncB(static_cast<std::int32_t>(k_rec - (k_rec + 0x64U)), true),  // 0x64: bl Rec
        EncD(14U, 3U, 0U, 0x0BAD),                                       // 0x68
        EncX(31U, 3U, 3U, 14U, 266U),                                    // 0x6C: add r3,r3,r14
        EncD(32U, 16U, 1U, 24),                                          // 0x70
        EncD(32U, 15U, 1U, 20),                                          // 0x74
        EncD(32U, 14U, 1U, 16),                                          // 0x78
        EncD(32U, 0U, 1U, 68),                                           // 0x7C
        EncD(14U, 1U, 1U, 64),                                           // 0x80
        EncMtlr(0U),                                                     // 0x84
        k_ppc_blr,                                                       // 0x88
    };
    WriteGuestWords(env.mem, k_rec, rec_code);

    const std::array<AotBatchFunctionInput, 3> inputs = {{
        {k_setjmp, k_setjmp + static_cast<std::uint32_t>(setjmp_code.size() * 4U), {}},
        {k_longjmp, k_longjmp + static_cast<std::uint32_t>(longjmp_code.size() * 4U), {}},
        {k_rec, k_rec + static_cast<std::uint32_t>(rec_code.size() * 4U), {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, inputs);
    std::vector<AotCompiledFunction> fns;
    for (const auto& r : batch.results) {
      REQUIRE(r.ok);
      fns.push_back(r.function);
    }
    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, std::move(fns)).ok);

    PPCContext ctx{};
    ctx.r[1] = k_stack_top;
    ctx.r[3] = k_jmp_buf;
    ctx.r[4] = 3ULL;
    REQUIRE(env.backend.Execute(&ctx, k_rec));
    CHECK(ctx.r[3] == (77ULL + 0x333ULL));
    CHECK(ctx.r[1] == k_stack_top);
    CHECK(ctx.dynamic_blr_target_pc == 0U);
  }

  SECTION("Tier-2 .xlaot intra-frame setjmp/longjmp reloads promoted NV r14..r17 at P_setjmp+4") {
    constexpr std::uint32_t k_setjmp4 = 0x82090600U;
    constexpr std::uint32_t k_longjmp4 = 0x82090700U;
    constexpr std::uint32_t k_driver4 = 0x82090800U;

    // setjmp4: saves r1, LR, and all 4 NV regs r14..r17 into jmp_buf (r3); returns 0.
    const std::array<std::uint32_t, 10> setjmp4_code = {
        EncD(36U, 1U, 3U, 0),    // stw r1, 0(r3)
        EncMflr(0U),             // mflr r0
        EncD(36U, 0U, 3U, 4),    // stw r0, 4(r3)
        EncD(36U, 14U, 3U, 8),   // stw r14, 8(r3)
        EncD(36U, 15U, 3U, 12),  // stw r15, 12(r3)
        EncD(36U, 16U, 3U, 16),  // stw r16, 16(r3)
        EncD(36U, 17U, 3U, 20),  // stw r17, 20(r3)
        EncD(14U, 3U, 0U, 0),    // li r3, 0
        k_ppc_blr,
        k_ppc_nop,
    };
    // longjmp4: restores r14..r17, r1, LR from jmp_buf (r3), returns r3 = r4 via blr!
    const std::array<std::uint32_t, 10> longjmp4_code = {
        EncD(32U, 14U, 3U, 8),        // lwz r14, 8(r3)
        EncD(32U, 15U, 3U, 12),       // lwz r15, 12(r3)
        EncD(32U, 16U, 3U, 16),       // lwz r16, 16(r3)
        EncD(32U, 17U, 3U, 20),       // lwz r17, 20(r3)
        EncD(32U, 0U, 3U, 4),         // lwz r0, 4(r3)
        EncD(32U, 1U, 3U, 0),         // lwz r1, 0(r3)
        EncX(31U, 4U, 3U, 4U, 444U),  // mr r3, r4
        EncMtlr(0U),                  // mtlr r0
        k_ppc_blr,
        k_ppc_nop,
    };
    // driver4: heavily uses & mutates promoted NV r14..r17 across `bl setjmp4` & `bl longjmp4`,
    // then sums `r3 + r14 + r15 + r16 + r17` at `P_setjmp+4` so any stale host x24..x27 fails!
    const std::array<std::uint32_t, 30> driver4_code = {
        EncMflr(0U),                                                             // 0x00
        EncD(36U, 0U, 1U, 4),                                                    // 0x04
        EncD(37U, 1U, 1U, -64),                                                  // 0x08
        EncX(31U, 3U, 18U, 3U, 444U),                                            // 0x0C: mr r18, r3
        EncD(14U, 14U, 0U, 0x100),                                               // 0x10
        EncD(14U, 15U, 0U, 0x200),                                               // 0x14
        EncD(14U, 16U, 0U, 0x300),                                               // 0x18
        EncD(14U, 17U, 0U, 0x400),                                               // 0x1C
        EncX(31U, 18U, 3U, 18U, 444U),                                           // 0x20: mr r3, r18
        EncB(static_cast<std::int32_t>(k_setjmp4 - (k_driver4 + 0x24U)), true),  // 0x24: bl setjmp4
        EncD(11U, 0U, 3U, 0),           // 0x28: cmpwi r3, 0
        EncBc(4U, 2U, 0x24),            // 0x2C: bne -> 0x50
        EncD(14U, 14U, 14U, 0x11),      // 0x30: mutate r14
        EncD(14U, 15U, 15U, 0x22),      // 0x34: mutate r15
        EncD(14U, 16U, 16U, 0x33),      // 0x38: mutate r16
        EncD(14U, 17U, 17U, 0x44),      // 0x3C: mutate r17
        EncX(31U, 18U, 3U, 18U, 444U),  // 0x40: mr r3, r18
        EncD(14U, 4U, 0U, 99),          // 0x44: li r4, 99
        EncB(static_cast<std::int32_t>(k_longjmp4 - (k_driver4 + 0x48U)),
             true),                    // 0x48: bl longjmp4
        EncD(14U, 3U, 0U, 0x0BAD),     // 0x4C: unreachable
        EncX(31U, 3U, 3U, 14U, 266U),  // 0x50: r3 += r14
        EncX(31U, 3U, 3U, 15U, 266U),  // 0x54: r3 += r15
        EncX(31U, 3U, 3U, 16U, 266U),  // 0x58: r3 += r16
        EncX(31U, 3U, 3U, 17U, 266U),  // 0x5C: r3 += r17
        EncD(32U, 0U, 1U, 68),         // 0x60
        EncD(14U, 1U, 1U, 64),         // 0x64
        EncMtlr(0U),                   // 0x68
        k_ppc_blr,                     // 0x6C
        k_ppc_nop,                     // 0x70
        k_ppc_nop,                     // 0x74
    };
    WriteGuestWords(env.mem, k_setjmp4, setjmp4_code);
    WriteGuestWords(env.mem, k_longjmp4, longjmp4_code);
    WriteGuestWords(env.mem, k_driver4, driver4_code);

    const std::array<AotBatchFunctionInput, 3> inputs = {{
        {k_setjmp4, k_setjmp4 + static_cast<std::uint32_t>(setjmp4_code.size() * 4U), {}},
        {k_longjmp4, k_longjmp4 + static_cast<std::uint32_t>(longjmp4_code.size() * 4U), {}},
        {k_driver4, k_driver4 + static_cast<std::uint32_t>(driver4_code.size() * 4U), {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, inputs);
    std::vector<AotCompiledFunction> fns;
    for (const auto& r : batch.results) {
      REQUIRE(r.ok);
      fns.push_back(r.function);
    }
    // Verify Tier-2 actually promoted GPRs in `driver4`!
    CHECK(batch.results[2].optimize_stats.promoted_gpr_slots >= 4U);

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, std::move(fns)).ok);

    PPCContext ctx{};
    ctx.r[1] = k_stack_top;
    ctx.r[3] = k_jmp_buf;
    REQUIRE(env.backend.Execute(&ctx, k_driver4));
    CHECK(ctx.r[14] == 0x100ULL);
    CHECK(ctx.r[15] == 0x200ULL);
    CHECK(ctx.r[16] == 0x300ULL);
    CHECK(ctx.r[17] == 0x400ULL);
    CHECK(ctx.r[3] == (99ULL + 0x100ULL + 0x200ULL + 0x300ULL + 0x400ULL));
    CHECK(ctx.r[1] == k_stack_top);
    CHECK(ctx.dynamic_blr_target_pc == 0U);
  }
}

TEST_CASE("S6-CPU-05: Non-leaf AotContextSummary, cold unwind flush, indexed store & SMC eviction",
          "[cpu][aot][sprint7]") {
  Sprint5AotEnv env;
  AotCompiler compiler(env.backend.features(), MakeOpts(env.backend));

  SECTION("Non-leaf function summary elides grandparent cross-call flushes/reloads") {
    constexpr std::uint32_t k_leaf = 0x820A0000U;
    constexpr std::uint32_t k_mid = 0x820A0100U;
    constexpr std::uint32_t k_grand = 0x820A0200U;

    // leaf: r3 = r3 + 5; blr
    const std::array<std::uint32_t, 2> leaf_code = {
        EncD(14U, 3U, 3U, 5),
        k_ppc_blr,
    };
    // non-leaf mid: saves LR & r14 on stack, calls leaf, adds r14, restores r14 & LR, blr!
    const std::array<std::uint32_t, 12> mid_code = {
        EncMflr(0U),
        EncDs(62U, 0U, 1U, 16, 0U),
        EncD(14U, 1U, 1U, -64),
        EncDs(62U, 14U, 1U, 48, 0U),
        EncD(14U, 14U, 0U, 100),
        EncB(static_cast<std::int32_t>(k_leaf - (k_mid + 0x14U)), true),
        EncX(31U, 3U, 3U, 14U, 266U),
        EncDs(58U, 14U, 1U, 48, 0U),
        EncD(14U, 1U, 1U, 64),
        EncDs(58U, 0U, 1U, 16, 0U),
        EncMtlr(0U),
        k_ppc_blr,
    };
    // grandparent: promotes r4, r14 across two `bl mid` calls!
    const std::array<std::uint32_t, 15> grand_code = {
        EncMflr(0U),
        EncDs(62U, 0U, 1U, 16, 0U),
        EncD(14U, 1U, 1U, -64),
        EncD(14U, 4U, 4U, 1),
        EncD(14U, 14U, 14U, 2),
        EncB(static_cast<std::int32_t>(k_mid - (k_grand + 0x14U)), true),
        EncD(14U, 4U, 4U, 3),
        EncB(static_cast<std::int32_t>(k_mid - (k_grand + 0x1CU)), true),
        EncX(31U, 6U, 4U, 14U, 266U),
        EncX(31U, 6U, 6U, 3U, 266U),
        EncD(14U, 1U, 1U, 64),
        EncDs(58U, 0U, 1U, 16, 0U),
        EncMtlr(0U),
        k_ppc_blr,
        k_ppc_nop,
    };
    WriteGuestWords(env.mem, k_leaf, leaf_code);
    WriteGuestWords(env.mem, k_mid, mid_code);
    WriteGuestWords(env.mem, k_grand, grand_code);

    const std::array<AotBatchFunctionInput, 3> inputs = {{
        {k_leaf, k_leaf + 8U, {}},
        {k_mid, k_mid + static_cast<std::uint32_t>(mid_code.size() * 4U), {}},
        {k_grand, k_grand + static_cast<std::uint32_t>(grand_code.size() * 4U), {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, inputs);
    for (const auto& r : batch.results) {
      REQUIRE(r.ok);
    }

    // Non-leaf `mid` MUST now have a clean summary (`!reads_all && !clobbers_all &&
    // !may_dynamic_blr`) with r14 preserved and r4 untouched!
    const auto mid_it = batch.summaries.find(k_mid);
    REQUIRE(mid_it != batch.summaries.end());
    CHECK_FALSE(mid_it->second.reads_all);
    CHECK_FALSE(mid_it->second.clobbers_all);
    CHECK_FALSE(mid_it->second.may_dynamic_blr);
    CHECK(((mid_it->second.gpr_write_mask >> 14U) & 1U) == 0U);
    CHECK(((mid_it->second.gpr_write_mask >> 4U) & 1U) == 0U);

    // Grandparent must elide cross-call flushes/reloads across non-leaf `mid` AND record `k_mid`
    // in `summary_callees`!
    const AotCompileResult& grand_res = batch.results[2];
    CHECK(grand_res.optimize_stats.cross_call_flushes_elided > 0U);
    CHECK(grand_res.optimize_stats.cross_call_reloads_elided > 0U);
    CHECK(std::ranges::find(grand_res.function.summary_callees, k_mid) !=
          grand_res.function.summary_callees.end());

    // Verify `.xlaot` archive serialize/deserialize round-trip preserves `summary_callees` AND
    // `AotCacheManager::InvalidateGuestRange(k_leaf)` transitively evicts `k_leaf`, `k_mid`, AND
    // `k_grand` from `staged_functions_`!
    const std::array<std::uint8_t, 32> fake_sha{};
    const std::uint64_t cpu_mask = ComputeCpuFeatureMask(env.backend.features());
    AotArchive archive{};
    archive.xex_sha256 = fake_sha;
    archive.cpu_feature_mask = cpu_mask;
    archive.functions = {batch.results[0].function, batch.results[1].function, grand_res.function};
    std::vector<std::uint8_t> bytes;
    REQUIRE(SerializeArchive(archive, bytes) == AotFormatStatus::kOk);
    AotArchive roundtrip{};
    REQUIRE(DeserializeArchive(bytes, fake_sha, cpu_mask, roundtrip) == AotFormatStatus::kOk);
    REQUIRE(roundtrip.functions.size() == 3U);
    CHECK(roundtrip.functions[2].summary_callees == grand_res.function.summary_callees);

    const std::filesystem::path tmp_dir =
        std::filesystem::temp_directory_path() / "xello_s7_summary_evict_test";
    std::filesystem::remove_all(tmp_dir);
    AotCacheConfig cache_cfg{};
    cache_cfg.cache_dir = tmp_dir;
    cache_cfg.enable_background_worker = false;
    cache_cfg.auto_save_on_shutdown = false;
    AotCacheManager mgr;
    REQUIRE(mgr.Initialize(&env.backend, cache_cfg));
    for (const auto& fn : roundtrip.functions) {
      mgr.StageCompiledFunction(fn);
    }
    (void)mgr.TryLoadWarmCache(fake_sha);
    // Invalidate `k_leaf` -> transitively evicts `k_mid` (calls k_leaf) AND `k_grand` (calls
    // k_mid)!
    const std::size_t evicted = mgr.InvalidateGuestRange(k_leaf, 4U);
    CHECK(evicted >= 3U);
    // Flushing to disk now must write 0 functions (all 3 were evicted!).
    REQUIRE(mgr.FlushCacheToDisk() == AotFormatStatus::kOk);
    AotArchive after_evict{};
    REQUIRE(ReadArchiveFromFile(mgr.active_cache_path(), fake_sha, cpu_mask, after_evict) ==
            AotFormatStatus::kOk);
    CHECK(after_evict.functions.empty());
    mgr.Shutdown();
    std::filesystem::remove_all(tmp_dir);
  }

  SECTION("check_nv_slot_preserved rejects indexed/escaped stack stores") {
    constexpr std::uint32_t k_aliasing_callee = 0x820A0400U;
    // Callee saves r14 at 48(r1), then executes `std r3, 0(r4)` (unknown pointer `r4` which at
    // runtime equals `r1 + 48` — clobbering the saved r14 slot!), then restores r14 from 48(r1)!
    const std::array<std::uint32_t, 7> aliasing_code = {
        EncD(14U, 1U, 1U, -64),       // addi r1, r1, -64
        EncDs(62U, 14U, 1U, 48, 0U),  // std r14, 48(r1)
        EncD(14U, 14U, 0U, 999),      // li r14, 999
        EncDs(62U, 3U, 4U, 0, 0U),    // std r3, 0(r4)   <-- UNKNOWN POINTER STORE!
        EncDs(58U, 14U, 1U, 48, 0U),  // ld r14, 48(r1)  <-- reads clobbered r3, NOT caller's r14!
        EncD(14U, 1U, 1U, 64),        // addi r1, r1, 64
        k_ppc_blr,
    };
    WriteGuestWords(env.mem, k_aliasing_callee, aliasing_code);

    const std::array<AotBatchFunctionInput, 1> inputs = {{
        {k_aliasing_callee,
         k_aliasing_callee + static_cast<std::uint32_t>(aliasing_code.size() * 4U),
         {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, inputs);
    REQUIRE(batch.results[0].ok);
    const auto it = batch.summaries.find(k_aliasing_callee);
    REQUIRE(it != batch.summaries.end());
    // MUST NOT strip r14 from gpr_write_mask because `std r3, 0(r4)` could alias `48(r1)`!
    CHECK(((it->second.gpr_write_mask >> 14U) & 1U) == 1U);
  }

  SECTION("Cold unwind b.Return() flushes modified promoted registers back to PPCContext") {
    constexpr std::uint32_t k_unwinder = 0x820A0600U;
    constexpr std::uint32_t k_exit_target = 0x820A0680U;
    constexpr std::uint32_t k_caller = 0x820A0700U;

    // exit_target: returns cleanly leaving r20 untouched.
    const std::array<std::uint32_t, 2> exit_code = {
        EncD(14U, 3U, 0U, 0x55),
        k_ppc_blr,
    };
    // unwinder: redirects LR -> exit_target and executes blr (forces Caller down cold unwind!).
    const std::array<std::uint32_t, 4> unwinder_code = {
        EncD(15U, 12U, 0U, -0x7DF6),  // lis r12, 0x820A
        EncD(24U, 12U, 12U, 0x0680),  // ori r12, r12, 0x0680 (k_exit_target)
        EncMtlr(12U),
        k_ppc_blr,
    };
    // caller: promotes r20 (score >= 2), mutates r20 = 0x1234 BEFORE calling unwinder!
    const std::array<std::uint32_t, 12> caller_code = {
        EncMflr(0U),
        EncDs(62U, 0U, 1U, 16, 0U),
        EncD(14U, 1U, 1U, -64),
        EncD(14U, 20U, 20U, 10),
        EncD(14U, 20U, 20U, 20),
        EncB(static_cast<std::int32_t>(k_unwinder - (k_caller + 0x14U)), true),
        EncD(14U, 20U, 20U, 999),  // unreachable on unwind
        EncD(14U, 1U, 1U, 64),
        EncDs(58U, 0U, 1U, 16, 0U),
        EncMtlr(0U),
        k_ppc_blr,
        k_ppc_nop,
    };
    WriteGuestWords(env.mem, k_exit_target, exit_code);
    WriteGuestWords(env.mem, k_unwinder, unwinder_code);
    WriteGuestWords(env.mem, k_caller, caller_code);

    const std::array<AotBatchFunctionInput, 3> inputs = {{
        {k_exit_target, k_exit_target + 8U, {}},
        {k_unwinder, k_unwinder + 16U, {}},
        {k_caller, k_caller + static_cast<std::uint32_t>(caller_code.size() * 4U), {}},
    }};
    const AotBatchCompileResult batch = compiler.CompileGuestFunctionBatch(env.mem, inputs);
    std::vector<AotCompiledFunction> fns;
    for (const auto& r : batch.results) {
      REQUIRE(r.ok);
      fns.push_back(r.function);
    }
    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, std::move(fns)).ok);

    PPCContext ctx{};
    ctx.r[1] = 0x70040000ULL;
    ctx.r[20] = 100ULL;
    REQUIRE(env.backend.Execute(&ctx, k_caller));
    CHECK(ctx.r[3] == 0x55ULL);
    // Modified promoted r20 (100 + 10 + 20 = 130) MUST have been flushed on the cold unwind path!
    CHECK(ctx.r[20] == 130ULL);
  }
}

TEST_CASE(
    "S6-CPU-06 & S6-CPU-03: Tier-2 fastmem elision, inline mftb, 2101010/kBit128, & LSE fault",
    "[cpu][aot][sprint7]") {
  Sprint5AotEnv env(/*install_handler=*/true);
  AotCompileOptions fastmem_opts = MakeOpts(env.backend);
  fastmem_opts.fastmem_mmio_enabled = true;
  AotCompiler compiler(env.backend.features(), fastmem_opts);

  SECTION("CPU-OPT-6 Tier-2 fastmem elides 0x7F checks/far stubs and routes MMIO via trampoline") {
    constexpr std::uint32_t k_fn = 0x820B0000U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 32U);
    HIRValue* ea = b.LoadContext(GprOff(3U), TypeName::kInt32);
    HIRValue* v = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
    b.Store(b.Add(ea, b.LoadConstantUint32(4U)), b.Add(v, b.LoadConstantUint32(1U)),
            MemFlags::kBigEndian);
    b.StoreContext(GprOff(4U), b.ZeroExtend(v, TypeName::kInt64));
    b.Return();

    const AotCompileResult fast_res = compiler.CompileHIR(b.Module(), k_fn, 32U);
    REQUIRE(fast_res.ok);
    CHECK(fast_res.optimize_stats.far_stubs_emitted == 0U);
    CHECK(fast_res.function.relocations.empty());

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {fast_res.function}).ok);

    std::uint32_t reg0 = 0x22334455U;
    std::uint32_t reg1 = 0U;
    REQUIRE(env.mem.mmio_registry().RegisterRange(
        0x7FC85000U, 0x1000U,
        [&](std::uint32_t addr) -> std::uint32_t { return (addr == 0x7FC85000U) ? reg0 : reg1; },
        [&](std::uint32_t addr, std::uint32_t val) {
          if (addr == 0x7FC85004U) {
            reg1 = val;
          }
        }));
    PPCContext ctx{};
    ctx.r[3] = 0x7FC85000ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    CHECK(ctx.r[4] == 0x22334455ULL);
    CHECK(reg1 == 0x22334456ULL);
    env.mem.mmio_registry().UnregisterRange(0x7FC85000U);
  }

  SECTION("Tier-2 inline CNTVCT_EL0 mftb checks CNTFRQ_EL0 dynamically & handles pause/scale") {
    struct ClockGuard {
      ~ClockGuard() {
        xello::base::SetGuestClockPaused(false);
        xello::base::SetGuestClockScale(1.0);
      }
    } guard;

    constexpr std::uint32_t k_clk = 0x820B0200U;
    HIRBuilder b;
    b.SetGuestRange(k_clk, k_clk + 32U);
    HIRValue* t0 = b.LoadClock();
    HIRValue* t1 = b.LoadClock();
    b.StoreContext(GprOff(3U), t0);
    b.StoreContext(GprOff(4U), t1);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_clk, 32U);
    REQUIRE(res.ok);
    bool has_cntfrq = false;
    bool has_cntvct = false;
    for (const std::uint32_t w : res.function.code_words) {
      if ((w & 0xFFFFFFE0U) == 0xD53BE000U) {
        has_cntfrq = true;
      }
      if ((w & 0xFFFFFFE0U) == 0xD53BE040U) {
        has_cntvct = true;
      }
    }
    CHECK(has_cntfrq);
    CHECK(has_cntvct);

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}).ok);

    PPCContext ctx{};
    REQUIRE(env.backend.Execute(&ctx, k_clk));
    CHECK(ctx.r[3] > 0ULL);
    CHECK(ctx.r[4] >= ctx.r[3]);

    // Paused clock MUST fall back cleanly to cold stub and freeze ticks!
    xello::base::SetGuestClockPaused(true);
    PPCContext paused_a{};
    PPCContext paused_b{};
    REQUIRE(env.backend.Execute(&paused_a, k_clk));
    REQUIRE(env.backend.Execute(&paused_b, k_clk));
    CHECK(paused_a.r[3] == paused_a.r[4]);
    CHECK(paused_a.r[3] == paused_b.r[3]);
  }

  SECTION("Tier-2 inline 2101010 pack/unpack & kBit128 shifts emit 0 helper relocations") {
    constexpr std::uint32_t k_vec = 0x820B0400U;
    HIRBuilder b;
    b.SetGuestRange(k_vec, k_vec + 64U);
    HIRValue* v1 = b.LoadContext(VrOff(1U), TypeName::kVec128);
    HIRValue* v2 = b.LoadContext(VrOff(2U), TypeName::kVec128);
    HIRValue* v3 = b.LoadContext(VrOff(3U), TypeName::kVec128);
    HIRValue* sh = b.LoadContext(GprOff(3U), TypeName::kInt32);
    HIRValue* pk_u = b.VecPack(v1, v2, PackType::kUint2101010);
    HIRValue* pk_s = b.VecPack(v3, v2, PackType::kSint2101010);
    HIRValue* up_u = b.VecUnpack(pk_u, PackType::kUint2101010);
    HIRValue* up_s = b.VecUnpack(pk_s, PackType::kSint2101010);
    HIRValue* sl128 = b.VecShiftLeft(v2, sh, VecLaneType::kUint8, VecShiftMode::kBit128);
    HIRValue* sr128 = b.VecShiftRight(sl128, sh, VecLaneType::kUint8, VecShiftMode::kBit128);
    b.StoreContext(VrOff(4U), pk_u);
    b.StoreContext(VrOff(5U), pk_s);
    b.StoreContext(VrOff(6U), up_u);
    b.StoreContext(VrOff(7U), up_s);
    b.StoreContext(VrOff(8U), sl128);
    b.StoreContext(VrOff(9U), sr128);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_vec, 64U);
    REQUIRE(res.ok);
    // ZERO helper relocations (fully inlined in NEON/GPRs!).
    CHECK(res.function.relocations.empty());

    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}).ok);

    PPCContext ctx{};
    // Unsigned 2_10_10_10: X=0x155, Y=0x2AA, Z=0x3FF, W=3 (all 3.0f-biased!)
    ctx.v[1] = PpcVecU32(0x40400155U, 0x404002AAU, 0x404003FFU, 0x40400003U);
    ctx.v[2] = PpcVecU32(0x11223344U, 0x55667788U, 0x99AABBCCU, 0x00000000U);
    // Signed 2_10_10_10: X=-1 (0x403FFFFF), Y=+511 (0x404001FF), Z=-512 (0x403FFE00), W=2
    ctx.v[3] = PpcVecU32(0x403FFFFFU, 0x404001FFU, 0x403FFE00U, 0x40400002U);
    ctx.r[3] = 5ULL;
    REQUIRE(env.backend.Execute(&ctx, k_vec));

    const std::uint32_t exp_u = (3U << 30U) | (0x3FFU << 20U) | (0x2AAU << 10U) | 0x155U;
    const std::uint32_t exp_s = (2U << 30U) | (0x200U << 20U) | (0x1FFU << 10U) | 0x3FFU;
    CHECK(ctx.v[4].u32[3] == exp_u);
    CHECK(ctx.v[5].u32[3] == exp_s);
    // Unpacked unsigned uses 1.0f bias (0x3F800000) across all 4 lanes!
    CHECK(VecU32Equals(ctx.v[6], 0x3F800155U, 0x3F8002AAU, 0x3F8003FFU, 0x3F800003U));
    // Unpacked signed uses 3.0f bias (0x40400000) on XYZ and 1.0f bias (0x3F800000) on W!
    CHECK(VecU32Equals(ctx.v[7], 0x403FFFFFU, 0x404001FFU, 0x403FFE00U, 0x3F800002U));
    // kBit128 left shift by 5 then logical right shift by 5 preserves low 123 bits!
    CHECK(ctx.v[9].u32[0] == ctx.v[2].u32[0]);
    CHECK(ctx.v[9].u32[1] == ctx.v[2].u32[1]);
    CHECK(ctx.v[9].u32[2] == ctx.v[2].u32[2]);
    CHECK(ctx.v[9].u32[3] == 0U);
  }

  SECTION("S6-CPU-03: Tier-2 BE kAtomicAdd fault leaves lse_in_flight == 0 (no deadlock)") {
    constexpr std::uint32_t k_atom = 0x820B0600U;
    HIRBuilder b;
    b.SetGuestRange(k_atom, k_atom + 32U);
    HIRValue* ea = b.LoadContext(GprOff(3U), TypeName::kInt32);
    HIRValue* delta = b.LoadContext(GprOff(4U), TypeName::kInt32);
    HIRValue* old_v = b.AtomicAdd(ea, delta, MemFlags::kBigEndian);
    b.StoreContext(GprOff(5U), b.ZeroExtend(old_v, TypeName::kInt64));
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_atom, 32U);
    REQUIRE(res.ok);
    AotLoader loader;
    REQUIRE(LoadArchiveFuncs(loader, env, {res.function}).ok);

    constexpr std::uint32_t k_unmapped = 0x00040000U;
    PPCContext ctx{};
    ctx.r[3] = k_unmapped;
    ctx.r[4] = 1ULL;
    GuestFaultRecord fault{};
    CHECK_FALSE(env.backend.ExecuteGuarded(&ctx, k_atom, &fault));
    CHECK(fault.handled);
    const auto& granule = env.backend.reservation_table().GranuleFor(k_unmapped);
    CHECK(granule.lse_in_flight.load(std::memory_order_acquire) == 0U);
  }
}
