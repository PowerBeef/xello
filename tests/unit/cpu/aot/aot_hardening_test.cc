// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/memory/memory.h"

#include <CommonCrypto/CommonDigest.h>
#include <algorithm>
#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <limits>
#include <span>
#include <string>
#include <unistd.h>
#include <vector>
#include <zstd.h>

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

struct HardeningEnv {
  Memory mem;
  A64Backend backend;

  HardeningEnv() {
    REQUIRE(mem.Initialize());
    REQUIRE(mem.AllocateAt(0x82000000U, 0x00400000U, PageAccess::kExecuteReadWrite));
    REQUIRE(mem.AllocateAt(0x70000000U, 0x00040000U, PageAccess::kReadWrite));
    A64BackendConfig cfg{};
    cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
    cfg.install_exception_handler = false;
    REQUIRE(backend.Initialize(&mem, cfg));
  }
};

std::array<std::uint8_t, 32> MakeSha(std::uint8_t seed) {
  std::array<std::uint8_t, 32> buf{};
  for (std::size_t i = 0U; i < buf.size(); ++i) {
    buf[i] = static_cast<std::uint8_t>((seed + i * 29U) & 0xFFU);
  }
  return ComputeSha256(buf);
}

AotCompileOptions DefaultTestOpts(const A64Backend& backend) {
  AotCompileOptions opts{};
  opts.guest_code_base = backend.code_cache().guest_code_base();
  opts.guest_code_size = backend.code_cache().guest_code_size();
  return opts;
}

AotLoadResult LoadSingleFunction(AotLoader& loader, HardeningEnv& env,
                                 const AotCompiledFunction& fn,
                                 const AotRuntimeSymbols* custom_syms = nullptr) {
  AotArchive arch{};
  arch.xex_sha256 = MakeSha(0x11U);
  arch.cpu_feature_mask = ComputeCpuFeatureMask(env.backend.features());
  arch.functions.push_back(fn);
  const AotRuntimeSymbols syms =
      custom_syms != nullptr ? *custom_syms : AotRuntimeSymbols::FromBackend(env.backend);
  return loader.LoadArchive(arch, syms, env.backend.code_cache(), &env.mem.shadow_page_table(),
                            &env.backend.symbol_table());
}

void AppendU32Le(std::vector<std::uint8_t>& out, std::uint32_t v) {
  out.push_back(static_cast<std::uint8_t>(v & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
  out.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
}

void AppendU64Le(std::vector<std::uint8_t>& out, std::uint64_t v) {
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    out.push_back(static_cast<std::uint8_t>((v >> (i * 8U)) & 0xFFU));
  }
}

}  // namespace

// ============================================================================
// C-1: Tier-2 Tail-Call Return Values (r3, f1, v2) Must Not Be Clobbered
// ============================================================================

TEST_CASE("AOT C-1: tail-call return values in r3/f1/v2 remain intact with promoted regs",
          "[aot][hardening]") {
  HardeningEnv env;
  const A64CpuFeatures features = env.backend.features();
  AotCompiler compiler(features, DefaultTestOpts(env.backend));

  constexpr std::uint32_t k_caller_direct = 0x82010000U;
  constexpr std::uint32_t k_caller_indirect = 0x82010100U;
  constexpr std::uint32_t k_caller_extern = 0x82010200U;
  constexpr std::uint32_t k_callee = 0x82010300U;

  // Callee overwrites r3, f1, v2 with distinct sentinel return values and returns.
  HIRBuilder callee_b;
  callee_b.SetGuestRange(k_callee, k_callee + 32U);
  callee_b.StoreContext(GprOff(3U), callee_b.LoadConstantUint64(0xCAFEBABE12345678ULL));
  callee_b.StoreContext(FprOff(1U), callee_b.LoadConstantFloat64(42.625));
  callee_b.StoreContext(VrOff(2U), callee_b.LoadConstantVec128(HirVec128::FromU32(
                                       0x11112222U, 0x33334444U, 0x55556666U, 0x77778888U)));
  callee_b.Return();
  const AotCompileResult callee_res = compiler.CompileHIR(callee_b.Module(), k_callee, 32U);
  REQUIRE(callee_res.ok);

  // Build caller that touches r3/f1/v2 enough to guarantee register promotion (score >= 2),
  // mutates them before the tail call, then executes a tail call. If EmitEpilogue re-flushed
  // stale promoted regs after the callee returned, r3/f1/v2 would be overwritten with caller's
  // pre-call values!
  auto build_tail_caller = [&](std::uint32_t pc, int mode) -> AotCompiledFunction {
    HIRBuilder b;
    b.SetGuestRange(pc, pc + 64U);

    // Multiple reads/writes guarantee r3, f1, v2 are promoted with ever_written == true.
    HIRValue* r3_a = b.LoadContext(GprOff(3U), TypeName::kInt64);
    HIRValue* r3_b = b.Add(r3_a, b.LoadConstantUint64(1ULL));
    b.StoreContext(GprOff(3U), r3_b);
    HIRValue* r3_c = b.LoadContext(GprOff(3U), TypeName::kInt64);
    b.StoreContext(GprOff(3U), b.Add(r3_c, b.LoadConstantUint64(2ULL)));

    HIRValue* f1_a = b.LoadContext(FprOff(1U), TypeName::kFloat64);
    b.StoreContext(FprOff(1U), b.FpAdd(f1_a, b.LoadConstantFloat64(1.0)));
    HIRValue* f1_b = b.LoadContext(FprOff(1U), TypeName::kFloat64);
    b.StoreContext(FprOff(1U), b.FpAdd(f1_b, b.LoadConstantFloat64(2.0)));

    HIRValue* v2_a = b.LoadContext(VrOff(2U), TypeName::kVec128);
    HIRValue* ones = b.LoadConstantVec128(HirVec128::FromU32(1U, 1U, 1U, 1U));
    b.StoreContext(VrOff(2U), b.VecAdd(v2_a, ones, VecLaneType::kUint32, ArithFlags::kNone));
    HIRValue* v2_b = b.LoadContext(VrOff(2U), TypeName::kVec128);
    b.StoreContext(VrOff(2U), b.VecAdd(v2_b, ones, VecLaneType::kUint32, ArithFlags::kNone));

    if (mode == 0) {
      b.Call(k_callee, CallFlags::kTail | CallFlags::kNoReturn);
    } else if (mode == 1) {
      HIRValue* tgt = b.LoadContext(GprOff(12U), TypeName::kInt32);
      b.CallIndirect(tgt, CallFlags::kTail | CallFlags::kNoReturn);
    } else {
      b.CallExtern(0x777ULL, CallFlags::kTail | CallFlags::kNoReturn);
    }

    const AotCompileResult res = compiler.CompileHIR(b.Module(), pc, 64U);
    REQUIRE(res.ok);
    REQUIRE(res.optimize_stats.promoted_gpr_slots >= 1U);
    REQUIRE(res.optimize_stats.promoted_vec_slots >= 2U);
    return res.function;
  };

  AotArchive arch{};
  arch.xex_sha256 = MakeSha(0xC1U);
  arch.cpu_feature_mask = ComputeCpuFeatureMask(features);
  arch.functions.push_back(callee_res.function);
  arch.functions.push_back(build_tail_caller(k_caller_direct, 0));
  arch.functions.push_back(build_tail_caller(k_caller_indirect, 1));
  arch.functions.push_back(build_tail_caller(k_caller_extern, 2));

  env.backend.SetExternCallHandler([](PPCContext* ctx, std::uint64_t sym_id) {
    REQUIRE(sym_id == 0x777ULL);
    // Verify caller flushed its modified promoted values before the extern tail call.
    REQUIRE(ctx->r[3] == 13ULL);
    REQUIRE(ctx->f[1] == 13.0);
    ctx->r[3] = 0xDEAD0000BEEF1234ULL;
    ctx->f[1] = 99.125;
    ctx->v[2] = PpcVecU32(0xAAU, 0xBBU, 0xCCU, 0xDDU);
  });

  AotLoader loader;
  const AotLoadResult loaded =
      loader.LoadArchive(arch, AotRuntimeSymbols::FromBackend(env.backend),
                         env.backend.code_cache(), &env.mem.shadow_page_table());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.audit_report.IsClean());

  // 1. Direct tail call (relocated B).
  {
    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.f[1] = 10.0;
    ctx.v[2] = PpcVecU32(10U, 20U, 30U, 40U);
    REQUIRE(env.backend.Execute(&ctx, k_caller_direct));
    REQUIRE(ctx.r[3] == 0xCAFEBABE12345678ULL);
    REQUIRE(ctx.f[1] == 42.625);
    REQUIRE(VecU32Equals(ctx.v[2], 0x11112222U, 0x33334444U, 0x55556666U, 0x77778888U));
  }

  // 2. Indirect tail call (BR x17).
  {
    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.r[12] = k_callee;
    ctx.f[1] = 10.0;
    ctx.v[2] = PpcVecU32(10U, 20U, 30U, 40U);
    REQUIRE(env.backend.Execute(&ctx, k_caller_indirect));
    REQUIRE(ctx.r[3] == 0xCAFEBABE12345678ULL);
    REQUIRE(ctx.f[1] == 42.625);
    REQUIRE(VecU32Equals(ctx.v[2], 0x11112222U, 0x33334444U, 0x55556666U, 0x77778888U));
  }

  // 3. Extern tail call (BR x17 to GuestToHostThunk).
  {
    PPCContext ctx{};
    ctx.r[3] = 10ULL;
    ctx.f[1] = 10.0;
    ctx.v[2] = PpcVecU32(10U, 20U, 30U, 40U);
    REQUIRE(env.backend.Execute(&ctx, k_caller_extern));
    REQUIRE(ctx.r[3] == 0xDEAD0000BEEF1234ULL);
    REQUIRE(ctx.f[1] == 99.125);
    REQUIRE(VecU32Equals(ctx.v[2], 0xAAU, 0xBBU, 0xCCU, 0xDDU));
  }
}

// ============================================================================
// C-2: 10,000-Iteration Tail-Call Loop Must Not Overflow the Host Stack
// ============================================================================

TEST_CASE("AOT C-2: 10,000-iteration direct and indirect tail-call loops never overflow stack",
          "[aot][hardening]") {
  HardeningEnv env;
  const A64CpuFeatures features = env.backend.features();
  AotCompiler compiler(features, DefaultTestOpts(env.backend));

  constexpr std::uint32_t k_fn_a = 0x82020000U;
  constexpr std::uint32_t k_fn_b = 0x82020100U;
  constexpr std::uint32_t k_fn_ind = 0x82020200U;

  // fn_a: if (r3 == 0) return; r3 -= 1; r4 += 1; tail-call fn_b (direct B)
  HIRBuilder ba;
  ba.SetGuestRange(k_fn_a, k_fn_a + 64U);
  {
    HIRLabel* done = ba.NewLabel("done");
    HIRLabel* step = ba.NewLabel("step");
    HIRValue* cnt = ba.LoadContext(GprOff(3U), TypeName::kInt64);
    ba.BranchTrue(ba.CompareEq(cnt, ba.LoadConstantUint64(0ULL)), done);
    ba.Branch(step);

    ba.MarkLabel(done);
    ba.Return();

    ba.MarkLabel(step);
    ba.StoreContext(GprOff(3U), ba.Sub(cnt, ba.LoadConstantUint64(1ULL)));
    HIRValue* acc = ba.LoadContext(GprOff(4U), TypeName::kInt64);
    ba.StoreContext(GprOff(4U), ba.Add(acc, ba.LoadConstantUint64(1ULL)));
    ba.Call(k_fn_b, CallFlags::kTail | CallFlags::kNoReturn);
  }

  // fn_b: r4 += 2; tail-call fn_a (direct B)
  HIRBuilder bb;
  bb.SetGuestRange(k_fn_b, k_fn_b + 64U);
  {
    HIRValue* acc = bb.LoadContext(GprOff(4U), TypeName::kInt64);
    bb.StoreContext(GprOff(4U), bb.Add(acc, bb.LoadConstantUint64(2ULL)));
    bb.Call(k_fn_a, CallFlags::kTail | CallFlags::kNoReturn);
  }

  // fn_ind: if (r3 == 0) return; r3 -= 1; r4 += 3; tail-call indirect(r12) (BR x17)
  HIRBuilder bind;
  bind.SetGuestRange(k_fn_ind, k_fn_ind + 64U);
  {
    HIRLabel* done = bind.NewLabel("done");
    HIRLabel* step = bind.NewLabel("step");
    HIRValue* cnt = bind.LoadContext(GprOff(3U), TypeName::kInt64);
    bind.BranchTrue(bind.CompareEq(cnt, bind.LoadConstantUint64(0ULL)), done);
    bind.Branch(step);

    bind.MarkLabel(done);
    bind.Return();

    bind.MarkLabel(step);
    bind.StoreContext(GprOff(3U), bind.Sub(cnt, bind.LoadConstantUint64(1ULL)));
    HIRValue* acc = bind.LoadContext(GprOff(4U), TypeName::kInt64);
    bind.StoreContext(GprOff(4U), bind.Add(acc, bind.LoadConstantUint64(3ULL)));
    HIRValue* tgt = bind.LoadContext(GprOff(12U), TypeName::kInt32);
    bind.CallIndirect(tgt, CallFlags::kTail | CallFlags::kNoReturn);
  }

  const AotCompileResult res_a = compiler.CompileHIR(ba.Module(), k_fn_a, 64U);
  const AotCompileResult res_b = compiler.CompileHIR(bb.Module(), k_fn_b, 64U);
  const AotCompileResult res_ind = compiler.CompileHIR(bind.Module(), k_fn_ind, 64U);
  REQUIRE(res_a.ok);
  REQUIRE(res_b.ok);
  REQUIRE(res_ind.ok);

  AotArchive arch{};
  arch.xex_sha256 = MakeSha(0xC2U);
  arch.cpu_feature_mask = ComputeCpuFeatureMask(features);
  arch.functions = {res_a.function, res_b.function, res_ind.function};

  AotLoader loader;
  REQUIRE(
      loader
          .LoadArchive(arch, AotRuntimeSymbols::FromBackend(env.backend), env.backend.code_cache())
          .ok);

  // 10,000 mutual direct tail-call iterations (20,000 tail jumps) -> would overflow host stack
  // if BL were used without frame teardown!
  {
    PPCContext ctx{};
    ctx.r[3] = 10000ULL;
    ctx.r[4] = 0ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn_a));
    REQUIRE(ctx.r[3] == 0ULL);
    REQUIRE(ctx.r[4] == 30000ULL);
  }

  // 10,000 indirect tail-call iterations (BR x17).
  {
    PPCContext ctx{};
    ctx.r[3] = 10000ULL;
    ctx.r[4] = 0ULL;
    ctx.r[12] = k_fn_ind;
    REQUIRE(env.backend.Execute(&ctx, k_fn_ind));
    REQUIRE(ctx.r[3] == 0ULL);
    REQUIRE(ctx.r[4] == 30000ULL);
  }
}

// ============================================================================
// C-4: RunGlobalContextOptimization Soundness Cases
// ============================================================================

TEST_CASE("AOT C-4: GlobalContextOptimization chained forwarding, sinking live_in, deep CFG",
          "[aot][hardening]") {
  HardeningEnv env;
  AotCompiler compiler(env.backend.features(), DefaultTestOpts(env.backend));

  // C-4.1: Chained dominator loads B0 -> B1 -> B2 where B1's kLoadContext(r3) is forwarded from
  // B0 and removed, AND B1 stores that forwarded value into r4; B2 loads both r3 and r4.
  {
    constexpr std::uint32_t k_fn = 0x82030000U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 64U);
    HIRLabel* l1 = b.NewLabel("b1");
    HIRLabel* l2 = b.NewLabel("b2");
    HIRLabel* l_alt = b.NewLabel("alt");

    HIRValue* v0 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    HIRValue* cond = b.LoadContext(GprOff(6U), TypeName::kInt64);
    b.BranchTrue(b.CompareEq(cond, b.LoadConstantUint64(0ULL)), l_alt);
    b.Branch(l1);

    b.MarkLabel(l1);
    HIRValue* v1 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    b.StoreContext(GprOff(4U), v1);
    HIRValue* cond2 = b.LoadContext(GprOff(7U), TypeName::kInt64);
    b.BranchTrue(b.CompareEq(cond2, b.LoadConstantUint64(99ULL)), l_alt);
    b.Branch(l2);

    b.MarkLabel(l2);
    HIRValue* v2 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    HIRValue* v3 = b.LoadContext(GprOff(4U), TypeName::kInt64);
    b.StoreContext(GprOff(5U), b.Add(v2, v3));
    b.Return();

    b.MarkLabel(l_alt);
    b.StoreContext(GprOff(5U), v0);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 64U);
    REQUIRE(res.ok);
    REQUIRE(res.optimize_stats.cross_block_loads_forwarded >= 1U);

    AotLoader loader;
    REQUIRE(LoadSingleFunction(loader, env, res.function).ok);

    PPCContext ctx{};
    ctx.r[3] = 42ULL;
    ctx.r[6] = 1ULL;
    ctx.r[7] = 1ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    REQUIRE(ctx.r[5] == 84ULL);
  }

  // C-4.2: Sinking Load(A) into succ0 must mark A live_in[succ0] so Store(A, v1) is NOT
  // erroneously sunk into succ1.
  {
    constexpr std::uint32_t k_fn = 0x82030100U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 64U);
    HIRLabel* l_s0 = b.NewLabel("succ0");
    HIRLabel* l_s1 = b.NewLabel("succ1");

    HIRValue* v1 = b.Add(b.LoadContext(GprOff(8U), TypeName::kInt64), b.LoadConstantUint64(100ULL));
    b.StoreContext(GprOff(3U), v1);
    HIRValue* t = b.LoadContext(GprOff(3U), TypeName::kInt64);
    b.StoreContext(GprOff(4U), t);
    HIRValue* flag = b.LoadContext(GprOff(5U), TypeName::kInt64);
    b.BranchTrue(b.CompareNe(flag, b.LoadConstantUint64(0ULL)), l_s0);
    b.Branch(l_s1);

    // succ0 reads r4 (live) and immediately overwrites r3 (initially dead in succ0).
    b.MarkLabel(l_s0);
    HIRValue* out4 = b.LoadContext(GprOff(4U), TypeName::kInt64);
    b.StoreContext(GprOff(3U), b.LoadConstantUint64(777ULL));
    b.StoreContext(GprOff(9U), out4);
    b.Return();

    // succ1 reads r3 (live) and immediately overwrites r4 (initially dead in succ1).
    b.MarkLabel(l_s1);
    HIRValue* out3 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    b.StoreContext(GprOff(4U), b.LoadConstantUint64(888ULL));
    b.StoreContext(GprOff(9U), out3);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 64U);
    REQUIRE(res.ok);

    AotLoader loader;
    REQUIRE(LoadSingleFunction(loader, env, res.function).ok);

    // Path succ0 must observe r9 == r8 + 100 (NOT stale initial r3!).
    {
      PPCContext ctx{};
      ctx.r[3] = 0xBADULL;
      ctx.r[4] = 0xBADULL;
      ctx.r[5] = 1ULL;
      ctx.r[8] = 23ULL;
      REQUIRE(env.backend.Execute(&ctx, k_fn));
      REQUIRE(ctx.r[9] == 123ULL);
      REQUIRE(ctx.r[3] == 777ULL);
    }

    // Path succ1 must observe r9 == r8 + 100 as well.
    {
      PPCContext ctx{};
      ctx.r[3] = 0xBADULL;
      ctx.r[4] = 0xBADULL;
      ctx.r[5] = 0ULL;
      ctx.r[8] = 55ULL;
      REQUIRE(env.backend.Execute(&ctx, k_fn));
      REQUIRE(ctx.r[9] == 155ULL);
      REQUIRE(ctx.r[4] == 888ULL);
    }
  }

  // C-4.3: Deep cyclic CFG (> 32 backward-liveness hops) where fixed point exceeds the 32-iter
  // cap must skip Part A dead-store elimination rather than dropping live kStoreContext!
  {
    constexpr std::uint32_t k_fn = 0x82030200U;
    constexpr std::size_t k_ring = 40U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 256U);

    std::vector<HIRLabel*> labels;
    labels.reserve(k_ring + 1U);
    for (std::size_t i = 0U; i <= k_ring; ++i) {
      labels.push_back(b.NewLabel("n"));
    }
    HIRLabel* l_exit = labels[k_ring];

    // Entry stores r3 = 0x12345678 and enters node 0.
    b.StoreContext(GprOff(3U), b.LoadConstantUint64(0x12345678ULL));
    b.Branch(labels[0]);

    for (std::size_t i = 0U; i < k_ring; ++i) {
      b.MarkLabel(labels[i]);
      HIRValue* c = b.LoadContext(GprOff(4U), TypeName::kInt64);
      HIRValue* dec = b.Sub(c, b.LoadConstantUint64(1ULL));
      b.StoreContext(GprOff(4U), dec);
      b.BranchTrue(b.CompareEq(dec, b.LoadConstantUint64(0ULL)), l_exit);
      b.Branch(labels[i + 1U]);
    }

    b.MarkLabel(l_exit);
    HIRValue* read3 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    b.StoreContext(GprOff(5U), read3);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 256U);
    REQUIRE(res.ok);

    AotLoader loader;
    REQUIRE(LoadSingleFunction(loader, env, res.function).ok);

    PPCContext ctx{};
    ctx.r[3] = 0ULL;
    ctx.r[4] = 50ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    REQUIRE(ctx.r[5] == 0x12345678ULL);
  }
}

// ============================================================================
// C-6: STLRB Emitted for Physical-Mirror Dirty-Byte Clear
// ============================================================================

TEST_CASE("AOT C-6: physical-mirror store emits STLRB WZR,[x16] and marks DirtyTracker",
          "[aot][hardening]") {
  HardeningEnv env;
  AotCompiler compiler(env.backend.features(), DefaultTestOpts(env.backend));

  constexpr std::uint32_t k_fn = 0x82040000U;
  HIRBuilder b;
  b.SetGuestRange(k_fn, k_fn + 32U);
  HIRValue* addr = b.LoadContext(GprOff(3U), TypeName::kInt32);
  HIRValue* val = b.LoadContext(GprOff(4U), TypeName::kInt64);
  b.Store(addr, val, MemFlags::kBigEndian);
  b.Return();

  const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 32U);
  REQUIRE(res.ok);

  // Scan emitted ARM64 words for STLRB WZR, [X16] (0x089FFC00 | (Rn << 5) | Rt, Rn=16, Rt=31).
  constexpr std::uint32_t k_stlrb_wzr_x16 = 0x089FFC00U | (16U << 5U) | 31U;
  std::size_t stlrb_count = 0U;
  std::size_t relaxed_dirty_strb_count = 0U;
  for (const std::uint32_t word : res.function.code_words) {
    if (word == k_stlrb_wzr_x16) {
      ++stlrb_count;
    }
    // Check no relaxed register-offset STRB WZR, [x22, xM] (0x38206800 | Rm<<16 | Rn<<5 | Rt).
    if ((word & 0xFFE0FC00U) == 0x38206800U && ((word >> 5U) & 0x1FU) == 22U &&
        (word & 0x1FU) == 31U) {
      ++relaxed_dirty_strb_count;
    }
  }
  REQUIRE(stlrb_count >= 2U);  // 8-byte store marks first and last byte's 4 KiB page.
  REQUIRE(relaxed_dirty_strb_count == 0U);

  // Execute live store to physical mirror 0xA0010000 and verify DirtyTracker observes it.
  AotLoader loader;
  REQUIRE(LoadSingleFunction(loader, env, res.function).ok);

  constexpr std::uint32_t k_phys_mirror = 0xA0010000U;
  constexpr std::uint32_t k_page_index = 0x00010000U >> guest_page_shift_4k;
  (void)env.mem.dirty_tracker().ConsumeDirtyPage(k_page_index);
  REQUIRE_FALSE(env.mem.dirty_tracker().IsPageDirty(k_page_index));

  PPCContext ctx{};
  ctx.r[3] = k_phys_mirror;
  ctx.r[4] = 0x1122334455667788ULL;
  REQUIRE(env.backend.Execute(&ctx, k_fn));
  REQUIRE(env.mem.dirty_tracker().IsPageDirty(k_page_index));
  REQUIRE(env.mem.Read<std::uint64_t>(k_phys_mirror) == 0x1122334455667788ULL);
}

// ============================================================================
// C-7: Spilled Dst + Carry, 8/16-bit RotateLeft, and TempVec/Helper Isolation
// ============================================================================

TEST_CASE("AOT C-7: spilled carry ops, 8/16-bit kRotateLeft, and NEON helper arg isolation",
          "[aot][hardening]") {
  HardeningEnv env;
  AotCompiler compiler(env.backend.features(), DefaultTestOpts(env.backend));

  // 1. Spilled dst with track_carry on kAdd, kSub, kAddWithCarry (32-bit and 64-bit).
  {
    constexpr std::uint32_t k_fn = 0x82050000U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 128U);

    // Pin 22 live GPR values across the carry ops to force spilling of dst.
    std::vector<HIRValue*> live_gprs;
    live_gprs.reserve(22U);
    for (std::uint32_t i = 0U; i < 22U; ++i) {
      live_gprs.push_back(b.LoadContext(GprOff(10U + (i % 16U)), TypeName::kInt64));
    }

    HIRValue* a64 = b.LoadContext(GprOff(3U), TypeName::kInt64);
    HIRValue* b64 = b.LoadContext(GprOff(4U), TypeName::kInt64);
    HIRValue* sum64 = b.Add(a64, b64);
    HIRValue* carry_add64 = b.DidCarry(sum64);

    HIRValue* diff64 = b.Sub(a64, b64);
    HIRValue* carry_sub64 = b.DidCarry(diff64);

    HIRValue* a32 = b.LoadContext(GprOff(5U), TypeName::kInt32);
    HIRValue* b32 = b.LoadContext(GprOff(6U), TypeName::kInt32);
    HIRValue* sum32 = b.Add(a32, b32);
    HIRValue* carry_add32 = b.DidCarry(sum32);

    HIRValue* adc64 = b.AddWithCarry(a64, b64, carry_add32);
    HIRValue* carry_adc64 = b.DidCarry(adc64);

    // Consume all 22 live GPRs AFTER the carry ops so register allocator spills sum/diff/adc.
    HIRValue* fold = live_gprs[0];
    for (std::size_t i = 1U; i < live_gprs.size(); ++i) {
      fold = b.Xor(fold, live_gprs[i]);
    }

    b.StoreContext(GprOff(20U), sum64);
    b.StoreContext(GprOff(21U), b.ZeroExtend(carry_add64, TypeName::kInt64));
    b.StoreContext(GprOff(22U), diff64);
    b.StoreContext(GprOff(23U), b.ZeroExtend(carry_sub64, TypeName::kInt64));
    b.StoreContext(GprOff(24U), b.ZeroExtend(sum32, TypeName::kInt64));
    b.StoreContext(GprOff(25U), b.ZeroExtend(carry_add32, TypeName::kInt64));
    b.StoreContext(GprOff(26U), adc64);
    b.StoreContext(GprOff(27U), b.ZeroExtend(carry_adc64, TypeName::kInt64));
    b.StoreContext(GprOff(28U), fold);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 128U);
    REQUIRE(res.ok);

    AotLoader loader;
    REQUIRE(LoadSingleFunction(loader, env, res.function).ok);

    PPCContext ctx{};
    ctx.r[3] = 0xFFFFFFFFFFFFFFF0ULL;
    ctx.r[4] = 0x20ULL;
    ctx.r[5] = 0xFFFFFFF0ULL;
    ctx.r[6] = 0x25ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    REQUIRE(ctx.r[20] == 0x10ULL);  // sum64 intact (not overwritten with carry 1!)
    REQUIRE(ctx.r[21] == 1ULL);     // carry_add64
    REQUIRE(ctx.r[22] == 0xFFFFFFFFFFFFFFD0ULL);
    REQUIRE(ctx.r[23] == 1ULL);     // a64 >= b64 -> no borrow -> C=1
    REQUIRE(ctx.r[24] == 0x15ULL);  // sum32 intact
    REQUIRE(ctx.r[25] == 1ULL);     // carry_add32
    REQUIRE(ctx.r[26] == 0x11ULL);  // a64 + b64 + 1
    REQUIRE(ctx.r[27] == 1ULL);     // carry_adc64
  }

  // 2. 8-bit and 16-bit kRotateLeft (constant and dynamic shift, with register pressure).
  {
    constexpr std::uint32_t k_fn = 0x82050100U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 128U);

    std::vector<HIRValue*> live_gprs;
    live_gprs.reserve(20U);
    for (std::uint32_t i = 0U; i < 20U; ++i) {
      live_gprs.push_back(b.LoadContext(GprOff(10U + (i % 12U)), TypeName::kInt64));
    }

    HIRValue* v8 = b.Truncate(b.LoadContext(GprOff(3U), TypeName::kInt64), TypeName::kInt8);
    HIRValue* v16 = b.Truncate(b.LoadContext(GprOff(4U), TypeName::kInt64), TypeName::kInt16);
    HIRValue* sh_dyn = b.Truncate(b.LoadContext(GprOff(5U), TypeName::kInt64), TypeName::kInt8);

    HIRValue* r8_const = b.RotateLeft(v8, b.LoadConstantUint8(1U));
    HIRValue* r8_dyn = b.RotateLeft(v8, sh_dyn);
    HIRValue* r16_const = b.RotateLeft(v16, b.LoadConstantUint16(4U));
    HIRValue* r16_dyn = b.RotateLeft(v16, b.ZeroExtend(sh_dyn, TypeName::kInt16));

    HIRValue* fold = live_gprs[0];
    for (std::size_t i = 1U; i < live_gprs.size(); ++i) {
      fold = b.Xor(fold, live_gprs[i]);
    }

    b.StoreContext(GprOff(20U), b.ZeroExtend(r8_const, TypeName::kInt64));
    b.StoreContext(GprOff(21U), b.ZeroExtend(r8_dyn, TypeName::kInt64));
    b.StoreContext(GprOff(22U), b.ZeroExtend(r16_const, TypeName::kInt64));
    b.StoreContext(GprOff(23U), b.ZeroExtend(r16_dyn, TypeName::kInt64));
    b.StoreContext(GprOff(24U), fold);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 128U);
    REQUIRE(res.ok);

    AotLoader loader;
    REQUIRE(LoadSingleFunction(loader, env, res.function).ok);

    PPCContext ctx{};
    ctx.r[3] = 0x81ULL;
    ctx.r[4] = 0x1234ULL;
    ctx.r[5] = 4ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    REQUIRE(ctx.r[20] == 0x03ULL);    // rol8(0x81, 1) == 0x03
    REQUIRE(ctx.r[21] == 0x18ULL);    // rol8(0x81, 4) == 0x18
    REQUIRE(ctx.r[22] == 0x2341ULL);  // rol16(0x1234, 4) == 0x2341
    REQUIRE(ctx.r[23] == 0x2341ULL);  // rol16(0x1234, 4) == 0x2341

    // Also verify dynamic shift == 0 preserves value exactly!
    ctx.r[5] = 0ULL;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    REQUIRE(ctx.r[21] == 0x81ULL);
    REQUIRE(ctx.r[23] == 0x1234ULL);
  }

  // 3. Full NEON register pressure across kVecLog2 & kVecShiftLeft(kByte128): ScopedTempVec must
  //    NOT collide with helper-arg stack slots or clobber live NEON registers on restore!
  {
    constexpr std::uint32_t k_fn = 0x82050200U;
    HIRBuilder b;
    b.SetGuestRange(k_fn, k_fn + 128U);

    std::vector<HIRValue*> live_vecs;
    live_vecs.reserve(34U);
    for (std::uint32_t i = 0U; i < 34U; ++i) {
      live_vecs.push_back(b.LoadContext(VrOff(i), TypeName::kVec128));
    }

    HIRValue* log_res = b.VecLog2(live_vecs[0]);
    HIRValue* sh_res = b.VecShiftLeft(live_vecs[1], b.LoadConstantUint32(4U), VecLaneType::kUint8,
                                      VecShiftMode::kByte128);

    // Sum all 34 live vectors AFTER both helper calls so every live NEON reg is checked!
    HIRValue* sum = live_vecs[0];
    for (std::size_t i = 1U; i < live_vecs.size(); ++i) {
      sum = b.VecAdd(sum, live_vecs[i], VecLaneType::kUint32, ArithFlags::kNone);
    }

    b.StoreContext(VrOff(40U), log_res);
    b.StoreContext(VrOff(41U), sh_res);
    b.StoreContext(VrOff(42U), sum);
    b.Return();

    const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 128U);
    REQUIRE(res.ok);

    AotLoader loader;
    REQUIRE(LoadSingleFunction(loader, env, res.function).ok);

    PPCContext ctx{};
    ctx.v[0] = PpcVecF32(1.0f, 2.0f, 4.0f, 8.0f);
    ctx.v[1] = PpcVecU32(0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U);
    std::array<std::uint32_t, 4> expected_sum{};
    for (std::uint32_t i = 0U; i < 34U; ++i) {
      if (i >= 2U) {
        ctx.v[i] = PpcVecU32(i, i * 2U, i * 3U, i * 4U);
      }
      for (std::size_t lane = 0U; lane < 4U; ++lane) {
        expected_sum[lane] += ctx.v[i].u32[lane];
      }
    }
    REQUIRE(env.backend.Execute(&ctx, k_fn));

    REQUIRE(ctx.v[40].f32[0] == 0.0f);
    REQUIRE(ctx.v[40].f32[1] == 1.0f);
    REQUIRE(ctx.v[40].f32[2] == 2.0f);
    REQUIRE(ctx.v[40].f32[3] == 3.0f);

    // Byte-128 left shift by 4 bytes shifts u32[0..2] into u32[1..3] and zeros u32[0].
    REQUIRE(VecU32Equals(ctx.v[41], 0U, 0x11111111U, 0x22222222U, 0x33333333U));
    REQUIRE(VecU32Equals(ctx.v[42], expected_sum[0], expected_sum[1], expected_sum[2],
                         expected_sum[3]));
  }
}

// ============================================================================
// C-8: FEAT_FRINTTS Positive-Overflow Clamp & Explicit Rounding Modes
// ============================================================================

TEST_CASE("AOT C-8: kConvert FEAT_FRINTTS clamps +Inf/+1e20 to INT_MAX and honors rounding modes",
          "[aot][hardening]") {
  HardeningEnv env;
  const A64CpuFeatures features = env.backend.features();
  REQUIRE(features.feat_frintts);
  AotCompiler compiler(features, DefaultTestOpts(env.backend));

  constexpr std::uint32_t k_fn = 0x82060000U;
  HIRBuilder b;
  b.SetGuestRange(k_fn, k_fn + 128U);

  // Add GPR spill pressure so at least one kConvert destination is spilled (verifies w17/x17
  // does not clobber spilled d in w16/x16!).
  std::vector<HIRValue*> live_gprs;
  live_gprs.reserve(20U);
  for (std::uint32_t i = 0U; i < 20U; ++i) {
    live_gprs.push_back(b.LoadContext(GprOff(10U + (i % 12U)), TypeName::kInt64));
  }

  HIRValue* f64_in = b.LoadContext(FprOff(1U), TypeName::kFloat64);
  HIRValue* f32_in = b.Convert(f64_in, TypeName::kFloat32, RoundingMode::kToNearest);

  HIRValue* i32_tz =
      b.Convert(f64_in, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  HIRValue* i64_tz =
      b.Convert(f64_in, TypeName::kInt64, RoundingMode::kToZero, ConvertFlags::kSaturate);
  HIRValue* i32_f32_tz =
      b.Convert(f32_in, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  HIRValue* i32_rn =
      b.Convert(f64_in, TypeName::kInt32, RoundingMode::kToNearest, ConvertFlags::kSaturate);
  HIRValue* i32_rp =
      b.Convert(f64_in, TypeName::kInt32, RoundingMode::kToPosInf, ConvertFlags::kSaturate);
  HIRValue* i32_rm =
      b.Convert(f64_in, TypeName::kInt32, RoundingMode::kToNegInf, ConvertFlags::kSaturate);

  HIRValue* fold = live_gprs[0];
  for (std::size_t i = 1U; i < live_gprs.size(); ++i) {
    fold = b.Xor(fold, live_gprs[i]);
  }

  b.StoreContext(GprOff(20U), b.ZeroExtend(i32_tz, TypeName::kInt64));
  b.StoreContext(GprOff(21U), i64_tz);
  b.StoreContext(GprOff(22U), b.ZeroExtend(i32_f32_tz, TypeName::kInt64));
  b.StoreContext(GprOff(23U), b.ZeroExtend(i32_rn, TypeName::kInt64));
  b.StoreContext(GprOff(24U), b.ZeroExtend(i32_rp, TypeName::kInt64));
  b.StoreContext(GprOff(25U), b.ZeroExtend(i32_rm, TypeName::kInt64));
  b.StoreContext(GprOff(26U), fold);
  b.Return();

  const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 128U);
  REQUIRE(res.ok);

  AotLoader loader;
  REQUIRE(LoadSingleFunction(loader, env, res.function).ok);

  auto run = [&](double v) {
    PPCContext ctx{};
    ctx.f[1] = v;
    REQUIRE(env.backend.Execute(&ctx, k_fn));
    return ctx;
  };

  // Positive overflow (+Inf and +1e20) -> INT32_MAX / INT64_MAX (NOT INT_MIN!).
  for (const double big : {std::numeric_limits<double>::infinity(), 1e20}) {
    const PPCContext ctx = run(big);
    REQUIRE(static_cast<std::int32_t>(ctx.r[20]) == std::numeric_limits<std::int32_t>::max());
    REQUIRE(static_cast<std::int64_t>(ctx.r[21]) == std::numeric_limits<std::int64_t>::max());
    REQUIRE(static_cast<std::int32_t>(ctx.r[22]) == std::numeric_limits<std::int32_t>::max());
    REQUIRE(static_cast<std::int32_t>(ctx.r[23]) == std::numeric_limits<std::int32_t>::max());
    REQUIRE(static_cast<std::int32_t>(ctx.r[24]) == std::numeric_limits<std::int32_t>::max());
    REQUIRE(static_cast<std::int32_t>(ctx.r[25]) == std::numeric_limits<std::int32_t>::max());
  }

  // Negative overflow (-Inf, -1e20) and NaN -> INT32_MIN / INT64_MIN.
  for (const double neg_or_nan : {-std::numeric_limits<double>::infinity(), -1e20,
                                  std::numeric_limits<double>::quiet_NaN()}) {
    const PPCContext ctx = run(neg_or_nan);
    REQUIRE(static_cast<std::int32_t>(ctx.r[20]) == std::numeric_limits<std::int32_t>::min());
    REQUIRE(static_cast<std::int64_t>(ctx.r[21]) == std::numeric_limits<std::int64_t>::min());
    REQUIRE(static_cast<std::int32_t>(ctx.r[22]) == std::numeric_limits<std::int32_t>::min());
  }

  // Explicit rounding modes + in-range values (ensures spilled d is not clobbered to INT_MAX).
  {
    const PPCContext ctx = run(2.6);
    REQUIRE(static_cast<std::int32_t>(ctx.r[20]) == 2);
    REQUIRE(static_cast<std::int64_t>(ctx.r[21]) == 2);
    REQUIRE(static_cast<std::int32_t>(ctx.r[22]) == 2);
    REQUIRE(static_cast<std::int32_t>(ctx.r[23]) == 3);  // kToNearest(2.6) == 3
    REQUIRE(static_cast<std::int32_t>(ctx.r[24]) == 3);  // kToPosInf(2.6) == 3
    REQUIRE(static_cast<std::int32_t>(ctx.r[25]) == 2);  // kToNegInf(2.6) == 2
  }
  {
    const PPCContext ctx = run(-2.6);
    REQUIRE(static_cast<std::int32_t>(ctx.r[20]) == -2);
    REQUIRE(static_cast<std::int32_t>(ctx.r[23]) == -3);  // kToNearest(-2.6) == -3
    REQUIRE(static_cast<std::int32_t>(ctx.r[24]) == -2);  // kToPosInf(-2.6) == -2
    REQUIRE(static_cast<std::int32_t>(ctx.r[25]) == -3);  // kToNegInf(-2.6) == -3
  }
}

// ============================================================================
// C-12: Inline FEAT_LSE Atomics Bump Reservation Granule Epoch
// ============================================================================

TEST_CASE("AOT C-12: inline FEAT_LSE atomics bump ReservationGranule epoch and break ABA",
          "[aot][hardening]") {
  HardeningEnv env;
  AotCompiler compiler(env.backend.features(), DefaultTestOpts(env.backend));

  constexpr std::uint32_t k_fn_cas = 0x82070000U;
  constexpr std::uint32_t k_fn_add = 0x82070100U;
  constexpr std::uint32_t k_fn_xchg = 0x82070200U;

  // 1. kAtomicCompareExchange (32-bit BE)
  HIRBuilder b_cas;
  b_cas.SetGuestRange(k_fn_cas, k_fn_cas + 32U);
  {
    HIRValue* addr = b_cas.LoadContext(GprOff(3U), TypeName::kInt32);
    HIRValue* exp = b_cas.LoadContext(GprOff(4U), TypeName::kInt32);
    HIRValue* des = b_cas.LoadContext(GprOff(5U), TypeName::kInt32);
    HIRValue* old = b_cas.AtomicCompareExchange(addr, exp, des, MemFlags::kBigEndian);
    b_cas.StoreContext(GprOff(6U), b_cas.ZeroExtend(old, TypeName::kInt64));
    b_cas.Return();
  }

  // 2. kAtomicAdd (32-bit BE)
  HIRBuilder b_add;
  b_add.SetGuestRange(k_fn_add, k_fn_add + 32U);
  {
    HIRValue* addr = b_add.LoadContext(GprOff(3U), TypeName::kInt32);
    HIRValue* delta = b_add.LoadContext(GprOff(4U), TypeName::kInt32);
    HIRValue* old = b_add.AtomicAdd(addr, delta, MemFlags::kBigEndian);
    b_add.StoreContext(GprOff(6U), b_add.ZeroExtend(old, TypeName::kInt64));
    b_add.Return();
  }

  // 3. kAtomicExchange (32-bit BE)
  HIRBuilder b_xchg;
  b_xchg.SetGuestRange(k_fn_xchg, k_fn_xchg + 32U);
  {
    HIRValue* addr = b_xchg.LoadContext(GprOff(3U), TypeName::kInt32);
    HIRValue* des = b_xchg.LoadContext(GprOff(4U), TypeName::kInt32);
    HIRValue* old = b_xchg.AtomicExchange(addr, des, MemFlags::kBigEndian);
    b_xchg.StoreContext(GprOff(6U), b_xchg.ZeroExtend(old, TypeName::kInt64));
    b_xchg.Return();
  }

  const AotCompileResult res_cas = compiler.CompileHIR(b_cas.Module(), k_fn_cas, 32U);
  const AotCompileResult res_add = compiler.CompileHIR(b_add.Module(), k_fn_add, 32U);
  const AotCompileResult res_xchg = compiler.CompileHIR(b_xchg.Module(), k_fn_xchg, 32U);
  REQUIRE(res_cas.ok);
  REQUIRE(res_add.ok);
  REQUIRE(res_xchg.ok);

  AotArchive arch{};
  arch.xex_sha256 = MakeSha(0xD2U);
  arch.cpu_feature_mask = ComputeCpuFeatureMask(env.backend.features());
  arch.functions = {res_cas.function, res_add.function, res_xchg.function};

  AotLoader loader;
  REQUIRE(
      loader
          .LoadArchive(arch, AotRuntimeSymbols::FromBackend(env.backend), env.backend.code_cache())
          .ok);

  // Test both a virtual address AND an 0xE0000000 mirror address (requiring the +0x1000 shift!).
  for (const std::uint32_t addr : {0x70002080U, 0xE0012080U}) {
    env.mem.Write<std::uint32_t>(addr, 100U);
    auto& granule = env.backend.reservation_table().GranuleFor(addr);

    const std::uint64_t e0 = granule.epoch.load(std::memory_order_acquire);
    {
      PPCContext ctx{};
      ctx.r[3] = addr;
      ctx.r[4] = 100U;
      ctx.r[5] = 200U;
      REQUIRE(env.backend.Execute(&ctx, k_fn_cas));
      REQUIRE(ctx.r[6] == 100U);
      REQUIRE(env.mem.Read<std::uint32_t>(addr) == 200U);
    }
    const std::uint64_t e1 = granule.epoch.load(std::memory_order_acquire);
    REQUIRE(e1 > e0);

    {
      PPCContext ctx{};
      ctx.r[3] = addr;
      ctx.r[4] = 50U;
      REQUIRE(env.backend.Execute(&ctx, k_fn_add));
      REQUIRE(ctx.r[6] == 200U);
      REQUIRE(env.mem.Read<std::uint32_t>(addr) == 250U);
    }
    const std::uint64_t e2 = granule.epoch.load(std::memory_order_acquire);
    REQUIRE(e2 > e1);

    // ABA check: acquire reservation on 250, swap 250 -> 999 -> 250 via inline SWPAL, then stwcx.
    // MUST fail because epoch advanced!
    PPCContext rsv_ctx{};
    rsv_ctx.virtual_membase = env.mem.virtual_membase();
    rsv_ctx.physical_membase = env.mem.physical_ram_backing_rw();
    rsv_ctx.dirty_table_base = env.mem.dirty_table_base();
    REQUIRE(env.backend.reservation_table().LoadAcquireReserve32(&rsv_ctx, addr, true) == 250U);

    {
      PPCContext ctx{};
      ctx.r[3] = addr;
      ctx.r[4] = 999U;
      REQUIRE(env.backend.Execute(&ctx, k_fn_xchg));
      REQUIRE(ctx.r[6] == 250U);
      ctx.r[4] = 250U;
      REQUIRE(env.backend.Execute(&ctx, k_fn_xchg));
      REQUIRE(ctx.r[6] == 999U);
    }
    const std::uint64_t e3 = granule.epoch.load(std::memory_order_acquire);
    REQUIRE(e3 >= e2 + 2U);

    // Value is back to 250 (A -> B -> A), yet stwcx. must reject due to bumped granule epoch!
    REQUIRE(env.backend.reservation_table().StoreReleaseConditional32(&rsv_ctx, addr, 777U, true) ==
            0U);
    REQUIRE(env.mem.Read<std::uint32_t>(addr) == 250U);
  }
}

// ============================================================================
// C-13: Large Frame (>= 16 KiB) Prologue Stack Probe + Large-Frame Helper Safety
// ============================================================================

TEST_CASE("AOT C-13: frame >= 16 KiB emits Darwin 16 KiB stack probe and runs cleanly",
          "[aot][hardening]") {
  HardeningEnv env;
  AotCompiler compiler(env.backend.features(), DefaultTestOpts(env.backend));

  constexpr std::uint32_t k_fn = 0x82080000U;
  constexpr std::size_t k_live_values = 2200U;  // >= 2048 spills -> frame_size_ > 35 KiB!

  HIRBuilder b;
  b.SetGuestRange(k_fn, k_fn + 256U);
  {
    HIRValue* base = b.LoadContext(GprOff(3U), TypeName::kInt64);
    std::vector<HIRValue*> vals;
    vals.reserve(k_live_values);
    for (std::size_t i = 0U; i < k_live_values; ++i) {
      vals.push_back(b.Add(base, b.LoadConstantUint64(i + 1ULL)));
    }

    // Exercise a helper call (kLoadClock) inside the huge frame to verify large-frame
    // EmitSaveLiveRegs / EmitRestoreLiveRegs does not clobber helper return value.
    HIRValue* clk = b.LoadClock();

    HIRValue* acc = b.LoadConstantUint64(0ULL);
    for (HIRValue* v : vals) {
      acc = b.Add(acc, v);
    }
    b.StoreContext(GprOff(4U), acc);
    b.StoreContext(GprOff(5U), clk);
    b.Return();
  }

  const AotCompileResult res = compiler.CompileHIR(b.Module(), k_fn, 256U);
  REQUIRE(res.ok);

  // Verify the prologue emitted `sub sp, sp, #4, lsl #12` (0xD14013FF) and `ldr xzr, [sp]`
  // (0xF94003FF) for the 16 KiB Darwin guard-page stack probe!
  constexpr std::uint32_t k_sub_sp_16k = 0xD14013FFU;
  constexpr std::uint32_t k_ldr_xzr_sp = 0xF94003FFU;
  const bool has_sub_16k =
      std::ranges::find(res.function.code_words, k_sub_sp_16k) != res.function.code_words.end();
  const bool has_ldr_probe =
      std::ranges::find(res.function.code_words, k_ldr_xzr_sp) != res.function.code_words.end();
  REQUIRE(has_sub_16k);
  REQUIRE(has_ldr_probe);

  AotLoader loader;
  const AotLoadResult loaded = LoadSingleFunction(loader, env, res.function);
  REQUIRE(loaded.ok);
  REQUIRE(loaded.audit_report.IsClean());

  PPCContext ctx{};
  ctx.r[3] = 10ULL;
  REQUIRE(env.backend.Execute(&ctx, k_fn));
  // Expected: sum_{i=1..1100} (10 + i) = 1100*10 + 1100*1101/2 = 11000 + 605550 = 616550.
  const std::uint64_t expected =
      (k_live_values * 10ULL) + (k_live_values * (k_live_values + 1ULL)) / 2ULL;
  REQUIRE(ctx.r[4] == expected);
  REQUIRE(ctx.r[5] > 0ULL);
}

// ============================================================================
// C-14: Corrupt .xlaot Rejection, Reloc Overflow Guard, Unload & Arena Registry
// ============================================================================

TEST_CASE("AOT C-14: corrupt archive bounds, reloc 0xFFFFFFFC, Unload reset & arena registration",
          "[aot][hardening]") {
  HardeningEnv env;
  const auto sha = MakeSha(0xC4U);
  const std::uint64_t cpu_mask = ComputeCpuFeatureMask(env.backend.features());

  // 1. Crafted .xlaot with valid SHA-256 + valid zstd payload but function_count = 0xFFFFFFFF
  //    must be rejected BEFORE reserve() with kCorruptPayload (zero OOM!).
  {
    // Compress a tiny valid 0-byte payload with zstd.
    std::vector<std::uint8_t> compressed(ZSTD_compressBound(0U));
    const std::size_t comp_sz =
        ZSTD_compress(compressed.data(), compressed.size(), nullptr, 0U, aot_default_zstd_level);
    REQUIRE(ZSTD_isError(comp_sz) == 0U);
    compressed.resize(comp_sz);

    std::vector<std::uint8_t> blob;
    blob.insert(blob.end(), aot_file_magic.begin(), aot_file_magic.end());  // [0..8)
    AppendU32Le(blob, aot_abi_version);                                     // [8..12)
    AppendU32Le(blob, 0U);                                                  // [12..16)
    blob.insert(blob.end(), sha.begin(), sha.end());                        // [16..48)
    AppendU64Le(blob, cpu_mask);                                            // [48..56)
    AppendU32Le(blob, 0xFFFFFFFFU);  // Huge crafted function_count!        // [56..60)
    AppendU32Le(blob, 0U);           // [60..64)
    AppendU64Le(blob, 0ULL);         // uncompressed_size == 0              // [64..72)
    AppendU64Le(blob, comp_sz);      // [72..80)

    CC_SHA256_CTX ctx{};
    CC_SHA256_Init(&ctx);
    CC_SHA256_Update(&ctx, blob.data(), static_cast<CC_LONG>(blob.size()));
    CC_SHA256_Update(&ctx, compressed.data(), static_cast<CC_LONG>(compressed.size()));
    std::array<std::uint8_t, 32> digest{};
    CC_SHA256_Final(digest.data(), &ctx);

    blob.insert(blob.end(), digest.begin(), digest.end());
    blob.insert(blob.end(), compressed.begin(), compressed.end());

    AotArchive out{};
    REQUIRE(DeserializeArchive(blob, sha, cpu_mask, out, true, true) ==
            AotFormatStatus::kCorruptPayload);
  }

  // 2. Oversized .xlaot file (> 256 MiB) must be rejected in ReadArchiveFromFile without reading.
  {
    const auto stamp =
        static_cast<std::uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::filesystem::path big_path =
        std::filesystem::temp_directory_path() /
        ("xello_aot_oversized_" + std::to_string(stamp) + ".xlaot");
    const int fd = ::open(big_path.c_str(), O_RDWR | O_CREAT | O_TRUNC, 0644);
    REQUIRE(fd >= 0);
    const int trunc_rc = ::ftruncate(fd, static_cast<off_t>(aot_max_file_bytes) + 4096);
    ::close(fd);
    REQUIRE(trunc_rc == 0);

    AotArchive out{};
    const AotFormatStatus st = ReadArchiveFromFile(big_path, sha, cpu_mask, out, false, false);
    std::error_code ec;
    std::filesystem::remove(big_path, ec);
    REQUIRE(st == AotFormatStatus::kCorruptPayload);
  }

  // 3. Reloc offset 0xFFFFFFFCU must NOT wrap 32-bit `offset + 4U` past bounds check!
  {
    AotArchive corrupt{};
    corrupt.xex_sha256 = sha;
    corrupt.cpu_feature_mask = cpu_mask;
    AotCompiledFunction fn{};
    fn.guest_addr = 0x82090000U;
    fn.guest_size = 16U;
    fn.code_words = {0xD50324DFU, 0xD503201FU, 0xD503201FU, 0xD65F03C0U};
    fn.relocations.push_back(AotRelocation{
        .code_word_offset = 0xFFFFFFFCU,
        .kind = AotRelocKind::kRelocHelperAddr,
        .reg_index = 16U,
        .reserved = 0U,
        .target = static_cast<std::uint64_t>(AotHelperId::kLoadClockFn),
    });
    corrupt.functions.push_back(std::move(fn));

    AotLoader loader;
    const AotLoadResult lres = loader.LoadArchive(
        corrupt, AotRuntimeSymbols::FromBackend(env.backend), env.backend.code_cache());
    REQUIRE_FALSE(lres.ok);
    REQUIRE(lres.format_status == AotFormatStatus::kCorruptPayload);
  }

  // 4. LoadArchive registers guest arena in A64ExceptionHandler; Unload() resets indirection
  //    slots back to resolve_thunk AND unregisters arena BEFORE munmap. Also test uint64_t
  //    page-end math near 0xFFFFFFFF and H-9.3 surgical InvalidateGuestRange.
  {
    AotCompiler compiler(env.backend.features(), DefaultTestOpts(env.backend));
    constexpr std::uint32_t k_fn1 = 0x82091000U;
    constexpr std::uint32_t k_fn2 = 0x82092000U;
    constexpr std::uint32_t k_fn_high = 0xFFFFFFF0U;

    auto make_trivial = [&](std::uint32_t pc, std::uint32_t sz, std::uint64_t val) {
      HIRBuilder b;
      b.SetGuestRange(pc, pc + sz);
      b.StoreContext(GprOff(3U), b.LoadConstantUint64(val));
      b.Return();
      const AotCompileResult r = compiler.CompileHIR(b.Module(), pc, sz);
      REQUIRE(r.ok);
      return r.function;
    };

    AotArchive arch{};
    arch.xex_sha256 = sha;
    arch.cpu_feature_mask = cpu_mask;
    arch.functions = {make_trivial(k_fn1, 16U, 111ULL), make_trivial(k_fn2, 16U, 222ULL),
                      make_trivial(k_fn_high, 32U, 333ULL)};

    AotLoader loader;
    const AotLoadResult lres =
        loader.LoadArchive(arch, AotRuntimeSymbols::FromBackend(env.backend),
                           env.backend.code_cache(), &env.mem.shadow_page_table());
    REQUIRE(lres.ok);
    REQUIRE(loader.IsLoaded());

    const std::uintptr_t arena_pc = loader.arena_start();
    REQUIRE(A64ExceptionHandler::IsRegisteredGuestCodePc(arena_pc));
    REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn1) != nullptr);
    REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn2) != nullptr);
    REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn_high) != nullptr);

    // H-9.3: InvalidateGuestRange invalidates ONLY k_fn1 via ResetHostRangeToResolve, leaving
    // k_fn2 active on its separate 4 KiB page.
    REQUIRE(loader.InvalidateGuestRange(k_fn1, 4U, env.backend.code_cache(),
                                        &env.mem.shadow_page_table()) == 1U);
    REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn1) == nullptr);
    REQUIRE(env.backend.code_cache().GetIndirectionEntry(k_fn1) ==
            env.backend.code_cache().resolve_thunk());
    REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn2) != nullptr);

    loader.Unload();
    REQUIRE_FALSE(loader.IsLoaded());
    REQUIRE_FALSE(A64ExceptionHandler::IsRegisteredGuestCodePc(arena_pc));
    REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn1) == nullptr);
    REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn2) == nullptr);
    REQUIRE(env.backend.code_cache().LookupCompiledEntry(k_fn_high) == nullptr);
    REQUIRE(env.backend.code_cache().GetIndirectionEntry(k_fn1) ==
            env.backend.code_cache().resolve_thunk());
    REQUIRE(env.backend.code_cache().GetIndirectionEntry(k_fn2) ==
            env.backend.code_cache().resolve_thunk());
  }
}
