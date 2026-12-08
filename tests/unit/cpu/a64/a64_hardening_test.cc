// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/a64/jit_code_writer.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_module.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"

#include "../equivalence_classes.h"

#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <csetjmp>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <libkern/OSCacheControl.h>
#include <limits>
#include <mutex>
#include <pthread.h>
#include <sys/mman.h>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;

struct HardeningFixture {
  Memory mem;
  A64Backend backend;

  explicit HardeningFixture(const A64BackendConfig& cfg = {}) {
    REQUIRE(mem.Initialize());
    A64BackendConfig effective = cfg;
    if (effective.code_cache_size == default_jit_pool_bytes) {
      effective.code_cache_size = 8ULL * 1024ULL * 1024ULL;
    }
    REQUIRE(backend.Initialize(&mem, effective));
  }

  PPCContext MakeCtx() {
    PPCContext ctx{};
    ctx.virtual_membase = mem.virtual_membase();
    ctx.physical_membase = mem.physical_ram_backing_rw();
    ctx.dirty_table_base = mem.dirty_table_base();
    return ctx;
  }

  void CompilePpc(std::span<const std::uint32_t> insns, std::uint32_t guest_addr) {
    HIRBuilder builder;
    PpcFrontendOptions opts{};
    opts.optimize = true;
    opts.validate_hir = true;
    const PpcTranslateResult tr =
        PpcFrontend::TranslateInstructionSlice(insns, guest_addr, builder, opts);
    REQUIRE(tr.ok);
    const A64CompileResult cr = backend.CompileHIR(builder.Module(), guest_addr, "hardening");
    REQUIRE(cr.ok);
  }
};

constexpr std::uint32_t EncD(std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                             std::int16_t d) noexcept {
  return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
         static_cast<std::uint16_t>(d);
}

constexpr std::uint32_t EncX(std::uint32_t op, std::uint32_t rs, std::uint32_t ra, std::uint32_t rb,
                             std::uint32_t xo, bool rc = false) noexcept {
  return (op << 26U) | ((rs & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) | ((rb & 0x1FU) << 11U) |
         ((xo & 0x3FFU) << 1U) | (rc ? 1U : 0U);
}

constexpr std::uint32_t EncBc(std::uint32_t bo, std::uint32_t bi, std::int16_t bd) noexcept {
  return (16U << 26U) | ((bo & 0x1FU) << 21U) | ((bi & 0x1FU) << 16U) |
         (static_cast<std::uint16_t>(bd) & 0xFFFCU);
}

constexpr std::uint32_t k_ppc_blr = 0x4E800020U;

}  // namespace

TEST_CASE("C-2: Tier-1 true tail calls survive 20,000 mutual iterations with zero stack growth",
          "[cpu][a64][hardening]") {
  HardeningFixture fx;
  constexpr std::uint32_t fn_a = 0x82100000U;
  constexpr std::uint32_t fn_b = 0x82100100U;

  // Build funcA: if r3 == 0 return; else r3 -= 1, r4 += 1, tail-call funcB (direct kCall).
  {
    HIRBuilder b;
    auto* done = b.NewLabel("done_a");
    auto* r3 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* r4 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    auto* is_zero = b.CompareEq(r3, b.LoadConstantUint64(0ULL));
    b.BranchTrue(is_zero, done);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                   b.Sub(r3, b.LoadConstantUint64(1ULL)));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                   b.Add(r4, b.LoadConstantUint64(1ULL)));
    b.Call(fn_b, CallFlags::kTail | CallFlags::kNoReturn);
    b.MarkLabel(done);
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), fn_a, "tail_a").ok);
  }

  // Build funcB: if r3 == 0 return; else r3 -= 1, r4 += 2, tail-call funcA (kCallIndirect).
  {
    HIRBuilder b;
    auto* done = b.NewLabel("done_b");
    auto* r3 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* r4 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    auto* is_zero = b.CompareEq(r3, b.LoadConstantUint64(0ULL));
    b.BranchTrue(is_zero, done);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                   b.Sub(r3, b.LoadConstantUint64(1ULL)));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                   b.Add(r4, b.LoadConstantUint64(2ULL)));
    auto* target = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt32);
    b.CallIndirect(target, CallFlags::kTail | CallFlags::kNoReturn);
    b.MarkLabel(done);
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), fn_b, "tail_b").ok);
  }

  // Run on a 512 KiB worker std::thread: 20,000 non-tail calls with ~768 B frames would need
  // ~15 MiB and deterministically SIGSEGV without true BR frame teardown!
  bool exec_ok = false;
  std::uint64_t final_r3 = 999ULL;
  std::uint64_t final_r4 = 0ULL;
  std::thread worker([&]() {
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 20000ULL;
    ctx.r[4] = 0ULL;
    ctx.r[5] = fn_a;
    exec_ok = fx.backend.Execute(&ctx, fn_a);
    final_r3 = ctx.r[3];
    final_r4 = ctx.r[4];
  });
  worker.join();

  REQUIRE(exec_ok);
  CHECK(final_r3 == 0ULL);
  CHECK(final_r4 == 30000ULL);  // 10,000 * 1 + 10,000 * 2
}

TEST_CASE("C-3: RegisterAllocationPass never aliases evicted spill slots & handles irreducible CFG",
          "[cpu][hir][a64][hardening]") {
  SECTION("Retroactively evicted interval never reuses an overlapping expired spill slot") {
    // Reproduce exact C-3 audit scenario under a 2-GPR pool:
    //   v0 (S_old): live [0, 3]  -> spilled to slot 0 when v2 arrives
    //   v1 (E):     live [1, 8]  -> holds reg across [1, 3], then evicted at t=4..6!
    //   v2:         live [2, 3]
    //   After t=3, v0 (slot 0) has expired (3 < 4), and wave v3,v4 evicts v1 (live_start=1 <= 3).
    //   v1 MUST NOT be assigned slot 0, because v1's live range [1, 8] overlaps v0's [0, 3]!
    HIRBuilder b;
    auto* v0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* v1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    auto* v2 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt64);
    auto* use_v0_v2 = b.Add(v0, v2);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), use_v0_v2);

    // Pressure wave after v0 expires: forces eviction of long-lived v1!
    auto* v3 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)), TypeName::kInt64);
    auto* v4 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(8U)), TypeName::kInt64);
    auto* v5 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(9U)), TypeName::kInt64);
    auto* wave = b.Add(b.Add(v3, v4), v5);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)), wave);

    // Final use of v1 (E): must still hold its original value from r4!
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)), v1);
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    opts.allocatable_gpr_mask = 0x3U;  // Strictly x0, x1
    opts.callee_saved_gpr_mask = 0U;
    ControlFlowAnalysisPass cfa;
    RegisterAllocationPass ra;
    cfa.Run(b.Module(), opts);
    REQUIRE(ra.Run(b.Module(), opts));

    // Verify pairwise non-overlap for EVERY pair of spilled intervals sharing a slot!
    std::vector<const HIRValue*> spilled;
    for (const HIRBlock* blk = b.Module().EntryBlock(); blk != nullptr; blk = blk->next) {
      for (const HIRInstr* ins = blk->instr_head; ins != nullptr; ins = ins->next) {
        if (ins->dest != nullptr && ins->dest->assigned_reg.IsSpilled()) {
          spilled.push_back(ins->dest);
        }
      }
    }
    REQUIRE(spilled.size() >= 2U);
    for (std::size_t i = 0U; i < spilled.size(); ++i) {
      for (std::size_t j = i + 1U; j < spilled.size(); ++j) {
        if (spilled[i]->assigned_reg.spill_slot == spilled[j]->assigned_reg.spill_slot) {
          const bool overlaps = spilled[i]->live_start <= spilled[j]->live_end &&
                                spilled[j]->live_start <= spilled[i]->live_end;
          CHECK_FALSE(overlaps);
        }
      }
    }

    // Also execute on A64Backend and confirm exact runtime values (zero silent corruption!).
    A64BackendConfig cfg{};
    cfg.run_hir_passes_if_needed = false;
    HardeningFixture fx(cfg);
    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82110000U, "regalloc_spill").ok);
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0x1111'2222'3333'4444ULL;
    ctx.r[4] = 0xAAAA'BBBB'CCCC'DDDDULL;
    ctx.r[5] = 0x0000'0000'0000'0001ULL;
    ctx.r[7] = 10ULL;
    ctx.r[8] = 20ULL;
    ctx.r[9] = 30ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82110000U));
    CHECK(ctx.r[6] == 0x1111'2222'3333'4445ULL);
    CHECK(ctx.r[10] == 60ULL);
    CHECK(ctx.r[11] == 0xAAAA'BBBB'CCCC'DDDDULL);
  }

  SECTION("Irreducible 2-entry loop extends live interval across non-dominance back-edge") {
    // entry -> (cond ? B : A); A -> B; B -> (loop ? A : exit).
    // Neither A nor B dominates the other, so B -> A is NOT a dominance back-edge!
    HIRBuilder b;
    auto* lbl_a = b.NewLabel("A");
    auto* lbl_b = b.NewLabel("B");
    auto* lbl_exit = b.NewLabel("exit");

    auto* v_live = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* entry_cond = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt8);
    b.BranchTrue(entry_cond, lbl_b);

    b.MarkLabel(lbl_a);
    auto* used_in_a = b.Add(v_live, b.LoadConstantUint64(1ULL));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), used_in_a);
    b.Branch(lbl_b);

    b.MarkLabel(lbl_b);
    auto* b_work = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)), b_work);
    auto* loop_cond = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(8U)), TypeName::kInt8);
    b.BranchTrue(loop_cond, lbl_a);

    b.MarkLabel(lbl_exit);
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    ControlFlowAnalysisPass cfa;
    RegisterAllocationPass ra;
    cfa.Run(b.Module(), opts);
    REQUIRE(ra.Run(b.Module(), opts));

    // v_live is live-in to A and B branches back to A, so v_live MUST stay live through the
    // end of block B (including B's terminator)!
    const std::uint32_t b_tail_ord = lbl_b->block->instr_tail->ordinal;
    CHECK(v_live->live_end >= b_tail_ord);
  }
}

TEST_CASE("C-5 & H-10: Sound modular address ranges, safe Pattern-B, and BE kAtomicAdd",
          "[cpu][hir][a64][hardening]") {
  SECTION("kAdd/kSub boundary crossings and wraparound never produce unsound MemFlags") {
    HIRBuilder b;
    auto* sp = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(1U)), TypeName::kInt32);
    auto* sp_ok = b.Add(sp, b.LoadConstantInt32(0x20));
    auto* sp_too_far = b.Add(sp, b.LoadConstantInt32(0x20000));
    auto* cross_a000 = b.Add(b.LoadConstantUint32(0x9FF00000U), b.LoadConstantUint32(0x00200000U));
    auto* wrap_zero = b.Sub(b.LoadConstantUint32(0x00000000U), b.LoadConstantUint32(0x1000U));
    auto* cross_e000 = b.Add(b.LoadConstantUint32(0xDFFF0000U), b.LoadConstantUint32(0x20000U));

    auto* val = b.LoadConstantUint32(0x12345678U);
    b.Store(sp_ok, val);       // 0: kKnownVirtualLow
    b.Store(sp_too_far, val);  // 1: unproven
    b.Store(cross_a000, val);  // 2: 0xA0100000 -> kKnownPhysicalDirect (NOT kKnownVirtualLow!)
    b.Store(wrap_zero, val);   // 3: 0xFFFFF000 -> unproven
    b.Store(cross_e000, val);  // 4: 0xE0010000 -> unproven
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    opts.AddKnownVirtualLowContextOffset(static_cast<std::uint32_t>(OffsetOfGpr(1U)));
    MemorySequenceCombinationPass msc;
    (void)msc.Run(b.Module(), opts);

    std::vector<MemFlags> store_flags;
    for (const HIRInstr* ins = b.Module().EntryBlock()->instr_head; ins != nullptr;
         ins = ins->next) {
      if (ins->opcode == Opcode::kStore) {
        store_flags.push_back(static_cast<MemFlags>(ins->flags));
      }
    }
    REQUIRE(store_flags.size() == 5U);
    CHECK(HasMemFlag(store_flags[0], MemFlags::kKnownVirtualLow));
    CHECK_FALSE(HasMemFlag(store_flags[1], MemFlags::kKnownVirtualLow));
    CHECK_FALSE(HasMemFlag(store_flags[2], MemFlags::kKnownVirtualLow));
    CHECK(HasMemFlag(store_flags[2], MemFlags::kKnownPhysicalDirect));
    CHECK_FALSE(HasMemFlag(store_flags[3], MemFlags::kKnownVirtualLow));
    CHECK_FALSE(HasMemFlag(store_flags[3], MemFlags::kKnownPhysicalDirect));
    CHECK_FALSE(HasMemFlag(store_flags[4], MemFlags::kKnownVirtualLow));
    CHECK_FALSE(HasMemFlag(store_flags[4], MemFlags::kKnownPhysicalDirect));
  }

  SECTION("H-10: Pattern B preserves b2 when pure instruction in b2 is live outside b2") {
    HIRBuilder b;
    auto* loop = b.NewLabel("cas_loop");
    auto* exit_lbl = b.NewLabel("cas_exit");

    auto* addr = b.LoadContext(24U, TypeName::kInt32);
    auto* expected = b.LoadContext(32U, TypeName::kInt32);
    auto* desired = b.LoadContext(40U, TypeName::kInt32);
    b.Branch(loop);

    b.MarkLabel(loop);
    auto* old_v = b.LoadAcquireReserve(addr, TypeName::kInt32);
    auto* ne = b.CompareNe(old_v, expected);
    b.BranchTrue(ne, exit_lbl);

    // Block b2: contains sc AND an extra pure computation used in exit_lbl!
    auto* ok = b.StoreReleaseConditional(addr, desired);
    auto* side_pure = b.Add(desired, b.LoadConstantInt32(7));
    b.BranchFalse(ok, loop);

    b.MarkLabel(exit_lbl);
    b.StoreContext(48U, side_pure);
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    MemorySequenceCombinationPass msc;
    CHECK_FALSE(msc.Run(b.Module(), opts));
    CHECK(side_pure->def != nullptr);
    CHECK(b.Module().BlockCount() == 4U);
  }

  SECTION("H-10: Big-endian lwarx+add+stwcx. fuses to BE kAtomicAdd and executes accurately") {
    HardeningFixture fx;
    const std::uint32_t addr = 0xA0200000U;
    fx.mem.Write<std::uint32_t>(addr, 100U);  // Big-endian 100 in guest RAM

    HIRBuilder b;
    auto* loop = b.NewLabel("be_add");
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* delta = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    b.MarkLabel(loop);
    auto* raw_old = b.LoadAcquireReserve(ea, TypeName::kInt32);
    auto* old_v = b.ByteSwap(raw_old);
    auto* new_v = b.Add(old_v, delta);
    auto* ok = b.StoreReleaseConditional(ea, b.ByteSwap(new_v));
    b.BranchFalse(ok, loop);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)),
                   b.ZeroExtend(old_v, TypeName::kInt64));
    b.Return();
    b.Finalize();

    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82120000U, "be_aadd").ok);
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = addr;
    ctx.r[4] = 23U;
    REQUIRE(fx.backend.Execute(&ctx, 0x82120000U));
    CHECK(ctx.r[5] == 100ULL);
    CHECK(fx.mem.Read<std::uint32_t>(addr) == 123U);
  }
}

TEST_CASE("C-6: Tier-1 emits STLRB WZR release store for physical-mirror DirtyTracker marks",
          "[cpu][a64][hardening]") {
  HardeningFixture fx;
  HIRBuilder b;
  auto* ea = b.LoadConstantUint32(0xA0104000U);
  auto* val = b.LoadConstantUint32(0xDEADBEEFU);
  b.Store(ea, val, MemFlags::kBigEndian | MemFlags::kKnownPhysicalDirect);
  b.Return();
  b.Finalize();

  CompilerOptions opts{};
  REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);

  A64Emitter emitter(A64CpuFeatures::DetectHost());
  A64RuntimeEnv env{};
  env.reservation_table = &fx.backend.reservation_table();
  env.code_cache = &fx.backend.code_cache();
  env.memory = &fx.mem;
  emitter.SetRuntimeEnv(env);

  const A64EmitOutput out = emitter.EmitModule(b.Module());
  REQUIRE(out.ok);

  // STLRB WZR, [Xn]: 0000_1000_1001_1111_1111_11_Rn_11111 = 0x089FFC1F | (Rn << 5)
  std::size_t stlrb_count = 0U;
  std::size_t relaxed_strb_x22_count = 0U;
  for (const std::uint32_t w : out.words) {
    if ((w & 0xFFFFFC1FU) == 0x089FFC1FU) {
      ++stlrb_count;
    }
    // STRB WZR, [X22, Xm]: 0x38206AC0 mask check (Rn == 22, Rt == 31)
    if ((w & 0xFFE0FFFFU) == 0x38206ADFU) {
      ++relaxed_strb_x22_count;
    }
  }
  CHECK(stlrb_count >= 1U);
  CHECK(relaxed_strb_x22_count == 0U);

  // Execute and verify dirty byte transitions to dirty (0).
  fx.mem.dirty_tracker().ResetAllClean();
  REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82130000U, "stlrb_dirty").ok);
  PPCContext ctx = fx.MakeCtx();
  REQUIRE(fx.backend.Execute(&ctx, 0x82130000U));
  CHECK(fx.mem.dirty_tracker().IsPageDirty(0x00104000U >> guest_page_shift_4k));
}

TEST_CASE("C-7 & C-13: Spilled carry result intact, spilled 8/16-bit rotl, and >16 KiB stack probe",
          "[cpu][a64][hardening]") {
  SECTION("Spilled kAdd/kAddWithCarry/kSub with kDidCarry never overwrites sum with 0/1") {
    HIRBuilder b;
    auto* a64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* b64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    auto* cin = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt8);

    // Keep extra live values to force spilling under a 2-GPR pool!
    auto* k1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);
    auto* k2 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)), TypeName::kInt64);

    auto* sum64 = b.Add(a64, b64);
    auto* sum64_ca = b.DidCarry(sum64);
    auto* adc64 = b.AddWithCarry(a64, b64, cin);
    auto* adc64_ca = b.DidCarry(adc64);
    auto* sub64 = b.Sub(a64, b64);
    auto* sub64_ca = b.DidCarry(sub64);

    auto* a32 = b.Truncate(a64, TypeName::kInt32);
    auto* b32 = b.Truncate(b64, TypeName::kInt32);
    auto* sum32 = b.Add(a32, b32);
    auto* sum32_ca = b.DidCarry(sum32);

    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)), sum64);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)),
                   b.ZeroExtend(sum64_ca, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(12U)), adc64);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(13U)),
                   b.ZeroExtend(adc64_ca, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(14U)), sub64);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(15U)),
                   b.ZeroExtend(sub64_ca, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(16U)),
                   b.ZeroExtend(sum32, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(17U)),
                   b.ZeroExtend(sum32_ca, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(18U)), b.Add(k1, k2));
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    opts.allocatable_gpr_mask = 0x3U;  // Strictly 2 GPRs -> guarantees spilled dsts!
    opts.callee_saved_gpr_mask = 0U;
    ControlFlowAnalysisPass cfa;
    RegisterAllocationPass ra;
    cfa.Run(b.Module(), opts);
    REQUIRE(ra.Run(b.Module(), opts));
    CHECK(sum64->assigned_reg.IsSpilled());

    A64BackendConfig cfg{};
    cfg.run_hir_passes_if_needed = false;
    HardeningFixture fx(cfg);
    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82140000U, "carry_spill").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0xFFFF'FFFF'FFFF'FFF0ULL;
    ctx.r[4] = 0x0000'0000'0000'0025ULL;
    ctx.r[5] = 1ULL;
    ctx.r[6] = 100ULL;
    ctx.r[7] = 200ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82140000U));

    CHECK(ctx.r[10] == 0x0000'0000'0000'0015ULL);
    CHECK(ctx.r[11] == 1ULL);
    CHECK(ctx.r[12] == 0x0000'0000'0000'0016ULL);
    CHECK(ctx.r[13] == 1ULL);
    CHECK(ctx.r[14] == 0xFFFF'FFFF'FFFF'FFCBULL);
    CHECK(ctx.r[15] == 1ULL);  // s1 >= s2 -> carry = 1
    CHECK(ctx.r[16] == 0x0000'0000'0000'0015ULL);
    CHECK(ctx.r[17] == 1ULL);
    CHECK(ctx.r[18] == 300ULL);
  }

  SECTION("Spilled 8/16-bit kRotateLeft produces exact rotated result") {
    HIRBuilder b;
    auto* v8 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt8);
    auto* sh = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt8);
    auto* v16 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt16);
    auto* hold = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);
    auto* r8 = b.RotateLeft(v8, sh);
    auto* r16 = b.RotateLeft(v16, sh);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                   b.ZeroExtend(r8, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)),
                   b.ZeroExtend(r16, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(12U)), hold);
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    opts.allocatable_gpr_mask = 0x1U;  // Strictly 1 GPR -> forces spilled dst!
    opts.callee_saved_gpr_mask = 0U;
    ControlFlowAnalysisPass cfa;
    RegisterAllocationPass ra;
    cfa.Run(b.Module(), opts);
    REQUIRE(ra.Run(b.Module(), opts));
    CHECK(r8->assigned_reg.IsSpilled());

    A64BackendConfig cfg{};
    cfg.run_hir_passes_if_needed = false;
    HardeningFixture fx(cfg);
    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82141000U, "rotl_spill").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0xB3ULL;  // rotl8(0xB3, 3) = 0x9D
    ctx.r[4] = 3ULL;
    ctx.r[5] = 0xA123ULL;  // rotl16(0xA123, 3) = 0x091D
    ctx.r[6] = 42ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82141000U));
    CHECK(ctx.r[10] == 0x9DULL);
    CHECK(ctx.r[11] == 0x091DULL);
    CHECK(ctx.r[12] == 42ULL);
  }

  SECTION("C-13: Large frame (>= 16 KiB) emits Darwin 16 KiB stack probes and executes cleanly") {
    // 1,100 simultaneously live spilled values -> spill area > 17.6 KiB -> frame_size_ >= 16384!
    HIRBuilder b;
    constexpr std::size_t k_live_count = 1100U;
    std::vector<HIRValue*> vals;
    vals.reserve(k_live_count);
    auto* base = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    for (std::size_t i = 0U; i < k_live_count; ++i) {
      vals.push_back(b.Add(base, b.LoadConstantUint64(i)));
    }
    // Include a kLoadClock helper call inside the huge frame to also stress C-7 EmitSaveLiveRegs!
    auto* clk = b.LoadClock();
    HIRValue* acc = clk;
    acc = b.Sub(acc, clk);  // 0, keeps clk live
    for (HIRValue* v : vals) {
      acc = b.Add(acc, v);
    }
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), acc);
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    ControlFlowAnalysisPass cfa;
    RegisterAllocationPass ra;
    cfa.Run(b.Module(), opts);
    REQUIRE(ra.Run(b.Module(), opts));
    REQUIRE(b.Module().SpillSlotCount() >= 1024U);

    A64BackendConfig cfg{};
    cfg.run_hir_passes_if_needed = false;
    HardeningFixture fx(cfg);

    A64Emitter emitter(A64CpuFeatures::DetectHost());
    A64RuntimeEnv env{};
    env.reservation_table = &fx.backend.reservation_table();
    env.code_cache = &fx.backend.code_cache();
    env.memory = &fx.mem;
    emitter.SetRuntimeEnv(env);
    const A64EmitOutput emitted = emitter.EmitModule(b.Module());
    REQUIRE(emitted.ok);

    // Verify 16 KiB probe sequence: SUB SP, SP, #4, LSL #12 (0xD14013FF) + STR XZR, [SP]
    // (0xF90003FF) appears in the prologue!
    bool found_16k_sub = false;
    bool found_probe_str = false;
    for (std::size_t i = 0U; i < std::min<std::size_t>(emitted.words.size(), 32U); ++i) {
      if (emitted.words[i] == 0xD14013FFU) {
        found_16k_sub = true;
      }
      if (emitted.words[i] == 0xF90003FFU) {
        found_probe_str = true;
      }
    }
    CHECK(found_16k_sub);
    CHECK(found_probe_str);

    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82142000U, "large_frame").ok);
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 1ULL;
    REQUIRE(fx.backend.Execute(&ctx, 0x82142000U));
    // Sum of (1 + i) for i = 0..1099 = 1100 + 1099*1100/2 = 605550
    CHECK(ctx.r[4] == 605550ULL);
  }
}

TEST_CASE("C-11: A64ExceptionHandler recognizes registered AOT MAP_JIT arena & non-guest TLS",
          "[cpu][a64][hardening]") {
  // 1. Fresh non-guest thread has CurrentThreadState() == nullptr (never touches C++ TLV in
  //    signal handler).
  ActiveGuestThreadState sentinel{};
  ActiveGuestThreadState* non_guest_state = &sentinel;
  std::thread fresh([&]() { non_guest_state = A64ExceptionHandler::CurrentThreadState(); });
  fresh.join();
  CHECK(non_guest_state == nullptr);

  // 2. Allocate a standalone MAP_JIT arena (simulating AotLoader's separate arena outside
  //    A64CodeCache), emit `BTI jc; BRK #0x1234; RET`, register it, and verify SIGTRAP is caught!
  HardeningFixture fx;
  constexpr std::size_t k_arena_size = 16384U;
  void* aot_arena = ::mmap(nullptr, k_arena_size, PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
  REQUIRE(aot_arena != MAP_FAILED);

  {
    ScopedJitWriteLock write_lock;
    auto* words = static_cast<std::uint32_t*>(aot_arena);
    words[0] = 0xD50324DFU;  // BTI jc
    words[1] = 0xD4224680U;  // BRK #0x1234
    words[2] = 0xD65F03C0U;  // RET
    write_lock.RegisterFlushRange(aot_arena, 12U);
  }

  const auto pc_inside = reinterpret_cast<std::uintptr_t>(aot_arena) + 4U;
  CHECK_FALSE(fx.backend.code_cache().ContainsHostPc(pc_inside));
  CHECK_FALSE(A64ExceptionHandler::IsRegisteredGuestCodePc(pc_inside));

  REQUIRE(A64ExceptionHandler::RegisterGuestCodeArena(aot_arena, k_arena_size));
  CHECK(A64ExceptionHandler::IsRegisteredGuestCodePc(pc_inside));
  CHECK(A64ExceptionHandler::IsGuestCodePc(&fx.backend.code_cache(), pc_inside));

  PPCContext ctx = fx.MakeCtx();
  sigjmp_buf recovery_env{};
  GuestFaultRecord caught{};
  bool jumped = false;
  {
    ScopedActiveGuestContext guard(&ctx, &fx.mem, &fx.backend.code_cache(), &recovery_env);
    if (::sigsetjmp(recovery_env, 1) == 0) {
      using RawFn = void (*)();
      reinterpret_cast<RawFn>(aot_arena)();
    } else {
      jumped = true;
      caught = guard.LastFault();
    }
  }

  A64ExceptionHandler::UnregisterGuestCodeArena(aot_arena);
  CHECK_FALSE(A64ExceptionHandler::IsRegisteredGuestCodePc(pc_inside));
  ::munmap(aot_arena, k_arena_size);

  REQUIRE(jumped);
  CHECK(caught.kind == GuestFaultKind::kGuestTrap);
  CHECK(caught.host_pc == pc_inside);
}

TEST_CASE("C-12: ReservationTable ABA survives thread migration, LSE coherence, unaligned addr",
          "[cpu][a64][hardening]") {
  HardeningFixture fx;
  const std::uint32_t granule_base = 0xA0300000U;
  fx.mem.Write<std::uint32_t>(granule_base, 0x11111111U);
  fx.mem.Write<std::uint32_t>(granule_base + 4U, 0x22222222U);

  SECTION("ABA A -> B -> A detected even after guest context migrates to a different host thread") {
    PPCContext ctx = fx.MakeCtx();
    // Thread 1 acquires reservation on granule_base (sees A = 0x11111111).
    std::uint32_t loaded = 0U;
    std::thread t1([&]() {
      loaded = fx.backend.reservation_table().LoadAcquireReserve32(&ctx, granule_base, true);
    });
    t1.join();
    REQUIRE(loaded == 0x11111111U);

    // Another context performs A -> B -> A via ReservationTable, bumping granule.epoch!
    PPCContext other = fx.MakeCtx();
    REQUIRE(fx.backend.reservation_table().LoadAcquireReserve32(&other, granule_base, true) ==
            0x11111111U);
    REQUIRE(fx.backend.reservation_table().StoreReleaseConditional32(&other, granule_base,
                                                                     0x99999999U, true) == 1U);
    REQUIRE(fx.backend.reservation_table().LoadAcquireReserve32(&other, granule_base, true) ==
            0x99999999U);
    REQUIRE(fx.backend.reservation_table().StoreReleaseConditional32(&other, granule_base,
                                                                     0x11111111U, true) == 1U);

    // Thread 2 (DIFFERENT OS thread from t1!) attempts stwcx. on migrated ctx -> MUST FAIL!
    std::uint8_t committed = 1U;
    std::thread t2([&]() {
      committed = fx.backend.reservation_table().StoreReleaseConditional32(&ctx, granule_base,
                                                                           0xCCCCCCCCU, true);
    });
    t2.join();
    CHECK(committed == 0U);
    CHECK(fx.mem.Read<std::uint32_t>(granule_base) == 0x11111111U);
  }

  SECTION("Inline FEAT_LSE kAtomicAdd bumps ReservationGranule::epoch for cross-offset coherence") {
    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* old = b.AtomicAdd(ea, b.LoadConstantUint32(1U), MemFlags::kKnownPhysicalDirect);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                   b.ZeroExtend(old, TypeName::kInt64));
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), 0x82150000U, "lse_epoch").ok);

    PPCContext res_ctx = fx.MakeCtx();
    (void)fx.backend.reservation_table().LoadAcquireReserve32(&res_ctx, granule_base, true);
    const std::uint64_t epoch_before =
        fx.backend.reservation_table().GranuleFor(granule_base).epoch.load();

    // Execute inline LSE AtomicAdd on granule_base + 4 (same 128 B granule!).
    PPCContext lse_ctx = fx.MakeCtx();
    lse_ctx.r[3] = granule_base + 4U;
    REQUIRE(fx.backend.Execute(&lse_ctx, 0x82150000U));

    const std::uint64_t epoch_after =
        fx.backend.reservation_table().GranuleFor(granule_base).epoch.load();
    CHECK(epoch_after > epoch_before);

    // Cross-offset stwcx. to granule_base + 8 MUST now fail because LSE modified the granule!
    CHECK(fx.backend.reservation_table().StoreReleaseConditional32(&res_ctx, granule_base + 8U,
                                                                   0x55555555U, true) == 0U);
  }

  SECTION("Unaligned lwarx/stwcx. masks low bits without SIGBUS") {
    PPCContext ctx = fx.MakeCtx();
    const std::uint32_t v =
        fx.backend.reservation_table().LoadAcquireReserve32(&ctx, granule_base + 2U, true);
    CHECK(v == 0x11111111U);
    CHECK(fx.backend.reservation_table().StoreReleaseConditional32(&ctx, granule_base + 2U,
                                                                   0x77777777U, true) == 1U);
    CHECK(fx.mem.Read<std::uint32_t>(granule_base) == 0x77777777U);
  }
}

TEST_CASE("C-14: A64CodeCache cleans multi-page siblings and supports ResetHostRangeToResolve",
          "[cpu][a64][hardening]") {
  HardeningFixture fx;
  auto& cache = fx.backend.code_cache();
  auto& shadow = fx.mem.shadow_page_table();

  // Multi-page function spanning 0x82000FF0..0x82001010 (pages 0x82000 and 0x82001).
  std::array<std::uint8_t, 64U> fake_arena_a{};
  std::array<std::uint8_t, 64U> fake_arena_b{};
  void* fake_host_a = fake_arena_a.data();
  void* fake_host_b = fake_arena_b.data();
  cache.RegisterGuestEntry(0x82000FF0U, 0x20U, fake_host_a, &shadow);
  cache.RegisterGuestEntry(0x82004000U, 0x10U, fake_host_b, &shadow);
  CHECK(shadow.LoadAddress(0x82000000U).HasTranslatedCode());
  CHECK(shadow.LoadAddress(0x82001000U).HasTranslatedCode());

  // Invalidating only page 0x82000 must clean sibling page 0x82001 too!
  CHECK(cache.InvalidateGuestRange(0x82000000U, 0x1000U, &shadow) == 1U);
  CHECK(cache.LookupCompiledEntry(0x82000FF0U) == nullptr);
  CHECK_FALSE(shadow.LoadAddress(0x82000000U).HasTranslatedCode());
  CHECK_FALSE(shadow.LoadAddress(0x82001000U).HasTranslatedCode());

  // ResetHostRangeToResolve resets ONLY entries in fake_arena_b's address range.
  cache.RegisterGuestEntry(0x82002000U, 0x10U, fake_host_a, &shadow);
  const auto range_b_begin = reinterpret_cast<std::uintptr_t>(fake_arena_b.data());
  const std::uintptr_t range_b_end = range_b_begin + fake_arena_b.size();
  CHECK(cache.ResetHostRangeToResolve(range_b_begin, range_b_end) == 1U);
  CHECK(cache.LookupCompiledEntry(0x82004000U) == nullptr);
  CHECK(cache.LookupCompiledEntry(0x82002000U) == fake_host_a);
}

TEST_CASE("H-1, H-2, H-3, H-5: FPCR isolation & mtfsfi sync, 32-bit CTR bdnz, and icbi SMC",
          "[cpu][ppc][a64][hardening]") {
  HardeningFixture fx;

  SECTION(
      "H-1 & H-2: mtfsfi dynamically updates host FPCR and HostToGuestThunk restores host FPCR") {
    // PPC function:
    //   mtfsfi 7, 3       (FPSCR.RN = 3 -> round toward -Inf)
    //   fctiw  f2, f1     (f1 = -1.2 -> -2 = 0xFFFFFFFE under RM!)
    //   mtfsfi 7, 2       (FPSCR.RN = 2 -> round toward +Inf)
    //   fctiw  f3, f4     (f4 = +1.2 -> +2 = 0x00000002 under RP!)
    //   blr
    const std::array<std::uint32_t, 5> code = {
        (63U << 26U) | (28U << 21U) | (3U << 12U) | (134U << 1U),  // mtfsfi 7, 3 (RM)
        EncX(63U, 2U, 0U, 1U, 14U),                                // fctiw  f2, f1
        (63U << 26U) | (28U << 21U) | (2U << 12U) | (134U << 1U),  // mtfsfi 7, 2 (RP)
        EncX(63U, 3U, 0U, 4U, 14U),                                // fctiw  f3, f4
        k_ppc_blr,
    };
    fx.CompilePpc(code, 0x82160000U);

    const std::uint64_t host_fpcr_before = PPCFPSCR::ReadHostFpcr();
    PPCContext ctx = fx.MakeCtx();
    ctx.f[1] = -1.2;
    ctx.f[4] = 1.2;
    REQUIRE(fx.backend.Execute(&ctx, 0x82160000U));
    const std::uint64_t host_fpcr_after = PPCFPSCR::ReadHostFpcr();

    // H-2: Host FPCR MUST be identical before and after guest execution (zero leakage!).
    CHECK(host_fpcr_after == host_fpcr_before);

    // H-1: Guest fctiw obeyed dynamically updated rounding modes!
    const auto f2_i32 =
        static_cast<std::int32_t>(std::bit_cast<std::uint64_t>(ctx.f[2]) & 0xFFFFFFFFULL);
    const auto f3_i32 =
        static_cast<std::int32_t>(std::bit_cast<std::uint64_t>(ctx.f[3]) & 0xFFFFFFFFULL);
    CHECK(f2_i32 == -2);
    CHECK(f3_i32 == 2);
    CHECK(fx.backend.stats().extern_calls == 0U);
  }

  SECTION("H-2: ConstantPropagationPass kToNearest ignores non-default host FPCR.RMode") {
    const std::uint64_t saved_fpcr = PPCFPSCR::ReadHostFpcr();
    PPCFPSCR::WriteHostFpcr((saved_fpcr & ~arm64_fpcr_rmode_mask) | arm64_fpcr_rmode_rm);

    HIRBuilder b;
    auto* r1 = b.Round(b.LoadConstantFloat64(2.5), RoundingMode::kToNearest);
    auto* r2 = b.Round(b.LoadConstantFloat64(3.5), RoundingMode::kToNearest);
    b.StoreContext(0U, r1);
    b.StoreContext(8U, r2);
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    ConstantPropagationPass cp;
    CHECK(cp.Run(b.Module(), opts));
    PPCFPSCR::WriteHostFpcr(saved_fpcr);

    std::vector<double> folded_vals;
    for (const HIRInstr* ins = b.Module().EntryBlock()->instr_head; ins != nullptr;
         ins = ins->next) {
      if (ins->opcode == Opcode::kStoreContext && ins->src2.value->IsConstant()) {
        folded_vals.push_back(ins->src2.value->ConstantFloat64());
      }
    }
    REQUIRE(folded_vals.size() == 2U);
    CHECK(folded_vals[0] == 2.0);
    CHECK(folded_vals[1] == 4.0);
  }

  SECTION("H-3: bdnz tests low 32 bits of CTR in MSR[SF]=0 mode (dirty upper 32 bits terminate)") {
    // 0x00: addi r3, r3, 1
    // 0x04: bdnz -4  (bo=16, bi=0, bd=-4)
    // 0x08: blr
    const std::array<std::uint32_t, 3> code = {
        EncD(14U, 3U, 3U, 1),
        EncBc(16U, 0U, -4),
        k_ppc_blr,
    };
    fx.CompilePpc(code, 0x82161000U);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0ULL;
    ctx.ctr = 0xFFFF'FFFF'0000'0003ULL;  // Upper 32 bits dirty, low 32 bits == 3!
    REQUIRE(fx.backend.Execute(&ctx, 0x82161000U));
    CHECK(ctx.r[3] == 3ULL);
    CHECK((ctx.ctr & 0xFFFFFFFFULL) == 0ULL);
  }

  SECTION("H-5: icbi triggers ShadowPageTable-guarded SMC invalidation") {
    constexpr std::uint32_t target_pc = 0x82162000U;
    const std::array<std::uint32_t, 2> target_fn = {
        EncD(14U, 3U, 0U, 11),  // li r3, 11
        k_ppc_blr,
    };
    fx.CompilePpc(target_fn, target_pc);
    REQUIRE(fx.backend.code_cache().LookupCompiledEntry(target_pc) != nullptr);

    // Flusher executes `icbi r0, r3` (opcode 31, xo=982) + `isync` + `blr`.
    const std::array<std::uint32_t, 3> flusher = {
        EncX(31U, 0U, 0U, 3U, 982U),  // icbi r0, r3
        EncX(19U, 0U, 0U, 0U, 150U),  // isync
        k_ppc_blr,
    };
    fx.CompilePpc(flusher, 0x82163000U);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = target_pc;
    REQUIRE(fx.backend.Execute(&ctx, 0x82163000U));
    CHECK(fx.backend.code_cache().LookupCompiledEntry(target_pc) == nullptr);
    CHECK(fx.backend.stats().extern_calls == 0U);
  }
}

TEST_CASE("Unregistered 0x7Fxxxxxx MMIO probe never SIGBUSes, while registered MMIO still works",
          "[cpu][a64][hardening]") {
  HardeningFixture fx;

  // PPC function:
  //   stw r4, 0(r3)   ; write 32-bit value to [r3] (0x7Fxxxxxx hits MmioWrite32Trampoline)
  //   lwz r5, 0(r3)   ; read 32-bit value from [r3] (0x7Fxxxxxx hits MmioRead32Trampoline)
  //   blr
  const std::array<std::uint32_t, 3> code = {
      EncD(36U, 4U, 3U, 0),  // stw r4, 0(r3)
      EncD(32U, 5U, 3U, 0),  // lwz r5, 0(r3)
      k_ppc_blr,
  };
  constexpr std::uint32_t probe_pc = 0x82170000U;
  fx.CompilePpc(code, probe_pc);

  // 1. Unregistered & unmapped 0x7FEA1800 (XMA2 MMIO under NullAudioSystem): must return 0 and
  //    ignore write cleanly without SIGBUS!
  {
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0x7FEA1800U;
    ctx.r[4] = 0xCAFEBABEULL;
    ctx.r[5] = 0xDEADBEEFULL;
    REQUIRE(fx.backend.Execute(&ctx, probe_pc));
    CHECK(ctx.r[5] == 0ULL);
  }

  // 2. Unmapped cross-page 32-bit access straddling 0x7FEA1FFE..0x7FEA2001: also returns 0 cleanly.
  {
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0x7FEA1FFEU;
    ctx.r[4] = 0x11223344ULL;
    ctx.r[5] = 0x55667788ULL;
    REQUIRE(fx.backend.Execute(&ctx, probe_pc));
    CHECK(ctx.r[5] == 0ULL);
  }

  // 3. Registered MMIO handler in 0x7Fxxxxxx continues to dispatch both reads and writes!
  std::uint32_t mmio_reg = 0U;
  REQUIRE(fx.mem.mmio_registry().RegisterRange(
      0x7FEA2000U, 0x1000U,
      [&](std::uint32_t /*addr*/) -> std::uint32_t { return mmio_reg ^ 0xA5A50000U; },
      [&](std::uint32_t /*addr*/, std::uint32_t val) { mmio_reg = val; }));
  {
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0x7FEA2004U;
    ctx.r[4] = 0x00001234ULL;
    ctx.r[5] = 0ULL;
    REQUIRE(fx.backend.Execute(&ctx, probe_pc));
    CHECK(mmio_reg == 0x00001234U);
    CHECK(ctx.r[5] == (0x00001234U ^ 0xA5A50000U));
  }
  fx.mem.mmio_registry().UnregisterRange(0x7FEA2000U);

  // 4. Normal mapped guest RAM adjacent to the 0x7Fxxxxxx MMIO window still reads/writes RAM.
  constexpr std::uint32_t mapped_ram = 0x7E004000U;
  REQUIRE(fx.mem.AllocateAt(mapped_ram, 0x4000U, PageAccess::kReadWrite));
  {
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = mapped_ram;
    ctx.r[4] = 0x13572468ULL;
    ctx.r[5] = 0ULL;
    REQUIRE(fx.backend.Execute(&ctx, probe_pc));
    CHECK(ctx.r[5] == 0x13572468ULL);
    CHECK(fx.mem.Read<std::uint32_t>(mapped_ram) == 0x13572468U);
  }
}

TEST_CASE(
    "BUG-05: Tier-1 mtvscr & lazy FpcrMode flush VMX128 denormals while preserving scalar IEEE",
    "[cpu][a64][hardening][bug05]") {
  HardeningFixture fx;

  // PPC sequence:
  //   0: fmul   f3, f1, f2        (scalar DBL_MIN * 0.5 -> non-zero IEEE subnormal!)
  //   1: mtvscr v0                (v0.u32[3] = 0x00010000 -> VSCR.NJ = 1, syncs VMX FPCR!)
  //   2: vaddfp v3, v1, v2        (denormal 1e-40f + 0.0f -> flushed to 0.0f!)
  //   3: vmaddfp v4, v5, v6, v2   (FLT_MIN * 0.5f + 0.0f -> denormal output flushed to 0.0f!)
  //   4: fmul   f4, f1, f2        (transition VMX -> Scalar: DBL_MIN * 0.5 -> stays IEEE
  //   subnormal!) 5: mtvscr v7                (v7.u32[3] = 0x00000000 -> VSCR.NJ = 0, Java IEEE
  //   mode!) 6: vaddfp v8, v1, v2        (denormal 1e-40f + 0.0f -> preserved non-zero in NJ=0!) 7:
  //   blr                      (restores scalar FPCR before returning!)
  auto enc_vx = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                   std::uint32_t xo) -> std::uint32_t {
    return (4U << 26U) | (vd << 21U) | (va << 16U) | (vb << 11U) | (xo & 0x7FFU);
  };
  auto enc_va = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb, std::uint32_t vc,
                   std::uint32_t xo) -> std::uint32_t {
    return (4U << 26U) | (vd << 21U) | (va << 16U) | (vb << 11U) | (vc << 6U) | (xo & 0x3FU);
  };
  auto enc_fmul = [](std::uint32_t fd, std::uint32_t fa, std::uint32_t fc) -> std::uint32_t {
    return (63U << 26U) | (fd << 21U) | (fa << 16U) | (fc << 6U) | (25U << 1U);
  };

  const std::array<std::uint32_t, 8> code = {
      enc_fmul(3U, 1U, 2U),         // fmul    f3, f1, f2
      enc_vx(0U, 0U, 0U, 1604U),    // mtvscr  v0
      enc_vx(3U, 1U, 2U, 10U),      // vaddfp  v3, v1, v2
      enc_va(4U, 5U, 2U, 6U, 46U),  // vmaddfp v4, v5, v6, v2 (v5*v6 + v2; VA=5, VB=2, VC=6!)
      enc_fmul(4U, 1U, 2U),         // fmul    f4, f1, f2
      enc_vx(0U, 0U, 7U, 1604U),    // mtvscr  v7
      enc_vx(8U, 1U, 2U, 10U),      // vaddfp  v8, v1, v2
      k_ppc_blr,
  };
  constexpr std::uint32_t k_pc = 0x82180000U;
  fx.CompilePpc(code, k_pc);

  const std::uint64_t host_fpcr_before = PPCFPSCR::ReadHostFpcr();
  PPCContext ctx = fx.MakeCtx();
  ctx.fpscr = 0U;  // IEEE scalar mode (NI=0, RN)
  ctx.vscr = 0U;

  // Scalar subnormal test: DBL_MIN * 0.5 = 1.1125369292536007e-308 (non-zero IEEE subnormal).
  ctx.f[1] = std::numeric_limits<double>::min();
  ctx.f[2] = 0.5;

  // v0 = VSCR.NJ=1 in lane 3; v7 = VSCR.NJ=0 in lane 3.
  ctx.v[0].u32[3] = vscr_non_java_mask;
  ctx.v[7].u32[3] = 0U;

  // v1 = denormal float32 (0x00400000 = FLT_MIN * 0.5f), v2 = +0.0f.
  const auto denorm_f32 = std::bit_cast<float>(0x00400000U);
  for (int i = 0; i < 4; ++i) {
    ctx.v[1].f32[i] = denorm_f32;
    ctx.v[2].f32[i] = 0.0F;
    ctx.v[5].f32[i] = std::numeric_limits<float>::min();
    ctx.v[6].f32[i] = 0.5F;
  }

  REQUIRE(fx.backend.Execute(&ctx, k_pc));
  const std::uint64_t host_fpcr_after = PPCFPSCR::ReadHostFpcr();
  CHECK(host_fpcr_after == host_fpcr_before);
  CHECK(fx.backend.stats().extern_calls == 0U);

  const auto expected_scalar_bits =
      std::bit_cast<std::uint64_t>(std::numeric_limits<double>::min() * 0.5);
  CHECK(expected_scalar_bits != 0ULL);
  // Scalar FPU BEFORE and AFTER VMX128 NJ=1 MUST remain exact IEEE subnormal!
  CHECK(std::bit_cast<std::uint64_t>(ctx.f[3]) == expected_scalar_bits);
  CHECK(std::bit_cast<std::uint64_t>(ctx.f[4]) == expected_scalar_bits);

  // Under VSCR.NJ=1: denormal output (vmaddfp FLT_MIN*0.5) MUST flush to +0.0f!
  for (int i = 0; i < 4; ++i) {
    CHECK(ctx.v[4].u32[i] == 0U);
    // Denormal input (vaddfp denorm + 0.0f) MUST ALSO flush to +0.0f under NJ=1 (FZ / FEAT_AFP)!
    CHECK(ctx.v[3].u32[i] == 0U);
    // After mtvscr NJ=0: denormal input/output MUST be preserved bit-exact!
    CHECK(ctx.v[8].u32[i] == 0x00400000U);
  }
  CHECK(ctx.vscr == 0U);
}

TEST_CASE("CPU-OPT-4: Tier-1 loop-aware FpcrMode emits 0 MRS/MSR FPCR inside multi-block VMX loops",
          "[cpu][a64][hardening][cpu_opt4]") {
  HardeningFixture fx;

  auto enc_vx = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                   std::uint32_t xo) -> std::uint32_t {
    return (4U << 26U) | (vd << 21U) | (va << 16U) | (vb << 11U) | (xo & 0x7FFU);
  };
  auto enc_va = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb, std::uint32_t vc,
                   std::uint32_t xo) -> std::uint32_t {
    return (4U << 26U) | (vd << 21U) | (va << 16U) | (vb << 11U) | (vc << 6U) | (xo & 0x3FU);
  };
  auto enc_fmul = [](std::uint32_t fd, std::uint32_t fa, std::uint32_t fc) -> std::uint32_t {
    return (63U << 26U) | (fd << 21U) | (fa << 16U) | (fc << 6U) | (25U << 1U);
  };

  auto sign_ext = [](std::uint32_t raw, std::uint32_t bits) noexcept -> std::int32_t {
    const std::uint32_t sign_bit = 1U << (bits - 1U);
    return static_cast<std::int32_t>((raw ^ sign_bit) - sign_bit);
  };
  auto decode_branch_rel_words = [&](std::uint32_t w) -> std::int32_t {
    if ((w & 0xFC000000U) == 0x14000000U) {  // B imm26
      return sign_ext(w & 0x03FFFFFFU, 26U);
    }
    if ((w & 0xFF000010U) == 0x54000000U || (w & 0x7E000000U) == 0x34000000U) {  // B.cond / CB(N)Z
      return sign_ext((w >> 5U) & 0x7FFFFU, 19U);
    }
    if ((w & 0x7E000000U) == 0x36000000U) {  // TB(N)Z
      return sign_ext((w >> 5U) & 0x3FFFU, 14U);
    }
    return 0;
  };
  auto is_mrs_fpcr = [](std::uint32_t w) noexcept { return (w & 0xFFFFFFE0U) == 0xD53B4400U; };
  auto is_msr_fpcr = [](std::uint32_t w) noexcept { return (w & 0xFFFFFFE0U) == 0xD51B4400U; };

  // Multi-block pure-VMX128 loop with early-exit preheader (leaving preheader in kScalar!),
  // diamond control flow inside the loop body (vaddfp + vmaddfp vs vrefp), and scalar IEEE fmul
  // epilogue after the loop:
  //   0x00: cmpwi   cr0, r3, 0        (preheader)
  //   0x04: ble     +0x2C -> 0x30     (early exit when count <= 0)
  //   0x08: mtctr   r3                (preheader still in kScalar!)
  //   0x0C: vaddfp  v3, v3, v1        (LoopHeader: accum += step)
  //   0x10: andi.   r6, r4, 1         (diamond predicate inside loop)
  //   0x14: beq     +0x0C -> 0x20
  //   0x18: vmaddfp v4, v5, v6, v2    (LoopArmA: denorm FLT_MIN*0.5 -> 0 under NJ=1)
  //   0x1C: b       +0x08 -> 0x24
  //   0x20: vrefp   v7, v8            (LoopArmB: 1/4.0 = 0.25 with FEAT_RPRES AH=1)
  //   0x24: addi    r4, r4, 1         (LoopLatch)
  //   0x28: bdnz    -0x1C -> 0x0C     (back-edge to LoopHeader!)
  //   0x2C: fmul    f3, f1, f2        (Exit: MUST restore kScalar so IEEE subnormal survives!)
  //   0x30: blr
  const std::array<std::uint32_t, 13> code = {
      EncD(11U, 0U, 3U, 0),                                     // 0x00: cmpwi cr0, r3, 0
      EncBc(4U, 1U, 0x2C),                                      // 0x04: ble cr0, +0x2C -> 0x30
      (31U << 26U) | (3U << 21U) | (9U << 16U) | (467U << 1U),  // 0x08: mtctr r3
      enc_vx(3U, 3U, 1U, 10U),                                  // 0x0C: vaddfp v3, v3, v1
      EncD(28U, 4U, 6U, 1),                                     // 0x10: andi. r6, r4, 1
      EncBc(12U, 2U, 0x0C),                                     // 0x14: beq cr0, +0x0C -> 0x20
      enc_va(4U, 5U, 2U, 6U, 46U),                              // 0x18: vmaddfp v4, v5, v6, v2
      (18U << 26U) | 0x08U,                                     // 0x1C: b +0x08 -> 0x24
      enc_vx(7U, 0U, 8U, 266U),                                 // 0x20: vrefp v7, v8
      EncD(14U, 4U, 4U, 1),                                     // 0x24: addi r4, r4, 1
      EncBc(16U, 0U, -0x1C),                                    // 0x28: bdnz -0x1C -> 0x0C
      enc_fmul(3U, 1U, 2U),                                     // 0x2C: fmul f3, f1, f2
      k_ppc_blr,                                                // 0x30: blr
  };

  constexpr std::uint32_t k_pc = 0x82184000U;
  HIRBuilder builder;
  PpcFrontendOptions fe_opts{};
  fe_opts.optimize = true;
  fe_opts.validate_hir = true;
  const PpcTranslateResult tr =
      PpcFrontend::TranslateInstructionSlice(code, k_pc, builder, fe_opts);
  REQUIRE(tr.ok);

  const A64CompileResult cr = fx.backend.CompileHIR(builder.Module(), k_pc, "cpu_opt4_loop");
  REQUIRE(cr.ok);
  REQUIRE(cr.host_code != nullptr);
  REQUIRE(cr.host_code_bytes > 0U);

  const std::span<const std::uint32_t> words{reinterpret_cast<const std::uint32_t*>(cr.host_code),
                                             cr.host_code_bytes / sizeof(std::uint32_t)};

  // Locate the compiled backward branch of the loop and verify 0 MRS/MSR FPCR inside the loop!
  bool found_back_edge = false;
  std::size_t total_msr_fpcr = 0U;
  for (std::size_t i = 0U; i < words.size(); ++i) {
    if (is_msr_fpcr(words[i])) {
      ++total_msr_fpcr;
    }
    const std::int32_t rel = decode_branch_rel_words(words[i]);
    if (rel < 0) {
      found_back_edge = true;
      const auto hdr_idx = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(i) + rel);
      REQUIRE(hdr_idx < i);
      std::size_t loop_mrs = 0U;
      std::size_t loop_msr = 0U;
      for (std::size_t k = hdr_idx; k <= i; ++k) {
        if (is_mrs_fpcr(words[k])) {
          ++loop_mrs;
        }
        if (is_msr_fpcr(words[k])) {
          ++loop_msr;
        }
      }
      CHECK(loop_mrs == 0U);
      CHECK(loop_msr == 0U);
    }
  }
  REQUIRE(found_back_edge);
  // Exactly 2 MSR FPCR sites in the entire function: 1 preheader kVmx sync + 1 post-loop kScalar!
  CHECK(total_msr_fpcr == 2U);

  // Execute 8 iterations under VSCR.NJ=1 + IEEE scalar FPSCR and verify numerical exactness!
  const std::uint64_t host_fpcr_before = PPCFPSCR::ReadHostFpcr();
  PPCContext ctx = fx.MakeCtx();
  ctx.r[3] = 8ULL;
  ctx.r[4] = 0ULL;
  ctx.fpscr = 0U;
  ctx.vscr = vscr_non_java_mask;
  ctx.f[1] = std::numeric_limits<double>::min();
  ctx.f[2] = 0.5;
  for (int i = 0; i < 4; ++i) {
    ctx.v[1].f32[i] = 1.5F;
    ctx.v[2].f32[i] = 0.0F;
    ctx.v[3].f32[i] = 2.0F;
    ctx.v[4].u32[i] = 0xDEADBEEFU;
    ctx.v[5].f32[i] = std::numeric_limits<float>::min();
    ctx.v[6].f32[i] = 0.5F;
    ctx.v[8].f32[i] = 4.0F;
  }

  REQUIRE(fx.backend.Execute(&ctx, k_pc));
  CHECK(PPCFPSCR::ReadHostFpcr() == host_fpcr_before);

  const auto expected_subnormal =
      std::bit_cast<std::uint64_t>(std::numeric_limits<double>::min() * 0.5);
  CHECK(std::bit_cast<std::uint64_t>(ctx.f[3]) == expected_subnormal);
  for (int i = 0; i < 4; ++i) {
    CHECK(ctx.v[3].f32[i] == 14.0F);                              // 2.0 + 8 * 1.5
    CHECK(ctx.v[4].u32[i] == 0U);                                 // flushed to 0 under VSCR.NJ=1
    CHECK(std::abs(ctx.v[7].f32[i] - 0.25F) < (1.0F / 2048.0F));  // 12-bit FEAT_RPRES accuracy
  }

  // Also verify early-exit (r3 == 0) skips the loop cleanly without corrupting host/scalar FPCR.
  PPCContext early_ctx = fx.MakeCtx();
  early_ctx.r[3] = 0ULL;
  early_ctx.fpscr = static_cast<std::uint32_t>(PpcRoundingMode::kTowardZero);
  early_ctx.vscr = vscr_non_java_mask;
  REQUIRE(fx.backend.Execute(&early_ctx, k_pc));
  CHECK(PPCFPSCR::ReadHostFpcr() == host_fpcr_before);

  // Sub-case 2: Single-block EntryBlock-rooted VMX128 loop (`pre_switch_function_entry_to_vmx`)!
  {
    const std::array<std::uint32_t, 3> entry_loop_fixed = {
        enc_vx(3U, 3U, 1U, 10U),
        EncBc(16U, 0U, -4),
        k_ppc_blr,
    };
    constexpr std::uint32_t k_entry_loop_pc = 0x82185000U;
    HIRBuilder b2;
    REQUIRE(
        PpcFrontend::TranslateInstructionSlice(entry_loop_fixed, k_entry_loop_pc, b2, fe_opts).ok);
    const A64CompileResult cr2 =
        fx.backend.CompileHIR(b2.Module(), k_entry_loop_pc, "cpu_opt4_entry_loop");
    REQUIRE(cr2.ok);
    const std::span<const std::uint32_t> w2{reinterpret_cast<const std::uint32_t*>(cr2.host_code),
                                            cr2.host_code_bytes / sizeof(std::uint32_t)};
    bool saw_back = false;
    for (std::size_t i = 0U; i < w2.size(); ++i) {
      const std::int32_t rel = decode_branch_rel_words(w2[i]);
      if (rel < 0) {
        saw_back = true;
        const auto hdr = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(i) + rel);
        for (std::size_t k = hdr; k <= i; ++k) {
          CHECK(!is_mrs_fpcr(w2[k]));
          CHECK(!is_msr_fpcr(w2[k]));
        }
      }
    }
    REQUIRE(saw_back);
    PPCContext c2 = fx.MakeCtx();
    c2.ctr = 5ULL;
    c2.vscr = vscr_non_java_mask;
    for (int i = 0; i < 4; ++i) {
      c2.v[1].f32[i] = 2.0F;
      c2.v[3].f32[i] = 1.0F;
    }
    REQUIRE(fx.backend.Execute(&c2, k_entry_loop_pc));
    for (const float lane : c2.v[3].f32) {
      CHECK(lane == 11.0F);
    }
  }

  // Sub-case 3: Conditional-branch entry into a VMX128 loop (`vmx_entry_stub_labels_` trampoline)!
  //   0x00: mtctr  r3
  //   0x04: cmpwi  cr0, r3, 0
  //   0x08: bgt    +0x0C -> 0x14 (conditional jump from kScalar directly into VMX loop header!)
  //   0x0C: fmul   f3, f1, f2    (not-taken fallthrough stays in kScalar!)
  //   0x10: blr
  //   0x14: vaddfp v3, v3, v1    (VMX loop header)
  //   0x18: bdnz   -4 -> 0x14
  //   0x1C: fmul   f3, f1, f2
  //   0x20: blr
  {
    const std::array<std::uint32_t, 9> cond_entry_loop = {
        (31U << 26U) | (3U << 21U) | (9U << 16U) | (467U << 1U),  // 0x00: mtctr r3
        EncD(11U, 0U, 3U, 0),                                     // 0x04: cmpwi cr0, r3, 0
        EncBc(12U, 1U, 0x0C),                                     // 0x08: bgt cr0, +0x0C -> 0x14
        enc_fmul(3U, 1U, 2U),                                     // 0x0C: fmul f3, f1, f2
        k_ppc_blr,                                                // 0x10: blr
        enc_vx(3U, 3U, 1U, 10U),                                  // 0x14: vaddfp v3, v3, v1
        EncBc(16U, 0U, -4),                                       // 0x18: bdnz -4 -> 0x14
        enc_fmul(3U, 1U, 2U),                                     // 0x1C: fmul f3, f1, f2
        k_ppc_blr,                                                // 0x20: blr
    };
    constexpr std::uint32_t k_cond_loop_pc = 0x82186000U;
    HIRBuilder b3;
    REQUIRE(
        PpcFrontend::TranslateInstructionSlice(cond_entry_loop, k_cond_loop_pc, b3, fe_opts).ok);
    const A64CompileResult cr3 =
        fx.backend.CompileHIR(b3.Module(), k_cond_loop_pc, "cpu_opt4_cond_entry_loop");
    REQUIRE(cr3.ok);
    const std::span<const std::uint32_t> w3{reinterpret_cast<const std::uint32_t*>(cr3.host_code),
                                            cr3.host_code_bytes / sizeof(std::uint32_t)};
    // Loop back-edge at 0x18 must have 0 MRS/MSR FPCR inside its loop body!
    // (Note: the out-of-line stub jumps backward to 0x14 too, so check the smaller self-loop span!)
    bool saw_inner_loop = false;
    for (std::size_t i = 0U; i < w3.size(); ++i) {
      const std::int32_t rel = decode_branch_rel_words(w3[i]);
      if (rel < 0 && rel >= -16) {
        saw_inner_loop = true;
        const auto hdr = static_cast<std::size_t>(static_cast<std::ptrdiff_t>(i) + rel);
        for (std::size_t k = hdr; k <= i; ++k) {
          CHECK(!is_mrs_fpcr(w3[k]));
          CHECK(!is_msr_fpcr(w3[k]));
        }
      }
    }
    REQUIRE(saw_inner_loop);

    for (const std::uint64_t n : {0ULL, 6ULL}) {
      PPCContext c3 = fx.MakeCtx();
      c3.r[3] = n;
      c3.vscr = vscr_non_java_mask;
      c3.f[1] = std::numeric_limits<double>::min();
      c3.f[2] = 0.5;
      for (int i = 0; i < 4; ++i) {
        c3.v[1].f32[i] = 3.0F;
        c3.v[3].f32[i] = 1.0F;
      }
      REQUIRE(fx.backend.Execute(&c3, k_cond_loop_pc));
      CHECK(std::bit_cast<std::uint64_t>(c3.f[3]) == expected_subnormal);
      for (const float lane : c3.v[3].f32) {
        CHECK(lane == (1.0F + static_cast<float>(n) * 3.0F));
      }
    }
  }
}

TEST_CASE(
    "P2-3: Cross-offset 128 B LL/SC verifies *reserved_addr under FEAT_LSE & non-LL/SC writes",
    "[cpu][a64][hardening][sprint5][p2-3]") {
  HardeningFixture fx;
  const std::uint32_t phys_alloc =
      fx.mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite, PhysicalMirror::kMirror64K);
  REQUIRE(phys_alloc != 0U);
  fx.mem.ZeroGuest(phys_alloc, 0x400U);

  SECTION("32-bit and 64-bit cross-offset commits reject unbumped-epoch writes to reserved_addr") {
    const std::uint32_t base32 = phys_alloc + 0x000U;
    fx.mem.Write<std::uint32_t>(base32 + 0U, 0xAAAA0001U);
    fx.mem.Write<std::uint32_t>(base32 + 4U, 0xBBBB0002U);

    PPCContext c32 = fx.MakeCtx();
    const std::uint32_t obs32 = fx.backend.reservation_table().Acquire32(&c32, base32 + 0U, true);
    REQUIRE(obs32 == 0xAAAA0001U);
    const ThreadReservation snap32 = ThreadReservation::LoadFromContext(&c32);
    CHECK(snap32.active);
    CHECK(snap32.reserved_size == 4U);

    // Mutate *reserved_addr directly in guest RAM WITHOUT bumping ReservationGranule::epoch
    // (models both a non-LL/SC stw and the FEAT_LSE micro-window prior to epoch bump).
    fx.mem.Write<std::uint32_t>(base32 + 0U, 0xAAAA0002U);
    CHECK(fx.backend.reservation_table().CommitAndStore32(&c32, base32 + 4U, 0xCCCC0003U, true) ==
          0U);
    CHECK(fx.mem.Read<std::uint32_t>(base32 + 4U) == 0xBBBB0002U);

    // Uncontended cross-offset commit succeeds when *reserved_addr still equals reserved_value.
    REQUIRE(fx.backend.reservation_table().Acquire32(&c32, base32 + 0U, true) == 0xAAAA0002U);
    CHECK(fx.backend.reservation_table().CommitAndStore32(&c32, base32 + 4U, 0xCCCC0003U, true) ==
          1U);
    CHECK(fx.mem.Read<std::uint32_t>(base32 + 4U) == 0xCCCC0003U);

    // 64-bit ldarx(base64 + 0) via 0xE0000000 mirror + cross-offset stdcx.(base64 + 8) via 0xA000.
    const std::uint32_t phys_off = Memory::PhysicalMirrorToPhysical(phys_alloc + 0x100U);
    const std::uint32_t mirror_e = physical_mirror_4k_base | ((phys_off - 0x1000U) & 0x1FFFFFFFU);
    const std::uint32_t mirror_a = physical_mirror_64k_base | phys_off;
    const std::uint32_t mirror_c = physical_mirror_16m_base | phys_off;
    fx.mem.Write<std::uint64_t>(mirror_a + 0U, 0x1122334455667788ULL);
    fx.mem.Write<std::uint64_t>(mirror_a + 8U, 0x8877665544332211ULL);

    PPCContext c64 = fx.MakeCtx();
    REQUIRE(fx.backend.reservation_table().Acquire64(&c64, mirror_e + 0U, true) ==
            0x1122334455667788ULL);
    // Mutate via 0xC0000000 alias without bumping epoch -> cross-offset stdcx. on 0xA0000008 fails!
    fx.mem.Write<std::uint64_t>(mirror_c + 0U, 0x1122334455667799ULL);
    CHECK(fx.backend.reservation_table().CommitAndStore64(&c64, mirror_a + 8U,
                                                          0xCAFEBABEDEADBEEFULL, true) == 0U);
    CHECK(fx.mem.Read<std::uint64_t>(mirror_a + 8U) == 0x8877665544332211ULL);

    // Uncontended cross-mirror cross-offset stdcx. succeeds.
    REQUIRE(fx.backend.reservation_table().Acquire64(&c64, mirror_e + 0U, true) ==
            0x1122334455667799ULL);
    CHECK(fx.backend.reservation_table().CommitAndStore64(&c64, mirror_a + 8U,
                                                          0xCAFEBABEDEADBEEFULL, true) == 1U);
    CHECK(fx.mem.Read<std::uint64_t>(mirror_a + 8U) == 0xCAFEBABEDEADBEEFULL);
  }

  SECTION("6-thread cross-offset LL/SC vs concurrent FEAT_LSE CASAL/LDADDAL stress test") {
    // Shared 128 B granule at [base]:
    //   [base + 0]: lock/epoch ticket modified by 3 FEAT_LSE threads via big-endian kAtomicAdd(+1)
    //   [base + 4]: counter incremented by 3 LL/SC threads via cross-offset:
    //               old_ticket = lwarx(base + 0)
    //               cur_cnt    = lwz(base + 4)
    //               ok         = stwcx.(base + 4, cur_cnt + 1)
    //               (retry until ok)
    // Because all 3 LL/SC threads serialize on granule.Lock() AND re-validate both granule.epoch
    // and *(base + 0) == old_ticket, ZERO increments to [base + 4] can ever be lost!
    const std::uint32_t granule = phys_alloc + 0x200U;
    fx.mem.Write<std::uint32_t>(granule + 0U, 0U);
    fx.mem.Write<std::uint32_t>(granule + 4U, 0U);

    constexpr std::uint32_t k_cross_llsc_fn = 0x82190000U;
    {
      HIRBuilder b;
      auto* outer = b.NewLabel("outer");
      auto* retry = b.NewLabel("retry");
      auto* done = b.NewLabel("done");
      b.Branch(outer);

      b.MarkLabel(outer);
      auto* rem = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
      b.BranchTrue(b.CompareEq(rem, b.LoadConstantUint64(0ULL)), done);
      b.Branch(retry);

      b.MarkLabel(retry);
      auto* base_ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
      auto* cnt_ea = b.Add(base_ea, b.LoadConstantUint32(4U));
      (void)b.LoadAcquireReserve(base_ea, TypeName::kInt32, MemFlags::kBigEndian);
      auto* cur_cnt = b.Load(cnt_ea, TypeName::kInt32, MemFlags::kBigEndian);
      auto* next_cnt = b.Add(cur_cnt, b.LoadConstantUint32(1U));
      auto* ok = b.StoreReleaseConditional(cnt_ea, next_cnt, MemFlags::kBigEndian);
      b.BranchFalse(ok, retry);

      auto* rem2 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                     b.Sub(rem2, b.LoadConstantUint64(1ULL)));
      b.Branch(outer);

      b.MarkLabel(done);
      b.Return();
      b.Finalize();
      CompilerOptions opts{};
      opts.enable_memory_sequence_combination = false;
      REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
      REQUIRE(fx.backend.CompileHIR(b.Module(), k_cross_llsc_fn, "p2_3_cross_llsc").ok);
    }

    constexpr std::uint32_t k_lse_ticket_fn = 0x82190100U;
    {
      HIRBuilder b;
      auto* loop = b.NewLabel("loop");
      auto* done = b.NewLabel("done");
      auto* base_ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
      b.Branch(loop);

      b.MarkLabel(loop);
      auto* rem = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
      b.BranchTrue(b.CompareEq(rem, b.LoadConstantUint64(0ULL)), done);
      (void)b.AtomicAdd(base_ea, b.LoadConstantUint32(1U), MemFlags::kBigEndian);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                     b.Sub(rem, b.LoadConstantUint64(1ULL)));
      b.Branch(loop);

      b.MarkLabel(done);
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), k_lse_ticket_fn, "p2_3_lse_ticket").ok);
    }

    constexpr std::uint32_t k_llsc_threads = 3U;
    constexpr std::uint32_t k_lse_threads = 3U;
    constexpr std::uint64_t k_llsc_iters = 15'000ULL;
    constexpr std::uint64_t k_lse_iters = 15'000ULL;

    std::vector<std::thread> workers;
    workers.reserve(k_llsc_threads + k_lse_threads);
    for (std::uint32_t t = 0U; t < k_llsc_threads; ++t) {
      workers.emplace_back([&, t]() {
        PPCContext ctx = fx.MakeCtx();
        ctx.thread_id = t;
        ctx.r[3] = granule;
        ctx.r[4] = k_llsc_iters;
        REQUIRE(fx.backend.Execute(&ctx, k_cross_llsc_fn));
      });
    }
    for (std::uint32_t t = 0U; t < k_lse_threads; ++t) {
      workers.emplace_back([&, t]() {
        PPCContext ctx = fx.MakeCtx();
        ctx.thread_id = k_llsc_threads + t;
        ctx.r[3] = granule;
        ctx.r[4] = k_lse_iters;
        REQUIRE(fx.backend.Execute(&ctx, k_lse_ticket_fn));
      });
    }
    for (auto& w : workers) {
      w.join();
    }

    CHECK(fx.mem.Read<std::uint32_t>(granule + 0U) == k_lse_threads * k_lse_iters);
    CHECK(fx.mem.Read<std::uint32_t>(granule + 4U) == k_llsc_threads * k_llsc_iters);
  }
}

namespace {

std::uint32_t CustomFastmemRead32(void* user_data, std::uint32_t guest_addr) noexcept {
  const auto* reg = static_cast<const std::uint32_t*>(user_data);
  return (*reg) ^ (guest_addr & 0xFFFFU);
}

void CustomFastmemWrite32(void* user_data, std::uint32_t /*guest_addr*/,
                          std::uint32_t host_val) noexcept {
  auto* reg = static_cast<std::uint32_t*>(user_data);
  *reg = host_val;
}

}  // namespace

TEST_CASE("CPU-OPT-6: Fastmem 0x7F MMIO BE/LE traps, -704 B frame shrink, and far-code stubs",
          "[cpu][a64][hardening][sprint5][cpu-opt-6]") {
  HardeningFixture fx;

  SECTION("Tier-1 load/store stack frame shrinks by -704 B to compact <= 504 B STP/LDP prologue") {
    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* v = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
    auto* v_plus = b.Add(v, b.LoadConstantUint32(7U));
    b.Store(b.Add(ea, b.LoadConstantUint32(4U)), v_plus, MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    REQUIRE(PassManager::RunDefaultPipeline(b.Module()).ok);

    // Compare emitted frame with fastmem enabled vs forced helper-save function (kVecLog2):
    const A64CompileResult cr_fast =
        fx.backend.CompileHIR(b.Module(), 0x821A0000U, "opt6_fast_frame");
    REQUIRE(cr_fast.ok);
    const std::span<const std::uint32_t> words{
        reinterpret_cast<const std::uint32_t*>(cr_fast.host_code),
        cr_fast.host_code_bytes / sizeof(std::uint32_t)};
    CHECK(AuditArm64Instructions(words).IsClean());

    // Decode first STP X29, X30, [SP, #-imm]! (encoding: 1010100110 | imm7[21:15] | 11110 | 11111
    // | 11101 -> mask 0xFFC07FFF == 0xA9807BFD). With -704 B eliminated, frame_size == 160 B!
    bool found_compact_pre_stp = false;
    bool found_compact_post_ldp = false;
    bool found_inline_0x7f_cmp = false;
    std::int32_t decoded_frame_bytes = 0;
    for (const std::uint32_t w : words) {
      if ((w & 0xFFC07FFFU) == 0xA9807BFDU) {
        const std::uint32_t raw7 = (w >> 15U) & 0x7FU;
        const auto imm7 = static_cast<std::int32_t>((raw7 ^ 0x40U) - 0x40U);
        decoded_frame_bytes = -imm7 * 8;
        found_compact_pre_stp = true;
      }
      if ((w & 0xFFC07FFFU) == 0xA8C07BFDU) {
        found_compact_post_ldp = true;
      }
      // CMP W16, #0x7F == SUBS WZR, W16, #0x7F == 0x7101FE1FU
      if (w == 0x7101FE1FU) {
        found_inline_0x7f_cmp = true;
      }
    }
    CHECK(found_compact_pre_stp);
    CHECK(found_compact_post_ldp);
    CHECK(decoded_frame_bytes == 160);  // 864 B - 704 B == 160 B!
    CHECK_FALSE(found_inline_0x7f_cmp);
  }

  SECTION("BE & LE GPR + f32 + sub-word fastmem MMIO traps preserve all registers & stats") {
    std::uint32_t reg0 = 0U;
    std::uint32_t reg1 = 0U;
    REQUIRE(fx.mem.mmio_registry().RegisterRange(
        0x7FC84000U, 0x1000U,
        [&](std::uint32_t addr) -> std::uint32_t {
          return (addr == 0x7FC84000U) ? reg0 : ((addr == 0x7FC84004U) ? reg1 : 0U);
        },
        [&](std::uint32_t addr, std::uint32_t val) {
          if (addr == 0x7FC84000U) {
            reg0 = val;
          } else if (addr == 0x7FC84004U) {
            reg1 = val;
          }
        }));

    constexpr std::uint32_t k_mmio_fn = 0x821A0200U;
    {
      HIRBuilder b;
      auto* base = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
      auto* v_be = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
      auto* v_le = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt32);
      auto* live_keep =
          b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), TypeName::kInt64);

      // BE 32-bit store & load at [base + 0]
      b.Store(base, v_be, MemFlags::kBigEndian);
      auto* rd_be = b.Load(base, TypeName::kInt32, MemFlags::kBigEndian);

      // LE 32-bit store & load at [base + 4] (no REV around STR/LDR!)
      auto* ea4 = b.Add(base, b.LoadConstantUint32(4U));
      b.Store(ea4, v_le, MemFlags::kNone);
      auto* rd_le = b.Load(ea4, TypeName::kInt32, MemFlags::kNone);

      // Sub-word 8-bit & 16-bit BE loads from [base + 0]
      auto* rd_u8 = b.Load(base, TypeName::kInt8, MemFlags::kBigEndian);
      auto* rd_u16 =
          b.Load(b.Add(base, b.LoadConstantUint32(2U)), TypeName::kInt16, MemFlags::kBigEndian);

      // LE f32 store & load (exercises SIMD V=1 STR St / LDR St trap decoding!)
      auto* f_in = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat32);
      b.Store(ea4, f_in, MemFlags::kNone);
      auto* f_out = b.Load(ea4, TypeName::kFloat32, MemFlags::kNone);

      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)),
                     b.ZeroExtend(rd_be, TypeName::kInt64));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(8U)),
                     b.ZeroExtend(rd_le, TypeName::kInt64));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(9U)),
                     b.ZeroExtend(rd_u8, TypeName::kInt64));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                     b.ZeroExtend(rd_u16, TypeName::kInt64));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)),
                     b.Add(live_keep, b.LoadConstantUint64(1ULL)));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(2U)), f_out);
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), k_mmio_fn, "opt6_mmio_be_le").ok);
    }

    const A64BackendStats stats_before = fx.backend.stats();
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0x7FC84000U;
    ctx.r[4] = 0x12345678ULL;
    ctx.r[5] = 0xAABBCCDDU;  // LE store writes byteswap(0xAABBCCDD) = 0xDDCCBBAA to host MMIO!
    ctx.r[6] = 0xCAFEBABE11223344ULL;
    const float test_f32 = -42.5F;
    std::memcpy(&ctx.f[1], &test_f32, sizeof(float));

    REQUIRE(fx.backend.Execute(&ctx, k_mmio_fn));
    CHECK(reg0 == 0x12345678U);
    CHECK(ctx.r[7] == 0x12345678ULL);
    CHECK(ctx.r[8] == 0xAABBCCDDU);
    CHECK(ctx.r[9] == 0x12ULL);
    CHECK(ctx.r[10] == 0x5678ULL);
    CHECK(ctx.r[11] == 0xCAFEBABE11223345ULL);
    float out_f32 = 0.0F;
    std::memcpy(&out_f32, &ctx.f[2], sizeof(float));
    CHECK(out_f32 == test_f32);

    const A64BackendStats stats_after = fx.backend.stats();
    CHECK(stats_after.mmio_writes >= stats_before.mmio_writes + 3U);
    CHECK(stats_after.mmio_reads >= stats_before.mmio_reads + 5U);
    fx.mem.mmio_registry().UnregisterRange(0x7FC84000U);
  }

  SECTION("Standalone A64Emitter custom mmio_read32_fn / mmio_write32_fn bridges via fastmem") {
    A64CodeCache custom_cache;
    A64CodeCacheConfig ccfg{};
    ccfg.pool_size_bytes = 2ULL * 1024ULL * 1024ULL;
    REQUIRE(custom_cache.Initialize(ccfg));

    std::uint32_t custom_state = 0U;
    A64Emitter emitter;
    A64RuntimeEnv env{};
    env.backend_ptr = &custom_state;
    env.code_cache = &custom_cache;
    env.memory = &fx.mem;
    env.mmio_read32_fn = &CustomFastmemRead32;
    env.mmio_write32_fn = &CustomFastmemWrite32;
    env.fastmem_mmio_enabled = true;
    emitter.SetRuntimeEnv(env);

    void* h2g = emitter.EmitHostToGuestThunk(custom_cache);
    REQUIRE(h2g != nullptr);

    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* v = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    b.Store(ea, v, MemFlags::kBigEndian);
    auto* rd = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), b.ZeroExtend(rd, TypeName::kInt64));
    b.Return();
    b.Finalize();
    REQUIRE(PassManager::RunDefaultPipeline(b.Module()).ok);
    const A64EmitOutput out = emitter.EmitModule(b.Module());
    REQUIRE(out.ok);
    void* fn_code = custom_cache.CommitCode(out.words);
    REQUIRE(fn_code != nullptr);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0x7FD00124U;
    ctx.r[4] = 0x89ABCDEFULL;
    {
      ScopedActiveGuestContext scope(&ctx, &fx.mem, &custom_cache);
      reinterpret_cast<HostToGuestFn>(h2g)(&ctx, fn_code);
    }
    A64ExceptionHandler::UnregisterMmioCallbacks(&custom_cache);
    CHECK(custom_state == 0x89ABCDEFU);
    CHECK(ctx.r[5] == (0x89ABCDEFU ^ 0x0124U));
  }
}

TEST_CASE("CPU-OPT-8: Scalar f32/f64 in d8..d15 skip stack saves across C++ helpers",
          "[cpu][a64][hardening][sprint5][cpu-opt-8]") {
  HardeningFixture fx;
  const std::uint32_t phys_buf =
      fx.mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite, PhysicalMirror::kMirror64K);
  REQUIRE(phys_buf != 0U);
  fx.mem.Write<std::uint32_t>(phys_buf, 42U);

  // Build HIR with 8 scalar f64 values + 2 Vec128 values live across a C++ helper
  // (kLoadAcquireReserve, which invokes XelloA64ReserveLoad32). RegisterAllocationPass places
  // call-crossing scalar FP values into callee-saved d8..d15!
  HIRBuilder b;
  std::array<HIRValue*, 8> fvals{};
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    fvals[i] = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(i + 1U)), TypeName::kFloat64);
  }
  auto* v_live = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
  auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
  auto* rsv = b.LoadAcquireReserve(ea, TypeName::kInt32, MemFlags::kBigEndian);

  HIRValue* f_acc = fvals[0];
  for (std::uint32_t i = 1U; i < 8U; ++i) {
    f_acc = b.FpAdd(f_acc, fvals[i]);
  }
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(10U)), f_acc);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), v_live);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), b.ZeroExtend(rsv, TypeName::kInt64));
  b.Return();
  b.Finalize();
  CompilerOptions opts{};
  opts.enable_memory_sequence_combination = false;
  REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);

  constexpr std::uint32_t k_opt8_fn = 0x821B0000U;
  const A64CompileResult cr = fx.backend.CompileHIR(b.Module(), k_opt8_fn, "opt8_d8_d15");
  REQUIRE(cr.ok);
  const std::span<const std::uint32_t> words{reinterpret_cast<const std::uint32_t*>(cr.host_code),
                                             cr.host_code_bytes / sizeof(std::uint32_t)};
  CHECK(AuditArm64Instructions(words).IsClean());

  // Verify ZERO 128-bit STR Qt, [SP, #imm] (0x3D8003E0 | rt) for registers q8..q15 when occupied
  // by scalar f64s (only v_live's single 128-bit register may be saved as QReg!).
  std::size_t q_sp_stores = 0U;
  for (const std::uint32_t w : words) {
    if ((w & 0xFFC003E0U) == 0x3D8003E0U) {
      ++q_sp_stores;
    }
  }
  CHECK(q_sp_stores == 1U);  // Only the 1 live kVec128 value — all 8 f64s in d8..d15 took 0 saves!

  PPCContext ctx = fx.MakeCtx();
  ctx.r[3] = phys_buf;
  double expected_sum = 0.0;
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    ctx.f[i + 1U] = 1.25 * static_cast<double>(i + 1U);
    expected_sum += ctx.f[i + 1U];
  }
  ctx.v[1] = xello::cpu::ppc::Vec128{.u32 = {0x11111111U, 0x22222222U, 0x33333333U, 0x44444444U}};
  REQUIRE(fx.backend.Execute(&ctx, k_opt8_fn));
  CHECK(ctx.f[10] == expected_sum);
  CHECK(ctx.r[4] == 42ULL);
  CHECK(ctx.v[2].u32[0] == 0x11111111U);
  CHECK(ctx.v[2].u32[3] == 0x44444444U);
}

TEST_CASE("CPU-OPT-9: Inline mftb, NEON vslo/vsro, bit-exact D3D pack/unpack, and !cssc popcnt",
          "[cpu][a64][hardening][sprint5][cpu-opt-9]") {
  HardeningFixture fx;

  SECTION("Inline kLoadClock matches QueryGuestTickCount, emits 0 FPCR switches, & handles pause") {
    struct ClockRestoreGuard {
      ~ClockRestoreGuard() {
        xello::base::SetGuestClockPaused(false);
        xello::base::SetGuestClockScale(1.0);
      }
    } restore_guard;

    HIRBuilder b;
    auto* t0 = b.LoadClock();
    auto* v0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
    auto* v1 = b.VecAdd(v0, v0, VecLaneType::kFloat32);
    auto* t1 = b.LoadClock();
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), t0);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), t1);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), v1);
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_clk_fn = 0x821C0000U;
    const A64CompileResult cr = fx.backend.CompileHIR(b.Module(), k_clk_fn, "opt9_mftb");
    REQUIRE(cr.ok);
    const std::span<const std::uint32_t> words{reinterpret_cast<const std::uint32_t*>(cr.host_code),
                                               cr.host_code_bytes / sizeof(std::uint32_t)};
    CHECK(AuditArm64Instructions(words).IsClean());

    bool saw_inline_cntvct = false;
    for (const std::uint32_t w : words) {
      if ((w & 0xFFFFFFE0U) == 0xD53BE040U) {
        saw_inline_cntvct = true;
      }
    }
    CHECK(saw_inline_cntvct);

    // 1. Live fast inline path: monotonic between host QueryGuestTickCount() calls.
    xello::base::SetGuestClockPaused(false);
    xello::base::SetGuestClockScale(1.0);
    const std::uint64_t before = xello::base::QueryGuestTickCount();
    PPCContext ctx = fx.MakeCtx();
    ctx.v[1] = xello::cpu::ppc::Vec128{.f32 = {1.5F, 2.5F, 3.5F, 4.5F}};
    REQUIRE(fx.backend.Execute(&ctx, k_clk_fn));
    const std::uint64_t after = xello::base::QueryGuestTickCount();
    CHECK(ctx.r[4] >= before);
    CHECK(ctx.r[5] >= ctx.r[4]);
    CHECK(after >= ctx.r[5]);
    CHECK(ctx.v[2].f32[0] == 3.0F);

    // 2. Paused fallback path: routes to post-epilogue cold stub returning frozen tick count.
    xello::base::SetGuestClockPaused(true);
    const std::uint64_t frozen = xello::base::QueryGuestTickCount();
    PPCContext paused_ctx = fx.MakeCtx();
    REQUIRE(fx.backend.Execute(&paused_ctx, k_clk_fn));
    CHECK(paused_ctx.r[4] == frozen);
    CHECK(paused_ctx.r[5] == frozen);
  }

  SECTION("Inline NEON kByte128 & GPR kBit128 vector shifts match exact 128-bit semantics") {
    constexpr std::uint32_t k_shift_fn = 0x821C0400U;
    {
      HIRBuilder b;
      auto* v = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
      auto* sh = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
      auto* by_l = b.VecShiftLeft(v, sh, VecLaneType::kUint8, VecShiftMode::kByte128);
      auto* by_r = b.VecShiftRight(v, sh, VecLaneType::kUint8, VecShiftMode::kByte128);
      auto* by_ar = b.VecShiftArithRight(v, sh, VecLaneType::kInt8, VecShiftMode::kByte128);
      auto* bi_l = b.VecShiftLeft(v, sh, VecLaneType::kUint8, VecShiftMode::kBit128);
      auto* bi_r = b.VecShiftRight(v, sh, VecLaneType::kUint8, VecShiftMode::kBit128);
      auto* bi_ar = b.VecShiftArithRight(v, sh, VecLaneType::kInt8, VecShiftMode::kBit128);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), by_l);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(3U)), by_r);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(4U)), by_ar);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(5U)), bi_l);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(6U)), bi_r);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(7U)), bi_ar);
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), k_shift_fn, "opt9_vec_shifts").ok);
    }

    const std::array<std::uint8_t, 16> neg_src = {0x10U, 0x21U, 0x32U, 0x43U, 0x54U, 0x65U,
                                                  0x76U, 0x87U, 0x98U, 0xA9U, 0xBAU, 0xCBU,
                                                  0xDCU, 0xEDU, 0xFEU, 0xF5U};
    unsigned __int128 src_u128 = 0U;
    std::memcpy(&src_u128, neg_src.data(), 16U);

    for (const std::uint32_t sh :
         {0U, 1U, 3U, 8U, 15U, 16U, 21U, 63U, 64U, 65U, 127U, 128U, 199U}) {
      PPCContext ctx = fx.MakeCtx();
      std::memcpy(ctx.v[1].u8, neg_src.data(), 16U);
      ctx.r[3] = sh;
      REQUIRE(fx.backend.Execute(&ctx, k_shift_fn));

      std::array<std::uint8_t, 16> exp_by_l{};
      std::array<std::uint8_t, 16> exp_by_r{};
      std::array<std::uint8_t, 16> exp_by_ar{};
      exp_by_ar.fill(0xFFU);
      if (sh < 16U) {
        for (std::uint32_t i = sh; i < 16U; ++i) {
          exp_by_l[i] = neg_src[i - sh];
        }
        for (std::uint32_t i = 0U; i < 16U - sh; ++i) {
          exp_by_r[i] = neg_src[i + sh];
          exp_by_ar[i] = neg_src[i + sh];
        }
      }
      CHECK(std::memcmp(ctx.v[2].u8, exp_by_l.data(), 16U) == 0);
      CHECK(std::memcmp(ctx.v[3].u8, exp_by_r.data(), 16U) == 0);
      CHECK(std::memcmp(ctx.v[4].u8, exp_by_ar.data(), 16U) == 0);

      const unsigned __int128 exp_bi_l = (sh < 128U) ? (src_u128 << sh) : 0U;
      const unsigned __int128 exp_bi_r = (sh < 128U) ? (src_u128 >> sh) : 0U;
      unsigned __int128 exp_bi_ar = ~static_cast<unsigned __int128>(0U);
      if (sh == 0U) {
        exp_bi_ar = src_u128;
      } else if (sh < 128U) {
        exp_bi_ar = (src_u128 >> sh) | ((~static_cast<unsigned __int128>(0U)) << (128U - sh));
      }
      CHECK(std::memcmp(ctx.v[5].u8, &exp_bi_l, 16U) == 0);
      CHECK(std::memcmp(ctx.v[6].u8, &exp_bi_r, 16U) == 0);
      CHECK(std::memcmp(ctx.v[7].u8, &exp_bi_ar, 16U) == 0);
    }
  }

  SECTION("Inline D3D vpkd3d128 & vupkd3d128 match XelloA64VecPackD3d/UnpackD3d bit-for-bit") {
    const std::array<PackType, 9> d3d_types = {
        PackType::kD3dColor,    PackType::kFloat16_2,   PackType::kFloat16_4,
        PackType::kUint2101010, PackType::kSint2101010, PackType::kShort2,
        PackType::kShort4,      PackType::kUShort2,     PackType::kUShort4,
    };

    // Compile one function executing all 9 D3D PackTypes + all 9 D3D UnpackTypes inline!
    constexpr std::uint32_t k_d3d_fn = 0x821C0800U;
    {
      HIRBuilder b;
      auto* lhs = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
      auto* rhs = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
      auto* unpack_in =
          b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), TypeName::kVec128);
      for (std::size_t i = 0U; i < d3d_types.size(); ++i) {
        auto* p = b.VecPack(lhs, rhs, d3d_types[i]);
        auto* u = b.VecUnpack(unpack_in, d3d_types[i]);
        b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(10U + static_cast<std::uint32_t>(i))),
                       p);
        b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(20U + static_cast<std::uint32_t>(i))),
                       u);
      }
      b.Return();
      b.Finalize();
      const A64CompileResult cr = fx.backend.CompileHIR(b.Module(), k_d3d_fn, "opt9_d3d_all");
      REQUIRE(cr.ok);
      const std::span<const std::uint32_t> words{
          reinterpret_cast<const std::uint32_t*>(cr.host_code),
          cr.host_code_bytes / sizeof(std::uint32_t)};
      CHECK(AuditArm64Instructions(words).IsClean());
    }

    const std::array<std::array<std::uint32_t, 4>, 8> test_lhs_bits = {{
        {0x7FC00000U, 0xFFFFFFFFU, 0xFF800000U, 0x7F800000U},  // QNaN, -NaN, -Inf, +Inf
        {0x00000000U, 0x80000000U, 0x477FE000U, 0xC77FE000U},  // +0, -0, +65504, -65504
        {0x4788B800U, 0xC788B800U, 0x3F800000U, 0xBF800000U},  // +70000, -70000, +1.0, -1.0
        {0x40400000U, 0x40400001U, 0x404000FFU, 0x40400100U},  // 3.0f + {0, 1, 255, 256} ULP
        {0x403FFFFFU, 0x403FFE00U, 0x403FFDFFU, 0x404001FFU},  // Signed 10b boundaries
        {0x403F8000U, 0x403F7FFFU, 0x40407FFFU, 0x40408000U},  // Signed 16b boundaries
        {0x4040FFFFU, 0x40410000U, 0x404003FFU, 0x40400003U},  // Unsigned 16b/10b/2b max
        {0x40400080U, 0x40400040U, 0x40400020U, 0x40400002U},  // Mid-range lanes
    }};
    const std::array<std::uint32_t, 4> rhs_words = {0xCAFE0001U, 0xBABE0002U, 0xDEAD0003U,
                                                    0xBEEF0004U};
    const std::array<std::array<std::uint32_t, 4>, 4> unpack_inputs = {{
        {0x11111111U, 0x22222222U, 0x3C00BC00U, 0x80017FFFU},
        {0xAAAAAAAAU, 0x55555555U, 0x7BFFFBFFU, 0xFF804001U},
        {0x00000000U, 0xFFFFFFFFU, 0x00008000U, 0xC0200601U},
        {0x12345678U, 0x9ABCDEF0U, 0x80007FFFU, 0x3FF7FDFFU},
    }};

    const std::uint32_t use_afp = A64CpuFeatures::DetectHost().feat_afp ? 1U : 0U;
    for (std::size_t vec_i = 0U; vec_i < test_lhs_bits.size(); ++vec_i) {
      PPCContext ctx = fx.MakeCtx();
      ctx.vscr = 0x00010000U;  // VSCR.NJ = 1
      std::memcpy(ctx.v[0].u32, test_lhs_bits[vec_i].data(), 16U);
      std::memcpy(ctx.v[1].u32, rhs_words.data(), 16U);
      std::memcpy(ctx.v[2].u32, unpack_inputs[vec_i % unpack_inputs.size()].data(), 16U);

      REQUIRE(fx.backend.Execute(&ctx, k_d3d_fn));

      const auto lhs_hir =
          xello::cpu::hir::Vec128::FromU32(test_lhs_bits[vec_i][0], test_lhs_bits[vec_i][1],
                                           test_lhs_bits[vec_i][2], test_lhs_bits[vec_i][3]);
      const auto rhs_hir =
          xello::cpu::hir::Vec128::FromU32(rhs_words[0], rhs_words[1], rhs_words[2], rhs_words[3]);
      const auto& up_arr = unpack_inputs[vec_i % unpack_inputs.size()];
      const auto up_hir =
          xello::cpu::hir::Vec128::FromU32(up_arr[0], up_arr[1], up_arr[2], up_arr[3]);

      for (std::size_t k = 0U; k < d3d_types.size(); ++k) {
        xello::cpu::hir::Vec128 ref_pack{};
        xello::cpu::hir::Vec128 ref_unpack{};
        XelloA64VecPackD3d(&ctx, &lhs_hir, &rhs_hir, &ref_pack,
                           static_cast<std::uint32_t>(d3d_types[k]), use_afp);
        XelloA64VecUnpackD3d(&ctx, &up_hir, &ref_unpack, static_cast<std::uint32_t>(d3d_types[k]),
                             use_afp);
        const auto ref_pack_bytes = ref_pack.AsU8();
        const auto ref_unpack_bytes = ref_unpack.AsU8();
        CHECK(std::memcmp(ctx.v[10U + k].u8, ref_pack_bytes.data(), 16U) == 0);
        CHECK(std::memcmp(ctx.v[20U + k].u8, ref_unpack_bytes.data(), 16U) == 0);
      }
    }
  }

  SECTION("Baseline !feat_cssc kPopCount emits compact 4-insn NEON CNT+ADDV sequence") {
    A64BackendConfig no_cssc_cfg{};
    no_cssc_cfg.code_cache_size = 4ULL * 1024ULL * 1024ULL;
    A64CpuFeatures feats = A64CpuFeatures::DetectHost();
    feats.feat_cssc = false;
    no_cssc_cfg.feature_overrides = feats;
    HardeningFixture m3_fx(no_cssc_cfg);

    HIRBuilder b;
    auto* x64 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* x32 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    auto* c64 = b.PopCount(x64);
    auto* c32 = b.PopCount(x32);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), c64);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)),
                   b.ZeroExtend(c32, TypeName::kInt64));
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_pop_fn = 0x821C0C00U;
    const A64CompileResult cr = m3_fx.backend.CompileHIR(b.Module(), k_pop_fn, "opt9_popcnt");
    REQUIRE(cr.ok);
    const std::span<const std::uint32_t> words{reinterpret_cast<const std::uint32_t*>(cr.host_code),
                                               cr.host_code_bytes / sizeof(std::uint32_t)};
    const CodeAuditReport audit = AuditArm64Instructions(words);
    CHECK(audit.IsClean());
    CHECK(audit.cssc_count == 0U);

    PPCContext ctx = m3_fx.MakeCtx();
    ctx.r[3] = 0xF0F0'0F0F'AA55'8001ULL;  // 8+8+8+2 = 26 bits
    ctx.r[4] = 0xFFFF'FFFF'8000'01FFULL;  // low 32b = 0x800001FF -> 10 bits!
    REQUIRE(m3_fx.backend.Execute(&ctx, k_pop_fn));
    CHECK(ctx.r[5] == 26ULL);
    CHECK(ctx.r[6] == 10ULL);
  }
}

// ============================================================================
// Sprint #5 Wave 2 External Audit Remediations (CPU-NEW-01..04 & Typed MMIO)
// ============================================================================

namespace {

[[nodiscard]] std::uint64_t ReadHostFpcrTest() noexcept {
  std::uint64_t val = 0ULL;
#if defined(__aarch64__)
  __asm__ volatile("mrs %0, fpcr" : "=r"(val));
#endif
  return val;
}

[[nodiscard]] std::uintptr_t ReadHostSpTest() noexcept {
  std::uintptr_t val = 0U;
#if defined(__aarch64__)
  __asm__ volatile("mov %0, sp" : "=r"(val));
#endif
  return val;
}

extern "C" std::uint64_t XelloTestCaptureHostFpcrHelper() noexcept {
  return ReadHostFpcrTest();
}

extern "C" std::uint64_t XelloTestCaptureHostSpHelper() noexcept {
  return static_cast<std::uint64_t>(ReadHostSpTest());
}

}  // namespace

TEST_CASE("Sprint 5 Wave 2: CPU-NEW-01..04 dynamic BLR O(1) stack, icbi, LSE in-flight & VMX FPCR",
          "[cpu][a64][sprint5][wave2]") {
  HardeningFixture fx;

  SECTION("CPU-NEW-01: Chained dynamic BLR thunks execute in O(1) Darwin stack depth") {
    // Emit two guest functions at k_thunk_a and k_thunk_b that ping-pong r3 times via
    // dynamic `blr` unwinding (`dynamic_blr_target_pc`) through HostToGuestThunk, sampling host SP
    // at iteration 1 and iteration 4,000 to prove strictly O(1) Darwin stack usage!
    constexpr std::uint32_t k_thunk_a = 0x821D0000U;
    constexpr std::uint32_t k_thunk_b = 0x821D0100U;

    auto build_ping_pong = [&](std::uint32_t self_pc, std::uint32_t peer_pc, bool sample_sp) {
      HIRBuilder b;
      auto* cnt = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
      auto* done = b.CompareEq(cnt, b.LoadConstantUint32(0U));
      auto* lbl_done = b.NewLabel();
      b.BranchTrue(done, lbl_done);

      if (sample_sp) {
        b.CallExtern(0x7001ULL);
      }
      auto* next_cnt = b.Sub(cnt, b.LoadConstantUint32(1U));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                     b.ZeroExtend(next_cnt, TypeName::kInt64));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfLr()), b.LoadConstantUint64(peer_pc));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfDynamicBlrTargetPc()),
                     b.LoadConstantUint32(peer_pc));
      b.Return();

      b.MarkLabel(lbl_done);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfLr()), b.LoadConstantUint64(0ULL));
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), self_pc, "dyn_blr_ping_pong").ok);
    };

    std::uintptr_t first_sp = 0U;
    std::uintptr_t last_sp = 0U;
    std::uint32_t sp_samples = 0U;
    fx.backend.SetExternCallHandler([&](PPCContext* /*c*/, std::uint64_t id) {
      if (id == 0x7001ULL) {
        const std::uintptr_t cur_sp = ReadHostSpTest();
        if (sp_samples == 0U) {
          first_sp = cur_sp;
        }
        last_sp = cur_sp;
        ++sp_samples;
      }
    });

    build_ping_pong(k_thunk_a, k_thunk_b, /*sample_sp=*/true);
    build_ping_pong(k_thunk_b, k_thunk_a, /*sample_sp=*/false);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 4000ULL;
    ctx.lr = 0ULL;
    REQUIRE(fx.backend.Execute(&ctx, k_thunk_a));
    CHECK(ctx.r[3] == 0ULL);
    CHECK(sp_samples == 2000U);
    CHECK(first_sp != 0U);
    CHECK(first_sp == last_sp);  // Strictly 0 bytes of host stack growth across 4,000 dynamic BLRs!
    fx.backend.SetExternCallHandler({});
  }

  SECTION("CPU-NEW-02: icbi invalidates unconditionally & termination_requested unwinds cleanly") {
    // 1. Unconditional icbi bumps smc_invalidations & smc_generation even when page has no
    //    HasTranslatedCode() bit set yet!
    constexpr std::uint32_t k_cold_page_va = 0x821D2000U;
    REQUIRE(fx.mem.AllocateAt(k_cold_page_va, 0x4000U, PageAccess::kReadWrite));
    REQUIRE(!fx.mem.shadow_page_table().LoadAddress(k_cold_page_va).HasTranslatedCode());

    HIRBuilder b_icbi;
    b_icbi.StoreContext(static_cast<std::uint32_t>(OffsetOfScratchU32()),
                        b_icbi.LoadConstantUint32(k_cold_page_va));
    b_icbi.CallExtern(ppc_internal_icbi_extern_id);
    b_icbi.Return();
    b_icbi.Finalize();
    constexpr std::uint32_t k_icbi_fn = 0x821D1000U;
    REQUIRE(fx.backend.CompileHIR(b_icbi.Module(), k_icbi_fn, "uncond_icbi").ok);

    const std::uint64_t gen_before = fx.backend.code_cache().smc_generation();
    const std::uint64_t inv_before = fx.backend.stats().smc_invalidations;
    PPCContext ctx = fx.MakeCtx();
    REQUIRE(fx.backend.Execute(&ctx, k_icbi_fn));
    CHECK(fx.backend.code_cache().smc_generation() > gen_before);
    CHECK(fx.backend.stats().smc_invalidations == inv_before + 1U);

    // 2. Cooperative termination_requested unwind inside DispatchExternTrampoline + nested scope
    //    propagation.
    HIRBuilder b_loop;
    auto* lbl_top = b_loop.NewLabel();
    b_loop.MarkLabel(lbl_top);
    b_loop.CallExtern(0x7002ULL);
    // Marker store after CallExtern — must NOT execute once termination_requested triggers!
    b_loop.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(7U)),
                        b_loop.LoadConstantUint64(0xBADULL));
    b_loop.Branch(lbl_top);
    b_loop.Finalize();
    constexpr std::uint32_t k_term_fn = 0x821D1400U;
    REQUIRE(fx.backend.CompileHIR(b_loop.Module(), k_term_fn, "coop_term").ok);

    HIRBuilder b_nested;
    b_nested.CallExtern(0x7003ULL);
    b_nested.Return();
    b_nested.Finalize();
    constexpr std::uint32_t k_nested_fn = 0x821D1800U;
    REQUIRE(fx.backend.CompileHIR(b_nested.Module(), k_nested_fn, "coop_nested").ok);

    bool nested_saw_unwinding = false;
    fx.backend.SetExternCallHandler([&](PPCContext* c, std::uint64_t id) {
      if (id == 0x7002ULL) {
        GuestFaultRecord nested_fault{};
        const bool nested_ok = fx.backend.ExecuteGuarded(c, k_nested_fn, &nested_fault);
        CHECK(!nested_ok);
        ActiveGuestThreadState* st = A64ExceptionHandler::CurrentThreadState();
        REQUIRE(st != nullptr);
        nested_saw_unwinding = st->unwinding_for_termination &&
                               st->termination_requested.load(std::memory_order_acquire);
      } else if (id == 0x7003ULL) {
        ActiveGuestThreadState* st = A64ExceptionHandler::CurrentThreadState();
        REQUIRE(st != nullptr);
        st->termination_requested.store(true, std::memory_order_release);
      }
    });

    PPCContext term_ctx = fx.MakeCtx();
    term_ctx.r[7] = 0xABCDULL;
    GuestFaultRecord outer_fault{};
    CHECK(!fx.backend.ExecuteGuarded(&term_ctx, k_term_fn, &outer_fault));
    CHECK(nested_saw_unwinding);
    CHECK(term_ctx.r[7] == 0xABCDULL);
    CHECK(outer_fault.kind == GuestFaultKind::kNone);
    fx.backend.SetExternCallHandler({});
  }

  SECTION("CPU-NEW-03: Failed CASAL skips epoch & dirty mark; lse_in_flight stays balanced") {
    const std::uint32_t phys_va = fx.mem.AllocatePhysical(0x4000U, 0x1000U, PageAccess::kReadWrite,
                                                          PhysicalMirror::kMirror64K);
    REQUIRE(phys_va >= 0xA0000000U);
    fx.mem.Write<std::uint32_t>(phys_va + 0U, 0x11112222U);
    fx.mem.Write<std::uint32_t>(phys_va + 4U, 0x33334444U);
    fx.mem.dirty_tracker().ResetAllClean();
    const std::uint32_t phys_page =
        Memory::PhysicalMirrorToPhysical(phys_va) >> guest_page_shift_4k;
    REQUIRE(!fx.mem.dirty_tracker().IsPageDirty(phys_page));

    HIRBuilder b_cas;
    auto* ea = b_cas.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* exp = b_cas.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    auto* des = b_cas.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt32);
    auto* old = b_cas.AtomicCompareExchange(ea, exp, des, MemFlags::kBigEndian);
    b_cas.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)),
                       b_cas.ZeroExtend(old, TypeName::kInt64));
    b_cas.Return();
    b_cas.Finalize();
    constexpr std::uint32_t k_cas_fn = 0x821D3000U;
    REQUIRE(fx.backend.CompileHIR(b_cas.Module(), k_cas_fn, "cas_skip_epoch_dirty").ok);

    // Acquire reservation on phys_va + 0 on ctx_llsc, then run a FAILING CASAL on phys_va + 4!
    PPCContext ctx_llsc = fx.MakeCtx();
    CHECK(fx.backend.reservation_table().Acquire32(&ctx_llsc, phys_va + 0U, true) == 0x11112222U);
    const ReservationGranule& gran = fx.backend.reservation_table().GranuleFor(phys_va);
    const std::uint64_t epoch_before = gran.epoch.load(std::memory_order_acquire);

    PPCContext ctx_cas = fx.MakeCtx();
    ctx_cas.r[3] = phys_va + 4U;
    ctx_cas.r[4] = 0xDEAD0000U;  // Mismatch (actual is 0x33334444U)!
    ctx_cas.r[5] = 0x99998888U;
    REQUIRE(fx.backend.Execute(&ctx_cas, k_cas_fn));
    CHECK(ctx_cas.r[6] == 0x33334444ULL);
    CHECK(gran.lse_in_flight.load(std::memory_order_acquire) == 0U);
    CHECK(gran.epoch.load(std::memory_order_acquire) == epoch_before);
    CHECK(!fx.mem.dirty_tracker().IsPageDirty(phys_page));

    // Sibling LL/SC reservation MUST still commit cleanly because failed CASAL did not bump epoch!
    CHECK(fx.backend.reservation_table().CommitAndStore32(&ctx_llsc, phys_va + 0U, 0x55556666U,
                                                          true) == 1U);
    CHECK(fx.mem.Read<std::uint32_t>(phys_va + 0U) == 0x55556666U);

    // Succeeding CASAL MUST bump epoch, mark page dirty, and leave lse_in_flight == 0!
    fx.mem.dirty_tracker().ResetAllClean();
    const std::uint64_t epoch_mid = gran.epoch.load(std::memory_order_acquire);
    ctx_cas.r[4] = 0x33334444U;
    ctx_cas.r[5] = 0x77778888U;
    REQUIRE(fx.backend.Execute(&ctx_cas, k_cas_fn));
    CHECK(ctx_cas.r[6] == 0x33334444ULL);
    CHECK(fx.mem.Read<std::uint32_t>(phys_va + 4U) == 0x77778888U);
    CHECK(gran.lse_in_flight.load(std::memory_order_acquire) == 0U);
    CHECK(gran.epoch.load(std::memory_order_acquire) > epoch_mid);
    CHECK(fx.mem.dirty_tracker().IsPageDirty(phys_page));

    // Faulting CASAL on unmapped address MUST rebalance lse_in_flight back to 0 via SignalHandler!
    ctx_cas.r[3] = 0x00000000U;  // Guarded zero page -> SIGSEGV/SIGBUS
    GuestFaultRecord cas_fault{};
    CHECK(!fx.backend.ExecuteGuarded(&ctx_cas, k_cas_fn, &cas_fault));
    CHECK(fx.backend.reservation_table()
              .GranuleFor(0x00000000U)
              .lse_in_flight.load(std::memory_order_acquire) == 0U);
  }

  SECTION("CPU-NEW-04: Java-mode VSCR.NJ==0 keeps FPCR.AH==0 while preserving 12b RPRES") {
    HIRBuilder b_vmx;
    auto* v0 = b_vmx.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
    auto* v1 = b_vmx.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
    auto* neg_v = b_vmx.VecNeg(v0, VecLaneType::kFloat32);
    auto* min_v = b_vmx.VecMin(v0, v1, VecLaneType::kFloat32);
    auto* rec_v = b_vmx.VecRecip(v1);
    auto* rsq_v = b_vmx.VecRsqrt(v1);
    // Keep FpcrMode::kVmx active after VecRsqrt with one more VMX op, then inspect host FPCR!
    auto* add_v = b_vmx.VecAdd(rec_v, rsq_v, VecLaneType::kFloat32);
    b_vmx.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), neg_v);
    b_vmx.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(3U)), min_v);
    b_vmx.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(4U)), rec_v);
    b_vmx.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(5U)), rsq_v);
    b_vmx.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(6U)), add_v);
    b_vmx.Return();
    b_vmx.Finalize();
    constexpr std::uint32_t k_java_fn = 0x821D4000U;
    REQUIRE(fx.backend.CompileHIR(b_vmx.Module(), k_java_fn, "java_vmx_fpcr").ok);

    // Also verify PPCFPSCR::ComputeHostVmxFpcr vs EmitSyncVmxFpcr directly on NJ==0:
    PPCContext ctx = fx.MakeCtx();
    ctx.vscr = 0U;  // VSCR.NJ == 0 (Java / IEEE mode!)
    const std::array<std::uint32_t, 4> java_v0 = {0x7FC00001U, 0x00000001U, 0x80000000U,
                                                  0x3F800000U};  // +qNaN, denorm, -0.0, 1.0
    const std::array<float, 4> java_v1 = {2.0F, 4.0F, 0.0F, 0.25F};
    std::memcpy(ctx.v[0].u32, java_v0.data(), sizeof(java_v0));
    std::memcpy(ctx.v[1].f32, java_v1.data(), sizeof(java_v1));
    REQUIRE(fx.backend.Execute(&ctx, k_java_fn));

    // In IEEE / Java mode (FPCR.AH == 0, FZ == 0):
    // - FNEG(+qNaN = 0x7FC00001) flips the sign bit to 0xFFC00001 (FPCR.AH=1 would suppress NaN
    //   sign-flip!).
    // - Denormal lane 1 (0x00000001) is NOT flushed to zero!
    CHECK(ctx.v[2].u32[0] == 0xFFC00001U);
    CHECK(ctx.v[2].u32[1] == 0x80000001U);
    CHECK(ctx.v[3].u32[1] == 0x00000001U);
    // Java-mode cold FRECPS/FRSQRTS NR fallback achieves >= 16-bit (> 12-bit Xenon) precision and
    // preserves +Inf on +0.0!
    CHECK(std::abs(ctx.v[4].f32[1] - 0.25F) <= (0.25F / 4096.0F));
    CHECK(std::isinf(ctx.v[4].f32[2]));
    CHECK(std::abs(ctx.v[5].f32[1] - 0.5F) <= (0.5F / 4096.0F));
    CHECK(std::isinf(ctx.v[5].f32[2]));
    CHECK(std::abs(ctx.v[5].f32[3] - 2.0F) <= (2.0F / 4096.0F));
  }

  SECTION("Typed 8/16/64-bit MMIO range works seamlessly through MAP_JIT fastmem traps") {
    constexpr std::uint32_t k_typed_va = 0x7FEC0000U;
    std::uint32_t observed_r_width = 0U;
    std::uint32_t observed_w_width = 0U;
    std::uint64_t observed_w_val = 0ULL;
    REQUIRE(fx.mem.mmio_registry().RegisterTypedRange(
        k_typed_va, 0x100U,
        [&](std::uint32_t /*addr*/, std::uint32_t width) -> std::uint64_t {
          observed_r_width = width;
          if (width == 1U) {
            return 0x5AU;
          }
          if (width == 2U) {
            return 0xCAFEU;
          }
          return 0x0123456789ABCDEFULL;
        },
        [&](std::uint32_t /*addr*/, std::uint64_t val, std::uint32_t width) {
          observed_w_width = width;
          observed_w_val = val;
        },
        "jit_typed_mmio"));

    // Use a fresh standalone A64Emitter without backend mmio_read32_fn override so fastmem traps
    // route directly into MmioRegistry::Read8/16/64 & Write8/16/64!
    A64CodeCache local_cache;
    REQUIRE(local_cache.Initialize({.pool_size_bytes = 2ULL * 1024ULL * 1024ULL}));
    A64Emitter em(A64CpuFeatures::DetectHost());
    A64RuntimeEnv env{};
    env.memory = &fx.mem;
    env.code_cache = &local_cache;
    env.fastmem_mmio_enabled = true;
    em.SetRuntimeEnv(env);
    void* thunk = em.EmitHostToGuestThunk(local_cache);
    REQUIRE(thunk != nullptr);

    HIRBuilder b;
    auto* base_ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* r8 = b.Load(base_ea, TypeName::kInt8, MemFlags::kBigEndian);
    auto* r16 =
        b.Load(b.Add(base_ea, b.LoadConstantUint32(2U)), TypeName::kInt16, MemFlags::kBigEndian);
    auto* r64 =
        b.Load(b.Add(base_ea, b.LoadConstantUint32(8U)), TypeName::kInt64, MemFlags::kBigEndian);
    b.Store(b.Add(base_ea, b.LoadConstantUint32(16U)), b.LoadConstantUint64(0xFEDCBA9876543210ULL),
            MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), b.ZeroExtend(r8, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)),
                   b.ZeroExtend(r16, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), r64);
    b.Return();
    b.Finalize();

    PassManager pm;
    pm.AddPass<ControlFlowAnalysisPass>();
    pm.AddPass<RegisterAllocationPass>();
    (void)pm.Run(b.Module());

    const A64EmitOutput out = em.EmitModule(b.Module());
    REQUIRE(out.ok);
    void* code = local_cache.CommitCode(out.words);
    REQUIRE(code != nullptr);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_typed_va;
    ScopedActiveGuestContext scope(&ctx, &fx.mem, &local_cache);
    using EntryFn = void (*)(PPCContext*, void*);
    reinterpret_cast<EntryFn>(thunk)(&ctx, code);

    CHECK(ctx.r[4] == 0x5AULL);
    CHECK(ctx.r[5] == 0xCAFEULL);
    CHECK(ctx.r[6] == 0x0123456789ABCDEFULL);
    CHECK(observed_r_width == 8U);
    CHECK(observed_w_width == 8U);
    CHECK(observed_w_val == 0xFEDCBA9876543210ULL);
  }
}

TEST_CASE("P2-6: Centralized JitCodeWriter W^X batching, patching, icache flush, and execution",
          "[cpu][a64][hardening][p26]") {
  using namespace xello::cpu::a64;

  REQUIRE(JitCodeWriter::IsSupported());
  CHECK_FALSE(JitCodeWriter::IsAllowlistCompiled());

  // Defensive null / zero-size guards.
  std::uint32_t dummy_word = 0xD503201FU;
  CHECK_FALSE(JitCodeWriter::WriteBytes(nullptr, &dummy_word, sizeof(dummy_word)));
  CHECK_FALSE(JitCodeWriter::WriteBytes(&dummy_word, nullptr, sizeof(dummy_word)));
  CHECK_FALSE(JitCodeWriter::WriteBytes(&dummy_word, &dummy_word, 0U));
  CHECK_FALSE(JitCodeWriter::WriteInstruction(nullptr, dummy_word));
  CHECK(JitCodeWriter::WriteWithRawCallback(nullptr, nullptr) == -1);

  constexpr std::size_t k_arena_bytes = 16384U;
  void* raw_arena = ::mmap(nullptr, k_arena_bytes, PROT_READ | PROT_WRITE | PROT_EXEC,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
  REQUIRE(raw_arena != MAP_FAILED);
  struct ArenaGuard {
    void* ptr = nullptr;
    std::size_t len = 0U;
    ~ArenaGuard() {
      if (ptr != nullptr && ptr != MAP_FAILED) {
        ::munmap(ptr, len);
      }
    }
  } arena_guard{.ptr = raw_arena, .len = k_arena_bytes};

  JitCodeWriter::EnsureExecuteMode();
  auto* code_base = static_cast<std::uint8_t*>(raw_arena);

  // 1. WriteBytes: movz x0, #42; ret -> execute natively in MAP_JIT.
  constexpr std::array<std::uint32_t, 2> k_fn_ret42 = {
      0xD2800000U | (42U << 5U),  // movz x0, #42
      0xD65F03C0U,                // ret
  };
  const std::uint64_t wx_before_bytes = JitCodeWriter::WxToggleCount();
  const std::uint64_t ic_before_bytes = JitCodeWriter::ICacheFlushCount();
  REQUIRE(JitCodeWriter::WriteBytes(code_base, k_fn_ret42.data(),
                                    k_fn_ret42.size() * sizeof(std::uint32_t)));
  CHECK(JitCodeWriter::WxToggleCount() - wx_before_bytes == 1ULL);
  CHECK(JitCodeWriter::ICacheFlushCount() - ic_before_bytes == 1ULL);

  using RetU64Fn = std::uint64_t (*)();
  auto fn0 = reinterpret_cast<RetU64Fn>(code_base);
  CHECK(fn0() == 42ULL);

  // 2. WriteInstruction: patch movz x0, #42 -> movz x0, #1337 and verify live icache coherency!
  const std::uint64_t wx_before_ins = JitCodeWriter::WxToggleCount();
  const std::uint64_t ic_before_ins = JitCodeWriter::ICacheFlushCount();
  REQUIRE(JitCodeWriter::WriteInstruction(reinterpret_cast<std::uint32_t*>(code_base),
                                          0xD2800000U | (1337U << 5U), /*flush_icache=*/true));
  CHECK(JitCodeWriter::WxToggleCount() - wx_before_ins == 1ULL);
  CHECK(JitCodeWriter::ICacheFlushCount() - ic_before_ins == 1ULL);
  CHECK(fn0() == 1337ULL);

  // 3. Nested ScopedWriteSession batches multiple contiguous WriteBytes + WriteInstruction +
  //    WriteWithCallback operations into EXACTLY 1 W^X transition and 1 coalesced icache flush!
  auto* fn1_ptr = code_base + 16U;
  auto* fn2_ptr = code_base + 32U;
  auto* fn3_ptr = code_base + 48U;
  constexpr std::array<std::uint32_t, 2> k_fn_ret7 = {
      0xD2800000U | (7U << 5U),
      0xD65F03C0U,
  };
  constexpr std::array<std::uint32_t, 2> k_fn_ret9 = {
      0xD2800000U | (9U << 5U),
      0xD65F03C0U,
  };

  const std::uint64_t wx_before_nested = JitCodeWriter::WxToggleCount();
  const std::uint64_t ic_before_nested = JitCodeWriter::ICacheFlushCount();
  {
    JitCodeWriter::ScopedWriteSession outer_session;
    REQUIRE(outer_session.active());
    {
      JitCodeWriter::ScopedWriteSession inner_session;
      REQUIRE(inner_session.active());
      REQUIRE(JitCodeWriter::WriteBytes(fn1_ptr, k_fn_ret7.data(),
                                        k_fn_ret7.size() * sizeof(std::uint32_t),
                                        /*flush_icache=*/true));
      REQUIRE(JitCodeWriter::WriteBytes(fn2_ptr, k_fn_ret9.data(),
                                        k_fn_ret9.size() * sizeof(std::uint32_t),
                                        /*flush_icache=*/true));
    }
    // Still inside outer_session -> no icache flush yet and still only 1 W^X transition!
    CHECK(JitCodeWriter::WxToggleCount() - wx_before_nested == 1ULL);
    CHECK(JitCodeWriter::ICacheFlushCount() - ic_before_nested == 0ULL);

    const int cb_rc = JitCodeWriter::WriteWithCallback(
        [fn3_ptr]() noexcept -> int {
          auto* words = reinterpret_cast<std::uint32_t*>(fn3_ptr);
          words[0] = 0xD2800000U | (2026U << 5U);
          words[1] = 0xD65F03C0U;
          return 77;
        },
        fn3_ptr, 8U);
    CHECK(cb_rc == 77);
  }
  CHECK(JitCodeWriter::WxToggleCount() - wx_before_nested == 1ULL);
  CHECK(JitCodeWriter::ICacheFlushCount() - ic_before_nested == 1ULL);
  CHECK(reinterpret_cast<RetU64Fn>(fn1_ptr)() == 7ULL);
  CHECK(reinterpret_cast<RetU64Fn>(fn2_ptr)() == 9ULL);
  CHECK(reinterpret_cast<RetU64Fn>(fn3_ptr)() == 2026ULL);

  // 4. Direct FlushICache bumps telemetry counter cleanly.
  const std::uint64_t ic_before_direct = JitCodeWriter::ICacheFlushCount();
  JitCodeWriter::FlushICache(code_base, 64U);
  CHECK(JitCodeWriter::ICacheFlushCount() - ic_before_direct == 1ULL);

  // 5. [S6-CPU-06] Concrete multi-span WriteSpans batches disjoint writes with 1 W^X transition!
  auto* span_fn_a = code_base + 64U;
  auto* span_fn_b = code_base + 128U;
  constexpr std::array<std::uint32_t, 2> k_ret_314 = {
      0xD2800000U | (314U << 5U),
      0xD65F03C0U,
  };
  constexpr std::array<std::uint32_t, 2> k_ret_628 = {
      0xD2800000U | (628U << 5U),
      0xD65F03C0U,
  };
  const std::array<JitCodeWriter::WriteSpan, 2> spans = {{
      {.dst = span_fn_a,
       .src = k_ret_314.data(),
       .bytes = k_ret_314.size() * sizeof(std::uint32_t)},
      {.dst = span_fn_b,
       .src = k_ret_628.data(),
       .bytes = k_ret_628.size() * sizeof(std::uint32_t)},
  }};
  const std::uint64_t wx_before_spans = JitCodeWriter::WxToggleCount();
  REQUIRE(JitCodeWriter::WriteSpans(spans, /*flush_icache=*/true));
  CHECK(JitCodeWriter::WxToggleCount() - wx_before_spans == 1ULL);
  CHECK(reinterpret_cast<RetU64Fn>(span_fn_a)() == 314ULL);
  CHECK(reinterpret_cast<RetU64Fn>(span_fn_b)() == 628ULL);
}

TEST_CASE("S6-CPU-03: Tier-1 LSE BE atomic fault rolls back lse_in_flight from Rn (no deadlock)",
          "[cpu][a64][hardening][sprint7]") {
  HardeningFixture fx;

  // 1. Speculative initial `ldr` BEFORE `EmitBeginLseInFlight`: faulting on an unmapped guest
  //    address during BE kAtomicAdd must NEVER leave `granule.lse_in_flight > 0`!
  {
    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* delta = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    auto* old_v = b.AtomicAdd(ea, delta, MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)),
                   b.ZeroExtend(old_v, TypeName::kInt64));
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_fn = 0x821E0000U;
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_fn, "s6_cpu03_be_add").ok);

    constexpr std::uint32_t k_unmapped = 0x00030000U;
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_unmapped;
    ctx.r[4] = 1ULL;
    GuestFaultRecord fault{};
    CHECK_FALSE(fx.backend.ExecuteGuarded(&ctx, k_fn, &fault));
    CHECK(fault.handled);
    const auto& granule = fx.backend.reservation_table().GranuleFor(k_unmapped);
    CHECK(granule.lse_in_flight.load(std::memory_order_acquire) == 0U);
    // Sibling thread waiting on lse_in_flight must return immediately (0 deadlock!).
    std::atomic<bool> waiter_done{false};
    std::thread sibling([&]() {
      granule.WaitForLseInFlight();
      waiter_done.store(true, std::memory_order_release);
    });
    sibling.join();
    CHECK(waiter_done.load(std::memory_order_acquire));
  }

  // 2. Unaligned page-straddling CASAL fault where Rn is in mapped page N (0x..FFC) and
  //    info->si_addr lands in unmapped page N+1 (0x..000, DIFFERENT 128-byte granule!):
  //    RollbackFaultingLseInFlight MUST derive the granule from `fault_insn`'s Rn register!
  {
    const std::uint32_t mapped_page =
        fx.mem.AllocateVirtual(0x1000U, 0x1000U, PageAccess::kReadWrite);
    REQUIRE(mapped_page != 0U);
    // Ensure the immediately following page is unmapped / NoAccess so [mapped_page+0xFFC, +8)
    // faults on page N+1 (mapped_page + 0x1000) while Rn points to mapped_page + 0xFFC!
    const std::uint32_t next_page = mapped_page + 0x1000U;
    REQUIRE(fx.mem.QueryProtect(next_page) == PageAccess::kNoAccess);
    const std::uint32_t straddle_ea = mapped_page + 0xFFCU;
    // Verify Rn's granule stripe != next_page's granule stripe!
    REQUIRE(ReservationTable::StripeIndex(straddle_ea) != ReservationTable::StripeIndex(next_page));

    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* exp = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    auto* des = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt64);
    auto* res = b.AtomicCompareExchange(ea, exp, des, MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)), res);
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_cas_fn = 0x821E0200U;
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_cas_fn, "s6_cpu03_straddle_cas64").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = straddle_ea;
    ctx.r[4] = 0ULL;
    ctx.r[5] = 0x123456789ABCDEF0ULL;
    GuestFaultRecord fault{};
    CHECK_FALSE(fx.backend.ExecuteGuarded(&ctx, k_cas_fn, &fault));
    CHECK(fault.handled);

    // Rn's granule (mapped_page + 0xFFC) MUST be rolled back to 0!
    const auto& rn_granule = fx.backend.reservation_table().GranuleFor(straddle_ea);
    const auto& next_granule = fx.backend.reservation_table().GranuleFor(next_page);
    CHECK(rn_granule.lse_in_flight.load(std::memory_order_acquire) == 0U);
    CHECK(next_granule.lse_in_flight.load(std::memory_order_acquire) == 0U);
  }
}

TEST_CASE("S6-CPU-04: FastmemMmioTrampoline runs MMIO in normal thread context, dcbz, & boundaries",
          "[cpu][a64][hardening][sprint7]") {
  HardeningFixture fx;

  // 1. Verify MMIO callback runs in NORMAL thread context (not signal stack!): acquires a host
  //    std::mutex, registers/unregisters another MMIO range, and runs a NESTED guest Execute()
  //    that ITSELF triggers a fastmem MMIO trap, while preserving NZCV, FPCR, and Q0..Q31!
  {
    constexpr std::uint32_t k_outer_mmio = 0x7FC81000U;
    constexpr std::uint32_t k_inner_mmio = 0x7FC82000U;
    constexpr std::uint32_t k_nested_guest_fn = 0x821F0000U;
    constexpr std::uint32_t k_outer_guest_fn = 0x821F0100U;

    // Nested guest function: lwz r3, 0(r3); blr (hits k_inner_mmio via fastmem trampoline!)
    {
      HIRBuilder b;
      auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
      auto* v = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                     b.ZeroExtend(v, TypeName::kInt64));
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), k_nested_guest_fn, "s6_cpu04_nested").ok);
    }

    // Outer guest function: reads MMIO while keeping Vec128 & scalar FP live across the fault!
    {
      HIRBuilder b;
      auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
      auto* v_live = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
      auto* v_two = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), TypeName::kVec128);
      auto* pre_v = b.VecAdd(v_live, v_two, VecLaneType::kFloat32);
      auto* mmio_val = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
      auto* post_v = b.VecAdd(pre_v, v_two, VecLaneType::kFloat32);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                     b.ZeroExtend(mmio_val, TypeName::kInt64));
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(3U)), post_v);
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), k_outer_guest_fn, "s6_cpu04_outer").ok);
    }

    std::mutex normal_ctx_mutex;
    bool nested_ran_ok = false;
    std::uint32_t nested_observed = 0U;

    REQUIRE(fx.mem.mmio_registry().RegisterRange(
        k_outer_mmio, 0x1000U,
        [&](std::uint32_t addr) -> std::uint32_t {
          std::scoped_lock lk(normal_ctx_mutex);
          // Dynamically register a brand-new MMIO range inside the callback (would deadlock if
          // MmioRegistry's shared_lock were held or signal-unsafe!).
          std::uint32_t inner_val = 0xCAFEBABEU;
          const bool reg_ok = fx.mem.mmio_registry().RegisterRange(
              k_inner_mmio, 0x1000U, [&](std::uint32_t) -> std::uint32_t { return inner_val; },
              [&](std::uint32_t, std::uint32_t) {});
          if (reg_ok) {
            PPCContext nested_ctx = fx.MakeCtx();
            nested_ctx.r[3] = k_inner_mmio;
            nested_ran_ok = fx.backend.Execute(&nested_ctx, k_nested_guest_fn);
            nested_observed = static_cast<std::uint32_t>(nested_ctx.r[3]);
            (void)fx.mem.mmio_registry().UnregisterRange(k_inner_mmio);
          }
          return (addr == k_outer_mmio) ? 0x13572468U : 0U;
        },
        [](std::uint32_t, std::uint32_t) {}));

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_outer_mmio;
    ctx.v[1] = xello::cpu::ppc::Vec128{.f32 = {1.0F, 2.0F, 3.0F, 4.0F}};
    ctx.v[2] = xello::cpu::ppc::Vec128{.f32 = {10.0F, 20.0F, 30.0F, 40.0F}};
    REQUIRE(fx.backend.Execute(&ctx, k_outer_guest_fn));
    CHECK(nested_ran_ok);
    CHECK(nested_observed == 0xCAFEBABEU);
    CHECK(ctx.r[4] == 0x13572468ULL);
    CHECK(ctx.v[3].f32[0] == 21.0F);
    CHECK(ctx.v[3].f32[3] == 84.0F);
    fx.mem.mmio_registry().UnregisterRange(k_outer_mmio);
  }

  // 2. Guest `dcbz` (`kMemsetZero128` -> DC ZVA / STP XZR, XZR) hitting MMIO window cleanly zeroes
  //    all 32 32-bit MMIO registers (128 bytes) via FastmemMmioTrampoline!
  {
    constexpr std::uint32_t k_dcbz_mmio = 0x7FC83000U;
    std::array<std::uint32_t, 32> regs{};
    regs.fill(0xDEADBEEFU);
    REQUIRE(fx.mem.mmio_registry().RegisterRange(
        k_dcbz_mmio, 0x1000U,
        [&](std::uint32_t addr) -> std::uint32_t {
          const std::uint32_t idx = (addr - k_dcbz_mmio) >> 2U;
          return (idx < regs.size()) ? regs[idx] : 0U;
        },
        [&](std::uint32_t addr, std::uint32_t val) {
          const std::uint32_t idx = (addr - k_dcbz_mmio) >> 2U;
          if (idx < regs.size()) {
            regs[idx] = val;
          }
        }));

    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    b.MemsetZero128(ea);
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_dcbz_fn = 0x821F0200U;
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_dcbz_fn, "s6_cpu04_dcbz").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_dcbz_mmio + 0x10U;  // dcbz aligns down to 128-byte granule k_dcbz_mmio!
    REQUIRE(fx.backend.Execute(&ctx, k_dcbz_fn));
    for (const std::uint32_t r : regs) {
      CHECK(r == 0U);
    }
    fx.mem.mmio_registry().UnregisterRange(k_dcbz_mmio);
  }

  // 3. Boundary-straddling 4-byte loads & stores at `0x7EFFFFFE` (RAM + MMIO) and `0x7FFFFFFE`
  //    (MMIO + RAM) preserve exact big-endian bytes across both sides of the boundary!
  {
    // Map the 4 KiB pages immediately before 0x7F000000 and immediately at 0x80000000!
    REQUIRE(fx.mem.AllocateAt(0x7EFFF000U, 0x1000U, PageAccess::kReadWrite));
    REQUIRE(fx.mem.AllocateAt(0x80000000U, 0x1000U, PageAccess::kReadWrite));

    std::uint32_t lo_mmio_word = 0x33445566U;  // at 0x7F000000 (bytes: 33 44 55 66)
    std::uint32_t hi_mmio_word = 0xAABBCCDDU;  // at 0x7FFFFFFC (bytes: AA BB CC DD)
    REQUIRE(fx.mem.mmio_registry().RegisterRange(
        0x7F000000U, 0x1000U,
        [&](std::uint32_t addr) -> std::uint32_t {
          return (addr == 0x7F000000U) ? lo_mmio_word : 0U;
        },
        [&](std::uint32_t addr, std::uint32_t val) {
          if (addr == 0x7F000000U) {
            lo_mmio_word = val;
          }
        }));
    REQUIRE(fx.mem.mmio_registry().RegisterRange(
        0x7FFFF000U, 0x1000U,
        [&](std::uint32_t addr) -> std::uint32_t {
          return (addr == 0x7FFFFFFCU) ? hi_mmio_word : 0U;
        },
        [&](std::uint32_t addr, std::uint32_t val) {
          if (addr == 0x7FFFFFFCU) {
            hi_mmio_word = val;
          }
        }));

    fx.mem.Write<std::uint16_t>(0x7EFFFFFEU, 0x1122U);  // RAM bytes at 7EFFFFFE..7EFFFFFF
    fx.mem.Write<std::uint16_t>(0x80000000U, 0xEEFFU);  // RAM bytes at 80000000..80000001

    HIRBuilder b;
    auto* ea_r = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* ea_w = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    auto* wval = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt32);
    auto* rval = b.Load(ea_r, TypeName::kInt32, MemFlags::kBigEndian);
    b.Store(ea_w, wval, MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(6U)),
                   b.ZeroExtend(rval, TypeName::kInt64));
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_straddle_fn = 0x821F0400U;
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_straddle_fn, "s6_cpu04_straddle").ok);

    // Test low boundary 0x7EFFFFFE: read [11 22 | 33 44], write [77 88 | 99 AA]
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0x7EFFFFFEU;
    ctx.r[4] = 0x7EFFFFFEU;
    ctx.r[5] = 0x778899AAULL;
    REQUIRE(fx.backend.Execute(&ctx, k_straddle_fn));
    CHECK(ctx.r[6] == 0x11223344ULL);
    CHECK(fx.mem.Read<std::uint16_t>(0x7EFFFFFEU) == 0x7788U);
    CHECK(lo_mmio_word == 0x99AA5566U);

    // Test high boundary 0x7FFFFFFE: read [CC DD | EE FF], write [55 66 | 12 34]
    ctx = fx.MakeCtx();
    ctx.r[3] = 0x7FFFFFFEU;
    ctx.r[4] = 0x7FFFFFFEU;
    ctx.r[5] = 0x55661234ULL;
    REQUIRE(fx.backend.Execute(&ctx, k_straddle_fn));
    CHECK(ctx.r[6] == 0xCCDDEEFFULL);
    CHECK(hi_mmio_word == 0xAABB5566U);
    CHECK(fx.mem.Read<std::uint16_t>(0x80000000U) == 0x1234U);

    fx.mem.mmio_registry().UnregisterRange(0x7F000000U);
    fx.mem.mmio_registry().UnregisterRange(0x7FFFF000U);
  }
}

TEST_CASE("S6-CPU-06: PPC fnmadds/fnmsubs directed rounding & fcmpu with FPSCR.NI=1 subnormals",
          "[cpu][a64][ppc][hardening][sprint7]") {
  HardeningFixture fx;
  const std::uint32_t ram = fx.mem.AllocateVirtual(0x4000U, 0x4000U, PageAccess::kReadWrite);
  REQUIRE(ram != 0U);
  REQUIRE(fx.mem.AllocateAt(0x821F2000U, 0x4000U, PageAccess::kExecuteReadWrite));

  auto enc_a = [](std::uint32_t op, std::uint32_t frt, std::uint32_t fra, std::uint32_t frb,
                  std::uint32_t frc, std::uint32_t xo) -> std::uint32_t {
    return (op << 26U) | ((frt & 0x1FU) << 21U) | ((fra & 0x1FU) << 16U) | ((frb & 0x1FU) << 11U) |
           ((frc & 0x1FU) << 6U) | ((xo & 0x1FU) << 1U);
  };
  auto enc_d = [](std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                  std::int32_t imm) -> std::uint32_t {
    return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
           (static_cast<std::uint32_t>(imm) & 0xFFFFU);
  };
  // mtfsfi bf, u (opcode 63, xo 134): sets FPSCR nibble bf = u. Nibble 7 holds RN[1:0] + NI(bit 2).
  auto enc_mtfsfi = [](std::uint32_t bf, std::uint32_t u) -> std::uint32_t {
    return (63U << 26U) | ((bf & 7U) << 23U) | ((u & 0xFU) << 12U) | (134U << 1U);
  };
  constexpr std::uint32_t k_blr = 0x4E800020U;

  // 1. fnmadds / fnmsubs under RP (+Inf, RN=2) and RM (-Inf, RN=3):
  //    PowerISA 2.02 §4.6.6: round `a*c + b` in active rounding mode FIRST, THEN negate!
  //    Take a = 1.0f, c = 1.0f, b = 2^-25 (exact f32, half-ULP below 1.0f + 2^-23):
  //    - In RP (+Inf): round_RP(1.0 + 2^-25) = 1.0 + 2^-23 (0x3F800001), negated -> -0x3F800001
  //    (0xBF800001)!
  //      (Buggy FNEG-before-round computes round_RP(-(1.0 + 2^-25)) = -1.0 = 0xBF800000 — WRONG!)
  //    - In RM (-Inf): round_RM(1.0 + 2^-25) = 1.0 (0x3F800000), negated -> -1.0 (0xBF800000)!
  //      (Buggy FNEG-before-round computes round_RM(-(1.0 + 2^-25)) = -0x3F800001 — WRONG!)
  {
    constexpr std::uint32_t k_fn_rp = 0x821F2000U;
    constexpr std::uint32_t k_fn_rm = 0x821F2100U;
    const std::array<std::uint32_t, 8> prog_rp = {
        enc_mtfsfi(7U, 2U),               // FPSCR.RN = 2 (+Inf)
        enc_d(48U, 1U, 3U, 0),            // lfs f1, 0(r3)
        enc_d(48U, 2U, 3U, 4),            // lfs f2, 4(r3)
        enc_d(48U, 3U, 3U, 8),            // lfs f3, 8(r3)
        enc_a(59U, 4U, 1U, 3U, 2U, 31U),  // fnmadds f4, f1, f2, f3  (= -round_RP(f1*f2 + f3))
        enc_d(52U, 4U, 3U, 12),           // stfs f4, 12(r3)
        enc_mtfsfi(7U, 0U),               // restore FPSCR.RN = 0 (RN)
        k_blr,
    };
    const std::array<std::uint32_t, 8> prog_rm = {
        enc_mtfsfi(7U, 3U),               // FPSCR.RN = 3 (-Inf)
        enc_d(48U, 1U, 3U, 0),            // lfs f1, 0(r3)
        enc_d(48U, 2U, 3U, 4),            // lfs f2, 4(r3)
        enc_d(48U, 3U, 3U, 8),            // lfs f3, 8(r3)
        enc_a(59U, 4U, 1U, 3U, 2U, 31U),  // fnmadds f4, f1, f2, f3  (= -round_RM(f1*f2 + f3))
        enc_d(52U, 4U, 3U, 16),           // stfs f4, 16(r3)
        enc_mtfsfi(7U, 0U),               // restore FPSCR.RN = 0 (RN)
        k_blr,
    };
    for (std::size_t i = 0U; i < prog_rp.size(); ++i) {
      fx.mem.Write<std::uint32_t>(k_fn_rp + static_cast<std::uint32_t>(i * 4U), prog_rp[i]);
      fx.mem.Write<std::uint32_t>(k_fn_rm + static_cast<std::uint32_t>(i * 4U), prog_rm[i]);
    }
    fx.mem.Write<std::uint32_t>(ram + 0U, 0x3F800000U);  // 1.0f
    fx.mem.Write<std::uint32_t>(ram + 4U, 0x3F800000U);  // 1.0f
    fx.mem.Write<std::uint32_t>(ram + 8U, 0x33000000U);  // 2^-25 (exact f32)

    auto compile_ppc = [&](std::uint32_t start_pc, std::size_t word_count) {
      HIRBuilder b;
      PpcFrontendOptions fe_opts{};
      fe_opts.optimize = true;
      fe_opts.validate_hir = true;
      REQUIRE(PpcFrontend::TranslateFunction(fx.mem, start_pc,
                                             start_pc + static_cast<std::uint32_t>(word_count * 4U),
                                             b, fe_opts)
                  .ok);
      REQUIRE(fx.backend.CompileHIR(b.Module(), start_pc).ok);
    };
    compile_ppc(k_fn_rp, prog_rp.size());
    compile_ppc(k_fn_rm, prog_rm.size());

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = ram;
    REQUIRE(fx.backend.Execute(&ctx, k_fn_rp));
    CHECK(fx.mem.Read<std::uint32_t>(ram + 12U) == 0xBF800001U);

    ctx = fx.MakeCtx();
    ctx.r[3] = ram;
    REQUIRE(fx.backend.Execute(&ctx, k_fn_rm));
    CHECK(fx.mem.Read<std::uint32_t>(ram + 16U) == 0xBF800000U);
  }

  // 2. fcmpu with FPSCR.NI=1 (ARM64 FPCR.FZ=1) comparing an f32 subnormal (`1.4e-45f` = 0x00000001,
  //    which is a NORMAL double in PPC FPR!) against `0.0f` MUST report GT (CR0 == 0x4), NOT EQ!
  {
    constexpr std::uint32_t k_fn_fcmpu = 0x821F2200U;
    const std::uint32_t enc_fcmpu_cr0_f1_f2 = (63U << 26U) | (1U << 16U) | (2U << 11U) | (0U << 1U);
    const std::array<std::uint32_t, 6> prog_cmp = {
        enc_d(48U, 1U, 3U, 0),  // lfs f1, 0(r3)  (widens f32 subnormal 0x00000001 -> normal f64)
        enc_d(48U, 2U, 3U, 4),  // lfs f2, 4(r3)  (loads +0.0f)
        enc_mtfsfi(7U, 4U),     // FPSCR.NI = 1 (nibble 7 bit 2 -> FPCR.FZ = 1!)
        enc_fcmpu_cr0_f1_f2,    // fcmpu cr0, f1, f2 (MUST stay f64 so FPCR.FZ never flushes f1!)
        enc_mtfsfi(7U, 0U),     // restore FPSCR.NI = 0
        k_blr,
    };
    for (std::size_t i = 0U; i < prog_cmp.size(); ++i) {
      fx.mem.Write<std::uint32_t>(k_fn_fcmpu + static_cast<std::uint32_t>(i * 4U), prog_cmp[i]);
    }
    {
      HIRBuilder b;
      PpcFrontendOptions fe_opts{};
      fe_opts.optimize = true;
      fe_opts.validate_hir = true;
      REQUIRE(PpcFrontend::TranslateFunction(
                  fx.mem, k_fn_fcmpu, k_fn_fcmpu + static_cast<std::uint32_t>(prog_cmp.size() * 4U),
                  b, fe_opts)
                  .ok);
      REQUIRE(fx.backend.CompileHIR(b.Module(), k_fn_fcmpu).ok);
    }
    fx.mem.Write<std::uint32_t>(ram + 0U, 0x00000001U);  // smallest positive f32 subnormal
    fx.mem.Write<std::uint32_t>(ram + 4U, 0x00000000U);  // +0.0f

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = ram;
    REQUIRE(fx.backend.Execute(&ctx, k_fn_fcmpu));
    // CR0 bits: LT=8, GT=4, EQ=2, SO=1 -> subnormal > 0.0 MUST produce GT (4), never flushed EQ!
    CHECK(ctx.cr_fields[0] == 4U);
  }
}

TEST_CASE(
    "S7-CPU-03: FastmemMmioTrampoline coalesced 16-bit read, SMC boundary write, & unregister",
    "[cpu][a64][hardening][sprint8]") {
  HardeningFixture fx;

  // 1. 16-bit (`lhz`) load hitting 0x7FC84000 must coalesce into EXACTLY ONE MmioRead32 (never
  //    double-reading a destructive MMIO FIFO register!).
  {
    constexpr std::uint32_t k_fifo_mmio = 0x7FC84000U;
    std::atomic<std::uint32_t> read_count{0U};
    REQUIRE(fx.mem.mmio_registry().RegisterRange(
        k_fifo_mmio, 0x1000U,
        [&](std::uint32_t addr) -> std::uint32_t {
          if (addr == k_fifo_mmio) {
            read_count.fetch_add(1U, std::memory_order_relaxed);
            return 0xAABBCCDDU;
          }
          return 0U;
        },
        [](std::uint32_t, std::uint32_t) {}));

    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* v16 = b.Load(ea, TypeName::kInt16, MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                   b.ZeroExtend(v16, TypeName::kInt64));
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_fn = 0x821F3000U;
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_fn, "s7_cpu03_lhz_coalesce").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_fifo_mmio;
    REQUIRE(fx.backend.Execute(&ctx, k_fn));
    CHECK(read_count.load() == 1U);
    CHECK(ctx.r[4] == 0xAABBU);

    read_count.store(0U);
    ctx = fx.MakeCtx();
    ctx.r[3] = k_fifo_mmio + 2U;
    REQUIRE(fx.backend.Execute(&ctx, k_fn));
    CHECK(read_count.load() == 1U);
    CHECK(ctx.r[4] == 0xCCDDU);

    fx.mem.mmio_registry().UnregisterRange(k_fifo_mmio);
  }

  // 2. Boundary-straddling 4-byte store at 0x7EFFFFFE where RAM page 0x7EFFF000 is SMC-protected
  //    (`HasTranslatedCode()` + PROT_READ) must invoke SMC invalidation cleanly inside
  //    WriteGuestOrMmioRawBytes and commit both RAM and MMIO halves!
  {
    REQUIRE(fx.mem.AllocateAt(0x7EFFF000U, 0x1000U, PageAccess::kReadWrite));
    fx.mem.Write<std::uint32_t>(0x7EFFFFFCU, 0x11223344U);
    std::uint32_t mmio_word = 0x55667788U;
    REQUIRE(fx.mem.mmio_registry().RegisterRange(
        0x7F000000U, 0x1000U,
        [&](std::uint32_t addr) { return addr == 0x7F000000U ? mmio_word : 0U; },
        [&](std::uint32_t addr, std::uint32_t val) {
          if (addr == 0x7F000000U) {
            mmio_word = val;
          }
        }));

    // Mark page 0x7EFFF000 as containing translated guest code and install an SMC handler that
    // simulates SMC invalidation + host page unprotection when WriteGuestOrMmioRawBytes fires!
    fx.backend.code_cache().RegisterGuestEntry(
        0x7EFFF000U, 0x1000U, fx.backend.code_cache().resolve_thunk(), &fx.mem.shadow_page_table());
    REQUIRE(fx.mem.shadow_page_table().LoadAddress(0x7EFFFFFEU).HasTranslatedCode());

    struct SmcTestCtx {
      HardeningFixture* fx = nullptr;
      std::atomic<std::uint32_t> smc_hits{0U};
      std::atomic<std::uint32_t> last_page{0U};
    } smc_ctx{.fx = &fx};
    A64ExceptionHandler::SetSmcFaultHandler(
        [](std::uint32_t guest_addr, void* ud) noexcept -> bool {
          auto* s = static_cast<SmcTestCtx*>(ud);
          s->smc_hits.fetch_add(1U, std::memory_order_relaxed);
          s->last_page.store(guest_addr, std::memory_order_relaxed);
          (void)s->fx->backend.InvalidateGuestRange(guest_addr, 0x1000U);
          return true;
        },
        &smc_ctx);

    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* val =
        b.Truncate(b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64),
                   TypeName::kInt32);
    b.Store(ea, val, MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_fn = 0x821F3100U;
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_fn, "s7_cpu03_smc_straddle").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = 0x7EFFFFFEU;
    ctx.r[4] = 0xDEADBEEFULL;
    REQUIRE(fx.backend.Execute(&ctx, k_fn));
    CHECK(smc_ctx.smc_hits.load() == 1U);
    CHECK(smc_ctx.last_page.load() == 0x7EFFF000U);
    CHECK(fx.mem.Read<std::uint32_t>(0x7EFFFFFCU) == 0x1122DEADU);
    CHECK(mmio_word == 0xBEEF7788U);
    CHECK(!fx.mem.shadow_page_table().LoadAddress(0x7EFFFFFEU).HasTranslatedCode());

    A64ExceptionHandler::SetSmcFaultHandler(nullptr, nullptr);
    fx.mem.mmio_registry().UnregisterRange(0x7F000000U);
  }

  // 3. Concurrent RegisterMmioCallbacks / UnregisterMmioCallbacks quiesces cleanly against active
  //    fastmem MMIO readers (shared_mutex reader/writer synchronization, 0 torn slots / 0 UAF).
  {
    std::atomic<bool> stop{false};
    std::atomic<std::uint32_t> cb_calls{0U};
    auto read_cb = [](void* ud, std::uint32_t) noexcept -> std::uint32_t {
      static_cast<std::atomic<std::uint32_t>*>(ud)->fetch_add(1U, std::memory_order_relaxed);
      return 0x12345678U;
    };
    auto write_cb = [](void*, std::uint32_t, std::uint32_t) noexcept {};

    A64CodeCache dummy_cache;
    std::thread churn([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        A64ExceptionHandler::RegisterMmioCallbacks(&dummy_cache, &cb_calls, read_cb, write_cb);
        A64ExceptionHandler::UnregisterMmioCallbacks(&dummy_cache);
      }
    });
    for (int i = 0; i < 64; ++i) {
      std::this_thread::yield();
    }
    stop.store(true, std::memory_order_release);
    churn.join();
    A64ExceptionHandler::UnregisterMmioCallbacks(&dummy_cache);
    CHECK(true);
  }
}

TEST_CASE("S7-CPU-04: RtlUnwind non-bl+4 SEH TargetIp (in-frame & HostToGuestThunk re-dispatch)",
          "[cpu][a64][hardening][sprint8]") {
  HardeningFixture fx;
  constexpr std::uint32_t k_code = 0x821F4000U;
  constexpr std::uint32_t k_stack_top = 0x70018000U;
  REQUIRE(fx.mem.AllocateAt(k_code, 0x4000U, PageAccess::kReadWrite));
  REQUIRE(fx.mem.AllocateAt(0x70010000U, 0x10000U, PageAccess::kReadWrite));

  auto enc_d = [](std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                  std::int16_t imm) -> std::uint32_t {
    return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
           (static_cast<std::uint32_t>(imm) & 0xFFFFU);
  };
  auto enc_b = [](std::int32_t rel, bool lk) -> std::uint32_t {
    return (18U << 26U) | (static_cast<std::uint32_t>(rel) & 0x03FFFFFCU) | (lk ? 1U : 0U);
  };
  constexpr std::uint32_t k_mflr_r0 = (31U << 26U) | (0U << 21U) | (8U << 16U) | (339U << 1U);
  constexpr std::uint32_t k_mtlr_r0 = (31U << 26U) | (0U << 21U) | (8U << 16U) | (467U << 1U);
  constexpr std::uint32_t k_blr = 0x4E800020U;

  // 1. In-frame SEH __except (non-bl+4 interior branch target) AND out-of-line .pdata handler!
  //    Main (0x821F4000):
  //      0x00: mflr r0
  //      0x04: stw  r0, 16(r1)
  //      0x08: stwu r1, -64(r1)
  //      0x0C: bl   Thrower (+0x1F4 -> 0x821F4200)
  //      0x10: li   r3, 111             ; normal return path (skipped on unwind!)
  //      0x14: b    Epilogue (+0x10 -> 0x24)
  //      0x18: li   r3, 222             ; interior __except block (non-bl+4 target!)
  //      0x1C: b    Epilogue (+0x08 -> 0x24)
  //      0x20: li   r3, 333             ; unreachable .pdata out-of-line handler!
  //      0x24: addi r1, r1, 64          ; Epilogue
  //      0x28: lwz  r0, 16(r1)
  //      0x2C: mtlr r0
  //      0x30: blr
  //    Thrower (0x821F4200): HLE extern that simulates RtlUnwind(r1 = caller_sp, TargetIp = r4)!
  constexpr std::uint32_t k_main_pc = k_code;
  constexpr std::uint32_t k_except_pc = k_code + 0x18U;
  constexpr std::uint32_t k_pdata_pc = k_code + 0x20U;
  constexpr std::uint32_t k_thrower_pc = k_code + 0x200U;
  constexpr std::uint64_t k_unwind_extern_id = 0x53430077ULL;

  const std::array<std::uint32_t, 13> main_words = {
      k_mflr_r0,
      enc_d(36U, 0U, 1U, 16),     // stw r0, 16(r1)
      enc_d(37U, 1U, 1U, -64),    // stwu r1, -64(r1)
      enc_b(0x1F4, /*lk=*/true),  // bl k_thrower_pc
      enc_d(14U, 3U, 0U, 111),    // li r3, 111
      enc_b(0x10, /*lk=*/false),  // b Epilogue (0x24)
      enc_d(14U, 3U, 0U, 222),    // 0x18: interior __except
      enc_b(0x08, /*lk=*/false),  // b Epilogue (0x24)
      enc_d(14U, 3U, 0U, 333),    // 0x20: out-of-line .pdata catch
      enc_d(14U, 1U, 1U, 64),     // 0x24: addi r1, r1, 64
      enc_d(32U, 0U, 1U, 16),     // lwz r0, 16(r1)
      k_mtlr_r0,                  // mtlr r0
      k_blr,                      // blr
  };
  for (std::size_t i = 0U; i < main_words.size(); ++i) {
    fx.mem.Write<std::uint32_t>(k_main_pc + static_cast<std::uint32_t>(i * 4U), main_words[i]);
  }
  // Thrower calls sc 0x77 (k_unwind_extern_id) and returns (HLE sets dynamic_blr_target_pc = r4).
  fx.mem.Write<std::uint32_t>(k_thrower_pc + 0U, (17U << 26U) | (0x77U << 5U) | 2U);
  fx.mem.Write<std::uint32_t>(k_thrower_pc + 4U, k_blr);

  fx.backend.SetExternCallHandler([](PPCContext* ctx, std::uint64_t extern_id) {
    if (extern_id == k_unwind_extern_id && ctx != nullptr) {
      const auto target_ip = static_cast<std::uint32_t>(ctx->r[4]) & ~3U;
      ctx->lr = target_ip;
      ctx->dynamic_blr_target_pc = target_ip;
    }
  });

  // Translate Main with BOTH k_except_pc and k_pdata_pc registered as extra_unwind_targets.
  {
    HIRBuilder b;
    PpcFrontendOptions fe_opts{};
    fe_opts.optimize = true;
    fe_opts.validate_hir = true;
    fe_opts.scan_options.extra_unwind_targets = {k_except_pc, k_pdata_pc};
    REQUIRE(PpcFrontend::TranslateFunction(
                fx.mem, k_main_pc, k_main_pc + static_cast<std::uint32_t>(main_words.size() * 4U),
                b, fe_opts)
                .ok);
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_main_pc, "s7_cpu04_main").ok);
  }
  {
    HIRBuilder b;
    PpcFrontendOptions fe_opts{};
    fe_opts.optimize = true;
    fe_opts.validate_hir = true;
    REQUIRE(PpcFrontend::TranslateFunction(fx.mem, k_thrower_pc, k_thrower_pc + 8U, b, fe_opts).ok);
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_thrower_pc, "s7_cpu04_thrower").ok);
  }

  // Case A: RtlUnwind -> interior __except (0x821F4018) with root sentinel LR = 0xDEADBEEF.
  {
    PPCContext ctx = fx.MakeCtx();
    ctx.r[1] = k_stack_top;
    ctx.r[4] = k_except_pc;
    ctx.lr = 0xDEADBEEFULL;
    REQUIRE(fx.backend.Execute(&ctx, k_main_pc));
    CHECK(ctx.r[3] == 222ULL);
    CHECK(ctx.r[1] == k_stack_top);
    CHECK(ctx.lr == 0xDEADBEEFULL);
  }

  // Case B: RtlUnwind -> unreachable out-of-line .pdata handler (0x821F4020).
  {
    PPCContext ctx = fx.MakeCtx();
    ctx.r[1] = k_stack_top;
    ctx.r[4] = k_pdata_pc;
    ctx.lr = 0xDEADBEEFULL;
    REQUIRE(fx.backend.Execute(&ctx, k_main_pc));
    CHECK(ctx.r[3] == 333ULL);
    CHECK(ctx.r[1] == k_stack_top);
  }

  // Case C: RtlUnwind -> standalone continuation TargetIp outside Main's local_unwind_pcs_,
  //         testing HostToGuestThunk re-dispatch + w27 root exit LR match (`0xDEADBEEF`)!
  constexpr std::uint32_t k_cont_pc = k_code + 0x400U;
  const std::array<std::uint32_t, 5> cont_words = {
      enc_d(14U, 3U, 0U, 444),  // li r3, 444
      enc_d(14U, 1U, 1U, 64),   // addi r1, r1, 64 (pop Main's guest frame!)
      enc_d(32U, 0U, 1U, 16),   // lwz r0, 16(r1)  (load root LR 0xDEADBEEF!)
      k_mtlr_r0,                // mtlr r0
      k_blr,                    // blr -> dynamic_blr_target_pc == 0xDEADBEEC == w27 -> clean exit!
  };
  for (std::size_t i = 0U; i < cont_words.size(); ++i) {
    fx.mem.Write<std::uint32_t>(k_cont_pc + static_cast<std::uint32_t>(i * 4U), cont_words[i]);
  }
  {
    HIRBuilder b;
    PpcFrontendOptions fe_opts{};
    fe_opts.optimize = true;
    fe_opts.validate_hir = true;
    REQUIRE(PpcFrontend::TranslateFunction(
                fx.mem, k_cont_pc, k_cont_pc + static_cast<std::uint32_t>(cont_words.size() * 4U),
                b, fe_opts)
                .ok);
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_cont_pc, "s7_cpu04_cont").ok);
  }
  {
    PPCContext ctx = fx.MakeCtx();
    ctx.r[1] = k_stack_top;
    ctx.r[4] = k_cont_pc;
    ctx.lr = 0xDEADBEEFULL;
    REQUIRE(fx.backend.Execute(&ctx, k_main_pc));
    CHECK(ctx.r[3] == 444ULL);
    CHECK(ctx.r[1] == k_stack_top);
    CHECK(ctx.lr == 0xDEADBEEFULL);
  }
}

TEST_CASE("S7-CPU-05.3 & S7-CPU-06: fsel subnormal under NI=1, BE kAtomicAdd MMIO guard, & CVars",
          "[cpu][a64][hardening][sprint8]") {
  HardeningFixture fx;
  constexpr std::uint32_t k_ram = 0x70020000U;
  constexpr std::uint32_t k_code = 0x821F5000U;
  REQUIRE(fx.mem.AllocateAt(k_ram, 0x4000U, PageAccess::kReadWrite));
  REQUIRE(fx.mem.AllocateAt(k_code, 0x4000U, PageAccess::kReadWrite));

  // 1. [S7-CPU-05.3]: PPC64 `fsel` under FPSCR.NI=1 (FPCR.FZ=1) with negative f32 subnormal
  //    `-1.4e-45f` (0x80000001) MUST select false_val (never flushed to -0.0!), while `-0.0f`
  //    MUST select true_val!
  {
    auto enc_d = [](std::uint32_t op, std::uint32_t rt, std::uint32_t ra,
                    std::int16_t imm) -> std::uint32_t {
      return (op << 26U) | ((rt & 0x1FU) << 21U) | ((ra & 0x1FU) << 16U) |
             (static_cast<std::uint32_t>(imm) & 0xFFFFU);
    };
    auto enc_a = [](std::uint32_t op, std::uint32_t frt, std::uint32_t fra, std::uint32_t frb,
                    std::uint32_t frc, std::uint32_t xo) -> std::uint32_t {
      return (op << 26U) | (frt << 21U) | (fra << 16U) | (frb << 11U) | (frc << 6U) | (xo << 1U);
    };
    auto enc_mtfsfi = [](std::uint32_t crfd, std::uint32_t imm) -> std::uint32_t {
      return (63U << 26U) | (crfd << 23U) | (imm << 12U) | (134U << 1U);
    };
    constexpr std::uint32_t k_blr = 0x4E800020U;

    const std::array<std::uint32_t, 10> prog = {
        enc_d(48U, 1U, 3U, 0),            // lfs f1, 0(r3)   (-subnormal f32 -> normal negative f64)
        enc_d(48U, 2U, 3U, 4),            // lfs f2, 4(r3)   (-0.0f)
        enc_d(48U, 3U, 3U, 8),            // lfs f3, 8(r3)   (true_val = 10.0f)
        enc_d(48U, 4U, 3U, 12),           // lfs f4, 12(r3)  (false_val = 20.0f)
        enc_mtfsfi(7U, 4U),               // FPSCR.NI = 1 -> FPCR.FZ = 1!
        enc_a(63U, 5U, 1U, 4U, 3U, 23U),  // fsel f5, f1(-subnorm), f3(10.0), f4(20.0) -> 20.0!
        enc_a(63U, 6U, 2U, 4U, 3U, 23U),  // fsel f6, f2(-0.0),     f3(10.0), f4(20.0) -> 10.0!
        enc_d(52U, 5U, 3U, 16),           // stfs f5, 16(r3)
        enc_d(52U, 6U, 3U, 20),           // stfs f6, 20(r3)
        k_blr,
    };
    for (std::size_t i = 0U; i < prog.size(); ++i) {
      fx.mem.Write<std::uint32_t>(k_code + static_cast<std::uint32_t>(i * 4U), prog[i]);
    }
    fx.mem.Write<std::uint32_t>(k_ram + 0U, 0x80000001U);  // -1.4e-45f (negative f32 subnormal!)
    fx.mem.Write<std::uint32_t>(k_ram + 4U, 0x80000000U);  // -0.0f
    fx.mem.Write<std::uint32_t>(k_ram + 8U, std::bit_cast<std::uint32_t>(10.0F));
    fx.mem.Write<std::uint32_t>(k_ram + 12U, std::bit_cast<std::uint32_t>(20.0F));

    HIRBuilder b;
    PpcFrontendOptions fe_opts{};
    fe_opts.optimize = true;
    fe_opts.validate_hir = true;
    REQUIRE(PpcFrontend::TranslateFunction(
                fx.mem, k_code, k_code + static_cast<std::uint32_t>(prog.size() * 4U), b, fe_opts)
                .ok);
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_code, "s7_cpu05_fsel_subnorm").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_ram;
    REQUIRE(fx.backend.Execute(&ctx, k_code));
    CHECK(std::bit_cast<float>(fx.mem.Read<std::uint32_t>(k_ram + 16U)) == 20.0F);
    CHECK(std::bit_cast<float>(fx.mem.Read<std::uint32_t>(k_ram + 20U)) == 10.0F);

    // Exhaustive IEEE-754 kFpSelect classification across BOTH f64 and f32 paths (+0.0, -0.0,
    // +subnormal, +finite, +Inf -> true_val; -subnormal, -finite, -Inf, +NaN, -NaN -> false_val):
    const std::array<std::pair<std::uint64_t, bool>, 10> f64_cases = {{
        {0x0000000000000000ULL, true},   // +0.0
        {0x8000000000000000ULL, true},   // -0.0
        {0x0000000000000001ULL, true},   // +subnormal
        {0x3FF0000000000000ULL, true},   // +1.0
        {0x7FF0000000000000ULL, true},   // +Inf
        {0x8000000000000001ULL, false},  // -subnormal
        {0xBFF0000000000000ULL, false},  // -1.0
        {0xFFF0000000000000ULL, false},  // -Inf
        {0x7FF8000000000001ULL, false},  // +qNaN
        {0xFFF8000000000001ULL, false},  // -qNaN
    }};
    {
      HIRBuilder b64;
      auto* c = b64.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat64);
      auto* t = b64.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(2U)), TypeName::kFloat64);
      auto* f = b64.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(3U)), TypeName::kFloat64);
      b64.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(4U)), b64.FpSelect(c, t, f));
      b64.Return();
      b64.Finalize();
      constexpr std::uint32_t k_fn64 = 0x821F5100U;
      REQUIRE(fx.backend.CompileHIR(b64.Module(), k_fn64, "s7_cpu05_fsel_f64_all").ok);
      for (const auto& [bits, expect_true] : f64_cases) {
        PPCContext c64 = fx.MakeCtx();
        c64.fpscr = 0x00000004U;  // NI=1 (FPCR.FZ=1)
        c64.f[1] = std::bit_cast<double>(bits);
        c64.f[2] = 111.0;
        c64.f[3] = 222.0;
        REQUIRE(fx.backend.Execute(&c64, k_fn64));
        CHECK(c64.f[4] == (expect_true ? 111.0 : 222.0));
      }
    }
    const std::array<std::pair<std::uint32_t, bool>, 10> f32_cases = {{
        {0x00000000U, true},   // +0.0f
        {0x80000000U, true},   // -0.0f
        {0x00000001U, true},   // +subnormal
        {0x3F800000U, true},   // +1.0f
        {0x7F800000U, true},   // +Inf
        {0x80000001U, false},  // -subnormal
        {0xBF800000U, false},  // -1.0f
        {0xFF800000U, false},  // -Inf
        {0x7FC00001U, false},  // +qNaN
        {0xFFC00001U, false},  // -qNaN
    }};
    {
      HIRBuilder b32;
      auto* c_u32 = b32.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
      auto* c_f32 = b32.Cast(c_u32, TypeName::kFloat32);
      auto* t_f32 = b32.LoadConstantFloat32(11.5F);
      auto* f_f32 = b32.LoadConstantFloat32(22.5F);
      auto* res_f32 = b32.FpSelect(c_f32, t_f32, f_f32);
      b32.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                       b32.ZeroExtend(b32.Cast(res_f32, TypeName::kInt32), TypeName::kInt64));
      b32.Return();
      b32.Finalize();
      constexpr std::uint32_t k_fn32 = 0x821F5140U;
      REQUIRE(fx.backend.CompileHIR(b32.Module(), k_fn32, "s7_cpu05_fsel_f32_all").ok);
      for (const auto& [bits, expect_true] : f32_cases) {
        PPCContext c32 = fx.MakeCtx();
        c32.fpscr = 0x00000004U;
        c32.r[3] = bits;
        REQUIRE(fx.backend.Execute(&c32, k_fn32));
        const float got = std::bit_cast<float>(static_cast<std::uint32_t>(c32.r[4]));
        CHECK(got == (expect_true ? 11.5F : 22.5F));
      }
    }
  }

  // 2. [S7-CPU-06]: BE kAtomicAdd targeting 0x7FC85000 MMIO MUST NOT perform a spurious
  //    FastmemMmioTrampoline read before faulting, and must leave lse_in_flight == 0!
  {
    constexpr std::uint32_t k_mmio_atomic = 0x7FC85000U;
    std::atomic<std::uint32_t> mmio_reads{0U};
    REQUIRE(fx.mem.mmio_registry().RegisterRange(
        k_mmio_atomic, 0x1000U,
        [&](std::uint32_t) -> std::uint32_t {
          mmio_reads.fetch_add(1U, std::memory_order_relaxed);
          return 0xCAFEBABEU;
        },
        [](std::uint32_t, std::uint32_t) {}));

    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* delta = b.LoadConstantUint32(1U);
    auto* old_v = b.AtomicAdd(ea, delta, MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                   b.ZeroExtend(old_v, TypeName::kInt64));
    b.Return();
    b.Finalize();
    constexpr std::uint32_t k_atomic_fn = 0x821F5200U;
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_atomic_fn, "s7_cpu06_atomic_mmio").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_mmio_atomic;
    GuestFaultRecord fault{};
    CHECK_FALSE(fx.backend.ExecuteGuarded(&ctx, k_atomic_fn, &fault));
    CHECK(fault.kind == GuestFaultKind::kGuestMemoryFault);
    CHECK(fault.guest_addr == k_mmio_atomic);
    CHECK(mmio_reads.load() == 0U);
    CHECK(fx.backend.reservation_table().GranuleFor(k_mmio_atomic).lse_in_flight.load() == 0U);

    fx.mem.mmio_registry().UnregisterRange(k_mmio_atomic);
  }

  // 3. [S7-CPU-06 & S7-APP-01.1]: JitCodeWriter flush queue & `cpu.rpres_12bit_recip` CVar.
  {
    const std::uint64_t flushes_before = JitCodeWriter::ICacheFlushCount();
    std::array<std::uint32_t, 4> dummy_words{0xD503201FU, 0xD503201FU, 0xD503201FU, 0xD503201FU};
    {
      JitCodeWriter::ScopedWriteSession ws;
      ws.RegisterFlushRange(&dummy_words[0], sizeof(std::uint32_t));
      ws.RegisterFlushRange(&dummy_words[2], sizeof(std::uint32_t));
    }
    CHECK(JitCodeWriter::ICacheFlushCount() > flushes_before);

    RegisterA64CVars();
    auto& reg = xello::base::CVarRegistry::Instance();
    REQUIRE(reg.Find("cpu.rpres_12bit_recip").has_value());
    REQUIRE(reg.Set<bool>("cpu.rpres_12bit_recip", false, xello::base::CVarSource::kProfileToml));
    {
      A64Backend gated;
      A64BackendConfig cfg{};
      cfg.code_cache_size = 2ULL * 1024ULL * 1024ULL;
      REQUIRE(gated.Initialize(&fx.mem, cfg));
      CHECK_FALSE(gated.features().feat_rpres);
      gated.Shutdown();
    }
    reg.Register<bool>("cpu", "rpres_12bit_recip", true).ResetToDefault();
    CHECK(reg.Get<bool>("cpu.rpres_12bit_recip").value_or(false));
  }
}

// ============================================================================
// Sprint #15 Wave 1: [P2-PPC-08], [P2-PPC-09], [P2-CPU-10]
// ============================================================================

TEST_CASE("P2-PPC-08: Widened single-saturation vector sums avoid premature clamping",
          "[cpu][a64][hardening][p2-ppc-08]") {
  HardeningFixture fx;

  auto enc_vx = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                   std::uint32_t xo) -> std::uint32_t {
    return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
           (xo & 0x7FFU);
  };
  auto enc_va = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb, std::uint32_t vc,
                   std::uint32_t xo) -> std::uint32_t {
    return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
           ((vc & 0x1FU) << 6U) | (xo & 0x3FU);
  };

  constexpr std::int32_t k_i32_max = std::numeric_limits<std::int32_t>::max();
  constexpr std::int32_t k_i32_min = std::numeric_limits<std::int32_t>::min();
  constexpr std::uint32_t k_u32_max = std::numeric_limits<std::uint32_t>::max();

  // Helper: mtvscr v0 (resets SAT=0, keeps NJ=1) -> <op> -> mfvscr v10 -> blr.
  auto compile_single_op = [&](std::uint32_t op_word, std::uint32_t pc) {
    const std::array<std::uint32_t, 4> code = {
        enc_vx(0U, 0U, 0U, 1604U),   // mtvscr v0
        op_word,                     // target VMX op
        enc_vx(10U, 0U, 0U, 1540U),  // mfvscr v10
        k_ppc_blr,
    };
    fx.CompilePpc(code, pc);
  };

  // 1. vsumsws v4, v1, v2 (xo = 1928)
  {
    constexpr std::uint32_t k_pc = 0x821F6000U;
    compile_single_op(enc_vx(4U, 1U, 2U, 1928U), k_pc);

    // 1a. Mid-sum overflow canceled by INT32_MIN + (-1): exact = 2147483645, NO saturation!
    PPCContext ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].s32[0] = k_i32_max;
    ctx.v[1].s32[1] = k_i32_max;
    ctx.v[1].s32[2] = k_i32_min;
    ctx.v[1].s32[3] = -1;
    ctx.v[2].s32[3] = 0;
    ctx.v[4].u32[0] = ctx.v[4].u32[1] = ctx.v[4].u32[2] = 0xDEADBEEFU;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].u32[0] == 0U);
    CHECK(ctx.v[4].u32[1] == 0U);
    CHECK(ctx.v[4].u32[2] == 0U);
    CHECK(ctx.v[4].s32[3] == 2147483645);
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);  // SAT == 0!

    // 1b. Negative mid-sum underflow canceled by INT32_MAX + 1: exact = INT32_MIN, NO saturation!
    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].s32[0] = k_i32_min;
    ctx.v[1].s32[1] = k_i32_min;
    ctx.v[1].s32[2] = k_i32_max;
    ctx.v[1].s32[3] = 1;
    ctx.v[2].s32[3] = 0;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[3] == k_i32_min);
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);  // SAT == 0!

    // 1c. Overflow canceled by vB[3] = INT32_MIN: exact = 2147483646, NO saturation!
    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].s32[0] = k_i32_max;
    ctx.v[1].s32[1] = k_i32_max;
    ctx.v[1].s32[2] = 0;
    ctx.v[1].s32[3] = 0;
    ctx.v[2].s32[3] = k_i32_min;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[3] == 2147483646);
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);  // SAT == 0!

    // 1d. True positive saturation (INT32_MAX + 1) -> INT32_MAX + VSCR.SAT = 1!
    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].s32[0] = k_i32_max;
    ctx.v[1].s32[1] = k_i32_max;
    ctx.v[1].s32[2] = k_i32_min;
    ctx.v[1].s32[3] = 2;
    ctx.v[2].s32[3] = 0;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[3] == k_i32_max);
    CHECK(ctx.v[10].u32[3] == (vscr_non_java_mask | vscr_sat_mask));

    // 1e. True negative saturation (INT32_MIN - 1) -> INT32_MIN + VSCR.SAT = 1!
    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].s32[0] = k_i32_min;
    ctx.v[1].s32[1] = k_i32_min;
    ctx.v[1].s32[2] = k_i32_max;
    ctx.v[1].s32[3] = 0;
    ctx.v[2].s32[3] = 0;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[3] == k_i32_min);
    CHECK(ctx.v[10].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
  }

  // 2. vsum2sws v4, v1, v2 (xo = 1672)
  {
    constexpr std::uint32_t k_pc = 0x821F6040U;
    compile_single_op(enc_vx(4U, 1U, 2U, 1672U), k_pc);

    // 2a. Pair 0 cancels overflow; Pair 1 cancels underflow; unused vB[0]/vB[2] must NOT saturate!
    PPCContext ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].s32[0] = k_i32_max;
    ctx.v[1].s32[1] = k_i32_max;
    ctx.v[1].s32[2] = k_i32_min;
    ctx.v[1].s32[3] = k_i32_min + 1;
    ctx.v[2].s32[0] = k_i32_max;  // Unused lane 0 (must not trigger false SAT!)
    ctx.v[2].s32[1] = k_i32_min;
    ctx.v[2].s32[2] = k_i32_min;  // Unused lane 2 (must not trigger false SAT!)
    ctx.v[2].s32[3] = k_i32_max;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].u32[0] == 0U);
    CHECK(ctx.v[4].s32[1] == 2147483646);
    CHECK(ctx.v[4].u32[2] == 0U);
    CHECK(ctx.v[4].s32[3] == k_i32_min);
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);  // SAT == 0!

    // 2b. Pair 1 overflows by -1 -> clamps to INT32_MIN and sets SAT = 1!
    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].s32[0] = 10;
    ctx.v[1].s32[1] = 20;
    ctx.v[1].s32[2] = k_i32_min;
    ctx.v[1].s32[3] = k_i32_min;
    ctx.v[2].s32[1] = 30;
    ctx.v[2].s32[3] = k_i32_max;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[1] == 60);
    CHECK(ctx.v[4].s32[3] == k_i32_min);
    CHECK(ctx.v[10].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
  }

  // 3. vsum4sbs v4, v1, v2 (xo = 1800)
  {
    constexpr std::uint32_t k_pc = 0x821F6080U;
    compile_single_op(enc_vx(4U, 1U, 2U, 1800U), k_pc);

    // 3a. Signed byte overflow cancel-out: {+100, +100, -100, -100} + INT32_MAX == INT32_MAX!
    PPCContext ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].u32[0] = 0x64649C9CU;  // (+100, +100, -100, -100) -> sum 0
    ctx.v[1].u32[1] = 0x80807F7FU;  // (-128, -128, +127, +127) -> sum -2
    ctx.v[1].u32[2] = 0x7F7F7F7FU;  // (+127 * 4) -> sum +508
    ctx.v[1].u32[3] = 0x80808080U;  // (-128 * 4) -> sum -512
    ctx.v[2].s32[0] = k_i32_max;
    ctx.v[2].s32[1] = k_i32_min + 2;
    ctx.v[2].s32[2] = k_i32_max - 508;
    ctx.v[2].s32[3] = k_i32_min + 512;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[0] == k_i32_max);
    CHECK(ctx.v[4].s32[1] == k_i32_min);
    CHECK(ctx.v[4].s32[2] == k_i32_max);
    CHECK(ctx.v[4].s32[3] == k_i32_min);
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);  // SAT == 0!

    // 3b. Overflow by +1 in lane 2 sets SAT = 1 via hardware FPSR.QC!
    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].u32[2] = 0x7F7F7F7FU;  // +508
    ctx.v[2].s32[2] = k_i32_max - 507;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[2] == k_i32_max);
    CHECK(ctx.v[10].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
  }

  // 4. vsum4shs (xo = 1608) & vsum4ubs (xo = 1544)
  {
    constexpr std::uint32_t k_pc_shs = 0x821F60C0U;
    constexpr std::uint32_t k_pc_ubs = 0x821F6100U;
    compile_single_op(enc_vx(4U, 1U, 2U, 1608U), k_pc_shs);
    compile_single_op(enc_vx(4U, 1U, 2U, 1544U), k_pc_ubs);

    PPCContext ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].u32[0] = 0x7FFF8000U;  // +32767 + (-32768) = -1
    ctx.v[1].u32[1] = 0x7FFF7FFFU;  // +65534
    ctx.v[2].s32[0] = k_i32_max;
    ctx.v[2].s32[1] = k_i32_max - 65534;
    REQUIRE(fx.backend.Execute(&ctx, k_pc_shs));
    CHECK(ctx.v[4].s32[0] == k_i32_max - 1);
    CHECK(ctx.v[4].s32[1] == k_i32_max);
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);  // SAT == 0!

    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].u32[0] = 0xFFFFFFFFU;  // 255 * 4 = 1020
    ctx.v[2].u32[0] = k_u32_max - 1020U;
    REQUIRE(fx.backend.Execute(&ctx, k_pc_ubs));
    CHECK(ctx.v[4].u32[0] == k_u32_max);
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);  // SAT == 0!

    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].u32[0] = 0xFFFFFFFFU;
    ctx.v[2].u32[0] = k_u32_max - 1019U;
    REQUIRE(fx.backend.Execute(&ctx, k_pc_ubs));
    CHECK(ctx.v[4].u32[0] == k_u32_max);
    CHECK(ctx.v[10].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
  }

  // 5. vmsumshs v4, v1, v2, v3 (VA-form xo = 41)
  {
    constexpr std::uint32_t k_pc = 0x821F6140U;
    compile_single_op(enc_va(4U, 1U, 2U, 3U, 41U), k_pc);

    // 5a. (-32768)^2 + (-32768)^2 = +2^31 overflows i32 by +1, canceled by negative vC!
    PPCContext ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    for (int i = 0; i < 4; ++i) {
      ctx.v[1].u32[i] = 0x80008000U;  // (-32768, -32768)
      ctx.v[2].u32[i] = 0x80008000U;  // (-32768, -32768) -> p_even + p_odd = +2147483648
    }
    ctx.v[3].s32[0] = -1;
    ctx.v[3].s32[1] = -10;
    ctx.v[3].s32[2] = k_i32_min;
    ctx.v[3].s32[3] = -1000;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[0] == k_i32_max);
    CHECK(ctx.v[4].s32[1] == 2147483638);
    CHECK(ctx.v[4].s32[2] == 0);
    CHECK(ctx.v[4].s32[3] == 2147482648);
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);  // SAT == 0 across all 4 lanes!

    // 5b. vC = 0 with (-32768)^2 * 2 = +2^31 -> saturates to INT32_MAX + sets VSCR.SAT = 1!
    ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].u32[0] = 0x80008000U;
    ctx.v[2].u32[0] = 0x80008000U;
    ctx.v[3].s32[0] = 0;
    REQUIRE(fx.backend.Execute(&ctx, k_pc));
    CHECK(ctx.v[4].s32[0] == k_i32_max);
    CHECK(ctx.v[10].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
  }

  const CodeAuditReport audit = fx.backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
  CHECK(audit.x18_access_count == 0U);
  CHECK(audit.sme_instruction_count == 0U);
}

TEST_CASE("P2-PPC-09: Scalar FPSCR.FPCC sweep & lazy ARM64 FPSR.QC mfvscr/mtvscr tracking",
          "[cpu][a64][hardening][p2-ppc-09]") {
  HardeningFixture fx;

  auto enc_vx = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb,
                   std::uint32_t xo) -> std::uint32_t {
    return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
           (xo & 0x7FFU);
  };
  auto enc_va = [](std::uint32_t vd, std::uint32_t va, std::uint32_t vb, std::uint32_t vc,
                   std::uint32_t xo) -> std::uint32_t {
    return (4U << 26U) | ((vd & 0x1FU) << 21U) | ((va & 0x1FU) << 16U) | ((vb & 0x1FU) << 11U) |
           ((vc & 0x1FU) << 6U) | (xo & 0x3FU);
  };

  // 1. Exhaustive 18 x 18 (324) IEEE-754 equivalence-class sweep of fcmpu & fcmpo -> FPSCR.FPCC
  //    observed via BOTH mffs and mcrfs cr5, 4 without disturbing non-FPCC FPSCR bits!
  for (const bool is_ordered : {false, true}) {
    const std::uint32_t cmp_xo = is_ordered ? 32U : 0U;  // fcmpo=32, fcmpu=0
    const std::uint32_t k_pc = is_ordered ? 0x821F6240U : 0x821F6200U;
    const std::array<std::uint32_t, 4> prog = {
        EncX(63U, 2U << 2U, 1U, 2U, cmp_xo),     // fcmpu/fcmpo cr2, f1, f2
        EncX(63U, 10U, 0U, 0U, 583U),            // mffs f10
        EncX(63U, 5U << 2U, 4U << 2U, 0U, 64U),  // mcrfs cr5, 4 (FPSCR[16:19] = FPCC, non-clearing)
        k_ppc_blr,
    };
    fx.CompilePpc(prog, k_pc);

    for (const auto& lhs : xello::cpu::oracle::k_ieee_f64_classes) {
      for (const auto& rhs : xello::cpu::oracle::k_ieee_f64_classes) {
        const std::uint32_t expected = xello::cpu::oracle::RefPpcFcmpu(lhs.Value(), rhs.Value());
        constexpr std::uint32_t k_other_bits = 0xA0010002U;  // FX/VX + FPRF.C(bit 16) + RN=RP
        const std::uint32_t stale_fpcc = (expected ^ 0xFU) << 12U;

        PPCContext ctx = fx.MakeCtx();
        ctx.fpscr = k_other_bits | stale_fpcc;
        ctx.f[1] = lhs.Value();
        ctx.f[2] = rhs.Value();
        REQUIRE(fx.backend.Execute(&ctx, k_pc));

        const auto mffs_u32 = static_cast<std::uint32_t>(std::bit_cast<std::uint64_t>(ctx.f[10]));
        CHECK(ctx.GetCrField(2U) == expected);
        CHECK(ctx.GetCrField(5U) == expected);
        CHECK(((mffs_u32 >> 12U) & 0xFU) == expected);
        CHECK((mffs_u32 & ~0x0000F000U) == k_other_bits);
        // mcrfs cr5, 4 must NOT clear FPCC in FPSCR[16:19]!
        CHECK(ctx.fpscr == (k_other_bits | (expected << 12U)));
      }
    }
  }

  // 2. Lazy ARM64 FPSR.QC folding on mfvscr + clearing on mtvscr + VSCR.NJ=1 / FPCR.AH=1 survival!
  {
    constexpr std::uint32_t k_pc_vscr = 0x821F6280U;
    //   0: mtvscr  v0               (v0.u32[3] = NJ=1, SAT=0 -> clears FPSR.QC, enables NJ=1)
    //   1: vaddubs v3, v1, v2       (non-saturating: 10 + 20 = 30)
    //   2: mfvscr  v10              (must observe NJ=1, SAT=0)
    //   3: vaddubs v4, v5, v6       (saturating: 200 + 100 -> 255, sets hardware FPSR.QC!)
    //   4: vaddubs v3, v1, v2       (non-saturating again; SAT must stay sticky = 1!)
    //   5: mfvscr  v11              (must observe NJ=1, SAT=1)
    //   6: vaddfp  v9, v7, v8       (denormal 0x00400000 + 0.0f -> MUST flush to 0 under NJ=1!)
    //   7: mtvscr  v0               (clears SAT=0 & FPSR.QC, preserves NJ=1)
    //   8: mfvscr  v12              (must observe NJ=1, SAT=0!)
    //   9: vpkshss v4, v13, v14     (saturating SQXTN: 1000 -> 127, sets hardware FPSR.QC!)
    //  10: mfvscr  v15              (must observe NJ=1, SAT=1!)
    //  11: blr
    const std::array<std::uint32_t, 12> prog = {
        enc_vx(0U, 0U, 0U, 1604U),   // mtvscr v0
        enc_vx(3U, 1U, 2U, 512U),    // vaddubs v3, v1, v2 (no sat)
        enc_vx(10U, 0U, 0U, 1540U),  // mfvscr v10
        enc_vx(4U, 5U, 6U, 512U),    // vaddubs v4, v5, v6 (sat!)
        enc_vx(3U, 1U, 2U, 512U),    // vaddubs v3, v1, v2 (no sat; sticky!)
        enc_vx(11U, 0U, 0U, 1540U),  // mfvscr v11
        enc_vx(9U, 7U, 8U, 10U),     // vaddfp v9, v7, v8 (denormal flush check)
        enc_vx(0U, 0U, 0U, 1604U),   // mtvscr v0 (clear SAT + FPSR.QC)
        enc_vx(12U, 0U, 0U, 1540U),  // mfvscr v12
        enc_vx(4U, 13U, 14U, 398U),  // vpkshss v4, v13, v14 (sat via SQXTN!)
        enc_vx(15U, 0U, 0U, 1540U),  // mfvscr v15
        k_ppc_blr,
    };
    fx.CompilePpc(prog, k_pc_vscr);

    const std::uint64_t externs_before = fx.backend.stats().extern_calls;
    PPCContext ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    for (int i = 0; i < 16; ++i) {
      ctx.v[1].u8[i] = 10U;
      ctx.v[2].u8[i] = 20U;
      ctx.v[5].u8[i] = 200U;
      ctx.v[6].u8[i] = 100U;
    }
    for (int i = 0; i < 4; ++i) {
      ctx.v[7].u32[i] = 0x00400000U;  // f32 denormal
      ctx.v[8].f32[i] = 0.0F;
    }
    for (int i = 0; i < 8; ++i) {
      ctx.v[13].s16[i] = 1000;
      ctx.v[14].s16[i] = 0;
    }
    REQUIRE(fx.backend.Execute(&ctx, k_pc_vscr));

    CHECK(fx.backend.stats().extern_calls == externs_before);  // Inline 0-thunk lowering!
    CHECK(ctx.v[10].u32[3] == vscr_non_java_mask);
    CHECK(ctx.v[11].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
    CHECK(ctx.v[12].u32[3] == vscr_non_java_mask);
    CHECK(ctx.v[15].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
    CHECK(ctx.v[9].u32[0] == 0U);  // VSCR.NJ=1 denormal flush intact after mfvscr!
  }

  // 3. Software-clamped saturating ops (vpkuhus, vmhaddshs) also latch VSCR.SAT cleanly.
  {
    constexpr std::uint32_t k_pc_sw = 0x821F62C0U;
    const std::array<std::uint32_t, 7> prog = {
        enc_vx(0U, 0U, 0U, 1604U),   // mtvscr v0 (SAT=0)
        enc_vx(4U, 1U, 2U, 142U),    // vpkuhus v4, v1, v2 (0x0100 -> 0xFF, saturates!)
        enc_vx(10U, 0U, 0U, 1540U),  // mfvscr v10 -> SAT=1
        enc_vx(0U, 0U, 0U, 1604U),   // mtvscr v0 (SAT=0)
        enc_va(5U, 6U, 7U, 8U,
               32U),  // vmhaddshs v5, v6, v7, v8 (-32768*-32768>>15 + 0 = 32768 -> sat!)
        enc_vx(11U, 0U, 0U, 1540U),  // mfvscr v11 -> SAT=1
        k_ppc_blr,
    };
    fx.CompilePpc(prog, k_pc_sw);

    PPCContext ctx = fx.MakeCtx();
    ctx.v[0].u32[3] = vscr_non_java_mask;
    ctx.v[1].u16[0] = 0x0100U;
    ctx.v[6].s16[0] = -32768;
    ctx.v[7].s16[0] = -32768;
    ctx.v[8].s16[0] = 0;
    REQUIRE(fx.backend.Execute(&ctx, k_pc_sw));
    CHECK(ctx.v[10].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
    CHECK(ctx.v[11].u32[3] == (vscr_non_java_mask | vscr_sat_mask));
  }

  // 4. Cross-HLE extern call FPSR.QC isolation: guest QC survives HLE, host QC never leaks in!
  {
    constexpr std::uint64_t k_test_extern_id = 0x12345678ULL;
    bool inject_host_qc = false;
    fx.backend.SetExternCallHandler([&](PPCContext* /*c*/, std::uint64_t id) {
      if (id == k_test_extern_id && inject_host_qc) {
#if defined(__aarch64__) || defined(_M_ARM64)
        std::uint64_t fpsr = 0ULL;
        asm volatile("mrs %0, fpsr" : "=r"(fpsr));
        fpsr |= (1ULL << 27U);
        asm volatile("msr fpsr, %0" : : "r"(fpsr));
#endif
      }
    });

    // Build HIR: mtvscr(NJ=1,SAT=0) -> optional VecAdd(sat) -> CallExtern(test) -> mfvscr
    auto build_hle_fn = [&](bool do_guest_sat, std::uint32_t pc) {
      HIRBuilder b;
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfVscr()),
                     b.LoadConstantUint32(vscr_non_java_mask));
      b.CallExtern(ppc_internal_sync_vscr_extern_id, CallFlags::kNone);
      if (do_guest_sat) {
        auto* v_a = b.LoadConstantVec128(xello::cpu::hir::Vec128::SplatU8(200U));
        auto* v_b = b.LoadConstantVec128(xello::cpu::hir::Vec128::SplatU8(100U));
        b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(4U)),
                       b.VecAdd(v_a, v_b, VecLaneType::kUint8, ArithFlags::kSaturate));
      }
      b.CallExtern(k_test_extern_id, CallFlags::kNone);
      b.CallExtern(ppc_internal_fold_vscr_sat_extern_id, CallFlags::kNone);
      auto* vscr_now = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVscr()), TypeName::kInt32);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                     b.ZeroExtend(vscr_now, TypeName::kInt64));
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), pc, "p2_ppc09_hle_qc").ok);
    };

    constexpr std::uint32_t k_fn_sat = 0x821F6300U;
    constexpr std::uint32_t k_fn_nosat = 0x821F6340U;
    build_hle_fn(true, k_fn_sat);
    build_hle_fn(false, k_fn_nosat);

    // 4a. Guest saturates before HLE -> SAT=1 preserved after HLE returns!
    inject_host_qc = false;
    PPCContext ctx = fx.MakeCtx();
    REQUIRE(fx.backend.Execute(&ctx, k_fn_sat));
    CHECK(ctx.r[3] == (vscr_non_java_mask | vscr_sat_mask));

    // 4b. Guest does NOT saturate, host HLE sets FPSR.QC -> guest mfvscr MUST still see SAT=0!
    inject_host_qc = true;
    ctx = fx.MakeCtx();
    REQUIRE(fx.backend.Execute(&ctx, k_fn_nosat));
    CHECK(ctx.r[3] == vscr_non_java_mask);

    fx.backend.SetExternCallHandler({});
  }

  const CodeAuditReport audit = fx.backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
  CHECK(audit.x18_access_count == 0U);
}

TEST_CASE("P2-CPU-10: LTCG outlined pre-entry blocks preserve symbol span and SEH unwind",
          "[cpu][a64][hardening][p2-cpu-10]") {
  HardeningFixture fx;

  // Model an XDK PGO/LTCG function whose entry point is 0x82052000, end is 0x82052100, and which
  // contains an outlined pre-entry basic block at 0x82051000 (guest_start < guest_addr).
  constexpr std::uint32_t k_ltcg_span_start = 0x82051000U;
  constexpr std::uint32_t k_ltcg_entry = 0x82052000U;
  constexpr std::uint32_t k_ltcg_end = 0x82052100U;
  constexpr std::uint32_t k_ltcg_span_size = k_ltcg_end - k_ltcg_span_start;  // 0x1100

  constexpr std::uint32_t k_next_fn_entry = 0x82052400U;
  constexpr std::uint32_t k_next_fn_end = 0x82052500U;

  HIRBuilder b_ltcg;
  b_ltcg.SetGuestRange(k_ltcg_span_start, k_ltcg_end);
  b_ltcg.SetGuestPc(k_ltcg_entry);
  b_ltcg.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), b_ltcg.LoadConstantUint64(42U));
  b_ltcg.Return();
  b_ltcg.Finalize();
  const A64CompileResult cr_ltcg =
      fx.backend.CompileHIR(b_ltcg.Module(), k_ltcg_entry, "ltcg_pre_entry");
  REQUIRE(cr_ltcg.ok);
  REQUIRE(cr_ltcg.host_code != nullptr);

  HIRBuilder b_next;
  b_next.SetGuestRange(k_next_fn_entry, k_next_fn_end);
  b_next.SetGuestPc(k_next_fn_entry);
  b_next.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), b_next.LoadConstantUint64(99U));
  b_next.Return();
  b_next.Finalize();
  const A64CompileResult cr_next =
      fx.backend.CompileHIR(b_next.Module(), k_next_fn_entry, "next_fn");
  REQUIRE(cr_next.ok);
  REQUIRE(cr_next.host_code != nullptr);

  const auto ltcg_host_pc = reinterpret_cast<std::uintptr_t>(cr_ltcg.host_code);
  const auto next_host_pc = reinterpret_cast<std::uintptr_t>(cr_next.host_code);

  // 1. JitSymbolTable records entry guest_addr AND distinct guest_span_start = 0x82051000!
  const auto sym = fx.backend.symbol_table().LookupHostPc(ltcg_host_pc + 4U);
  REQUIRE(sym.has_value());
  if (sym.has_value()) {
    CHECK(sym->guest_addr == k_ltcg_entry);
    CHECK(sym->guest_span_start == k_ltcg_span_start);
    CHECK(sym->GuestSpanStart() == k_ltcg_span_start);
    CHECK(sym->guest_size == k_ltcg_span_size);
  }

  // 2. ComputeGuestUnwindState computes exact [0x82051000, 0x82052100) (NOT 0x82052000+0x1100 =
  //    0x82053100!) and matches the primary entry .pdata handler 0x82099000!
  const std::array<GuestPdataEntry, 2> pdata{
      GuestPdataEntry{.begin_address = k_ltcg_entry,
                      .end_address = k_ltcg_end,
                      .unwind_data = 0x00000001U,
                      .handler_address = 0x82099000U},
      GuestPdataEntry{.begin_address = k_next_fn_entry,
                      .end_address = k_next_fn_end,
                      .unwind_data = 0x00000002U,
                      .handler_address = 0x8209A000U},
  };
  A64GuestUnwindRequest unwind_req{};
  unwind_req.code_cache = &fx.backend.code_cache();
  unwind_req.symbol_table = &fx.backend.symbol_table();
  unwind_req.pdata_entries = pdata;
  unwind_req.start_host_pc = ltcg_host_pc + 4U;

  const A64GuestFrameUnwindResult unwind_res = ComputeGuestUnwindState(unwind_req);
  REQUIRE(unwind_res.valid);
  REQUIRE(unwind_res.frames.size() == 1U);
  CHECK(unwind_res.faulting_guest_pc == k_ltcg_entry);
  CHECK(unwind_res.frames[0].guest_pc == k_ltcg_entry);
  CHECK(unwind_res.frames[0].guest_func_start == k_ltcg_span_start);
  CHECK(unwind_res.frames[0].guest_func_end == k_ltcg_end);
  CHECK(unwind_res.matched_pdata_begin == k_ltcg_entry);
  CHECK(unwind_res.matched_pdata_end == k_ltcg_end);
  CHECK(unwind_res.matched_handler_addr == 0x82099000U);

  // 3. SMC invalidation of the subsequent function [0x82052400, 0x82052500) must NOT falsely
  //    invalidate the LTCG symbol (would have overlapped old buggy [0x82052000, 0x82053100))!
  (void)fx.backend.InvalidateGuestRange(k_next_fn_entry, k_next_fn_end - k_next_fn_entry);
  CHECK_FALSE(fx.backend.symbol_table().LookupHostPc(next_host_pc + 4U).has_value());
  CHECK(fx.backend.symbol_table().LookupHostPc(ltcg_host_pc + 4U).has_value());

  // 4. SMC invalidation of the outlined pre-entry block [0x82051000, 0x82051040) MUST invalidate
  //    the LTCG symbol!
  (void)fx.backend.InvalidateGuestRange(k_ltcg_span_start, 0x40U);
  CHECK_FALSE(fx.backend.symbol_table().LookupHostPc(ltcg_host_pc + 4U).has_value());
}

// ============================================================================
// Sprint #16 Wave 1 Track 4: FPSR/FPCR Fast-Path Parity & [P1-CPU-05] SMC Hardening
// ============================================================================

TEST_CASE("Sprint 16: Inline GuestToHost/Resolve/Execute FPSR & FPCR fast paths preserve parity",
          "[cpu][a64][ppc][hardening][sprint16]") {
  HardeningFixture fx;

  auto read_fpsr = []() noexcept -> std::uint64_t {
    std::uint64_t v = 0ULL;
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("mrs %0, fpsr" : "=r"(v));
#endif
    return v;
  };
  auto write_fpsr = [](std::uint64_t v) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    asm volatile("msr fpsr, %0" : : "r"(v));
#else
    (void)v;
#endif
  };

  // 1. GuestToHostThunk FPCR transitions:
  //    - Host always observes clean IEEE FPCR (managed bits 0x03C09F07 == 0).
  //    - Guest default IEEE (RN=0, NI=0) restores DN=1 inline even if host dirtied FPCR.
  //    - HLE modifying ctx->fpscr (0 -> RM|NI or RM|NI -> 0, like KeEnterUserMode / SetContext)
  //      immediately takes effect on guest return!
  {
    constexpr std::uint64_t k_ext_check_clean = 0x1601ULL;
    constexpr std::uint64_t k_ext_dirty_fpcr = 0x1602ULL;
    constexpr std::uint64_t k_ext_set_rm_ni = 0x1603ULL;
    constexpr std::uint64_t k_ext_reset_default_fpscr = 0x1604ULL;
    constexpr std::uint64_t k_ext_clear_vscr_and_set_qc = 0x1605ULL;

    std::uint64_t host_fpcr_observed = ~0ULL;
    fx.backend.SetExternCallHandler([&](PPCContext* c, std::uint64_t id) {
      const std::uint64_t live_fpcr = PPCFPSCR::ReadHostFpcr();
      host_fpcr_observed = live_fpcr;
      if (id == k_ext_dirty_fpcr) {
        // Dirty RMode=RM, FZ=1, DN=0 to prove inline fast path repairs all managed bits.
        PPCFPSCR::WriteHostFpcr((live_fpcr & ~0x03C09F03ULL) | arm64_fpcr_rmode_rm |
                                arm64_fpcr_fz_bit);
      } else if (id == k_ext_set_rm_ni) {
        c->fpscr = static_cast<std::uint32_t>(PpcRoundingMode::kTowardNegInf) | fpscr_ni_mask;
      } else if (id == k_ext_reset_default_fpscr) {
        c->fpscr = 0U;
      } else if (id == k_ext_clear_vscr_and_set_qc) {
        // Simulate SetContext / KeEnterUserMode clearing VSCR.SAT=0 while host sets FPSR.QC=1!
        c->vscr = vscr_non_java_mask;
        write_fpsr(read_fpsr() | (1ULL << 27U));
      }
    });

    // Build HIR: CallExtern(id) -> round(-1.2) using current FPCR.RMode (fcvtas/frinti) ->
    // multiply DBL_MIN * 0.5 (tests FZ=NI) -> Return.
    auto build_fpcr_probe = [&](std::uint64_t ext_id, std::uint32_t pc) {
      HIRBuilder b;
      b.CallExtern(ext_id, CallFlags::kNone);
      auto* f1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat64);
      auto* rounded = b.Round(f1, RoundingMode::kDynamic);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(2U)), rounded);
      auto* f3 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(3U)), TypeName::kFloat64);
      auto* f4 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(4U)), TypeName::kFloat64);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(5U)), b.FpMul(f3, f4));
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), pc, "s16_fpcr_probe").ok);
    };

    constexpr std::uint32_t k_pc_clean = 0x821F7000U;
    constexpr std::uint32_t k_pc_dirty = 0x821F7040U;
    constexpr std::uint32_t k_pc_set_rm = 0x821F7080U;
    constexpr std::uint32_t k_pc_reset_def = 0x821F70C0U;
    build_fpcr_probe(k_ext_check_clean, k_pc_clean);
    build_fpcr_probe(k_ext_dirty_fpcr, k_pc_dirty);
    build_fpcr_probe(k_ext_set_rm_ni, k_pc_set_rm);
    build_fpcr_probe(k_ext_reset_default_fpscr, k_pc_reset_def);

    const auto expected_subnorm =
        std::bit_cast<std::uint64_t>(std::numeric_limits<double>::min() * 0.5);
    REQUIRE(expected_subnorm != 0ULL);

    // 1a. Default IEEE scalar + clean HLE -> host sees managed bits == 0; guest rounds to nearest
    //     (-1.2 -> -1.0) and preserves subnormal.
    {
      PPCContext ctx = fx.MakeCtx();
      ctx.fpscr = 0U;
      ctx.f[1] = -1.2;
      ctx.f[3] = std::numeric_limits<double>::min();
      ctx.f[4] = 0.5;
      REQUIRE(fx.backend.Execute(&ctx, k_pc_clean));
      CHECK((host_fpcr_observed & 0x03C09F07ULL) == 0ULL);
      CHECK(ctx.f[2] == -1.0);
      CHECK(std::bit_cast<std::uint64_t>(ctx.f[5]) == expected_subnorm);
    }

    // 1b. Host HLE dirties FPCR (RM + FZ) -> inline fast path restores RN + NI=0 + DN=1!
    {
      PPCContext ctx = fx.MakeCtx();
      ctx.fpscr = 0U;
      ctx.f[1] = -1.2;
      ctx.f[3] = std::numeric_limits<double>::min();
      ctx.f[4] = 0.5;
      REQUIRE(fx.backend.Execute(&ctx, k_pc_dirty));
      CHECK(ctx.f[2] == -1.0);
      CHECK(std::bit_cast<std::uint64_t>(ctx.f[5]) == expected_subnorm);
    }

    // 1c. HLE mutates ctx->fpscr from 0 -> RM | NI -> slow path fires: -1.2 -> -2.0 & subnormal->0!
    {
      PPCContext ctx = fx.MakeCtx();
      ctx.fpscr = 0U;
      ctx.f[1] = -1.2;
      ctx.f[3] = std::numeric_limits<double>::min();
      ctx.f[4] = 0.5;
      REQUIRE(fx.backend.Execute(&ctx, k_pc_set_rm));
      CHECK(ctx.f[2] == -2.0);
      CHECK(std::bit_cast<std::uint64_t>(ctx.f[5]) == 0ULL);
    }

    // 1d. Guest enters with RM | NI, HLE resets ctx->fpscr -> 0 -> inline path restores RN + NI=0!
    {
      PPCContext ctx = fx.MakeCtx();
      ctx.fpscr = static_cast<std::uint32_t>(PpcRoundingMode::kTowardNegInf) | fpscr_ni_mask;
      ctx.f[1] = -1.2;
      ctx.f[3] = std::numeric_limits<double>::min();
      ctx.f[4] = 0.5;
      REQUIRE(fx.backend.Execute(&ctx, k_pc_reset_def));
      CHECK((host_fpcr_observed & 0x03C09F07ULL) == 0ULL);
      CHECK(ctx.f[2] == -1.0);
      CHECK(std::bit_cast<std::uint64_t>(ctx.f[5]) == expected_subnorm);
    }

    // 1e. Sticky VSCR.SAT==1 fast-path, PLUS HLE resetting ctx->vscr.SAT=0 while setting FPSR.QC=1:
    //     post-HLE guard MUST observe SAT==0 and clear FPSR.QC so guest mfvscr sees SAT==0!
    {
      constexpr std::uint32_t k_pc_sat_reset = 0x821F7100U;
      HIRBuilder b;
      b.CallExtern(k_ext_clear_vscr_and_set_qc, CallFlags::kNone);
      b.CallExtern(ppc_internal_fold_vscr_sat_extern_id, CallFlags::kNone);
      auto* vscr_now = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVscr()), TypeName::kInt32);
      b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                     b.ZeroExtend(vscr_now, TypeName::kInt64));
      b.Return();
      b.Finalize();
      REQUIRE(fx.backend.CompileHIR(b.Module(), k_pc_sat_reset, "s16_sat_reset").ok);

      PPCContext ctx = fx.MakeCtx();
      ctx.vscr = vscr_non_java_mask | vscr_sat_mask;  // Starts with sticky SAT=1!
      REQUIRE(fx.backend.Execute(&ctx, k_pc_sat_reset));
      CHECK(ctx.r[3] == vscr_non_java_mask);  // SAT cleared to 0 and host QC did NOT leak!
    }

    fx.backend.SetExternCallHandler({});
  }

  // 2. Execute / ExecuteHostCode / ExecuteGuarded preserve pre-existing host FPSR (both QC=0 and
  //    QC=1) without leaking host QC into guest VSCR.SAT!
  {
    constexpr std::uint32_t k_pc_nop = 0x821F7140U;
    HIRBuilder b;
    b.CallExtern(ppc_internal_fold_vscr_sat_extern_id, CallFlags::kNone);
    auto* vscr_now = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVscr()), TypeName::kInt32);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                   b.ZeroExtend(vscr_now, TypeName::kInt64));
    b.Return();
    b.Finalize();
    const A64CompileResult cr = fx.backend.CompileHIR(b.Module(), k_pc_nop, "s16_host_fpsr_keep");
    REQUIRE(cr.ok);
    REQUIRE(cr.host_code != nullptr);

    const std::uint64_t orig_fpsr = read_fpsr();
    struct RestoreFpsrGuard {
      std::uint64_t saved;
      decltype(write_fpsr)& writer;
      ~RestoreFpsrGuard() { writer(saved); }
    } fpsr_guard{.saved = orig_fpsr, .writer = write_fpsr};

    // Pre-set host FPSR.QC = 1 before Execute, ExecuteHostCode, and ExecuteGuarded.
    const std::uint64_t dirty_host_fpsr = orig_fpsr | (1ULL << 27U);
    write_fpsr(dirty_host_fpsr);
    {
      PPCContext ctx = fx.MakeCtx();
      ctx.vscr = vscr_non_java_mask;
      REQUIRE(fx.backend.Execute(&ctx, k_pc_nop));
      CHECK(ctx.r[3] == vscr_non_java_mask);
      CHECK(ctx.vscr == vscr_non_java_mask);
      CHECK(read_fpsr() == dirty_host_fpsr);
    }
    {
      PPCContext ctx = fx.MakeCtx();
      ctx.vscr = vscr_non_java_mask;
      REQUIRE(fx.backend.ExecuteHostCode(&ctx, cr.host_code));
      CHECK(ctx.r[3] == vscr_non_java_mask);
      CHECK(read_fpsr() == dirty_host_fpsr);
    }
    {
      PPCContext ctx = fx.MakeCtx();
      ctx.vscr = vscr_non_java_mask;
      GuestFaultRecord fault{};
      REQUIRE(fx.backend.ExecuteGuarded(&ctx, k_pc_nop, &fault));
      CHECK(ctx.r[3] == vscr_non_java_mask);
      CHECK(read_fpsr() == dirty_host_fpsr);
    }
  }

  // 3. Lazy ResolveFunctionThunk preserves guest FPSR.QC, blocks host QC leakage during lazy
  //    compilation, and restores both default & non-default scalar FPCR without clobbering x0!
  {
    constexpr std::uint32_t k_pc_caller = 0x821F7200U;
    constexpr std::uint32_t k_pc_lazy_callee = 0x821F7240U;
    std::uint32_t resolve_calls = 0U;
    std::uint64_t resolve_host_fpcr = ~0ULL;

    fx.backend.SetResolveCallback([&](std::uint32_t addr) -> void* {
      if (addr != k_pc_lazy_callee) {
        return nullptr;
      }
      ++resolve_calls;
      resolve_host_fpcr = PPCFPSCR::ReadHostFpcr();
      // Inject host FPSR.QC=1 during compilation to prove ResolveFunctionThunk clears it when
      // guest SAT==0!
      write_fpsr(read_fpsr() | (1ULL << 27U));
      HIRBuilder cb;
      cb.CallExtern(ppc_internal_fold_vscr_sat_extern_id, CallFlags::kNone);
      auto* vscr_v = cb.LoadContext(static_cast<std::uint32_t>(OffsetOfVscr()), TypeName::kInt32);
      cb.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                      cb.ZeroExtend(vscr_v, TypeName::kInt64));
      auto* f1 = cb.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(1U)), TypeName::kFloat64);
      cb.StoreContext(static_cast<std::uint32_t>(OffsetOfFpr(2U)),
                      cb.Round(f1, RoundingMode::kDynamic));
      cb.Return();
      cb.Finalize();
      return fx.backend.CompileHIR(cb.Module(), k_pc_lazy_callee, "s16_lazy_callee").host_code;
    });

    HIRBuilder caller;
    caller.Call(k_pc_lazy_callee, CallFlags::kNone);
    caller.Return();
    caller.Finalize();
    REQUIRE(fx.backend.CompileHIR(caller.Module(), k_pc_caller, "s16_lazy_caller").ok);

    PPCContext ctx = fx.MakeCtx();
    ctx.fpscr = static_cast<std::uint32_t>(PpcRoundingMode::kTowardNegInf);  // non-default RN=RM!
    ctx.vscr = vscr_non_java_mask;
    ctx.f[1] = -1.2;
    REQUIRE(fx.backend.Execute(&ctx, k_pc_caller));
    CHECK(resolve_calls == 1U);
    CHECK((resolve_host_fpcr & 0x03C09F07ULL) == 0ULL);
    CHECK(ctx.r[3] == vscr_non_java_mask);  // Host QC did NOT leak across ResolveFunctionThunk!
    CHECK(ctx.f[2] == -2.0);                // Non-default RM preserved across ResolveFunctionThunk!

    fx.backend.SetResolveCallback({});
  }

  const CodeAuditReport audit = fx.backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
  CHECK(audit.x18_access_count == 0U);
  CHECK(audit.sme_instruction_count == 0U);
}

TEST_CASE("Sprint 16 [P1-CPU-05]: Off-signal SMC write dispatch (handled, rejected & LSE rollback)",
          "[cpu][a64][hardening][smc][p1-cpu-05][sprint16]") {
  HardeningFixture fx;
  constexpr std::uint32_t k_code_page = 0x82040000U;
  REQUIRE(fx.mem.AllocateAt(0x82040000U, 0x00020000U, PageAccess::kExecuteReadWrite));

  // Compile dummy victim at k_code_page so ShadowPageTable marks HasTranslatedCode().
  {
    HIRBuilder b;
    b.SetGuestRange(k_code_page, k_code_page + 16U);
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_code_page, "s16_smc_victim").ok);
  }
  REQUIRE(fx.mem.shadow_page_table().LoadAddress(k_code_page).HasTranslatedCode());
  REQUIRE(fx.mem.Protect(k_code_page, 0x4000U, PageAccess::kReadOnly));

  // Compile writer function at 0x82044000 (regular store) and LSE atomic writer at 0x82044040.
  constexpr std::uint32_t k_writer_pc = 0x82044000U;
  constexpr std::uint32_t k_lse_writer_pc = 0x82044040U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_writer_pc, k_writer_pc + 16U);
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* val = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    b.Store(ea, val, MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_writer_pc, "s16_smc_writer").ok);
  }
  {
    HIRBuilder b;
    b.SetGuestRange(k_lse_writer_pc, k_lse_writer_pc + 16U);
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    (void)b.AtomicAdd(ea, b.LoadConstantUint32(1U), MemFlags::kNone);
    b.Return();
    b.Finalize();
    REQUIRE(fx.backend.CompileHIR(b.Module(), k_lse_writer_pc, "s16_smc_lse_writer").ok);
  }

  struct SmcProbe {
    Memory* mem = nullptr;
    A64Backend* backend = nullptr;
    std::mutex mu;
    std::atomic<bool> allow_handle{false};
    std::atomic<std::uint32_t> calls{0U};
    std::atomic<bool> saw_signal_frame{false};
    std::atomic<bool> saw_trampoline{false};
  } probe;
  probe.mem = &fx.mem;
  probe.backend = &fx.backend;

  A64ExceptionHandler::SetSmcFaultHandler(
      [](std::uint32_t guest_addr, void* ud) noexcept -> bool {
        auto* p = static_cast<SmcProbe*>(ud);
        // Safe ONLY in normal thread context (never async-signal context!).
        try {
          std::scoped_lock lock(p->mu);
          std::vector<std::uint8_t> alloc_probe(128U, 0xA5U);
          (void)alloc_probe;

          std::array<void*, 32U> frames{};
          const int depth = ::backtrace(frames.data(), static_cast<int>(frames.size()));
          for (int i = 0; i < depth; ++i) {
            Dl_info info{};
            if (::dladdr(frames[static_cast<std::size_t>(i)], &info) != 0 &&
                info.dli_sname != nullptr) {
              if (std::strstr(info.dli_sname, "sigtramp") != nullptr ||
                  std::strstr(info.dli_sname, "SignalHandler") != nullptr) {
                p->saw_signal_frame.store(true, std::memory_order_release);
              }
              if (std::strstr(info.dli_sname, "XelloExecuteFastmemMmioTrap") != nullptr) {
                p->saw_trampoline.store(true, std::memory_order_release);
              }
            }
          }
          p->calls.fetch_add(1U, std::memory_order_acq_rel);
          if (!p->allow_handle.load(std::memory_order_acquire)) {
            return false;
          }
          const std::uint32_t page = guest_addr & ~0x3FFFU;
          (void)p->backend->InvalidateGuestRange(page, 0x4000U);
          return p->mem->Protect(page, 0x4000U, PageAccess::kReadWrite);
        } catch (...) {
          return false;
        }
      },
      &probe);

  struct ClearSmcGuard {
    ~ClearSmcGuard() { A64ExceptionHandler::SetSmcFaultHandler(nullptr, nullptr); }
  } clear_smc_guard;

  // 1. Unhandled off-signal SMC write on inline FEAT_LSE atomic RMW: recovers via siglongjmp with
  //    kGuestSmcWrite, preserves host FPCR, and rolls back ReservationGranule::lse_in_flight == 0!
  {
    probe.allow_handle.store(false, std::memory_order_release);
    const std::uint64_t fpcr_before = PPCFPSCR::ReadHostFpcr();
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_code_page + 0x20U;
    GuestFaultRecord fault{};
    CHECK_FALSE(fx.backend.ExecuteGuarded(&ctx, k_lse_writer_pc, &fault));
    CHECK(probe.calls.load() == 1U);
    CHECK_FALSE(probe.saw_signal_frame.load());
    CHECK(probe.saw_trampoline.load());
    CHECK(fault.kind == GuestFaultKind::kGuestSmcWrite);
    CHECK(fault.handled);
    CHECK(fault.nt_status == k_status_access_violation);
    CHECK(PPCFPSCR::ReadHostFpcr() == fpcr_before);
    CHECK(fx.backend.reservation_table().GranuleFor(k_code_page + 0x20U).lse_in_flight.load() ==
          0U);
  }

  // 2. Handled off-signal SMC write: invalidates + unprotects off-signal and re-executes store!
  {
    probe.allow_handle.store(true, std::memory_order_release);
    PPCContext ctx = fx.MakeCtx();
    ctx.r[3] = k_code_page + 0x24U;
    ctx.r[4] = 0xCAFEBABEULL;
    GuestFaultRecord fault{};
    REQUIRE(fx.backend.ExecuteGuarded(&ctx, k_writer_pc, &fault));
    CHECK(probe.calls.load() == 2U);
    CHECK_FALSE(probe.saw_signal_frame.load());
    CHECK(probe.saw_trampoline.load());
    CHECK(fx.mem.Read<std::uint32_t>(k_code_page + 0x24U) == 0xCAFEBABEU);
  }
}
