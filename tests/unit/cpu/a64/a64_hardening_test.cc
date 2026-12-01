// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_module.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/cpu/ppc/ppc_frontend.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"

#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <csetjmp>
#include <cstdint>
#include <cstring>
#include <libkern/OSCacheControl.h>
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

  auto decode_branch_rel_words = [](std::uint32_t w) -> std::int32_t {
    if ((w & 0xFC000000U) == 0x14000000U) {  // B imm26
      const std::uint32_t raw = w & 0x03FFFFFFU;
      return static_cast<std::int32_t>(raw << 6U) >> 6;
    }
    if ((w & 0xFF000010U) == 0x54000000U || (w & 0x7E000000U) == 0x34000000U) {  // B.cond / CB(N)Z
      const std::uint32_t raw = (w >> 5U) & 0x7FFFFU;
      return static_cast<std::int32_t>(raw << 13U) >> 13;
    }
    if ((w & 0x7E000000U) == 0x36000000U) {  // TB(N)Z
      const std::uint32_t raw = (w >> 5U) & 0x3FFFU;
      return static_cast<std::int32_t>(raw << 18U) >> 18;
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
    for (int i = 0; i < 4; ++i) {
      CHECK(c2.v[3].f32[i] == 11.0F);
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
      for (int i = 0; i < 4; ++i) {
        CHECK(c3.v[3].f32[i] == (1.0F + static_cast<float>(n) * 3.0F));
      }
    }
  }
}
