// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/cvar.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_pass.h"

#include <array>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <vector>

using namespace xello::cpu::hir;

namespace {

std::size_t CountOpcode(const HIRModule& mod, Opcode op) {
  std::size_t n = 0U;
  for (const HIRBlock* b = mod.EntryBlock(); b != nullptr; b = b->next) {
    for (const HIRInstr* i = b->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == op) {
        ++n;
      }
    }
  }
  return n;
}

const HIRInstr* FindFirstOpcode(const HIRModule& mod, Opcode op) {
  for (const HIRBlock* b = mod.EntryBlock(); b != nullptr; b = b->next) {
    for (const HIRInstr* i = b->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == op) {
        return i;
      }
    }
  }
  return nullptr;
}

}  // namespace

TEST_CASE("ControlFlowAnalysisPass computes RPO, dominance, and loop headers", "[hir]") {
  HIRBuilder b;
  HIRLabel* header = b.NewLabel("loop_header");
  HIRLabel* exit_lbl = b.NewLabel("exit");

  HIRValue* init = b.LoadContext(0U, TypeName::kInt32);
  b.StoreContext(4U, init);

  b.MarkLabel(header);
  HIRValue* cur = b.LoadContext(4U, TypeName::kInt32);
  HIRValue* next_val = b.Sub(cur, b.LoadConstantInt32(1));
  b.StoreContext(4U, next_val);
  HIRValue* keep_going = b.CompareSgt(next_val, b.LoadConstantInt32(0));
  b.BranchTrue(keep_going, header);

  b.MarkLabel(exit_lbl);
  b.Return();
  b.Finalize();

  ControlFlowAnalysisPass cfa;
  CompilerOptions opts;
  cfa.Run(b.Module(), opts);

  REQUIRE(b.Module().BlockCount() == 3U);
  const HIRBlock* entry_blk = b.Module().EntryBlock();
  const HIRBlock* loop_blk = header->block;
  const HIRBlock* exit_blk = exit_lbl->block;

  CHECK(entry_blk->reachable);
  CHECK(loop_blk->reachable);
  CHECK(exit_blk->reachable);
  CHECK(loop_blk->is_loop_header);
  CHECK(!entry_blk->is_loop_header);
  CHECK(entry_blk->Dominates(loop_blk));
  CHECK(entry_blk->Dominates(exit_blk));
  CHECK(loop_blk->Dominates(exit_blk));
  CHECK(!exit_blk->Dominates(loop_blk));
  CHECK(HIRValidator::Validate(b.Module()).valid);
}

TEST_CASE("ControlFlowSimplificationPass folds constant branches, trampolines, and dead blocks",
          "[hir]") {
  HIRBuilder b;
  HIRLabel* dead_blk = b.NewLabel("dead");
  HIRLabel* tramp = b.NewLabel("trampoline");
  HIRLabel* target = b.NewLabel("target");

  // Always-taken constant branch bypasses dead_blk and trampoline.
  b.BranchTrue(b.LoadConstantUint8(1U), tramp);

  b.MarkLabel(dead_blk);
  b.StoreContext(0U, b.LoadConstantInt32(999));
  b.Branch(target);

  b.MarkLabel(tramp);
  b.Branch(target);

  b.MarkLabel(target);
  b.StoreContext(8U, b.LoadConstantInt32(42));
  b.Return();
  b.Finalize();

  ControlFlowSimplificationPass cfs;
  CompilerOptions opts;
  CHECK(cfs.Run(b.Module(), opts));
  CHECK(HIRValidator::Validate(b.Module()).valid);
  // Dead block and trampoline eliminated; remaining blocks merged into 1 single block!
  CHECK(b.Module().BlockCount() == 1U);
  CHECK(CountOpcode(b.Module(), Opcode::kBranch) == 0U);
  CHECK(CountOpcode(b.Module(), Opcode::kBranchTrue) == 0U);
  CHECK(CountOpcode(b.Module(), Opcode::kStoreContext) == 1U);
}

TEST_CASE("ContextPromotionPass promotes slots, eliminates dead stores, and honors debug bypass",
          "[hir]") {
  auto build_sample = [](HIRBuilder& b) {
    HIRValue* v0 = b.LoadContext(24U, TypeName::kInt64);
    HIRValue* v0_dup = b.LoadContext(24U, TypeName::kInt64);  // Redundant load -> reuse v0
    HIRValue* sum = b.Add(v0, v0_dup);
    b.StoreContext(24U, sum);                             // Dead store (overwritten below)
    HIRValue* v1 = b.LoadContext(24U, TypeName::kInt64);  // Forwarded from `sum`
    HIRValue* sum2 = b.Add(v1, b.LoadConstantInt64(10));
    b.StoreContext(24U, sum2);  // Final live store
    // Same-width type reinterpretation (i64 -> f64) converts load into kCast.
    HIRValue* fval = b.LoadContext(24U, TypeName::kFloat64);
    b.StoreContext(32U, fval);
    // Call clobbers tracked context state so prior stores stay live and subsequent loads stay.
    b.Call(0x82003000U);
    HIRValue* after_call = b.LoadContext(24U, TypeName::kInt64);
    b.StoreContext(40U, after_call);
    b.Return();
    b.Finalize();
  };

  SECTION("Enabled promotion collapses redundant loads and dead stores") {
    HIRBuilder b;
    build_sample(b);

    CompilerOptions opts;
    opts.store_all_context_values = false;
    ContextPromotionPass pass;
    CHECK(pass.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);

    // Only initial load (before call) and post-call load remain.
    CHECK(CountOpcode(b.Module(), Opcode::kLoadContext) == 2U);
    // Dead intermediate store at +24 eliminated; 3 live stores (+24, +32, +40) remain.
    CHECK(CountOpcode(b.Module(), Opcode::kStoreContext) == 3U);
    CHECK(CountOpcode(b.Module(), Opcode::kCast) == 1U);
  }

  SECTION("store_all_context_values == true skips promotion completely") {
    HIRBuilder b;
    build_sample(b);

    CompilerOptions opts;
    opts.store_all_context_values = true;
    ContextPromotionPass pass;
    CHECK(!pass.Run(b.Module(), opts));
    CHECK(CountOpcode(b.Module(), Opcode::kLoadContext) == 5U);
    CHECK(CountOpcode(b.Module(), Opcode::kStoreContext) == 4U);
  }

  SECTION("CVar cpu.store_all_context_values configures CompilerOptions::FromCVars") {
    RegisterHirCVars();
    auto& reg = xello::base::CVarRegistry::Instance();
    CHECK(reg.Set<bool>("cpu.store_all_context_values", true));
    const CompilerOptions opts = CompilerOptions::FromCVars();
    CHECK(opts.store_all_context_values);
    CHECK(reg.Set<bool>("cpu.store_all_context_values", false));
  }
}

TEST_CASE("ConstantPropagationPass folds integer, float, bitop, saturate, carry, and vector ops",
          "[hir]") {
  HIRBuilder b;

  // Integer arithmetic + DidCarry
  HIRValue* wrap_add = b.Add(b.LoadConstantUint32(0xFFFFFFFFU), b.LoadConstantUint32(1U));
  HIRValue* did_c1 = b.DidCarry(wrap_add);
  HIRValue* adc = b.AddWithCarry(b.LoadConstantUint32(10U), b.LoadConstantUint32(20U), did_c1);
  HIRValue* mulhi_u =
      b.MulHi(b.LoadConstantUint64(0x100000000ULL), b.LoadConstantUint64(0x200000000ULL), true);
  HIRValue* bswap = b.ByteSwap(b.LoadConstantUint32(0x12345678U));
  HIRValue* rot = b.RotateLeft(b.LoadConstantUint32(0x80000001U), b.LoadConstantUint8(1U));
  HIRValue* clz = b.CountLeadingZeros(b.LoadConstantUint32(0x00010000U));
  HIRValue* pop = b.PopCount(b.LoadConstantUint32(0xF0F00F0FU));
  HIRValue* sel =
      b.Select(b.LoadConstantUint8(1U), b.LoadConstantInt32(77), b.LoadConstantInt32(88));
  HIRValue* bit_e = b.ExtractBit(b.LoadConstantUint32(0x00000010U), b.LoadConstantUint8(4U));
  HIRValue* bit_s = b.SetBit(b.LoadConstantUint32(0U), b.LoadConstantUint8(3U), bit_e);

  // Saturating float-to-int + DidSaturate (PPC FEAT_FRINTTS semantics)
  HIRValue* nan_f = b.LoadConstantFloat64(std::numeric_limits<double>::quiet_NaN());
  HIRValue* sat_i32 =
      b.Convert(nan_f, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
  HIRValue* did_sat = b.DidSaturate(sat_i32);

  // Scalar FP + PPC fsel (NaN selects false_val!)
  HIRValue* fp_fma = b.FpMulAdd(b.LoadConstantFloat64(2.0), b.LoadConstantFloat64(3.0),
                                b.LoadConstantFloat64(4.0));
  HIRValue* fp_sel_nan = b.FpSelect(nan_f, b.LoadConstantFloat64(1.0), b.LoadConstantFloat64(-9.0));
  HIRValue* fp_is_nan = b.FpIsNan(nan_f);

  // Vector permute + swizzle constant folding
  const Vec128 va = Vec128::FromU32(0x01020304U, 0x05060708U, 0x090A0B0CU, 0x0D0E0F10U);
  const Vec128 vb = Vec128::FromU32(0x11121314U, 0x15161718U, 0x191A1B1CU, 0x1D1E1F20U);
  const Vec128 vswiz_src = b.VecLoadConst(va)->def->src1.value->ConstantVec128();
  (void)vswiz_src;
  HIRValue* vswiz = b.VecSwizzle(b.LoadConstantVec128(va), 0x1BU);  // Reverse 4 words: 3,2,1,0
  HIRValue* vxor = b.VecXor(b.LoadConstantVec128(va), b.LoadConstantVec128(vb));

  b.StoreContext(0U, adc);
  b.StoreContext(8U, mulhi_u);
  b.StoreContext(16U, bswap);
  b.StoreContext(20U, rot);
  b.StoreContext(24U, clz);
  b.StoreContext(28U, pop);
  b.StoreContext(32U, sel);
  b.StoreContext(36U, bit_s);
  b.StoreContext(40U, sat_i32);
  b.StoreContext(44U, did_sat);
  b.StoreContext(48U, fp_fma);
  b.StoreContext(56U, fp_sel_nan);
  b.StoreContext(64U, fp_is_nan);
  b.StoreContext(80U, vswiz);
  b.StoreContext(96U, vxor);
  b.Return();
  b.Finalize();

  ConstantPropagationPass cp;
  DeadCodeEliminationPass dce;
  CompilerOptions opts;
  CHECK(cp.Run(b.Module(), opts));
  dce.Run(b.Module(), opts);
  CHECK(HIRValidator::Validate(b.Module()).valid);

  // Read back every folded constant stored into context slots.
  std::unordered_map<std::uint64_t, const HIRValue*> stored;
  for (const HIRInstr* i = b.Module().EntryBlock()->instr_head; i != nullptr; i = i->next) {
    if (i->opcode == Opcode::kStoreContext) {
      stored[i->src1.offset] = i->src2.value;
    }
  }

  REQUIRE(stored[0U]->IsConstant());
  CHECK(stored[0U]->ConstantUint32() == 31U);  // 10 + 20 + carry(1)
  CHECK(stored[8U]->ConstantUint64() == 2ULL);
  CHECK(stored[16U]->ConstantUint32() == 0x78563412U);
  CHECK(stored[20U]->ConstantUint32() == 0x00000003U);
  CHECK(stored[24U]->ConstantUint32() == 15U);
  CHECK(stored[28U]->ConstantUint32() == 16U);
  CHECK(stored[32U]->ConstantInt32() == 77);
  CHECK(stored[36U]->ConstantUint32() == 8U);
  CHECK(stored[40U]->ConstantInt32() == std::numeric_limits<std::int32_t>::min());
  CHECK(stored[44U]->ConstantUint8() == 1U);
  CHECK(stored[48U]->ConstantFloat64() == Catch::Approx(10.0));
  CHECK(stored[56U]->ConstantFloat64() == Catch::Approx(-9.0));
  CHECK(stored[64U]->ConstantUint8() == 1U);
  CHECK(stored[80U]->ConstantVec128().AsU32()[0] == 0x0D0E0F10U);
  CHECK(stored[80U]->ConstantVec128().AsU32()[3] == 0x01020304U);
  CHECK(stored[96U]->ConstantVec128().AsU32()[0] == (0x01020304U ^ 0x11121314U));
}

TEST_CASE("SimplificationPass, ValueReductionPass, and DCE collapse algebraic chains", "[hir]") {
  HIRBuilder b;
  HIRValue* x = b.LoadContext(0U, TypeName::kInt32);
  HIRValue* x8 = b.LoadContext(4U, TypeName::kInt8);

  // Algebraic identities
  HIRValue* t1 = b.Add(x, b.LoadConstantInt32(0));
  HIRValue* t2 = b.Mul(t1, b.LoadConstantInt32(1));
  HIRValue* t3 = b.ByteSwap(b.ByteSwap(t2));
  HIRValue* t4 = b.Xor(t3, t3);  // -> 0
  HIRValue* t5 = b.Or(t3, t4);   // -> x

  // Redundant masks & extensions
  HIRValue* zext = b.ZeroExtend(x8, TypeName::kInt32);
  HIRValue* masked = b.And(zext, b.LoadConstantUint32(0xFFU));
  HIRValue* trunc_back = b.Truncate(masked, TypeName::kInt8);
  HIRValue* impossible_cmp = b.CompareEq(zext, b.LoadConstantUint32(300U));  // -> 0

  // Dead instruction chain + volatile load preservation
  HIRValue* dead_calc = b.Mul(x, b.LoadConstantInt32(12345));
  (void)dead_calc;
  HIRValue* dead_vol = b.Load(x, TypeName::kInt32, MemFlags::kVolatile);
  (void)dead_vol;

  b.StoreContext(8U, t5);
  b.StoreContext(12U, trunc_back);
  b.StoreContext(16U, impossible_cmp);
  b.Return();
  b.Finalize();

  CompilerOptions opts;
  SimplificationPass simp;
  ValueReductionPass vr;
  DeadCodeEliminationPass dce;
  CHECK(simp.Run(b.Module(), opts));
  CHECK(vr.Run(b.Module(), opts));
  (void)simp.Run(b.Module(), opts);
  CHECK(dce.Run(b.Module(), opts));
  CHECK(HIRValidator::Validate(b.Module()).valid);

  CHECK(CountOpcode(b.Module(), Opcode::kByteSwap) == 0U);
  CHECK(CountOpcode(b.Module(), Opcode::kMul) == 0U);
  CHECK(CountOpcode(b.Module(), Opcode::kXor) == 0U);
  CHECK(CountOpcode(b.Module(), Opcode::kAnd) == 0U);
  CHECK(CountOpcode(b.Module(), Opcode::kCompareEq) == 0U);
  // Volatile load MUST NOT be eliminated by DCE!
  CHECK(CountOpcode(b.Module(), Opcode::kLoad) == 1U);
}

TEST_CASE("MemorySequenceCombinationPass fuses endian swaps, annotates vlow, and lowers FEAT_LSE",
          "[hir]") {
  SECTION("ByteSwap fusion, double-swap elision, and kKnownVirtualLow annotation") {
    HIRBuilder b;
    // Context offset 8 simulates guest stack pointer r1 (< 0xA0000000).
    HIRValue* sp = b.LoadContext(8U, TypeName::kInt64);
    HIRValue* ea_stack = b.Add(sp, b.LoadConstantInt64(0x20));
    HIRValue* ea_phys = b.LoadConstantUint32(0xA0100000U);
    HIRValue* ea_e000 = b.LoadConstantUint32(0xE0002000U);

    // Load + ByteSwap -> Load(kBigEndian | kKnownVirtualLow)
    HIRValue* raw = b.Load(ea_stack, TypeName::kInt32);
    HIRValue* val = b.ByteSwap(raw);

    // Double-swap elision: ByteSwap(Load(kBigEndian)) -> Load(kNone)
    HIRValue* raw_be = b.Load(ea_phys, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* dbl_elided = b.ByteSwap(raw_be);

    // ByteSwap + Store -> Store(kBigEndian | kKnownVirtualLow)
    HIRValue* sum = b.Add(val, dbl_elided);
    HIRValue* to_be = b.ByteSwap(sum);
    b.Store(ea_stack, to_be);

    // 0xE0000000 store must NOT receive kKnownVirtualLow or kKnownPhysicalDirect
    b.Store(ea_e000, sum);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.AddKnownVirtualLowContextOffset(8U);

    MemorySequenceCombinationPass msc;
    CHECK(msc.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);
    CHECK(CountOpcode(b.Module(), Opcode::kByteSwap) == 0U);

    std::vector<const HIRInstr*> loads;
    std::vector<const HIRInstr*> stores;
    for (const HIRInstr* i = b.Module().EntryBlock()->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == Opcode::kLoad) {
        loads.push_back(i);
      } else if (i->opcode == Opcode::kStore) {
        stores.push_back(i);
      }
    }
    REQUIRE(loads.size() == 2U);
    REQUIRE(stores.size() == 2U);

    const auto l0 = static_cast<MemFlags>(loads[0]->flags);
    CHECK(HasMemFlag(l0, MemFlags::kBigEndian));
    CHECK(HasMemFlag(l0, MemFlags::kKnownVirtualLow));

    const auto l1 = static_cast<MemFlags>(loads[1]->flags);
    CHECK(!HasMemFlag(l1, MemFlags::kBigEndian));  // Double-swap elided!
    CHECK(HasMemFlag(l1, MemFlags::kKnownPhysicalDirect));
    CHECK(!HasMemFlag(l1, MemFlags::kKnownVirtualLow));

    const auto s0 = static_cast<MemFlags>(stores[0]->flags);
    CHECK(HasMemFlag(s0, MemFlags::kBigEndian));
    CHECK(HasMemFlag(s0, MemFlags::kKnownVirtualLow));

    const auto s1 = static_cast<MemFlags>(stores[1]->flags);
    CHECK(!HasMemFlag(s1, MemFlags::kKnownVirtualLow));
    CHECK(!HasMemFlag(s1, MemFlags::kKnownPhysicalDirect));
  }

  SECTION("Canonical LE lwarx+add+stwcx. loop lowers to kAtomicAdd (FEAT_LSE LDADDAL)") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("atomic_add_loop");
    HIRLabel* done = b.NewLabel("done");

    HIRValue* addr = b.LoadContext(24U, TypeName::kInt32);
    HIRValue* delta = b.LoadContext(32U, TypeName::kInt32);

    b.MarkLabel(loop);
    HIRValue* old_val = b.LoadAcquireReserve(addr, TypeName::kInt32);
    HIRValue* new_val = b.Add(old_val, delta);
    HIRValue* ok = b.StoreReleaseConditional(addr, new_val);
    b.BranchFalse(ok, loop);

    b.MarkLabel(done);
    b.StoreContext(40U, old_val);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    MemorySequenceCombinationPass msc;
    DeadCodeEliminationPass dce;
    CHECK(msc.Run(b.Module(), opts));
    dce.Run(b.Module(), opts);
    CHECK(HIRValidator::Validate(b.Module()).valid);

    CHECK(CountOpcode(b.Module(), Opcode::kAtomicAdd) == 1U);
    CHECK(CountOpcode(b.Module(), Opcode::kLoadAcquireReserve) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kStoreReleaseConditional) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kBranchFalse) == 0U);
  }

  SECTION("Big-endian lwarx+bswap+add+bswap+stwcx. fuses into kBigEndian kAtomicAdd (BE CASAL)") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("be_add_loop");
    HIRLabel* done = b.NewLabel("done");

    HIRValue* addr = b.LoadContext(24U, TypeName::kInt32);
    HIRValue* delta = b.LoadConstantInt32(1);

    b.MarkLabel(loop);
    HIRValue* old_be = b.LoadAcquireReserve(addr, TypeName::kInt32);
    HIRValue* old_val = b.ByteSwap(old_be);
    HIRValue* new_val = b.Add(old_val, delta);
    HIRValue* new_be = b.ByteSwap(new_val);
    HIRValue* ok = b.StoreReleaseConditional(addr, new_be);
    b.BranchFalse(ok, loop);

    b.MarkLabel(done);
    b.StoreContext(40U, old_val);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    MemorySequenceCombinationPass msc;
    DeadCodeEliminationPass dce;
    CHECK(msc.Run(b.Module(), opts));
    dce.Run(b.Module(), opts);
    CHECK(HIRValidator::Validate(b.Module()).valid);

    CHECK(CountOpcode(b.Module(), Opcode::kByteSwap) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kAtomicAdd) == 1U);
    CHECK(CountOpcode(b.Module(), Opcode::kLoadAcquireReserve) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kStoreReleaseConditional) == 0U);
    const HIRInstr* aadd = FindFirstOpcode(b.Module(), Opcode::kAtomicAdd);
    REQUIRE(aadd != nullptr);
    CHECK(HasMemFlag(static_cast<MemFlags>(aadd->flags), MemFlags::kBigEndian));
  }

  SECTION("Canonical 2-block CAS loop lowers to kAtomicCompareExchange (FEAT_LSE CASAL)") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("cas_loop");
    HIRLabel* exit_lbl = b.NewLabel("cas_exit");

    HIRValue* addr = b.LoadContext(24U, TypeName::kInt32);
    HIRValue* expected = b.LoadContext(32U, TypeName::kInt32);
    HIRValue* desired = b.LoadContext(40U, TypeName::kInt32);

    b.MarkLabel(loop);
    HIRValue* old_be = b.LoadAcquireReserve(addr, TypeName::kInt32);
    HIRValue* old_val = b.ByteSwap(old_be);
    HIRValue* ne = b.CompareNe(old_val, expected);
    b.BranchTrue(ne, exit_lbl);

    // Fallthrough store block
    HIRValue* des_be = b.ByteSwap(desired);
    HIRValue* ok = b.StoreReleaseConditional(addr, des_be);
    b.BranchFalse(ok, loop);

    b.MarkLabel(exit_lbl);
    b.StoreContext(48U, old_val);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    MemorySequenceCombinationPass msc;
    DeadCodeEliminationPass dce;
    CHECK(msc.Run(b.Module(), opts));
    dce.Run(b.Module(), opts);
    CHECK(HIRValidator::Validate(b.Module()).valid);

    const HIRInstr* cas = FindFirstOpcode(b.Module(), Opcode::kAtomicCompareExchange);
    REQUIRE(cas != nullptr);
    CHECK(HasMemFlag(static_cast<MemFlags>(cas->flags), MemFlags::kBigEndian));
    CHECK(CountOpcode(b.Module(), Opcode::kLoadAcquireReserve) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kStoreReleaseConditional) == 0U);
  }

  SECTION("Canonical 1-block exchange loop lowers to kAtomicExchange (FEAT_LSE SWPAL)") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("xchg_loop");
    HIRLabel* done = b.NewLabel("done");

    HIRValue* addr = b.LoadContext(24U, TypeName::kInt32);
    HIRValue* desired = b.LoadContext(32U, TypeName::kInt32);

    b.MarkLabel(loop);
    HIRValue* old_val = b.LoadAcquireReserve(addr, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* ok = b.StoreReleaseConditional(addr, desired, MemFlags::kBigEndian);
    b.BranchFalse(ok, loop);

    b.MarkLabel(done);
    b.StoreContext(40U, old_val);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    MemorySequenceCombinationPass msc;
    CHECK(msc.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);

    const HIRInstr* xchg = FindFirstOpcode(b.Module(), Opcode::kAtomicExchange);
    REQUIRE(xchg != nullptr);
    CHECK(HasMemFlag(static_cast<MemFlags>(xchg->flags), MemFlags::kBigEndian));
    CHECK(CountOpcode(b.Module(), Opcode::kLoadAcquireReserve) == 0U);
  }
}

TEST_CASE("RegisterAllocationPass respects ARM64 pools, 32 NEON regs, spilling, calls, and vperm",
          "[hir]") {
  SECTION(
      "High pressure (>32 live GPRs and >40 live NEON vectors) spills cleanly with zero overlap") {
    HIRBuilder b;
    std::vector<HIRValue*> gprs;
    std::vector<HIRValue*> vecs;
    gprs.reserve(32U);
    vecs.reserve(40U);

    // Create 32 simultaneously live GPR values (exceeds 21 allocatable ARM64 GPRs).
    for (std::uint32_t i = 0U; i < 32U; ++i) {
      gprs.push_back(b.LoadContext(i * 8U, TypeName::kInt64));
    }
    // Create 40 simultaneously live Vec128 values (exceeds all 32 ARM64 NEON v0..v31).
    for (std::uint32_t i = 0U; i < 40U; ++i) {
      vecs.push_back(b.LoadContext(512U + i * 16U, TypeName::kVec128));
    }

    // Consume all 32 GPRs and all 40 vectors so all intervals overlap simultaneously.
    HIRValue* g_acc = gprs[0];
    for (std::size_t i = 1U; i < gprs.size(); ++i) {
      g_acc = b.Add(g_acc, gprs[i]);
    }
    HIRValue* v_acc = vecs[0];
    for (std::size_t i = 1U; i < vecs.size(); ++i) {
      v_acc = b.VecAdd(v_acc, vecs[i], VecLaneType::kFloat32);
    }
    b.StoreContext(2048U, g_acc);
    b.StoreContext(2064U, v_acc);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    RegisterAllocationPass ra;
    CHECK(ra.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);
    CHECK(b.Module().HasRegisterAllocation());

    // Must never touch pinned registers x16..x23 (incl. x18!), x29, x30, x31.
    CHECK((b.Module().UsedGprMask() & ~opts.allocatable_gpr_mask) == 0U);
    CHECK((b.Module().UsedGprMask() & (1U << 18U)) == 0U);
    // Must exploit all 21 allocatable GPRs and all 32 NEON registers before spilling!
    CHECK(std::popcount(b.Module().UsedGprMask()) == 21);
    CHECK(std::popcount(b.Module().UsedVecMask()) == 32);
    CHECK(b.Module().SpillSlotCount() > 0U);

    // Verify ZERO pairwise interference across ALL assigned values (regs AND spill slots!).
    std::vector<const HIRValue*> vals;
    for (const HIRInstr* i = b.Module().EntryBlock()->instr_head; i != nullptr; i = i->next) {
      if (i->dest != nullptr) {
        CHECK(i->dest->assigned_reg.IsValid());
        vals.push_back(i->dest);
      }
    }
    for (std::size_t i = 0U; i < vals.size(); ++i) {
      for (std::size_t j = i + 1U; j < vals.size(); ++j) {
        const HIRValue* a = vals[i];
        const HIRValue* c = vals[j];
        const bool overlaps = (a->live_start <= c->live_end) && (c->live_start <= a->live_end);
        if (!overlaps) {
          continue;
        }
        if (a->assigned_reg.IsAllocated() && c->assigned_reg.IsAllocated() &&
            a->assigned_reg.reg_class == c->assigned_reg.reg_class) {
          CHECK(a->assigned_reg.reg_index != c->assigned_reg.reg_index);
        }
        if (a->assigned_reg.IsSpilled() && c->assigned_reg.IsSpilled()) {
          CHECK(a->assigned_reg.spill_slot != c->assigned_reg.spill_slot);
        }
      }
    }

    // Verify regalloc annotations appear in Dump().
    const std::string dump = b.Module().Dump();
    CHECK(dump.find("[x") != std::string::npos);
    CHECK(dump.find("[v") != std::string::npos);
    CHECK(dump.find("[spill#") != std::string::npos);
  }

  SECTION(
      "Call-crossing values prefer callee-saved registers and vperm prefers adjacent NEON pair") {
    HIRBuilder b;
    HIRValue* across_call = b.LoadContext(0U, TypeName::kInt64);
    HIRValue* short_lived = b.LoadContext(8U, TypeName::kInt64);
    b.StoreContext(16U, short_lived);
    b.Call(0x82004000U);
    b.StoreContext(24U, across_call);

    // Adjacent pair preference for vperm (NEON TBL {vN, vN+1})
    HIRValue* va = b.LoadContext(512U, TypeName::kVec128);
    HIRValue* vb = b.LoadContext(528U, TypeName::kVec128);
    HIRValue* vc = b.LoadContext(544U, TypeName::kVec128);
    HIRValue* vp = b.VecPermute(va, vb, vc);
    b.StoreContext(560U, vp);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    RegisterAllocationPass ra;
    CHECK(ra.Run(b.Module(), opts));

    // `across_call` crosses kCall -> assigned in callee-saved x24..x28.
    CHECK(across_call->assigned_reg.IsAllocated());
    CHECK(((1U << across_call->assigned_reg.reg_index) & opts.callee_saved_gpr_mask) != 0U);
    // `short_lived` does not cross kCall -> assigned in caller-saved x0..x15.
    CHECK(short_lived->assigned_reg.IsAllocated());
    CHECK(((1U << short_lived->assigned_reg.reg_index) & opts.callee_saved_gpr_mask) == 0U);
    // `va` and `vb` should be placed in adjacent NEON registers!
    REQUIRE(va->assigned_reg.IsAllocated());
    REQUIRE(vb->assigned_reg.IsAllocated());
    const int diff =
        static_cast<int>(vb->assigned_reg.reg_index) - static_cast<int>(va->assigned_reg.reg_index);
    CHECK((diff == 1 || diff == -1));
  }

  SECTION("Loop back-edge extends live intervals across loop body") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("loop");
    HIRLabel* exit_lbl = b.NewLabel("exit");

    HIRValue* invariant = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* limit = b.LoadContext(4U, TypeName::kInt32);

    b.MarkLabel(loop);
    HIRValue* cur = b.LoadContext(8U, TypeName::kInt32);
    HIRValue* sum = b.Add(cur, invariant);
    b.StoreContext(8U, sum);
    HIRValue* cond = b.CompareSlt(sum, limit);
    b.BranchTrue(cond, loop);

    b.MarkLabel(exit_lbl);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    RegisterAllocationPass ra;
    CHECK(ra.Run(b.Module(), opts));
    // `invariant` and `limit` must remain live through the loop's branch instruction!
    const HIRInstr* br = loop->block->instr_tail;
    REQUIRE(br != nullptr);
    CHECK(invariant->live_end >= br->ordinal);
    CHECK(limit->live_end >= br->ordinal);
    CHECK(invariant->assigned_reg.reg_index != sum->assigned_reg.reg_index);
  }
}

TEST_CASE("Full PassManager default pipeline validates after every pass and meets < 5 us/block KPI",
          "[hir]") {
  CompilerOptions opts;
  opts.AddKnownVirtualLowContextOffset(8U);  // r1 stack pointer
  opts.validate_after_each_pass = true;

  PassManager pm;
  pm.AddDefaultPipeline(opts);

  HIRBuilder b;
  auto emit_realistic_function = [&]() {
    b.Reset();
    b.SetGuestRange(0x82010000U, 0x82010080U);
    HIRLabel* loop = b.NewLabel("loop");
    HIRLabel* done = b.NewLabel("done");

    // Block 0: prologue + stack setup + redundant context ops
    HIRValue* sp = b.LoadContext(8U, TypeName::kInt64);
    HIRValue* sp2 = b.LoadContext(8U, TypeName::kInt64);
    HIRValue* arg = b.LoadContext(24U, TypeName::kInt32);
    HIRValue* count = b.Add(arg, b.LoadConstantInt32(0));
    HIRValue* slot_addr = b.Add(sp2, b.LoadConstantInt64(0x10));
    b.StoreContext(32U, b.LoadConstantInt32(0));
    b.StoreContext(32U, count);  // Dead-store overwrites previous store
    HIRValue* raw_init = b.Load(slot_addr, TypeName::kInt32);
    HIRValue* init_val = b.ByteSwap(raw_init);
    b.StoreContext(40U, init_val);

    // Block 1: loop body with endian load/store + vector math
    b.MarkLabel(loop);
    HIRValue* idx = b.LoadContext(32U, TypeName::kInt32);
    HIRValue* elem_off = b.ZeroExtend(b.Shl(idx, b.LoadConstantUint8(2U)), TypeName::kInt64);
    HIRValue* elem_ea = b.Add(sp, elem_off);
    HIRValue* elem_be = b.Load(elem_ea, TypeName::kInt32);
    HIRValue* elem = b.ByteSwap(elem_be);
    HIRValue* acc = b.LoadContext(40U, TypeName::kInt32);
    HIRValue* next_acc = b.Add(acc, elem);
    b.StoreContext(40U, next_acc);
    HIRValue* next_idx = b.Sub(idx, b.LoadConstantInt32(1));
    b.StoreContext(32U, next_idx);
    HIRValue* more = b.CompareSgt(next_idx, b.LoadConstantInt32(0));
    b.BranchTrue(more, loop);

    // Block 2: epilogue with big-endian store back to stack
    b.MarkLabel(done);
    HIRValue* final_val = b.LoadContext(40U, TypeName::kInt32);
    b.Store(slot_addr, b.ByteSwap(final_val));
    b.Return();
    b.Finalize();
  };

  // Correctness check with validation after every single pass.
  emit_realistic_function();
  const PassRunResult run_res = pm.Run(b.Module(), opts);
  INFO("Failed pass: " << run_res.failed_pass);
  CHECK(run_res.ok);
  CHECK(run_res.passes_run >= 8U);
  CHECK(CountOpcode(b.Module(), Opcode::kByteSwap) == 0U);
  CHECK(b.Module().HasRegisterAllocation());

  // Compile-speed benchmark (build + full 9-pass optimize + regalloc).
  // Disable per-pass full validator during timing (production Tier-1 JIT path).
  CompilerOptions fast_opts = opts;
  fast_opts.validate_after_each_pass = false;
  PassManager fast_pm;
  fast_pm.AddDefaultPipeline(fast_opts);

  // Warm up arena slabs once.
  emit_realistic_function();
  (void)fast_pm.Run(b.Module(), fast_opts);

  constexpr std::uint32_t iterations = 2000U;
  constexpr std::uint32_t blocks_per_fn = 3U;
  const auto t0 = std::chrono::steady_clock::now();
  for (std::uint32_t it = 0U; it < iterations; ++it) {
    emit_realistic_function();
    const auto r = fast_pm.Run(b.Module(), fast_opts);
    REQUIRE(r.ok);
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
  const double us_per_block = total_us / static_cast<double>(iterations * blocks_per_fn);

  INFO("HIR build+optimize+regalloc latency: " << us_per_block << " us/basic-block");
#if defined(XELLO_PROFILE) || defined(NDEBUG)
  CHECK(us_per_block < 5.0);
#else
  // Unoptimized Debug (-O0) build budget
  CHECK(us_per_block < 100.0);
#endif
}

TEST_CASE("BUG-06: MemorySequenceCombinationPass rejects boundary-straddling 0x9FFFFFFC/0xDFFFFFFC",
          "[hir][bug06]") {
  HIRBuilder b;
  HIRValue* v32 = b.LoadContext(0U, TypeName::kInt32);
  HIRValue* v64 = b.LoadContext(8U, TypeName::kInt64);
  HIRValue* v128 = b.LoadContext(16U, TypeName::kVec128);

  // 0xA0000000 boundary (kKnownVirtualLow):
  //   0: 4B store at 0x9FFFFFFC (bytes 0x9FFFFFFC..0x9FFFFFFF) -> SAFE kKnownVirtualLow
  //   1: 4B store at 0x9FFFFFFD (straddles into 0xA0000000!)   -> MUST NOT be kKnownVirtualLow
  //   2: 8B store at 0x9FFFFFFC (straddles into 0xA0000003!)   -> MUST NOT be kKnownVirtualLow
  //   3: 16B store at 0x9FFFFFFC (straddles into 0xA000000B!)  -> MUST NOT be kKnownVirtualLow
  //   4: 128B dcbz at 0x9FFFFF80 (bytes 0x9FFFFF80..0x9FFFFFFF)-> SAFE kKnownVirtualLow
  //   5: 128B dcbz at 0x9FFFFFC0 (hi > 0xA0000000 - 128!)      -> MUST NOT be kKnownVirtualLow
  b.Store(b.LoadConstantUint32(0x9FFFFFFCU), v32);
  b.Store(b.LoadConstantUint32(0x9FFFFFFDU), v32);
  b.Store(b.LoadConstantUint32(0x9FFFFFFCU), v64);
  b.Store(b.LoadConstantUint32(0x9FFFFFFCU), v128);
  b.MemsetZero128(b.LoadConstantUint32(0x9FFFFF80U));
  b.MemsetZero128(b.LoadConstantUint32(0x9FFFFFC0U));

  // 0xE0000000 boundary (kKnownPhysicalDirect):
  //   6: 4B store at 0xDFFFFFFC (bytes 0xDFFFFFFC..0xDFFFFFFF) -> SAFE kKnownPhysicalDirect
  //   7: 4B store at 0xDFFFFFFD (straddles into 0xE0000000!)   -> MUST NOT be kKnownPhysicalDirect
  //   8: 8B store at 0xDFFFFFFC (straddles into 0xE0000003!)   -> MUST NOT be kKnownPhysicalDirect
  //   9: 16B store at 0xDFFFFFFC (straddles into 0xE000000B!)  -> MUST NOT be kKnownPhysicalDirect
  //  10: 128B dcbz at 0xDFFFFF80                               -> SAFE kKnownPhysicalDirect
  //  11: 128B dcbz at 0xDFFFFFC0                               -> MUST NOT be kKnownPhysicalDirect
  b.Store(b.LoadConstantUint32(0xDFFFFFFCU), v32);
  b.Store(b.LoadConstantUint32(0xDFFFFFFDU), v32);
  b.Store(b.LoadConstantUint32(0xDFFFFFFCU), v64);
  b.Store(b.LoadConstantUint32(0xDFFFFFFCU), v128);
  b.MemsetZero128(b.LoadConstantUint32(0xDFFFFF80U));
  b.MemsetZero128(b.LoadConstantUint32(0xDFFFFFC0U));

  // Unaligned 8B load at 0xDFFFFFFC must also NOT receive kKnownPhysicalDirect!
  HIRValue* ld8_straddle = b.Load(b.LoadConstantUint32(0xDFFFFFFCU), TypeName::kInt64);
  b.StoreContext(32U, ld8_straddle);
  b.Return();
  b.Finalize();

  CompilerOptions opts{};
  MemorySequenceCombinationPass pass;
  CHECK(pass.Run(b.Module(), opts));
  CHECK(HIRValidator::Validate(b.Module()).valid);

  std::vector<MemFlags> mem_flags;
  MemFlags load_flags = MemFlags::kNone;
  for (const HIRInstr* i = b.Module().EntryBlock()->instr_head; i != nullptr; i = i->next) {
    if (i->opcode == Opcode::kStore || i->opcode == Opcode::kMemsetZero128) {
      mem_flags.push_back(static_cast<MemFlags>(i->flags));
    } else if (i->opcode == Opcode::kLoad) {
      load_flags = static_cast<MemFlags>(i->flags);
    }
  }
  REQUIRE(mem_flags.size() == 12U);

  CHECK(HasMemFlag(mem_flags[0], MemFlags::kKnownVirtualLow));
  CHECK_FALSE(HasMemFlag(mem_flags[1], MemFlags::kKnownVirtualLow));
  CHECK_FALSE(HasMemFlag(mem_flags[2], MemFlags::kKnownVirtualLow));
  CHECK_FALSE(HasMemFlag(mem_flags[3], MemFlags::kKnownVirtualLow));
  CHECK(HasMemFlag(mem_flags[4], MemFlags::kKnownVirtualLow));
  CHECK_FALSE(HasMemFlag(mem_flags[5], MemFlags::kKnownVirtualLow));

  CHECK(HasMemFlag(mem_flags[6], MemFlags::kKnownPhysicalDirect));
  CHECK_FALSE(HasMemFlag(mem_flags[7], MemFlags::kKnownPhysicalDirect));
  CHECK_FALSE(HasMemFlag(mem_flags[8], MemFlags::kKnownPhysicalDirect));
  CHECK_FALSE(HasMemFlag(mem_flags[9], MemFlags::kKnownPhysicalDirect));
  CHECK(HasMemFlag(mem_flags[10], MemFlags::kKnownPhysicalDirect));
  CHECK_FALSE(HasMemFlag(mem_flags[11], MemFlags::kKnownPhysicalDirect));

  CHECK_FALSE(HasMemFlag(load_flags, MemFlags::kKnownPhysicalDirect));
  CHECK_FALSE(HasMemFlag(load_flags, MemFlags::kKnownVirtualLow));
}

TEST_CASE("CPU-OPT-1: kBitfieldExtract and kBitfieldInsert validation, folding, and optimization",
          "[hir][bitfield]") {
  SECTION("HIRValidator accepts valid UBFX/UBFIZ/BFXIL/BFI forms and rejects malformed forms") {
    {
      HIRBuilder b;
      HIRValue* x32 = b.LoadContext(0U, TypeName::kInt32);
      HIRValue* y32 = b.LoadContext(4U, TypeName::kInt32);
      HIRValue* x64 = b.LoadContext(8U, TypeName::kInt64);
      HIRValue* y64 = b.LoadContext(16U, TypeName::kInt64);
      b.StoreContext(32U, b.BitfieldExtract(x32, 4U, 0U, 8U));   // UBFX i32
      b.StoreContext(36U, b.BitfieldExtract(x32, 0U, 4U, 8U));   // UBFIZ i32
      b.StoreContext(40U, b.BitfieldExtract(x64, 0U, 0U, 64U));  // Full-width i64
      b.StoreContext(48U, b.BitfieldExtract(x64, 63U, 0U, 1U));  // Top bit extract
      b.StoreContext(56U, b.BitfieldInsert(y32, x32, 12U, 0U, 8U));
      b.StoreContext(64U, b.BitfieldInsert(y64, x64, 0U, 16U, 24U));
      b.Return();
      b.Finalize();
      CHECK(HIRValidator::Validate(b.Module()).valid);
      const std::string dump = b.Module().Dump();
      CHECK(dump.find("bf_extract.s4.d0.w8") != std::string::npos);
      CHECK(dump.find("bf_insert.s0.d16.w24") != std::string::npos);
    }

    auto expect_invalid = [](auto&& build_fn) {
      HIRBuilder b;
      build_fn(b);
      b.Return();
      b.Finalize();
      CHECK_FALSE(HIRValidator::Validate(b.Module()).valid);
    };

    // Both src_lsb > 0 and dst_lsb > 0 (not representable by single ARM64 UBFM/BFM).
    expect_invalid([](HIRBuilder& b) {
      HIRValue* x = b.LoadContext(0U, TypeName::kInt64);
      b.StoreContext(8U, b.BitfieldExtract(x, 4U, 8U, 8U));
    });
    expect_invalid([](HIRBuilder& b) {
      HIRValue* x = b.LoadContext(0U, TypeName::kInt64);
      HIRValue* y = b.LoadContext(8U, TypeName::kInt64);
      b.StoreContext(16U, b.BitfieldInsert(x, y, 4U, 8U, 8U));
    });
    // Width == 0 or out-of-range src_lsb/dst_lsb + width > W.
    expect_invalid([](HIRBuilder& b) {
      HIRValue* x = b.LoadContext(0U, TypeName::kInt32);
      b.StoreContext(8U, b.BitfieldExtract(x, 0U, 0U, 0U));
    });
    expect_invalid([](HIRBuilder& b) {
      HIRValue* x = b.LoadContext(0U, TypeName::kInt32);
      b.StoreContext(8U, b.BitfieldExtract(x, 28U, 0U, 8U));
    });
    expect_invalid([](HIRBuilder& b) {
      HIRValue* x = b.LoadContext(0U, TypeName::kInt64);
      HIRValue* y = b.LoadContext(8U, TypeName::kInt64);
      b.StoreContext(16U, b.BitfieldInsert(x, y, 0U, 60U, 8U));
    });
    // Disallowed narrow type (i16).
    expect_invalid([](HIRBuilder& b) {
      HIRValue* x = b.LoadContext(0U, TypeName::kInt16);
      b.StoreContext(8U, b.BitfieldExtract(x, 0U, 0U, 8U));
    });
    // Non-zero reserved bits in packed immediate.
    expect_invalid([](HIRBuilder& b) {
      HIRValue* x = b.LoadContext(0U, TypeName::kInt64);
      HIRValue* e = b.BitfieldExtract(x, 0U, 0U, 8U);
      e->def->src2.imm_u64 |= (1ULL << 24U);
      b.StoreContext(8U, e);
    });
  }

  SECTION("ConstantPropagationPass folds bitfield extract and insert bit-accurately") {
    HIRBuilder b;
    HIRValue* c32 = b.LoadConstantUint32(0x12345678U);
    HIRValue* base32 = b.LoadConstantUint32(0xAABBCCDDU);
    HIRValue* c64 = b.LoadConstantUint64(0x0123456789ABCDEFULL);
    HIRValue* base64 = b.LoadConstantUint64(0xFEDCBA9876543210ULL);

    b.StoreContext(0U, b.BitfieldExtract(c32, 8U, 0U, 12U));           // 0x456
    b.StoreContext(4U, b.BitfieldExtract(c32, 0U, 16U, 12U));          // 0x06780000
    b.StoreContext(8U, b.BitfieldExtract(c64, 48U, 0U, 16U));          // 0x0123
    b.StoreContext(16U, b.BitfieldExtract(c64, 0U, 32U, 32U));         // 0x89ABCDEF00000000
    b.StoreContext(24U, b.BitfieldInsert(base32, c32, 16U, 0U, 16U));  // 0xAABB1234
    b.StoreContext(32U, b.BitfieldInsert(base64, c64, 0U, 16U, 16U));  // ...7654CDEF3210
    b.StoreContext(40U, b.BitfieldInsert(base64, c64, 32U, 0U, 32U));  // 0xFEDCBA9801234567
    b.StoreContext(48U, b.BitfieldExtract(c64, 0U, 0U, 64U));          // identity
    b.Return();
    b.Finalize();

    ConstantPropagationPass cp;
    DeadCodeEliminationPass dce;
    CompilerOptions opts;
    CHECK(cp.Run(b.Module(), opts));
    dce.Run(b.Module(), opts);
    CHECK(HIRValidator::Validate(b.Module()).valid);

    std::unordered_map<std::uint64_t, const HIRValue*> stored;
    for (const HIRInstr* i = b.Module().EntryBlock()->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == Opcode::kStoreContext) {
        stored[i->src1.offset] = i->src2.value;
      }
    }
    REQUIRE(stored[0U]->IsConstant());
    CHECK(stored[0U]->ConstantUint32() == 0x00000456U);
    CHECK(stored[4U]->ConstantUint32() == 0x06780000U);
    CHECK(stored[8U]->ConstantUint64() == 0x0000000000000123ULL);
    CHECK(stored[16U]->ConstantUint64() == 0x89ABCDEF00000000ULL);
    CHECK(stored[24U]->ConstantUint32() == 0xAABB1234U);
    CHECK(stored[32U]->ConstantUint64() == 0xFEDCBA98CDEF3210ULL);
    CHECK(stored[40U]->ConstantUint64() == 0xFEDCBA9801234567ULL);
    CHECK(stored[48U]->ConstantUint64() == 0x0123456789ABCDEFULL);
  }

  SECTION("SimplificationPass, ValueReductionPass, and AnnotateAddressRanges optimize bitfields") {
    HIRBuilder b;
    HIRValue* x64 = b.LoadContext(0U, TypeName::kInt64);
    HIRValue* y64 = b.LoadContext(8U, TypeName::kInt64);

    // Identities & Insert(0, y, bf) -> Extract(y, bf)
    HIRValue* id_ext = b.BitfieldExtract(x64, 0U, 0U, 64U);
    HIRValue* id_ins_full = b.BitfieldInsert(x64, y64, 0U, 0U, 64U);
    HIRValue* id_ins_same = b.BitfieldInsert(x64, x64, 0U, 0U, 16U);
    HIRValue* ins_from_zero = b.BitfieldInsert(b.LoadConstantUint64(0ULL), y64, 8U, 0U, 16U);

    // ValueReduction: redundant And mask, disjoint And mask, Truncate reductions
    HIRValue* ext_shift = b.BitfieldExtract(x64, 0U, 4U, 8U);  // bits [11:4]
    HIRValue* red_and = b.And(ext_shift, b.LoadConstantUint64(0x0FF0ULL));
    HIRValue* zero_and = b.And(ext_shift, b.LoadConstantUint64(0x000FULL));
    HIRValue* hi_ext = b.BitfieldExtract(x64, 0U, 32U, 16U);
    HIRValue* trunc_zero = b.Truncate(hi_ext, TypeName::kInt32);
    HIRValue* low_ext = b.BitfieldExtract(x64, 0U, 0U, 28U);  // < 0xA0000000 -> vlow!
    HIRValue* vlow_ld = b.Load(low_ext, TypeName::kInt32);

    b.StoreContext(32U, id_ext);
    b.StoreContext(40U, id_ins_full);
    b.StoreContext(48U, id_ins_same);
    b.StoreContext(56U, ins_from_zero);
    b.StoreContext(64U, red_and);
    b.StoreContext(72U, zero_and);
    b.StoreContext(80U, trunc_zero);
    b.StoreContext(88U, vlow_ld);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    const PassRunResult res = PassManager::RunDefaultPipeline(b.Module(), opts);
    REQUIRE(res.ok);

    CHECK(CountOpcode(b.Module(), Opcode::kBitfieldInsert) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kAnd) == 0U);
    const HIRInstr* ld = FindFirstOpcode(b.Module(), Opcode::kLoad);
    REQUIRE(ld != nullptr);
    CHECK(HasMemFlag(static_cast<MemFlags>(ld->flags), MemFlags::kKnownVirtualLow));
  }
}

TEST_CASE("CPU-OPT-2: Big-endian and little-endian bitwise LL/SC fusion and safety guards",
          "[hir][atomic]") {
  auto run_bitwise_test = [](Opcode rmw_op, Opcode expected_atomic, TypeName width, bool big_endian,
                             bool commute) {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("atomic_loop");
    HIRLabel* done = b.NewLabel("done");
    HIRValue* addr = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* mask = b.LoadContext(8U, width);

    b.MarkLabel(loop);
    const MemFlags mf = big_endian ? MemFlags::kBigEndian : MemFlags::kNone;
    HIRValue* old_val = b.LoadAcquireReserve(addr, width, mf);
    HIRValue* lhs = commute ? mask : old_val;
    HIRValue* rhs = commute ? old_val : mask;
    HIRValue* new_val = nullptr;
    if (rmw_op == Opcode::kOr) {
      new_val = b.Or(lhs, rhs);
    } else if (rmw_op == Opcode::kAnd) {
      new_val = b.And(lhs, rhs);
    } else {
      new_val = b.Xor(lhs, rhs);
    }
    HIRValue* ok = b.StoreReleaseConditional(addr, new_val, mf);
    b.BranchFalse(ok, loop);

    b.MarkLabel(done);
    b.StoreContext(16U, old_val);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    const PassRunResult res = PassManager::RunDefaultPipeline(b.Module(), opts);
    REQUIRE(res.ok);
    CHECK(CountOpcode(b.Module(), expected_atomic) == 1U);
    CHECK(CountOpcode(b.Module(), Opcode::kLoadAcquireReserve) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kStoreReleaseConditional) == 0U);
    const HIRInstr* fused = FindFirstOpcode(b.Module(), expected_atomic);
    REQUIRE(fused != nullptr);
    CHECK(HasMemFlag(static_cast<MemFlags>(fused->flags), MemFlags::kBigEndian) == big_endian);
    CHECK(fused->dest->type == width);
  };

  for (const bool be : {false, true}) {
    for (const TypeName w : {TypeName::kInt32, TypeName::kInt64}) {
      for (const bool commute : {false, true}) {
        run_bitwise_test(Opcode::kOr, Opcode::kAtomicOr, w, be, commute);
        run_bitwise_test(Opcode::kAnd, Opcode::kAtomicAnd, w, be, commute);
        run_bitwise_test(Opcode::kXor, Opcode::kAtomicXor, w, be, commute);
      }
    }
  }

  SECTION("Live kDidCarry consumer blocks kAtomicAdd fusion") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("carry_loop");
    HIRLabel* done = b.NewLabel("done");
    HIRValue* addr = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* delta = b.LoadConstantUint32(1U);

    b.MarkLabel(loop);
    HIRValue* old_val = b.LoadAcquireReserve(addr, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* new_val = b.Add(old_val, delta);
    HIRValue* carry = b.DidCarry(new_val);
    HIRValue* ok = b.StoreReleaseConditional(addr, new_val, MemFlags::kBigEndian);
    b.BranchFalse(ok, loop);

    b.MarkLabel(done);
    b.StoreContext(16U, carry);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    MemorySequenceCombinationPass msc;
    CHECK_FALSE(msc.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);
    CHECK(CountOpcode(b.Module(), Opcode::kAtomicAdd) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kLoadAcquireReserve) == 1U);
  }

  SECTION("Loop-carried context counter inside LL/SC loop blocks fusion") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("retry_count_loop");
    HIRLabel* done = b.NewLabel("done");
    HIRValue* addr = b.LoadContext(0U, TypeName::kInt32);

    b.MarkLabel(loop);
    HIRValue* old_val = b.LoadAcquireReserve(addr, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* retries = b.LoadContext(64U, TypeName::kInt32);
    b.StoreContext(64U, b.Add(retries, b.LoadConstantUint32(1U)));
    HIRValue* new_val = b.Add(old_val, b.LoadConstantUint32(1U));
    HIRValue* ok = b.StoreReleaseConditional(addr, new_val, MemFlags::kBigEndian);
    b.BranchFalse(ok, loop);

    b.MarkLabel(done);
    b.StoreContext(16U, old_val);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    MemorySequenceCombinationPass msc;
    CHECK_FALSE(msc.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);
    CHECK(CountOpcode(b.Module(), Opcode::kAtomicAdd) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kLoadAcquireReserve) == 1U);
  }

  SECTION("Non-commutative Sub(delta, v_old) blocks kAtomicAdd fusion") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("rev_sub_loop");
    HIRLabel* done = b.NewLabel("done");
    HIRValue* addr = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* delta = b.LoadContext(8U, TypeName::kInt32);

    b.MarkLabel(loop);
    HIRValue* old_val = b.LoadAcquireReserve(addr, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* new_val = b.Sub(delta, old_val);
    HIRValue* ok = b.StoreReleaseConditional(addr, new_val, MemFlags::kBigEndian);
    b.BranchFalse(ok, loop);

    b.MarkLabel(done);
    b.StoreContext(16U, old_val);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    MemorySequenceCombinationPass msc;
    CHECK_FALSE(msc.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);
    CHECK(CountOpcode(b.Module(), Opcode::kAtomicAdd) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kLoadAcquireReserve) == 1U);
  }
}

TEST_CASE("CPU-OPT-5 & M-8: CrBitAndBranchFoldingPass eliminates CR0 packing and FromCVars caches",
          "[hir][cr-fold]") {
  SECTION("Folds ExtractBit(packed_cr), inverts single-use Xor(Compare), and flips Branch(Xor)") {
    HIRBuilder b;
    HIRLabel* taken = b.NewLabel("taken");
    HIRLabel* fall = b.NewLabel("fall");

    HIRValue* x = b.LoadContext(0U, TypeName::kInt64);
    HIRValue* y = b.LoadContext(8U, TypeName::kInt64);
    HIRValue* so = b.LoadContext(200U, TypeName::kInt8);  // known boolean slot

    // Pack CR0 = (lt << 3) | (gt << 2) | (eq << 1) | so, then immediately overwrite CR0 later
    // so only the extracted EQ bit feeds the branch (classic PPC cmp + bne + next cmp idiom).
    HIRValue* lt = b.CompareSlt(x, y);
    HIRValue* gt = b.CompareSgt(x, y);
    HIRValue* eq = b.CompareEq(x, y);
    HIRValue* packed =
        b.Or(b.Or(b.Shl(b.ZeroExtend(lt, TypeName::kInt32), b.LoadConstantUint8(3U)),
                  b.Shl(b.ZeroExtend(gt, TypeName::kInt32), b.LoadConstantUint8(2U))),
             b.Or(b.Shl(b.ZeroExtend(eq, TypeName::kInt32), b.LoadConstantUint8(1U)),
                  b.ZeroExtend(so, TypeName::kInt32)));
    b.StoreContext(256U, packed);
    HIRValue* cr0_val = b.LoadContext(256U, TypeName::kInt32);
    HIRValue* eq_bit = b.ExtractBit(cr0_val, b.LoadConstantUint8(1U));
    HIRValue* ne_bit = b.Xor(eq_bit, b.LoadConstantUint8(1U));
    b.StoreContext(256U, b.LoadConstantUint32(0U));  // Overwrites CR0 -> dead CR0 packing!
    b.BranchTrue(ne_bit, taken);

    b.MarkLabel(fall);
    b.StoreContext(16U, b.LoadConstantInt64(1));
    b.Return();

    b.MarkLabel(taken);
    b.StoreContext(16U, b.LoadConstantInt64(2));
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.AddKnownBooleanContextOffset(200U);
    opts.validate_after_each_pass = true;
    const PassRunResult res = PassManager::RunDefaultPipeline(b.Module(), opts);
    REQUIRE(res.ok);

    // Dead CR0 packing (lt, gt, shl, or, extract_bit, xor) completely eliminated!
    CHECK(CountOpcode(b.Module(), Opcode::kExtractBit) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kShl) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kOr) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kXor) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kCompareSlt) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kCompareSgt) == 0U);
    // Branch condition uses eq directly (BranchFalse(CompareEq)) or inverted CompareNe!
    CHECK((CountOpcode(b.Module(), Opcode::kBranchFalse) == 1U ||
           CountOpcode(b.Module(), Opcode::kCompareNe) == 1U));
  }

  SECTION("M-8: Cached CVar handle tracks updates and rebinds cleanly after ResetForTesting") {
    RegisterHirCVars();
    auto& reg = xello::base::CVarRegistry::Instance();
    REQUIRE(reg.Set<bool>("cpu.store_all_context_values", true));
    CHECK(CompilerOptions::FromCVars().store_all_context_values);
    REQUIRE(reg.Set<bool>("cpu.store_all_context_values", false));
    CHECK_FALSE(CompilerOptions::FromCVars().store_all_context_values);

    // Verify re-registration after ResetForTesting publishes a fresh active handle.
    reg.ResetForTesting();
    RegisterHirCVars();
    REQUIRE(reg.Set<bool>("cpu.store_all_context_values", true));
    CHECK(CompilerOptions::FromCVars().store_all_context_values);
    REQUIRE(reg.Set<bool>("cpu.store_all_context_values", false));
    CHECK_FALSE(CompilerOptions::FromCVars().store_all_context_values);
  }
}

TEST_CASE("CPU-OPT-7: Rosetta-1 big-endian swap elimination and loop REV hoisting",
          "[cpu][hir][sprint5]") {
  auto count_be_mem_ops = [](const HIRModule& mod) noexcept {
    std::size_t n = 0U;
    for (const HIRBlock* b = mod.EntryBlock(); b != nullptr; b = b->next) {
      for (const HIRInstr* i = b->instr_head; i != nullptr; i = i->next) {
        if ((i->opcode == Opcode::kLoad || i->opcode == Opcode::kStore) &&
            HasMemFlag(static_cast<MemFlags>(i->flags), MemFlags::kBigEndian)) {
          ++n;
        }
      }
    }
    return n;
  };

  SECTION("Raw register-resident BE copies strip kBigEndian across i16/i32/i64/f32/f64/v128") {
    HIRBuilder b;
    HIRValue* src = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* dst1 = b.LoadContext(4U, TypeName::kInt32);
    HIRValue* dst2 = b.LoadContext(8U, TypeName::kInt32);

    HIRValue* v16 = b.Load(src, TypeName::kInt16, MemFlags::kBigEndian);
    b.Store(dst1, v16, MemFlags::kBigEndian);

    HIRValue* v32 =
        b.Load(b.Add(src, b.LoadConstantUint32(4U)), TypeName::kInt32, MemFlags::kBigEndian);
    b.Store(b.Add(dst1, b.LoadConstantUint32(4U)), v32, MemFlags::kBigEndian);
    b.Store(b.Add(dst2, b.LoadConstantUint32(4U)), v32, MemFlags::kBigEndian);

    HIRValue* v64 =
        b.Load(b.Add(src, b.LoadConstantUint32(8U)), TypeName::kInt64, MemFlags::kBigEndian);
    b.Store(b.Add(dst1, b.LoadConstantUint32(8U)), v64, MemFlags::kBigEndian);

    HIRValue* vf32 =
        b.Load(b.Add(src, b.LoadConstantUint32(16U)), TypeName::kFloat32, MemFlags::kBigEndian);
    b.Store(b.Add(dst1, b.LoadConstantUint32(16U)), vf32, MemFlags::kBigEndian);

    HIRValue* vf64 =
        b.Load(b.Add(src, b.LoadConstantUint32(24U)), TypeName::kFloat64, MemFlags::kBigEndian);
    b.Store(b.Add(dst1, b.LoadConstantUint32(24U)), vf64, MemFlags::kBigEndian);

    HIRValue* vv =
        b.Load(b.Add(src, b.LoadConstantUint32(32U)), TypeName::kVec128, MemFlags::kBigEndian);
    b.Store(b.Add(dst1, b.LoadConstantUint32(32U)), vv, MemFlags::kBigEndian);

    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    const PassRunResult res = PassManager::RunDefaultPipeline(b.Module(), opts);
    REQUIRE(res.ok);
    CHECK(count_be_mem_ops(b.Module()) == 0U);
    CHECK(CountOpcode(b.Module(), Opcode::kByteSwap) == 0U);
  }

  SECTION("CompareEq/CompareNe against constants byte-swaps C and strips kBigEndian") {
    HIRBuilder b;
    HIRValue* p = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* dst = b.LoadContext(4U, TypeName::kInt32);

    HIRValue* w32 = b.Load(p, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* eq32 = b.CompareEq(w32, b.LoadConstantUint32(0x12345678U));
    b.Store(dst, w32, MemFlags::kBigEndian);

    HIRValue* w16 =
        b.Load(b.Add(p, b.LoadConstantUint32(4U)), TypeName::kInt16, MemFlags::kBigEndian);
    HIRValue* ne16 = b.CompareNe(w16, b.LoadConstantUint16(0xABCDU));

    b.StoreContext(16U, eq32);
    b.StoreContext(17U, ne16);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    const PassRunResult res = PassManager::RunDefaultPipeline(b.Module(), opts);
    REQUIRE(res.ok);
    CHECK(count_be_mem_ops(b.Module()) == 0U);

    const HIRInstr* cmp_eq = FindFirstOpcode(b.Module(), Opcode::kCompareEq);
    const HIRInstr* cmp_ne = FindFirstOpcode(b.Module(), Opcode::kCompareNe);
    REQUIRE(cmp_eq != nullptr);
    REQUIRE(cmp_ne != nullptr);
    const HIRValue* c_eq =
        cmp_eq->src1.value->IsConstant() ? cmp_eq->src1.value : cmp_eq->src2.value;
    const HIRValue* c_ne =
        cmp_ne->src1.value->IsConstant() ? cmp_ne->src1.value : cmp_ne->src2.value;
    REQUIRE(c_eq->IsConstant());
    REQUIRE(c_ne->IsConstant());
    CHECK(c_eq->ConstantUint32() == 0x78563412U);
    CHECK(c_ne->ConstantUint16() == 0xCDABU);
  }

  SECTION("Ordered CompareUlt or arithmetic Add safely preserves kBigEndian") {
    HIRBuilder b;
    HIRValue* p = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* dst = b.LoadContext(4U, TypeName::kInt32);

    HIRValue* ord = b.Load(p, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* lt = b.CompareUlt(ord, b.LoadConstantUint32(0x12345678U));

    HIRValue* arith =
        b.Load(b.Add(p, b.LoadConstantUint32(4U)), TypeName::kInt32, MemFlags::kBigEndian);
    b.Store(dst, b.Add(arith, b.LoadConstantUint32(1U)), MemFlags::kBigEndian);
    b.StoreContext(16U, lt);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
    CHECK(count_be_mem_ops(b.Module()) == 3U);
  }

  SECTION("Pure bitwise and Vec128 DAGs strip boundary kBigEndian and byte-swap constants") {
    HIRBuilder b;
    HIRValue* p = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* q = b.LoadContext(4U, TypeName::kInt32);
    HIRValue* cond = b.CompareNe(b.LoadContext(8U, TypeName::kInt32), b.LoadConstantUint32(0U));

    HIRValue* a = b.Load(p, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* c = b.Load(q, TypeName::kInt32, MemFlags::kBigEndian);
    HIRValue* dag = b.Select(
        cond, b.Or(b.And(a, b.LoadConstantUint32(0xFF00FF00U)), b.LoadConstantUint32(0x00110022U)),
        b.Not(b.Xor(c, b.LoadConstantUint32(0xA55AA55AU))));
    b.Store(p, dag, MemFlags::kBigEndian);

    HIRValue* va =
        b.Load(b.Add(p, b.LoadConstantUint32(16U)), TypeName::kVec128, MemFlags::kBigEndian);
    HIRValue* vb =
        b.Load(b.Add(q, b.LoadConstantUint32(16U)), TypeName::kVec128, MemFlags::kBigEndian);
    HIRValue* vmask =
        b.LoadConstantVec128(Vec128::FromU32(0x11223344U, 0x55667788U, 0x99AABBCCU, 0xDDEEFF00U));
    HIRValue* vdag = b.VecXor(b.VecOr(va, vb), vmask);
    b.Store(b.Add(p, b.LoadConstantUint32(16U)), vdag, MemFlags::kBigEndian);

    // Standalone constant BE store folds directly to LE constant store.
    b.Store(b.Add(q, b.LoadConstantUint32(4U)), b.LoadConstantUint32(0xCAFEBABEU),
            MemFlags::kBigEndian);

    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
    CHECK(count_be_mem_ops(b.Module()) == 0U);
  }

  SECTION("Natural loop hoists loop-invariant BE store swap and kByteSwap into preheader") {
    HIRBuilder b;
    HIRLabel* loop_hdr = b.NewLabel("loop");
    HIRLabel* exit_lbl = b.NewLabel("exit");

    HIRValue* base = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* count = b.LoadContext(4U, TypeName::kInt32);
    HIRValue* inv_val = b.LoadContext(8U, TypeName::kInt32);
    HIRValue* inv_raw = b.LoadContext(12U, TypeName::kInt32);
    b.StoreContext(16U, b.LoadConstantUint32(0U));

    b.MarkLabel(loop_hdr);
    HIRValue* idx = b.LoadContext(16U, TypeName::kInt32);
    HIRValue* ea = b.Add(base, b.Shl(idx, b.LoadConstantUint8(2U)));
    b.Store(ea, inv_val, MemFlags::kBigEndian);
    HIRValue* explicit_bs = b.ByteSwap(inv_raw);
    b.StoreContext(20U, b.Add(idx, explicit_bs));
    HIRValue* next_idx = b.Add(idx, b.LoadConstantUint32(1U));
    b.StoreContext(16U, next_idx);
    b.BranchTrue(b.CompareUlt(next_idx, count), loop_hdr);

    b.MarkLabel(exit_lbl);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);

    const HIRBlock* entry_blk = b.Module().EntryBlock();
    const HIRBlock* loop_blk = loop_hdr->block;
    REQUIRE(entry_blk != nullptr);
    REQUIRE(loop_blk != nullptr);

    std::size_t entry_swaps = 0U;
    std::size_t loop_swaps = 0U;
    for (const HIRInstr* i = entry_blk->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == Opcode::kByteSwap) {
        ++entry_swaps;
      }
    }
    for (const HIRInstr* i = loop_blk->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == Opcode::kByteSwap) {
        ++loop_swaps;
      }
      if (i->opcode == Opcode::kStore) {
        CHECK_FALSE(HasMemFlag(static_cast<MemFlags>(i->flags), MemFlags::kBigEndian));
      }
    }
    CHECK(entry_swaps == 2U);
    CHECK(loop_swaps == 0U);
  }
}

TEST_CASE("CPU-OPT-10: f32-exact scalar FPU tracking narrows chains and preserves double-rounding",
          "[cpu][hir][sprint5]") {
  auto widen_exact_f32 = [](HIRBuilder& b, HIRValue* v_f32) -> HIRValue* {
    HIRValue* w = b.Convert(v_f32, TypeName::kFloat64);
    w->SetFlag(ValueFlags::kKnownExactFloat32);
    return w;
  };
  auto round_single_as_f64 = [&](HIRBuilder& b, HIRValue* v_f64) -> HIRValue* {
    return widen_exact_f32(b, b.Convert(v_f64, TypeName::kFloat32));
  };

  SECTION("Contiguous lfs -> fmadds -> fadds -> fnmsubs -> stfs collapses to 0 kConvert ops") {
    HIRBuilder b;
    HIRValue* ptr = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* a = widen_exact_f32(b, b.Load(ptr, TypeName::kFloat32, MemFlags::kBigEndian));
    HIRValue* c = widen_exact_f32(
        b, b.Load(b.Add(ptr, b.LoadConstantUint32(4U)), TypeName::kFloat32, MemFlags::kBigEndian));
    HIRValue* d = widen_exact_f32(
        b, b.Load(b.Add(ptr, b.LoadConstantUint32(8U)), TypeName::kFloat32, MemFlags::kBigEndian));

    HIRValue* madd = round_single_as_f64(b, b.FpMulAdd(a, c, d));
    HIRValue* add = round_single_as_f64(b, b.FpAdd(madd, a));
    HIRValue* nmsub = round_single_as_f64(b, b.FpNeg(b.FpMulSub(add, c, d)));
    b.Store(b.Add(ptr, b.LoadConstantUint32(12U)), b.Convert(nmsub, TypeName::kFloat32),
            MemFlags::kBigEndian);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);

    CHECK(CountOpcode(b.Module(), Opcode::kConvert) == 0U);
    for (const HIRInstr* i = b.Module().EntryBlock()->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == Opcode::kFpMulAdd || i->opcode == Opcode::kFpAdd ||
          i->opcode == Opcode::kFpMulSub || i->opcode == Opcode::kFpNeg) {
        CHECK(i->dest->type == TypeName::kFloat32);
      }
    }
  }

  SECTION("Select folds under f32-exact tracking while FpSelect stays f64 (S7-CPU-05.3)") {
    HIRBuilder b;
    HIRValue* ptr = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* cond = b.CompareNe(b.LoadContext(4U, TypeName::kInt32), b.LoadConstantUint32(0U));
    HIRValue* x = widen_exact_f32(b, b.Load(ptr, TypeName::kFloat32, MemFlags::kBigEndian));
    HIRValue* y = widen_exact_f32(
        b, b.Load(b.Add(ptr, b.LoadConstantUint32(4U)), TypeName::kFloat32, MemFlags::kBigEndian));

    HIRValue* sel = b.Select(cond, x, y);
    HIRValue* fsel = b.FpSelect(x, y, b.LoadConstantFloat64(0.5));
    const auto snan_f32 = std::bit_cast<float>(0x7F800001U);
    HIRValue* snan_rt =
        b.Convert(widen_exact_f32(b, b.LoadConstantFloat32(snan_f32)), TypeName::kFloat32);

    b.Store(ptr, b.Convert(sel, TypeName::kFloat32), MemFlags::kBigEndian);
    b.Store(b.Add(ptr, b.LoadConstantUint32(4U)), b.Convert(fsel, TypeName::kFloat32),
            MemFlags::kBigEndian);
    b.StoreContext(16U, snan_rt);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);

    // Integer-predicate Select folds directly to f32, while FpSelect (`fsel`) stays f64 so
    // FPCR.FZ=1 never flushes subnormal f32 inputs ([S7-CPU-05.3]).
    const HIRInstr* sel_ins = FindFirstOpcode(b.Module(), Opcode::kSelect);
    REQUIRE(sel_ins != nullptr);
    CHECK(sel_ins->dest->type == TypeName::kFloat32);
    const HIRInstr* fsel_ins = FindFirstOpcode(b.Module(), Opcode::kFpSelect);
    REQUIRE(fsel_ins != nullptr);
    CHECK(fsel_ins->dest->type == TypeName::kFloat64);

    const HIRInstr* sc = FindFirstOpcode(b.Module(), Opcode::kStoreContext);
    REQUIRE(sc != nullptr);
    REQUIRE(sc->src2.value->IsConstant());
    // IEEE-754 f32 -> f64 -> f32 quiets SNaN by setting bit 22 (0x00400000).
    CHECK((std::bit_cast<std::uint32_t>(sc->src2.value->ConstantFloat32()) & 0x7FC00000U) ==
          0x7FC00000U);
  }

  SECTION("Arbitrary f64 inputs without kKnownExactFloat32 preserve full f64 arithmetic") {
    HIRBuilder b;
    HIRValue* f1 = b.LoadContext(0U, TypeName::kFloat64);
    HIRValue* f2 = b.LoadContext(8U, TypeName::kFloat64);
    HIRValue* sum = b.FpAdd(f1, f2);
    b.StoreContext(16U, b.Convert(sum, TypeName::kFloat32));
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);

    const HIRInstr* add = FindFirstOpcode(b.Module(), Opcode::kFpAdd);
    REQUIRE(add != nullptr);
    CHECK(add->dest->type == TypeName::kFloat64);
    CHECK(CountOpcode(b.Module(), Opcode::kConvert) == 1U);
  }

  SECTION("S6-CPU-06: Directed rounding blocks FNEG(FMA) fusion; symmetric rounding permits it") {
    auto run_fneg_fma = [&](RoundingMode rm) -> bool {
      HIRBuilder b;
      HIRValue* ptr = b.LoadContext(0U, TypeName::kInt32);
      HIRValue* a = widen_exact_f32(b, b.Load(ptr, TypeName::kFloat32, MemFlags::kBigEndian));
      HIRValue* c = widen_exact_f32(b, b.Load(b.Add(ptr, b.LoadConstantUint32(4U)),
                                              TypeName::kFloat32, MemFlags::kBigEndian));
      HIRValue* d = widen_exact_f32(b, b.Load(b.Add(ptr, b.LoadConstantUint32(8U)),
                                              TypeName::kFloat32, MemFlags::kBigEndian));
      HIRValue* fma = b.FpMulAdd(a, c, d);
      HIRValue* neg = b.FpNeg(fma);
      HIRValue* narrowed = b.Convert(neg, TypeName::kFloat32, rm);
      b.Store(b.Add(ptr, b.LoadConstantUint32(12U)), narrowed, MemFlags::kBigEndian);
      b.Return();
      b.Finalize();

      CompilerOptions opts;
      opts.validate_after_each_pass = true;
      REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
      for (const HIRInstr* i = b.Module().EntryBlock()->instr_head; i != nullptr; i = i->next) {
        if (i->opcode == Opcode::kFpMulAdd) {
          return i->dest->type == TypeName::kFloat32;
        }
      }
      return false;
    };

    // Symmetric rounding modes (RN / RZ) safely commute FNEG across FMA rounding:
    CHECK(run_fneg_fma(RoundingMode::kToNearest));
    CHECK(run_fneg_fma(RoundingMode::kToZero));
    // Directed & dynamic rounding modes (RP / RM / Dynamic) MUST NOT commute FNEG(FMA) ->
    // FNEG(FMA32)!
    CHECK_FALSE(run_fneg_fma(RoundingMode::kToPosInf));
    CHECK_FALSE(run_fneg_fma(RoundingMode::kToNegInf));
    CHECK_FALSE(run_fneg_fma(RoundingMode::kDynamic));
  }

  SECTION("S6-CPU-06: fcmpu kFpCompare* stays f64 so FPCR.FZ (NI=1) never flushes f32 subnormals") {
    HIRBuilder b;
    HIRValue* ptr = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* a = widen_exact_f32(b, b.Load(ptr, TypeName::kFloat32, MemFlags::kBigEndian));
    HIRValue* zero = widen_exact_f32(b, b.LoadConstantFloat32(0.0F));
    HIRValue* eq = b.FpCompareEq(a, zero);
    HIRValue* gt = b.FpCompareGt(a, zero);
    b.StoreContext(16U, eq);
    b.StoreContext(20U, gt);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);

    bool saw_eq = false;
    bool saw_gt = false;
    for (const HIRInstr* i = b.Module().EntryBlock()->instr_head; i != nullptr; i = i->next) {
      if (i->opcode == Opcode::kFpCompareEq) {
        saw_eq = true;
        CHECK(i->src1.value->type == TypeName::kFloat64);
        CHECK(i->src2.value->type == TypeName::kFloat64);
      } else if (i->opcode == Opcode::kFpCompareGt) {
        saw_gt = true;
        CHECK(i->src1.value->type == TypeName::kFloat64);
        CHECK(i->src2.value->type == TypeName::kFloat64);
      }
    }
    CHECK(saw_eq);
    CHECK(saw_gt);
  }
}

TEST_CASE("RegisterAllocationPass sparse backward CFG liveness handles irreducible & 4k-block CFGs",
          "[cpu][hir][regalloc]") {
  SECTION("Irreducible 2-entry loop extends live intervals into non-using peer block") {
    HIRBuilder b;
    HIRLabel* loop_a = b.NewLabel("loop_a");
    HIRLabel* loop_b = b.NewLabel("loop_b");
    HIRLabel* exit_lbl = b.NewLabel("exit");

    HIRValue* v_entry = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* cond_entry = b.CompareNe(b.LoadContext(4U, TypeName::kInt32), b.LoadConstantInt32(0));
    b.BranchTrue(cond_entry, loop_b);

    // Block loop_a: uses v_entry directly, can jump to loop_b or exit.
    b.MarkLabel(loop_a);
    HIRValue* a_sum = b.Add(v_entry, b.LoadContext(8U, TypeName::kInt32));
    b.StoreContext(8U, a_sum);
    HIRValue* cond_a = b.CompareNe(a_sum, b.LoadConstantInt32(0));
    b.BranchTrue(cond_a, exit_lbl);

    // Block loop_b: NEVER mentions v_entry, yet can branch back to loop_a (irreducible 2-entry
    // loop {loop_a, loop_b}), so v_entry MUST be live across all of loop_b!
    b.MarkLabel(loop_b);
    HIRValue* b_tmp = b.Add(b.LoadContext(12U, TypeName::kInt32), b.LoadConstantInt32(1));
    b.StoreContext(12U, b_tmp);
    HIRValue* cond_b = b.CompareSlt(b_tmp, b.LoadConstantInt32(10));
    b.BranchTrue(cond_b, loop_a);

    b.MarkLabel(exit_lbl);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    RegisterAllocationPass ra;
    REQUIRE(ra.Run(b.Module(), opts));
    CHECK(HIRValidator::Validate(b.Module()).valid);

    const HIRInstr* b_tail = loop_b->block->instr_tail;
    REQUIRE(b_tail != nullptr);
    CHECK(v_entry->live_end >= b_tail->ordinal);
    CHECK(v_entry->assigned_reg.IsValid());
    CHECK(b_tmp->assigned_reg.IsValid());
    if (v_entry->assigned_reg.IsAllocated() && b_tmp->assigned_reg.IsAllocated()) {
      CHECK(v_entry->assigned_reg.reg_index != b_tmp->assigned_reg.reg_index);
    }
  }

  SECTION("Synthetic multi-def value exercises k_multi_def fallback accurately") {
    HIRBuilder b;
    HIRLabel* left = b.NewLabel("left");
    HIRLabel* right = b.NewLabel("right");
    HIRLabel* merge = b.NewLabel("merge");

    // Entry instruction at ordinal 0 must NOT have multi_v live-in when both left & right define
    // multi_v before merge uses it.
    HIRValue* entry_cond = b.CompareNe(b.LoadContext(0U, TypeName::kInt32), b.LoadConstantInt32(0));
    b.BranchTrue(entry_cond, right);

    b.MarkLabel(left);
    HIRValue* multi_v = b.LoadContext(8U, TypeName::kInt32);
    b.Branch(merge);

    b.MarkLabel(right);
    HIRValue* right_placeholder = b.LoadContext(12U, TypeName::kInt32);
    b.Branch(merge);

    b.MarkLabel(merge);
    HIRValue* out = b.Add(multi_v, b.LoadConstantInt32(7));
    b.StoreContext(16U, out);
    b.Return();
    b.Finalize();

    // Synthesize non-SSA second definition of `multi_v` in `right`.
    REQUIRE(right_placeholder->def != nullptr);
    right_placeholder->def->dest = multi_v;

    CompilerOptions opts;
    RegisterAllocationPass ra;
    REQUIRE(ra.Run(b.Module(), opts));

    // Both `left` and `right` kill backward liveness from `merge`, so `multi_v` is NOT live-in at
    // entry (ordinal 0), while it IS live through the end of both `left` and `right` and into
    // `merge`.
    CHECK(multi_v->live_start > 0U);
    CHECK(multi_v->live_end >= out->def->ordinal);
    CHECK(multi_v->live_end >= right->block->instr_tail->ordinal);
    CHECK(multi_v->live_end >= left->block->instr_tail->ordinal);
  }

  SECTION("Stress: 4,000+ blocks & 40,000+ values with irreducible loops stay exact and fast") {
    constexpr std::uint32_t k_gadgets = 1050U;  // 4 blocks/gadget -> 4,202 blocks, >40k values.
    HIRBuilder b;

    HIRValue* v_global_0 = b.LoadContext(0U, TypeName::kInt32);
    HIRValue* v_global_1 = b.LoadContext(4U, TypeName::kInt32);
    HIRValue* v_global_2 = b.LoadContext(8U, TypeName::kInt32);
    HIRValue* c1 = b.LoadConstantInt32(1);
    HIRValue* c0 = b.LoadConstantInt32(0);

    std::vector<HIRLabel*> gate_lbls;
    gate_lbls.reserve(k_gadgets + 1U);
    for (std::uint32_t g = 0U; g <= k_gadgets; ++g) {
      gate_lbls.push_back(b.NewLabel("gate"));
    }

    HIRLabel* last_b_lbl = nullptr;
    HIRValue* last_b_local = nullptr;

    b.Branch(gate_lbls[0]);
    for (std::uint32_t g = 0U; g < k_gadgets; ++g) {
      HIRLabel* a_lbl = b.NewLabel("irr_a");
      HIRLabel* b_lbl = b.NewLabel("irr_b");
      HIRLabel* next_gate = gate_lbls[g + 1U];

      // Block 1 (gate_g): 2-way entry into irreducible loop {a_g, b_g}.
      b.MarkLabel(gate_lbls[g]);
      HIRValue* g_in = b.LoadContext(16U, TypeName::kInt32);
      HIRValue* g_x1 = b.Add(g_in, c1);
      HIRValue* g_x2 = b.Xor(g_x1, c1);
      HIRValue* g_x3 = b.Add(g_x2, c1);
      HIRValue* g_x4 = b.Sub(g_x3, c1);
      HIRValue* g_x5 = b.Or(g_x4, c1);
      HIRValue* g_x6 = b.And(g_x5, g_in);
      HIRValue* g_x7 = b.Add(g_x6, g_x1);
      HIRValue* g_x8 = b.Xor(g_x7, g_x2);
      HIRValue* g_cond = b.CompareNe(g_x8, c0);
      b.BranchTrue(g_cond, b_lbl);

      // Block 2 (a_g): uses v_global_0 (and v_global_1/2 on the final gadget), jumps to b_g or
      // next_gate.
      b.MarkLabel(a_lbl);
      HIRValue* a0 = b.Add(v_global_0, c1);
      if (g + 1U == k_gadgets) {
        a0 = b.Add(a0, v_global_1);
        a0 = b.Add(a0, v_global_2);
      }
      HIRValue* a1 = b.Xor(a0, c1);
      HIRValue* a2 = b.Add(a1, c1);
      HIRValue* a3 = b.Sub(a2, c1);
      HIRValue* a4 = b.Add(a3, a0);
      HIRValue* a5 = b.Or(a4, c1);
      HIRValue* a6 = b.And(a5, a1);
      HIRValue* a7 = b.Add(a6, a2);
      b.StoreContext(20U, a7);
      HIRValue* a_cond = b.CompareNe(a7, c0);
      b.BranchTrue(a_cond, next_gate);

      // Block 3 (b_g): does NOT mention v_global_0..2, branches back to a_g (irreducible cycle!).
      b.MarkLabel(b_lbl);
      HIRValue* b0 = b.LoadContext(24U, TypeName::kInt32);
      HIRValue* b1 = b.Add(b0, c1);
      HIRValue* b2 = b.Xor(b1, c1);
      HIRValue* b3 = b.Add(b2, c1);
      HIRValue* b4 = b.Sub(b3, c1);
      HIRValue* b5 = b.Add(b4, b0);
      HIRValue* b6 = b.Or(b5, c1);
      HIRValue* b7 = b.And(b6, b1);
      HIRValue* b8 = b.Add(b7, b2);
      b.StoreContext(24U, b8);
      HIRValue* b_cond = b.CompareNe(b8, c0);
      b.BranchTrue(b_cond, a_lbl);

      // Block 4 (join_g): fallthrough bridge to next_gate.
      HIRValue* j0 = b.LoadContext(28U, TypeName::kInt32);
      HIRValue* j1 = b.Add(j0, c1);
      HIRValue* j2 = b.Xor(j1, c1);
      HIRValue* j3 = b.Add(j2, c1);
      HIRValue* j4 = b.Sub(j3, c1);
      HIRValue* j5 = b.Add(j4, j0);
      HIRValue* j6 = b.Or(j5, c1);
      HIRValue* j7 = b.And(j6, j1);
      HIRValue* j8 = b.Add(j7, j2);
      HIRValue* j9 = b.Xor(j8, j3);
      b.StoreContext(28U, j9);
      b.Branch(next_gate);

      if (g + 1U == k_gadgets) {
        last_b_lbl = b_lbl;
        last_b_local = b8;
      }
    }

    b.MarkLabel(gate_lbls[k_gadgets]);
    b.Return();
    b.Finalize();

    REQUIRE(b.Module().BlockCount() >= 4000U);
    REQUIRE(b.Module().ValueCount() >= 40000U);

    CompilerOptions opts;
    RegisterAllocationPass ra;
    const auto t0 = std::chrono::steady_clock::now();
    REQUIRE(ra.Run(b.Module(), opts));
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
            .count();

    CHECK(HIRValidator::Validate(b.Module()).valid);
    CHECK(b.Module().HasRegisterAllocation());
    // Must complete far faster than the dense O(B*V) bitset blowup (even under Debug + ASan).
    CHECK(elapsed_ms < 5000);

    // All three entry globals are live across the final irreducible loop's peer block `last_b_lbl`
    // via back-edge `b_999 -> a_999`!
    REQUIRE(last_b_lbl != nullptr);
    REQUIRE(last_b_lbl->block != nullptr);
    REQUIRE(last_b_lbl->block->instr_tail != nullptr);
    const std::uint32_t last_b_tail_ord = last_b_lbl->block->instr_tail->ordinal;
    CHECK(v_global_0->live_end >= last_b_tail_ord);
    CHECK(v_global_1->live_end >= last_b_tail_ord);
    CHECK(v_global_2->live_end >= last_b_tail_ord);

    // Verify pairwise non-interference among v_global_0..2 and last_b_local.
    const std::array<const HIRValue*, 4U> live_set = {v_global_0, v_global_1, v_global_2,
                                                      last_b_local};
    for (std::size_t i = 0U; i < live_set.size(); ++i) {
      REQUIRE(live_set[i] != nullptr);
      CHECK(live_set[i]->assigned_reg.IsValid());
      for (std::size_t j = i + 1U; j < live_set.size(); ++j) {
        const auto& ra_i = live_set[i]->assigned_reg;
        const auto& ra_j = live_set[j]->assigned_reg;
        if (ra_i.IsAllocated() && ra_j.IsAllocated()) {
          CHECK(ra_i.reg_index != ra_j.reg_index);
        }
        if (ra_i.IsSpilled() && ra_j.IsSpilled()) {
          CHECK(ra_i.spill_slot != ra_j.spill_slot);
        }
      }
    }
  }
}

TEST_CASE("S7-CPU-01 & S7-CPU-05.3: kLocalUnwindTarget safety, k_multi_def bounds, & CFG refresh",
          "[hir][sprint8]") {
  SECTION("S7-CPU-01: ContextPromotionPass treats kLocalUnwindTarget as context clobber") {
    HIRBuilder b;
    b.StoreContext(24U, b.LoadConstantUint64(0x1111ULL));
    b.LocalUnwindTarget(0x82001010U);
    HIRValue* reloaded = b.LoadContext(24U, TypeName::kInt64);
    b.StoreContext(32U, reloaded);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    ContextPromotionPass cp;
    (void)cp.Run(b.Module(), opts);
    // Load after kLocalUnwindTarget MUST NOT be forwarded from the pre-target StoreContext!
    CHECK(CountOpcode(b.Module(), Opcode::kLoadContext) == 1U);
  }

  SECTION(
      "S7-CPU-01: Out-of-line kLocalUnwindTarget stays reachable & unmerged across CFG passes") {
    HIRBuilder b;
    HIRLabel* dispatch_lbl = b.NewLabel("unwind_disp");
    HIRLabel* fallthrough_target = b.NewLabel("ft_target");
    HIRLabel* pdata_catch = b.NewLabel("pdata_catch");

    HIRValue* live_v = b.Add(b.LoadContext(24U, TypeName::kInt64), b.LoadConstantUint64(7ULL));
    HIRValue* cond = b.CompareNe(b.LoadContext(32U, TypeName::kInt32), b.LoadConstantUint32(0U));
    b.BranchTrue(cond, dispatch_lbl);
    b.Branch(fallthrough_target);

    b.MarkLabel(fallthrough_target);
    b.LocalUnwindTarget(0x82002010U);
    b.StoreContext(40U, live_v);
    b.Return();

    b.MarkLabel(dispatch_lbl);
    b.Call(0x82009000U);
    b.LocalUnwindDispatch();

    // Unreachable via explicit CFG edges, reachable ONLY via kLocalUnwindDispatch (.pdata catch)!
    b.MarkLabel(pdata_catch);
    b.LocalUnwindTarget(0x82002080U);
    b.StoreContext(48U, b.Add(live_v, b.LoadConstantUint64(1ULL)));
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
    CHECK(b.Module().IsCfgValid());
    // Both kLocalUnwindTarget instructions must survive ControlFlowSimplificationPass!
    CHECK(CountOpcode(b.Module(), Opcode::kLocalUnwindTarget) == 2U);
    // live_v is used in pdata_catch (entered from dispatch_lbl after kCall), so RegisterAllocation
    // MUST extend its live interval across the kCall and assign callee-saved reg or spill slot!
    const bool safe_across_call =
        live_v->assigned_reg.IsSpilled() ||
        (live_v->assigned_reg.IsAllocated() &&
         ((opts.callee_saved_gpr_mask & (1U << live_v->assigned_reg.reg_index)) != 0U));
    CHECK(safe_across_call);
  }

  SECTION(
      "S7-CPU-05.3: k_multi_def synthetic value widens interval across all defs without dupes") {
    HIRBuilder b;
    HIRLabel* b2 = b.NewLabel("b2");
    HIRLabel* b3 = b.NewLabel("b3");
    HIRValue* cond = b.CompareNe(b.LoadContext(0U, TypeName::kInt32), b.LoadConstantUint32(0U));
    HIRValue* shared = b.Add(b.LoadContext(8U, TypeName::kInt32), b.LoadConstantUint32(1U));
    b.BranchTrue(cond, b3);

    b.MarkLabel(b2);
    // Synthetic second definition targeting the same HIRValue* (non-SSA k_multi_def path).
    HIRInstr* second_def = b.Module().AllocInstr(Opcode::kAdd, 0U, 0U);
    second_def->dest = shared;
    second_def->SetSrc1(b.LoadContext(16U, TypeName::kInt32));
    second_def->SetSrc2(b.LoadConstantUint32(2U));
    b.CurrentBlock()->AppendInstr(second_def);
    b.Branch(b3);

    b.MarkLabel(b3);
    b.StoreContext(24U, shared);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    ControlFlowAnalysisPass cfa;
    cfa.Run(b.Module(), opts);
    RegisterAllocationPass ra;
    REQUIRE(ra.Run(b.Module(), opts));

    // Interval must cover BOTH the first def in entry AND the second def in b2 AND use in b3!
    const std::uint32_t first_def_ord = shared->def->ordinal;
    const std::uint32_t second_def_ord = second_def->ordinal;
    CHECK(shared->live_start <= first_def_ord);
    CHECK(shared->live_end >= second_def_ord);
    CHECK(shared->assigned_reg.IsValid());
  }

  SECTION(
      "S7-CPU-05.3: MemorySequenceCombinationPass + PassManager refresh CFG after InvalidateCfg") {
    HIRBuilder b;
    HIRLabel* loop = b.NewLabel("llsc_loop");
    HIRValue* ea = b.LoadContext(24U, TypeName::kInt32);
    HIRValue* delta = b.LoadContext(32U, TypeName::kInt32);
    b.Branch(loop);

    b.MarkLabel(loop);
    HIRValue* old_v = b.LoadAcquireReserve(ea, TypeName::kInt32, MemFlags::kNone);
    HIRValue* next_v = b.Add(old_v, delta);
    HIRValue* ok = b.StoreReleaseConditional(ea, next_v, MemFlags::kNone);
    b.BranchFalse(ok, loop);
    b.StoreContext(40U, old_v);
    b.Return();
    b.Finalize();

    PassManager pm;
    pm.AddPass<ControlFlowAnalysisPass>();
    pm.AddPass<MemorySequenceCombinationPass>();
    const PassRunResult res = pm.Run(b.Module(), CompilerOptions{});
    REQUIRE(res.ok);
    CHECK(CountOpcode(b.Module(), Opcode::kAtomicAdd) == 1U);
    CHECK(b.Module().IsCfgValid());
  }
}

TEST_CASE(
    "ValueReductionPass: bitwise-cone narrowing materializes at cone def and preserves SSA "
    "dominance",
    "[hir][passes][value_reduction]") {
  SECTION(
      "Same-block earlier truncates unlocked by mid-block And(And(x,C1),C2) fold stay dominated") {
    // Reproduces the exact retail Forza 4 Disc 2 (0x821C2A00) / RE: Revelations 2 (0x8219C6F8)
    // sequence: `masked = And(ZeroExtend(x32, i64), C1)` initially has an earlier Truncate, a
    // mid-block non-truncate `And(masked, C2)` user (which ValueReduction folds into
    // `And(ZeroExtend(x32, i64), C1 & C2)`), and a later Truncate that then triggers cone
    // narrowing for ALL Truncate users of `masked`.
    HIRBuilder b;
    HIRValue* x32 = b.LoadContext(24U, TypeName::kInt32);
    HIRValue* zext = b.ZeroExtend(x32, TypeName::kInt64);
    HIRValue* masked = b.And(zext, b.LoadConstantUint64(0x00FF'FFFFULL));

    // Earlier truncate before the mid-block non-truncate user.
    HIRValue* trunc_early = b.Truncate(masked, TypeName::kInt32);
    b.StoreContext(32U, trunc_early);

    // Mid-block non-truncate user that gets folded away by ValueReductionPass `And(And(x,C1),C2)`.
    HIRValue* combined = b.And(masked, b.LoadConstantUint64(0x0000'FFFFULL));
    b.StoreContext(40U, combined);

    // Later truncate visited AFTER `combined` stopped using `masked`.
    HIRValue* trunc_late = b.Truncate(masked, TypeName::kInt32);
    b.StoreContext(48U, trunc_late);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    const PassRunResult res = PassManager::RunDefaultPipeline(b.Module(), opts);
    REQUIRE(res.ok);
    CHECK(HIRValidator::Validate(b.Module()).valid);
  }

  SECTION("Cross-block sibling truncates sharing a dominating bitwise cone stay dominated") {
    HIRBuilder b;
    HIRLabel* else_lbl = b.NewLabel("else_blk");
    HIRLabel* exit_lbl = b.NewLabel("exit_blk");

    HIRValue* x32 = b.LoadContext(24U, TypeName::kInt32);
    HIRValue* cond = b.CompareNe(b.LoadContext(16U, TypeName::kInt32), b.LoadConstantUint32(0U));
    HIRValue* cone =
        b.And(b.ZeroExtend(x32, TypeName::kInt64), b.LoadConstantUint64(0x0F0F'0F0FULL));
    b.BranchFalse(cond, else_lbl);

    // Sibling branch 1: truncate cone.
    HIRValue* t1 = b.Truncate(cone, TypeName::kInt32);
    b.StoreContext(32U, t1);
    b.Branch(exit_lbl);

    // Sibling branch 2 (not dominated by branch 1): also truncate cone.
    b.MarkLabel(else_lbl);
    HIRValue* t2 = b.Truncate(cone, TypeName::kInt32);
    b.StoreContext(40U, t2);
    b.Branch(exit_lbl);

    b.MarkLabel(exit_lbl);
    b.Return();
    b.Finalize();

    CompilerOptions opts;
    opts.validate_after_each_pass = true;
    const PassRunResult res = PassManager::RunDefaultPipeline(b.Module(), opts);
    REQUIRE(res.ok);
    CHECK(HIRValidator::Validate(b.Module()).valid);
  }
}
