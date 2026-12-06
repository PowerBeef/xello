// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/a64/a64_emitter.h"
#include "xello/cpu/aot/aot_compiler.h"
#include "xello/cpu/aot/aot_loader.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/hir/hir_pass.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/memory/memory.h"

#include "cpu/equivalence_classes.h"

#include <array>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <print>
#include <random>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::aot;
using namespace xello::cpu::hir;
using namespace xello::cpu::oracle;
using namespace xello::cpu::ppc;
using namespace xello::memory;

constexpr std::uint32_t GprOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfGpr(idx));
}

constexpr std::uint32_t VrOff(std::uint32_t idx) noexcept {
  return static_cast<std::uint32_t>(OffsetOfVr(idx));
}

// Dummy C trampolines so Tier-1 emitter generates realistic cold stubs / MMIO / call paths.
std::uint32_t DummyMmioRead32(void* /*backend*/, std::uint32_t /*addr*/) noexcept {
  return 0U;
}
void DummyMmioWrite32(void* /*backend*/, std::uint32_t /*addr*/, std::uint32_t /*val*/) noexcept {}
void DummyTrapDispatch(void* /*backend*/, PPCContext* /*ctx*/, std::uint32_t /*code*/) noexcept {}
void* DummyResolveFn(void* /*backend*/, PPCContext* /*ctx*/, std::uint32_t /*addr*/) noexcept {
  return nullptr;
}
void DummyDispatchExtern(void* /*backend*/, PPCContext* /*ctx*/, std::uint64_t /*id*/) noexcept {}
void DummyInitFpcr(std::uint32_t /*fpscr*/) noexcept {}

struct MegaModuleBuildResult {
  std::unique_ptr<HIRModule> module;
  double build_ms = 0.0;
  double hir_passes_ms = 0.0;
};

// Synthesizes a realistic Xbox 360 mega-function modeled after Halo 4 `0x8250A190` (~37k-52k
// blocks, ~500k-840k ARM64 words): deep dominator spine, nested diamonds, multi-way switch
// dispatch chains, scalar & pure-VMX128 natural loops, cross-call live GPR/Vec values, guest calls,
// indirect calls, guest loads/stores, extract-bit branches, traps, and early returns.
//
// Runtime contract (for live execution verification):
//   - r3 == 0x12345678 -> executes near path (VMX add + scalar return) -> r3 = 0x5A5A1111.
//   - r3 == 0xCAFEBABE -> takes a >2 MiB forward branch to the far tail segment, runs a pure-VMX128
//     loop + scalar checksum -> r3 = 0x5A5A9999.
MegaModuleBuildResult BuildSyntheticMegaModule(std::uint32_t num_segments,
                                               std::uint32_t base_guest_pc = 0x8250A190U,
                                               bool high_return_fan_in = false) {
  using Clock = std::chrono::steady_clock;
  const auto t0 = Clock::now();

  auto mod = std::make_unique<HIRModule>(1024U * 1024U);
  HIRBuilder b(*mod);
  b.SetFunctionName("synthetic_mega_37k");
  b.SetGuestRange(base_guest_pc, base_guest_pc + num_segments * 64U);

  std::vector<HIRLabel*> seg_labels(num_segments);
  for (std::uint32_t s = 0U; s < num_segments; ++s) {
    seg_labels[s] = b.NewLabel();
  }
  HIRLabel* far_tail_lbl = b.NewLabel();
  HIRLabel* near_fast_lbl = b.NewLabel();
  HIRLabel* final_exit_lbl = b.NewLabel();

  // Entry block: dispatch fast deterministic verification paths before the 37k-block body.
  b.SetGuestPc(base_guest_pc);
  HIRValue* r3_in = b.LoadContext(GprOff(3U), TypeName::kInt64);
  HIRValue* is_far = b.CompareEq(r3_in, b.LoadConstantUint64(0xCAFEBABEULL));
  b.BranchTrue(is_far, far_tail_lbl);

  HIRLabel* entry_chk2 = b.NewLabel();
  b.MarkLabel(entry_chk2);
  HIRValue* is_near = b.CompareEq(r3_in, b.LoadConstantUint64(0x12345678ULL));
  b.BranchTrue(is_near, near_fast_lbl);
  b.Branch(seg_labels[0U]);

  // Near verification path (short forward jump + VMX add + scalar return).
  b.MarkLabel(near_fast_lbl);
  {
    HIRValue* v0 = b.LoadContext(VrOff(0U), TypeName::kVec128);
    HIRValue* v1 = b.LoadContext(VrOff(1U), TypeName::kVec128);
    HIRValue* vsum = b.VecAdd(v0, v1, VecLaneType::kFloat32);
    b.StoreContext(VrOff(2U), vsum);
    b.StoreContext(GprOff(3U), b.LoadConstantUint64(0x5A5A1111ULL));
    b.Return();
  }

  for (std::uint32_t s = 0U; s < num_segments; ++s) {
    const std::uint32_t pc = base_guest_pc + 0x100U + s * 64U;
    b.SetGuestPc(pc);
    b.MarkLabel(seg_labels[s]);

    HIRLabel* next_seg = (s + 1U < num_segments) ? seg_labels[s + 1U] : final_exit_lbl;
    HIRLabel* left_lbl = b.NewLabel();
    HIRLabel* right_lbl = b.NewLabel();
    HIRLabel* merge_lbl = b.NewLabel();
    HIRLabel* call_lbl = b.NewLabel();
    HIRLabel* post_call_lbl = b.NewLabel();
    HIRLabel* loop_hdr_lbl = b.NewLabel();
    HIRLabel* loop_body_lbl = b.NewLabel();
    HIRLabel* loop_exit_lbl = b.NewLabel();
    HIRLabel* alt_lbl = b.NewLabel();

    HIRValue* a = b.LoadContext(GprOff(4U), TypeName::kInt64);
    HIRValue* c = b.LoadContext(GprOff(5U), TypeName::kInt64);
    HIRValue* addr = b.LoadContext(GprOff(6U), TypeName::kInt32);
    HIRValue* sum = b.Add(a, b.LoadConstantUint64(static_cast<std::uint64_t>(s) + 1ULL));
    HIRValue* bf = b.BitfieldExtract(sum, 2U, 0U, 16U);
    HIRValue* bit = b.ExtractBit(bf, b.LoadConstantUint32(3U));
    b.BranchTrue(bit, left_lbl);
    b.Branch(right_lbl);

    b.SetGuestPc(pc + 8U);
    b.MarkLabel(left_lbl);
    {
      HIRValue* loaded = b.Load(addr, TypeName::kInt32, MemFlags::kBigEndian);
      HIRValue* ext = b.ZeroExtend(loaded, TypeName::kInt64);
      HIRValue* mixed = b.Xor(ext, c);
      b.StoreContext(GprOff(7U), mixed);
      b.Branch(merge_lbl);
    }

    b.SetGuestPc(pc + 16U);
    b.MarkLabel(right_lbl);
    {
      HIRValue* trunc = b.Truncate(sum, TypeName::kInt32);
      b.Store(addr, trunc, MemFlags::kBigEndian);
      HIRValue* cmp_alt = b.CompareSlt(a, c);
      b.BranchTrue(cmp_alt, alt_lbl);
      b.Branch(merge_lbl);
    }

    b.SetGuestPc(pc + 20U);
    b.MarkLabel(alt_lbl);
    {
      if (high_return_fan_in || (s % 10U) == 0U) {
        b.StoreContext(GprOff(3U), sum);
        b.Return();
      } else if ((s % 37U) == 0U) {
        b.Trap(static_cast<std::uint32_t>(s & 0xFFU));
      } else {
        HIRValue* sel = b.Select(b.CompareUgt(sum, c), sum, c);
        b.StoreContext(GprOff(8U), sel);
        b.Branch(merge_lbl);
      }
    }

    b.SetGuestPc(pc + 28U);
    b.MarkLabel(merge_lbl);
    {
      HIRValue* live0 = b.LoadContext(GprOff(9U), TypeName::kInt64);
      HIRValue* live1 = b.Add(live0, b.LoadConstantUint64(7ULL));
      HIRValue* live2 = b.Sub(c, live1);
      HIRValue* vlive = b.LoadContext(VrOff(3U), TypeName::kVec128);
      HIRValue* cond_call = b.CompareNe(live2, b.LoadConstantUint64(0ULL));
      b.BranchFalse(cond_call, post_call_lbl);

      b.SetGuestPc(pc + 32U);
      b.MarkLabel(call_lbl);
      if ((s % 64U) == 0U) {
        HIRValue* fn_ptr = b.LoadContext(GprOff(10U), TypeName::kInt32);
        b.CallIndirect(fn_ptr);
      } else if ((s % 128U) == 0U) {
        b.CallExtern(0x1000ULL + s);
      } else {
        const std::uint32_t callee_pc = 0x82001000U + ((s & 0xFFU) * 16U);
        b.Call(callee_pc);
      }
      HIRValue* after_sum = b.Add(live1, live2);
      b.StoreContext(GprOff(9U), after_sum);
      b.StoreContext(VrOff(4U), vlive);
      b.Branch(post_call_lbl);
    }

    b.SetGuestPc(pc + 40U);
    b.MarkLabel(post_call_lbl);
    {
      HIRValue* n = b.LoadContext(GprOff(11U), TypeName::kInt32);
      HIRValue* has_iters = b.CompareNe(n, b.LoadConstantUint32(0U));
      b.BranchFalse(has_iters, loop_exit_lbl);
      b.Branch(loop_hdr_lbl);
    }

    b.SetGuestPc(pc + 44U);
    b.MarkLabel(loop_hdr_lbl);
    {
      HIRValue* cnt = b.LoadContext(GprOff(11U), TypeName::kInt32);
      HIRValue* dec = b.Sub(cnt, b.LoadConstantUint32(1U));
      b.StoreContext(GprOff(11U), dec);
      HIRValue* keep_going = b.CompareNe(dec, b.LoadConstantUint32(0U));
      b.BranchTrue(keep_going, loop_body_lbl);
      b.Branch(loop_exit_lbl);
    }

    b.SetGuestPc(pc + 52U);
    b.MarkLabel(loop_body_lbl);
    {
      if ((s % 3U) == 0U) {
        HIRValue* va = b.LoadContext(VrOff(0U), TypeName::kVec128);
        HIRValue* vb = b.LoadContext(VrOff(1U), TypeName::kVec128);
        HIRValue* vc = b.LoadContext(VrOff(2U), TypeName::kVec128);
        HIRValue* fma = b.VecMulAdd(va, vb, vc, VecLaneType::kFloat32);
        if ((s % 9U) == 0U) {
          fma = b.VecDotProduct4(fma, vb);
        } else if ((s % 9U) == 3U) {
          fma = b.VecRecip(fma);
        }
        b.StoreContext(VrOff(2U), fma);
      } else {
        HIRValue* acc = b.LoadContext(GprOff(5U), TypeName::kInt64);
        HIRValue* rot = b.RotateLeft(acc, b.LoadConstantUint64(5ULL));
        b.StoreContext(GprOff(5U), b.Add(rot, b.LoadConstantUint64(13ULL)));
      }
      b.Branch(loop_hdr_lbl);
    }

    b.SetGuestPc(pc + 60U);
    b.MarkLabel(loop_exit_lbl);
    if ((s % 100U) == 50U && (s + 8U) < num_segments) {
      HIRValue* sw_key = b.LoadContext(GprOff(12U), TypeName::kInt32);
      HIRValue* k0 = b.CompareEq(sw_key, b.LoadConstantUint32(0U));
      b.BranchTrue(k0, seg_labels[s + 2U]);
      HIRLabel* sw1 = b.NewLabel();
      b.MarkLabel(sw1);
      HIRValue* k1 = b.CompareEq(sw_key, b.LoadConstantUint32(4U));
      b.BranchTrue(k1, seg_labels[s + 4U]);
      HIRLabel* sw2 = b.NewLabel();
      b.MarkLabel(sw2);
      HIRValue* k2 = b.CompareEq(sw_key, b.LoadConstantUint32(8U));
      b.BranchTrue(k2, seg_labels[s + 6U]);
      b.Branch(next_seg);
    } else {
      b.Branch(next_seg);
    }
  }

  // Far tail verification path (>2 MiB away from entry block!).
  b.SetGuestPc(base_guest_pc + num_segments * 64U + 0x100U);
  b.MarkLabel(far_tail_lbl);
  {
    HIRLabel* far_loop = b.NewLabel();
    HIRLabel* far_done = b.NewLabel();
    b.StoreContext(GprOff(11U), b.LoadConstantUint32(4U));
    b.Branch(far_loop);

    b.MarkLabel(far_loop);
    HIRValue* v0 = b.LoadContext(VrOff(0U), TypeName::kVec128);
    HIRValue* v1 = b.LoadContext(VrOff(1U), TypeName::kVec128);
    HIRValue* vprod = b.VecAdd(v0, v1, VecLaneType::kFloat32);
    b.StoreContext(VrOff(0U), vprod);
    HIRValue* c = b.LoadContext(GprOff(11U), TypeName::kInt32);
    HIRValue* next_c = b.Sub(c, b.LoadConstantUint32(1U));
    b.StoreContext(GprOff(11U), next_c);
    HIRValue* more = b.CompareNe(next_c, b.LoadConstantUint32(0U));
    b.BranchTrue(more, far_loop);
    b.Branch(far_done);

    b.MarkLabel(far_done);
    b.StoreContext(GprOff(3U), b.LoadConstantUint64(0x5A5A9999ULL));
    b.Return();
  }

  b.MarkLabel(final_exit_lbl);
  b.StoreContext(GprOff(3U), b.LoadConstantUint64(0xDEADBEEFULL));
  b.Return();

  b.Finalize();
  const auto t1 = Clock::now();

  CompilerOptions opts{};
  opts.AddKnownVirtualLowContextOffset(GprOff(1U));
  opts.AddKnownVirtualLowContextOffset(GprOff(13U));
  opts.enable_control_flow_simplification = false;
  const PassRunResult pass_res = PassManager::RunDefaultPipeline(*mod, opts);
  REQUIRE(pass_res.ok);
  const auto t2 = Clock::now();

  return MegaModuleBuildResult{
      .module = std::move(mod),
      .build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count(),
      .hir_passes_ms = std::chrono::duration<double, std::milli>(t2 - t1).count(),
  };
}

void PrintTimings(const char* label, const A64EmitTimings& t, double commit_ms) {
  std::println(
      stderr,
      "[emit-perf] {:28} | blocks={} hir={} vals={} words={} stubs={} retries={} | "
      "total={:.2f} ms (analyze_scan={:.2f} fpcr_plan={:.2f} reset_lbls={:.2f} emit_blocks={:.2f} "
      "[live_across={:.2f} / {} calls] cold_stubs={:.2f} ready={:.2f}) commit={:.2f} ms",
      label, t.block_count, t.hir_instr_count, t.value_count, t.emitted_words, t.cold_stubs_emitted,
      t.retry_count, t.total_ms, t.analyze_scan_ms, t.compute_fpcr_plan_ms, t.reset_and_labels_ms,
      t.emit_blocks_ms, t.compute_live_across_ms, t.compute_live_across_calls, t.emit_cold_stubs_ms,
      t.ready_ms, commit_ms);
}

// Harness exposing A64LowererBase's zero-alloc immediate emitters and ComputeLiveAcross for
// exhaustive oracle verification.
class CountingPolicy {
 public:
  static constexpr bool supports_promoted_context = false;
  static constexpr bool supports_compare_branch_fusion = false;
  [[nodiscard]] static constexpr bool EnableCompareBranchFusion() noexcept { return false; }
  [[nodiscard]] static constexpr bool CanUseFastmemMmio() noexcept { return false; }
  [[nodiscard]] static constexpr std::uint32_t ExtraUsedGprMask() noexcept { return 0U; }
  [[nodiscard]] static constexpr std::uint32_t ExtraUsedVecMask() noexcept { return 0U; }
  static constexpr void OnCppHelperCall() noexcept {}

  void OnD8D15SaveElided() noexcept { ++d8_d15_elided_; }
  [[nodiscard]] std::size_t D8D15Elided() const noexcept { return d8_d15_elided_; }
  void ResetD8D15Elided() noexcept { d8_d15_elided_ = 0U; }

 private:
  std::size_t d8_d15_elided_ = 0U;
};

class LiveAcrossOracleHarness : public A64HirInstructionLowerer<CountingPolicy> {
 public:
  LiveAcrossOracleHarness()
      : A64HirInstructionLowerer<CountingPolicy>(A64CpuFeatures::DetectHost(), 64U * 1024U) {}

  void LoadModuleForOracle(const HIRModule& mod) { AnalyzeFrame(mod); }

  [[nodiscard]] LiveSaveState QueryFast(const HIRInstr* instr, bool is_cpp_helper) noexcept {
    return ComputeLiveAcross(instr, is_cpp_helper);
  }
};

class ImmTestEmitter : public A64Emitter {
 public:
  ImmTestEmitter() : A64Emitter(A64CpuFeatures::DetectHost(), 64U * 1024U) {}

  template <typename Fn>
  std::vector<std::uint32_t> EmitWords(Fn&& fn) {
    ResetScratchBuffer(4096U);
    fn(*this);
    Asm().ready();
    const auto* w = reinterpret_cast<const std::uint32_t*>(Asm().getCode());
    return {w, w + (Asm().getSize() / sizeof(std::uint32_t))};
  }
};

}  // namespace

TEST_CASE("A64Emitter 37k-block mega-function emission perf and live execution",
          "[cpu][a64][perf]") {
  // 1. Halo-4-proportioned ~37,400-block function + high-fan-in 52,410-block function.
  MegaModuleBuildResult built37k = BuildSyntheticMegaModule(2670U);
  REQUIRE(built37k.module != nullptr);
  REQUIRE(built37k.module->BlockCount() >= 37000U);

  std::println(stderr,
               "[emit-perf] Built 37k HIRModule: blocks={} instrs={} build={:.2f} ms "
               "hir_passes={:.2f} ms",
               built37k.module->BlockCount(), built37k.module->InstructionCount(),
               built37k.build_ms, built37k.hir_passes_ms);

  A64CodeCache code_cache;
  REQUIRE(code_cache.Initialize(A64CodeCacheConfig{
      .pool_size_bytes = 32U * 1024U * 1024U,
      .guest_code_base = 0x82000000U,
      .guest_code_size = 16U * 1024U * 1024U,
  }));

  ReservationTable res_table;
  A64RuntimeEnv env{};
  env.backend_ptr = &code_cache;
  env.reservation_table = &res_table;
  env.code_cache = &code_cache;
  env.init_host_fpcr_fn = &DummyInitFpcr;
  env.dispatch_extern_fn = &DummyDispatchExtern;
  env.resolve_function_fn = &DummyResolveFn;
  env.mmio_read32_fn = &DummyMmioRead32;
  env.mmio_write32_fn = &DummyMmioWrite32;
  env.trap_dispatch_fn = &DummyTrapDispatch;
  env.fastmem_mmio_enabled = true;

  {
    A64Emitter emitter(A64CpuFeatures::DetectHost());
    emitter.SetDetailedTimingsEnabled(true);
    emitter.SetRuntimeEnv(env);
    void* resolve_thunk = emitter.EmitResolveFunctionThunk(code_cache);
    void* g2h_thunk = emitter.EmitGuestToHostThunk(code_cache);
    REQUIRE(resolve_thunk != nullptr);
    REQUIRE(g2h_thunk != nullptr);
    env.resolve_function_thunk = resolve_thunk;
    env.guest_to_host_thunk = g2h_thunk;
    emitter.SetRuntimeEnv(env);

    // 37k-block cold + warm + commit (fastmem=1).
    const A64EmitOutput out = emitter.EmitModule(*built37k.module);
    REQUIRE(out.ok);
    REQUIRE(out.words.size() >= 300000U);
    const CodeAuditReport audit = AuditArm64Instructions(out.words);
    CHECK(audit.x18_access_count == 0U);
    CHECK(audit.sme_instruction_count == 0U);

    const auto t_commit0 = std::chrono::steady_clock::now();
    void* host_code = code_cache.CommitCode(out.words);
    const auto t_commit1 = std::chrono::steady_clock::now();
    REQUIRE(host_code != nullptr);

    const double commit_ms =
        std::chrono::duration<double, std::milli>(t_commit1 - t_commit0).count();
    PrintTimings("Tier1 37k cold (fastmem=1)", emitter.LastEmitTimings(), commit_ms);
    // Strict < 500 ms performance budget (actual M6 RelWithDebInfo ~15-25 ms).
    CHECK(emitter.LastEmitTimings().total_ms < 500.0);

    const A64EmitOutput out_warm = emitter.EmitModule(*built37k.module);
    REQUIRE(out_warm.ok);
    REQUIRE(out_warm.words.size() == out.words.size());
    PrintTimings("Tier1 37k warm (fastmem=1)", emitter.LastEmitTimings(), 0.0);
    CHECK(emitter.LastEmitTimings().total_ms < 500.0);

    // Live M6 execution verification on BOTH near path and >2 MiB far-branch tail path.
    Memory mem;
    REQUIRE(mem.Initialize());
    A64Backend backend;
    REQUIRE(backend.Initialize(&mem, A64BackendConfig{
                                         .code_cache_size = 32U * 1024U * 1024U,
                                         .guest_code_base = 0x82000000U,
                                         .guest_code_size = 16U * 1024U * 1024U,
                                         .run_hir_passes_if_needed = false,
                                     }));
    const A64CompileResult compiled =
        backend.CompileHIR(*built37k.module, 0x8250A190U, "synthetic_mega_37k");
    REQUIRE(compiled.ok);
    REQUIRE(compiled.host_code != nullptr);

    PPCContext ctx{};
    ctx.v[0].f32[0] = 1.5F;
    ctx.v[0].f32[1] = 2.5F;
    ctx.v[0].f32[2] = 3.5F;
    ctx.v[0].f32[3] = 4.5F;
    ctx.v[1].f32[0] = 0.5F;
    ctx.v[1].f32[1] = 1.5F;
    ctx.v[1].f32[2] = 2.5F;
    ctx.v[1].f32[3] = 3.5F;
    ctx.r[3] = 0x12345678ULL;
    REQUIRE(backend.Execute(&ctx, 0x8250A190U));
    CHECK(ctx.r[3] == 0x5A5A1111ULL);
    CHECK(ctx.v[2].f32[0] == 2.0F);
    CHECK(ctx.v[2].f32[1] == 4.0F);
    CHECK(ctx.v[2].f32[2] == 6.0F);
    CHECK(ctx.v[2].f32[3] == 8.0F);

    ctx.v[0].f32[0] = 1.0F;
    ctx.v[0].f32[1] = 2.0F;
    ctx.v[0].f32[2] = 3.0F;
    ctx.v[0].f32[3] = 4.0F;
    ctx.v[1].f32[0] = 0.25F;
    ctx.v[1].f32[1] = 0.5F;
    ctx.v[1].f32[2] = 0.75F;
    ctx.v[1].f32[3] = 1.0F;
    ctx.r[3] = 0xCAFEBABEULL;
    REQUIRE(backend.Execute(&ctx, 0x8250A190U));
    CHECK(ctx.r[3] == 0x5A5A9999ULL);
    CHECK(ctx.v[0].f32[0] == 2.0F);
    CHECK(ctx.v[0].f32[1] == 4.0F);
    CHECK(ctx.v[0].f32[2] == 6.0F);
    CHECK(ctx.v[0].f32[3] == 8.0F);

    backend.Shutdown();
    mem.Shutdown();
  }

  // 2. 37k-block with fastmem=0 (~600k+ ARM64 words, ~8,000+ MMIO+call cold stubs) AND high
  // epilogue fan-in (every segment returns to epilogue_label_!).
  {
    A64RuntimeEnv non_fastmem_env = env;
    non_fastmem_env.fastmem_mmio_enabled = false;
    A64Emitter emitter(A64CpuFeatures::DetectHost());
    emitter.SetDetailedTimingsEnabled(true);
    emitter.SetRuntimeEnv(non_fastmem_env);

    const A64EmitOutput out = emitter.EmitModule(*built37k.module);
    REQUIRE(out.ok);
    REQUIRE(out.words.size() >= 550000U);
    PrintTimings("Tier1 37k cold (fastmem=0)", emitter.LastEmitTimings(), 0.0);
    CHECK(emitter.LastEmitTimings().total_ms < 500.0);
  }

  // 3. 52k-block + high epilogue fan-in (~3,735 branches to a single epilogue_label_) stress.
  {
    MegaModuleBuildResult built52k =
        BuildSyntheticMegaModule(3735U, 0x82600000U, /*high_return_fan_in=*/true);
    A64RuntimeEnv non_fastmem_env = env;
    non_fastmem_env.fastmem_mmio_enabled = false;
    A64Emitter emitter(A64CpuFeatures::DetectHost());
    emitter.SetDetailedTimingsEnabled(true);
    emitter.SetRuntimeEnv(non_fastmem_env);

    const A64EmitOutput out = emitter.EmitModule(*built52k.module);
    REQUIRE(out.ok);
    REQUIRE(out.words.size() >= 650000U);
    PrintTimings("Tier1 52k fan-in (fm=0)", emitter.LastEmitTimings(), 0.0);
    CHECK(emitter.LastEmitTimings().total_ms < 500.0);
  }

  code_cache.Shutdown();
}

TEST_CASE("EncodeArm64BitmaskImm and zero-alloc immediate emitters exhaustive oracle",
          "[cpu][a64][perf]") {
  // 1. Exhaustively verify ALL 5,334 valid 64-bit and ALL 1,302 valid 32-bit ARM64 logical
  // bitmask immediates word-for-word against xbyak_aarch64's encoder!
  ImmTestEmitter emitter;

  std::size_t verified_64 = 0U;
  for (const std::uint32_t size : {2U, 4U, 8U, 16U, 32U, 64U}) {
    const std::uint64_t elem_mask = (size == 64U) ? ~0ULL : ((1ULL << size) - 1ULL);
    for (std::uint32_t ones = 1U; ones < size; ++ones) {
      const std::uint64_t base = (1ULL << ones) - 1ULL;
      for (std::uint32_t rot = 0U; rot < size; ++rot) {
        const std::uint64_t elem =
            (rot == 0U) ? base : (((base >> rot) | (base << (size - rot))) & elem_mask);
        std::uint64_t val = 0ULL;
        for (std::uint32_t shift = 0U; shift < 64U; shift += size) {
          val |= (elem << shift);
        }
        const auto enc = A64LowererBase::EncodeArm64BitmaskImm(val, 64U);
        REQUIRE(enc.has_value());

        const auto fast_words = emitter.EmitWords([&](ImmTestEmitter& e) {
          e.EmitAndImmSafe(e.Asm().x3, e.Asm().x5, val);
          e.EmitOrrImmSafe(e.Asm().x4, e.Asm().x6, val);
          e.EmitEorImmSafe(e.Asm().x7, e.Asm().x8, val);
          e.EmitTstImmSafe(e.Asm().x9, val);
        });
        const auto ref_words = emitter.EmitWords([&](ImmTestEmitter& e) {
          e.Asm().and_(e.Asm().x3, e.Asm().x5, val);
          e.Asm().orr(e.Asm().x4, e.Asm().x6, val);
          e.Asm().eor(e.Asm().x7, e.Asm().x8, val);
          e.Asm().tst(e.Asm().x9, val);
        });
        REQUIRE(fast_words == ref_words);
        ++verified_64;
      }
    }
  }
  CHECK(verified_64 == 5334U);

  std::size_t verified_32 = 0U;
  for (const std::uint32_t size : {2U, 4U, 8U, 16U, 32U}) {
    const std::uint32_t elem_mask = (size == 32U) ? 0xFFFFFFFFU : ((1U << size) - 1U);
    for (std::uint32_t ones = 1U; ones < size; ++ones) {
      const std::uint32_t base = (1U << ones) - 1U;
      for (std::uint32_t rot = 0U; rot < size; ++rot) {
        const std::uint32_t elem =
            (rot == 0U) ? base : (((base >> rot) | (base << (size - rot))) & elem_mask);
        std::uint32_t val = 0U;
        for (std::uint32_t shift = 0U; shift < 32U; shift += size) {
          val |= (elem << shift);
        }
        const auto enc = A64LowererBase::EncodeArm64BitmaskImm(val, 32U);
        REQUIRE(enc.has_value());

        const auto fast_words = emitter.EmitWords([&](ImmTestEmitter& e) {
          e.EmitAndImmSafe(e.Asm().w3, e.Asm().w5, val);
          e.EmitOrrImmSafe(e.Asm().w4, e.Asm().w6, val);
          e.EmitEorImmSafe(e.Asm().w7, e.Asm().w8, val);
          e.EmitTstImmSafe(e.Asm().w9, val);
        });
        const auto ref_words = emitter.EmitWords([&](ImmTestEmitter& e) {
          e.Asm().and_(e.Asm().w3, e.Asm().w5, val);
          e.Asm().orr(e.Asm().w4, e.Asm().w6, val);
          e.Asm().eor(e.Asm().w7, e.Asm().w8, val);
          e.Asm().tst(e.Asm().w9, val);
        });
        REQUIRE(fast_words == ref_words);
        ++verified_32;
      }
    }
  }
  CHECK(verified_32 == 1302U);

  // 1b. Exhaustively verify FastLabel branch encodings (B, B.<cond> x16, CBZ/CBNZ 32/64,
  // TBZ/TBNZ bits 0..63, forward & backward) word-for-word against xbyak_aarch64!
  {
    const auto fast_branch_words = emitter.EmitWords([&](ImmTestEmitter& e) {
      e.ResetFastLabels(0U, 8U, 256U);
      const auto back_lbl = e.AllocFastLabel();
      const auto fwd_lbl = e.AllocFastLabel();
      e.BindFastLabel(back_lbl);
      e.Asm().nop();
      e.EmitFastB(fwd_lbl);
      e.EmitFastB(back_lbl);
      for (std::uint32_t c = 0U; c < 16U; ++c) {
        const auto cond = static_cast<Xbyak_aarch64::Cond>(c);
        e.EmitFastBCond(cond, fwd_lbl);
        e.EmitFastBCond(cond, back_lbl);
      }
      e.EmitFastCbz(e.Asm().x3, fwd_lbl);
      e.EmitFastCbnz(e.Asm().x3, back_lbl);
      e.EmitFastCbz(e.Asm().w5, fwd_lbl);
      e.EmitFastCbnz(e.Asm().w5, back_lbl);
      e.EmitFastCbz(e.Asm().xzr, fwd_lbl);
      e.EmitFastCbnz(e.Asm().wzr, back_lbl);
      for (std::uint32_t bit = 0U; bit < 64U; ++bit) {
        e.EmitFastTbz(e.Asm().x7, bit, fwd_lbl);
        e.EmitFastTbnz(e.Asm().x7, bit, back_lbl);
      }
      for (std::uint32_t bit = 0U; bit < 32U; ++bit) {
        e.EmitFastTbz(e.Asm().w9, bit, fwd_lbl);
        e.EmitFastTbnz(e.Asm().w9, bit, back_lbl);
      }
      e.BindFastLabel(fwd_lbl);
      e.Asm().ret();
      REQUIRE_FALSE(e.HasUnboundFastBranches());
    });
    const auto ref_branch_words = emitter.EmitWords([&](ImmTestEmitter& e) {
      Xbyak_aarch64::Label back_lbl;
      Xbyak_aarch64::Label fwd_lbl;
      e.Asm().L(back_lbl);
      e.Asm().nop();
      e.Asm().b(fwd_lbl);
      e.Asm().b(back_lbl);
      for (std::uint32_t c = 0U; c < 16U; ++c) {
        const auto cond = static_cast<Xbyak_aarch64::Cond>(c);
        e.Asm().b(cond, fwd_lbl);
        e.Asm().b(cond, back_lbl);
      }
      e.Asm().cbz(e.Asm().x3, fwd_lbl);
      e.Asm().cbnz(e.Asm().x3, back_lbl);
      e.Asm().cbz(e.Asm().w5, fwd_lbl);
      e.Asm().cbnz(e.Asm().w5, back_lbl);
      e.Asm().cbz(e.Asm().xzr, fwd_lbl);
      e.Asm().cbnz(e.Asm().wzr, back_lbl);
      for (std::uint32_t bit = 0U; bit < 64U; ++bit) {
        e.Asm().tbz(e.Asm().x7, bit, fwd_lbl);
        e.Asm().tbnz(e.Asm().x7, bit, back_lbl);
      }
      for (std::uint32_t bit = 0U; bit < 32U; ++bit) {
        e.Asm().tbz(e.Asm().w9, bit, fwd_lbl);
        e.Asm().tbnz(e.Asm().w9, bit, back_lbl);
      }
      e.Asm().L(fwd_lbl);
      e.Asm().ret();
    });
    REQUIRE(fast_branch_words == ref_branch_words);

    // Verify exact range limits throw ERR_LABEL_IS_TOO_FAR.
    CHECK_NOTHROW(A64LowererBase::EncodeFastBranchWord(0x36000000U,
                                                       A64LowererBase::FastBranchKind::kTbz, 8191));
    CHECK_NOTHROW(A64LowererBase::EncodeFastBranchWord(
        0x36000000U, A64LowererBase::FastBranchKind::kTbz, -8192));
    CHECK_THROWS_AS(A64LowererBase::EncodeFastBranchWord(
                        0x36000000U, A64LowererBase::FastBranchKind::kTbz, 8192),
                    Xbyak_aarch64::Error);
    CHECK_THROWS_AS(A64LowererBase::EncodeFastBranchWord(
                        0x36000000U, A64LowererBase::FastBranchKind::kTbz, -8193),
                    Xbyak_aarch64::Error);
    CHECK_THROWS_AS(A64LowererBase::EncodeFastBranchWord(
                        0x54000000U, A64LowererBase::FastBranchKind::kBCond, 262144),
                    Xbyak_aarch64::Error);
    CHECK_THROWS_AS(
        A64LowererBase::EncodeFastBranchWord(0x14000000U, A64LowererBase::FastBranchKind::kB,
                                             static_cast<std::int64_t>(1ULL << 25U)),
        Xbyak_aarch64::Error);
  }

  // 2. Live M6 ARM64 execution verification for EmitLoadImm64 & EmitLoadImm32 across all
  // equivalence_classes.h 64-bit/32-bit boundary values + tricky MOVZ/MOVN/ORR/MOVK patterns!
  A64CodeCache cache;
  REQUIRE(cache.Initialize(A64CodeCacheConfig{
      .pool_size_bytes = 2U * 1024U * 1024U,
      .guest_code_base = 0x82000000U,
      .guest_code_size = 0x00100000U,
  }));

  std::vector<std::uint64_t> test_u64(k_msr_sf0_boundary_values.begin(),
                                      k_msr_sf0_boundary_values.end());
  const std::array<std::uint64_t, 16> extra_u64 = {
      0x0000FFFF00000000ULL, 0xFFFF000000000000ULL, 0x0000FFFFFFFFFFFFULL, 0x1234FFFFFFFFFFFFULL,
      0xFFFF1234FFFF5678ULL, 0x1234FFFF5678FFFFULL, 0x1234FFFFFFFF5678ULL, 0xFFFFFFFF1234FFFFULL,
      0x000000010B534000ULL, 0x000000010B530000ULL, 0x123456789ABCDEF0ULL, 0x03C00000ULL,
      ~0x03C00000ULL,        0xAAAAAAAAAAAAAAAAULL, 0x5555555555555555ULL, 0xF00000000000000FULL,
  };
  test_u64.insert(test_u64.end(), extra_u64.begin(), extra_u64.end());

  std::mt19937_64 rng(0x5E110A64ULL);  // NOLINT(bugprone-random-generator-seed)
  for (int i = 0; i < 64; ++i) {
    test_u64.push_back(rng());
  }

  for (const std::uint64_t expected : test_u64) {
    const auto words = emitter.EmitWords([&](ImmTestEmitter& e) {
      e.EmitBtiJc();
      e.EmitLoadImm64(e.Asm().x0, expected);
      e.Asm().ret();
    });
    void* fn_ptr = cache.CommitCode(words);
    REQUIRE(fn_ptr != nullptr);
    auto fn = reinterpret_cast<std::uint64_t (*)()>(fn_ptr);
    CHECK(fn() == expected);
  }

  const std::array<std::uint32_t, 16> extra_u32 = {
      0x00000000U, 0xFFFFFFFFU, 0x0000FFFFU, 0xFFFF0000U, 0xFFFF1234U, 0x1234FFFFU,
      0x8250A190U, 0x7FFFFFFFU, 0x80000000U, 0x00FF00FFU, 0xF000000FU, 0x03C00000U,
      0xFC3FFFFFU, 0x55555555U, 0x12345678U, 0x00000001U,
  };
  for (const std::uint32_t expected : extra_u32) {
    const auto words = emitter.EmitWords([&](ImmTestEmitter& e) {
      e.EmitBtiJc();
      e.EmitLoadImm32(e.Asm().w0, expected);
      e.Asm().ret();
    });
    void* fn_ptr = cache.CommitCode(words);
    REQUIRE(fn_ptr != nullptr);
    auto fn = reinterpret_cast<std::uint32_t (*)()>(fn_ptr);
    CHECK(fn() == expected);
  }

  cache.Shutdown();
}

TEST_CASE("ComputeLiveAcross blocked max-tree exact equivalence vs brute-force oracle",
          "[cpu][a64][perf]") {
  const std::array<std::size_t, 8> sizes = {0U, 1U, 31U, 32U, 33U, 64U, 65U, 2048U};
  std::mt19937 rng(0xC0FFEE42U);  // NOLINT(bugprone-random-generator-seed)

  for (const std::size_t num_vals : sizes) {
    HIRModule mod(256U * 1024U);
    HIRBlock* blk = mod.AllocBlock();
    mod.AppendBlock(blk);

    const std::uint32_t max_ord =
        static_cast<std::uint32_t>(std::max<std::size_t>(num_vals, 32U)) * 3U;
    std::vector<HIRInstr*> instrs;
    instrs.reserve(num_vals + 16U);
    std::vector<HIRValue*> all_vals;
    all_vals.reserve(num_vals);

    for (std::size_t i = 0U; i < num_vals; ++i) {
      HIRInstr* ins = mod.AllocInstr(Opcode::kNop);
      ins->ordinal = static_cast<std::uint32_t>((i * 3U) % max_ord);
      const auto kind = static_cast<std::uint32_t>(i % 5U);
      TypeName ty = TypeName::kInt64;
      RegClass rc = RegClass::kGpr;
      auto reg_idx = static_cast<std::uint8_t>(i % 16U);
      if (kind == 1U) {
        // Callee-saved GPR x24..x28 (must be excluded from LiveSaveState!).
        reg_idx = static_cast<std::uint8_t>(24U + (i % 5U));
      } else if (kind == 2U) {
        ty = TypeName::kFloat64;
        rc = RegClass::kVec;
        reg_idx = static_cast<std::uint8_t>(i % 32U);  // Includes d8..d15!
      } else if (kind == 3U) {
        ty = TypeName::kVec128;
        rc = RegClass::kVec;
        reg_idx = static_cast<std::uint8_t>(i % 32U);
      } else if (kind == 4U) {
        ty = TypeName::kFloat32;
        rc = RegClass::kVec;
        reg_idx = static_cast<std::uint8_t>(8U + (i % 8U));  // Specifically d8..d15!
      }

      HIRValue* v = mod.AllocValue(ty);
      v->def = ins;
      ins->dest = v;
      if ((i % 11U) == 0U) {
        // Spilled value (not allocated -> must be ignored).
        v->assigned_reg =
            AssignedReg{.reg_class = rc, .reg_index = invalid_reg_index, .spill_slot = 0};
      } else {
        v->assigned_reg =
            AssignedReg{.reg_class = rc, .reg_index = reg_idx, .spill_slot = invalid_spill_slot};
      }

      // Mix global spanning intervals, point/adjacent intervals (k..k, k..k+1), minimal k..k+2,
      // and out-of-order randomized intervals to stress non-RPO / unsorted layouts!
      if (i == 0U) {
        v->live_start = 0U;
        v->live_end = max_ord + 10U;
      } else if ((i % 7U) == 0U) {
        v->live_start = ins->ordinal;
        v->live_end = ins->ordinal;
      } else if ((i % 7U) == 1U) {
        v->live_start = ins->ordinal;
        v->live_end = ins->ordinal + 1U;
      } else if ((i % 7U) == 2U) {
        v->live_start = ins->ordinal;
        v->live_end = ins->ordinal + 2U;
      } else {
        const std::uint32_t s = rng() % max_ord;
        const std::uint32_t len = 1U + (rng() % (max_ord / 4U + 4U));
        v->live_start = s;
        v->live_end = s + len;
      }
      blk->AppendInstr(ins);
      instrs.push_back(ins);
      all_vals.push_back(v);
    }

    // Add an extra call-like probe instruction with null dest.
    HIRInstr* probe = mod.AllocInstr(Opcode::kCall);
    blk->AppendInstr(probe);

    LiveAcrossOracleHarness harness;
    harness.LoadModuleForOracle(mod);

    // Brute-force reference oracle matching the exact original ComputeLiveAcross semantics.
    auto oracle_query = [&](const HIRInstr* q_instr, bool is_cpp_helper,
                            std::size_t& out_d8_elided) -> A64LowererBase::LiveSaveState {
      A64LowererBase::LiveSaveState st{};
      out_d8_elided = 0U;
      const std::uint32_t ord = q_instr->ordinal;
      for (const HIRValue* val : all_vals) {
        if (val == nullptr || val == q_instr->dest || !val->assigned_reg.IsAllocated()) {
          continue;
        }
        if (val->live_start < ord && val->live_end > ord) {
          if (val->assigned_reg.reg_class == RegClass::kGpr) {
            if (val->assigned_reg.reg_index < 16U) {
              st.gpr_mask |= (1U << val->assigned_reg.reg_index);
            }
          } else if (val->assigned_reg.reg_class == RegClass::kVec) {
            const std::uint32_t r = val->assigned_reg.reg_index;
            if (IsFloatType(val->type)) {
              if (is_cpp_helper && r >= 8U && r <= 15U) {
                ++out_d8_elided;
                continue;
              }
              st.vec64_mask |= (1U << r);
            } else {
              st.vec128_mask |= (1U << r);
            }
          }
        }
      }
      st.vec64_mask &= ~st.vec128_mask;
      return st;
    };

    // Query out-of-order ordinals across the full range (including boundary 0, 1, max_ord+10)
    // AND self-dest queries (where q_instr->dest is live across q_instr->ordinal!).
    for (std::uint32_t q = 0U; q < 128U; ++q) {
      const bool is_helper = (q & 1U) != 0U;
      const std::uint32_t q_ord =
          (q == 0) ? 0U : ((q == 1) ? 1U : ((q == 2) ? (max_ord + 10U) : (rng() % (max_ord + 5U))));
      probe->ordinal = q_ord;
      probe->dest = (!all_vals.empty() && (q % 4 == 0)) ? all_vals[q % all_vals.size()] : nullptr;

      std::size_t expected_elided = 0U;
      const auto expected = oracle_query(probe, is_helper, expected_elided);

      harness.Policy().ResetD8D15Elided();
      const auto actual = harness.QueryFast(probe, is_helper);

      REQUIRE(actual.gpr_mask == expected.gpr_mask);
      REQUIRE(actual.vec64_mask == expected.vec64_mask);
      REQUIRE(actual.vec128_mask == expected.vec128_mask);
      REQUIRE(harness.Policy().D8D15Elided() == expected_elided);
    }
  }
}

TEST_CASE("Tier-2 AotCompiler large-function perf and Tier-1 live parity",
          "[cpu][a64][aot][perf]") {
  // 200 segments (~2,800 blocks) with pure-VMX128 loops, calls, switches, and far-tail path.
  MegaModuleBuildResult built_t1 = BuildSyntheticMegaModule(200U, 0x82700000U);
  MegaModuleBuildResult built_t2 = BuildSyntheticMegaModule(200U, 0x82700000U);
  REQUIRE(built_t1.module->BlockCount() >= 2500U);

  AotCompileOptions aot_opts{};
  aot_opts.fastmem_mmio_enabled = true;
  aot_opts.guest_code_base = 0x82000000U;
  aot_opts.guest_code_size = 16U * 1024U * 1024U;
  AotCompiler aot_compiler(A64CpuFeatures::DetectHost(), aot_opts);

  const AotCompileResult aot_res =
      aot_compiler.CompileHIR(*built_t2.module, 0x82700000U, 200U * 64U);
  REQUIRE(aot_res.ok);
  CHECK(aot_res.audit_report.x18_access_count == 0U);
  CHECK(aot_res.audit_report.sme_instruction_count == 0U);
  CHECK(aot_res.compile_time_us < 500000.0);

  std::println(stderr, "[emit-perf] Tier2 AOT 2.8k-block compile={:.2f} ms words={} far_stubs={}",
               aot_res.compile_time_us / 1000.0, aot_res.function.code_words.size(),
               aot_res.optimize_stats.far_stubs_emitted);

  // Execute both Tier-1 and Tier-2 AOT on identical inputs and assert bit-exact parity!
  Memory mem;
  REQUIRE(mem.Initialize());
  A64Backend backend;
  REQUIRE(backend.Initialize(&mem, A64BackendConfig{
                                       .code_cache_size = 16U * 1024U * 1024U,
                                       .guest_code_base = 0x82000000U,
                                       .guest_code_size = 16U * 1024U * 1024U,
                                       .run_hir_passes_if_needed = false,
                                   }));

  const A64CompileResult t1_compiled = backend.CompileHIR(*built_t1.module, 0x82700000U, "mega_t1");
  REQUIRE(t1_compiled.ok);

  PPCContext ctx_t1{};
  ctx_t1.v[0].f32[0] = 1.0F;
  ctx_t1.v[0].f32[1] = 2.0F;
  ctx_t1.v[0].f32[2] = 3.0F;
  ctx_t1.v[0].f32[3] = 4.0F;
  ctx_t1.v[1].f32[0] = 0.25F;
  ctx_t1.v[1].f32[1] = 0.5F;
  ctx_t1.v[1].f32[2] = 0.75F;
  ctx_t1.v[1].f32[3] = 1.0F;
  ctx_t1.r[3] = 0xCAFEBABEULL;
  REQUIRE(backend.ExecuteHostCode(&ctx_t1, t1_compiled.host_code));
  CHECK(ctx_t1.r[3] == 0x5A5A9999ULL);

  // Load Tier-2 AOT into the same backend and run the identical far-branch VMX loop.
  AotLoader loader;
  AotArchive archive{};
  archive.cpu_feature_mask = ComputeCpuFeatureMask(A64CpuFeatures::DetectHost());
  archive.functions.push_back(aot_res.function);
  const AotRuntimeSymbols symbols = AotRuntimeSymbols::FromBackend(backend);
  const AotLoadResult loaded = loader.LoadArchive(archive, symbols, backend.code_cache());
  REQUIRE(loaded.ok);
  REQUIRE(loaded.loaded_function_count == 1U);
  void* const aot_entry = loader.LookupAotEntry(0x82700000U);
  REQUIRE(aot_entry != nullptr);
  REQUIRE(aot_entry != t1_compiled.host_code);

  PPCContext ctx_t2{};
  ctx_t2.v[0].f32[0] = 1.0F;
  ctx_t2.v[0].f32[1] = 2.0F;
  ctx_t2.v[0].f32[2] = 3.0F;
  ctx_t2.v[0].f32[3] = 4.0F;
  ctx_t2.v[1].f32[0] = 0.25F;
  ctx_t2.v[1].f32[1] = 0.5F;
  ctx_t2.v[1].f32[2] = 0.75F;
  ctx_t2.v[1].f32[3] = 1.0F;
  ctx_t2.r[3] = 0xCAFEBABEULL;
  REQUIRE(backend.ExecuteHostCode(&ctx_t2, aot_entry));

  CHECK(ctx_t2.r[3] == ctx_t1.r[3]);
  for (int lane = 0; lane < 4; ++lane) {
    CHECK(ctx_t2.v[0].u32[lane] == ctx_t1.v[0].u32[lane]);
  }

  loader.Unload();
  backend.Shutdown();
  mem.Shutdown();
}
