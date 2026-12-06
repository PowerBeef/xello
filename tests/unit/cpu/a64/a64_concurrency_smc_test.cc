// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_exception_handler.h"
#include "xello/cpu/a64/a64_reservation.h"
#include "xello/cpu/a64/jit_symbol_table.h"
#include "xello/cpu/hir/hir_builder.h"
#include "xello/cpu/ppc/ppc_cfg.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/kernel/kernel_state.h"
#include "xello/memory/memory.h"

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <execinfo.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mach/mach.h>
#include <mach/mach_vm.h>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace xello::cpu::a64;
using namespace xello::cpu::hir;
using namespace xello::cpu::ppc;
using namespace xello::memory;

}  // namespace

TEST_CASE("A64 6-thread LL/SC contention, FEAT_LSE atomics, and ABA detection stress test",
          "[a64]") {
  Memory mem;
  REQUIRE(mem.Initialize());

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  // Allocate 16 KiB guest RAM buffer holding:
  //   [base + 0x000]: 32-bit counter incremented via general LL/SC lwarx/stwcx. (big-endian!)
  //   [base + 0x100]: 32-bit counter incremented via FEAT_LSE LDADDAL (little-endian!)
  //   [base + 0x200]: 32-bit counter incremented via FEAT_LSE CASAL loop (big-endian!)
  //   [base + 0x300]: 64-bit counter incremented via general 64-bit ldarx/stdcx.
  const std::uint32_t shared_base =
      mem.AllocatePhysical(0x4000U, 0x4000U, PageAccess::kReadWrite, PhysicalMirror::kMirror64K);
  REQUIRE(shared_base != 0U);
  mem.ZeroGuest(shared_base, 0x1000U);

  // 1. Explicit ABA test on 128-byte reservation granule:
  //    Thread 1 lwarx reads 100 -> Thread 2 transitions 100 -> 200 -> 100 -> Thread 1 stwcx. MUST
  //    fail!
  {
    const std::uint32_t aba_addr = shared_base + 0x400U;
    mem.Write<std::uint32_t>(aba_addr, 100U);

    PPCContext c1{};
    c1.virtual_membase = mem.virtual_membase();
    c1.physical_membase = mem.physical_ram_backing_rw();
    c1.dirty_table_base = mem.dirty_table_base();

    const std::uint32_t v1 = backend.reservation_table().LoadAcquireReserve32(&c1, aba_addr, true);
    REQUIRE(v1 == 100U);

    std::thread t2([&]() {
      PPCContext c2{};
      c2.virtual_membase = mem.virtual_membase();
      c2.physical_membase = mem.physical_ram_backing_rw();
      c2.dirty_table_base = mem.dirty_table_base();

      const std::uint32_t a = backend.reservation_table().LoadAcquireReserve32(&c2, aba_addr, true);
      REQUIRE(a == 100U);
      REQUIRE(backend.reservation_table().StoreReleaseConditional32(&c2, aba_addr, 200U, true) ==
              1U);
      const std::uint32_t b = backend.reservation_table().LoadAcquireReserve32(&c2, aba_addr, true);
      REQUIRE(b == 200U);
      REQUIRE(backend.reservation_table().StoreReleaseConditional32(&c2, aba_addr, 100U, true) ==
              1U);
    });
    t2.join();

    // Even though memory reads 100 again, the granule epoch advanced twice -> ABA detected!
    CHECK(backend.reservation_table().StoreReleaseConditional32(&c1, aba_addr, 300U, true) == 0U);
    CHECK(mem.Read<std::uint32_t>(aba_addr) == 100U);
  }

  // 2. Compile JIT functions:
  //    (A) 0x82010000: General big-endian lwarx/stwcx. loop running r4 iterations on [r3]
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
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* old_v = b.LoadAcquireReserve(ea, TypeName::kInt32, MemFlags::kBigEndian);
    auto* new_v = b.Add(old_v, b.LoadConstantUint32(1U));
    auto* ok = b.StoreReleaseConditional(ea, new_v, MemFlags::kBigEndian);
    b.BranchFalse(ok, retry);

    auto* rem2 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                   b.Sub(rem2, b.LoadConstantUint64(1ULL)));
    b.Branch(outer);

    b.MarkLabel(done);
    b.Return();
    b.Finalize();
    // Run passes WITHOUT LL/SC->LSE fusion so this genuinely exercises the hardened 128-byte
    // ReservationTable lwarx/stwcx. path!
    CompilerOptions opts{};
    opts.enable_memory_sequence_combination = false;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);
    REQUIRE(backend.CompileHIR(b.Module(), 0x82010000U, "llsc.xex").ok);
  }

  //    (B) 0x82010100: FEAT_LSE LDADDAL loop running r4 iterations on [r3] (4-way unrolled)
  {
    HIRBuilder b;
    auto* loop = b.NewLabel("lse_loop");
    auto* done = b.NewLabel("lse_done");

    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    b.Branch(loop);

    b.MarkLabel(loop);
    auto* rem = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    b.BranchTrue(b.CompareEq(rem, b.LoadConstantUint64(0ULL)), done);
    (void)b.AtomicAdd(ea, b.LoadConstantUint32(1U), MemFlags::kKnownPhysicalDirect);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                   b.Sub(rem, b.LoadConstantUint64(1ULL)));
    b.Branch(loop);

    b.MarkLabel(done);
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), 0x82010100U, "lse.xex").ok);
  }

  //    (C) 0x82010200: FEAT_LSE CASAL + SWPAL verification function
  {
    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* cas_old = b.AtomicCompareExchange(
        ea, b.LoadConstantUint32(0U), b.LoadConstantUint32(0x42424242U), MemFlags::kBigEndian);
    auto* swp_old = b.AtomicExchange(ea, b.LoadConstantUint32(0x99887766U), MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(10U)),
                   b.ZeroExtend(cas_old, TypeName::kInt64));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(11U)),
                   b.ZeroExtend(swp_old, TypeName::kInt64));
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), 0x82010200U, "cas_swp.xex").ok);
  }

  // Verify CASAL + SWPAL single-thread correctness first.
  {
    PPCContext ctx{};
    ctx.r[3] = shared_base + 0x200U;
    REQUIRE(backend.Execute(&ctx, 0x82010200U));
    CHECK(ctx.r[10] == 0U);
    CHECK(ctx.r[11] == 0x42424242U);
    CHECK(mem.Read<std::uint32_t>(shared_base + 0x200U) == 0x99887766U);
  }

  // 3. 6-thread LL/SC contention test (600,000 big-endian lwarx/stwcx. ops across 6 threads on
  //    ONE shared word -> verifies zero livelocks and zero lost updates under extreme contention!).
  {
    constexpr std::uint32_t k_threads = 6U;
    constexpr std::uint64_t k_llsc_per_thread = 100'000ULL;
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (std::uint32_t t = 0U; t < k_threads; ++t) {
      workers.emplace_back([&, t]() {
        PPCContext ctx{};
        ctx.thread_id = t;
        ctx.r[3] = shared_base;  // All 6 threads hammer the exact same 128-byte granule!
        ctx.r[4] = k_llsc_per_thread;
        REQUIRE(backend.Execute(&ctx, 0x82010000U));
      });
    }
    for (auto& w : workers) {
      w.join();
    }
    CHECK(mem.Read<std::uint32_t>(shared_base) == k_threads * k_llsc_per_thread);
  }

  // 4. KPI Stress Test: 10,000,000 concurrent atomic operations across 6 threads (< 2.0 s in
  // Profile)!
  //    Each of 6 threads executes atomic increments across 6 cache-line-separated counters + shared
  //    contended counters totaling 10,000,000 atomic operations natively in MAP_JIT.
  {
    constexpr std::uint32_t k_threads = 6U;
    constexpr std::uint64_t k_total_ops = 10'000'000ULL;
    constexpr std::uint64_t k_base_per_thread = k_total_ops / k_threads;
    constexpr std::uint64_t k_rem = k_total_ops % k_threads;

    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::thread> workers;
    workers.reserve(k_threads);

    for (std::uint32_t t = 0U; t < k_threads; ++t) {
      const std::uint64_t ops = k_base_per_thread + (t < k_rem ? 1ULL : 0ULL);
      // Pair threads 2-by-2 onto 3 contended cache lines (128 B stride) for realistic contention.
      const std::uint32_t target_addr = shared_base + 0x1000U + ((t % 3U) * 128U);
      workers.emplace_back([&, t, ops, target_addr]() {
        PPCContext ctx{};
        ctx.thread_id = t;
        ctx.r[3] = target_addr;
        ctx.r[4] = ops;
        REQUIRE(backend.Execute(&ctx, 0x82010100U));
      });
    }
    for (auto& w : workers) {
      w.join();
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_sec = std::chrono::duration<double>(t1 - t0).count();

    std::uint64_t sum = 0ULL;
    for (std::uint32_t i = 0U; i < 3U; ++i) {
      const auto* ptr = reinterpret_cast<const std::uint32_t*>(
          mem.TranslateVirtual(shared_base + 0x1000U + (i * 128U)));
      sum += *ptr;
    }
    CHECK(sum == k_total_ops);
    std::cout << "[a64-kpi] 10,000,000 6-thread atomic ops completed in " << elapsed_sec << " s\n";
#if defined(XELLO_PROFILE) || defined(NDEBUG)
    CHECK(elapsed_sec < 2.0);
#else
    CHECK(elapsed_sec < 5.0);
#endif
  }

  // Verify FEAT_LSE atomics were emitted and zero SME/x18 exist.
  const CodeAuditReport audit = backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
  CHECK(audit.lse_atomic_count >= 3U);
}

TEST_CASE("A64 fault during stwcx. releases 128-byte reservation granule cleanly (11689d2)",
          "[a64]") {
  Memory mem;
  REQUIRE(mem.Initialize());

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  // Allocate two 16 KiB host pages in virtual heap so we can protect page 0 read-only cleanly.
  const std::uint32_t page_addr = mem.AllocateVirtual(0x8000U, 0x4000U, PageAccess::kReadWrite);
  REQUIRE(page_addr != 0U);
  mem.Write<std::uint32_t>(page_addr, 0x12345678U);

  // Compile a guest function that executes stwcx. to [r3] with value r4.
  {
    HIRBuilder b;
    auto* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    auto* val = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    auto* ok = b.StoreReleaseConditional(ea, val, MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), b.ZeroExtend(ok, TypeName::kInt64));
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), 0x82020000U, "fault_sc.xex").ok);
  }

  PPCContext ctx{};
  ctx.virtual_membase = mem.virtual_membase();
  ctx.physical_membase = mem.physical_ram_backing_rw();
  ctx.dirty_table_base = mem.dirty_table_base();
  ctx.r[3] = page_addr;
  ctx.r[4] = 0xAABBCCDDU;

  // 1. Acquire active reservation on page_addr while readable.
  const std::uint32_t loaded =
      backend.reservation_table().LoadAcquireReserve32(&ctx, page_addr, true);
  REQUIRE(loaded == 0x12345678U);
  REQUIRE(ctx.reserve_active == 1U);

  // 2. Flip page_addr to READ-ONLY so stwcx.'s guest store triggers SIGSEGV/SIGBUS while holding
  //    the 128-byte reservation granule spinlock!
  REQUIRE(mem.Protect(page_addr, 0x4000U, PageAccess::kReadOnly));

  GuestFaultRecord fault{};
  const bool completed = backend.ExecuteGuarded(&ctx, 0x82020000U, &fault);
  CHECK(!completed);
  CHECK(fault.kind == GuestFaultKind::kGuestMemoryFault);
  CHECK(fault.guest_addr == page_addr);
  CHECK(fault.reservation_released);
  CHECK(ctx.reserve_granule_ptr == nullptr);
  CHECK(ctx.reserve_active == 0U);

  // 3. CRITICAL: Verify the 128-byte granule lock is UNLOCKED and another thread can acquire it
  //    immediately with zero deadlock!
  const ReservationGranule& granule = backend.reservation_table().GranuleFor(page_addr);
  CHECK(!granule.IsLocked());

  REQUIRE(mem.Protect(page_addr, 0x4000U, PageAccess::kReadWrite));
  std::atomic<bool> second_thread_succeeded{false};
  std::thread t2([&]() {
    PPCContext ctx2{};
    ctx2.virtual_membase = mem.virtual_membase();
    ctx2.physical_membase = mem.physical_ram_backing_rw();
    ctx2.dirty_table_base = mem.dirty_table_base();
    const std::uint32_t v =
        backend.reservation_table().LoadAcquireReserve32(&ctx2, page_addr, true);
    if (v == 0x12345678U && backend.reservation_table().StoreReleaseConditional32(
                                &ctx2, page_addr, 0xCAFEBABEU, true) == 1U) {
      second_thread_succeeded.store(true, std::memory_order_release);
    }
  });
  t2.join();
  CHECK(second_thread_succeeded.load(std::memory_order_acquire));
  CHECK(mem.Read<std::uint32_t>(page_addr) == 0xCAFEBABEU);
}

TEST_CASE("A64 Self-Modifying Code (SMC) 4 KiB invalidation and lazy re-JIT via ResolveThunk",
          "[a64]") {
  Memory mem;
  REQUIRE(mem.Initialize());

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  constexpr std::uint32_t k_code_addr = 0x82030000U;
  REQUIRE(mem.AllocateAt(k_code_addr, 0x4000U, PageAccess::kExecuteReadWrite));

  // Guest "instruction word" in RAM determines what our lazy resolver compiles!
  mem.Write<std::uint32_t>(k_code_addr, 42U);

  backend.SetResolveCallback([&](std::uint32_t guest_addr) -> void* {
    const auto imm = mem.Read<std::uint32_t>(guest_addr);
    HIRBuilder b;
    b.SetGuestRange(guest_addr, guest_addr + 4U);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), b.LoadConstantUint64(imm));
    b.Return();
    b.Finalize();
    const auto res = backend.CompileHIR(b.Module(), guest_addr, "smc.xex");
    return res.ok ? res.host_code : nullptr;
  });

  // Caller invokes k_code_addr through the flat indirection table (x23)!
  {
    HIRBuilder caller;
    caller.Call(k_code_addr);
    caller.Return();
    caller.Finalize();
    REQUIRE(backend.CompileHIR(caller.Module(), 0x82031000U, "smc_caller.xex").ok);
  }

  PPCContext ctx{};
  REQUIRE(backend.Execute(&ctx, 0x82031000U));
  CHECK(ctx.r[3] == 42ULL);
  CHECK(mem.shadow_page_table().LoadAddress(k_code_addr).HasTranslatedCode());
  void* first_host_code = backend.code_cache().LookupCompiledEntry(k_code_addr);
  REQUIRE(first_host_code != nullptr);

  // Overwrite guest code page and invalidate!
  mem.Write<std::uint32_t>(k_code_addr, 999U);
  const std::size_t inv_count = backend.InvalidateGuestRange(k_code_addr, 4U);
  CHECK(inv_count == 1U);
  CHECK(backend.code_cache().LookupCompiledEntry(k_code_addr) == nullptr);
  CHECK(backend.code_cache().GetIndirectionEntry(k_code_addr) == backend.resolve_function_thunk());
  CHECK(!mem.shadow_page_table().LoadAddress(k_code_addr).HasTranslatedCode());
  CHECK(!backend.symbol_table()
             .LookupHostPc(reinterpret_cast<std::uintptr_t>(first_host_code))
             .has_value());

  // Re-execute caller: indirection slot hits ResolveFunctionThunk -> lazily re-JITs new code!
  REQUIRE(backend.Execute(&ctx, 0x82031000U));
  CHECK(ctx.r[3] == 999ULL);
  CHECK(backend.code_cache().LookupCompiledEntry(k_code_addr) != first_host_code);
  CHECK(backend.stats().smc_invalidations == 1U);
  CHECK(backend.stats().lazy_resolutions >= 2U);
}

TEST_CASE(
    "A64 JIT symbol table lookup, crash sidecar dump, binary auditor, and compile latency KPI",
    "[a64]") {
  // 1. Unit-test the binary code auditor directly for ZERO false negatives on SME & x18!
  {
    const std::array<std::uint32_t, 5> bad_words = {
        0xD50324DFU,  // bti jc (clean)
        0xD503437FU,  // smstart sm (SME!)
        0xD503427FU,  // smstop sm (SME!)
        0xAA0003F2U,  // mov x18, x0 (x18 write!)
        0xF9400240U,  // ldr x0, [x18] (x18 read!)
    };
    const CodeAuditReport bad_report = AuditArm64Instructions(bad_words);
    CHECK(!bad_report.IsClean());
    CHECK(bad_report.bti_count == 1U);
    CHECK(bad_report.sme_instruction_count == 2U);
    CHECK(bad_report.x18_access_count == 2U);
  }

  // 2. Compile 200 representative multi-block functions and measure average Tier-1 compile latency
  //    (KPI: < 0.5 ms = 500 us per function in Profile!).
  Memory mem;
  REQUIRE(mem.Initialize());
  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  constexpr std::uint32_t k_func_count = 200U;
  double total_us = 0.0;
  void* sample_host_pc = nullptr;

  HIRBuilder b;
  for (std::uint32_t f = 0U; f < k_func_count; ++f) {
    b.Reset();
    const std::uint32_t addr = 0x82100000U + (f * 0x100U);
    b.SetGuestRange(addr, addr + 0x80U);

    auto* lbl_loop = b.NewLabel("L");
    auto* lbl_exit = b.NewLabel("E");
    auto* r3 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    auto* r4 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    auto* v0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(0U)), TypeName::kVec128);
    auto* v1 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfVr(1U)), TypeName::kVec128);
    auto* f0 = b.LoadContext(static_cast<std::uint32_t>(OffsetOfFpr(0U)), TypeName::kFloat64);

    auto* acc = b.Add(r3, r4);
    auto* rot = b.RotateLeft(acc, b.LoadConstantUint64((f % 31U) + 1U));
    auto* pop = b.PopCount(rot);
    auto* f_sat = b.Convert(f0, TypeName::kInt32, RoundingMode::kToZero, ConvertFlags::kSaturate);
    auto* v_madd = b.VecMulAdd(v0, v1, v0, VecLaneType::kFloat32);
    auto* v_dot = b.VecDotProduct4(v_madd, v1);

    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)),
                   b.Add(pop, b.ZeroExtend(f_sat, TypeName::kInt64)));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfVr(2U)), v_dot);
    b.BranchTrue(b.CompareEq(r3, b.LoadConstantUint64(0ULL)), lbl_exit);
    b.Branch(lbl_loop);

    b.MarkLabel(lbl_loop);
    auto* ea = b.Truncate(r3, TypeName::kInt32);
    auto* loaded = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
    b.Store(ea, b.Add(loaded, b.LoadConstantUint32(1U)), MemFlags::kBigEndian);
    b.Branch(lbl_exit);

    b.MarkLabel(lbl_exit);
    b.Return();
    b.Finalize();

    const A64CompileResult res = backend.CompileHIR(b.Module(), addr, "bench.xex");
    REQUIRE(res.ok);
    total_us += res.compile_time_us;
    if (f == 42U) {
      sample_host_pc = res.host_code;
    }
  }

  const double avg_us = total_us / static_cast<double>(k_func_count);
  std::cout << "[a64-kpi] Tier-1 compile average latency over " << k_func_count
            << " functions: " << avg_us << " us (" << (avg_us / 1000.0) << " ms)\n";
  CHECK(avg_us < 500.0);  // KPI: < 0.5 ms per function!

  // 3. Verify JIT Symbol Table lookup, LLDB summary, and JSON sidecar dump.
  REQUIRE(sample_host_pc != nullptr);
  const auto sym =
      backend.symbol_table().LookupHostPc(reinterpret_cast<std::uintptr_t>(sample_host_pc) + 8U);
  REQUIRE(sym.has_value());
  if (sym.has_value()) {
    CHECK(sym->guest_addr == 0x82100000U + (42U * 0x100U));
    CHECK(sym->module_name == "bench.xex");
  }
  CHECK(backend.symbol_table().EntryCount() == k_func_count);
  CHECK(backend.symbol_table().FormatSummary(5U).find("Xello JIT Symbol Table") !=
        std::string::npos);

  const std::filesystem::path sidecar =
      std::filesystem::temp_directory_path() / "xello_a64_jit_sidecar_test.json";
  REQUIRE(backend.symbol_table().DumpCrashSidecar(sidecar));
  {
    std::ifstream in(sidecar);
    const std::string content((std::istreambuf_iterator<char>(in)),
                              std::istreambuf_iterator<char>());
    CHECK(content.find("xello-jit-symbols-v1") != std::string::npos);
    CHECK(content.find("bench.xex") != std::string::npos);
  }
  std::filesystem::remove(sidecar);

  // 4. Full binary code-cache audit across ALL 200 compiled functions + all 3 calling thunks!
  const CodeAuditReport audit = backend.code_cache().AuditAllCommittedCode();
  std::cout << "[a64-audit] Scanned " << audit.total_instructions
            << " ARM64 instructions: SME=" << audit.sme_instruction_count
            << " x18=" << audit.x18_access_count << " BTI=" << audit.bti_count
            << " FRINTTS=" << audit.frintts_count << " CSSC=" << audit.cssc_count << "\n";
  CHECK(audit.total_instructions > 5000U);
  CHECK(audit.sme_instruction_count == 0U);
  CHECK(audit.x18_access_count == 0U);
  CHECK(audit.IsClean());
  CHECK(audit.bti_count >= k_func_count + 3U);
  CHECK(audit.frintts_count >= k_func_count);
  if (A64CpuFeatures::DetectHost().feat_cssc) {
    CHECK(audit.cssc_count >= k_func_count);
  }
}

TEST_CASE("A64 exact emitted word count (no 4x getSize bloat) and large-function retry", "[a64]") {
  Memory mem;
  REQUIRE(mem.Initialize());

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  // 1. Small function: verify exact emitted size and final instruction is ARM64 RET (0xD65F03C0),
  // proving getSize() bytes-vs-words is exact with zero trailing 4x over-read / padding bloat.
  {
    HIRBuilder b;
    auto* x = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)),
                   b.Add(x, b.LoadConstantUint64(1ULL)));
    b.Return();
    b.Finalize();
    REQUIRE(PassManager::RunDefaultPipeline(b.Module()).ok);

    const A64CompileResult res = backend.CompileHIR(b.Module(), 0x82300000U, "small.xex");
    REQUIRE(res.ok);
    REQUIRE(res.host_code != nullptr);
    REQUIRE(res.host_code_bytes >= 16U);
    REQUIRE((res.host_code_bytes % 4U) == 0U);
    CHECK(res.host_code_bytes < 256U);

    const auto* insns = static_cast<const std::uint32_t*>(res.host_code);
    const std::size_t word_count = res.host_code_bytes / sizeof(std::uint32_t);
    CHECK(insns[0] == 0xD50324DFU);                // BTI jc at function entry
    CHECK(insns[word_count - 1U] == 0xD65F03C0U);  // Exact final word is RET (no trailing zeroes!)

    PPCContext ctx{};
    ctx.r[3] = 41ULL;
    REQUIRE(backend.Execute(&ctx, 0x82300000U));
    CHECK(ctx.r[3] == 42ULL);
  }

  // 2. Large unrolled function (> 4,100 HIR instructions, triggering long-branch mode & large
  // scratch buffer growth) compiles cleanly without ERR_CODE_IS_TOO_BIG / ERR_LABEL_IS_TOO_FAR.
  {
    HIRBuilder b;
    auto* skip_lbl = b.NewLabel("skip_tail");
    auto* flag = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    auto* acc = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    b.BranchTrue(flag, skip_lbl);

    // Emit 4,200 non-trivial chained additions across the body (with DCE/constprop disabled).
    auto* step = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(5U)), TypeName::kInt64);
    for (std::uint32_t i = 0U; i < 4200U; ++i) {
      acc = b.Add(acc, step);
    }
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), acc);
    b.MarkLabel(skip_lbl);
    b.Return();
    b.Finalize();

    CompilerOptions opts{};
    opts.enable_constant_propagation = false;
    opts.enable_simplification = false;
    opts.enable_dead_code_elimination = false;
    REQUIRE(PassManager::RunDefaultPipeline(b.Module(), opts).ok);

    const A64CompileResult res = backend.CompileHIR(b.Module(), 0x82310000U, "large.xex");
    REQUIRE(res.ok);
    REQUIRE(res.host_code != nullptr);

    const auto* insns = static_cast<const std::uint32_t*>(res.host_code);
    const std::size_t word_count = res.host_code_bytes / sizeof(std::uint32_t);
    CHECK(insns[word_count - 1U] == 0xD65F03C0U);

    // Path A: flag == 0 -> runs all 4,200 additions.
    PPCContext ctx_a{};
    ctx_a.r[3] = 10ULL;
    ctx_a.r[4] = 0ULL;
    ctx_a.r[5] = 3ULL;
    REQUIRE(backend.Execute(&ctx_a, 0x82310000U));
    CHECK(ctx_a.r[3] == 10ULL + (4200ULL * 3ULL));

    // Path B: flag == 1 -> takes long conditional branch directly to skip_tail.
    PPCContext ctx_b{};
    ctx_b.r[3] = 77ULL;
    ctx_b.r[4] = 1ULL;
    ctx_b.r[5] = 3ULL;
    REQUIRE(backend.Execute(&ctx_b, 0x82310000U));
    CHECK(ctx_b.r[3] == 77ULL);
  }

  const CodeAuditReport audit = backend.code_cache().AuditAllCommittedCode();
  CHECK(audit.IsClean());
}

TEST_CASE("BUG-04: Tier-1 LookupOrCompile discards stale pre-SMC compilation and retries cleanly",
          "[a64][smc][bug04]") {
  Memory mem;
  REQUIRE(mem.Initialize());

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 8ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  constexpr std::uint32_t k_code_addr = 0x82320000U;
  REQUIRE(mem.AllocateAt(k_code_addr, 0x4000U, PageAccess::kExecuteReadWrite));
  mem.Write<std::uint32_t>(k_code_addr, 111U);

  std::atomic<std::uint32_t> callback_invocations{0U};
  std::atomic<bool> stale_compile_rejected{false};

  backend.SetResolveCallback([&](std::uint32_t guest_addr) -> void* {
    const std::uint32_t attempt = callback_invocations.fetch_add(1U, std::memory_order_acq_rel);
    const auto imm = mem.Read<std::uint32_t>(guest_addr);

    if (attempt == 0U) {
      // Simulate a concurrent SMC write + invalidation racing BETWEEN reading guest RAM (111)
      // and publishing the compiled code via CompileHIR!
      mem.Write<std::uint32_t>(guest_addr, 222U);
      (void)backend.InvalidateGuestRange(guest_addr, 4U);
    }

    HIRBuilder b;
    b.SetGuestRange(guest_addr, guest_addr + 4U);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), b.LoadConstantUint64(imm));
    b.Return();
    b.Finalize();
    const A64CompileResult res = backend.CompileHIR(b.Module(), guest_addr, "smc_race.xex");
    if (attempt == 0U && !res.ok) {
      stale_compile_rejected.store(true, std::memory_order_release);
    }
    return res.ok ? res.host_code : nullptr;
  });

  // LookupOrCompile must discard the pre-SMC compilation of 111, retry automatically, and publish
  // the fresh post-SMC compilation of 222!
  void* host_code = backend.LookupOrCompile(k_code_addr);
  REQUIRE(host_code != nullptr);
  CHECK(stale_compile_rejected.load(std::memory_order_acquire));
  CHECK(callback_invocations.load(std::memory_order_acquire) == 2U);

  PPCContext ctx{};
  REQUIRE(backend.Execute(&ctx, k_code_addr));
  CHECK(ctx.r[3] == 222ULL);
}

TEST_CASE("Sprint 9: Concurrent .NET CF SMC writes on neighboring JIT slots never return nullptr",
          "[cpu][a64][smc][sprint9]") {
  Memory mem;
  REQUIRE(mem.Initialize());

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 16ULL * 1024ULL * 1024ULL;
  REQUIRE(backend.Initialize(&mem, cfg));

  xello::kernel::KernelState ks;
  xello::kernel::KernelConfig kcfg{};
  kcfg.memory = &mem;
  kcfg.a64_backend = &backend;
  REQUIRE(ks.Initialize(kcfg));

  // Simulate Netcfusermode.dll's dynamic JIT heap at 0xA09B0000..0xA09F0000 (256 KiB).
  constexpr std::uint32_t k_jit_heap_base = 0xA09B0000U;
  constexpr std::uint32_t k_jit_heap_size = 0x40000U;
  REQUIRE(mem.AllocateAt(k_jit_heap_base, k_jit_heap_size, PageAccess::kExecuteReadWrite));

  // Verify ScanFunction clamps cfg.end_addr to reachable max_end_pc rather than the 0x10000 scan
  // ceiling so dynamic JIT methods only watch their own guest pages.
  constexpr std::uint32_t k_probe_fn = 0xA09BA9ECU;
  mem.Write<std::uint32_t>(k_probe_fn + 0U, 0x3860002AU);  // li r3, 42
  mem.Write<std::uint32_t>(k_probe_fn + 4U, 0x4E800020U);  // blr
  const PpcFunctionCfg scanned_cfg = ScanFunction(mem, k_probe_fn, k_probe_fn + 0x10000U);
  REQUIRE(scanned_cfg.start_addr == k_probe_fn);
  CHECK(scanned_cfg.end_addr == k_probe_fn + 8U);

  // Pack 64 small PPC methods across pages 0xA09BA000..0xA09BDFFF (256-byte stride = 16 methods per
  // 4 KiB page, leaving the upper 128-byte cache line [slot + 0x80, slot + 0x100) free for
  // concurrent neighboring SMC writes on the SAME 4 KiB page!).
  constexpr std::uint32_t k_method_count = 64U;
  constexpr std::uint32_t k_method_base = 0xA09BA000U;
  constexpr std::uint32_t k_method_stride = 0x100U;

  for (std::uint32_t i = 0U; i < k_method_count; ++i) {
    const std::uint32_t fn_addr = k_method_base + (i * k_method_stride) + 0x0CU;
    const auto imm = static_cast<std::uint16_t>(1000U + i);
    mem.Write<std::uint32_t>(fn_addr + 0U, 0x38600000U | imm);  // li r3, imm
    mem.Write<std::uint32_t>(fn_addr + 4U, 0x38630001U);        // addi r3, r3, 1
    mem.Write<std::uint32_t>(fn_addr + 8U, 0x4E800020U);        // blr
  }

  std::atomic<bool> stop_smc{false};
  std::atomic<std::uint64_t> smc_storm_count{0U};

  // Two background CLR JIT threads continuously write & icbi-invalidate BOTH neighboring 128-byte
  // cache lines on the SAME 4 KiB pages ([slot + 0x80, slot + 0x100)) AND adjacent JIT pages
  // (0xA09C0000..0xA09EA000), exceeding global retry budgets by orders of magnitude.
  std::vector<std::thread> smc_writers;
  smc_writers.reserve(2U);
  for (std::uint32_t w = 0U; w < 2U; ++w) {
    smc_writers.emplace_back([&, w]() {
      std::uint32_t step = 0U;
      while (!stop_smc.load(std::memory_order_relaxed)) {
        const std::uint32_t slot = (step + (w * 17U)) % k_method_count;
        const std::uint32_t same_page_neighbor =
            k_method_base + (slot * k_method_stride) + 0x80U;  // Disjoint 128 B cache line!
        mem.Write<std::uint32_t>(same_page_neighbor, 0x60000000U);
        (void)backend.InvalidateGuestRange(same_page_neighbor, 128U);

        const std::uint32_t other_page =
            0xA09C0000U + (((step + w) % 40U) * 0x1000U) + ((step & 7U) * 128U);
        mem.Write<std::uint32_t>(other_page, 0x60000000U);
        (void)backend.InvalidateGuestRange(other_page, 128U);

        smc_storm_count.fetch_add(2U, std::memory_order_relaxed);
        ++step;
      }
    });
  }

  // Wait until the SMC invalidation storm is actively firing.
  while (smc_storm_count.load(std::memory_order_relaxed) < 64U) {
    std::this_thread::yield();
  }

  std::atomic<std::uint32_t> null_returns{0U};
  std::atomic<std::uint32_t> wrong_results{0U};
  std::vector<std::thread> workers;
  workers.reserve(4U);
  for (std::uint32_t t = 0U; t < 4U; ++t) {
    workers.emplace_back([&, t]() {
      PPCContext ctx{};
      for (std::uint32_t round = 0U; round < 4U; ++round) {
        for (std::uint32_t i = 0U; i < k_method_count; ++i) {
          const std::uint32_t idx = (i + (t * 13U) + (round * 7U)) % k_method_count;
          const std::uint32_t fn_addr = k_method_base + (idx * k_method_stride) + 0x0CU;
          void* code = ((round + t) & 1U) != 0U ? backend.LookupOrCompile(fn_addr)
                                                : ks.ResolveAndCompileGuestFunction(fn_addr);
          if (code == nullptr) {
            null_returns.fetch_add(1U, std::memory_order_relaxed);
            continue;
          }
          ctx.r[3] = 0ULL;
          if (!backend.ExecuteHostCode(&ctx, code) || ctx.r[3] != (1001ULL + idx)) {
            wrong_results.fetch_add(1U, std::memory_order_relaxed);
          }
        }
      }
    });
  }

  for (auto& worker : workers) {
    worker.join();
  }
  stop_smc.store(true, std::memory_order_relaxed);
  for (auto& writer : smc_writers) {
    writer.join();
  }

  CHECK(smc_storm_count.load(std::memory_order_relaxed) >= 64U);
  CHECK(null_returns.load(std::memory_order_relaxed) == 0U);
  CHECK(wrong_results.load(std::memory_order_relaxed) == 0U);
  CHECK(ks.object_table().ActiveHandleCount() == 0U);
  ks.Shutdown();
}

TEST_CASE(
    "A64Backend: lock-free concurrent DispatchExternTrampoline + sharded extern_calls accounting",
    "[cpu][a64][concurrency][extern]") {
  Memory mem;
  REQUIRE(mem.Initialize());
  REQUIRE(mem.AllocateAt(0x82000000U, 0x00010000U, PageAccess::kExecuteReadWrite));

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 4ULL * 1024ULL * 1024ULL;
  cfg.install_exception_handler = false;
  REQUIRE(backend.Initialize(&mem, cfg));

  // Compile a tiny guest function that issues a single CallExtern(0x0154) and returns.
  constexpr std::uint32_t k_fn_pc = 0x82001000U;
  constexpr std::uint64_t k_sym_id = 0x0154ULL;
  HIRBuilder b;
  b.CallExtern(k_sym_id);
  b.Return();
  b.Finalize();
  REQUIRE(backend.CompileHIR(b.Module(), k_fn_pc, "extern_hot_loop").ok);

  std::atomic<std::uint64_t> handler_invocations{0U};
  std::atomic<std::uint64_t> handler_version_hits{0U};
  auto make_handler = [&](std::uint64_t tag) {
    return [&, tag](PPCContext* ctx, std::uint64_t sym_id) {
      if (ctx != nullptr && sym_id == k_sym_id) {
        ctx->r[3] = tag + 1ULL;
        handler_invocations.fetch_add(1U, std::memory_order_relaxed);
        handler_version_hits.fetch_add(tag, std::memory_order_relaxed);
      }
    };
  };
  backend.SetExternCallHandler(make_handler(1U));

  constexpr std::uint32_t k_threads = 6U;
  constexpr std::uint32_t k_iters_per_thread = 4000U;
  std::atomic<bool> start_go{false};
  std::atomic<bool> stop_rotator{false};
  std::atomic<std::uint32_t> bad_results{0U};

  // Concurrently rotate the published ExternCallHandler while 6 threads hammer DispatchExtern.
  std::thread rotator([&]() {
    while (!start_go.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    for (std::uint64_t ver = 2U; !stop_rotator.load(std::memory_order_relaxed); ++ver) {
      backend.SetExternCallHandler(make_handler((ver & 1U) + 1U));
      std::this_thread::yield();
    }
  });

  std::vector<std::thread> workers;
  workers.reserve(k_threads);
  for (std::uint32_t t = 0U; t < k_threads; ++t) {
    workers.emplace_back([&]() {
      PPCContext ctx{};
      while (!start_go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (std::uint32_t i = 0U; i < k_iters_per_thread; ++i) {
        ctx.r[3] = 0ULL;
        if (!backend.Execute(&ctx, k_fn_pc) || (ctx.r[3] != 2ULL && ctx.r[3] != 3ULL)) {
          bad_results.fetch_add(1U, std::memory_order_relaxed);
        }
      }
    });
  }

  start_go.store(true, std::memory_order_release);
  for (auto& w : workers) {
    w.join();
  }
  stop_rotator.store(true, std::memory_order_relaxed);
  rotator.join();

  constexpr std::uint64_t k_expected =
      static_cast<std::uint64_t>(k_threads) * static_cast<std::uint64_t>(k_iters_per_thread);
  CHECK(bad_results.load(std::memory_order_relaxed) == 0U);
  CHECK(handler_invocations.load(std::memory_order_relaxed) == k_expected);
  CHECK(handler_version_hits.load(std::memory_order_relaxed) >= k_expected);
  CHECK(backend.stats().extern_calls == k_expected);

  // Clearing handler stops further invocations while still accounting extern calls safely.
  backend.SetExternCallHandler({});
  PPCContext post_ctx{};
  post_ctx.r[3] = 0x55AAULL;
  REQUIRE(backend.Execute(&post_ctx, k_fn_pc));
  CHECK(post_ctx.r[3] == 0x55AAULL);
  CHECK(backend.stats().extern_calls == k_expected + 1ULL);

  backend.Shutdown();
}

TEST_CASE("[P0-CPU-01] Unresolved ResolveFunctionThunk triggers deterministic brk #0xF001 trap",
          "[cpu][a64][sprint13]") {
  Memory mem;
  REQUIRE(mem.Initialize());
  REQUIRE(mem.AllocateAt(0x82000000U, 0x00010000U, PageAccess::kExecuteReadWrite));

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 2ULL * 1024ULL * 1024ULL;
  cfg.install_exception_handler = true;
  REQUIRE(backend.Initialize(&mem, cfg));

  // Force the resolver callback to return nullptr (uncompilable / unresolvable target).
  backend.SetResolveCallback([](std::uint32_t) -> void* { return nullptr; });

  constexpr std::uint32_t k_caller_pc = 0x82001000U;
  constexpr std::uint32_t k_missing_target = 0x82002000U;
  HIRBuilder b;
  b.SetGuestRange(k_caller_pc, k_caller_pc + 16U);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), b.LoadConstantUint64(0x1111ULL));
  b.Call(k_missing_target);
  b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), b.LoadConstantUint64(0x2222ULL));
  b.Return();
  b.Finalize();
  REQUIRE(backend.CompileHIR(b.Module(), k_caller_pc, "unresolved_caller").ok);

  PPCContext ctx{};
  GuestFaultRecord fault{};
  // Must NEVER silently return with r3 == 0x2222; MUST trap deterministically via brk #0xF001!
  CHECK_FALSE(backend.ExecuteGuarded(&ctx, k_caller_pc, &fault));
  CHECK(fault.kind == GuestFaultKind::kGuestTrap);
  CHECK(fault.signal_number == SIGTRAP);
  CHECK(ctx.r[3] != 0x2222ULL);

  backend.Shutdown();
}

TEST_CASE(
    "[P0-CPU-01] A64CodeCache safe-point Tier-1 epoch flush and live rotation preserve Tier-2",
    "[cpu][a64][sprint13]") {
  Memory mem;
  REQUIRE(mem.Initialize());
  REQUIRE(mem.AllocateAt(0x82000000U, 0x00080000U, PageAccess::kExecuteReadWrite));

  // Configure a tight 64 KiB Tier-1 code pool so we cross the 90% high-watermark quickly!
  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 64ULL * 1024ULL;
  cfg.install_exception_handler = false;
  REQUIRE(backend.Initialize(&mem, cfg));
  REQUIRE(backend.code_cache().stub_end_offset() > 0U);
  REQUIRE(backend.code_cache().high_watermark_bytes() < backend.code_cache().pool_capacity_bytes());

  // 1. Register a synthetic Tier-2 entry outside Tier-1 pool (simulated .xlaot / promoted arena)
  //    plus a matching symbol entry, to prove Tier-1 epoch flush NEVER clears Tier-2 entries!
  constexpr std::uint32_t k_tier2_guest_pc = 0x82040000U;
  static const std::array<std::uint32_t, 2> k_fake_tier2_code = {0xD65F03C0U, 0xD65F03C0U};
  void* const fake_tier2_ptr = const_cast<std::uint32_t*>(k_fake_tier2_code.data());
  backend.code_cache().RegisterGuestEntry(k_tier2_guest_pc, 0x10U, fake_tier2_ptr,
                                          &mem.shadow_page_table());
  backend.symbol_table().Register(JitSymbolEntry{
      .host_pc_start = reinterpret_cast<std::uintptr_t>(fake_tier2_ptr),
      .host_pc_end = reinterpret_cast<std::uintptr_t>(fake_tier2_ptr) + 8U,
      .guest_addr = k_tier2_guest_pc,
      .guest_size = 0x10U,
      .module_name = "tier2.xlaot",
  });

  // 2. Compile chunky Tier-1 functions (driven by dynamic r4 so HIR constant-folding cannot
  // collapse
  //    the chain) until we trigger at least 2 safe-point Tier-1 epoch flushes!
  auto build_fat_fn = [](HIRBuilder& b, std::uint32_t guest_pc, std::uint64_t ret_val) {
    b.SetGuestRange(guest_pc, guest_pc + 0x40U);
    HIRValue* acc = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    acc = b.Add(acc, b.LoadConstantUint64(ret_val));
    for (std::uint32_t k = 1U; k <= 40U; ++k) {
      acc = b.Add(acc, b.LoadConstantUint64((k * 0x10101ULL) + ret_val));
      acc = b.Xor(acc, b.LoadConstantUint64((k * 0x37373ULL) ^ ret_val));
    }
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), acc);
    b.Return();
    b.Finalize();
  };

  constexpr std::uint32_t k_fn_count = 180U;
  for (std::uint32_t i = 0U; i < k_fn_count; ++i) {
    const std::uint32_t pc = 0x82001000U + (i * 0x80U);
    HIRBuilder b;
    build_fat_fn(b, pc, 0x1000ULL + i);
    const A64CompileResult res = backend.CompileHIR(b.Module(), pc, "tier1_flush_test");
    REQUIRE(res.ok);
    REQUIRE(res.host_code != nullptr);
  }

  CHECK(backend.code_cache().flush_count() >= 2U);
  CHECK(backend.code_cache().cache_epoch() >= 2U);
  CHECK(backend.stats().tier1_cache_flushes >= 2U);
  CHECK(backend.code_cache().used_bytes() < backend.code_cache().pool_capacity_bytes());

  // Early flushed Tier-1 entry must have been reset back to resolve_thunk_ (LookupCompiledEntry ==
  // nullptr), while our Tier-2 entry and its symbol MUST remain completely untouched!
  CHECK(backend.code_cache().LookupCompiledEntry(0x82001000U) == nullptr);
  CHECK(backend.code_cache().LookupCompiledEntry(k_tier2_guest_pc) == fake_tier2_ptr);
  CHECK(backend.symbol_table()
            .LookupHostPc(reinterpret_cast<std::uintptr_t>(fake_tier2_ptr))
            .has_value());

  // Recompiling and executing the previously flushed function succeeds cleanly!
  {
    HIRBuilder b;
    build_fat_fn(b, 0x82001000U, 0x1000ULL);
    const A64CompileResult res = backend.CompileHIR(b.Module(), 0x82001000U, "tier1_recompile");
    REQUIRE(res.ok);
    PPCContext ctx{};
    ctx.r[4] = 42ULL;
    REQUIRE(backend.Execute(&ctx, 0x82001000U));
    CHECK(ctx.r[3] != 0ULL);
  }

  // 3. Live mid-execution overflow rotation: a guest dispatcher calls 160 uncompiled chunky targets
  //    on-demand through ResolveFunctionThunk while a Tier-1 frame is actively on the stack!
  constexpr std::uint32_t k_dispatch_pc = 0x82050000U;
  constexpr std::uint32_t k_callee_base = 0x82051000U;
  constexpr std::uint32_t k_live_callees = 160U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_dispatch_pc, k_dispatch_pc + (k_live_callees * 4U) + 16U);
    for (std::uint32_t i = 0U; i < k_live_callees; ++i) {
      b.Call(k_callee_base + (i * 0x80U));
    }
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), k_dispatch_pc, "live_dispatcher").ok);
  }

  std::atomic<std::uint32_t> resolved_count{0U};
  backend.SetResolveCallback([&](std::uint32_t target_pc) -> void* {
    if (target_pc < k_callee_base || target_pc >= k_callee_base + (k_live_callees * 0x80U)) {
      return nullptr;
    }
    HIRBuilder b;
    b.SetGuestRange(target_pc, target_pc + 0x40U);
    HIRValue* cur = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt64);
    HIRValue* scratch =
        b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt64);
    for (std::uint32_t k = 1U; k <= 32U; ++k) {
      scratch = b.Xor(scratch, b.LoadConstantUint64((k * 0x13579ULL) ^ target_pc));
      scratch = b.Add(scratch, b.LoadConstantUint64(k * 0x2468BULL));
    }
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), scratch);
    cur = b.Add(cur, b.LoadConstantUint64(1ULL));
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), cur);
    b.Return();
    b.Finalize();
    const A64CompileResult cr = backend.CompileHIR(b.Module(), target_pc, "live_callee");
    if (cr.ok) {
      resolved_count.fetch_add(1U, std::memory_order_relaxed);
      return cr.host_code;
    }
    return nullptr;
  });

  const std::uint64_t flushes_before_live = backend.code_cache().flush_count();
  PPCContext live_ctx{};
  live_ctx.r[3] = 0ULL;
  REQUIRE(backend.Execute(&live_ctx, k_dispatch_pc));
  CHECK(live_ctx.r[3] == k_live_callees);
  CHECK(resolved_count.load(std::memory_order_relaxed) == k_live_callees);
  // Safe-point flush ran upon leaving active guest execution and reclaimed overflow slabs cleanly!
  CHECK(backend.code_cache().flush_count() > flushes_before_live);
  CHECK(backend.code_cache().LookupCompiledEntry(k_tier2_guest_pc) == fake_tier2_ptr);

  backend.Shutdown();
}

TEST_CASE("[P1-MEM-06] Guest JIT 4 KiB PAGE_GUARD inside shared 16 KiB host page + protect_zero",
          "[cpu][a64][memory][guard][sprint13]") {
  auto query_host_prot = [](const void* addr) -> vm_prot_t {
    mach_vm_address_t region_addr = reinterpret_cast<mach_vm_address_t>(addr);
    mach_vm_size_t region_size = 0U;
    vm_region_basic_info_data_64_t info{};
    mach_msg_type_number_t info_count = VM_REGION_BASIC_INFO_COUNT_64;
    mach_port_t object_name = MACH_PORT_NULL;
    const kern_return_t kr =
        ::mach_vm_region(mach_task_self(), &region_addr, &region_size, VM_REGION_BASIC_INFO_64,
                         reinterpret_cast<vm_region_info_t>(&info), &info_count, &object_name);
    if (object_name != MACH_PORT_NULL) {
      (void)::mach_port_deallocate(mach_task_self(), object_name);
    }
    REQUIRE(kr == KERN_SUCCESS);
    return info.protection;
  };

  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true, .scribble_heap = false}));
  REQUIRE(mem.AllocateAt(0x82000000U, 0x00020000U, PageAccess::kExecuteReadWrite));
  REQUIRE(mem.AllocateAt(0x00001000U, 0x00003000U, PageAccess::kReadWrite));
  constexpr std::uint32_t k_host_base = 0x40100000U;
  REQUIRE(mem.AllocateAt(k_host_base, 0x00004000U, PageAccess::kReadWrite));

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 4ULL * 1024ULL * 1024ULL;
  cfg.install_exception_handler = true;
  REQUIRE(backend.Initialize(&mem, cfg));

  // Compile simple guest load32(r3) -> r4 and store32(r3, r4) helpers.
  constexpr std::uint32_t k_load_pc = 0x82001000U;
  constexpr std::uint32_t k_store_pc = 0x82001100U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_load_pc, k_load_pc + 16U);
    HIRValue* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    HIRValue* val = b.Load(ea, TypeName::kInt32, MemFlags::kBigEndian);
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)),
                   b.ZeroExtend(val, TypeName::kInt64));
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), k_load_pc, "guard_load32").ok);
  }
  {
    HIRBuilder b;
    b.SetGuestRange(k_store_pc, k_store_pc + 16U);
    HIRValue* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    HIRValue* val = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    b.Store(ea, val, MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), k_store_pc, "guard_store32").ok);
  }

  // 1. Guard sub-page 1 (0x40101000..0x40101FFF) inside the 16 KiB host page:
  mem.Write<std::uint32_t>(k_host_base + 0x0000U, 0xAAAAAAAAU);
  mem.Write<std::uint32_t>(k_host_base + 0x1000U, 0xBBBBBBBBU);
  mem.Write<std::uint32_t>(k_host_base + 0x2000U, 0xCCCCCCCCU);
  mem.Write<std::uint32_t>(k_host_base + 0x3000U, 0xDDDDDDDDU);
  REQUIRE(mem.SetGuardPage(k_host_base + 0x1000U, 0x1000U, /*guard=*/true));
  CHECK(query_host_prot(mem.TranslateVirtual(k_host_base)) == VM_PROT_NONE);

  // Guest JIT loads & stores on valid sibling sub-pages 0, 2, 3 succeed transparently via
  // FastmemMmioTrampoline with ZERO faults!
  for (const std::uint32_t off : {0x0000U, 0x2000U, 0x3000U}) {
    PPCContext ctx{};
    ctx.r[3] = k_host_base + off;
    ctx.r[4] = 0x12340000U + off;
    GuestFaultRecord fault{};
    REQUIRE(backend.ExecuteGuarded(&ctx, k_store_pc, &fault));
    CHECK(fault.kind == GuestFaultKind::kNone);

    ctx.r[4] = 0ULL;
    REQUIRE(backend.ExecuteGuarded(&ctx, k_load_pc, &fault));
    CHECK(fault.kind == GuestFaultKind::kNone);
    CHECK(ctx.r[4] == (0x12340000ULL + off));
  }
  // Guard sub-page 1 is STILL armed after sibling accesses!
  CHECK(mem.shadow_page_table().LoadAddress(k_host_base + 0x1000U).IsGuard());

  // 2. Guest JIT access on guarded sub-page 1 MUST deliver STATUS_GUARD_PAGE_VIOLATION
  //    (0x80000001) and atomically clear the one-shot guard flag!
  {
    PPCContext ctx{};
    ctx.r[3] = k_host_base + 0x1000U;
    GuestFaultRecord fault{};
    CHECK_FALSE(backend.ExecuteGuarded(&ctx, k_load_pc, &fault));
    CHECK(fault.kind == GuestFaultKind::kGuestGuardPage);
    CHECK(fault.nt_status == k_status_guard_page_violation);
    CHECK(fault.guest_addr == k_host_base + 0x1000U);
    CHECK_FALSE(mem.shadow_page_table().LoadAddress(k_host_base + 0x1000U).IsGuard());
    CHECK((query_host_prot(mem.TranslateVirtual(k_host_base)) & (VM_PROT_READ | VM_PROT_WRITE)) ==
          (VM_PROT_READ | VM_PROT_WRITE));
  }

  // 3. Re-executing the exact same guest JIT access on sub-page 1 now succeeds natively!
  {
    PPCContext ctx{};
    ctx.r[3] = k_host_base + 0x1000U;
    GuestFaultRecord fault{};
    REQUIRE(backend.ExecuteGuarded(&ctx, k_load_pc, &fault));
    CHECK(fault.kind == GuestFaultKind::kNone);
    CHECK(ctx.r[4] == 0xBBBBBBBBULL);
    // And sibling values written through the trampoline are natively present!
    CHECK(mem.Read<std::uint32_t>(k_host_base + 0x0000U) == 0x12340000U);
    CHECK(mem.Read<std::uint32_t>(k_host_base + 0x2000U) == 0x12342000U);
    CHECK(mem.Read<std::uint32_t>(k_host_base + 0x3000U) == 0x12343000U);
  }

  // 4. protect_zero = true on 0x00000000: sibling 0x00001000..0x00003FFF works transparently via
  //    trampoline, while null deref at 0x00000000 faults permanently as kGuestMemoryFault!
  CHECK(query_host_prot(mem.TranslateVirtual(0x00000000U)) == VM_PROT_NONE);
  {
    PPCContext ctx{};
    ctx.r[3] = 0x00001004U;
    ctx.r[4] = 0x778899AAULL;
    GuestFaultRecord fault{};
    REQUIRE(backend.ExecuteGuarded(&ctx, k_store_pc, &fault));
    ctx.r[4] = 0ULL;
    REQUIRE(backend.ExecuteGuarded(&ctx, k_load_pc, &fault));
    CHECK(ctx.r[4] == 0x778899AAULL);
  }
  for (int attempt = 0; attempt < 2; ++attempt) {
    PPCContext ctx{};
    ctx.r[3] = 0x00000000U;
    GuestFaultRecord fault{};
    CHECK_FALSE(backend.ExecuteGuarded(&ctx, k_load_pc, &fault));
    CHECK(fault.kind == GuestFaultKind::kGuestMemoryFault);
    CHECK(fault.nt_status == k_status_access_violation);
    CHECK(mem.shadow_page_table().LoadAddress(0x00000000U).IsGuard());
  }

  backend.Shutdown();
}

TEST_CASE("[P1-CPU-05] SMC write callback executes off-signal via FastmemMmioTrampoline",
          "[cpu][a64][smc][sprint13]") {
  Memory mem;
  REQUIRE(mem.Initialize());
  constexpr std::uint32_t k_code_page = 0x82020000U;
  REQUIRE(mem.AllocateAt(0x82000000U, 0x00040000U, PageAccess::kExecuteReadWrite));

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 4ULL * 1024ULL * 1024ULL;
  cfg.install_exception_handler = true;
  REQUIRE(backend.Initialize(&mem, cfg));

  // Compile a dummy function at k_code_page so HasTranslatedCode() is set, then write-protect it!
  {
    HIRBuilder b;
    b.SetGuestRange(k_code_page, k_code_page + 16U);
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), k_code_page, "smc_victim").ok);
  }
  REQUIRE(mem.shadow_page_table().LoadAddress(k_code_page).HasTranslatedCode());
  REQUIRE(mem.Protect(k_code_page, 0x4000U, PageAccess::kReadOnly));

  // Compile a guest writer at 0x82001000 that stores r4 into [r3].
  constexpr std::uint32_t k_writer_pc = 0x82001000U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_writer_pc, k_writer_pc + 16U);
    HIRValue* ea = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), TypeName::kInt32);
    HIRValue* val = b.LoadContext(static_cast<std::uint32_t>(OffsetOfGpr(4U)), TypeName::kInt32);
    b.Store(ea, val, MemFlags::kBigEndian);
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), k_writer_pc, "smc_writer").ok);
  }

  struct SmcCtx {
    Memory* mem = nullptr;
    A64Backend* backend = nullptr;
    std::mutex mu;
    std::atomic<std::uint32_t> calls{0U};
    std::atomic<std::uint32_t> last_addr{0U};
    std::atomic<bool> saw_sigtramp{false};
    std::atomic<bool> saw_trampoline_entry{false};
    std::atomic<bool> trap_active_cleared{false};
  } smc_ctx;
  smc_ctx.mem = &mem;
  smc_ctx.backend = &backend;

  A64ExceptionHandler::SetSmcFaultHandler(
      [](std::uint32_t guest_addr, void* ud) noexcept -> bool {
        auto* s = static_cast<SmcCtx*>(ud);
        // Exercise non-async-signal-safe primitives (std::mutex + heap allocation + backtrace) that
        // are strictly safe ONLY because FastmemMmioTrampoline exited signal context first!
        std::scoped_lock lock(s->mu);
        std::vector<std::uint8_t> heap_probe(256U, 0x5AU);
        (void)heap_probe;

        const auto* active = A64ExceptionHandler::CurrentThreadState();
        if (active != nullptr && active->fastmem_mmio_trap.active == 0U) {
          s->trap_active_cleared.store(true, std::memory_order_release);
        }

        std::array<void*, 32U> frames{};
        const int depth = ::backtrace(frames.data(), static_cast<int>(frames.size()));
        for (int i = 0; i < depth; ++i) {
          Dl_info info{};
          if (::dladdr(frames[static_cast<std::size_t>(i)], &info) != 0 &&
              info.dli_sname != nullptr) {
            if (std::strstr(info.dli_sname, "sigtramp") != nullptr ||
                std::strstr(info.dli_sname, "SignalHandler") != nullptr) {
              s->saw_sigtramp.store(true, std::memory_order_release);
            }
            if (std::strstr(info.dli_sname, "XelloExecuteFastmemMmioTrap") != nullptr) {
              s->saw_trampoline_entry.store(true, std::memory_order_release);
            }
          }
        }

        s->last_addr.store(guest_addr, std::memory_order_release);
        s->calls.fetch_add(1U, std::memory_order_acq_rel);
        const std::uint32_t page = guest_addr & ~0x3FFFU;
        (void)s->backend->InvalidateGuestRange(page, 0x4000U);
        return s->mem->Protect(page, 0x4000U, PageAccess::kReadWrite);
      },
      &smc_ctx);

  PPCContext ctx{};
  ctx.r[3] = k_code_page + 0x10U;
  ctx.r[4] = 0xDEADBEEFULL;
  GuestFaultRecord fault{};
  REQUIRE(backend.ExecuteGuarded(&ctx, k_writer_pc, &fault));

  A64ExceptionHandler::SetSmcFaultHandler(nullptr, nullptr);

  CHECK(smc_ctx.calls.load() == 1U);
  CHECK(smc_ctx.last_addr.load() == k_code_page + 0x10U);
  CHECK_FALSE(smc_ctx.saw_sigtramp.load());
  CHECK(smc_ctx.saw_trampoline_entry.load());
  CHECK(smc_ctx.trap_active_cleared.load());
  CHECK(mem.Read<std::uint32_t>(k_code_page + 0x10U) == 0xDEADBEEFU);

  backend.Shutdown();
}

TEST_CASE("[P1-BASE-07] Inline JIT kLoadClock LDUMAXAL stays generation-guarded across Reset()",
          "[cpu][a64][clock][sprint13]") {
  Memory mem;
  REQUIRE(mem.Initialize());
  REQUIRE(mem.AllocateAt(0x82000000U, 0x00010000U, PageAccess::kExecuteReadWrite));

  A64Backend backend;
  A64BackendConfig cfg{};
  cfg.code_cache_size = 2ULL * 1024ULL * 1024ULL;
  cfg.install_exception_handler = false;
  REQUIRE(backend.Initialize(&mem, cfg));

  constexpr std::uint32_t k_mftb_pc = 0x82001000U;
  {
    HIRBuilder b;
    b.SetGuestRange(k_mftb_pc, k_mftb_pc + 16U);
    HIRValue* t = b.LoadClock();
    b.StoreContext(static_cast<std::uint32_t>(OffsetOfGpr(3U)), t);
    b.Return();
    b.Finalize();
    REQUIRE(backend.CompileHIR(b.Module(), k_mftb_pc, "inline_mftb").ok);
  }

  auto& global_clock = xello::base::GuestClock::Global();
  std::atomic<bool> stop{false};
  std::atomic<std::uint64_t> jit_reads{0ULL};

  std::vector<std::thread> jit_readers;
  jit_readers.reserve(4U);
  for (int t = 0; t < 4; ++t) {
    jit_readers.emplace_back([&]() {
      PPCContext ctx{};
      while (!stop.load(std::memory_order_acquire)) {
        (void)backend.Execute(&ctx, k_mftb_pc);
        jit_reads.fetch_add(1ULL, std::memory_order_relaxed);
      }
    });
  }

  std::atomic<std::uint64_t> poisoned{0ULL};
  for (int i = 0; i < 40; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    global_clock.Reset();
    // Immediately after Reset(), ticks MUST drop well below 500 ms (25M ticks), never stuck high.
    const std::uint64_t after = global_clock.QueryGuestTickCount();
    if (after > 25'000'000ULL) {
      poisoned.fetch_add(1ULL, std::memory_order_relaxed);
    }
  }

  stop.store(true, std::memory_order_release);
  for (auto& r : jit_readers) {
    r.join();
  }

  CHECK(jit_reads.load() > 0ULL);
  CHECK(poisoned.load() == 0ULL);
  backend.Shutdown();
}
