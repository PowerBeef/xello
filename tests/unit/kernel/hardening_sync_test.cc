// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Foundation Hardening Track 2 regression tests (kernel sync / object table / timers / XAM tasks).

#include "xello/apu/audio_system.h"
#include "xello/base/endian.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xevent.h"
#include "xello/kernel/xmutant.h"
#include "xello/kernel/xsemaphore.h"
#include "xello/kernel/xthread.h"
#include "xello/kernel/xtimer.h"
#include "xello/memory/memory.h"
#include "xello/vfs/virtual_file_system.h"

#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <future>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <thread>
#include <vector>

namespace {

using namespace xello::kernel;
using namespace xello::kernel::xboxkrnl;

constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra, std::int16_t simm) noexcept {
  return (14U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(simm);
}
constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra, std::int16_t simm) noexcept {
  return (15U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(simm);
}
constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs, std::uint16_t uimm) noexcept {
  return (24U << 26U) | (rs << 21U) | (ra << 16U) | uimm;
}
constexpr std::uint32_t PpcLwz(std::uint32_t rd, std::uint32_t ra, std::int16_t d) noexcept {
  return (32U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t PpcLbz(std::uint32_t rd, std::uint32_t ra, std::int16_t d) noexcept {
  return (34U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra, std::int16_t d) noexcept {
  return (36U << 26U) | (rs << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t ppc_blr = 0x4E800020U;

void WriteGuestWords(xello::memory::Memory& mem, std::uint32_t base_addr,
                     std::span<const std::uint32_t> words) {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    mem.Write<std::uint32_t>(base_addr + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
}

struct SyncHardeningFixture {
  xello::memory::Memory mem;
  xello::vfs::VirtualFileSystem vfs;
  xello::cpu::a64::A64Backend backend;
  xello::gpu::NullGraphicsSystem gpu{xello::gpu::NullGraphicsConfig{.enable_vblank_thread = false}};
  xello::apu::NullAudioSystem apu{xello::apu::NullAudioConfig{.enable_pump_thread = false}};
  KernelState ks;
  std::uint32_t scratch = 0U;
  std::uint32_t stack_top = 0U;
  bool with_xam = false;

  explicit SyncHardeningFixture(bool init_backend = false, bool register_xam = false)
      : with_xam(register_xam) {
    REQUIRE(mem.Initialize());
    REQUIRE(gpu.Initialize(&mem));
    REQUIRE(apu.Initialize(&mem));
    if (init_backend) {
      xello::cpu::a64::A64BackendConfig bcfg{};
      bcfg.code_cache_size = 8U * 1024U * 1024U;
      REQUIRE(backend.Initialize(&mem, bcfg));
    }

    KernelConfig kcfg{};
    kcfg.memory = &mem;
    kcfg.vfs = &vfs;
    kcfg.a64_backend = init_backend ? &backend : nullptr;
    kcfg.graphics_system = &gpu;
    kcfg.audio_system = &apu;
    REQUIRE(ks.Initialize(kcfg));
    RegisterXboxkrnlExports(ks);
    if (with_xam) {
      (void)xam::RegisterXamExports(ks);
    }

    scratch = ks.AllocateKernelMemory(64U * 1024U, 4096U);
    REQUIRE(scratch != 0U);
    stack_top = ks.AllocateKernelMemory(4096U, 16U) + 3840U;
  }

  ~SyncHardeningFixture() {
    if (with_xam) {
      xam::ShutdownXam(ks);
    }
    ShutdownXboxkrnlExports(ks);
    ks.Shutdown();
    apu.Shutdown();
    gpu.Shutdown();
    if (backend.IsInitialized()) {
      backend.Shutdown();
    }
    mem.Shutdown();
  }

  [[nodiscard]] xello::cpu::ppc::PPCContext MakeCtx(
      std::initializer_list<std::uint64_t> args = {}) {
    xello::cpu::ppc::PPCContext ctx{};
    ctx.virtual_membase = mem.virtual_membase();
    ctx.physical_membase = mem.physical_ram_backing_rw();
    ctx.dirty_table_base = mem.dirty_table_base();
    ctx.kernel_state = &ks;
    ctx.r[1] = stack_top;

    std::uint32_t idx = 0U;
    for (const std::uint64_t val : args) {
      if (idx < 8U) {
        ctx.r[3U + idx] = val;
      } else {
        const std::uint32_t slot = stack_top + ppc_stack_arg64_offset + ((idx - 8U) * 8U);
        mem.Write<std::uint64_t>(slot, val);
      }
      ++idx;
    }
    return ctx;
  }
};

}  // namespace

TEST_CASE("CRIT-09: NtSignalAndWaitForSingleObjectEx alertable arg 3 and atomicity",
          "[kernel][hardening]") {
  SyncHardeningFixture fx;

  auto ev_sig = MakeObject<XEvent>(&fx.ks);
  auto ev_wait = MakeObject<XEvent>(&fx.ks);
  REQUIRE(ev_sig->Initialize(EventType::kSynchronizationEvent, false));
  REQUIRE(ev_wait->Initialize(EventType::kSynchronizationEvent, false));

  std::uint32_t h_sig = x_invalid_handle_value;
  std::uint32_t h_wait = x_invalid_handle_value;
  REQUIRE(fx.ks.object_table().AddHandle(ev_sig, &h_sig) == x_status_success);
  REQUIRE(fx.ks.object_table().AddHandle(ev_wait, &h_wait) == x_status_success);

  const std::uint32_t timeout_ptr = fx.scratch + 0x10U;
  fx.mem.Write<std::uint64_t>(timeout_ptr, 0ULL);

  std::atomic<std::uint32_t> status_non_alertable{0xDEADU};
  std::atomic<bool> still_alerted_after_non_alertable{false};
  std::atomic<std::uint32_t> status_alertable{0xDEADU};

  auto thr = MakeObject<XHostThread>(
      &fx.ks, "test-sigwait-alertable", [&](XHostThread& self) -> std::uint32_t {
        // Alert self, then call NtSignalAndWaitForSingleObjectEx with WaitMode=1 (UserMode) in
        // arg 2 and Alertable=0 (FALSE) in arg 3. Must NOT return STATUS_ALERTED.
        self.Alert();
        auto ctx = fx.MakeCtx({h_sig, h_wait, 1U, 0U, timeout_ptr});
        NtSignalAndWaitForSingleObjectEx(fx.ks, ctx);
        status_non_alertable.store(static_cast<std::uint32_t>(ctx.r[3]), std::memory_order_release);
        still_alerted_after_non_alertable.store(self.TestAlert(), std::memory_order_release);

        // Now Alert self again and pass WaitMode=0 in arg 2, Alertable=1 (TRUE) in arg 3.
        self.Alert();
        ctx = fx.MakeCtx({h_sig, h_wait, 0U, 1U, timeout_ptr});
        NtSignalAndWaitForSingleObjectEx(fx.ks, ctx);
        status_alertable.store(static_cast<std::uint32_t>(ctx.r[3]), std::memory_order_release);
        return 0U;
      });
  REQUIRE(thr->Create(/*register_in_kernel=*/true));
  thr->Join();

  CHECK(status_non_alertable.load() == x_status_timeout);
  CHECK(still_alerted_after_non_alertable.load());
  CHECK(status_alertable.load() == x_status_alerted);
  CHECK(ev_sig->QueryState() == 1);

  // Atomicity check: pulsing ev_wait immediately upon ev_sig must never be lost between signal
  // and wait across repeated handshakes.
  (void)ev_sig->Reset();
  (void)ev_wait->Reset();
  constexpr int k_rounds = 20;
  std::atomic<int> successes{0};

  std::thread responder([&]() {
    for (int i = 0; i < k_rounds; ++i) {
      if (ev_sig->Wait(2'000'000'000ULL, false) == x_status_wait_0) {
        (void)ev_wait->Pulse();
      }
    }
  });

  fx.mem.Write<std::uint64_t>(timeout_ptr, static_cast<std::uint64_t>(-20'000'000LL));  // 2s
  for (int i = 0; i < k_rounds; ++i) {
    auto ctx = fx.MakeCtx({h_sig, h_wait, 1U, 0U, timeout_ptr});
    NtSignalAndWaitForSingleObjectEx(fx.ks, ctx);
    if (static_cast<std::uint32_t>(ctx.r[3]) == x_status_wait_0) {
      successes.fetch_add(1, std::memory_order_relaxed);
    }
  }
  responder.join();
  CHECK(successes.load() == k_rounds);
}

TEST_CASE("CRIT-13: ObjectTable::GetObjectsByType includes guest_ptr-only mutant and abandons it",
          "[kernel][hardening]") {
  SyncHardeningFixture fx;

  const std::uint32_t mutant_va = fx.scratch + 0x100U;
  std::promise<void> initialized_promise;
  auto initialized_future = initialized_promise.get_future();
  std::promise<void> allow_exit_promise;
  auto allow_exit_future = allow_exit_promise.get_future();

  auto owner_thread = MakeObject<XHostThread>(&fx.ks, "test-mutant-owner",
                                              [&](XHostThread& /*self*/) -> std::uint32_t {
                                                // KeInitializeMutant registers ONLY in
                                                // guest_ptr_table_ (no ObjectTable handle slot).
                                                auto ctx = fx.MakeCtx({mutant_va, 1U});
                                                KeInitializeMutant(fx.ks, ctx);
                                                initialized_promise.set_value();
                                                allow_exit_future.wait();
                                                return 0U;
                                              });
  REQUIRE(owner_thread->Create(/*register_in_kernel=*/true));
  initialized_future.wait();

  // Verify GetObjectsByType<XMutant>() finds the guest_ptr-only mutant.
  const auto mutants = fx.ks.object_table().GetObjectsByType<XMutant>();
  REQUIRE(mutants.size() == 1U);
  CHECK(mutants[0]->owner_thread_id() == owner_thread->thread_id());

  // While owner is alive, main thread poll must time out.
  const std::uint32_t timeout_ptr = fx.scratch + 0x140U;
  fx.mem.Write<std::uint64_t>(timeout_ptr, 0ULL);
  auto ctx = fx.MakeCtx({mutant_va, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

  // Let owner thread exit -> AbandonMutantsOwnedBy must abandon the guest_ptr-only KMUTANT.
  allow_exit_promise.set_value();
  owner_thread->Join();

  fx.mem.Write<std::uint64_t>(timeout_ptr, static_cast<std::uint64_t>(-10'000'000LL));  // 1s
  ctx = fx.MakeCtx({mutant_va, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_abandoned_wait_0);
}

TEST_CASE("CRIT-09: RtlEnterCriticalSection, ERWLOCK, and SpinLock release on termination",
          "[kernel][hardening]") {
  SyncHardeningFixture fx;

  const std::uint32_t cs_va = fx.scratch + 0x200U;
  const std::uint32_t rw_va = fx.scratch + 0x240U;
  const std::uint32_t spin_va = fx.scratch + 0x280U;

  // 1. ERWLOCK host-side ownership: zeroing guest RAM must not corrupt release (exclusive vs
  // shared is never chosen from mutable guest memory).
  auto ctx = fx.MakeCtx({rw_va});
  ExInitializeReadWriteLock(fx.ks, ctx);
  ctx = fx.MakeCtx({rw_va});
  ExAcquireReadWriteLockExclusive(fx.ks, ctx);
  fx.mem.Write<std::uint32_t>(rw_va, 0U);  // Guest clobbers bit 31!
  ctx = fx.MakeCtx({rw_va});
  ExReleaseReadWriteLock(fx.ks, ctx);

  // Another thread must now be able to acquire and release exclusively without hanging.
  std::atomic<bool> rw_second_ok{false};
  std::thread rw_probe([&]() {
    auto tctx = fx.MakeCtx({rw_va});
    ExAcquireReadWriteLockExclusive(fx.ks, tctx);
    tctx = fx.MakeCtx({rw_va});
    ExReleaseReadWriteLock(fx.ks, tctx);
    rw_second_ok.store(true, std::memory_order_release);
  });
  rw_probe.join();
  CHECK(rw_second_ok.load());

  // 2. Contended RtlEnterCriticalSection, ERWLOCK, and SpinLock waiters all wake cleanly on
  // RequestTitleTermination().
  ctx = fx.MakeCtx({cs_va});
  RtlInitializeCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({cs_va});
  RtlEnterCriticalSection(fx.ks, ctx);  // Main thread holds CS.

  ctx = fx.MakeCtx({rw_va});
  ExAcquireReadWriteLockExclusive(fx.ks, ctx);  // Main thread holds ERWLOCK exclusively.

  fx.mem.Write<std::uint32_t>(spin_va, 0x00000001U);  // Held spinlock word.

  std::atomic<bool> cs_entered{false};
  std::atomic<std::uint64_t> cs_status{0ULL};
  std::atomic<bool> rw_entered{false};
  std::atomic<bool> rw_done{false};
  std::atomic<bool> spin_entered{false};
  std::atomic<bool> spin_done{false};

  std::thread cs_waiter([&]() {
    cs_entered.store(true, std::memory_order_release);
    auto wctx = fx.MakeCtx({cs_va});
    RtlEnterCriticalSection(fx.ks, wctx);
    cs_status.store(wctx.r[3], std::memory_order_release);
  });

  std::thread rw_waiter([&]() {
    rw_entered.store(true, std::memory_order_release);
    auto wctx = fx.MakeCtx({rw_va});
    ExAcquireReadWriteLockShared(fx.ks, wctx);
    rw_done.store(true, std::memory_order_release);
  });

  std::thread spin_waiter([&]() {
    spin_entered.store(true, std::memory_order_release);
    auto wctx = fx.MakeCtx({spin_va});
    KeAcquireSpinLockAtRaisedIrql(fx.ks, wctx);
    spin_done.store(true, std::memory_order_release);
  });

  while (!cs_entered.load(std::memory_order_acquire) ||
         !rw_entered.load(std::memory_order_acquire) ||
         !spin_entered.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  fx.ks.RequestTitleTermination(0U);

  cs_waiter.join();
  rw_waiter.join();
  spin_waiter.join();

  CHECK(cs_status.load() == SignExtendStatus(x_status_cancelled));
  CHECK(rw_done.load());
  CHECK(spin_done.load());
}

TEST_CASE("CRIT-09: Lazy KMUTANT with signal_state <= 0 preserves mutual exclusion",
          "[kernel][hardening]") {
  SyncHardeningFixture fx;

  const std::uint32_t raw_mutant = fx.scratch + 0x300U;
  GuestDispatcherHeader hdr{};
  hdr.type = 2U;  // MutantObject
  hdr.size = 8U;
  hdr.signal_state = 0;  // Already held!
  fx.mem.ZeroGuest(raw_mutant, 0x20U);
  fx.mem.CopyToGuest(raw_mutant, &hdr, sizeof(hdr));

  const std::uint32_t timeout_ptr = fx.scratch + 0x340U;
  fx.mem.Write<std::uint64_t>(timeout_ptr, 0ULL);

  auto ctx = fx.MakeCtx({raw_mutant, 0U, 0U, 0U, timeout_ptr});
  KeWaitForSingleObject(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

  auto mut = fx.ks.object_table().LookupByGuestPtr<XMutant>(raw_mutant);
  REQUIRE(mut);
  CHECK(mut->owner_thread_id() != XObject::CurrentWaiterThreadId());
  CHECK(mut->owner_thread_id() == XMutant::k_unknown_owner_thread_id);
}

TEST_CASE("CRIT-09: InterlockedPopEntrySList and InterlockedFlushSList 64-bit guest CAS",
          "[kernel][hardening]") {
  SyncHardeningFixture fx;

  const std::uint32_t hdr_va = (fx.scratch + 0x400U) & ~7U;  // 8-byte aligned
  fx.mem.Write<std::uint64_t>(hdr_va, 0ULL);

  constexpr std::uint32_t k_node_count = 64U;
  const std::uint32_t nodes_base = fx.scratch + 0x500U;

  // Push nodes via 64-bit guest atomic CAS (simulating inline PPC lwarx/stwcx. push) while
  // concurrently popping via HLE InterlockedPopEntrySList.
  std::atomic<std::uint32_t> popped_count{0U};
  std::atomic<bool> producer_done{false};

  std::thread producer([&]() {
    auto* host_hdr = reinterpret_cast<std::uint64_t*>(fx.mem.TranslateVirtual(hdr_va));
    std::atomic_ref<std::uint64_t> atomic_hdr(*host_hdr);
    for (std::uint32_t i = 0U; i < k_node_count; ++i) {
      const std::uint32_t node = nodes_base + (i * 8U);
      std::uint64_t expected_raw = atomic_hdr.load(std::memory_order_acquire);
      while (true) {
        const std::uint64_t cur_be = xello::base::ByteSwap(expected_raw);
        const auto head = static_cast<std::uint32_t>(cur_be >> 32U);
        const auto depth = static_cast<std::uint16_t>((cur_be >> 16U) & 0xFFFFU);
        const auto seq = static_cast<std::uint16_t>(cur_be & 0xFFFFU);
        fx.mem.Write<std::uint32_t>(node, head);
        const std::uint64_t new_be =
            (static_cast<std::uint64_t>(node) << 32U) |
            (static_cast<std::uint64_t>(static_cast<std::uint16_t>(depth + 1U)) << 16U) |
            static_cast<std::uint64_t>(static_cast<std::uint16_t>(seq + 1U));
        const std::uint64_t desired_raw = xello::base::ByteSwap(new_be);
        if (atomic_hdr.compare_exchange_weak(expected_raw, desired_raw, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
          break;
        }
      }
    }
    producer_done.store(true, std::memory_order_release);
  });

  std::vector<std::uint32_t> seen(k_node_count, 0U);
  while (true) {
    auto ctx = fx.MakeCtx({hdr_va});
    InterlockedPopEntrySList(fx.ks, ctx);
    const auto popped = static_cast<std::uint32_t>(ctx.r[3]);
    if (popped != 0U) {
      REQUIRE(popped >= nodes_base);
      const std::uint32_t idx = (popped - nodes_base) / 8U;
      REQUIRE(idx < k_node_count);
      seen[idx] += 1U;
      popped_count.fetch_add(1U, std::memory_order_relaxed);
    } else if (producer_done.load(std::memory_order_acquire)) {
      // Drain any remaining via flush.
      auto fctx = fx.MakeCtx({hdr_va});
      InterlockedFlushSList(fx.ks, fctx);
      auto cur = static_cast<std::uint32_t>(fctx.r[3]);
      while (cur != 0U) {
        const std::uint32_t idx = (cur - nodes_base) / 8U;
        REQUIRE(idx < k_node_count);
        seen[idx] += 1U;
        popped_count.fetch_add(1U, std::memory_order_relaxed);
        cur = fx.mem.Read<std::uint32_t>(cur);
      }
      break;
    }
  }
  producer.join();

  CHECK(popped_count.load() == k_node_count);
  for (std::uint32_t i = 0U; i < k_node_count; ++i) {
    CHECK(seen[i] == 1U);
  }
}

TEST_CASE("CRIT-09 & HIGH-03: KeRemoveQueueApc unlinks APC and NtYieldExecution skips APCs",
          "[kernel][hardening]") {
  SyncHardeningFixture fx(/*init_backend=*/true);

  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::uint32_t marker_va = fx.scratch + 0x600U;
  fx.mem.Write<std::uint32_t>(marker_va, 0U);

  // Guest APC stub: writes 0xCAFEBABE into marker_va (r7) and returns.
  const std::uint32_t stub[] = {
      PpcAddis(7U, 0U, static_cast<std::int16_t>(marker_va >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(marker_va & 0xFFFFU)),
      PpcAddis(8U, 0U, static_cast<std::int16_t>(0xCAFEU)),
      PpcOri(8U, 8U, 0xBABEU),
      PpcStw(8U, 7U, 0),
      ppc_blr,
  };
  WriteGuestWords(fx.mem, code_va, stub);

  std::atomic<bool> yield_ran_host_apc{false};
  std::atomic<bool> alertable_ran_host_apc{false};
  std::atomic<std::uint32_t> removed_apc_result{0U};
  std::atomic<std::uint32_t> second_remove_result{1U};
  std::atomic<std::size_t> delivered_after_remove{99U};

  auto thr = MakeObject<XHostThread>(
      &fx.ks, "test-apc-unlink-yield", [&](XHostThread& self) -> std::uint32_t {
        // 1. Insert guest KAPC then remove it via KeRemoveQueueApc -> must unlink from apc_queue_.
        const std::uint32_t apc_va = fx.scratch + 0x640U;
        auto ctx = fx.MakeCtx({apc_va, self.kthread_guest_addr(), 0U, 0U, code_va, 1U, 0U});
        KeInitializeApc(fx.ks, ctx);
        ctx = fx.MakeCtx({apc_va, 1U, 2U, 0U});
        KeInsertQueueApc(fx.ks, ctx);
        REQUIRE(ctx.r[3] == 1ULL);

        ctx = fx.MakeCtx({apc_va});
        KeRemoveQueueApc(fx.ks, ctx);
        removed_apc_result.store(static_cast<std::uint32_t>(ctx.r[3]), std::memory_order_release);

        ctx = fx.MakeCtx({apc_va});
        KeRemoveQueueApc(fx.ks, ctx);
        second_remove_result.store(static_cast<std::uint32_t>(ctx.r[3]), std::memory_order_release);

        delivered_after_remove.store(self.DeliverPendingApcs(), std::memory_order_release);

        // 2. Enqueue a host APC and call NtYieldExecution -> must NOT deliver APCs!
        bool ran = false;
        self.EnqueueHostApc([&ran]() { ran = true; });
        ctx = fx.MakeCtx({});
        NtYieldExecution(fx.ks, ctx);
        yield_ran_host_apc.store(ran, std::memory_order_release);

        // Alertable DelayExecution(0) MUST deliver the pending APC.
        (void)self.DelayExecution(/*alertable=*/true, 0);
        alertable_ran_host_apc.store(ran, std::memory_order_release);
        return 0U;
      });
  REQUIRE(thr->Create(/*register_in_kernel=*/true));
  thr->Join();

  CHECK(removed_apc_result.load() == 1U);
  CHECK(second_remove_result.load() == 0U);
  CHECK(delivered_after_remove.load() == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(marker_va) == 0U);
  CHECK_FALSE(yield_ran_host_apc.load());
  CHECK(alertable_ran_host_apc.load());

  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE("HIGH-03: KeInsertQueueDpc deduplicates double insert and timer DPC forwards arg2",
          "[kernel][hardening]") {
  SyncHardeningFixture fx(/*init_backend=*/true);

  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::uint32_t out_va = fx.scratch + 0x700U;
  fx.mem.ZeroGuest(out_va, 16U);

  // Guest DPC routine(r3=Dpc, r4=DeferredContext, r5=SystemArg1, r6=SystemArg2):
  //   stores r4 @ out_va+0, r5 @ out_va+4, r6 @ out_va+8, increments *(out_va+12).
  const std::uint32_t dpc_prog[] = {
      PpcAddis(7U, 0U, static_cast<std::int16_t>(out_va >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(out_va & 0xFFFFU)),
      PpcStw(4U, 7U, 0),
      PpcStw(5U, 7U, 4),
      PpcStw(6U, 7U, 8),
      PpcLwz(8U, 7U, 12),
      PpcAddi(8U, 8U, 1),
      PpcStw(8U, 7U, 12),
      ppc_blr,
  };
  WriteGuestWords(fx.mem, code_va, dpc_prog);

  const std::uint32_t dpc_va = fx.scratch + 0x740U;
  auto ctx = fx.MakeCtx({dpc_va, code_va, 0x11223344U});
  KeInitializeDpc(fx.ks, ctx);

  // Hold DpcDispatcher deterministically on a barrier so double-insert cannot race dispatch.
  auto barrier_entered = std::make_shared<std::promise<void>>();
  auto barrier_entered_f = barrier_entered->get_future();
  auto release_barrier = std::make_shared<std::promise<void>>();
  auto release_barrier_f = release_barrier->get_future().share();
  fx.ks.QueueHostDpc([barrier_entered, release_barrier_f]() {
    barrier_entered->set_value();
    release_barrier_f.wait();
  });
  barrier_entered_f.wait();

  ctx = fx.MakeCtx({dpc_va, 0xAAAA1111U, 0xBBBB2222U});
  KeInsertQueueDpc(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  CHECK(fx.mem.Read<std::uint8_t>(dpc_va + offsetof(GuestKeDpc, inserted_number)) == 1U);

  // Second insert while already queued MUST return FALSE (0) and not overwrite args.
  ctx = fx.MakeCtx({dpc_va, 0xCCCC3333U, 0xDDDD4444U});
  KeInsertQueueDpc(fx.ks, ctx);
  CHECK(ctx.r[3] == 0ULL);

  release_barrier->set_value();
  for (int i = 0; i < 200 && fx.mem.Read<std::uint32_t>(out_va + 12U) == 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 0U) == 0x11223344U);
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 4U) == 0xAAAA1111U);
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 8U) == 0xBBBB2222U);
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 12U) == 1U);
  CHECK(fx.mem.Read<std::uint8_t>(dpc_va + offsetof(GuestKeDpc, inserted_number)) == 0U);

  // After execution, re-inserting the same KDPC succeeds again.
  ctx = fx.MakeCtx({dpc_va, 0x1234U, 0x5678U});
  KeInsertQueueDpc(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  for (int i = 0; i < 200 && fx.mem.Read<std::uint32_t>(out_va + 12U) < 2U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 12U) == 2U);

  // Timer DPC must forward BOTH dpc.arg1 (r5) AND dpc.arg2 (r6).
  fx.mem.ZeroGuest(out_va, 16U);
  fx.mem.Write<std::uint32_t>(dpc_va + offsetof(GuestKeDpc, arg1), 0x5555AAAAU);
  fx.mem.Write<std::uint32_t>(dpc_va + offsetof(GuestKeDpc, arg2), 0x6666BBBBU);
  const std::uint32_t timer_va = fx.scratch + 0x780U;
  ctx = fx.MakeCtx({timer_va, 0U});
  KeInitializeTimerEx(fx.ks, ctx);
  ctx = fx.MakeCtx({timer_va, static_cast<std::uint64_t>(-10'000LL), 0U, dpc_va});  // 1 ms
  KeSetTimerEx(fx.ks, ctx);

  for (int i = 0; i < 200 && fx.mem.Read<std::uint32_t>(out_va + 12U) == 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 0U) == 0x11223344U);
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 4U) == 0x5555AAAAU);
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 8U) == 0x6666BBBBU);

  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE("HIGH-02: NT interval clamping, XTimer Set/Cancel atomicity, and XEvent::Pulse WaitAll",
          "[kernel][hardening]") {
  SyncHardeningFixture fx;

  // 1. XTimer::SetTimer with INT64_MIN and huge negative 100ns intervals must clamp cleanly (no
  //    signed negation UB, no wrap to negative duration causing immediate firing).
  auto timer = MakeObject<XTimer>(&fx.ks);
  REQUIRE(timer->Initialize(TimerType::kNotificationTimer));
  CHECK_FALSE(timer->SetTimer(std::numeric_limits<std::int64_t>::min(), 0U));
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK(timer->is_armed());
  CHECK(timer->fire_count() == 0U);
  CHECK_FALSE(timer->IsSignaled());

  CHECK(timer->SetTimer(-100'000'000'000'000'000LL, 0U));  // -1e17 * 100ns (> INT64_MAX ns)
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  CHECK(timer->is_armed());
  CHECK(timer->fire_count() == 0U);
  CHECK(timer->Cancel());
  CHECK(fx.ks.timer_wheel().PendingTimerCount() == 0U);

  // 2. Concurrent SetTimer/Cancel stress must never leak ObjectRef<XTimer> in TimerWheel.
  std::atomic<bool> stop_stress{false};
  std::thread setter([&]() {
    for (int i = 0; i < 200; ++i) {
      (void)timer->SetTimer(-10'000'000LL, 0U);
    }
    stop_stress.store(true, std::memory_order_release);
  });
  std::thread canceller([&]() {
    while (!stop_stress.load(std::memory_order_acquire)) {
      (void)timer->Cancel();
    }
  });
  setter.join();
  canceller.join();
  (void)timer->Cancel();
  CHECK(fx.ks.timer_wheel().PendingTimerCount() == 0U);

  // 3. XEvent::Pulse() stale ticket cleanup across failed WaitAll:
  //    WaitAll({ev1, ev2}) wakes on ev1->Pulse() while ev2 is unsignaled, fails WaitAll, then
  //    ev2->Set() happens later — WaitAll MUST NOT spuriously succeed from ev1's stale pulse!
  auto ev1 = MakeObject<XEvent>(&fx.ks);
  auto ev2 = MakeObject<XEvent>(&fx.ks);
  REQUIRE(ev1->Initialize(EventType::kSynchronizationEvent, false));
  REQUIRE(ev2->Initialize(EventType::kNotificationEvent, false));

  std::atomic<bool> waiter_started{false};
  std::atomic<std::uint32_t> wait_all_status{0xDEADU};
  std::thread wait_all_thread([&]() {
    XObject* objs[2] = {ev1.Get(), ev2.Get()};
    waiter_started.store(true, std::memory_order_release);
    wait_all_status.store(XObject::WaitMultiple(objs, /*wait_all=*/true, 150'000'000ULL, false),
                          std::memory_order_release);
  });
  while (!waiter_started.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  (void)ev1->Pulse();
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  (void)ev2->Set();
  wait_all_thread.join();

  CHECK(wait_all_status.load() == x_status_timeout);
}

TEST_CASE("CRIT-11 & CRIT-03: XamTaskSchedule runs at PASSIVE_LEVEL off DPC and XamAlloc HRESULT",
          "[kernel][hardening]") {
  SyncHardeningFixture fx(/*init_backend=*/true, /*register_xam=*/true);

  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::uint32_t out_va = fx.scratch + 0x800U;
  fx.mem.Write<std::uint32_t>(out_va + 0U, 0xDEADBEEFU);  // dpc_active sentinel
  fx.mem.Write<std::uint32_t>(out_va + 4U, 0xDEADBEEFU);  // current_irql sentinel
  fx.mem.Write<std::uint32_t>(out_va + 8U, 0U);           // done flag

  // Guest task callback(r3=param_ptr, r4=task_handle):
  //   reads KPCR+0x150 (dpc_active) -> [r3+0], KPCR+0x10B (1-byte current_irql) -> [r3+4], writes
  //   1 -> [r3+8].
  const std::uint32_t task_prog[] = {
      PpcLwz(5U, 13U, 0x150), PpcLbz(6U, 13U, 0x10B), PpcStw(5U, 3U, 0), PpcStw(6U, 3U, 4),
      PpcAddi(7U, 0U, 1),     PpcStw(7U, 3U, 8),      ppc_blr,
  };
  WriteGuestWords(fx.mem, code_va, task_prog);

  // Block DpcDispatcher completely while scheduling an XAM task: proves XamTaskSchedule does NOT
  // run on DpcDispatcher!
  auto dpc_blocked = std::make_shared<std::promise<void>>();
  auto dpc_blocked_f = dpc_blocked->get_future();
  auto release_dpc = std::make_shared<std::promise<void>>();
  auto release_dpc_f = release_dpc->get_future().share();
  fx.ks.QueueHostDpc([dpc_blocked, release_dpc_f]() {
    dpc_blocked->set_value();
    release_dpc_f.wait();
  });
  dpc_blocked_f.wait();

  const std::uint32_t out_handle_va = fx.scratch + 0x840U;
  const ExportEntry* sched_exp =
      fx.ks.export_resolver().FindExportByName("xam.xex", "XamTaskSchedule");
  REQUIRE(sched_exp != nullptr);
  REQUIRE(sched_exp->implemented);
  REQUIRE(sched_exp->hle_id != 0U);

  auto ctx = fx.MakeCtx({code_va, out_va, 0U, out_handle_va});
  fx.ks.hle_dispatcher().DispatchExternCall(
      &ctx, HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(sched_exp->hle_id));
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == xam::x_error_success);

  // Wait for XAM task to finish WHILE DpcDispatcher is STILL blocked!
  for (int i = 0; i < 200 && fx.mem.Read<std::uint32_t>(out_va + 8U) == 0U; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 8U) == 1U);
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 0U) == 0U);  // dpc_active == 0
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 4U) == 0U);  // PASSIVE_LEVEL (IRQL == 0)

  // CompleteOverlapped called on an active XThread queues completion_routine as a user APC on
  // that submitting thread (never on DpcDispatcher).
  const std::uint32_t ov_va = fx.scratch + 0x880U;
  const std::uint32_t apc_out_va = fx.scratch + 0x8C0U;
  fx.mem.ZeroGuest(ov_va, sizeof(xam::GuestXamOverlapped));
  fx.mem.Write<std::uint32_t>(apc_out_va, 0U);
  const std::uint32_t apc_code_va = code_va + 0x100U;
  // Completion routine(r3=result, r4=length, r5=overlapped): writes r4 (length) to apc_out_va.
  const std::uint32_t comp_prog[] = {
      PpcAddis(7U, 0U, static_cast<std::int16_t>(apc_out_va >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(apc_out_va & 0xFFFFU)),
      PpcStw(4U, 7U, 0),
      ppc_blr,
  };
  WriteGuestWords(fx.mem, apc_code_va, comp_prog);
  fx.mem.Write<std::uint32_t>(
      ov_va + static_cast<std::uint32_t>(offsetof(xam::GuestXamOverlapped, completion_routine)),
      apc_code_va);

  std::atomic<std::uint32_t> delay_status{0xDEADU};
  auto submitter = MakeObject<XHostThread>(
      &fx.ks, "test-overlapped-submitter", [&](XHostThread& self) -> std::uint32_t {
        xam::CompleteOverlapped(fx.ks, ov_va, xam::x_error_success, 0U, 0x777U);
        // Must NOT have run yet before alertable wait!
        CHECK(fx.mem.Read<std::uint32_t>(apc_out_va) == 0U);
        delay_status.store(self.DelayExecution(/*alertable=*/true, 0), std::memory_order_release);
        return 0U;
      });
  REQUIRE(submitter->Create(/*register_in_kernel=*/true));
  submitter->Join();
  CHECK(delay_status.load() == x_status_user_apc);
  CHECK(fx.mem.Read<std::uint32_t>(apc_out_va) == 0x777U);

  release_dpc->set_value();

  // CRIT-03: XamAlloc OOM must return sign-extended 64-bit HRESULT (0xFFFFFFFF8007000E).
  const ExportEntry* alloc_exp = fx.ks.export_resolver().FindExportByName("xam.xex", "XamAlloc");
  REQUIRE(alloc_exp != nullptr);
  REQUIRE(alloc_exp->implemented);
  REQUIRE(alloc_exp->hle_id != 0U);
  const std::uint32_t alloc_out_va = fx.scratch + 0x860U;
  auto actx = fx.MakeCtx({0U, 0x40000000U, alloc_out_va});  // 1 GiB > 16 MiB kernel heap -> OOM
  fx.ks.hle_dispatcher().DispatchExternCall(
      &actx,
      HleThunkDispatcher::hle_extern_id_base | static_cast<std::uint64_t>(alloc_exp->hle_id));
  CHECK(actx.r[3] == SignExtendStatus(0x8007000EU));

  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE("BUG-13: KeEnterCriticalRegion / KeLeaveCriticalRegion gates DeliverPendingApcs",
          "[kernel][hardening][apc]") {
  SyncHardeningFixture fx(/*init_backend=*/false, /*register_xam=*/false);

  std::atomic<bool> apc_ran{false};
  std::atomic<std::int32_t> depth_inside{-1};
  std::atomic<std::int32_t> depth_after{-1};
  std::atomic<std::size_t> delivered_inside{99U};
  std::atomic<std::uint32_t> status_inside{0xDEADU};
  std::atomic<std::uint32_t> status_after{0xDEADU};

  auto worker = MakeObject<XHostThread>(
      &fx.ks, "bug13-crit-region-apc", [&](XHostThread& self) -> std::uint32_t {
        auto ctx = fx.MakeCtx({});
        KeEnterCriticalRegion(fx.ks, ctx);
        depth_inside.store(self.apc_disable_count(), std::memory_order_release);

        self.EnqueueHostApc([&]() { apc_ran.store(true, std::memory_order_release); });
        delivered_inside.store(self.DeliverPendingApcs(), std::memory_order_release);
        status_inside.store(self.DelayExecution(/*alertable=*/true, 0), std::memory_order_release);
        CHECK_FALSE(self.TestAlert());
        CHECK_FALSE(apc_ran.load(std::memory_order_acquire));

        KeLeaveCriticalRegion(fx.ks, ctx);
        depth_after.store(self.apc_disable_count(), std::memory_order_release);
        status_after.store(self.DelayExecution(/*alertable=*/true, 0), std::memory_order_release);
        return 0U;
      });
  REQUIRE(worker->Create(/*register_in_kernel=*/true));
  worker->Join();

  CHECK(depth_inside.load() == 1);
  CHECK(delivered_inside.load() == 0U);
  CHECK(status_inside.load() == x_status_success);
  CHECK(depth_after.load() == 0);
  CHECK(status_after.load() == x_status_user_apc);
  CHECK(apc_ran.load());
}
