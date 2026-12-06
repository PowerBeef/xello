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
#include "xello/kernel/xfile.h"
#include "xello/kernel/xmutant.h"
#include "xello/kernel/xsemaphore.h"
#include "xello/kernel/xthread.h"
#include "xello/kernel/xtimer.h"
#include "xello/memory/memory.h"
#include "xello/vfs/host_path_device.h"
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

TEST_CASE(
    "P2-4: NtSignalAndWaitForSingleObjectEx is atomic against concurrent Pulse() and kernel APCs",
    "[kernel][hardening][p2-4]") {
  SyncHardeningFixture fx(/*init_backend=*/false, /*register_xam=*/false);

  auto req_ev = MakeObject<XEvent>(&fx.ks);
  auto ack_ev = MakeObject<XEvent>(&fx.ks);
  REQUIRE(req_ev->Initialize(EventType::kSynchronizationEvent, /*initial_state=*/false));
  REQUIRE(ack_ev->Initialize(EventType::kSynchronizationEvent, /*initial_state=*/false));

  std::uint32_t req_h = x_invalid_handle_value;
  std::uint32_t ack_h = x_invalid_handle_value;
  REQUIRE(fx.ks.object_table().AddHandle(req_ev, &req_h) == x_status_success);
  REQUIRE(fx.ks.object_table().AddHandle(ack_ev, &ack_h) == x_status_success);

  // Relative 250 ms timeout in NT 100-ns units so any lost Pulse() fails fast instead of hanging.
  const std::uint32_t timeout_va = fx.scratch + 0x900U;
  fx.mem.Write<std::uint64_t>(timeout_va, static_cast<std::uint64_t>(-2'500'000LL));

  constexpr int k_iterations = 150;
  std::atomic<int> kernel_apcs_delivered{0};
  std::atomic<int> timeouts_seen{0};
  std::atomic<bool> responder_ready{false};

  auto responder = MakeObject<XHostThread>(
      &fx.ks, "p24-pulse-responder", [&](XHostThread& /*self*/) -> std::uint32_t {
        responder_ready.store(true, std::memory_order_release);
        for (int i = 0; i < k_iterations; ++i) {
          if (req_ev->Wait(2'000'000'000ULL, /*alertable=*/false) != x_status_wait_0) {
            return 1U;
          }
          // Immediate Pulse() races directly with SignalAndWait's kernel APC delivery!
          auto pctx = fx.MakeCtx({ack_h, 0U});
          NtPulseEvent(fx.ks, pctx);
        }
        return 0U;
      });
  REQUIRE(responder->Create(/*register_in_kernel=*/true));
  while (!responder_ready.load(std::memory_order_acquire)) {
    std::this_thread::yield();
  }

  auto requester = MakeObject<XHostThread>(
      &fx.ks, "p24-signal-and-waiter", [&](XHostThread& self) -> std::uint32_t {
        for (int i = 0; i < k_iterations; ++i) {
          // Queue a kernel APC right before SignalAndWait to force WaitMultipleLocked to unlock
          // WaitCoordinator::mutex() while the woken responder calls NtPulseEvent(ack_h)!
          self.EnqueueHostApc(
              [&]() {
                std::this_thread::yield();
                kernel_apcs_delivered.fetch_add(1, std::memory_order_relaxed);
              },
              /*apc_mode=*/0U);
          // Pass low-bit-tagged handles (handle | 1U) to verify NT handle normalization as well.
          auto sw_ctx = fx.MakeCtx({req_h | 1U, ack_h | 1U, 0U, 0U, timeout_va});
          NtSignalAndWaitForSingleObjectEx(fx.ks, sw_ctx);
          if (static_cast<std::uint32_t>(sw_ctx.r[3]) != x_status_wait_0) {
            timeouts_seen.fetch_add(1, std::memory_order_relaxed);
            break;
          }
        }
        return 0U;
      });
  REQUIRE(requester->Create(/*register_in_kernel=*/true));

  requester->Join();
  responder->Join();

  CHECK(timeouts_seen.load() == 0);
  CHECK(kernel_apcs_delivered.load() == k_iterations);

  CHECK(fx.ks.object_table().RemoveHandle(req_h) == x_status_success);
  CHECK(fx.ks.object_table().RemoveHandle(ack_h) == x_status_success);
}

TEST_CASE(
    "KRN-NEW-02: Nested ExecuteGuestCallback propagates ExTerminateThread cooperative unwind "
    "all the way out of outer XThread::Execute",
    "[kernel][hardening][sprint5]") {
  SyncHardeningFixture fx(/*init_backend=*/true);

  const ExportEntry* term_exp =
      fx.ks.export_resolver().FindExportByName("xboxkrnl.exe", "ExTerminateThread");
  const ExportEntry* delay_exp =
      fx.ks.export_resolver().FindExportByName("xboxkrnl.exe", "KeDelayExecutionThread");
  REQUIRE(term_exp != nullptr);
  REQUIRE(delay_exp != nullptr);

  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::uint32_t term_stub_va = code_va + 0x100U;
  const std::uint32_t delay_stub_va = code_va + 0x140U;
  const std::uint32_t nested_apc_va = code_va + 0x200U;
  const std::uint32_t outer_entry_va = code_va + 0x300U;
  const std::uint32_t marker_va = fx.scratch + 0xA00U;
  fx.mem.ZeroGuest(marker_va, 16U);

  const std::array<std::uint32_t, 3> term_stub = {
      PpcAddi(0U, 0U, static_cast<std::int16_t>(term_exp->hle_id)),
      0x44000002U,
      ppc_blr,
  };
  const std::array<std::uint32_t, 3> delay_stub = {
      PpcAddi(0U, 0U, static_cast<std::int16_t>(delay_exp->hle_id)),
      0x44000002U,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, term_stub_va, term_stub);
  WriteGuestWords(fx.mem, delay_stub_va, delay_stub);

  // Nested guest APC: calls ExTerminateThread(0x77); if unwind ever failed to abort, writes
  // 0xDEAD0001 into marker_va+0.
  const std::uint32_t apc_code[] = {
      0x7C0802A6U,                                                           // mflr r0
      0x90010008U,                                                           // stw r0, 8(r1)
      0x9421FFC0U,                                                           // stwu r1, -64(r1)
      PpcAddi(3U, 0U, 0x77),                                                 // li r3, 0x77
      0x48000001U | ((term_stub_va - (nested_apc_va + 16U)) & 0x03FFFFFCU),  // bl term_stub
      PpcAddis(7U, 0U, static_cast<std::int16_t>(marker_va >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(marker_va & 0xFFFFU)),
      PpcAddi(8U, 0U, 1),
      PpcStw(8U, 7U, 0),  // MUST NEVER EXECUTE!
      0x38210040U,        // addi r1, r1, 64
      0x80010008U,        // lwz r0, 8(r1)
      0x7C0803A6U,        // mtlr r0
      ppc_blr,
  };
  WriteGuestWords(fx.mem, nested_apc_va, apc_code);

  // Outer XThread entry: calls KeDelayExecutionThread(UserMode=1, Alertable=1, Interval=&zero)
  // which dispatches the nested guest APC via ExecuteGuestCallback; if outer frame failed to
  // propagate cooperative unwind, writes 0xDEAD0002 into marker_va+4!
  const std::uint32_t zero_interval_va = fx.scratch + 0xA20U;
  fx.mem.Write<std::uint64_t>(zero_interval_va, 0ULL);
  const std::uint32_t outer_code[] = {
      0x7C0802A6U,         // mflr r0
      0x90010008U,         // stw r0, 8(r1)
      0x9421FFC0U,         // stwu r1, -64(r1)
      PpcAddi(3U, 0U, 1),  // r3 = UserMode
      PpcAddi(4U, 0U, 1),  // r4 = Alertable (TRUE)
      PpcAddis(5U, 0U, static_cast<std::int16_t>(zero_interval_va >> 16U)),
      PpcOri(5U, 5U, static_cast<std::uint16_t>(zero_interval_va & 0xFFFFU)),
      0x48000001U | ((delay_stub_va - (outer_entry_va + 28U)) & 0x03FFFFFCU),  // bl delay_stub
      PpcAddis(7U, 0U, static_cast<std::int16_t>(marker_va >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(marker_va & 0xFFFFU)),
      PpcAddi(8U, 0U, 2),
      PpcStw(8U, 7U, 4),  // MUST NEVER EXECUTE!
      0x38210040U,
      0x80010008U,
      0x7C0803A6U,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, outer_entry_va, outer_code);

  REQUIRE(fx.ks.ResolveAndCompileGuestFunction(term_stub_va) != nullptr);
  REQUIRE(fx.ks.ResolveAndCompileGuestFunction(delay_stub_va) != nullptr);
  REQUIRE(fx.ks.ResolveAndCompileGuestFunction(nested_apc_va) != nullptr);
  REQUIRE(fx.ks.ResolveAndCompileGuestFunction(outer_entry_va) != nullptr);

  auto thr = MakeObject<XThread>(&fx.ks, XThreadCreateParams{
                                             .creation_flags = x_create_suspended,
                                             .start_address = outer_entry_va,
                                             .name = "nested-unwind-thr",
                                         });
  REQUIRE(thr->Create(/*register_in_kernel=*/true));

  const std::uint32_t kapc_va = fx.scratch + 0xA40U;
  auto ctx = fx.MakeCtx({kapc_va, thr->kthread_guest_addr(), 0U, 0U, nested_apc_va, 1U, 0U});
  KeInitializeApc(fx.ks, ctx);
  ctx = fx.MakeCtx({kapc_va, 0U, 0U, 0U});
  KeInsertQueueApc(fx.ks, ctx);
  REQUIRE(ctx.r[3] == 1ULL);

  std::uint32_t prev_suspend = 0U;
  REQUIRE(thr->Resume(&prev_suspend) == x_status_success);
  CHECK(thr->Wait(2'000'000'000ULL, /*alertable=*/false) == x_status_success);
  thr->Join();

  CHECK(thr->exit_code() == 0x77U);
  CHECK(fx.mem.Read<std::uint32_t>(marker_va + 0U) == 0U);
  CHECK(fx.mem.Read<std::uint32_t>(marker_va + 4U) == 0U);
  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE(
    "KRN-NEW-03: Overlapped NtReadFile posts IoCompletion, honors low-bit suppression, and "
    "delivers I/O APCs on submitting thread",
    "[kernel][hardening][sprint5]") {
  SyncHardeningFixture fx(/*init_backend=*/false);

  std::error_code ec;
  const auto tmp_dir = std::filesystem::temp_directory_path(ec) / "xello_krn_new_03_iocp";
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);
  {
    FILE* fp = std::fopen((tmp_dir / "stream.bin").string().c_str(), "wb");
    REQUIRE(fp != nullptr);
    const char payload[] = "0123456789ABCDEF";
    REQUIRE(std::fwrite(payload, 1U, 16U, fp) == 16U);
    std::fclose(fp);
  }
  auto host_dev = std::make_unique<xello::vfs::HostPathDevice>(R"(\Device\Krn03)", tmp_dir,
                                                               /*read_only=*/true);
  REQUIRE(fx.vfs.MountDevice(R"(\Device\Krn03)", std::move(host_dev)) ==
          xello::vfs::VfsStatus::kSuccess);

  // Open WITHOUT SYNCHRONOUS_IO flags (`options = 0`) so `!xfile->is_sync()`.
  const std::uint32_t path_str_va = fx.scratch + 0x100U;
  const std::uint32_t ansi_va = fx.scratch + 0x140U;
  const std::uint32_t oa_va = fx.scratch + 0x160U;
  const std::uint32_t iosb_va = fx.scratch + 0x180U;
  const std::uint32_t out_fh_va = fx.scratch + 0x190U;
  const std::uint32_t out_port_va = fx.scratch + 0x194U;
  const std::uint32_t out_ev_va = fx.scratch + 0x198U;
  const std::uint32_t comp_info_va = fx.scratch + 0x1A0U;
  const std::uint32_t off_va = fx.scratch + 0x1B0U;
  const std::uint32_t read_buf_va = fx.scratch + 0x200U;

  constexpr std::string_view k_path = R"(\Device\Krn03\stream.bin)";
  (void)WriteGuestString(fx.mem, path_str_va, k_path, 64U);
  fx.mem.Write<std::uint16_t>(ansi_va + 0U, static_cast<std::uint16_t>(k_path.size()));
  fx.mem.Write<std::uint16_t>(ansi_va + 2U, 64U);
  fx.mem.Write<std::uint32_t>(ansi_va + 4U, path_str_va);
  fx.mem.Write<std::uint32_t>(oa_va + 0U, 0U);
  fx.mem.Write<std::uint32_t>(oa_va + 4U, ansi_va);
  fx.mem.Write<std::uint32_t>(oa_va + 8U, 0x40U);

  auto ctx = fx.MakeCtx({out_fh_va, 0x80000000U, oa_va, iosb_va, 0U, 0x80U, 7U, 1U, 0U});
  NtCreateFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto fh = fx.mem.Read<std::uint32_t>(out_fh_va);
  auto xfile = fx.ks.object_table().LookupObject<XFile>(fh);
  REQUIRE(xfile != nullptr);
  CHECK_FALSE(xfile->is_sync());

  // Create IoCompletion port and bind via NtSetInformationFile(FileCompletionInformation = 30).
  ctx = fx.MakeCtx({out_port_va, 0U, 0U, 0U});
  NtCreateIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto port_h = fx.mem.Read<std::uint32_t>(out_port_va);

  fx.mem.Write<std::uint32_t>(comp_info_va + 0U, port_h);
  fx.mem.Write<std::uint32_t>(comp_info_va + 4U, 0xABCD1234U);  // CompletionKey
  ctx = fx.MakeCtx({fh, iosb_va, comp_info_va, 8U, 30U});
  NtSetInformationFile(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);

  ctx = fx.MakeCtx({out_ev_va, 0U, 0U, 0U});
  NtCreateEvent(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  const auto ev_h = fx.mem.Read<std::uint32_t>(out_ev_va);
  auto ev_obj = fx.ks.object_table().LookupObject<XEvent>(ev_h);
  REQUIRE(ev_obj != nullptr);

  // 1. Overlapped read WITHOUT low-bit suppression -> posts packet to IoCompletion port AND signals
  //    both hEvent and FILE_OBJECT.Event!
  fx.mem.Write<std::uint64_t>(off_va, 0ULL);
  fx.mem.ZeroGuest(read_buf_va, 32U);
  ctx = fx.MakeCtx({fh, ev_h, 0U, 0xCAFE0001U, iosb_va, read_buf_va, 8U, off_va});
  NtReadFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_pending);

  const std::uint32_t out_key_va = fx.scratch + 0x240U;
  const std::uint32_t out_ctx_va = fx.scratch + 0x244U;
  const std::uint32_t out_iosb_va = fx.scratch + 0x248U;
  const std::uint32_t timeout_va = fx.scratch + 0x258U;
  fx.mem.Write<std::uint64_t>(timeout_va, static_cast<std::uint64_t>(-20'000'000LL));  // 2s
  ctx = fx.MakeCtx({port_h, out_key_va, out_ctx_va, out_iosb_va, timeout_va});
  NtRemoveIoCompletion(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(out_key_va) == 0xABCD1234U);
  CHECK(fx.mem.Read<std::uint32_t>(out_ctx_va) == 0xCAFE0001U);
  CHECK(fx.mem.Read<std::uint32_t>(out_iosb_va + 0U) == x_status_success);
  CHECK(fx.mem.Read<std::uint32_t>(out_iosb_va + 4U) == 8U);
  CHECK(ev_obj->IsSignaled());
  CHECK(xfile->IsSignaled());
  CHECK(ReadGuestString(fx.mem, read_buf_va, 9U) == "01234567");

  // 2. Overlapped read WITH `(ev_h | 1U)` -> signals ev_obj, SUPPRESSES IoCompletion port packet!
  (void)ev_obj->Reset();
  fx.mem.Write<std::uint64_t>(off_va, 8ULL);
  ctx = fx.MakeCtx({fh, ev_h | 1U, 0U, 0xCAFE0002U, iosb_va, read_buf_va + 8U, 8U, off_va});
  NtReadFile(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_pending);
  CHECK(ev_obj->Wait(2'000'000'000ULL, /*alertable=*/false) == x_status_wait_0);
  CHECK(ReadGuestString(fx.mem, read_buf_va, 17U) == "0123456789ABCDEF");

  // Zero-timeout poll on port_h must return STATUS_TIMEOUT (packet was suppressed).
  fx.mem.Write<std::uint64_t>(timeout_va, 0ULL);
  ctx = fx.MakeCtx({port_h, out_key_va, out_ctx_va, out_iosb_va, timeout_va});
  NtRemoveIoCompletion(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_timeout);

  ctx = fx.MakeCtx({fh});
  NtClose(fx.ks, ctx);
  ctx = fx.MakeCtx({port_h});
  NtClose(fx.ks, ctx);
  ctx = fx.MakeCtx({ev_h});
  NtClose(fx.ks, ctx);
  (void)fx.vfs.UnmountDevice(R"(\Device\Krn03)");
  std::filesystem::remove_all(tmp_dir, ec);
}

TEST_CASE(
    "KRN-NEW-04: Special Kernel APC delivers inside KeEnterCriticalRegion and DeliverPendingApcs "
    "dequeues one KAPC per iteration so APC #1 can remove APC #2",
    "[kernel][hardening][sprint5]") {
  SyncHardeningFixture fx(/*init_backend=*/true);

  const ExportEntry* rem_exp =
      fx.ks.export_resolver().FindExportByName("xboxkrnl.exe", "KeRemoveQueueApc");
  REQUIRE(rem_exp != nullptr);

  const std::uint32_t code_va =
      fx.mem.AllocateVirtual(0x4000U, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite);
  REQUIRE(code_va != 0U);
  const std::uint32_t rem_stub_va = code_va + 0x100U;
  const std::uint32_t special_krn_va = code_va + 0x140U;
  const std::uint32_t apc1_kernel_va = code_va + 0x200U;
  const std::uint32_t apc2_normal_va = code_va + 0x300U;
  const std::uint32_t out_va = fx.scratch + 0xB00U;
  fx.mem.ZeroGuest(out_va, 32U);

  const std::array<std::uint32_t, 3> rem_stub = {
      PpcAddi(0U, 0U, static_cast<std::int16_t>(rem_exp->hle_id)),
      0x44000002U,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, rem_stub_va, rem_stub);

  // Special Kernel APC kernel_routine: writes 0x55EC1A10 into out_va+0.
  const std::uint32_t special_code[] = {
      PpcAddis(7U, 0U, static_cast<std::int16_t>(out_va >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(out_va & 0xFFFFU)),
      PpcAddis(8U, 0U, 0x55EC),
      PpcOri(8U, 8U, 0x1A10U),
      PpcStw(8U, 7U, 0),
      ppc_blr,
  };
  WriteGuestWords(fx.mem, special_krn_va, special_code);

  const std::uint32_t apc1_struct_va = fx.scratch + 0xB40U;
  const std::uint32_t apc2_struct_va = fx.scratch + 0xB80U;
  const std::uint32_t special_struct_va = fx.scratch + 0xBC0U;

  // APC #1 kernel_routine: calls KeRemoveQueueApc(apc2_struct_va) and stores return value at
  // out_va+4! Because DeliverPendingApcs pops ONLY APC #1 before unlocking, APC #2 is STILL queued
  // with enqueued==1 and MUST be removed before it can execute!
  const std::uint32_t apc1_code[] = {
      0x7C0802A6U,
      0x90010008U,
      0x9421FFC0U,
      PpcAddis(3U, 0U, static_cast<std::int16_t>(apc2_struct_va >> 16U)),
      PpcOri(3U, 3U, static_cast<std::uint16_t>(apc2_struct_va & 0xFFFFU)),
      0x48000001U | ((rem_stub_va - (apc1_kernel_va + 20U)) & 0x03FFFFFCU),
      PpcAddis(7U, 0U, static_cast<std::int16_t>(out_va >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(out_va & 0xFFFFU)),
      PpcStw(3U, 7U, 4),
      0x38210040U,
      0x80010008U,
      0x7C0803A6U,
      ppc_blr,
  };
  WriteGuestWords(fx.mem, apc1_kernel_va, apc1_code);

  // APC #2 normal_routine: writes 0xBAD00002 to out_va+8 (MUST NEVER RUN!).
  const std::uint32_t apc2_code[] = {
      PpcAddis(7U, 0U, static_cast<std::int16_t>(out_va >> 16U)),
      PpcOri(7U, 7U, static_cast<std::uint16_t>(out_va & 0xFFFFU)),
      PpcAddi(8U, 0U, 2),
      PpcStw(8U, 7U, 8),
      ppc_blr,
  };
  WriteGuestWords(fx.mem, apc2_normal_va, apc2_code);

  REQUIRE(fx.ks.ResolveAndCompileGuestFunction(rem_stub_va) != nullptr);
  REQUIRE(fx.ks.ResolveAndCompileGuestFunction(special_krn_va) != nullptr);
  REQUIRE(fx.ks.ResolveAndCompileGuestFunction(apc1_kernel_va) != nullptr);
  REQUIRE(fx.ks.ResolveAndCompileGuestFunction(apc2_normal_va) != nullptr);

  auto worker =
      MakeObject<XHostThread>(&fx.ks, "krn-new-04-thr", [&](XHostThread& self) -> std::uint32_t {
        auto ctx = fx.MakeCtx({});

        // 1. Inside KeEnterGuardedRegion: even Special Kernel APC is blocked!
        self.EnterGuardedRegion();
        ctx = fx.MakeCtx(
            {special_struct_va, self.kthread_guest_addr(), special_krn_va, 0U, 0U, 0U, 0U});
        KeInitializeApc(fx.ks, ctx);
        ctx = fx.MakeCtx({special_struct_va, 0U, 0U, 0U});
        KeInsertQueueApc(fx.ks, ctx);
        CHECK(self.DeliverPendingApcs(/*include_user_apcs=*/true) == 0U);
        CHECK(fx.mem.Read<std::uint32_t>(out_va + 0U) == 0U);

        // 2. LeaveGuardedRegion, EnterCriticalRegion: Special Kernel APC (apc_mode=0, routine=0)
        //    MUST deliver inside CriticalRegion, while Normal Kernel APC (apc2, routine != 0) is
        //    gated!
        KeEnterCriticalRegion(fx.ks, ctx);
        ctx = fx.MakeCtx({apc2_struct_va, self.kthread_guest_addr(), special_krn_va, 0U,
                          apc2_normal_va, 0U, 0U});
        KeInitializeApc(fx.ks, ctx);
        ctx = fx.MakeCtx({apc2_struct_va, 0U, 0U, 0U});
        KeInsertQueueApc(fx.ks, ctx);

        self.LeaveGuardedRegion();
        CHECK(fx.mem.Read<std::uint32_t>(out_va + 0U) == 0x55EC1A10U);
        // Normal Kernel APC (apc2) MUST still be queued (`enqueued == 1`) while inside
        // CriticalRegion!
        CHECK(fx.mem.Read<std::uint8_t>(apc2_struct_va + offsetof(GuestKeApc, enqueued)) == 1U);
        CHECK(fx.mem.Read<std::uint32_t>(out_va + 8U) == 0U);

        // Remove apc2 cleanly, then test one-by-one dequeue order (apc1 removes apc2!).
        ctx = fx.MakeCtx({apc2_struct_va});
        KeRemoveQueueApc(fx.ks, ctx);
        CHECK(ctx.r[3] == 1ULL);

        ctx =
            fx.MakeCtx({apc1_struct_va, self.kthread_guest_addr(), apc1_kernel_va, 0U, 0U, 0U, 0U});
        KeInitializeApc(fx.ks, ctx);
        ctx = fx.MakeCtx({apc1_struct_va, 0U, 0U, 0U});
        KeInsertQueueApc(fx.ks, ctx);
        ctx = fx.MakeCtx({apc2_struct_va, 0U, 0U, 0U});
        KeInsertQueueApc(fx.ks, ctx);

        KeLeaveCriticalRegion(fx.ks, ctx);
        (void)self.DeliverPendingApcs(/*include_user_apcs=*/true);
        return 0U;
      });
  REQUIRE(worker->Create(/*register_in_kernel=*/true));
  worker->Join();

  CHECK(fx.mem.Read<std::uint32_t>(out_va + 0U) == 0x55EC1A10U);
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 4U) == 1U);  // KeRemoveQueueApc(apc2) succeeded!
  CHECK(fx.mem.Read<std::uint32_t>(out_va + 8U) == 0U);  // apc2 never executed!
  CHECK(fx.mem.Read<std::uint8_t>(apc2_struct_va + offsetof(GuestKeApc, enqueued)) == 0U);
  (void)fx.mem.Deallocate(code_va);
}

TEST_CASE(
    "Sprint 6 Track 3: Lock-free RtlCriticalSection guest invariants, zero-init, unaligned "
    "fallback, and selective waiter cancellation",
    "[kernel][hardening][sync][sprint6]") {
  SyncHardeningFixture fx;
  const std::uint32_t main_tid = XObject::CurrentWaiterThreadId();

  // 1. Exact NT/Xenon guest-visible field invariants across init -> enter -> recursive -> leave.
  const std::uint32_t cs_va = fx.scratch + 0xC00U;
  auto ctx = fx.MakeCtx({cs_va});
  RtlInitializeCriticalSection(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint8_t>(cs_va + offsetof(GuestDispatcherHeader, type)) == 1U);
  CHECK(fx.mem.Read<std::uint8_t>(cs_va + offsetof(GuestDispatcherHeader, size)) == 4U);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, recursion_count))) == 0);
  CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) == 0U);

  ctx = fx.MakeCtx({cs_va});
  RtlEnterCriticalSection(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == 0);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, recursion_count))) == 1);
  CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) ==
        main_tid);

  // Recursive Enter + Recursive TryEnter.
  ctx = fx.MakeCtx({cs_va});
  RtlEnterCriticalSection(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == 1);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, recursion_count))) == 2);

  ctx = fx.MakeCtx({cs_va});
  RtlTryEnterCriticalSection(fx.ks, ctx);
  CHECK(ctx.r[3] == 1ULL);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == 2);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, recursion_count))) == 3);

  // Non-owner RtlTryEnterCriticalSection from another thread must fail without disturbing
  // ownership. Authentic Xbox 360 / NT RtlLeaveCriticalSection decrements RecursionCount even from
  // a different thread (used by worker-pool group locks). Verify recursive cross-thread leave
  // decrements 3 -> 2 while keeping ownership, and leaving an unlocked CS remains a safe no-op.
  std::atomic<bool> other_try_failed{false};
  std::thread non_owner([&]() {
    auto octx = fx.MakeCtx({cs_va});
    RtlTryEnterCriticalSection(fx.ks, octx);
    other_try_failed.store(octx.r[3] == 0ULL, std::memory_order_release);
    octx = fx.MakeCtx({cs_va});
    RtlLeaveCriticalSection(fx.ks, octx);
  });
  non_owner.join();
  CHECK(other_try_failed.load(std::memory_order_acquire));
  CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) ==
        main_tid);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == 1);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, recursion_count))) == 2);

  // Unwind the remaining 2 levels cleanly back to lock_count == -1.
  for (int rem = 1; rem >= 0; --rem) {
    ctx = fx.MakeCtx({cs_va});
    RtlLeaveCriticalSection(fx.ks, ctx);
    CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
    CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
              cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == (rem == 0 ? -1 : rem - 1));
    CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
              cs_va + offsetof(GuestRtlCriticalSection, recursion_count))) == rem);
    CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) ==
          (rem == 0 ? 0U : main_tid));
  }

  // Extra RtlLeaveCriticalSection on an already-unlocked CS must remain a safe no-op.
  ctx = fx.MakeCtx({cs_va});
  RtlLeaveCriticalSection(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, recursion_count))) == 0);
  CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) == 0U);

  // 2. Zero-filled uninitialized guest RTL_CRITICAL_SECTION (never called RtlInitialize*):
  //    both RtlEnterCriticalSection and RtlTryEnterCriticalSection must auto-init safely without
  //    racing or breaking mutual exclusion.
  const std::uint32_t zero_cs_va = fx.scratch + 0xC40U;
  fx.mem.ZeroGuest(zero_cs_va, sizeof(GuestRtlCriticalSection));
  std::uint64_t zero_cs_counter = 0ULL;
  std::vector<std::thread> zero_threads;
  zero_threads.reserve(4U);
  for (int t = 0; t < 4; ++t) {
    zero_threads.emplace_back([&, t]() {
      for (int i = 0; i < 200; ++i) {
        auto tctx = fx.MakeCtx({zero_cs_va});
        if (((i + t) % 2) == 0) {
          RtlTryEnterCriticalSection(fx.ks, tctx);
          if (tctx.r[3] == 0ULL) {
            tctx = fx.MakeCtx({zero_cs_va});
            RtlEnterCriticalSection(fx.ks, tctx);
          }
        } else {
          RtlEnterCriticalSection(fx.ks, tctx);
        }
        ++zero_cs_counter;
        tctx = fx.MakeCtx({zero_cs_va});
        RtlLeaveCriticalSection(fx.ks, tctx);
      }
    });
  }
  for (auto& thr : zero_threads) {
    thr.join();
  }
  CHECK(zero_cs_counter == 800ULL);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            zero_cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
  CHECK(fx.mem.Read<std::uint32_t>(zero_cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) ==
        0U);

  // 3. Statically-initialized struct with lock_count == -1 and header.type == 0.
  const std::uint32_t static_cs_va = fx.scratch + 0xC80U;
  fx.mem.ZeroGuest(static_cs_va, sizeof(GuestRtlCriticalSection));
  fx.mem.Write<std::uint32_t>(static_cs_va + offsetof(GuestRtlCriticalSection, lock_count),
                              0xFFFFFFFFU);
  ctx = fx.MakeCtx({static_cs_va});
  RtlEnterCriticalSection(fx.ks, ctx);
  CHECK(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  CHECK(fx.mem.Read<std::uint8_t>(static_cs_va + offsetof(GuestDispatcherHeader, type)) == 1U);
  CHECK(fx.mem.Read<std::uint32_t>(static_cs_va +
                                   offsetof(GuestRtlCriticalSection, owning_thread)) == main_tid);
  ctx = fx.MakeCtx({static_cs_va});
  RtlLeaveCriticalSection(fx.ks, ctx);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            static_cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);

  // 4. Unaligned cs_ptr falls back cleanly to locked host path without UB.
  const std::uint32_t unaligned_cs_va = fx.scratch + 0xCC2U;
  ctx = fx.MakeCtx({unaligned_cs_va});
  RtlInitializeCriticalSection(fx.ks, ctx);
  REQUIRE(static_cast<std::uint32_t>(ctx.r[3]) == x_status_success);
  std::uint64_t unaligned_sum = 0ULL;
  std::thread unaligned_worker([&]() {
    for (int i = 0; i < 200; ++i) {
      auto wctx = fx.MakeCtx({unaligned_cs_va});
      RtlEnterCriticalSection(fx.ks, wctx);
      ++unaligned_sum;
      wctx = fx.MakeCtx({unaligned_cs_va});
      RtlLeaveCriticalSection(fx.ks, wctx);
    }
  });
  for (int i = 0; i < 200; ++i) {
    ctx = fx.MakeCtx({unaligned_cs_va});
    RtlEnterCriticalSection(fx.ks, ctx);
    ++unaligned_sum;
    ctx = fx.MakeCtx({unaligned_cs_va});
    RtlLeaveCriticalSection(fx.ks, ctx);
  }
  unaligned_worker.join();
  CHECK(unaligned_sum == 400ULL);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            unaligned_cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);

  // 5. Selective single-thread termination while two waiters block on the same CS:
  //    terminating waiter #1 must return STATUS_CANCELLED and decrement lock_count without leaving
  //    an orphan wakeup token or starving waiter #2!
  const std::uint32_t cancel_cs_va = fx.scratch + 0xD00U;
  ctx = fx.MakeCtx({cancel_cs_va});
  RtlInitializeCriticalSection(fx.ks, ctx);
  ctx = fx.MakeCtx({cancel_cs_va});
  RtlEnterCriticalSection(fx.ks, ctx);  // Main holds CS (lock_count == 0).

  std::atomic<std::uint64_t> w1_status{0ULL};
  std::atomic<std::uint64_t> w2_status{0xDEADULL};
  std::atomic<bool> w2_saw_clean_fields{false};

  auto w1 = MakeObject<XHostThread>(&fx.ks, "cs-cancel-w1", [&](XHostThread& /*self*/) {
    auto wctx = fx.MakeCtx({cancel_cs_va});
    RtlEnterCriticalSection(fx.ks, wctx);
    w1_status.store(wctx.r[3], std::memory_order_release);
    return 0U;
  });
  auto w2 = MakeObject<XHostThread>(&fx.ks, "cs-cancel-w2", [&](XHostThread& self) {
    auto wctx = fx.MakeCtx({cancel_cs_va});
    RtlEnterCriticalSection(fx.ks, wctx);
    w2_status.store(wctx.r[3], std::memory_order_release);
    if (static_cast<std::uint32_t>(wctx.r[3]) == x_status_success) {
      const auto lc = static_cast<std::int32_t>(
          fx.mem.Read<std::uint32_t>(cancel_cs_va + offsetof(GuestRtlCriticalSection, lock_count)));
      const auto rec = static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
          cancel_cs_va + offsetof(GuestRtlCriticalSection, recursion_count)));
      const auto own = fx.mem.Read<std::uint32_t>(cancel_cs_va +
                                                  offsetof(GuestRtlCriticalSection, owning_thread));
      // `[S6-KRN-02]`: OwningThread holds guest PKTHREAD (`kthread_guest_addr()`), not numeric TID.
      w2_saw_clean_fields.store(lc == 0 && rec == 1 && self.kthread_guest_addr() != 0U &&
                                    own == self.kthread_guest_addr(),
                                std::memory_order_release);
      wctx = fx.MakeCtx({cancel_cs_va});
      RtlLeaveCriticalSection(fx.ks, wctx);
    }
    return 0U;
  });
  REQUIRE(w1->Create(/*register_in_kernel=*/true));
  REQUIRE(w2->Create(/*register_in_kernel=*/true));

  // Wait until both waiters have incremented lock_count to 2 (1 owner + 2 waiters => 2).
  for (int spin = 0; spin < 500; ++spin) {
    const auto lc = static_cast<std::int32_t>(
        fx.mem.Read<std::uint32_t>(cancel_cs_va + offsetof(GuestRtlCriticalSection, lock_count)));
    if (lc == 2) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cancel_cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == 2);

  // Terminate ONLY w1 -> w1 wakes with STATUS_CANCELLED and lock_count drops cleanly to 1.
  w1->Terminate(0U);
  w1->Join();
  CHECK(w1_status.load(std::memory_order_acquire) == SignExtendStatus(x_status_cancelled));
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cancel_cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == 1);

  // Main leaves -> w2 wakes cleanly, observes exact guest fields, and releases back to -1.
  ctx = fx.MakeCtx({cancel_cs_va});
  RtlLeaveCriticalSection(fx.ks, ctx);
  w2->Join();
  CHECK(static_cast<std::uint32_t>(w2_status.load(std::memory_order_acquire)) == x_status_success);
  CHECK(w2_saw_clean_fields.load(std::memory_order_acquire));
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cancel_cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
  CHECK(fx.mem.Read<std::uint32_t>(cancel_cs_va +
                                   offsetof(GuestRtlCriticalSection, owning_thread)) == 0U);
}

TEST_CASE(
    "Sprint 6 Track 3: 6-thread high-contention recursive + TryEnter stress & >1M uncontended "
    "throughput",
    "[kernel][hardening][sync][sprint6]") {
  SyncHardeningFixture fx;

  // 1. 6-thread high-contention + recursive + TryEnter mutual exclusion stress test.
  const std::uint32_t cs_va = fx.scratch + 0xD40U;
  auto init_ctx = fx.MakeCtx({cs_va});
  RtlInitializeCriticalSection(fx.ks, init_ctx);
  REQUIRE(static_cast<std::uint32_t>(init_ctx.r[3]) == x_status_success);

  constexpr int thread_count = 6;
  constexpr int iters_per_thread = 4000;
  std::uint64_t protected_total = 0ULL;
  std::uint32_t active_inside = 0U;
  std::atomic<std::uint32_t> invariant_violations{0U};
  std::atomic<bool> go{false};

  std::vector<std::thread> workers;
  workers.reserve(thread_count);
  for (int t = 0; t < thread_count; ++t) {
    workers.emplace_back([&, t]() {
      const std::uint32_t self_id = XObject::CurrentWaiterThreadId();
      auto ctx = fx.MakeCtx({cs_va});
      while (!go.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
      for (int i = 0; i < iters_per_thread; ++i) {
        const int depth = 1 + ((i + t) % 3);  // 1..3 recursive nesting levels
        bool entered = false;
        if (((i + t) % 4) == 0) {
          ctx.r[3] = cs_va;
          RtlTryEnterCriticalSection(fx.ks, ctx);
          entered = (ctx.r[3] == 1ULL);
        }
        if (!entered) {
          ctx.r[3] = cs_va;
          RtlEnterCriticalSection(fx.ks, ctx);
          if (static_cast<std::uint32_t>(ctx.r[3]) != x_status_success) {
            invariant_violations.fetch_add(1U, std::memory_order_relaxed);
            break;
          }
        }

        // Recursive re-entry via mix of Enter and TryEnter.
        for (int d = 1; d < depth; ++d) {
          ctx.r[3] = cs_va;
          if ((d % 2) == 0) {
            RtlTryEnterCriticalSection(fx.ks, ctx);
            if (ctx.r[3] != 1ULL) {
              invariant_violations.fetch_add(1U, std::memory_order_relaxed);
            }
          } else {
            RtlEnterCriticalSection(fx.ks, ctx);
            if (static_cast<std::uint32_t>(ctx.r[3]) != x_status_success) {
              invariant_violations.fetch_add(1U, std::memory_order_relaxed);
            }
          }
        }

        // Verify strict mutual exclusion and exact guest-visible fields while holding CS.
        if (active_inside != 0U) {
          invariant_violations.fetch_add(1U, std::memory_order_relaxed);
        }
        active_inside = self_id;
        protected_total += static_cast<std::uint64_t>(depth);

        const auto own =
            fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread));
        const auto rec = static_cast<std::int32_t>(
            fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, recursion_count)));
        const auto lc = static_cast<std::int32_t>(
            fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, lock_count)));
        if (own != self_id || rec != depth || lc < (depth - 1)) {
          invariant_violations.fetch_add(1U, std::memory_order_relaxed);
        }

        active_inside = 0U;
        for (int d = 0; d < depth; ++d) {
          ctx.r[3] = cs_va;
          RtlLeaveCriticalSection(fx.ks, ctx);
        }
      }
    });
  }

  go.store(true, std::memory_order_release);
  for (auto& w : workers) {
    w.join();
  }

  // Exact sum of depths across all 6 threads (depth cycles 1,2,3 every 3 iterations):
  std::uint64_t expected_total = 0ULL;
  for (int t = 0; t < thread_count; ++t) {
    for (int i = 0; i < iters_per_thread; ++i) {
      expected_total += static_cast<std::uint64_t>(1 + ((i + t) % 3));
    }
  }
  CHECK(invariant_violations.load() == 0U);
  CHECK(protected_total == expected_total);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, recursion_count))) == 0);
  CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) == 0U);

  // 2. Uncontended throughput regression test: > 1,000,000 enter+leave pairs cleanly under both
  //    Debug and ASan (models Gears of War 2 Startup_int.xxx deserialization hot loop).
  constexpr std::uint32_t throughput_pairs = 1'000'000U;
  auto fast_ctx = fx.MakeCtx({cs_va});
  const auto t0 = std::chrono::steady_clock::now();
  for (std::uint32_t i = 0U; i < throughput_pairs; ++i) {
    fast_ctx.r[3] = cs_va;
    RtlEnterCriticalSection(fx.ks, fast_ctx);
    fast_ctx.r[3] = cs_va;
    RtlLeaveCriticalSection(fx.ks, fast_ctx);
  }
  const auto elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0)
          .count();
  CHECK(static_cast<std::uint32_t>(fast_ctx.r[3]) == x_status_success);
  CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
            cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
  CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) == 0U);
  // Lock-free fast path finishes 1M enter+leave pairs well within 5s even under unoptimized ASan.
  CHECK(elapsed_ms < 5000);
}

TEST_CASE("Sprint #11 FIFO handoff prevents barging starvation and supports cross-thread CS leave",
          "[kernel][xboxkrnl][sync]") {
  SyncHardeningFixture fx;

  // 1. Critical section FIFO handoff anti-starvation (Fable II Sprint #10 regression):
  //    A tight barging loop (leave + immediate re-enter) must hand off ownership to a blocked
  //    waiter rather than starving it. Exercise both aligned fast path and unaligned fallback path.
  for (const std::uint32_t offset : {0xD80U, 0xDC2U}) {
    const std::uint32_t cs_va = fx.scratch + offset;
    auto init_ctx = fx.MakeCtx({cs_va});
    RtlInitializeCriticalSection(fx.ks, init_ctx);
    REQUIRE(static_cast<std::uint32_t>(init_ctx.r[3]) == x_status_success);

    // Hold lock recursively (depth=2) before starting the waiter so waiter deterministically parks.
    auto ctx = fx.MakeCtx({cs_va});
    RtlEnterCriticalSection(fx.ks, ctx);
    ctx = fx.MakeCtx({cs_va});
    RtlEnterCriticalSection(fx.ks, ctx);

    std::atomic<bool> waiter_started{false};
    std::atomic<bool> waiter_acquired{false};
    std::thread waiter([&]() {
      waiter_started.store(true, std::memory_order_release);
      auto wctx = fx.MakeCtx({cs_va});
      RtlEnterCriticalSection(fx.ks, wctx);
      CHECK(static_cast<std::uint32_t>(wctx.r[3]) == x_status_success);
      waiter_acquired.store(true, std::memory_order_release);
      wctx = fx.MakeCtx({cs_va});
      RtlLeaveCriticalSection(fx.ks, wctx);
    });

    while (!waiter_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    std::uint32_t barge_iters = 0U;
    constexpr std::uint32_t max_barge_iters = 200'000U;
    while (!waiter_acquired.load(std::memory_order_acquire) && barge_iters < max_barge_iters) {
      ctx = fx.MakeCtx({cs_va});
      RtlLeaveCriticalSection(fx.ks, ctx);
      ctx = fx.MakeCtx({cs_va});
      RtlLeaveCriticalSection(fx.ks, ctx);
      ctx = fx.MakeCtx({cs_va});
      RtlEnterCriticalSection(fx.ks, ctx);
      ctx = fx.MakeCtx({cs_va});
      RtlEnterCriticalSection(fx.ks, ctx);
      ++barge_iters;
    }

    ctx = fx.MakeCtx({cs_va});
    RtlLeaveCriticalSection(fx.ks, ctx);
    ctx = fx.MakeCtx({cs_va});
    RtlLeaveCriticalSection(fx.ks, ctx);
    waiter.join();

    CHECK(waiter_acquired.load(std::memory_order_acquire));
    CHECK(barge_iters < max_barge_iters);
  }

  // 2. Cross-thread RtlLeaveCriticalSection release & waiter wakeup (Midnight Club: LA worker
  //    group lock regression): Thread A enters, Thread C blocks, Thread B releases on behalf of
  //    the worker group -> Thread C wakes up and acquires ownership. Both aligned and fallback.
  for (const std::uint32_t offset : {0xE00U, 0xE42U}) {
    const std::uint32_t cs_va = fx.scratch + offset;
    auto init_ctx = fx.MakeCtx({cs_va});
    RtlInitializeCriticalSection(fx.ks, init_ctx);
    REQUIRE(static_cast<std::uint32_t>(init_ctx.r[3]) == x_status_success);

    std::atomic<bool> a_locked{false};
    std::atomic<bool> allow_a_exit{false};
    std::thread thread_a([&]() {
      auto actx = fx.MakeCtx({cs_va});
      RtlEnterCriticalSection(fx.ks, actx);
      CHECK(static_cast<std::uint32_t>(actx.r[3]) == x_status_success);
      a_locked.store(true, std::memory_order_release);
      while (!allow_a_exit.load(std::memory_order_acquire)) {
        std::this_thread::yield();
      }
    });

    while (!a_locked.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }

    std::atomic<bool> c_started{false};
    std::atomic<bool> c_acquired{false};
    std::uint32_t c_observed_owner = 0U;
    std::uint32_t c_self_id = 0U;
    std::thread thread_c([&]() {
      c_self_id = XObject::CurrentWaiterThreadId();
      c_started.store(true, std::memory_order_release);
      auto cctx = fx.MakeCtx({cs_va});
      RtlEnterCriticalSection(fx.ks, cctx);
      CHECK(static_cast<std::uint32_t>(cctx.r[3]) == x_status_success);
      c_observed_owner =
          fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread));
      c_acquired.store(true, std::memory_order_release);
      cctx = fx.MakeCtx({cs_va});
      RtlLeaveCriticalSection(fx.ks, cctx);
    });

    while (!c_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    CHECK(!c_acquired.load(std::memory_order_acquire));

    // Thread B (distinct from Thread A) releases the critical section.
    std::thread thread_b([&]() {
      auto bctx = fx.MakeCtx({cs_va});
      RtlLeaveCriticalSection(fx.ks, bctx);
      CHECK(static_cast<std::uint32_t>(bctx.r[3]) == x_status_success);
    });
    thread_b.join();
    thread_c.join();
    allow_a_exit.store(true, std::memory_order_release);
    thread_a.join();

    CHECK(c_acquired.load(std::memory_order_acquire));
    CHECK(c_observed_owner == c_self_id);
    CHECK(static_cast<std::int32_t>(fx.mem.Read<std::uint32_t>(
              cs_va + offsetof(GuestRtlCriticalSection, lock_count))) == -1);
    CHECK(fx.mem.Read<std::uint32_t>(cs_va + offsetof(GuestRtlCriticalSection, owning_thread)) ==
          0U);
  }

  // 3. ExAcquireReadWriteLockExclusive / ExReleaseReadWriteLock FIFO handoff anti-starvation.
  {
    const std::uint32_t rwl_va = fx.scratch + 0xE80U;
    auto ctx = fx.MakeCtx({rwl_va});
    ExInitializeReadWriteLock(fx.ks, ctx);
    ctx = fx.MakeCtx({rwl_va});
    ExAcquireReadWriteLockExclusive(fx.ks, ctx);

    std::atomic<bool> waiter_started{false};
    std::atomic<bool> waiter_acquired{false};
    std::thread waiter([&]() {
      waiter_started.store(true, std::memory_order_release);
      auto wctx = fx.MakeCtx({rwl_va});
      ExAcquireReadWriteLockExclusive(fx.ks, wctx);
      waiter_acquired.store(true, std::memory_order_release);
      wctx = fx.MakeCtx({rwl_va});
      ExReleaseReadWriteLock(fx.ks, wctx);
    });

    while (!waiter_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    std::uint32_t iters = 0U;
    constexpr std::uint32_t max_iters = 100'000U;
    while (!waiter_acquired.load(std::memory_order_acquire) && iters < max_iters) {
      ctx = fx.MakeCtx({rwl_va});
      ExReleaseReadWriteLock(fx.ks, ctx);
      ctx = fx.MakeCtx({rwl_va});
      ExAcquireReadWriteLockExclusive(fx.ks, ctx);
      ++iters;
    }

    ctx = fx.MakeCtx({rwl_va});
    ExReleaseReadWriteLock(fx.ks, ctx);
    waiter.join();

    CHECK(waiter_acquired.load(std::memory_order_acquire));
    CHECK(iters < max_iters);
  }

  // 4. XObject (XMutant + XSemaphore) FIFO handoff anti-starvation & timeout relay.
  {
    auto mutant = MakeObject<XMutant>(&fx.ks);
    REQUIRE(mutant->Initialize(/*initial_owner=*/true));

    std::atomic<bool> waiter_started{false};
    std::atomic<bool> waiter_acquired{false};
    std::thread waiter([&]() {
      waiter_started.store(true, std::memory_order_release);
      CHECK(mutant->Wait(std::nullopt, /*alertable=*/false) == x_status_success);
      waiter_acquired.store(true, std::memory_order_release);
      CHECK(mutant->ReleaseMutant(0U, /*abandon=*/false) == x_status_success);
    });

    while (!waiter_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    std::uint32_t iters = 0U;
    constexpr std::uint32_t max_iters = 100'000U;
    while (!waiter_acquired.load(std::memory_order_acquire) && iters < max_iters) {
      CHECK(mutant->ReleaseMutant(0U, /*abandon=*/false) == x_status_success);
      CHECK(mutant->Wait(std::nullopt, /*alertable=*/false) == x_status_success);
      ++iters;
    }
    CHECK(mutant->ReleaseMutant(0U, /*abandon=*/false) == x_status_success);
    waiter.join();

    CHECK(waiter_acquired.load(std::memory_order_acquire));
    CHECK(iters < max_iters);

    // Timeout relay: if the first waiter times out after another waiter is queued behind it,
    // releasing the semaphore must still wake the second waiter with zero lost wakeups.
    auto sem = MakeObject<XSemaphore>(&fx.ks);
    REQUIRE(sem->Initialize(/*initial_count=*/0, /*maximum_count=*/2));

    std::atomic<bool> w1_done{false};
    std::atomic<bool> w2_started{false};
    std::atomic<bool> w2_acquired{false};
    std::thread w1([&]() {
      (void)sem->Wait(15'000'000ULL, /*alertable=*/false);
      w1_done.store(true, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
    std::thread w2([&]() {
      w2_started.store(true, std::memory_order_release);
      const std::uint32_t st = sem->Wait(2'000'000'000ULL, /*alertable=*/false);
      w2_acquired.store(st == x_status_success, std::memory_order_release);
    });
    while (!w2_started.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    std::int32_t prev = -1;
    CHECK(sem->Release(1, &prev) == x_status_success);
    w1.join();
    w2.join();
    CHECK(w1_done.load(std::memory_order_acquire));
    CHECK(w2_acquired.load(std::memory_order_acquire));
  }

  // 5. Multi-waiter bounded anti-starvation fairness gate (3 queued waiters vs. 1 tight-loop
  //    100%-duty barging spinner on RtlCriticalSection — every waiter must make bounded progress).
  {
    const std::uint32_t cs_va = fx.scratch + 0xEC0U;
    auto init_ctx = fx.MakeCtx({cs_va});
    RtlInitializeCriticalSection(fx.ks, init_ctx);

    constexpr int kNumWaiters = 3;
    constexpr std::uint32_t kMinTurnsPerWaiter = 5U;
    std::array<std::atomic<std::uint32_t>, kNumWaiters> waiter_turns{};
    for (auto& c : waiter_turns) {
      c.store(0U, std::memory_order_relaxed);
    }
    std::atomic<bool> stop_barger{false};
    std::atomic<int> ready_waiters{0};

    // Hold CS initially so all 3 waiters queue before barging begins.
    auto hold_ctx = fx.MakeCtx({cs_va});
    RtlEnterCriticalSection(fx.ks, hold_ctx);

    std::vector<std::thread> waiters;
    waiters.reserve(kNumWaiters);
    for (int i = 0; i < kNumWaiters; ++i) {
      waiters.emplace_back([&, i]() {
        ready_waiters.fetch_add(1, std::memory_order_release);
        for (std::uint32_t t = 0U; t < kMinTurnsPerWaiter; ++t) {
          auto wctx = fx.MakeCtx({cs_va});
          RtlEnterCriticalSection(fx.ks, wctx);
          waiter_turns[static_cast<std::size_t>(i)].fetch_add(1U, std::memory_order_release);
          wctx = fx.MakeCtx({cs_va});
          RtlLeaveCriticalSection(fx.ks, wctx);
        }
      });
    }

    while (ready_waiters.load(std::memory_order_acquire) < kNumWaiters) {
      std::this_thread::yield();
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));

    // Tight-loop 100%-duty barger repeatedly releases & immediately re-acquires the CS.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(2000);
    while (!stop_barger.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline) {
      hold_ctx = fx.MakeCtx({cs_va});
      RtlLeaveCriticalSection(fx.ks, hold_ctx);
      hold_ctx = fx.MakeCtx({cs_va});
      RtlEnterCriticalSection(fx.ks, hold_ctx);
      bool all_done = true;
      for (const auto& c : waiter_turns) {
        if (c.load(std::memory_order_acquire) < kMinTurnsPerWaiter) {
          all_done = false;
          break;
        }
      }
      if (all_done) {
        stop_barger.store(true, std::memory_order_release);
      }
    }
    hold_ctx = fx.MakeCtx({cs_va});
    RtlLeaveCriticalSection(fx.ks, hold_ctx);

    for (auto& w : waiters) {
      w.join();
    }
    for (int i = 0; i < kNumWaiters; ++i) {
      CHECK(waiter_turns[static_cast<std::size_t>(i)].load(std::memory_order_acquire) ==
            kMinTurnsPerWaiter);
    }
    CHECK(stop_barger.load(std::memory_order_acquire));
  }
}
