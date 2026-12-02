// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/ppc/ppc_fpscr.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/object_table.h"
#include "xello/kernel/xevent.h"
#include "xello/kernel/xfile.h"
#include "xello/kernel/xmutant.h"
#include "xello/kernel/xnotify_listener.h"
#include "xello/kernel/xobject.h"
#include "xello/kernel/xsemaphore.h"
#include "xello/kernel/xthread.h"
#include "xello/kernel/xtimer.h"
#include "xello/memory/memory.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/virtual_file_system.h"

#include <array>
#include <atomic>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace xello::kernel;

// Minimal PPC64 instruction encoders for live MAP_JIT tests.
constexpr std::uint32_t PpcLwz(std::uint32_t rd, std::uint32_t ra, std::int16_t d) noexcept {
  return (32U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t PpcLbz(std::uint32_t rd, std::uint32_t ra, std::int16_t d) noexcept {
  return (34U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra, std::int16_t d) noexcept {
  return (36U << 26U) | (rs << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t PpcStwu(std::uint32_t rs, std::uint32_t ra, std::int16_t d) noexcept {
  return (37U << 26U) | (rs << 21U) | (ra << 16U) | static_cast<std::uint16_t>(d);
}
constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra, std::int16_t simm) noexcept {
  return (14U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(simm);
}
constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra, std::int16_t simm) noexcept {
  return (15U << 26U) | (rd << 21U) | (ra << 16U) | static_cast<std::uint16_t>(simm);
}
constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs, std::uint16_t uimm) noexcept {
  return (24U << 26U) | (rs << 21U) | (ra << 16U) | uimm;
}
constexpr std::uint32_t PpcAdd(std::uint32_t rd, std::uint32_t ra, std::uint32_t rb) noexcept {
  return (31U << 26U) | (rd << 21U) | (ra << 16U) | (rb << 11U) | (266U << 1U);
}
constexpr std::uint32_t PpcMflr(std::uint32_t rd) noexcept {
  return (31U << 26U) | (rd << 21U) | (8U << 16U) | (339U << 1U);
}
constexpr std::uint32_t PpcMtlr(std::uint32_t rs) noexcept {
  return (31U << 26U) | (rs << 21U) | (8U << 16U) | (467U << 1U);
}
constexpr std::uint32_t PpcMtctr(std::uint32_t rs) noexcept {
  return (31U << 26U) | (rs << 21U) | (9U << 16U) | (467U << 1U);
}
constexpr std::uint32_t ppc_bctrl = 0x4E800421U;
constexpr std::uint32_t ppc_blr = 0x4E800020U;
constexpr std::uint32_t ppc_sc = 0x44000002U;

void WriteGuestCode(xello::memory::Memory& mem, std::uint32_t base_addr,
                    std::span<const std::uint32_t> words) {
  for (std::size_t i = 0U; i < words.size(); ++i) {
    mem.Write<std::uint32_t>(base_addr + static_cast<std::uint32_t>(i * 4U), words[i]);
  }
}

class CountingObject final : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kEventQueue;

  CountingObject(KernelState* ks, std::atomic<int>* live_count, std::atomic<int>* closed_count)
      : XObject(ks, ObjectType::kEventQueue), live_count_(live_count), closed_count_(closed_count) {
    live_count_->fetch_add(1, std::memory_order_relaxed);
  }

  ~CountingObject() override { live_count_->fetch_sub(1, std::memory_order_relaxed); }

 protected:
  void OnAllHandlesClosed() override { closed_count_->fetch_add(1, std::memory_order_relaxed); }

 private:
  std::atomic<int>* live_count_ = nullptr;
  std::atomic<int>* closed_count_ = nullptr;
};

struct JitTestReport {
  std::atomic<std::uint32_t> calls{0U};
  std::atomic<std::uint32_t> fpcr_valid_calls{0U};
  std::atomic<std::uint32_t> tls_matches{0U};
  std::atomic<std::uint32_t> current_thread_matches{0U};
  std::array<std::atomic<std::uint32_t>, 6> observed_cpus{};
};

JitTestReport* g_jit_test_report = nullptr;

void TestKernelReportShim(KernelState& /*ks*/, xello::cpu::ppc::PPCContext& ctx) {
  const std::uint32_t param = ArgU32(ctx, 0U);
  const std::uint32_t kpcr_self = ArgU32(ctx, 1U);
  const std::uint32_t tls_val = ArgU32(ctx, 2U);
  const std::uint32_t cpu_idx = ArgU32(ctx, 3U);
  const std::uint32_t tid = ArgU32(ctx, 4U);

  if (g_jit_test_report != nullptr) {
    g_jit_test_report->calls.fetch_add(1U, std::memory_order_relaxed);

    // Verify GuestToHostThunk restored clean host IEEE-754 FPCR (DN=0, traps=0) before entering
    // C++ host code (H-2 invariant), and dirty FPCR below so GuestToHostThunk re-inits on return.
    const std::uint64_t fpcr = xello::cpu::ppc::PPCFPSCR::ReadHostFpcr();
    if ((fpcr & xello::cpu::ppc::arm64_fpcr_dn_bit) == 0ULL &&
        (fpcr & xello::cpu::ppc::arm64_fpcr_trap_mask) == 0ULL) {
      g_jit_test_report->fpcr_valid_calls.fetch_add(1U, std::memory_order_relaxed);
    }

    // Deliberately dirty host FPCR before returning to verify GuestToHostThunk re-initializes it.
    xello::cpu::ppc::PPCFPSCR::WriteHostFpcr(fpcr | xello::cpu::ppc::arm64_fpcr_dn_bit);

    if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
      if (cur->thread_id() == tid && cur->kpcr_guest_addr() == kpcr_self) {
        g_jit_test_report->current_thread_matches.fetch_add(1U, std::memory_order_relaxed);
      }
      if (cur->GetTlsValue(4U) == param && tls_val == param) {
        g_jit_test_report->tls_matches.fetch_add(1U, std::memory_order_relaxed);
      }
      if (cpu_idx < 6U) {
        g_jit_test_report->observed_cpus[cpu_idx].fetch_add(1U, std::memory_order_relaxed);
      }
    }
  }

  // Return deterministic checksum combining param, cpu_idx, and tid.
  const std::uint32_t checksum = (param * 31U) ^ (cpu_idx << 16U) ^ tid;
  ReturnU32(ctx, checksum);
}

void SimpleAddShim(KernelState& /*ks*/, xello::cpu::ppc::PPCContext& ctx) {
  const std::uint32_t a = ArgU32(ctx, 0U);
  const std::uint32_t b = ArgU32(ctx, 1U);
  ReturnU32(ctx, a + b);
}

}  // namespace

// ============================================================================
// 1. ObjectTable & XObject Lifecycle
// ============================================================================

TEST_CASE("ObjectTable handle lifecycle, generation reuse protection, and zero-leak Reset",
          "[kernel][core][object_table]") {
  CHECK(ToString(ObjectType::kThread) == "Thread");
  CHECK(ToString(ObjectType::kMutant) == "Mutant");
  CHECK(ToString(ObjectType::kEvent) == "Event");
  CHECK(ToString(ObjectType::kSemaphore) == "Semaphore");
  CHECK(ToString(ObjectType::kTimer) == "Timer");
  CHECK(ToString(ObjectType::kFile) == "File");
  CHECK(ToString(ObjectType::kModule) == "Module");
  CHECK(ToString(ObjectType::kNotifyListener) == "NotifyListener");
  CHECK(ToString(ObjectType::kEventQueue) == "EventQueue");
  CHECK(ToString(ObjectType::kUndefined) == "Undefined");
  CHECK(NtSucceeded(x_status_success));
  CHECK_FALSE(NtSucceeded(x_status_invalid_handle));

  ObjectTable table;
  std::atomic<int> live_count{0};
  std::atomic<int> closed_count{0};

  std::uint32_t h1 = 0U;
  std::uint32_t h2 = 0U;
  std::uint32_t h3 = 0U;
  {
    auto o1 = MakeObject<CountingObject>(nullptr, &live_count, &closed_count);
    auto o2 = MakeObject<CountingObject>(nullptr, &live_count, &closed_count);
    auto o3 = MakeObject<XEvent>(nullptr);
    REQUIRE(o3->Initialize(EventType::kNotificationEvent, false));

    REQUIRE(table.AddHandle(o1, &h1) == x_status_success);
    REQUIRE(table.AddHandle(o2, &h2) == x_status_success);
    REQUIRE(table.AddHandle(o3, &h3) == x_status_success);

    CHECK(h1 == 0x80000004U);
    CHECK(h2 == 0x80000008U);
    CHECK(h3 == 0x8000000CU);
    CHECK(o1->handle() == h1);
    CHECK(o1->handle_ref_count() == 1);
    CHECK(table.ActiveHandleCount() == 3U);
    CHECK(table.ActiveObjectCount() == 3U);
  }

  // Objects stay alive via ObjectTable handles after local ObjectRefs dropped.
  CHECK(live_count.load() == 2);

  // Typed lookup succeeds for matching type and fails cleanly for mismatched type.
  CHECK(table.LookupObject<CountingObject>(h1) != nullptr);
  CHECK(table.LookupObject<XEvent>(h1) == nullptr);
  CHECK(table.LookupObject<XEvent>(h3) != nullptr);
  CHECK(table.LookupObject<XMutant>(h3) == nullptr);

  // Invalid handles fail cleanly.
  CHECK(table.LookupObject(0U) == nullptr);
  CHECK(table.LookupObject(0x80000000U) == nullptr);
  CHECK(table.LookupObject(0x80000005U) == nullptr);
  CHECK(table.LookupObject(0x00000004U) == nullptr);
  CHECK(table.LookupObject(0x8000FFFCU) == nullptr);
  CHECK(table.LookupObject(x_current_thread_handle) == nullptr);  // Plain host thread
  CHECK(table.AddHandle(static_cast<XObject*>(nullptr), &h1) == x_status_invalid_parameter);
  CHECK(table.RemoveHandle(0U) == x_status_invalid_handle);
  CHECK(table.RetainHandle(0U) == x_status_invalid_handle);
  CHECK(table.ReleaseHandle(0U) == x_status_invalid_handle);

  // DuplicateHandle & RetainHandle / ReleaseHandle semantics.
  std::uint32_t h1_dup = 0U;
  REQUIRE(table.DuplicateHandle(h1, &h1_dup) == x_status_success);
  CHECK(h1_dup != h1);
  CHECK(table.ActiveHandleCount() == 4U);
  CHECK(table.ActiveObjectCount() == 3U);
  REQUIRE(table.RetainHandle(h1_dup) == x_status_success);
  REQUIRE(table.ReleaseHandle(h1_dup) == x_status_success);
  CHECK(table.LookupObject(h1_dup) != nullptr);
  REQUIRE(table.ReleaseHandle(h1_dup) == x_status_success);
  CHECK(table.LookupObject(h1_dup) == nullptr);
  CHECK(table.ActiveHandleCount() == 3U);

  // Named object registry (case-insensitive) + collision detection.
  REQUIRE(table.AddNameMapping("Global\\TestEvent", h3) == x_status_success);
  CHECK(table.AddNameMapping("global\\testevent", h2) == x_status_object_name_collision);
  CHECK(table.AddNameMapping("", h3) == x_status_invalid_parameter);
  std::uint32_t looked_up = 0U;
  REQUIRE(table.GetObjectByName("GLOBAL\\TESTEVENT", &looked_up) == x_status_success);
  CHECK(looked_up == h3);
  CHECK(table.GetObjectByName("NoSuchObject", &looked_up) == x_status_object_name_not_found);

  // Close h1 -> OnAllHandlesClosed runs & object is destroyed.
  REQUIRE(table.RemoveHandle(h1) == x_status_success);
  CHECK(closed_count.load() == 1);
  CHECK(live_count.load() == 1);
  CHECK(table.LookupObject(h1) == nullptr);
  CHECK(table.RemoveHandle(h1) == x_status_invalid_handle);

  // Generation reuse protection: allocating a new handle reuses h1's slot with bumped generation!
  std::uint32_t h_reused = 0U;
  {
    auto o4 = MakeObject<XEvent>(nullptr);
    REQUIRE(table.AddHandle(o4, &h_reused) == x_status_success);
  }
  CHECK(h_reused != h1);
  std::uint32_t slot_old = 0U;
  std::uint32_t gen_old = 0U;
  std::uint32_t slot_new = 0U;
  std::uint32_t gen_new = 0U;
  REQUIRE(ObjectTable::DecodeHandle(h1, &slot_old, &gen_old));
  REQUIRE(ObjectTable::DecodeHandle(h_reused, &slot_new, &gen_new));
  CHECK(slot_new == slot_old);
  CHECK(gen_new == gen_old + 1U);
  // Stale handle h1 MUST STILL BE REJECTED even though slot 1 is live again!
  CHECK(table.LookupObject(h1) == nullptr);
  CHECK(table.LookupObject<XEvent>(h_reused) != nullptr);

  // Guest pointer mapping round-trip.
  {
    auto ev_ref = table.LookupObject<XEvent>(h3);
    REQUIRE(ev_ref != nullptr);
    table.RegisterGuestObject(0x80123400U, ev_ref.Get());
    CHECK(ev_ref->guest_object_ptr() == 0x80123400U);
    CHECK(table.LookupByGuestPtr<XEvent>(0x80123400U) == ev_ref);
    CHECK(table.LookupByGuestPtr<XMutant>(0x80123400U) == nullptr);
    table.UnregisterGuestObject(0x80123400U, ev_ref.Get());
    CHECK(table.LookupByGuestPtr(0x80123400U) == nullptr);
  }

  // Closing h3 prunes its name mapping automatically.
  REQUIRE(table.RemoveHandle(h3) == x_status_success);
  CHECK(table.GetObjectByName("Global\\TestEvent", &looked_up) == x_status_object_name_not_found);

  // Reset() tears down all remaining objects with zero leaks.
  table.Reset();
  CHECK(table.ActiveHandleCount() == 0U);
  CHECK(table.ActiveObjectCount() == 0U);
  CHECK(live_count.load() == 0);
  CHECK(closed_count.load() == 2);
}

// ============================================================================
// 2. XMutant Recursion, Cross-Thread Handoff & Abandoned-Owner Detection
// ============================================================================

TEST_CASE("XMutant recursion, cross-thread handoff, and abandoned owner detection",
          "[kernel][core][xmutant]") {
  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{}));

  auto mutant = MakeObject<XMutant>(&ks);
  REQUIRE(mutant->Initialize(/*initial_owner=*/true));
  std::uint32_t handle = 0U;
  REQUIRE(ks.object_table().AddHandle(mutant, &handle) == x_status_success);

  // Recursive acquisition on owning thread (depth 1 -> 2 -> 3).
  CHECK(mutant->recursion_count() == 1U);
  CHECK(mutant->Wait(0ULL) == x_status_wait_0);
  CHECK(mutant->Wait(0ULL) == x_status_wait_0);
  CHECK(mutant->recursion_count() == 3U);

  std::int32_t count = 0;
  bool owned = false;
  bool abandoned = true;
  mutant->QueryState(&count, &owned, &abandoned);
  CHECK(count == -2);
  CHECK(owned);
  CHECK_FALSE(abandoned);

  // Non-owner thread cannot release and times out on non-blocking wait.
  std::atomic<std::uint32_t> non_owner_release_status{0U};
  std::atomic<std::uint32_t> non_owner_poll_status{0U};
  std::atomic<std::uint32_t> handoff_wait_status{0U};
  std::atomic<bool> worker_acquired{false};

  std::thread worker([&]() {
    non_owner_release_status.store(mutant->ReleaseMutant(0U, false, false));
    non_owner_poll_status.store(mutant->Wait(0ULL));
    // Block until main thread releases all 3 recursion levels.
    const std::uint32_t st = mutant->Wait(2'000'000'000ULL);
    handoff_wait_status.store(st);
    if (st == x_status_wait_0) {
      worker_acquired.store(true);
      REQUIRE(mutant->ReleaseMutant() == x_status_success);
    }
  });

  // Give worker a moment to observe contention, then release all 3 levels.
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  std::int32_t prev = 0;
  REQUIRE(mutant->ReleaseMutant(0U, false, false, &prev) == x_status_success);
  CHECK(prev == -2);
  REQUIRE(mutant->ReleaseMutant(0U, false, false, &prev) == x_status_success);
  CHECK(prev == -1);
  REQUIRE(mutant->ReleaseMutant(0U, false, false, &prev) == x_status_success);
  CHECK(prev == 0);

  worker.join();
  CHECK(non_owner_release_status.load() == x_status_mutant_not_owned);
  CHECK(non_owner_poll_status.load() == x_status_timeout);
  CHECK(handoff_wait_status.load() == x_status_wait_0);
  CHECK(worker_acquired.load());

  // Abandoned-owner detection when an XHostThread exits while still holding the mutant!
  auto owner_thread =
      MakeObject<XHostThread>(&ks, "mutant-abandoner", [&](XHostThread& /*self*/) -> std::uint32_t {
        if (mutant->Wait(1'000'000'000ULL) != x_status_wait_0) {
          return 1U;
        }
        // Exit WITHOUT calling ReleaseMutant -> KernelState abandons the mutant!
        return 0U;
      });
  REQUIRE(owner_thread->Create());
  owner_thread->Join();

  CHECK(mutant->is_abandoned());
  CHECK(mutant->Wait(0ULL) == x_status_abandoned_wait_0);
  CHECK_FALSE(mutant->is_abandoned());
  CHECK(mutant->recursion_count() == 1U);
  REQUIRE(mutant->ReleaseMutant() == x_status_success);

  // Explicit abandon path.
  REQUIRE(mutant->Wait(0ULL) == x_status_wait_0);
  REQUIRE(mutant->ReleaseMutant(0U, /*abandon=*/true, false) == x_status_success);
  CHECK(mutant->is_abandoned());
  CHECK(mutant->Wait(0ULL) == x_status_abandoned_wait_0);
  REQUIRE(mutant->ReleaseMutant() == x_status_success);

  ks.Shutdown();
}

// ============================================================================
// 3. XEvent Manual/Auto Reset & Pulse + XSemaphore Count Bounds
// ============================================================================

TEST_CASE("XEvent manual-reset, auto-reset, and Pulse semantics", "[kernel][core][xevent]") {
  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{}));

  // Manual-reset (NotificationEvent)
  auto manual = MakeObject<XEvent>(&ks);
  REQUIRE(manual->Initialize(EventType::kNotificationEvent, false));
  CHECK(manual->is_manual_reset());
  CHECK(manual->QueryState() == 0);
  CHECK(manual->Wait(0ULL) == x_status_timeout);

  CHECK(manual->Set() == 0);
  CHECK(manual->QueryState() == 1);
  CHECK(manual->Wait(0ULL) == x_status_wait_0);
  CHECK(manual->Wait(0ULL) == x_status_wait_0);  // Still signaled
  CHECK(manual->Reset() == 1);
  CHECK(manual->Wait(0ULL) == x_status_timeout);

  // Pulse on manual-reset wakes all currently-blocked waiters while staying non-signaled!
  std::atomic<int> ready_count{0};
  std::atomic<int> woken_count{0};
  auto waiter_fn = [&]() {
    ready_count.fetch_add(1, std::memory_order_release);
    if (manual->Wait(2'000'000'000ULL) == x_status_wait_0) {
      woken_count.fetch_add(1, std::memory_order_release);
    }
  };
  std::thread t1(waiter_fn);
  std::thread t2(waiter_fn);
  while (ready_count.load(std::memory_order_acquire) < 2) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  CHECK(manual->Pulse() == 0);
  t1.join();
  t2.join();
  CHECK(woken_count.load() == 2);
  CHECK(manual->QueryState() == 0);
  CHECK(manual->Wait(0ULL) == x_status_timeout);

  // Auto-reset (SynchronizationEvent)
  auto auto_ev = MakeObject<XEvent>(&ks);
  REQUIRE(auto_ev->Initialize(/*manual_reset=*/false, /*initial_state=*/true));
  CHECK_FALSE(auto_ev->is_manual_reset());
  CHECK(auto_ev->Wait(0ULL) == x_status_wait_0);
  CHECK(auto_ev->QueryState() == 0);
  CHECK(auto_ev->Wait(0ULL) == x_status_timeout);

  // Auto-reset Pulse wakes exactly ONE blocked waiter.
  std::atomic<int> auto_ready{0};
  std::atomic<int> auto_woken{0};
  auto auto_waiter = [&]() {
    auto_ready.fetch_add(1, std::memory_order_release);
    if (auto_ev->Wait(200'000'000ULL) == x_status_wait_0) {
      auto_woken.fetch_add(1, std::memory_order_release);
    }
  };
  std::thread a1(auto_waiter);
  std::thread a2(auto_waiter);
  while (auto_ready.load(std::memory_order_acquire) < 2) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  CHECK(auto_ev->Pulse() == 0);
  a1.join();
  a2.join();
  CHECK(auto_woken.load() == 1);
  CHECK(auto_ev->QueryState() == 0);

  // Pulse with zero waiters resets cleanly.
  (void)auto_ev->Set();
  CHECK(auto_ev->Pulse() == 1);
  CHECK(auto_ev->QueryState() == 0);

  ks.Shutdown();
}

TEST_CASE("XSemaphore count bounds and concurrent signaling", "[kernel][core][xsemaphore]") {
  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{}));

  auto sem = MakeObject<XSemaphore>(&ks);
  CHECK_FALSE(sem->Initialize(0, 0));
  CHECK_FALSE(sem->Initialize(-1, 4));
  CHECK_FALSE(sem->Initialize(5, 4));
  REQUIRE(sem->Initialize(1, 3));
  CHECK(sem->maximum_count() == 3);
  CHECK(sem->current_count() == 1);

  CHECK(sem->Wait(0ULL) == x_status_wait_0);
  CHECK(sem->current_count() == 0);
  CHECK(sem->Wait(0ULL) == x_status_timeout);

  CHECK(sem->Release(0) == x_status_invalid_parameter);
  CHECK(sem->Release(-2) == x_status_invalid_parameter);

  std::int32_t prev = -1;
  REQUIRE(sem->Release(2, &prev) == x_status_success);
  CHECK(prev == 0);
  CHECK(sem->current_count() == 2);

  // Exceeding maximum_count fails without modifying count.
  CHECK(sem->Release(2, &prev) == x_status_semaphore_limit_exceeded);
  CHECK(prev == 2);
  CHECK(sem->current_count() == 2);

  REQUIRE(sem->ReleaseSemaphore(1, &prev) == x_status_success);
  CHECK(prev == 2);
  CHECK(sem->current_count() == 3);

  CHECK(sem->Wait(0ULL) == x_status_wait_0);
  CHECK(sem->Wait(0ULL) == x_status_wait_0);
  CHECK(sem->Wait(0ULL) == x_status_wait_0);
  CHECK(sem->Wait(0ULL) == x_status_timeout);

  ks.Shutdown();
}

// ============================================================================
// 4. XTimer One-Shot, Periodic & Live Guest JIT DPC Firing
// ============================================================================

TEST_CASE("XTimer one-shot, periodic firing, cancellation, and live JIT DPC callback",
          "[kernel][core][xtimer]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  xello::cpu::a64::A64Backend backend;
  REQUIRE(backend.Initialize(&mem));

  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));

  // 1. One-shot SynchronizationTimer (auto-reset) with relative due time (-5 ms = -50,000 * 100ns).
  auto oneshot = MakeObject<XTimer>(&ks);
  REQUIRE(oneshot->Initialize(TimerType::kSynchronizationTimer));
  CHECK_FALSE(oneshot->is_armed());
  CHECK_FALSE(oneshot->SetTimer(-50'000, 0U));
  CHECK(oneshot->Wait(2'000'000'000ULL) == x_status_wait_0);
  CHECK(oneshot->fire_count() == 1U);
  CHECK(oneshot->Wait(0ULL) == x_status_timeout);  // SynchronizationTimer auto-reset

  // 2. Periodic NotificationTimer with host callback + Cancel().
  auto periodic = MakeObject<XTimer>(&ks);
  REQUIRE(periodic->Initialize(TimerType::kNotificationTimer));
  std::atomic<int> host_ticks{0};
  periodic->SetHostCallback([&]() { host_ticks.fetch_add(1, std::memory_order_release); });
  CHECK_FALSE(periodic->SetTimer(-50'000, /*period_ms=*/8U));
  CHECK(periodic->period_ms() == 8U);

  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (host_ticks.load(std::memory_order_acquire) < 3 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK(host_ticks.load() >= 3);
  CHECK(periodic->Wait(0ULL) == x_status_wait_0);
  CHECK(periodic->Wait(0ULL) == x_status_wait_0);  // NotificationTimer stays signaled
  CHECK(periodic->Cancel());
  CHECK_FALSE(periodic->is_armed());

  // 3. Guest PPC64 JIT DPC triggered by XTimer expiration!
  // DPC routine at 0x82004000:
  //   r3 = context_addr (guest buffer for DPC result)
  //   r4 = arg1 (magic value 0xCAFE1234)
  //   r5 = arg2 (extra value 0x00000042)
  //   lwz  r6, 0x150(r13)   ; read KPCR.dpc_active (must be 1 inside DPC!)
  //   add  r7, r4, r5       ; r7 = arg1 + arg2
  //   stw  r7, 0(r3)        ; write [context + 0] = arg1 + arg2
  //   stw  r6, 4(r3)        ; write [context + 4] = KPCR.dpc_active
  //   blr
  constexpr std::uint32_t dpc_code_addr = 0x82004000U;
  REQUIRE(mem.AllocateAt(dpc_code_addr, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite));
  const std::array<std::uint32_t, 5> dpc_code = {
      PpcLwz(6U, 13U, 0x150), PpcAdd(7U, 4U, 5U), PpcStw(7U, 3U, 0), PpcStw(6U, 3U, 4), ppc_blr,
  };
  WriteGuestCode(mem, dpc_code_addr, dpc_code);

  const std::uint32_t dpc_out_guest = ks.AllocateKernelMemory(64U, 16U);
  REQUIRE(dpc_out_guest != 0U);

  auto dpc_timer = MakeObject<XTimer>(&ks);
  REQUIRE(dpc_timer->Initialize(TimerType::kNotificationTimer));
  const std::uint64_t before_dpcs = ks.dpc_dispatcher().dispatched_count();
  // Fire immediately (due_time == 0) with guest DPC routine & arguments.
  CHECK_FALSE(dpc_timer->SetTimer(0, 0U, dpc_code_addr, dpc_out_guest, 0xCAFE1234U, 0x42U));
  REQUIRE(dpc_timer->Wait(2'000'000'000ULL) == x_status_wait_0);

  const auto dpc_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (ks.dpc_dispatcher().dispatched_count() <= before_dpcs &&
         std::chrono::steady_clock::now() < dpc_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(ks.dpc_dispatcher().dispatched_count() >= before_dpcs + 1U);
  CHECK(mem.Read<std::uint32_t>(dpc_out_guest + 0U) == 0xCAFE1276U);
  CHECK(mem.Read<std::uint32_t>(dpc_out_guest + 4U) == 1U);  // KPCR.dpc_active was 1!

  // Also test absolute FILETIME due time in the past (fires immediately).
  auto abs_timer = MakeObject<XTimer>(&ks);
  REQUIRE(abs_timer->Initialize(TimerType::kNotificationTimer));
  const auto past_ft = static_cast<std::int64_t>(xello::base::QueryGuestSystemTime() - 10'000ULL);
  (void)abs_timer->SetTimer(past_ft, 0U);
  CHECK(abs_timer->Wait(2'000'000'000ULL) == x_status_wait_0);

  ks.FreeKernelMemory(dpc_out_guest);
  ks.Shutdown();
  backend.Shutdown();
  mem.Shutdown();
}

// ============================================================================
// 5. XFile VFS Round-Trip & XNotifyListener Mask Filtering
// ============================================================================

TEST_CASE("XFile VFS read/write/seek/truncate/QueryInfo round-trip", "[kernel][core][xfile]") {
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kSuccess) == x_status_success);
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kNotFound) == x_status_no_such_file);
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kReadOnly) == x_status_access_denied);
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kOutOfRange) == x_status_end_of_file);
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kClosed) == x_status_invalid_handle);
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kNotSupported) == x_status_not_implemented);
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kAlreadyExists) ==
        x_status_object_name_collision);
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kInvalidPath) == x_status_invalid_parameter);
  CHECK(VfsStatusToNtStatus(xello::vfs::VfsStatus::kIoError) == x_status_unsuccessful);

  const std::filesystem::path temp_dir =
      std::filesystem::temp_directory_path() / "xello_kernel_xfile_test";
  std::filesystem::remove_all(temp_dir);
  std::filesystem::create_directories(temp_dir);

  xello::vfs::VirtualFileSystem vfs;
  auto host_dev = std::make_unique<xello::vfs::HostPathDevice>(R"(\Device\Harddisk0\Cache)",
                                                               temp_dir, /*read_only=*/false);
  REQUIRE(vfs.MountDevice(std::move(host_dev)) == xello::vfs::VfsStatus::kSuccess);
  REQUIRE(vfs.RegisterSymbolicLink("cache:", R"(\Device\Harddisk0\Cache)"));

  xello::vfs::VfsEntry* root = vfs.ResolvePath("cache:\\");
  REQUIRE(root != nullptr);

  xello::vfs::VfsEntry* file_entry = nullptr;
  REQUIRE(root->CreateEntry("save.bin", xello::vfs::VfsAttributes::kNormal, &file_entry) ==
          xello::vfs::VfsStatus::kSuccess);
  REQUIRE(file_entry != nullptr);

  std::unique_ptr<xello::vfs::VfsFile> vfs_file;
  REQUIRE(file_entry->Open(xello::vfs::VfsFileAccess::kReadWrite, &vfs_file) ==
          xello::vfs::VfsStatus::kSuccess);

  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{.vfs = &vfs}));

  auto xfile = MakeObject<XFile>(&ks);
  CHECK_FALSE(xfile->Initialize(nullptr, 0U, 0U));
  REQUIRE(xfile->Initialize(std::move(vfs_file), 0xC0000000U, 0x00000003U, /*is_sync=*/true));
  CHECK(xfile->is_open());
  CHECK(xfile->is_sync());
  CHECK(xfile->access() == 0xC0000000U);
  CHECK(xfile->share_access() == 0x00000003U);
  CHECK(xfile->entry() == file_entry);

  std::uint32_t file_handle = 0U;
  REQUIRE(ks.object_table().AddHandle(xfile, &file_handle) == x_status_success);

  // Sync write advances file position.
  const std::string payload = "Xello Xbox 360 Kernel XFile Payload";
  std::size_t written = 0U;
  REQUIRE(xfile->Write(std::as_bytes(std::span<const char>(payload.data(), payload.size())),
                       std::nullopt, &written) == x_status_success);
  CHECK(written == payload.size());
  CHECK(xfile->position() == payload.size());

  // QueryInfo reports updated size & metadata.
  FileInfo info{};
  REQUIRE(xfile->QueryInfo(&info) == x_status_success);
  CHECK(info.size == payload.size());
  CHECK(info.position == payload.size());
  CHECK_FALSE(info.is_directory);
  CHECK(info.name == "save.bin");
  CHECK(xfile->QueryInfo(nullptr) == x_status_invalid_parameter);

  // Reading at EOF returns x_status_end_of_file.
  std::array<std::byte, 8> eof_buf{};
  std::size_t bytes_read = 99U;
  CHECK(xfile->Read(eof_buf, std::nullopt, &bytes_read) == x_status_end_of_file);
  CHECK(bytes_read == 0U);

  // SetPosition(0) & Read round-trip.
  REQUIRE(xfile->SetPosition(0U) == x_status_success);
  std::string read_back(payload.size(), '\0');
  REQUIRE(xfile->Read(std::as_writable_bytes(std::span<char>(read_back.data(), read_back.size())),
                      std::nullopt, &bytes_read) == x_status_success);
  CHECK(bytes_read == payload.size());
  CHECK(read_back == payload);

  // Explicit byte offset read & SetLength truncation.
  std::string slice(5U, '\0');
  REQUIRE(xfile->Read(std::as_writable_bytes(std::span<char>(slice.data(), slice.size())), 0ULL,
                      &bytes_read) == x_status_success);
  CHECK(slice == "Xello");

  REQUIRE(xfile->SetLength(5U) == x_status_success);
  CHECK(xfile->position() <= 5U);
  REQUIRE(xfile->QueryInfo(&info) == x_status_success);
  CHECK(info.size == 5U);

  xfile->set_directory_enum_index(3U);
  CHECK(xfile->directory_enum_index() == 3U);

  // `[S6-KRN-03]`: Closing the last guest handle removes it from ObjectTable (preventing new
  // handle lookups) while keeping the underlying VfsFile open for any in-flight async IRP still
  // holding an ObjectRef<XFile>; explicit Close() or final ~XFile() closes the underlying VfsFile.
  REQUIRE(ks.object_table().RemoveHandle(file_handle) == x_status_success);
  CHECK(ks.object_table().LookupObject<XFile>(file_handle) == nullptr);
  CHECK(xfile->is_open());
  xfile->Close();
  CHECK_FALSE(xfile->is_open());
  CHECK(xfile->SetPosition(0U) == x_status_invalid_handle);
  CHECK(xfile->SetLength(0U) == x_status_invalid_handle);
  CHECK(xfile->Read(eof_buf, std::nullopt, &bytes_read) == x_status_invalid_handle);
  CHECK(xfile->Write(std::as_bytes(std::span<const char>(payload.data(), 4U))) ==
        x_status_invalid_handle);
  xfile.Reset();

  ks.Shutdown();
  std::filesystem::remove_all(temp_dir);
}

TEST_CASE("XNotifyListener mask filtering, waitable queue, and BroadcastNotification",
          "[kernel][core][xnotify]") {
  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{}));

  auto sys_listener = MakeObject<XNotifyListener>(&ks);
  REQUIRE(sys_listener->Initialize(x_notify_area_system | x_notify_area_friends, 1U));
  CHECK(sys_listener->mask() == (x_notify_area_system | x_notify_area_friends));
  CHECK(sys_listener->max_version() == 1U);
  CHECK_FALSE(sys_listener->IsSignaled());
  CHECK(sys_listener->Wait(0ULL) == x_status_timeout);

  auto live_listener = MakeObject<XNotifyListener>(&ks);
  REQUIRE(live_listener->Initialize(x_notify_area_live));

  std::uint32_t h_sys = 0U;
  std::uint32_t h_live = 0U;
  REQUIRE(ks.object_table().AddHandle(sys_listener, &h_sys) == x_status_success);
  REQUIRE(ks.object_table().AddHandle(live_listener, &h_live) == x_status_success);

  // Non-matching notification is ignored by sys_listener, accepted by live_listener.
  CHECK_FALSE(sys_listener->EnqueueNotification(x_notify_live_connection_changed, 1U));
  CHECK_FALSE(sys_listener->IsSignaled());

  CHECK(ks.BroadcastNotification(x_notify_sys_signin_changed, 0x01U) == 1U);
  CHECK(ks.BroadcastNotification(x_notify_live_connection_changed, 0x02U) == 1U);
  CHECK(ks.BroadcastNotification(0x04000001U, 0x99U) == 1U);  // Friends area (bit 2)

  CHECK(sys_listener->IsSignaled());
  CHECK(sys_listener->PendingCount() == 2U);
  CHECK(sys_listener->Wait(0ULL) == x_status_wait_0);

  // Selective dequeue by ID leaves earlier entries intact.
  std::uint32_t data = 0U;
  CHECK_FALSE(sys_listener->DequeueNotificationById(0x99999999U, &data));
  REQUIRE(sys_listener->DequeueNotificationById(0x04000001U, &data));
  CHECK(data == 0x99U);
  CHECK(sys_listener->PendingCount() == 1U);

  // FIFO dequeue drains remaining entry.
  std::uint32_t id = 0U;
  REQUIRE(sys_listener->DequeueNotification(&id, &data));
  CHECK(id == x_notify_sys_signin_changed);
  CHECK(data == 0x01U);
  CHECK_FALSE(sys_listener->IsSignaled());
  CHECK_FALSE(sys_listener->DequeueNotification(&id, &data));

  // Closing handle unregisters listener from KernelState broadcast list.
  REQUIRE(ks.object_table().RemoveHandle(h_live) == x_status_success);
  CHECK(ks.BroadcastNotification(x_notify_live_connection_changed, 0x03U) == 0U);

  ks.Shutdown();
}

// ============================================================================
// 6. WaitMultiple (WaitAny & WaitAll), Alertable-Wait APC, DelayExecution & Fibers
// ============================================================================

TEST_CASE("WaitMultiple WaitAny/WaitAll and alertable-wait APC delivery",
          "[kernel][core][wait][apc]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  xello::cpu::a64::A64Backend backend;
  REQUIRE(backend.Initialize(&mem));

  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));

  auto ev0 = MakeObject<XEvent>(&ks);
  auto ev1 = MakeObject<XEvent>(&ks);
  auto sem = MakeObject<XSemaphore>(&ks);
  REQUIRE(ev0->Initialize(EventType::kSynchronizationEvent, false));
  REQUIRE(ev1->Initialize(EventType::kNotificationEvent, false));
  REQUIRE(sem->Initialize(0, 2));

  // Validation error cases.
  CHECK(XObject::WaitMultiple({}, false, 0ULL) == x_status_invalid_parameter);
  std::array<XObject*, 2> dup_objs = {ev0.Get(), ev0.Get()};
  CHECK(XObject::WaitMultiple(dup_objs, /*wait_all=*/true, 0ULL) == x_status_invalid_parameter);
  std::array<XObject*, 2> null_objs = {ev0.Get(), nullptr};
  CHECK(XObject::WaitMultiple(null_objs, false, 0ULL) == x_status_invalid_parameter);

  // WaitAny wakes with exact signaled object index.
  std::array<XObject*, 3> objs = {ev0.Get(), ev1.Get(), sem.Get()};
  std::thread signaler_any([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    (void)ev1->Set();
  });
  CHECK(XObject::WaitMultiple(objs, /*wait_all=*/false, 2'000'000'000ULL) == x_status_wait_0 + 1U);
  signaler_any.join();
  (void)ev1->Reset();

  // WaitAll stays blocked until ALL 3 are simultaneously signaled and does NOT prematurely consume
  // ev0 (auto-reset) or sem while waiting for ev1!
  std::atomic<std::uint32_t> wait_all_status{0xFFFFFFFFU};
  std::thread waiter_all([&]() {
    wait_all_status.store(XObject::WaitMultiple(objs, /*wait_all=*/true, 2'000'000'000ULL));
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  (void)ev0->Set();
  REQUIRE(sem->Release(1) == x_status_success);
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  // Still blocked because ev1 is not yet signaled — ev0 and sem MUST still be unconsumed!
  CHECK(wait_all_status.load() == 0xFFFFFFFFU);
  CHECK(ev0->QueryState() == 1);
  CHECK(sem->current_count() == 1);

  (void)ev1->Set();
  waiter_all.join();
  CHECK(wait_all_status.load() == x_status_wait_0);
  // After atomic WaitAll acquisition: ev0 (auto-reset) and sem were consumed; ev1 stays set.
  CHECK(ev0->QueryState() == 0);
  CHECK(sem->current_count() == 0);
  CHECK(ev1->QueryState() == 1);

  // Alertable wait with live JIT-compiled guest PPC64 APC routine + host APC!
  // Guest APC routine at 0x82005000:
  //   r3 = output guest address, r4 = val1, r5 = val2 -> writes val1 + val2 to [r3], blr.
  constexpr std::uint32_t apc_code_addr = 0x82005000U;
  REQUIRE(mem.AllocateAt(apc_code_addr, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite));
  const std::array<std::uint32_t, 3> apc_code = {
      PpcAdd(6U, 4U, 5U),
      PpcStw(6U, 3U, 0),
      ppc_blr,
  };
  WriteGuestCode(mem, apc_code_addr, apc_code);

  const std::uint32_t apc_out_addr = ks.AllocateKernelMemory(16U, 16U);
  REQUIRE(apc_out_addr != 0U);

  auto unsignaled = MakeObject<XEvent>(&ks);
  REQUIRE(unsignaled->Initialize(EventType::kNotificationEvent, false));

  std::atomic<bool> in_wait{false};
  std::atomic<std::uint32_t> apc_wait_result{0U};
  std::atomic<std::uint32_t> alert_delay_result{0U};
  std::atomic<bool> host_apc_ran{false};
  std::atomic<bool> pseudo_handle_matched{false};

  auto apc_thread =
      MakeObject<XHostThread>(&ks, "apc-waiter", [&](XHostThread& self) -> std::uint32_t {
        // Verify pseudo-handle x_current_thread_handle resolves to self on XThread!
        auto resolved = ks.object_table().LookupObject<XThread>(x_current_thread_handle);
        pseudo_handle_matched.store(resolved.Get() == &self);

        in_wait.store(true, std::memory_order_release);
        apc_wait_result.store(unsignaled->Wait(2'000'000'000ULL, /*alertable=*/true));

        // Now wait in DelayExecution(alertable=true) to receive Alert().
        alert_delay_result.store(self.DelayExecution(/*alertable=*/true, -20'000'000));  // 2 s
        return 0U;
      });
  REQUIRE(apc_thread->Create());

  while (!in_wait.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));

  // Queue both a guest JIT APC and a host APC while the thread is in alertable wait.
  apc_thread->EnqueueApc(apc_code_addr, apc_out_addr, 0x1000U, 0x0234U);
  apc_thread->EnqueueHostApc([&]() { host_apc_ran.store(true, std::memory_order_release); });

  const auto apc_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (apc_wait_result.load() == 0U && std::chrono::steady_clock::now() < apc_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(apc_wait_result.load() == x_status_user_apc);
  CHECK(mem.Read<std::uint32_t>(apc_out_addr) == 0x1234U);
  CHECK(host_apc_ran.load());
  CHECK(pseudo_handle_matched.load());

  // Wake DelayExecution via Alert().
  std::this_thread::sleep_for(std::chrono::milliseconds(15));
  apc_thread->Alert();
  apc_thread->Join();
  CHECK(alert_delay_result.load() == x_status_alerted);

  // Test Suspend/Resume, Affinity, Priority, LastError, TlsAllocator & Fibers!
  auto fiber_thread = MakeObject<XHostThread>(
      &ks, "fiber-test",
      [](XHostThread& self) -> std::uint32_t {
        self.ConvertToFiber(0x80120000U);
        self.context()->r[14] = 0x1111222233334444ULL;
        self.context()->lr = 0x82001111ULL;

        FiberState fiber_a{};
        self.SaveFiberState(&fiber_a);

        FiberState fiber_b = fiber_a;
        fiber_b.fiber_data_guest_ptr = 0x80130000U;
        fiber_b.r[14] = 0xAAAABBBBCCCCDDDDULL;
        fiber_b.lr = 0x82002222ULL;

        FiberState saved_a{};
        self.SwitchToFiber(fiber_b, &saved_a);
        if (self.context()->r[14] != 0xAAAABBBBCCCCDDDDULL ||
            self.context()->r[13] != self.kpcr_guest_addr()) {
          return 1U;
        }
        self.SwitchToFiber(saved_a);
        if (self.context()->r[14] != 0x1111222233334444ULL) {
          return 2U;
        }
        return 77U;
      },
      default_thread_stack_size, x_create_suspended);

  REQUIRE(fiber_thread->Create());
  CHECK(fiber_thread->SetAffinity(1U << 3U) == all_hardware_threads_mask);
  CHECK(fiber_thread->processor_number() == 3U);
  CHECK(fiber_thread->affinity_mask() == (1U << 3U));
  CHECK(fiber_thread->SetPriority(2) == 0);
  CHECK(fiber_thread->priority() == 2);
  fiber_thread->set_last_error(0x57U);
  CHECK(fiber_thread->last_error() == 0x57U);

  std::uint32_t prev_susp = 0U;
  REQUIRE(fiber_thread->Suspend(&prev_susp) == x_status_success);
  CHECK(prev_susp == 1U);
  REQUIRE(fiber_thread->Resume(&prev_susp) == x_status_success);
  CHECK(prev_susp == 2U);
  REQUIRE(fiber_thread->Resume(&prev_susp) == x_status_success);
  CHECK(prev_susp == 1U);

  fiber_thread->Join();
  CHECK(fiber_thread->exit_code() == 77U);

  // TlsAllocator full lifecycle (1-based negative-offset Xenon TLS slots 1..max_tls_slots).
  TlsAllocator& tls = ks.tls_allocator();
  CHECK_FALSE(tls.IsSlotAllocated(0U));
  CHECK_FALSE(tls.FreeSlot(0U));
  std::vector<std::uint32_t> slots;
  for (std::uint32_t i = 1U; i <= max_tls_slots; ++i) {
    const std::uint32_t s = tls.AllocateSlot();
    REQUIRE(s == i);
    CHECK(tls.IsSlotAllocated(s));
    slots.push_back(s);
  }
  CHECK(tls.AllocatedCount() == max_tls_slots);
  CHECK(tls.AllocateSlot() == invalid_tls_slot);
  CHECK(tls.FreeSlot(42U));
  CHECK_FALSE(tls.FreeSlot(42U));
  CHECK_FALSE(tls.FreeSlot(max_tls_slots + 1U));
  CHECK(tls.AllocateSlot() == 42U);

  ks.FreeKernelMemory(apc_out_addr);
  ks.Shutdown();
  backend.Shutdown();
  mem.Shutdown();
}

// ============================================================================
// 7. HLE ABI Helpers & HleThunkDispatcher (Register + Stack Args + Telemetry)
// ============================================================================

TEST_CASE("HLE ABI helpers and HleThunkDispatcher dispatch + unimplemented telemetry",
          "[kernel][core][hle]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  xello::cpu::a64::A64Backend backend;
  REQUIRE(backend.Initialize(&mem));

  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));

  // 1. Test PPC64 ABI helpers for registers r3..r10 AND stack args at r1+0x50 / r1+0x54.
  const std::uint32_t sp =
      mem.AllocateVirtual(0x10000U, 0x10000U, xello::memory::PageAccess::kReadWrite) + 0x8000U;
  xello::cpu::ppc::PPCContext ctx{};
  ctx.virtual_membase = mem.virtual_membase();
  ctx.r[1] = sp;
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    ctx.r[3U + i] = 0x1000ULL + i;
  }
  // Arg 8 (64-bit at r1+0x50, low 32-bit at r1+0x54):
  mem.Write<std::uint64_t>(sp + 0x50U, 0x1122334455667788ULL);
  // Arg 9 (64-bit at r1+0x58, low 32-bit at r1+0x5C):
  mem.Write<std::uint64_t>(sp + 0x58U, 0x00000000DEADBEEFULL);
  ctx.f[1] = 3.5;

  CHECK(ArgU32(ctx, 0U) == 0x1000U);
  CHECK(ArgU32(ctx, 7U) == 0x1007U);
  CHECK(ArgU64(ctx, 8U) == 0x1122334455667788ULL);
  CHECK(ArgU32(ctx, 8U) == 0x55667788U);
  CHECK(ArgU32(mem, ctx, 9U) == 0xDEADBEEFU);
  CHECK(ArgU64(mem, ctx, 8U) == 0x1122334455667788ULL);
  CHECK(ArgS32(ctx, 9U) == static_cast<std::int32_t>(0xDEADBEEFU));
  CHECK(ArgS64(ctx, 8U) == static_cast<std::int64_t>(0x1122334455667788ULL));
  CHECK(ArgF64(ctx, 0U) == 3.5);
  CHECK(ArgF32(ctx, 0U) == 3.5F);
  CHECK(ArgPtr<std::uint8_t>(ctx, 0U) == mem.TranslateVirtual(0x1000U));

  ReturnU32(ctx, 0xABCDU);
  CHECK(ctx.r[3] == 0xABCDULL);
  ReturnS32(ctx, -5);
  CHECK(static_cast<std::int64_t>(ctx.r[3]) == -5);
  ReturnU64(ctx, 0xFEDCBA9876543210ULL);
  CHECK(ctx.r[3] == 0xFEDCBA9876543210ULL);
  ReturnStatus(ctx, x_status_invalid_handle);
  CHECK(ctx.r[3] == SignExtendStatus(x_status_invalid_handle));
  ReturnBool(ctx, true);
  CHECK(ctx.r[3] == 1ULL);
  ReturnF64(ctx, 6.25);
  CHECK(ctx.f[1] == 6.25);

  // Guest string read/write helpers (C string, ANSI_STRING, UNICODE_STRING).
  const std::uint32_t str_buf = ks.AllocateKernelMemory(256U, 16U);
  REQUIRE(WriteGuestString(mem, str_buf, "hello_xbox", 32U) == 10U);
  CHECK(ReadGuestString(mem, str_buf) == "hello_xbox");

  const std::uint32_t ansi_struct = str_buf + 64U;
  mem.Write<std::uint16_t>(ansi_struct + 0U, 10U);
  mem.Write<std::uint16_t>(ansi_struct + 2U, 32U);
  mem.Write<std::uint32_t>(ansi_struct + 4U, str_buf);
  CHECK(ReadGuestAnsiString(mem, ansi_struct) == "hello_xbox");

  const std::uint32_t uni_buf = str_buf + 128U;
  const std::uint32_t uni_struct = str_buf + 192U;
  const std::array<std::uint16_t, 4> utf16 = {'X', '3', '6', '0'};
  for (std::size_t i = 0U; i < utf16.size(); ++i) {
    mem.Write<std::uint16_t>(uni_buf + static_cast<std::uint32_t>(i * 2U), utf16[i]);
  }
  mem.Write<std::uint16_t>(uni_struct + 0U, 8U);
  mem.Write<std::uint16_t>(uni_struct + 2U, 16U);
  mem.Write<std::uint32_t>(uni_struct + 4U, uni_buf);
  CHECK(ReadGuestUnicodeString(mem, uni_struct) == "X360");

  // 2. Register HLE handler & variable; invoke both directly and via PPC `li r0, hle_id; sc; blr`.
  const std::uint32_t add_thunk =
      ks.hle_dispatcher().RegisterHandler("xboxkrnl.exe", 990U, "TestAdd", &SimpleAddShim);
  REQUIRE(ks.hle_dispatcher().IsThunkAddress(add_thunk));
  CHECK(ks.hle_dispatcher().FindThunkAddress("xboxkrnl.exe", 990U) == add_thunk);
  CHECK(ks.hle_dispatcher().FindThunkAddressByName("xboxkrnl.exe", "TestAdd") == add_thunk);

  const std::uint32_t var_addr = ks.AllocateKernelMemory(16U, 16U);
  CHECK(ks.hle_dispatcher().RegisterVariable("xboxkrnl.exe", 344U, "XboxKrnlVersion", var_addr) ==
        var_addr);

  // Execute registered HLE thunk directly via A64Backend.
  ctx.r[3] = 19U;
  ctx.r[4] = 23U;
  REQUIRE(backend.Execute(&ctx, add_thunk));
  CHECK(ctx.r[3] == 42U);

  // Execute via PPC64 `li r0, hle_id; sc; blr` import stub (exact ModuleManager pattern!).
  const ExportEntry* exp = ks.export_resolver().FindExport("xboxkrnl.exe", 990U);
  REQUIRE(exp != nullptr);
  constexpr std::uint32_t stub_addr = 0x82006000U;
  REQUIRE(mem.AllocateAt(stub_addr, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite));
  const std::array<std::uint32_t, 3> ppc_stub = {
      PpcAddi(0U, 0U, static_cast<std::int16_t>(exp->hle_id & 0xFFFFU)),
      ppc_sc,
      ppc_blr,
  };
  WriteGuestCode(mem, stub_addr, ppc_stub);
  ctx.r[3] = 100U;
  ctx.r[4] = 234U;
  REQUIRE(backend.Execute(&ctx, stub_addr));
  CHECK(ctx.r[3] == 334U);

  // 3. Calling an unimplemented metadata ordinal does NOT crash and tracks telemetry cleanly.
  const std::uint32_t unimpl_thunk = ks.hle_dispatcher().FindThunkAddress("xboxkrnl.exe", 0x0052U);
  REQUIRE(unimpl_thunk != 0U);
  ks.hle_dispatcher().SetUnimplementedDefaultStatus(x_status_not_implemented);
  REQUIRE(backend.Execute(&ctx, unimpl_thunk));
  CHECK(ctx.r[3] == SignExtendStatus(x_status_not_implemented));
  REQUIRE(backend.Execute(&ctx, unimpl_thunk));  // 2nd hit increments count, logs only once!
  CHECK(ks.hle_dispatcher().UniqueUnimplementedCount() == 1U);
  CHECK(ks.hle_dispatcher().TotalUnimplementedHits() == 2U);
  const auto hits = ks.hle_dispatcher().UnimplementedOrdinals();
  REQUIRE(hits.size() == 1U);
  CHECK(hits[0].library == "xboxkrnl.exe");
  CHECK(hits[0].ordinal == 0x0052U);
  CHECK(hits[0].name == "KeBugCheck");
  CHECK(hits[0].hit_count == 2U);

  ks.FreeKernelMemory(var_addr);
  ks.FreeKernelMemory(str_buf);
  ks.Shutdown();
  backend.Shutdown();
  mem.Shutdown();
}

// ============================================================================
// 8. Live 6-Thread MAP_JIT r13 KPCR/TLS + HLE Thunk + FPCR + 10 Boot/Shutdown Cycles
// ============================================================================

TEST_CASE("Live 6-thread MAP_JIT r13 KPCR/TLS + HLE thunk + FPCR + 10 zero-leak boot cycles",
          "[kernel][core][jit][threading]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  xello::cpu::a64::A64Backend backend;
  REQUIRE(backend.Initialize(&mem));

  // Allocate guest code page at 0x82010000 for the 6-thread PPC64 entry routine.
  constexpr std::uint32_t guest_fn_addr = 0x82010000U;
  REQUIRE(mem.AllocateAt(guest_fn_addr, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite));

  for (int cycle = 0; cycle < 10; ++cycle) {
    KernelState ks;
    REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));

    // Register HLE callback thunk.
    JitTestReport report{};
    g_jit_test_report = &report;
    const std::uint32_t report_thunk = ks.hle_dispatcher().RegisterHandler(
        "xboxkrnl.exe", 995U, "TestKernelReport", &TestKernelReportShim);
    REQUIRE(ks.hle_dispatcher().IsThunkAddress(report_thunk));

    // Assemble PPC64 function at 0x82010000 that:
    //   1. Reads KPCR.pcr_ptr (0x30(r13)) -> r4
    //   2. Single-dereferences KPCR.tls_ptr (`lwz r10, 0(r13)`) -> static `.tls` base (authentic
    //      Xbox 360 Xenon ABI verified across 8/8 retail ISOs) and stores `start_param` at +0(r10)
    //   3. Reads KPCR.current_thread (0x100(r13)) -> r11; KTHREAD.tls_address (0x68(r11)) -> r9,
    //      stores `start_param` (r3) into dynamic TLS slot 4 (`0x10(r9)`) and reloads static[0]->r5
    //   4. Reads KPCR.current_cpu (0x10C(r13)) -> r6 and KTHREAD.thread_id (0x14C(r11)) -> r7
    //   5. Calls HLE thunk `report_thunk` via mtctr + bctrl (saving/restoring LR on guest stack r1)
    //   6. Returns HLE checksum in r3 via blr!
    const auto thunk_hi = static_cast<std::int16_t>((report_thunk >> 16U) & 0xFFFFU);
    const auto thunk_lo = static_cast<std::uint16_t>(report_thunk & 0xFFFFU);
    const std::array<std::uint32_t, 19> guest_fn_words = {
        PpcMflr(0U),
        PpcStw(0U, 1U, -4),
        PpcStwu(1U, 1U, -0x80),
        PpcLwz(4U, 13U, 0x30),        // r4 = KPCR.pcr_ptr
        PpcLwz(10U, 13U, 0x00),       // r10 = KPCR.tls_ptr (direct static `.tls` base)
        PpcStw(3U, 10U, 0x00),        // static_tls[0] = start_param (r3)
        PpcLwz(11U, 13U, 0x100),      // r11 = KPCR.current_thread (KTHREAD*)
        PpcLwz(9U, 11U, 0x68),        // r9 = KTHREAD.tls_address (unified Xenon TLS base)
        PpcStw(3U, 9U, -0x10),        // dynamic TLS slot 4 at -(4 * 4) = -0x10(r9)
        PpcLwz(5U, 10U, 0x00),        // r5 = static_tls[0] (verifies direct KPCR+0x00!)
        PpcLbz(6U, 13U, 0x10C),       // r6 = KPCR.current_cpu (0..5)
        PpcLwz(7U, 11U, 0x14C),       // r7 = KTHREAD.thread_id (+0x14C)
        PpcAddis(12U, 0U, thunk_hi),  // r12 = hi16(report_thunk)
        PpcOri(12U, 12U, thunk_lo),   // r12 |= lo16(report_thunk)
        PpcMtctr(12U),                // CTR = report_thunk
        ppc_bctrl,                    // Invoke HLE thunk!
        PpcAddi(1U, 1U, 0x80),        // Pop stack frame
        PpcLwz(0U, 1U, -4),           // Reload saved LR
        PpcMtlr(0U),                  // Restore LR
    };
    // Append final blr after restoring LR.
    std::vector<std::uint32_t> full_fn(guest_fn_words.begin(), guest_fn_words.end());
    full_fn.push_back(ppc_blr);
    WriteGuestCode(mem, guest_fn_addr, full_fn);
    (void)backend.InvalidateGuestRange(guest_fn_addr, 0x100U);

    // Spawn 6 real concurrent XThreads pinned to hardware threads 0..5.
    std::array<ObjectRef<XThread>, 6> threads;
    std::array<std::uint32_t, 6> handles{};
    for (std::uint32_t cpu = 0U; cpu < 6U; ++cpu) {
      XThreadCreateParams params{};
      params.start_address = guest_fn_addr;
      params.start_param = 0x1000U + (static_cast<std::uint32_t>(cycle) * 100U) + cpu;
      params.hardware_thread = cpu;
      params.name = "guest-cpu-" + std::to_string(cpu);

      threads[cpu] = MakeObject<XThread>(&ks, std::move(params));
      REQUIRE(threads[cpu]->Create());
      REQUIRE(ks.object_table().AddHandle(threads[cpu], &handles[cpu]) == x_status_success);
    }

    // Wait for all 6 guest threads to complete via WaitMultiple(wait_all=true).
    std::array<XObject*, 6> wait_ptrs{};
    for (std::size_t i = 0U; i < 6U; ++i) {
      wait_ptrs[i] = threads[i].Get();
    }
    REQUIRE(XObject::WaitMultiple(wait_ptrs, /*wait_all=*/true, 5'000'000'000ULL) ==
            x_status_wait_0);

    for (std::uint32_t cpu = 0U; cpu < 6U; ++cpu) {
      threads[cpu]->Join();
      const std::uint32_t param = 0x1000U + (static_cast<std::uint32_t>(cycle) * 100U) + cpu;
      const std::uint32_t expected_checksum =
          (param * 31U) ^ (cpu << 16U) ^ threads[cpu]->thread_id();
      CHECK(threads[cpu]->exit_code() == expected_checksum);
      CHECK(threads[cpu]->GetTlsValue(4U) == param);
    }

    CHECK(report.calls.load() == 6U);
    CHECK(report.fpcr_valid_calls.load() == 6U);
    CHECK(report.tls_matches.load() == 6U);
    CHECK(report.current_thread_matches.load() == 6U);
    for (std::uint32_t cpu = 0U; cpu < 6U; ++cpu) {
      CHECK(report.observed_cpus[cpu].load() == 1U);
    }
    CHECK(ks.hle_dispatcher().TotalDispatchedCalls() == 6U);

    // Also add extra live kernel objects (event, mutant, semaphore, timer, notify) that are NOT
    // manually closed before Shutdown() to verify Shutdown() leaks 0 handles and 0 threads!
    auto extra_ev = MakeObject<XEvent>(&ks);
    auto extra_mut = MakeObject<XMutant>(&ks);
    auto extra_sem = MakeObject<XSemaphore>(&ks);
    auto extra_tmr = MakeObject<XTimer>(&ks);
    auto extra_not = MakeObject<XNotifyListener>(&ks);
    REQUIRE(extra_ev->Initialize(EventType::kNotificationEvent, false));
    REQUIRE(extra_mut->Initialize(false));
    REQUIRE(extra_sem->Initialize(1, 2));
    REQUIRE(extra_tmr->Initialize(TimerType::kNotificationTimer));
    REQUIRE(extra_not->Initialize(x_notify_area_all));
    (void)extra_tmr->SetTimer(-10'000'000, 100U);  // Still armed when Shutdown() hits!

    std::uint32_t tmp_h = 0U;
    REQUIRE(ks.object_table().AddHandle(extra_ev, &tmp_h) == x_status_success);
    REQUIRE(ks.object_table().AddHandle(extra_mut, &tmp_h) == x_status_success);
    REQUIRE(ks.object_table().AddHandle(extra_sem, &tmp_h) == x_status_success);
    REQUIRE(ks.object_table().AddHandle(extra_tmr, &tmp_h) == x_status_success);
    REQUIRE(ks.object_table().AddHandle(extra_not, &tmp_h) == x_status_success);

    // Drop local references before Shutdown() to confirm clean ref-count zero teardown.
    for (auto& t : threads) {
      t.Reset();
    }
    extra_ev.Reset();
    extra_mut.Reset();
    extra_sem.Reset();
    extra_tmr.Reset();
    extra_not.Reset();
    g_jit_test_report = nullptr;

    ks.Shutdown();

    // Assert 0 leaked handles, 0 leaked objects, 0 leaked threads, 0 leaked heap allocations!
    CHECK(ks.object_table().ActiveHandleCount() == 0U);
    CHECK(ks.object_table().ActiveObjectCount() == 0U);
    CHECK(ks.ActiveThreadCount() == 0U);
    CHECK(ks.RegisteredThreadCount() == 0U);
    CHECK(ks.kernel_heap().AllocationCount() == 0U);
    CHECK_FALSE(ks.timer_wheel().IsRunning());
    CHECK_FALSE(ks.dpc_dispatcher().IsRunning());
    CHECK_FALSE(ks.IsInitialized());
  }

  backend.Shutdown();
  mem.Shutdown();
}

// ============================================================================
// 9. Edge Cases, Re-Init, Host DPCs, UTF-16 Strings, Cancellation & Coverage
// ============================================================================

TEST_CASE("Kernel core edge cases: cancellation, WaitAll abandoned, UTF-16, host DPC, re-init",
          "[kernel][core][edge]") {
  // 1. XObject base & ObjectTable edge branches.
  ObjectTable table;
  std::atomic<int> live_count{0};
  std::atomic<int> closed_count{0};
  auto obj_a = MakeObject<CountingObject>(nullptr, &live_count, &closed_count);
  auto obj_b = MakeObject<CountingObject>(nullptr, &live_count, &closed_count);
  obj_a->set_name("obj_a");
  CHECK(obj_a->name() == "obj_a");
  CHECK(obj_a->IsSignaled());
  CHECK(obj_a->Wait(0ULL) == x_status_wait_0);

  std::uint32_t ha = 0U;
  REQUIRE(table.AddHandle(obj_a, &ha) == x_status_success);
  std::uint32_t dup_out = 0U;
  CHECK(table.DuplicateHandle(ha, nullptr) == x_status_invalid_parameter);
  CHECK(table.DuplicateHandle(0x8000FFFCU, &dup_out) == x_status_invalid_handle);
  CHECK(table.RetainHandle(0x8000FFFCU) == x_status_invalid_handle);
  CHECK(table.ReleaseHandle(0x8000FFFCU) == x_status_invalid_handle);
  CHECK(table.RemoveHandle(0x8000FFFCU) == x_status_invalid_handle);
  CHECK(table.AddNameMapping("bad_h", 0U) == x_status_invalid_handle);
  CHECK(table.AddNameMapping("bad_h", 0x8000FFFCU) == x_status_invalid_handle);
  CHECK(table.GetObjectByName("", &dup_out) == x_status_invalid_parameter);
  REQUIRE(table.AddNameMapping("TempName", ha) == x_status_success);
  table.RemoveNameMapping("");
  table.RemoveNameMapping("TempName");
  CHECK(table.GetObjectByName("TempName", &dup_out) == x_status_object_name_not_found);

  // Guest pointer register, duplicate same object, overwrite with obj_b, mismatched unregister,
  // Reset.
  table.RegisterGuestObject(0U, obj_a.Get());
  table.RegisterGuestObject(0x80200000U, obj_a.Get());
  table.RegisterGuestObject(0x80200000U, obj_a.Get());  // Same object no-op
  table.RegisterGuestObject(0x80200000U, obj_b.Get());  // Overwrite releases obj_a
  CHECK(table.LookupByGuestPtr(0U) == nullptr);
  CHECK(table.LookupByGuestPtr(0x80200000U) == obj_b);
  table.UnregisterGuestObject(0U);
  table.UnregisterGuestObject(0x80200000U, obj_a.Get());  // Mismatched expected -> kept
  CHECK(table.LookupByGuestPtr(0x80200000U) == obj_b);
  CHECK(table.ActiveObjectCount() == 2U);  // obj_a (handle) + obj_b (guest_ptr)
  obj_a.Reset();
  obj_b.Reset();
  table.Reset();
  CHECK(live_count.load() == 0);

  // 2. KernelState fallback heap (when 0x80100000 is pre-occupied), re-init, thread table & DPCs.
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());
  REQUIRE(mem.AllocateAt(KernelState::preferred_kernel_heap_base, 0x10000U,
                         xello::memory::PageAccess::kReadWrite));

  xello::cpu::a64::A64Backend backend;
  REQUIRE(backend.Initialize(&mem));

  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = nullptr}));
  // Re-initializing an already-initialized KernelState cleanly shuts down and restarts.
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = nullptr}));

  CHECK(ks.AllocateKernelMemory(0U) == 0U);
  ks.FreeKernelMemory(0U);
  ks.set_title_id(0x4D530919U);
  ks.set_media_id(0x11223344U);
  ks.set_process_type(2U);
  CHECK(ks.title_id() == 0x4D530919U);
  CHECK(ks.media_id() == 0x11223344U);
  CHECK(ks.process_type() == 2U);

  // Pre-register a handler overriding existing metadata ordinal (empty name inherits metadata
  // name!), then AttachA64Backend() compiles it immediately.
  const std::uint32_t pre_thunk =
      ks.hle_dispatcher().RegisterHandler("xboxkrnl.exe", 11U, "", &SimpleAddShim);
  CHECK(ks.hle_dispatcher().IsThunkAddress(pre_thunk));
  CHECK(ks.hle_dispatcher().RegisteredHandlerCount() >= 1U);
  CHECK(ks.hle_dispatcher().AllocatedThunkCount() > 0U);
  CHECK(ks.hle_dispatcher().FindThunkAddress("no_such_lib.xex", 1U) == 0U);
  CHECK(ks.hle_dispatcher().FindThunkAddressByName("xboxkrnl.exe", "NoSuchFunc") == 0U);

  ks.AttachA64Backend(&backend, /*install_resolve_callback=*/true);
  CHECK(ks.hle_dispatcher().EnsureThunkCompiled(pre_thunk) != nullptr);
  CHECK(ks.hle_dispatcher().EnsureThunkCompiled(0x12340000U) == nullptr);
  CHECK(ks.ResolveAndCompileGuestFunction(0x00000001U) == nullptr);  // Misaligned
  CHECK(ks.ResolveAndCompileGuestFunction(0x20000000U) == nullptr);  // Unallocated

  // Bad PPC opcode triggers graceful ResolveAndCompileGuestFunction nullptr return.
  constexpr std::uint32_t bad_code_addr = 0x82020000U;
  REQUIRE(mem.AllocateAt(bad_code_addr, 0x4000U, xello::memory::PageAccess::kExecuteReadWrite));
  mem.Write<std::uint32_t>(bad_code_addr, 0xFFFFFFFFU);
  CHECK(ks.ResolveAndCompileGuestFunction(bad_code_addr) == nullptr);

  // DispatchExternCall edge cases (nullptr, unknown extern namespace, unknown hle_id, multi-lib
  // sort).
  xello::cpu::ppc::PPCContext ctx{};
  ctx.virtual_membase = mem.virtual_membase();
  ks.hle_dispatcher().DispatchExternCall(nullptr, 0ULL);
  ks.hle_dispatcher().DispatchExternCall(&ctx, 0x12345678ULL);
  ctx.r[0] = 0x7FFFU;  // Unregistered hle_id via sc
  ks.hle_dispatcher().DispatchExternCall(&ctx, HleThunkDispatcher::ppc_syscall_extern_base);
  ks.hle_dispatcher().RecordUnimplementedOrdinal("xam.xex", 522U, "XamUserGetXUID");
  ks.hle_dispatcher().RecordUnimplementedOrdinal("xboxkrnl.exe", 40U, "HalReturnToFirmware");
  ks.hle_dispatcher().RecordUnimplementedOrdinal("xboxkrnl.exe", 22U, "ExTerminateThread");
  const auto unimpl_list = ks.hle_dispatcher().UnimplementedOrdinals();
  CHECK(unimpl_list.size() >= 4U);

  // Guest string edge cases: null addresses, empty strings, 2-byte & 3-byte UTF-8 from UTF-16BE.
  CHECK(ReadGuestString(mem, 0U).empty());
  CHECK(ReadGuestAnsiString(mem, 0U).empty());
  CHECK(ReadGuestUnicodeString(mem, 0U).empty());
  CHECK(WriteGuestString(mem, 0U, "abc", 8U) == 0U);

  const std::uint32_t str_area = ks.AllocateKernelMemory(256U, 16U);
  mem.Write<std::uint16_t>(str_area + 0U, 0U);
  mem.Write<std::uint32_t>(str_area + 4U, 0U);
  CHECK(ReadGuestAnsiString(mem, str_area).empty());
  CHECK(ReadGuestUnicodeString(mem, str_area).empty());

  const std::uint32_t utf16_buf = str_area + 64U;
  const std::array<std::uint16_t, 4> utf16_chars = {'A', 0x00E9U, 0x2603U, 0U};
  for (std::size_t i = 0U; i < utf16_chars.size(); ++i) {
    mem.Write<std::uint16_t>(utf16_buf + static_cast<std::uint32_t>(i * 2U), utf16_chars[i]);
  }
  mem.Write<std::uint16_t>(str_area + 16U, 8U);
  mem.Write<std::uint16_t>(str_area + 18U, 16U);
  mem.Write<std::uint32_t>(str_area + 20U, utf16_buf);
  const std::string utf8 = ReadGuestUnicodeString(mem, str_area + 16U);
  CHECK(utf8 == "A\xC3\xA9\xE2\x98\x83");

  // Host DPC dispatch via KernelState::QueueHostDpc.
  auto dpc_done = MakeObject<XEvent>(&ks);
  REQUIRE(dpc_done->Initialize(EventType::kNotificationEvent, false));
  ks.QueueHostDpc([&]() { (void)dpc_done->Set(); });
  // Infinite wait (std::nullopt) woken by host DPC!
  CHECK(dpc_done->Wait(std::nullopt) == x_status_wait_0);
  CHECK(ks.dpc_dispatcher().PendingCount() == 0U);

  // WaitAll with an abandoned XMutant returns x_status_abandoned_wait_0.
  auto ab_mut = MakeObject<XMutant>(&ks);
  REQUIRE(ab_mut->Initialize(/*initial_owner=*/true));
  REQUIRE(ab_mut->ReleaseMutant(0U, /*abandon=*/true, false) == x_status_success);
  std::array<XObject*, 2> wait_ab = {dpc_done.Get(), ab_mut.Get()};
  CHECK(XObject::WaitMultiple(wait_ab, /*wait_all=*/true, 0ULL) == x_status_abandoned_wait_0);
  REQUIRE(ab_mut->ReleaseMutant() == x_status_success);

  // Thread APIs: GetCurrentThreadId, SetTlsValue, TestAlert, DelayExecution (0/rel/abs/cancel),
  // Wait cancelled on Terminate, GetThreadById, GetAllThreads, UnregisterThread.
  CHECK(XThread::GetCurrentThreadId() == 0U);
  auto blocker_ev = MakeObject<XEvent>(&ks);
  REQUIRE(blocker_ev->Initialize(EventType::kNotificationEvent, false));
  std::atomic<bool> reached_cancel_wait{false};
  std::atomic<std::uint32_t> cancel_status{0U};
  std::atomic<std::uint32_t> alert_wait_status{0U};
  std::atomic<bool> tid_nonzero{false};
  std::atomic<bool> test_alert_ok{false};
  std::atomic<bool> yield_apc_ok{false};
  std::atomic<bool> delay_rel_ok{false};
  std::atomic<bool> delay_abs_ok{false};

  auto edge_thread =
      MakeObject<XHostThread>(&ks, "edge-worker", [&](XHostThread& self) -> std::uint32_t {
        tid_nonzero.store(XThread::GetCurrentThreadId() == self.thread_id());
        CHECK(self.SetTlsValue(7U, 0xBEEF1234U));
        CHECK(self.GetTlsValue(7U) == 0xBEEF1234U);
        CHECK_FALSE(self.SetTlsValue(9999U, 1U));
        CHECK(self.GetTlsValue(9999U) == 0U);

        // Alert() -> alertable Wait returns x_status_alerted immediately.
        self.Alert();
        alert_wait_status.store(blocker_ev->Wait(0ULL, /*alertable=*/true));

        // TestAlert with alert & with APC.
        self.Alert();
        const bool t1 = self.TestAlert();
        bool apc_ran = false;
        self.EnqueueHostApc([&]() { apc_ran = true; });
        const bool t2 = self.TestAlert();
        test_alert_ok.store(t1 && t2 && apc_ran && !self.TestAlert());

        // DelayExecution(alertable=true, 0) delivers pending APC / Alert / yield.
        bool yield_apc = false;
        self.EnqueueHostApc([&]() { yield_apc = true; });
        const std::uint32_t y1 = self.DelayExecution(true, 0);
        self.Alert();
        const std::uint32_t y2 = self.DelayExecution(true, 0);
        const std::uint32_t y3 = self.DelayExecution(false, 0);
        yield_apc_ok.store(yield_apc && y1 == x_status_user_apc && y2 == x_status_alerted &&
                           y3 == x_status_success);

        // Relative short delay & absolute past FILETIME delay.
        delay_rel_ok.store(self.DelayExecution(false, -10'000) == x_status_success);
        const auto past = static_cast<std::int64_t>(xello::base::QueryGuestSystemTime() - 10'000U);
        delay_abs_ok.store(self.DelayExecution(false, past) == x_status_success);

        // Block indefinitely until main thread cancels via Terminate().
        reached_cancel_wait.store(true, std::memory_order_release);
        cancel_status.store(blocker_ev->Wait(std::nullopt, /*alertable=*/true));
        return 5U;
      });
  REQUIRE(edge_thread->Create());
  CHECK(ks.GetThreadById(edge_thread->thread_id()) == edge_thread);
  CHECK(ks.GetThreadById(0xDEADFFFFU) == nullptr);
  CHECK(ks.GetAllThreads().size() == 1U);
  CHECK(ks.ActiveThreadCount() == 1U);

  while (!reached_cancel_wait.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  edge_thread->Terminate(5U);
  edge_thread->Join();

  CHECK(tid_nonzero.load());
  CHECK(alert_wait_status.load() == x_status_alerted);
  CHECK(test_alert_ok.load());
  CHECK(yield_apc_ok.load());
  CHECK(delay_rel_ok.load());
  CHECK(delay_abs_ok.load());
  CHECK(cancel_status.load() == x_status_cancelled);

  const std::uint32_t edge_tid = edge_thread->thread_id();
  ks.UnregisterThread(edge_tid);
  CHECK(ks.GetThreadById(edge_tid) == nullptr);
  edge_thread->CleanupGuestResources();

  // Standalone XHostThread with kernel_state == nullptr cleans up safely on destruction.
  std::atomic<bool> standalone_ran{false};
  {
    auto standalone =
        MakeObject<XHostThread>(nullptr, "standalone", [&](XHostThread& /*self*/) -> std::uint32_t {
          standalone_ran.store(true, std::memory_order_release);
          return 12U;
        });
    REQUIRE(standalone->Create());
    standalone->Join();
    CHECK(standalone->exit_code() == 12U);
  }
  CHECK(standalone_ran.load());

  // XThread with unmapped start_address exits cleanly with x_status_unsuccessful.
  auto bad_entry_thread = MakeObject<XThread>(
      &ks, XThreadCreateParams{.start_address = 0x20000000U, .name = "bad-entry"});
  REQUIRE(bad_entry_thread->Create());
  bad_entry_thread->Join();
  CHECK(bad_entry_thread->exit_code() == x_status_unsuccessful);

  ks.RequestTitleTermination(99U);
  CHECK(ks.IsTitleTerminationRequested());
  CHECK(ks.title_exit_code() == 99U);
  CHECK(ks.ResolveAndCompileGuestFunction(bad_code_addr) == nullptr);

  ks.FreeKernelMemory(str_area);
  ks.AttachA64Backend(nullptr);
  ks.Shutdown();
  backend.Shutdown();
  mem.Shutdown();
}

// ============================================================================
// 10. Guarded Guest Fault Capture, HLE/SIGUSR1 Termination Unwind & Telemetry
// ============================================================================

namespace {

void TerminateSelfShim(KernelState& /*ks*/, xello::cpu::ppc::PPCContext& ctx) {
  const std::uint32_t exit_code = ArgU32(ctx, 0U);
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    cur->Terminate(exit_code);
  }
}

}  // namespace

TEST_CASE("Guarded guest fault capture, HLE/SIGUSR1 unwind, and KernelState telemetry",
          "[kernel][core][guarded]") {
  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  xello::cpu::a64::A64Backend backend;
  REQUIRE(backend.Initialize(&mem));

  KernelState ks;
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));

  constexpr std::uint32_t code_base = 0x82040000U;
  REQUIRE(mem.AllocateAt(code_base, 0x10000U, xello::memory::PageAccess::kExecuteReadWrite));

  // 1. Guarded guest memory fault in XThread::Execute() is caught cleanly without crashing host.
  constexpr std::uint32_t fault_fn_addr = code_base + 0x0000U;
  const std::array<std::uint32_t, 3> fault_ppc = {
      PpcAddis(4U, 0U, 0x5000),  // lis r4, 0x5000 (unmapped guest VA 0x50000000)
      PpcLwz(3U, 4U, 0),         // lwz r3, 0(r4)  -> SIGSEGV caught by ExecuteGuarded!
      ppc_blr,
  };
  WriteGuestCode(mem, fault_fn_addr, fault_ppc);

  CHECK_FALSE(ks.has_guest_fault());
  CHECK(ks.total_threads_created() == 0U);
  CHECK(ks.max_concurrent_threads() == 0U);

  auto faulting_thread = MakeObject<XThread>(
      &ks, XThreadCreateParams{.start_address = fault_fn_addr, .name = "fault-worker"});
  REQUIRE(faulting_thread->Create());
  faulting_thread->Join();

  CHECK(faulting_thread->is_terminated());
  CHECK(faulting_thread->exit_code() == x_status_unsuccessful);
  CHECK(ks.has_guest_fault());
  const GuestFaultSummary fault = ks.guest_fault();
  CHECK(fault.occurred);
  CHECK(fault.thread_id == faulting_thread->thread_id());
  CHECK(fault.kind ==
        static_cast<std::uint8_t>(xello::cpu::a64::GuestFaultKind::kGuestMemoryFault));
  CHECK(fault.guest_addr == 0x50000000U);
  CHECK(ks.total_threads_created() == 1U);
  CHECK(ks.max_concurrent_threads() == 1U);

  // 2. Re-Initialize resets telemetry & fault summary; ExecuteGuestCallback() also guards faults.
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));
  CHECK_FALSE(ks.has_guest_fault());
  CHECK(ks.total_threads_created() == 0U);
  CHECK(ks.max_concurrent_threads() == 0U);

  std::atomic<std::uint64_t> cb_result{0xFFFFFFFFULL};
  auto cb_host_thread =
      MakeObject<XHostThread>(&ks, "cb-fault-worker", [&](XHostThread& self) -> std::uint32_t {
        cb_result.store(self.ExecuteGuestCallback(fault_fn_addr), std::memory_order_release);
        return 0U;
      });
  REQUIRE(cb_host_thread->Create());
  cb_host_thread->Join();
  CHECK(cb_result.load(std::memory_order_acquire) == 0ULL);
  CHECK(ks.has_guest_fault());
  CHECK(ks.guest_fault().thread_id == cb_host_thread->thread_id());

  // 3. HLE termination unwind via siglongjmp prevents terminated PPC code from resuming.
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));
  const std::uint32_t term_thunk = ks.hle_dispatcher().RegisterHandler(
      "xboxkrnl.exe", 901U, "TestTerminateSelf", &TerminateSelfShim);
  REQUIRE(ks.hle_dispatcher().IsThunkAddress(term_thunk));

  const std::uint32_t sentinel_va = ks.AllocateKernelMemory(64U, 16U);
  REQUIRE(sentinel_va != 0U);
  mem.Write<std::uint32_t>(sentinel_va, 0U);

  constexpr std::uint32_t hle_unwind_fn_addr = code_base + 0x0100U;
  const std::array<std::uint32_t, 15> hle_unwind_ppc = {
      PpcMflr(0U),
      PpcStwu(1U, 1U, -64),
      PpcStw(0U, 1U, 68),
      PpcAddis(12U, 0U, static_cast<std::int16_t>(term_thunk >> 16U)),
      PpcOri(12U, 12U, static_cast<std::uint16_t>(term_thunk & 0xFFFFU)),
      PpcMtctr(12U),
      PpcAddi(3U, 0U, 0x1337),  // r3 = exit_code 0x1337
      ppc_bctrl,                // calls TerminateSelfShim -> must siglongjmp out!
      // Unreachable if DispatchExternCall unwinds cleanly:
      PpcAddis(6U, 0U, static_cast<std::int16_t>(sentinel_va >> 16U)),
      PpcOri(6U, 6U, static_cast<std::uint16_t>(sentinel_va & 0xFFFFU)),
      PpcAddis(5U, 0U, static_cast<std::int16_t>(0xDEAD)),
      PpcOri(5U, 5U, 0xBEEFU),
      PpcStw(5U, 6U, 0),
      PpcAddi(1U, 1U, 64),
      ppc_blr,
  };
  WriteGuestCode(mem, hle_unwind_fn_addr, hle_unwind_ppc);

  auto hle_term_thread = MakeObject<XThread>(
      &ks, XThreadCreateParams{.start_address = hle_unwind_fn_addr, .name = "hle-unwind-worker"});
  REQUIRE(hle_term_thread->Create());
  hle_term_thread->Join();

  CHECK(hle_term_thread->is_terminated());
  CHECK(hle_term_thread->exit_code() == 0x1337U);
  CHECK_FALSE(ks.has_guest_fault());
  CHECK(mem.Read<std::uint32_t>(sentinel_va) == 0U);

  // 4. Pure-JIT tight PPC spin loop (0 HLE calls) cancelled cleanly via SIGUSR1 in Join() +
  //    RequestTitleTermination() waking concurrent waiting threads + concurrency telemetry.
  REQUIRE(ks.Initialize(KernelConfig{.memory = &mem, .a64_backend = &backend}));
  const std::uint32_t ready_va = ks.AllocateKernelMemory(64U, 16U);
  REQUIRE(ready_va != 0U);
  mem.Write<std::uint32_t>(ready_va + 0U, 0U);
  mem.Write<std::uint32_t>(ready_va + 4U, 0U);

  // Guest PPC function: writes 1 to [r3] (signaling it entered MAP_JIT), then loops forever (`b
  // .`).
  constexpr std::uint32_t spin_fn_addr = code_base + 0x0200U;
  constexpr std::uint32_t ppc_b_self = 0x48000000U;
  const std::array<std::uint32_t, 3> spin_ppc = {
      PpcAddi(5U, 0U, 1),  // li r5, 1
      PpcStw(5U, 3U, 0),   // stw r5, 0(r3)
      ppc_b_self,          // b .  (pure-JIT infinite spin loop!)
  };
  WriteGuestCode(mem, spin_fn_addr, spin_ppc);

  auto unsignaled_ev = MakeObject<XEvent>(&ks);
  REQUIRE(unsignaled_ev->Initialize(EventType::kNotificationEvent, false));
  std::atomic<bool> waiter_entered{false};
  std::atomic<std::uint32_t> waiter_status{0U};

  auto spin_t1 = MakeObject<XThread>(&ks, XThreadCreateParams{
                                              .start_address = spin_fn_addr,
                                              .start_param = ready_va + 0U,
                                              .name = "spin-worker-1",
                                          });
  auto spin_t2 = MakeObject<XThread>(&ks, XThreadCreateParams{
                                              .start_address = spin_fn_addr,
                                              .start_param = ready_va + 4U,
                                              .name = "spin-worker-2",
                                          });
  auto wait_t3 =
      MakeObject<XHostThread>(&ks, "wait-worker-3", [&](XHostThread& /*self*/) -> std::uint32_t {
        waiter_entered.store(true, std::memory_order_release);
        waiter_status.store(unsignaled_ev->Wait(std::nullopt, true), std::memory_order_release);
        return 0U;
      });

  REQUIRE(spin_t1->Create());
  REQUIRE(spin_t2->Create());
  REQUIRE(wait_t3->Create());

  // Wait until both spinning threads are confirmed live inside MAP_JIT and waiter is blocked.
  while (mem.Read<std::uint32_t>(ready_va + 0U) == 0U ||
         mem.Read<std::uint32_t>(ready_va + 4U) == 0U ||
         !waiter_entered.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }

  CHECK(ks.total_threads_created() == 3U);
  CHECK(ks.max_concurrent_threads() == 3U);

  // RequestTitleTermination must cancel all 3 threads (spin loops via SIGUSR1 + blocked wait).
  ks.RequestTitleTermination(0x777U);
  CHECK(ks.ResolveAndCompileGuestFunction(spin_fn_addr) == nullptr);

  spin_t1->Join();
  spin_t2->Join();
  wait_t3->Join();

  CHECK(spin_t1->is_terminated());
  CHECK(spin_t2->is_terminated());
  CHECK(wait_t3->is_terminated());
  CHECK(spin_t1->exit_code() == 0x777U);
  CHECK(spin_t2->exit_code() == 0x777U);
  CHECK(waiter_status.load(std::memory_order_acquire) == x_status_cancelled);
  CHECK_FALSE(ks.has_guest_fault());

  spin_t1.Reset();
  spin_t2.Reset();
  wait_t3.Reset();
  unsignaled_ev.Reset();

  ks.Shutdown();
  CHECK(ks.object_table().ActiveHandleCount() == 0U);
  CHECK(ks.object_table().ActiveObjectCount() == 0U);
  CHECK(ks.RegisteredThreadCount() == 0U);
  CHECK(ks.ActiveThreadCount() == 0U);

  backend.Shutdown();
  mem.Shutdown();
}
