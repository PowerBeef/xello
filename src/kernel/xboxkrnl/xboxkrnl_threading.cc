// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/logging.h"
#include "xello/base/threading.h"
#include "xello/cpu/a64/a64_backend.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xevent.h"
#include "xello/kernel/xmutant.h"
#include "xello/kernel/xsemaphore.h"
#include "xello/kernel/xthread.h"
#include "xello/kernel/xtimer.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <vector>

namespace xello::kernel::xboxkrnl {

namespace {

inline constexpr std::uint8_t k_dispatcher_notification_event = 0U;
inline constexpr std::uint8_t k_dispatcher_sync_event = 1U;
inline constexpr std::uint8_t k_dispatcher_mutant = 2U;
inline constexpr std::uint8_t k_dispatcher_semaphore = 5U;
inline constexpr std::uint8_t k_dispatcher_thread = 6U;
inline constexpr std::uint8_t k_dispatcher_notification_timer = 8U;
inline constexpr std::uint8_t k_dispatcher_sync_timer = 9U;

[[nodiscard]] ObjectRef<XThread> ResolveGuestThreadPtr(KernelState& ks, std::uint32_t thread_ptr) {
  if (thread_ptr == 0U || thread_ptr == x_current_thread_handle) {
    if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
      return RetainObject(cur);
    }
    return {};
  }
  if (ObjectRef<XThread> by_ptr = ks.object_table().LookupByGuestPtr<XThread>(thread_ptr); by_ptr) {
    return by_ptr;
  }
  return ks.object_table().LookupObject<XThread>(thread_ptr);
}

[[nodiscard]] std::uint32_t CurrentIrql(KernelState& ks, const cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  if (XThread* cur = XThread::GetCurrentThread();
      cur != nullptr && cur->kpcr_guest_addr() != 0U && mem != nullptr && mem->IsInitialized()) {
    return mem->Read<std::uint8_t>(cur->kpcr_guest_addr() + offsetof(GuestKpcr, current_irql));
  }
  if (ctx.r[13] != 0ULL && mem != nullptr && mem->IsInitialized()) {
    const auto kpcr_va = static_cast<std::uint32_t>(ctx.r[13]);
    if (mem->shadow_page_table().LoadAddress(kpcr_va).IsAllocated()) {
      return mem->Read<std::uint8_t>(kpcr_va + offsetof(GuestKpcr, current_irql));
    }
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  const std::uint32_t tid = XObject::CurrentWaiterThreadId();
  if (const auto it = state->host_thread_irql.find(tid); it != state->host_thread_irql.end()) {
    return it->second;
  }
  return 0U;
}

void SetCurrentIrql(KernelState& ks, const cpu::ppc::PPCContext& ctx, std::uint32_t new_irql) {
  memory::Memory* mem = ks.memory();
  const auto irql_byte = static_cast<std::uint8_t>(new_irql & 0xFFU);
  if (XThread* cur = XThread::GetCurrentThread();
      cur != nullptr && cur->kpcr_guest_addr() != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint8_t>(cur->kpcr_guest_addr() + offsetof(GuestKpcr, current_irql), irql_byte);
    return;
  }
  if (ctx.r[13] != 0ULL && mem != nullptr && mem->IsInitialized()) {
    const auto kpcr_va = static_cast<std::uint32_t>(ctx.r[13]);
    if (mem->shadow_page_table().LoadAddress(kpcr_va).IsAllocated()) {
      mem->Write<std::uint8_t>(kpcr_va + offsetof(GuestKpcr, current_irql), irql_byte);
      return;
    }
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  state->host_thread_irql[XObject::CurrentWaiterThreadId()] = irql_byte;
}

[[nodiscard]] constexpr std::uint32_t EncodeBeI32(std::int32_t value) noexcept {
  return base::ByteSwap(static_cast<std::uint32_t>(value));
}

[[nodiscard]] constexpr std::int32_t DecodeBeI32(std::uint32_t raw_be) noexcept {
  return static_cast<std::int32_t>(base::ByteSwap(raw_be));
}

[[nodiscard]] constexpr std::uint32_t EncodeBeU32(std::uint32_t value) noexcept {
  return base::ByteSwap(value);
}

inline constexpr std::uint32_t k_be_unlocked_lock_count = 0xFFFFFFFFU;  // BE(-1)
inline constexpr std::uint32_t k_be_one = 0x01000000U;                  // BE(1)

static_assert(EncodeBeI32(-1) == k_be_unlocked_lock_count);
static_assert(EncodeBeI32(1) == k_be_one);
static_assert(offsetof(GuestRtlCriticalSection, header) == 0x00U);
static_assert(offsetof(GuestRtlCriticalSection, lock_count) == 0x10U);
static_assert(offsetof(GuestRtlCriticalSection, recursion_count) == 0x14U);
static_assert(offsetof(GuestRtlCriticalSection, owning_thread) == 0x18U);
static_assert(std::atomic_ref<std::uint32_t>::required_alignment <= 4U);
static_assert(std::atomic_ref<std::uint32_t>::is_always_lock_free);

// Atomically adds `delta` to a big-endian 32-bit signed word in guest RAM and returns the NEW
// host-endian signed value. Uses unsigned addition to avoid signed overflow UB.
[[nodiscard]] std::int32_t AtomicAddBeI32(std::atomic_ref<std::uint32_t> word, std::int32_t delta,
                                          std::memory_order order) noexcept {
  std::uint32_t expected_be = word.load(std::memory_order_relaxed);
  while (true) {
    const std::uint32_t next_host = base::ByteSwap(expected_be) + static_cast<std::uint32_t>(delta);
    const std::uint32_t desired_be = base::ByteSwap(next_host);
    if (word.compare_exchange_weak(expected_be, desired_be, order, std::memory_order_relaxed)) {
      return static_cast<std::int32_t>(next_host);
    }
  }
}

[[nodiscard]] std::shared_ptr<CriticalSectionHostState> FindExistingCriticalSection(
    KernelState& ks, std::uint32_t cs_ptr) {
  const auto state = GetXboxkrnlState(ks);
  if (state->critical_section_entry_count.load(std::memory_order_acquire) == 0U) {
    return nullptr;
  }
  std::scoped_lock lock(state->sync_mutex);
  if (const auto it = state->critical_sections.find(cs_ptr); it != state->critical_sections.end()) {
    return it->second;
  }
  return nullptr;
}

[[nodiscard]] std::shared_ptr<CriticalSectionHostState> GetOrCreateCriticalSection(
    KernelState& ks, std::uint32_t cs_ptr) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  auto& entry = state->critical_sections[cs_ptr];
  if (!entry) {
    entry = std::make_shared<CriticalSectionHostState>();
    state->critical_section_entry_count.fetch_add(1U, std::memory_order_release);
  }
  return entry;
}

[[nodiscard]] bool IsWaitStopping(const KernelState& ks) noexcept {
  if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
    return true;
  }
  if (const XThread* cur = XThread::GetCurrentThread();
      cur != nullptr && cur->IsTerminationRequested()) {
    return true;
  }
  return false;
}

[[nodiscard]] bool IsGuestRangeAllocated(const memory::Memory* mem, std::uint32_t addr,
                                         std::size_t size) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || addr == 0U || size == 0U) {
    return false;
  }
  const std::uint64_t end =
      static_cast<std::uint64_t>(addr) + static_cast<std::uint64_t>(size) - 1ULL;
  if (end > 0xFFFFFFFFULL) {
    return false;
  }
  return mem->shadow_page_table().LoadAddress(addr).IsAllocated() &&
         mem->shadow_page_table().LoadAddress(static_cast<std::uint32_t>(end)).IsAllocated();
}

[[nodiscard]] bool IsGuestRangeWritable(const memory::Memory* mem, std::uint32_t addr,
                                        std::size_t size) noexcept {
  if (mem == nullptr || !mem->IsInitialized() || addr == 0U || size == 0U) {
    return false;
  }
  const std::uint64_t end_excl =
      static_cast<std::uint64_t>(addr) + static_cast<std::uint64_t>(size);
  if (end_excl > 0x100000000ULL) {
    return false;
  }
  if (memory::Memory::OverlapsMmioWindow(addr, size)) {
    return false;
  }
  const auto end_incl = static_cast<std::uint32_t>(end_excl - 1ULL);
  const auto first = mem->shadow_page_table().LoadAddress(addr);
  if (!first.IsAllocated() || !first.IsReadable() || !first.IsWritable()) {
    return false;
  }
  if ((addr ^ end_incl) >= memory::guest_page_size_4k) {
    const auto last = mem->shadow_page_table().LoadAddress(end_incl);
    if (!last.IsAllocated() || !last.IsReadable() || !last.IsWritable()) {
      return false;
    }
  }
  return true;
}

struct FastGuestCsView {
  std::uint8_t* base = nullptr;

  [[nodiscard]] std::atomic_ref<std::uint8_t> HeaderType() const noexcept {
    return std::atomic_ref<std::uint8_t>(base[0]);
  }
  [[nodiscard]] std::atomic_ref<std::uint8_t> HeaderAbsolute() const noexcept {
    return std::atomic_ref<std::uint8_t>(base[1]);
  }
  [[nodiscard]] std::atomic_ref<std::uint8_t> HeaderSize() const noexcept {
    return std::atomic_ref<std::uint8_t>(base[2]);
  }
  [[nodiscard]] std::atomic_ref<std::uint8_t> HeaderInserted() const noexcept {
    return std::atomic_ref<std::uint8_t>(base[3]);
  }
  [[nodiscard]] std::atomic_ref<std::uint32_t> LockCount() const noexcept {
    return std::atomic_ref<std::uint32_t>(
        *reinterpret_cast<std::uint32_t*>(base + offsetof(GuestRtlCriticalSection, lock_count)));
  }
  [[nodiscard]] std::atomic_ref<std::uint32_t> RecursionCount() const noexcept {
    return std::atomic_ref<std::uint32_t>(*reinterpret_cast<std::uint32_t*>(
        base + offsetof(GuestRtlCriticalSection, recursion_count)));
  }
  [[nodiscard]] std::atomic_ref<std::uint32_t> OwningThread() const noexcept {
    return std::atomic_ref<std::uint32_t>(
        *reinterpret_cast<std::uint32_t*>(base + offsetof(GuestRtlCriticalSection, owning_thread)));
  }
};

[[nodiscard]] bool TryGetFastGuestCs(memory::Memory* mem, std::uint32_t cs_ptr,
                                     FastGuestCsView* out_view) noexcept {
  if ((cs_ptr & 3U) != 0U || !IsGuestRangeWritable(mem, cs_ptr, sizeof(GuestRtlCriticalSection))) {
    return false;
  }
  const std::uint64_t end_excl =
      static_cast<std::uint64_t>(cs_ptr) + sizeof(GuestRtlCriticalSection);
  if (cs_ptr < memory::physical_mirror_4k_base && end_excl > memory::physical_mirror_4k_base) {
    return false;
  }
  out_view->base = mem->TranslateVirtual(cs_ptr);
  return true;
}

void SyncGuestCriticalSectionFallbackFields(memory::Memory* mem, std::uint32_t cs_ptr,
                                            const CriticalSectionHostState& cs) {
  if (!IsGuestRangeWritable(mem, cs_ptr, sizeof(GuestRtlCriticalSection))) {
    return;
  }
  const std::int32_t lock_count =
      (cs.fallback_owner_thread_id == 0U)
          ? -1
          : (cs.fallback_recursion_count - 1 + cs.fallback_waiter_count);
  mem->Write<std::uint32_t>(cs_ptr + offsetof(GuestRtlCriticalSection, lock_count),
                            static_cast<std::uint32_t>(lock_count));
  mem->Write<std::uint32_t>(cs_ptr + offsetof(GuestRtlCriticalSection, recursion_count),
                            static_cast<std::uint32_t>(cs.fallback_recursion_count));
  mem->Write<std::uint32_t>(cs_ptr + offsetof(GuestRtlCriticalSection, owning_thread),
                            cs.fallback_owner_thread_id);
}

[[nodiscard]] std::shared_ptr<RwLockHostState> GetOrCreateRwLock(KernelState& ks,
                                                                 std::uint32_t lock_ptr) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  auto& entry = state->rw_locks[lock_ptr];
  if (!entry) {
    entry = std::make_shared<RwLockHostState>();
  }
  return entry;
}

void SyncGuestRwLockWord(memory::Memory* mem, std::uint32_t lock_ptr, const RwLockHostState& rw) {
  if (!IsGuestRangeAllocated(mem, lock_ptr, sizeof(std::uint32_t))) {
    return;
  }
  const std::uint32_t word = (rw.exclusive_owner_thread_id != 0U)
                                 ? (0x80000000U | (rw.exclusive_recursion & 0x7FFFFFFFU))
                                 : (rw.total_shared_count & 0x7FFFFFFFU);
  mem->Write<std::uint32_t>(lock_ptr, word);
}

[[nodiscard]] const void* RwExclusiveWaitKey(const RwLockHostState* rw) noexcept {
  return static_cast<const void*>(rw);
}

[[nodiscard]] const void* RwSharedWaitKey(const RwLockHostState* rw) noexcept {
  return static_cast<const void*>(reinterpret_cast<const std::uint8_t*>(rw) + 1U);
}

struct ScopedKeyedWaiter {
  WaitCoordinator& coord;
  XThread* thread = nullptr;
  WaiterNode node{};
  bool active = false;

  ScopedKeyedWaiter(WaitCoordinator& c, const void* key, XThread* thr) : coord(c), thread(thr) {
    node.park = coord.AcquireParkStateLocked();
    coord.RegisterWaiterLocked(&node);
    if (key != nullptr) {
      coord.RegisterKeyedWaiterLocked(key, &node);
    }
    if (thread != nullptr) {
      thread->AttachActiveWaiterLocked(&node);
    }
    active = true;
  }

  void EndLocked() noexcept {
    if (!active) {
      return;
    }
    if (thread != nullptr) {
      thread->DetachActiveWaiterLocked(&node);
    }
    coord.UnregisterKeyedWaiterLocked(&node);
    coord.UnregisterWaiterLocked(&node);
    coord.ReleaseParkStateLocked(node.park);
    node.park = nullptr;
    active = false;
  }

  ~ScopedKeyedWaiter() noexcept { EndLocked(); }

  ScopedKeyedWaiter(const ScopedKeyedWaiter&) = delete;
  ScopedKeyedWaiter& operator=(const ScopedKeyedWaiter&) = delete;
};

void AcquireGuestSpinLock(KernelState& ks, std::uint32_t lock_ptr) {
  memory::Memory* mem = ks.memory();
  if ((lock_ptr & 3U) != 0U || !IsGuestRangeWritable(mem, lock_ptr, sizeof(std::uint32_t))) {
    return;
  }
  auto* host_word = reinterpret_cast<std::uint32_t*>(mem->TranslateVirtual(lock_ptr));
  std::atomic_ref<std::uint32_t> atomic_word(*host_word);
  const std::uint32_t token = base::ByteSwap(XObject::CurrentWaiterThreadId() | 1U);
  std::uint32_t expected = 0U;
  if (atomic_word.compare_exchange_strong(expected, token, std::memory_order_acquire,
                                          std::memory_order_relaxed)) {
    return;
  }

  static const base::GuestSpinBackoffPolicy policy =
      base::QueryCoreTopology().RecommendedGuestSpinBackoff();
  std::uint32_t spin_iters = 0U;
  while (!IsWaitStopping(ks)) {
    if (atomic_word.load(std::memory_order_relaxed) == 0U) {
      expected = 0U;
      if (atomic_word.compare_exchange_weak(expected, token, std::memory_order_acquire,
                                            std::memory_order_relaxed)) {
        return;
      }
    }
    ++spin_iters;
    if (spin_iters <= policy.spinlock_pause_iters) {
#if defined(__aarch64__)
      asm volatile("yield" ::: "memory");
#endif
    } else if (spin_iters <= policy.spinlock_pause_iters + policy.fast_yield_quanta) {
      std::this_thread::yield();
    } else {
      const std::uint32_t sleep_us =
          (spin_iters <= policy.spinlock_pause_iters + policy.tier2_streak) ? policy.tier1_sleep_us
                                                                            : policy.tier2_sleep_us;
      std::this_thread::sleep_for(std::chrono::microseconds(sleep_us));
    }
  }
}

void ReleaseGuestSpinLock(KernelState& ks, std::uint32_t lock_ptr) {
  memory::Memory* mem = ks.memory();
  if ((lock_ptr & 3U) != 0U || !IsGuestRangeWritable(mem, lock_ptr, sizeof(std::uint32_t))) {
    return;
  }
  auto* host_word = reinterpret_cast<std::uint32_t*>(mem->TranslateVirtual(lock_ptr));
  std::atomic_ref<std::uint32_t>(*host_word).store(0U, std::memory_order_release);
}

[[nodiscard]] bool TryAcquireGuestSpinLock(KernelState& ks, std::uint32_t lock_ptr) {
  memory::Memory* mem = ks.memory();
  if ((lock_ptr & 3U) != 0U || !IsGuestRangeWritable(mem, lock_ptr, sizeof(std::uint32_t))) {
    return false;
  }
  auto* host_word = reinterpret_cast<std::uint32_t*>(mem->TranslateVirtual(lock_ptr));
  const std::uint32_t token = base::ByteSwap(XObject::CurrentWaiterThreadId() | 1U);
  std::uint32_t expected = 0U;
  return std::atomic_ref<std::uint32_t>(*host_word)
      .compare_exchange_strong(expected, token, std::memory_order_acquire,
                               std::memory_order_relaxed);
}

void UpdateGuestDispatcherSignalState(memory::Memory* mem, std::uint32_t guest_ptr,
                                      std::int32_t signal_state) {
  if (mem == nullptr || !mem->IsInitialized() || guest_ptr == 0U) {
    return;
  }
  mem->Write<std::uint32_t>(guest_ptr + offsetof(GuestDispatcherHeader, signal_state),
                            static_cast<std::uint32_t>(signal_state));
}

void UpdateGuestTimestampBundle(KernelState& ks) {
  ks.RefreshKeTimeStampBundle();
}

}  // namespace

// ============================================================================
// Shared Internal Helpers
// ============================================================================

std::optional<std::uint64_t> ReadNtTimeoutNs(const memory::Memory& mem,
                                             std::uint32_t timeout_ptr) noexcept {
  if (timeout_ptr == 0U || !mem.IsInitialized()) {
    return std::nullopt;
  }
  const auto raw = static_cast<std::int64_t>(mem.Read<std::uint64_t>(timeout_ptr));
  if (raw == 0) {
    return 0ULL;
  }
  // Clamp to 1 year in nanoseconds using unsigned arithmetic so INT64_MIN and huge intervals
  // never trigger signed-negation UB or overflow std::chrono::nanoseconds / steady_clock.
  constexpr std::uint64_t max_safe_ns = 365ULL * 24ULL * 3600ULL * 1'000'000'000ULL;
  constexpr std::uint64_t max_safe_100ns = max_safe_ns / 100ULL;

  if (raw < 0) {
    const std::uint64_t rel_100ns = 0ULL - static_cast<std::uint64_t>(raw);
    return (rel_100ns >= max_safe_100ns) ? max_safe_ns : (rel_100ns * 100ULL);
  }
  const std::uint64_t now_ft = base::QueryGuestSystemTime();
  const auto target_ft = static_cast<std::uint64_t>(raw);
  if (target_ft <= now_ft) {
    return 0ULL;
  }
  const std::uint64_t delta_100ns = target_ft - now_ft;
  return (delta_100ns >= max_safe_100ns) ? max_safe_ns : (delta_100ns * 100ULL);
}

std::string ResolveObjectAttributesName(const memory::Memory& mem, std::uint32_t obj_attr_ptr) {
  if (obj_attr_ptr == 0U || !mem.IsInitialized()) {
    return {};
  }
  GuestObjectAttributes attr{};
  mem.CopyFromGuest(&attr, obj_attr_ptr, sizeof(attr));
  return ReadGuestAnsiString(mem, attr.object_name_ptr.Value());
}

ObjectRef<XObject> ResolveKernelDispatcherObject(KernelState& ks, std::uint32_t guest_ptr) {
  if (guest_ptr == 0U) {
    return {};
  }
  if (ObjectRef<XObject> existing = ks.object_table().LookupByGuestPtr(guest_ptr); existing) {
    return existing;
  }

  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    return {};
  }
  // Never dereference unmapped guest pointers inside host CopyFromGuest/memcpy.
  if (!mem->shadow_page_table().LoadAddress(guest_ptr).IsAllocated() ||
      !mem->shadow_page_table()
           .LoadAddress(guest_ptr + static_cast<std::uint32_t>(sizeof(GuestDispatcherHeader)) - 1U)
           .IsAllocated()) {
    return {};
  }

  // Lazy materialization for guest-inline-initialized NT DISPATCHER_HEADER structs.
  GuestDispatcherHeader hdr{};
  mem->CopyFromGuest(&hdr, guest_ptr, sizeof(hdr));
  const std::int32_t signal_state = hdr.signal_state.Value();

  switch (hdr.type) {
    case k_dispatcher_notification_event:
    case k_dispatcher_sync_event: {
      auto ev = MakeObject<XEvent>(&ks);
      const EventType ev_type = (hdr.type == k_dispatcher_notification_event)
                                    ? EventType::kNotificationEvent
                                    : EventType::kSynchronizationEvent;
      if (ev->Initialize(ev_type, signal_state != 0)) {
        return ks.object_table().RegisterGuestObjectIfAbsent(guest_ptr, ev.Get());
      }
      break;
    }
    case k_dispatcher_mutant: {
      auto mut = MakeObject<XMutant>(&ks);
      bool ok = false;
      if (signal_state > 0) {
        ok = mut->Initialize(/*initial_owner=*/false);
      } else {
        // Never assign ownership of an already-held lazy KMUTANT to the waiting thread!
        // Resolve the guest KMUTANT.OwnerThread (+0x18) when present, otherwise use a sentinel
        // non-waiter owner ID so mutual exclusion is preserved.
        std::uint32_t owner_tid = XMutant::k_unknown_owner_thread_id;
        if (IsGuestRangeAllocated(mem, guest_ptr + 0x18U, sizeof(std::uint32_t))) {
          const auto owner_kthread_ptr = mem->Read<std::uint32_t>(guest_ptr + 0x18U);
          if (owner_kthread_ptr != 0U) {
            if (ObjectRef<XThread> owner_thr =
                    ks.object_table().LookupByGuestPtr<XThread>(owner_kthread_ptr);
                owner_thr) {
              owner_tid = owner_thr->thread_id();
            }
          }
        }
        const std::uint64_t neg_state = 0ULL - static_cast<std::uint64_t>(signal_state);
        const std::uint64_t depth64 =
            std::min<std::uint64_t>(1ULL + neg_state, std::numeric_limits<std::uint32_t>::max());
        ok = mut->InitializeWithOwner(owner_tid, static_cast<std::uint32_t>(depth64));
      }
      if (ok) {
        return ks.object_table().RegisterGuestObjectIfAbsent(guest_ptr, mut.Get());
      }
      break;
    }
    case k_dispatcher_semaphore: {
      const auto limit = static_cast<std::int32_t>(mem->Read<std::uint32_t>(guest_ptr + 16U));
      const auto max_count = std::max<std::int32_t>({1, limit, signal_state});
      const std::int32_t init_count = std::clamp<std::int32_t>(signal_state, 0, max_count);
      auto sem = MakeObject<XSemaphore>(&ks);
      if (sem->Initialize(init_count, max_count)) {
        return ks.object_table().RegisterGuestObjectIfAbsent(guest_ptr, sem.Get());
      }
      break;
    }
    case k_dispatcher_notification_timer:
    case k_dispatcher_sync_timer: {
      auto timer = MakeObject<XTimer>(&ks);
      const TimerType t_type = (hdr.type == k_dispatcher_notification_timer)
                                   ? TimerType::kNotificationTimer
                                   : TimerType::kSynchronizationTimer;
      if (timer->Initialize(t_type)) {
        return ks.object_table().RegisterGuestObjectIfAbsent(guest_ptr, timer.Get());
      }
      break;
    }
    case k_dispatcher_thread:
    default:
      break;
  }

  return {};
}

// ============================================================================
// Threads
// ============================================================================

void ExCreateThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t stack_size = ArgU32(ctx, 1U);
  const std::uint32_t thread_id_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t xapi_thread_startup = ArgGuestAddr(ctx, 3U);
  const std::uint32_t start_address = ArgGuestAddr(ctx, 4U);
  const std::uint32_t start_context = ArgU32(ctx, 5U);
  const std::uint32_t creation_flags = ArgU32(ctx, 6U);

  const bool caller_suspended = (creation_flags & x_create_suspended) != 0U;
  const bool use_xapi_startup = (xapi_thread_startup != 0U);

  // Xbox 360 hardware thread selector bits [29:24]: bit (24 + hw_cpu).
  std::uint32_t hw_thread = 0xFFFFFFFFU;
  const std::uint32_t hw_bits = (creation_flags >> 24U) & all_hardware_threads_mask;
  if (hw_bits != 0U) {
    hw_thread = static_cast<std::uint32_t>(std::countr_zero(hw_bits));
  }

  XThreadCreateParams params{};
  // Preserve stack_size == 0 so XThread::Initialize honors XEX_HEADER_DEFAULT_STACK_SIZE.
  params.stack_size = stack_size;
  // Hold suspended briefly when populating r4 for xapi_thread_startup(start_address,
  // start_context).
  params.creation_flags = use_xapi_startup ? (creation_flags | x_create_suspended) : creation_flags;
  params.start_address = use_xapi_startup ? xapi_thread_startup : start_address;
  params.start_param = use_xapi_startup ? start_address : start_context;
  params.hardware_thread = hw_thread;

  auto thread = MakeObject<XThread>(&ks, std::move(params));
  if (!thread->Create(/*register_in_kernel=*/true)) {
    ReturnStatus(ctx, x_status_no_memory);
    return;
  }

  if (use_xapi_startup && thread->context() != nullptr) {
    thread->context()->r[4] = static_cast<std::uint64_t>(start_context);
  }

  if (handle_ptr != 0U) {
    std::uint32_t handle = x_invalid_handle_value;
    const std::uint32_t add_status = ks.object_table().AddHandle(thread, &handle);
    if (add_status != x_status_success) {
      thread->Terminate(0U);
      thread->Join();
      thread->MarkDetached();
      ReturnStatus(ctx, add_status);
      return;
    }
    if (mem != nullptr && mem->IsInitialized()) {
      mem->Write<std::uint32_t>(handle_ptr, handle);
    }
  }
  if (mem != nullptr && mem->IsInitialized() && thread_id_ptr != 0U) {
    mem->Write<std::uint32_t>(thread_id_ptr, thread->thread_id());
  }
  if (handle_ptr == 0U) {
    // `[S6-KRN-05]`: Detached thread (caller requested no handle) — reap guest stack, TLS, KPCR,
    // and KTHREAD automatically on exit without leaking an unreachable ObjectTable handle.
    thread->MarkDetached();
  }

  if (use_xapi_startup && !caller_suspended) {
    (void)thread->Resume();
  }

  ReturnStatus(ctx, x_status_success);
}

void ExTerminateThread(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t exit_code = ArgU32(ctx, 0U);
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    cur->Terminate(exit_code);
  }
  ReturnStatus(ctx, x_status_success);
}

void ExTerminateTitleProcess(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t exit_code = ArgU32(ctx, 0U);
  InvokeTitleTerminateNotifications(ks);
  ks.RequestTitleTermination(exit_code);
  ReturnStatus(ctx, x_status_success);
}

void NtResumeThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t prev_count_ptr = ArgGuestAddr(ctx, 1U);

  ObjectRef<XThread> thread = ks.object_table().LookupObject<XThread>(handle);
  if (!thread) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  std::uint32_t prev = 0U;
  const std::uint32_t status = thread->Resume(&prev);
  if (prev_count_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(prev_count_ptr, prev);
  }
  ReturnStatus(ctx, status);
}

void NtSuspendThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t prev_count_ptr = ArgGuestAddr(ctx, 1U);

  ObjectRef<XThread> thread = ks.object_table().LookupObject<XThread>(handle);
  if (!thread) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  std::uint32_t prev = 0U;
  const std::uint32_t status = thread->Suspend(&prev);
  if (prev_count_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(prev_count_ptr, prev);
  }
  ReturnStatus(ctx, status);
  if (NtSucceeded(status) && thread.Get() == XThread::GetCurrentThread() &&
      !thread->AreSpecialKernelApcsDisabled()) {
    thread->WaitIfSuspended();
  }
}

void KeResumeThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  if (!thread) {
    ReturnU32(ctx, 0U);
    return;
  }
  std::uint32_t prev = 0U;
  (void)thread->Resume(&prev);
  ReturnU32(ctx, prev);
}

void KeSuspendThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  if (!thread) {
    ReturnU32(ctx, 0U);
    return;
  }
  std::uint32_t prev = 0U;
  (void)thread->Suspend(&prev);
  ReturnU32(ctx, prev);
  if (thread.Get() == XThread::GetCurrentThread() && !thread->AreSpecialKernelApcsDisabled()) {
    thread->WaitIfSuspended();
  }
}

void NtYieldExecution(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // NtYieldExecution is strictly non-alertable and must never deliver user APCs.
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    if (cur->IsSuspendedFast() && !cur->AreSpecialKernelApcsDisabled()) [[unlikely]] {
      cur->WaitIfSuspended();
    }
    cur->YieldExecution();
  } else {
    std::this_thread::yield();
  }
  ReturnStatus(ctx, x_status_success);
}

void KeGetCurrentProcessType(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, ks.process_type());
}

void KeSetCurrentProcessType(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ks.set_process_type(ArgU32(ctx, 0U));
  ReturnU32(ctx, 0U);
}

void KeSetAffinityThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t affinity_mask = ArgU32(ctx, 1U);
  const std::uint32_t prev_affinity_ptr = ArgGuestAddr(ctx, 2U);

  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  if (!thread) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::uint32_t prev = thread->SetAffinity(affinity_mask);
  if (prev_affinity_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(prev_affinity_ptr, prev);
  }
  ReturnStatus(ctx, x_status_success);
}

void KeSetBasePriorityThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  const std::int32_t increment = ArgS32(ctx, 1U);

  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  if (!thread) {
    ReturnS32(ctx, 0);
    return;
  }
  ReturnS32(ctx, thread->SetPriority(increment));
}

void KeQueryBasePriorityThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  ReturnS32(ctx, thread ? thread->priority() : 0);
}

void KeSetPriorityClassThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  const std::int32_t priority_class = ArgS32(ctx, 1U);
  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  const std::uint32_t key = thread ? thread->thread_id() : thread_ptr;

  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  const std::int32_t prev = state->thread_priority_class[key];
  state->thread_priority_class[key] = priority_class;
  ReturnS32(ctx, prev);
}

void KeSetPriorityThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  const std::int32_t priority = ArgS32(ctx, 1U);
  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  ReturnS32(ctx, thread ? thread->SetPriority(priority) : 0);
}

void KeSetDisableBoostThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  const bool disabled = ArgU32(ctx, 1U) != 0U;
  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  const std::uint32_t key = thread ? thread->thread_id() : thread_ptr;

  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  const bool prev = state->thread_disable_boost[key];
  state->thread_disable_boost[key] = disabled;
  ReturnBool(ctx, prev);
}

void KeAlertThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  if (!thread) {
    ReturnBool(ctx, false);
    return;
  }
  thread->Alert();
  ReturnBool(ctx, true);
}

void KeAlertResumeThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XThread> thread = ResolveGuestThreadPtr(ks, thread_ptr);
  if (!thread) {
    ReturnU32(ctx, 0U);
    return;
  }
  thread->Alert();
  std::uint32_t prev = 0U;
  (void)thread->Resume(&prev);
  ReturnU32(ctx, prev);
}

void KeTestAlertThread(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnBool(ctx, cur->TestAlert());
    return;
  }
  ReturnBool(ctx, false);
}

// ============================================================================
// Waits & Delay
// ============================================================================

void KeWaitForSingleObject(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t object_ptr = ArgGuestAddr(ctx, 0U);
  const auto wait_mode = static_cast<std::uint8_t>(ArgU32(ctx, 2U) & 0xFFU);
  const bool alertable = ArgU32(ctx, 3U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 4U);

  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, object_ptr);
  if (!obj) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::optional<std::uint64_t> timeout_ns =
      (mem != nullptr && mem->IsInitialized()) ? ReadNtTimeoutNs(*mem, timeout_ptr) : std::nullopt;
  ReturnStatus(ctx, obj->Wait(timeout_ns, alertable, wait_mode));
}

void KeWaitForMultipleObjects(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t count = ArgU32(ctx, 0U);
  const std::uint32_t objects_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t wait_type = ArgU32(ctx, 2U);  // 0 = WaitAll, 1 = WaitAny
  const auto wait_mode = static_cast<std::uint8_t>(ArgU32(ctx, 4U) & 0xFFU);
  const bool alertable = ArgU32(ctx, 5U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 6U);

  if (mem == nullptr || !mem->IsInitialized() || count == 0U || count > max_wait_objects ||
      objects_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::array<ObjectRef<XObject>, max_wait_objects> refs{};
  std::array<XObject*, max_wait_objects> raw_ptrs{};

  for (std::uint32_t i = 0U; i < count; ++i) {
    const auto obj_guest_ptr = mem->Read<std::uint32_t>(objects_ptr + (i * 4U));
    ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, obj_guest_ptr);
    if (!obj) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    raw_ptrs[i] = obj.Get();
    refs[i] = std::move(obj);
  }

  const std::optional<std::uint64_t> timeout_ns = ReadNtTimeoutNs(*mem, timeout_ptr);
  ReturnStatus(
      ctx, XObject::WaitMultiple(std::span<XObject* const>(raw_ptrs.data(), count),
                                 /*wait_all=*/wait_type == 0U, timeout_ns, alertable, wait_mode));
}

void NtWaitForSingleObjectEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const auto wait_mode = static_cast<std::uint8_t>(ArgU32(ctx, 1U) & 0xFFU);
  const bool alertable = ArgU32(ctx, 2U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 3U);

  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  if (!obj) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  const std::optional<std::uint64_t> timeout_ns =
      (mem != nullptr && mem->IsInitialized()) ? ReadNtTimeoutNs(*mem, timeout_ptr) : std::nullopt;
  ReturnStatus(ctx, obj->Wait(timeout_ns, alertable, wait_mode));
}

void NtWaitForMultipleObjectsEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t count = ArgU32(ctx, 0U);
  const std::uint32_t handles_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t wait_type = ArgU32(ctx, 2U);  // 0 = WaitAll, 1 = WaitAny
  const auto wait_mode = static_cast<std::uint8_t>(ArgU32(ctx, 3U) & 0xFFU);
  const bool alertable = ArgU32(ctx, 4U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 5U);

  if (mem == nullptr || !mem->IsInitialized() || count == 0U || count > max_wait_objects ||
      handles_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::array<ObjectRef<XObject>, max_wait_objects> refs{};
  std::array<XObject*, max_wait_objects> raw_ptrs{};

  for (std::uint32_t i = 0U; i < count; ++i) {
    const auto handle = mem->Read<std::uint32_t>(handles_ptr + (i * 4U));
    ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
    if (!obj) {
      ReturnStatus(ctx, x_status_invalid_handle);
      return;
    }
    raw_ptrs[i] = obj.Get();
    refs[i] = std::move(obj);
  }

  const std::optional<std::uint64_t> timeout_ns = ReadNtTimeoutNs(*mem, timeout_ptr);
  ReturnStatus(
      ctx, XObject::WaitMultiple(std::span<XObject* const>(raw_ptrs.data(), count),
                                 /*wait_all=*/wait_type == 0U, timeout_ns, alertable, wait_mode));
}

void NtSignalAndWaitForSingleObjectEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const auto normalize_handle = [](std::uint32_t h) noexcept {
    return (h >= x_current_thread_handle) ? h : (h & ~1U);
  };
  const std::uint32_t signal_handle = normalize_handle(ArgU32(ctx, 0U));
  const std::uint32_t wait_handle = normalize_handle(ArgU32(ctx, 1U));
  // arg 2 is KPROCESSOR_MODE WaitMode; arg 3 is BOOLEAN Alertable.
  const auto wait_mode = static_cast<std::uint8_t>(ArgU32(ctx, 2U) & 0xFFU);
  const bool alertable = ArgU32(ctx, 3U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 4U);

  ObjectRef<XObject> signal_obj = ks.object_table().LookupObject(signal_handle);
  ObjectRef<XObject> wait_obj = ks.object_table().LookupObject(wait_handle);
  if (!signal_obj || !wait_obj) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  const std::optional<std::uint64_t> timeout_ns =
      (mem != nullptr && mem->IsInitialized()) ? ReadNtTimeoutNs(*mem, timeout_ptr) : std::nullopt;
  const std::uint32_t status =
      XObject::SignalAndWait(signal_obj.Get(), wait_obj.Get(), timeout_ns, alertable, wait_mode);

  const auto sync_guest_hdr = [&](XObject* obj) {
    const std::uint32_t gptr = obj->guest_object_ptr();
    if (gptr == 0U || mem == nullptr || !mem->IsInitialized()) {
      return;
    }
    if (obj->type() == ObjectType::kEvent) {
      UpdateGuestDispatcherSignalState(mem, gptr, static_cast<XEvent*>(obj)->QueryState());
    } else if (obj->type() == ObjectType::kMutant) {
      auto* mut = static_cast<XMutant*>(obj);
      UpdateGuestDispatcherSignalState(mem, gptr,
                                       1 - static_cast<std::int32_t>(mut->recursion_count()));
    } else if (obj->type() == ObjectType::kSemaphore) {
      UpdateGuestDispatcherSignalState(mem, gptr, static_cast<XSemaphore*>(obj)->current_count());
    }
  };
  sync_guest_hdr(signal_obj.Get());
  sync_guest_hdr(wait_obj.Get());

  ReturnStatus(ctx, status);
}

void KeDelayExecutionThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const auto wait_mode = static_cast<std::uint8_t>(ArgU32(ctx, 0U) & 0xFFU);
  const bool alertable = ArgU32(ctx, 1U) != 0U;
  const std::uint32_t interval_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || interval_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto interval_100ns = static_cast<std::int64_t>(mem->Read<std::uint64_t>(interval_ptr));
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnStatus(ctx, cur->DelayExecution(alertable, interval_100ns, wait_mode));
    return;
  }

  // Fallback for plain host threads (e.g., direct HLE unit tests) using WaitCoordinator so
  // Shutdown / RequestTitleTermination interrupts long sleeps cleanly.
  const std::optional<std::uint64_t> delay_ns = ReadNtTimeoutNs(*mem, interval_ptr);
  if (!delay_ns.has_value() || *delay_ns == 0ULL) {
    std::this_thread::yield();
    ReturnStatus(ctx, IsWaitStopping(ks) ? x_status_cancelled : x_status_success);
    return;
  }
  const auto now = std::chrono::steady_clock::now();
  const auto max_delta = std::chrono::steady_clock::time_point::max() - now;
  const auto max_delta_ns = static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(max_delta).count());
  const auto deadline =
      now + std::chrono::nanoseconds(static_cast<std::int64_t>(std::min(*delay_ns, max_delta_ns)));
  WaitCoordinator& coord = ks.wait_coordinator();
  {
    std::unique_lock lock(coord.mutex());
    ScopedKeyedWaiter waiter(coord, /*key=*/nullptr, /*thr=*/nullptr);
    while (!IsWaitStopping(ks) && std::chrono::steady_clock::now() < deadline) {
      coord.ParkLocked(lock, &waiter.node, /*has_timeout=*/true, deadline);
    }
    waiter.EndLocked();
  }
  ReturnStatus(ctx, IsWaitStopping(ks) ? x_status_cancelled : x_status_success);
}

void KeStallExecutionProcessor(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t us = std::min<std::uint32_t>(ArgU32(ctx, 0U), 10000U);
  if (us > 0U) {
    std::this_thread::sleep_for(std::chrono::microseconds(us));
  }
  ReturnU32(ctx, 0U);
}

// ============================================================================
// Events
// ============================================================================

void KeInitializeEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t event_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t event_type = ArgU32(ctx, 1U);
  const bool initial_state = ArgU32(ctx, 2U) != 0U;

  if (event_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  const EventType ev_type =
      (event_type == 0U) ? EventType::kNotificationEvent : EventType::kSynchronizationEvent;
  if (mem != nullptr && mem->IsInitialized()) {
    GuestDispatcherHeader hdr{};
    hdr.type = (ev_type == EventType::kNotificationEvent) ? k_dispatcher_notification_event
                                                          : k_dispatcher_sync_event;
    hdr.size = 4U;
    hdr.signal_state = initial_state ? 1 : 0;
    mem->CopyToGuest(event_ptr, &hdr, sizeof(hdr));
  }

  auto ev = MakeObject<XEvent>(&ks);
  (void)ev->Initialize(ev_type, initial_state);
  ks.object_table().RegisterGuestObject(event_ptr, ev.Get());
  ReturnU32(ctx, 0U);
}

void KeSetEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t event_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, event_ptr);
  if (!obj || obj->type() != ObjectType::kEvent) {
    ReturnS32(ctx, 0);
    return;
  }
  const std::int32_t prev = static_cast<XEvent*>(obj.Get())->Set();
  UpdateGuestDispatcherSignalState(ks.memory(), event_ptr, 1);
  ReturnS32(ctx, prev);
}

void KeSetEventBoostPriority(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  KeSetEvent(ks, ctx);
}

void KeResetEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t event_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, event_ptr);
  if (!obj || obj->type() != ObjectType::kEvent) {
    ReturnS32(ctx, 0);
    return;
  }
  const std::int32_t prev = static_cast<XEvent*>(obj.Get())->Reset();
  UpdateGuestDispatcherSignalState(ks.memory(), event_ptr, 0);
  ReturnS32(ctx, prev);
}

void KePulseEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t event_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, event_ptr);
  if (!obj || obj->type() != ObjectType::kEvent) {
    ReturnS32(ctx, 0);
    return;
  }
  const std::int32_t prev = static_cast<XEvent*>(obj.Get())->Pulse();
  UpdateGuestDispatcherSignalState(ks.memory(), event_ptr, 0);
  ReturnS32(ctx, prev);
}

void NtCreateEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t event_type = ArgU32(ctx, 2U);
  const bool initial_state = ArgU32(ctx, 3U) != 0U;

  if (mem == nullptr || !mem->IsInitialized() || handle_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string name = ResolveObjectAttributesName(*mem, obj_attr_ptr);
  if (!name.empty()) {
    std::uint32_t existing = x_invalid_handle_value;
    if (ks.object_table().GetObjectByName(name, &existing) == x_status_success) {
      std::uint32_t dup = x_invalid_handle_value;
      if (ks.object_table().DuplicateHandle(existing, &dup) == x_status_success) {
        mem->Write<std::uint32_t>(handle_ptr, dup);
        ReturnStatus(ctx, x_status_object_name_exists);
        return;
      }
    }
  }

  const EventType ev_type =
      (event_type == 0U) ? EventType::kNotificationEvent : EventType::kSynchronizationEvent;
  auto ev = MakeObject<XEvent>(&ks);
  (void)ev->Initialize(ev_type, initial_state);

  std::uint32_t handle = x_invalid_handle_value;
  const std::uint32_t status = ks.object_table().AddHandle(ev, &handle);
  if (status != x_status_success) {
    ReturnStatus(ctx, status);
    return;
  }
  if (!name.empty()) {
    (void)ks.object_table().AddNameMapping(name, handle);
  }

  mem->Write<std::uint32_t>(handle_ptr, handle);
  ReturnStatus(ctx, x_status_success);
}

void NtSetEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t prev_state_ptr = ArgGuestAddr(ctx, 1U);

  ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle);
  if (!ev) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  const std::int32_t prev = ev->Set();
  if (prev_state_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(prev_state_ptr, static_cast<std::uint32_t>(prev));
  }
  ReturnStatus(ctx, x_status_success);
}

void NtClearEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle);
  if (!ev) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  ev->Clear();
  ReturnStatus(ctx, x_status_success);
}

void NtPulseEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t prev_state_ptr = ArgGuestAddr(ctx, 1U);

  ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle);
  if (!ev) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  const std::int32_t prev = ev->Pulse();
  if (prev_state_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(prev_state_ptr, static_cast<std::uint32_t>(prev));
  }
  ReturnStatus(ctx, x_status_success);
}

void NtQueryEvent(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t out_info_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || out_info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(handle);
  if (!ev) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  mem->Write<std::uint32_t>(out_info_ptr + 0U, static_cast<std::uint32_t>(ev->event_type()));
  mem->Write<std::uint32_t>(out_info_ptr + 4U, static_cast<std::uint32_t>(ev->QueryState()));
  ReturnStatus(ctx, x_status_success);
}

// ============================================================================
// Mutants
// ============================================================================

void KeInitializeMutant(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t mutant_ptr = ArgGuestAddr(ctx, 0U);
  const bool initial_owner = ArgU32(ctx, 1U) != 0U;

  if (mutant_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  if (mem != nullptr && mem->IsInitialized()) {
    GuestDispatcherHeader hdr{};
    hdr.type = k_dispatcher_mutant;
    hdr.size = 8U;
    hdr.signal_state = initial_owner ? 0 : 1;
    mem->CopyToGuest(mutant_ptr, &hdr, sizeof(hdr));
  }

  auto mut = MakeObject<XMutant>(&ks);
  (void)mut->Initialize(initial_owner);
  ks.object_table().RegisterGuestObject(mutant_ptr, mut.Get());
  ReturnU32(ctx, 0U);
}

void KeReleaseMutant(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t mutant_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t increment = ArgU32(ctx, 1U);
  const bool abandon = ArgU32(ctx, 2U) != 0U;
  const bool wait = ArgU32(ctx, 3U) != 0U;

  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, mutant_ptr);
  if (!obj || obj->type() != ObjectType::kMutant) {
    ReturnS32(ctx, 0);
    return;
  }

  auto* mut = static_cast<XMutant*>(obj.Get());
  std::int32_t prev = 0;
  (void)mut->ReleaseMutant(increment, abandon, wait, &prev);
  UpdateGuestDispatcherSignalState(ks.memory(), mutant_ptr,
                                   1 - static_cast<std::int32_t>(mut->recursion_count()));
  ReturnS32(ctx, prev);
}

void NtCreateMutant(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 1U);
  const bool initial_owner = ArgU32(ctx, 2U) != 0U;

  if (mem == nullptr || !mem->IsInitialized() || handle_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string name = ResolveObjectAttributesName(*mem, obj_attr_ptr);
  if (!name.empty()) {
    std::uint32_t existing = x_invalid_handle_value;
    if (ks.object_table().GetObjectByName(name, &existing) == x_status_success) {
      std::uint32_t dup = x_invalid_handle_value;
      if (ks.object_table().DuplicateHandle(existing, &dup) == x_status_success) {
        mem->Write<std::uint32_t>(handle_ptr, dup);
        ReturnStatus(ctx, x_status_object_name_exists);
        return;
      }
    }
  }

  auto mut = MakeObject<XMutant>(&ks);
  (void)mut->Initialize(initial_owner);
  std::uint32_t handle = x_invalid_handle_value;
  const std::uint32_t status = ks.object_table().AddHandle(mut, &handle);
  if (status != x_status_success) {
    ReturnStatus(ctx, status);
    return;
  }
  if (!name.empty()) {
    (void)ks.object_table().AddNameMapping(name, handle);
  }
  mem->Write<std::uint32_t>(handle_ptr, handle);
  ReturnStatus(ctx, x_status_success);
}

void NtReleaseMutant(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t prev_count_ptr = ArgGuestAddr(ctx, 1U);

  ObjectRef<XMutant> mut = ks.object_table().LookupObject<XMutant>(handle);
  if (!mut) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  std::int32_t prev = 0;
  const std::uint32_t status = mut->ReleaseMutant(0U, false, false, &prev);
  if (prev_count_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(prev_count_ptr, static_cast<std::uint32_t>(prev));
  }
  ReturnStatus(ctx, status);
}

void NtQueryMutant(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t info_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  ObjectRef<XMutant> mut = ks.object_table().LookupObject<XMutant>(handle);
  if (!mut) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  std::int32_t count = 0;
  bool owned = false;
  bool abandoned = false;
  mut->QueryState(&count, &owned, &abandoned);
  mem->Write<std::uint32_t>(info_ptr + 0U, static_cast<std::uint32_t>(count));
  mem->Write<std::uint8_t>(info_ptr + 4U, owned ? 1U : 0U);
  mem->Write<std::uint8_t>(info_ptr + 5U, abandoned ? 1U : 0U);
  mem->Write<std::uint16_t>(info_ptr + 6U, 0U);
  ReturnStatus(ctx, x_status_success);
}

// ============================================================================
// Semaphores
// ============================================================================

void KeInitializeSemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t sem_ptr = ArgGuestAddr(ctx, 0U);
  const std::int32_t count = ArgS32(ctx, 1U);
  const std::int32_t limit = ArgS32(ctx, 2U);

  if (sem_ptr == 0U || limit <= 0 || count < 0 || count > limit) {
    ReturnU32(ctx, 0U);
    return;
  }

  if (mem != nullptr && mem->IsInitialized()) {
    GuestDispatcherHeader hdr{};
    hdr.type = k_dispatcher_semaphore;
    hdr.size = 5U;
    hdr.signal_state = count;
    mem->CopyToGuest(sem_ptr, &hdr, sizeof(hdr));
    mem->Write<std::uint32_t>(sem_ptr + 16U, static_cast<std::uint32_t>(limit));
  }

  auto sem = MakeObject<XSemaphore>(&ks);
  if (sem->Initialize(count, limit)) {
    ks.object_table().RegisterGuestObject(sem_ptr, sem.Get());
  }
  ReturnU32(ctx, 0U);
}

void KeReleaseSemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t sem_ptr = ArgGuestAddr(ctx, 0U);
  const std::int32_t adjustment = ArgS32(ctx, 2U);

  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, sem_ptr);
  if (!obj || obj->type() != ObjectType::kSemaphore) {
    ReturnS32(ctx, 0);
    return;
  }

  auto* sem = static_cast<XSemaphore*>(obj.Get());
  std::int32_t prev = 0;
  (void)sem->Release(adjustment, &prev);
  UpdateGuestDispatcherSignalState(ks.memory(), sem_ptr, sem->current_count());
  ReturnS32(ctx, prev);
}

void NtCreateSemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 1U);
  const std::int32_t initial_count = ArgS32(ctx, 2U);
  const std::int32_t max_count = ArgS32(ctx, 3U);

  if (mem == nullptr || !mem->IsInitialized() || handle_ptr == 0U || max_count <= 0 ||
      initial_count < 0 || initial_count > max_count) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string name = ResolveObjectAttributesName(*mem, obj_attr_ptr);
  if (!name.empty()) {
    std::uint32_t existing = x_invalid_handle_value;
    if (ks.object_table().GetObjectByName(name, &existing) == x_status_success) {
      std::uint32_t dup = x_invalid_handle_value;
      if (ks.object_table().DuplicateHandle(existing, &dup) == x_status_success) {
        mem->Write<std::uint32_t>(handle_ptr, dup);
        ReturnStatus(ctx, x_status_object_name_exists);
        return;
      }
    }
  }

  auto sem = MakeObject<XSemaphore>(&ks);
  if (!sem->Initialize(initial_count, max_count)) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::uint32_t handle = x_invalid_handle_value;
  const std::uint32_t status = ks.object_table().AddHandle(sem, &handle);
  if (status != x_status_success) {
    ReturnStatus(ctx, status);
    return;
  }
  if (!name.empty()) {
    (void)ks.object_table().AddNameMapping(name, handle);
  }
  mem->Write<std::uint32_t>(handle_ptr, handle);
  ReturnStatus(ctx, x_status_success);
}

void NtReleaseSemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::int32_t release_count = ArgS32(ctx, 1U);
  const std::uint32_t prev_count_ptr = ArgGuestAddr(ctx, 2U);

  ObjectRef<XSemaphore> sem = ks.object_table().LookupObject<XSemaphore>(handle);
  if (!sem) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  std::int32_t prev = 0;
  const std::uint32_t status = sem->Release(release_count, &prev);
  if (prev_count_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(prev_count_ptr, static_cast<std::uint32_t>(prev));
  }
  ReturnStatus(ctx, status);
}

void NtQuerySemaphore(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t info_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  ObjectRef<XSemaphore> sem = ks.object_table().LookupObject<XSemaphore>(handle);
  if (!sem) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  mem->Write<std::uint32_t>(info_ptr + 0U, static_cast<std::uint32_t>(sem->current_count()));
  mem->Write<std::uint32_t>(info_ptr + 4U, static_cast<std::uint32_t>(sem->maximum_count()));
  ReturnStatus(ctx, x_status_success);
}

// ============================================================================
// Timers
// ============================================================================

void KeInitializeTimerEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t timer_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t timer_type = ArgU32(ctx, 1U);

  if (timer_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  const TimerType t_type =
      (timer_type == 0U) ? TimerType::kNotificationTimer : TimerType::kSynchronizationTimer;
  if (mem != nullptr && mem->IsInitialized()) {
    GuestDispatcherHeader hdr{};
    hdr.type = (t_type == TimerType::kNotificationTimer) ? k_dispatcher_notification_timer
                                                         : k_dispatcher_sync_timer;
    hdr.size = 10U;
    hdr.signal_state = 0;
    mem->CopyToGuest(timer_ptr, &hdr, sizeof(hdr));
  }

  auto timer = MakeObject<XTimer>(&ks);
  (void)timer->Initialize(t_type);
  ks.object_table().RegisterGuestObject(timer_ptr, timer.Get());
  ReturnU32(ctx, 0U);
}

void KeSetTimerEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t timer_ptr = ArgGuestAddr(ctx, 0U);
  const std::int64_t due_time = ArgS64(ctx, 1U);
  const std::uint32_t period_ms = ArgU32(ctx, 2U);
  const std::uint32_t dpc_ptr = ArgGuestAddr(ctx, 3U);

  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, timer_ptr);
  if (!obj || obj->type() != ObjectType::kTimer) {
    ReturnBool(ctx, false);
    return;
  }

  std::uint32_t dpc_routine = 0U;
  std::uint32_t dpc_context = 0U;
  std::uint32_t dpc_arg1 = 0U;
  std::uint32_t dpc_arg2 = 0U;
  std::uint32_t dpc_arg3 = 0U;
  if (IsGuestRangeAllocated(mem, dpc_ptr, sizeof(GuestKeDpc))) {
    GuestKeDpc dpc{};
    mem->CopyFromGuest(&dpc, dpc_ptr, sizeof(dpc));
    dpc_routine = dpc.deferred_routine.Value();
    dpc_context = dpc_ptr;
    dpc_arg1 = dpc.deferred_context.Value();
    dpc_arg2 = dpc.arg1.Value();
    dpc_arg3 = dpc.arg2.Value();
  }

  const bool was_armed = static_cast<XTimer*>(obj.Get())->SetTimer(
      due_time, period_ms, dpc_routine, dpc_context, dpc_arg1, dpc_arg2, dpc_arg3);
  ReturnBool(ctx, was_armed);
}

void KeSetTimer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  // KeSetTimer(timer_ptr, due_time, dpc_ptr) -> KeSetTimerEx with period_ms = 0.
  memory::Memory* mem = ks.memory();
  const std::uint32_t timer_ptr = ArgGuestAddr(ctx, 0U);
  const std::int64_t due_time = ArgS64(ctx, 1U);
  const std::uint32_t dpc_ptr = ArgGuestAddr(ctx, 2U);

  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, timer_ptr);
  if (!obj || obj->type() != ObjectType::kTimer) {
    ReturnBool(ctx, false);
    return;
  }

  std::uint32_t dpc_routine = 0U;
  std::uint32_t dpc_context = 0U;
  std::uint32_t dpc_arg1 = 0U;
  std::uint32_t dpc_arg2 = 0U;
  std::uint32_t dpc_arg3 = 0U;
  if (IsGuestRangeAllocated(mem, dpc_ptr, sizeof(GuestKeDpc))) {
    GuestKeDpc dpc{};
    mem->CopyFromGuest(&dpc, dpc_ptr, sizeof(dpc));
    dpc_routine = dpc.deferred_routine.Value();
    dpc_context = dpc_ptr;
    dpc_arg1 = dpc.deferred_context.Value();
    dpc_arg2 = dpc.arg1.Value();
    dpc_arg3 = dpc.arg2.Value();
  }

  const bool was_armed = static_cast<XTimer*>(obj.Get())->SetTimer(
      due_time, 0U, dpc_routine, dpc_context, dpc_arg1, dpc_arg2, dpc_arg3);
  ReturnBool(ctx, was_armed);
}

void KeCancelTimer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t timer_ptr = ArgGuestAddr(ctx, 0U);
  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, timer_ptr);
  if (!obj || obj->type() != ObjectType::kTimer) {
    ReturnBool(ctx, false);
    return;
  }
  ReturnBool(ctx, static_cast<XTimer*>(obj.Get())->Cancel());
}

void NtCreateTimer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t obj_attr_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t timer_type = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || handle_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::string name = ResolveObjectAttributesName(*mem, obj_attr_ptr);
  if (!name.empty()) {
    std::uint32_t existing = x_invalid_handle_value;
    if (ks.object_table().GetObjectByName(name, &existing) == x_status_success) {
      std::uint32_t dup = x_invalid_handle_value;
      if (ks.object_table().DuplicateHandle(existing, &dup) == x_status_success) {
        mem->Write<std::uint32_t>(handle_ptr, dup);
        ReturnStatus(ctx, x_status_object_name_exists);
        return;
      }
    }
  }

  const TimerType t_type =
      (timer_type == 0U) ? TimerType::kNotificationTimer : TimerType::kSynchronizationTimer;
  auto timer = MakeObject<XTimer>(&ks);
  (void)timer->Initialize(t_type);

  std::uint32_t handle = x_invalid_handle_value;
  const std::uint32_t status = ks.object_table().AddHandle(timer, &handle);
  if (status != x_status_success) {
    ReturnStatus(ctx, status);
    return;
  }
  if (!name.empty()) {
    (void)ks.object_table().AddNameMapping(name, handle);
  }
  mem->Write<std::uint32_t>(handle_ptr, handle);
  ReturnStatus(ctx, x_status_success);
}

void NtSetTimerEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t due_time_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t routine = ArgGuestAddr(ctx, 2U);
  const std::uint32_t routine_arg = ArgU32(ctx, 4U);
  const std::uint32_t period_ms = ArgU32(ctx, 6U);
  const std::uint32_t prev_state_ptr = ArgGuestAddr(ctx, 7U);

  if (mem == nullptr || !mem->IsInitialized() || due_time_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  ObjectRef<XTimer> timer = ks.object_table().LookupObject<XTimer>(handle);
  if (!timer) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  const auto due_time = static_cast<std::int64_t>(mem->Read<std::uint64_t>(due_time_ptr));
  const bool was_armed =
      (routine != 0U) ? timer->SetTimerApc(due_time, period_ms, XThread::GetCurrentThreadId(),
                                           routine, routine_arg)
                      : timer->SetTimer(due_time, period_ms);
  if (prev_state_ptr != 0U) {
    mem->Write<std::uint32_t>(prev_state_ptr, was_armed ? 1U : 0U);
  }
  ReturnStatus(ctx, x_status_success);
}

void NtCancelTimer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t current_state_ptr = ArgGuestAddr(ctx, 1U);

  ObjectRef<XTimer> timer = ks.object_table().LookupObject<XTimer>(handle);
  if (!timer) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  const bool was_armed = timer->Cancel();
  if (current_state_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(current_state_ptr, was_armed ? 1U : 0U);
  }
  ReturnStatus(ctx, x_status_success);
}

void NtQueryTimer(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t info_ptr = ArgGuestAddr(ctx, 1U);

  if (mem == nullptr || !mem->IsInitialized() || info_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  ObjectRef<XTimer> timer = ks.object_table().LookupObject<XTimer>(handle);
  if (!timer) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  mem->Write<std::uint64_t>(info_ptr + 0U, 0ULL);
  mem->Write<std::uint8_t>(info_ptr + 8U, timer->IsSignaled() ? 1U : 0U);
  ReturnStatus(ctx, x_status_success);
}

// ============================================================================
// APCs & DPCs
// ============================================================================

void KeInitializeApc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t apc_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || apc_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestKeApc apc{};
  apc.type = 18U;  // ApcObject
  apc.enqueued = 0U;
  apc.apc_mode = static_cast<std::uint8_t>(ArgU32(ctx, 5U) & 0xFFU);
  apc.pad = 0U;
  apc.thread_ptr = ArgGuestAddr(ctx, 1U);
  apc.kernel_routine = ArgGuestAddr(ctx, 2U);
  apc.rundown_routine = ArgGuestAddr(ctx, 3U);
  apc.normal_routine = ArgGuestAddr(ctx, 4U);
  apc.normal_context = ArgU32(ctx, 6U);
  mem->CopyToGuest(apc_ptr, &apc, sizeof(apc));
  ReturnU32(ctx, 0U);
}

void KeInsertQueueApc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t apc_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t arg1 = ArgU32(ctx, 1U);
  const std::uint32_t arg2 = ArgU32(ctx, 2U);

  if (!IsGuestRangeAllocated(mem, apc_ptr, sizeof(GuestKeApc))) {
    ReturnBool(ctx, false);
    return;
  }

  auto* enqueued_byte =
      mem->TranslateVirtual(apc_ptr + static_cast<std::uint32_t>(offsetof(GuestKeApc, enqueued)));
  std::atomic_ref<std::uint8_t> enqueued_ref(*enqueued_byte);
  std::uint8_t expected = 0U;
  if (!enqueued_ref.compare_exchange_strong(expected, 1U, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
    ReturnBool(ctx, false);
    return;
  }

  GuestKeApc apc{};
  mem->CopyFromGuest(&apc, apc_ptr, sizeof(apc));
  ObjectRef<XThread> target = ResolveGuestThreadPtr(ks, apc.thread_ptr.Value());
  if (!target) {
    enqueued_ref.store(0U, std::memory_order_release);
    ReturnBool(ctx, false);
    return;
  }

  mem->Write<std::uint32_t>(apc_ptr + static_cast<std::uint32_t>(offsetof(GuestKeApc, system_arg1)),
                            arg1);
  mem->Write<std::uint32_t>(apc_ptr + static_cast<std::uint32_t>(offsetof(GuestKeApc, system_arg2)),
                            arg2);

  // NT / Xbox 360 contract: a KAPC with NormalRoutine == NULL is always a KernelMode APC (0).
  const std::uint32_t normal_routine = apc.normal_routine.Value();
  const std::uint8_t effective_mode = (normal_routine == 0U) ? 0U : (apc.apc_mode & 1U);
  target->EnqueueApc(normal_routine, apc.normal_context.Value(), arg1, arg2,
                     apc.kernel_routine.Value(), apc_ptr, effective_mode);
  ReturnBool(ctx, true);
}

void KeRemoveQueueApc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t apc_ptr = ArgGuestAddr(ctx, 0U);
  if (!IsGuestRangeAllocated(mem, apc_ptr, sizeof(GuestKeApc))) {
    ReturnBool(ctx, false);
    return;
  }
  GuestKeApc apc{};
  mem->CopyFromGuest(&apc, apc_ptr, sizeof(apc));
  auto* enqueued_byte =
      mem->TranslateVirtual(apc_ptr + static_cast<std::uint32_t>(offsetof(GuestKeApc, enqueued)));
  if (std::atomic_ref<std::uint8_t>(*enqueued_byte).load(std::memory_order_acquire) == 0U) {
    ReturnBool(ctx, false);
    return;
  }
  bool removed = false;
  if (ObjectRef<XThread> target = ResolveGuestThreadPtr(ks, apc.thread_ptr.Value()); target) {
    // RemoveQueuedApc unlinks from apc_queue_ and atomically clears KAPC.enqueued under
    // WaitCoordinator::mutex(), returning false if the APC was already popped for delivery.
    removed = target->RemoveQueuedApc(apc_ptr);
  }
  ReturnBool(ctx, removed);
}

void NtQueueApcThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t thread_handle = ArgU32(ctx, 0U);
  const std::uint32_t apc_routine = ArgGuestAddr(ctx, 1U);
  const std::uint32_t arg1 = ArgU32(ctx, 2U);
  const std::uint32_t arg2 = ArgU32(ctx, 3U);
  const std::uint32_t arg3 = ArgU32(ctx, 4U);

  ObjectRef<XThread> thread = ks.object_table().LookupObject<XThread>(thread_handle);
  if (!thread) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }
  const std::uint32_t clean_apc_routine = apc_routine & ~1U;
  if (clean_apc_routine != 0U) {
    thread->EnqueueApc(clean_apc_routine, arg1, arg2, arg3);
  }
  ReturnStatus(ctx, x_status_success);
}

void KiApcNormalRoutineNop(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void KeInitializeDpc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dpc_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t routine = ArgGuestAddr(ctx, 1U);
  const std::uint32_t context = ArgU32(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || dpc_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }

  GuestKeDpc dpc{};
  dpc.type = 19U;  // DpcObject
  dpc.deferred_routine = routine;
  dpc.deferred_context = context;
  mem->CopyToGuest(dpc_ptr, &dpc, sizeof(dpc));
  ReturnU32(ctx, 0U);
}

void KeInsertQueueDpc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t dpc_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t arg1 = ArgU32(ctx, 1U);
  const std::uint32_t arg2 = ArgU32(ctx, 2U);

  if (!IsGuestRangeAllocated(mem, dpc_ptr, sizeof(GuestKeDpc))) {
    ReturnBool(ctx, false);
    return;
  }

  GuestKeDpc dpc{};
  mem->CopyFromGuest(&dpc, dpc_ptr, sizeof(dpc));
  const std::uint32_t routine = dpc.deferred_routine.Value();
  if (routine == 0U || !ks.dpc_dispatcher().IsRunning()) {
    ReturnBool(ctx, false);
    return;
  }

  // Atomically honor KDPC.inserted so a KDPC already queued cannot be inserted a second time.
  constexpr auto inserted_off = static_cast<std::uint32_t>(offsetof(GuestKeDpc, inserted_number));
  auto* inserted_byte = mem->TranslateVirtual(dpc_ptr + inserted_off);
  std::atomic_ref<std::uint8_t> inserted_ref(*inserted_byte);
  std::uint8_t expected = 0U;
  if (!inserted_ref.compare_exchange_strong(expected, 1U, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
    ReturnBool(ctx, false);
    return;
  }

  mem->Write<std::uint32_t>(dpc_ptr + static_cast<std::uint32_t>(offsetof(GuestKeDpc, arg1)), arg1);
  mem->Write<std::uint32_t>(dpc_ptr + static_cast<std::uint32_t>(offsetof(GuestKeDpc, arg2)), arg2);

  const std::uint32_t deferred_context = dpc.deferred_context.Value();
  ks.QueueHostDpc(
      [&ks, dpc_ptr, routine, deferred_context, arg1, arg2]() {
        // Authentic Xbox 360 / NT contract: clear KDPC.inserted right before invoking the routine
        // so the routine itself may legally re-insert the same KDPC.
        if (memory::Memory* m = ks.memory(); IsGuestRangeAllocated(m, dpc_ptr + inserted_off, 1U)) {
          auto* byte = m->TranslateVirtual(dpc_ptr + inserted_off);
          std::atomic_ref<std::uint8_t>(*byte).store(0U, std::memory_order_release);
        }
        if (ks.IsShuttingDown() || ks.IsTitleTerminationRequested()) {
          return;
        }
        if (XThread* dpc_thread = XThread::GetCurrentThread(); dpc_thread != nullptr) {
          (void)dpc_thread->ExecuteGuestCallback(routine, dpc_ptr, deferred_context, arg1, arg2);
        }
      },
      dpc_ptr);
  ReturnBool(ctx, true);
}

// ============================================================================
// Critical Regions, Critical Sections, Spinlocks, IRQL, RW Locks, L2 & Cache
// ============================================================================

void KeEnterCriticalRegion(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    cur->EnterCriticalRegion();
    ReturnU32(ctx, 0U);
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  ++state->thread_critical_region_depth[XObject::CurrentWaiterThreadId()];
  ReturnU32(ctx, 0U);
}

void KeLeaveCriticalRegion(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    cur->LeaveCriticalRegion();
    if (cur->HasPendingApcsFast() && !cur->AreNormalKernelApcsDisabled()) {
      (void)cur->DeliverPendingApcs(/*include_user_apcs=*/false);
    }
    ReturnU32(ctx, 0U);
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  auto& depth = state->thread_critical_region_depth[XObject::CurrentWaiterThreadId()];
  if (depth > 0U) {
    --depth;
  }
  ReturnU32(ctx, 0U);
}

void RtlInitializeCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t cs_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || cs_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto write_init_fields = [&](memory::Memory* m) {
    if (FastGuestCsView view{}; TryGetFastGuestCs(m, cs_ptr, &view)) {
      m->ZeroGuest(cs_ptr + 4U, 12U);
      view.HeaderAbsolute().store(0U, std::memory_order_relaxed);
      view.HeaderInserted().store(0U, std::memory_order_relaxed);
      view.HeaderSize().store(4U, std::memory_order_relaxed);
      view.HeaderType().store(k_dispatcher_sync_event, std::memory_order_relaxed);
      view.RecursionCount().store(0U, std::memory_order_relaxed);
      view.OwningThread().store(0U, std::memory_order_relaxed);
      view.LockCount().store(k_be_unlocked_lock_count, std::memory_order_release);
      return;
    }
    if (IsGuestRangeWritable(m, cs_ptr, sizeof(GuestRtlCriticalSection))) {
      GuestRtlCriticalSection guest_cs{};
      guest_cs.header.type = k_dispatcher_sync_event;
      guest_cs.header.size = 4U;
      guest_cs.header.signal_state = 0;
      guest_cs.lock_count = -1;
      guest_cs.recursion_count = 0;
      guest_cs.owning_thread = 0U;
      m->CopyToGuest(cs_ptr, &guest_cs, sizeof(guest_cs));
    }
  };

  if (const auto existing = FindExistingCriticalSection(ks, cs_ptr); existing != nullptr) {
    WaitCoordinator& coord = ks.wait_coordinator();
    WaitCoordinator::WakeBatch wake_batch;
    {
      std::scoped_lock lock(coord.mutex());
      const bool had_waiters =
          (existing->waiter_count > 0) || (existing->fallback_waiter_count > 0);
      existing->waiter_count = 0;
      existing->released_for_waiter = false;
      existing->handoff_waiter = nullptr;
      ++existing->generation;
      existing->fallback_owner_thread_id = 0U;
      existing->fallback_recursion_count = 0;
      existing->fallback_waiter_count = 0;
      existing->fallback_handoff_waiter = nullptr;
      write_init_fields(mem);
      if (had_waiters) {
        (void)coord.WakeKeyLocked(existing.get(), std::numeric_limits<std::uint32_t>::max(),
                                  &wake_batch);
      }
    }
  } else {
    // Write unlocked guest fields BEFORE registering in state->critical_sections so thread-exit
    // abandonment cleanup (`[S7-KRN-04]`) tracks every initialized CS with zero uninit race.
    write_init_fields(mem);
    (void)GetOrCreateCriticalSection(ks, cs_ptr);
  }
  ReturnStatus(ctx, x_status_success);
}

void RtlInitializeCriticalSectionAndSpinCount(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  RtlInitializeCriticalSection(ks, ctx);
}

[[nodiscard]] std::uint32_t CurrentCriticalSectionOwnerId() noexcept {
  // On retail Xbox 360, RTL_CRITICAL_SECTION::OwningThread (+0x18) stores guest PKTHREAD
  // (KPCR+0x100 == XThread::kthread_guest_addr()), NOT the numeric thread ID. Guest code
  // that checks `cs.OwningThread == KeGetCurrentThread()` or mixes inline EnterCriticalSection
  // with HLE RtlEnterCriticalSection relies on this exact guest pointer.
  if (XThread* cur = XThread::GetCurrentThread();
      cur != nullptr && cur->kthread_guest_addr() != 0U) {
    return cur->kthread_guest_addr();
  }
  return XObject::CurrentWaiterThreadId();
}

void RtlEnterCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t cs_ptr = ArgGuestAddr(ctx, 0U);
  if (cs_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::uint32_t caller_id = CurrentCriticalSectionOwnerId();
  if (FastGuestCsView view{}; TryGetFastGuestCs(ks.memory(), cs_ptr, &view)) {
    const std::uint32_t caller_be = EncodeBeU32(caller_id);

    // 1. Lock-free recursive enter (0 mutexes): caller_id already owns this critical section.
    if (view.OwningThread().load(std::memory_order_relaxed) == caller_be) {
      (void)AtomicAddBeI32(view.LockCount(), 1, std::memory_order_relaxed);
      const std::int32_t rec = DecodeBeI32(view.RecursionCount().load(std::memory_order_relaxed));
      view.RecursionCount().store(EncodeBeI32(rec + 1), std::memory_order_relaxed);
      ReturnStatus(ctx, x_status_success);
      return;
    }

    // 2. Lock-free uncontended acquire fast path: CAS lock_count -1 -> 0 (0 mutexes).
    if (view.HeaderType().load(std::memory_order_relaxed) != 0U) {
      std::uint32_t expected_unlocked = k_be_unlocked_lock_count;
      if (view.LockCount().compare_exchange_strong(expected_unlocked, 0U, std::memory_order_acquire,
                                                   std::memory_order_relaxed)) {
        view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
        view.OwningThread().store(caller_be, std::memory_order_release);
        ReturnStatus(ctx, x_status_success);
        return;
      }
    } else {
      std::uint32_t expected_unlocked = k_be_unlocked_lock_count;
      if (view.LockCount().load(std::memory_order_relaxed) == expected_unlocked) {
        view.HeaderSize().store(4U, std::memory_order_relaxed);
        view.HeaderType().store(k_dispatcher_sync_event, std::memory_order_release);
        if (view.LockCount().compare_exchange_strong(
                expected_unlocked, 0U, std::memory_order_acq_rel, std::memory_order_relaxed)) {
          view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
          view.OwningThread().store(caller_be, std::memory_order_release);
          ReturnStatus(ctx, x_status_success);
          return;
        }
      }
    }

    // 3. Contended / uninitialized slow path synchronized via WaitCoordinator.
    const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
    WaitCoordinator& coord = ks.wait_coordinator();
    WaitCoordinator::WakeBatch relay_batch;
    std::unique_lock lock(coord.mutex());
    while (true) {
      // Load lock_count (acquire) BEFORE header_type (acquire) so any fast-path CAS that
      // published header_type != 0 before transitioning lock_count -1 -> 0 is observed.
      const std::uint32_t cur_lc = view.LockCount().load(std::memory_order_acquire);
      if (cur_lc == 0U && view.HeaderType().load(std::memory_order_acquire) == 0U &&
          view.RecursionCount().load(std::memory_order_relaxed) == 0U &&
          view.OwningThread().load(std::memory_order_relaxed) == 0U && host_cs->waiter_count == 0 &&
          !host_cs->released_for_waiter) {
        if (IsWaitStopping(ks)) {
          ReturnStatus(ctx, x_status_cancelled);
          return;
        }
        view.HeaderSize().store(4U, std::memory_order_relaxed);
        view.HeaderType().store(k_dispatcher_sync_event, std::memory_order_release);
        view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
        view.OwningThread().store(caller_be, std::memory_order_release);
        ReturnStatus(ctx, x_status_success);
        return;
      }

      if (IsWaitStopping(ks)) {
        ReturnStatus(ctx, x_status_cancelled);
        return;
      }

      if (view.HeaderType().load(std::memory_order_relaxed) == 0U) {
        view.HeaderSize().store(4U, std::memory_order_relaxed);
        view.HeaderType().store(k_dispatcher_sync_event, std::memory_order_release);
      }

      const std::int32_t new_lc = AtomicAddBeI32(view.LockCount(), 1, std::memory_order_acq_rel);
      if (new_lc <= 0) {
        if (new_lc < 0) {
          view.LockCount().store(0U, std::memory_order_release);
        }
        view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
        view.OwningThread().store(caller_be, std::memory_order_release);
        ReturnStatus(ctx, x_status_success);
        return;
      }

      if (host_cs->released_for_waiter && host_cs->handoff_waiter == nullptr) {
        host_cs->released_for_waiter = false;
        view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
        view.OwningThread().store(caller_be, std::memory_order_release);
        ReturnStatus(ctx, x_status_success);
        return;
      }

      // Recover statically-initialized / untracked critical sections whose owning XThread already
      // exited without releasing the lock (`[S7-KRN-04]`).
      const std::uint32_t owner_id =
          base::ByteSwap(view.OwningThread().load(std::memory_order_acquire));
      if (host_cs->handoff_waiter == nullptr && owner_id != 0U && owner_id != caller_id) {
        if (ObjectRef<XThread> owner_thr = ks.object_table().LookupByGuestPtr<XThread>(owner_id);
            owner_thr && owner_thr->is_terminated()) {
          view.LockCount().store(EncodeBeI32(host_cs->waiter_count), std::memory_order_release);
          view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
          view.OwningThread().store(caller_be, std::memory_order_release);
          ReturnStatus(ctx, x_status_success);
          return;
        }
      }

      ++host_cs->waiter_count;
      const std::uint64_t my_gen = host_cs->generation;
      {
        ScopedKeyedWaiter waiter(coord, host_cs.get(), XThread::GetCurrentThread());
        while (host_cs->handoff_waiter != &waiter.node && host_cs->generation == my_gen &&
               !IsWaitStopping(ks)) {
          coord.ParkLocked(lock, &waiter.node, /*has_timeout=*/false, {});
        }
        const bool was_handoff_target = (host_cs->handoff_waiter == &waiter.node);
        waiter.EndLocked();

        if (host_cs->generation != my_gen) {
          if (IsWaitStopping(ks)) {
            ReturnStatus(ctx, x_status_cancelled);
            return;
          }
          continue;
        }

        if (IsWaitStopping(ks)) {
          --host_cs->waiter_count;
          (void)AtomicAddBeI32(view.LockCount(), -1, std::memory_order_acq_rel);
          if (was_handoff_target) {
            host_cs->handoff_waiter = nullptr;
            if (host_cs->waiter_count == 0) {
              host_cs->released_for_waiter = false;
            } else {
              host_cs->handoff_waiter =
                  coord.SelectAndWakeOneKeyedWaiterLocked(host_cs.get(), &relay_batch);
              host_cs->released_for_waiter = (host_cs->handoff_waiter != nullptr);
            }
          }
          ReturnStatus(ctx, x_status_cancelled);
          return;
        }

        host_cs->handoff_waiter = nullptr;
        host_cs->released_for_waiter = false;
        --host_cs->waiter_count;
        view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
        view.OwningThread().store(caller_be, std::memory_order_release);
        ReturnStatus(ctx, x_status_success);
        return;
      }
    }
  }

  // Fallback locked path for unaligned or non-direct-RW guest pointers.
  const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
  WaitCoordinator& coord = ks.wait_coordinator();
  WaitCoordinator::WakeBatch relay_batch;

  std::unique_lock lock(coord.mutex());
  if (host_cs->fallback_owner_thread_id == caller_id) {
    ++host_cs->fallback_recursion_count;
    SyncGuestCriticalSectionFallbackFields(ks.memory(), cs_ptr, *host_cs);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (host_cs->fallback_owner_thread_id != 0U || host_cs->fallback_handoff_waiter != nullptr) {
    ++host_cs->fallback_waiter_count;
    const std::uint64_t my_gen = host_cs->generation;
    SyncGuestCriticalSectionFallbackFields(ks.memory(), cs_ptr, *host_cs);
    {
      ScopedKeyedWaiter waiter(coord, host_cs.get(), XThread::GetCurrentThread());
      while (host_cs->fallback_handoff_waiter != &waiter.node &&
             (host_cs->fallback_handoff_waiter != nullptr ||
              host_cs->fallback_owner_thread_id != 0U) &&
             !IsWaitStopping(ks)) {
        coord.ParkLocked(lock, &waiter.node, /*has_timeout=*/false, {});
      }
      const bool was_handoff = (host_cs->fallback_handoff_waiter == &waiter.node);
      waiter.EndLocked();
      if (host_cs->generation == my_gen && host_cs->fallback_waiter_count > 0) {
        --host_cs->fallback_waiter_count;
      }
      if (was_handoff) {
        host_cs->fallback_handoff_waiter = nullptr;
      }
      if (IsWaitStopping(ks)) {
        if (was_handoff && host_cs->fallback_owner_thread_id == 0U &&
            host_cs->fallback_waiter_count > 0) {
          host_cs->fallback_handoff_waiter =
              coord.SelectAndWakeOneKeyedWaiterLocked(host_cs.get(), &relay_batch);
        }
        SyncGuestCriticalSectionFallbackFields(ks.memory(), cs_ptr, *host_cs);
        ReturnStatus(ctx, x_status_cancelled);
        return;
      }
    }
  }

  host_cs->fallback_owner_thread_id = caller_id;
  host_cs->fallback_recursion_count = 1;
  SyncGuestCriticalSectionFallbackFields(ks.memory(), cs_ptr, *host_cs);
  ReturnStatus(ctx, x_status_success);
}

void RtlTryEnterCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t cs_ptr = ArgGuestAddr(ctx, 0U);
  if (cs_ptr == 0U) {
    ReturnBool(ctx, false);
    return;
  }

  const std::uint32_t caller_id = CurrentCriticalSectionOwnerId();
  if (FastGuestCsView view{}; TryGetFastGuestCs(ks.memory(), cs_ptr, &view)) {
    const std::uint32_t caller_be = EncodeBeU32(caller_id);

    // 1. Lock-free recursive try-enter (0 mutexes).
    if (view.OwningThread().load(std::memory_order_relaxed) == caller_be) {
      (void)AtomicAddBeI32(view.LockCount(), 1, std::memory_order_relaxed);
      const std::int32_t rec = DecodeBeI32(view.RecursionCount().load(std::memory_order_relaxed));
      view.RecursionCount().store(EncodeBeI32(rec + 1), std::memory_order_relaxed);
      ReturnBool(ctx, true);
      return;
    }

    // 2. Lock-free uncontended try-enter: CAS lock_count -1 -> 0 (0 mutexes).
    if (view.HeaderType().load(std::memory_order_relaxed) != 0U) {
      std::uint32_t expected_unlocked = k_be_unlocked_lock_count;
      if (view.LockCount().compare_exchange_strong(expected_unlocked, 0U, std::memory_order_acquire,
                                                   std::memory_order_relaxed)) {
        view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
        view.OwningThread().store(caller_be, std::memory_order_release);
        ReturnBool(ctx, true);
        return;
      }
      ReturnBool(ctx, false);
      return;
    }

    std::uint32_t cur_lc = view.LockCount().load(std::memory_order_acquire);
    if (cur_lc == k_be_unlocked_lock_count) {
      view.HeaderSize().store(4U, std::memory_order_relaxed);
      view.HeaderType().store(k_dispatcher_sync_event, std::memory_order_release);
      if (view.LockCount().compare_exchange_strong(cur_lc, 0U, std::memory_order_acq_rel,
                                                   std::memory_order_relaxed)) {
        view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
        view.OwningThread().store(caller_be, std::memory_order_release);
        ReturnBool(ctx, true);
        return;
      }
    }

    // 3. Zero-filled uninitialized struct check under WaitCoordinator::mutex().
    if (cur_lc == 0U && view.HeaderType().load(std::memory_order_acquire) == 0U) {
      const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
      WaitCoordinator& coord = ks.wait_coordinator();
      std::scoped_lock lock(coord.mutex());
      if (view.LockCount().load(std::memory_order_acquire) == 0U &&
          view.HeaderType().load(std::memory_order_acquire) == 0U &&
          view.RecursionCount().load(std::memory_order_relaxed) == 0U &&
          view.OwningThread().load(std::memory_order_relaxed) == 0U && host_cs->waiter_count == 0 &&
          !host_cs->released_for_waiter) {
        view.HeaderSize().store(4U, std::memory_order_relaxed);
        view.HeaderType().store(k_dispatcher_sync_event, std::memory_order_release);
        view.RecursionCount().store(k_be_one, std::memory_order_relaxed);
        view.OwningThread().store(caller_be, std::memory_order_release);
        ReturnBool(ctx, true);
        return;
      }
    }

    ReturnBool(ctx, false);
    return;
  }

  // Fallback locked path for unaligned or non-direct-RW guest pointers.
  const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
  WaitCoordinator& coord = ks.wait_coordinator();

  std::scoped_lock lock(coord.mutex());
  if (host_cs->fallback_owner_thread_id == 0U && host_cs->fallback_handoff_waiter == nullptr) {
    host_cs->fallback_owner_thread_id = caller_id;
    host_cs->fallback_recursion_count = 1;
    SyncGuestCriticalSectionFallbackFields(ks.memory(), cs_ptr, *host_cs);
    ReturnBool(ctx, true);
    return;
  }
  if (host_cs->fallback_owner_thread_id == caller_id) {
    ++host_cs->fallback_recursion_count;
    SyncGuestCriticalSectionFallbackFields(ks.memory(), cs_ptr, *host_cs);
    ReturnBool(ctx, true);
    return;
  }
  ReturnBool(ctx, false);
}

void RtlLeaveCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t cs_ptr = ArgGuestAddr(ctx, 0U);
  if (cs_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  // Authentic Xbox 360 / NT RtlLeaveCriticalSection semantics: decrement RecursionCount and release
  // the critical section regardless of whether the calling thread matches OwningThread (used by
  // worker-pool group locks where one worker enters on 0->1 and a different worker leaves on 1->0).
  // Still guard against leaving an already-unlocked critical section (OwningThread == 0 / rec <=
  // 0).
  if (FastGuestCsView view{}; TryGetFastGuestCs(ks.memory(), cs_ptr, &view)) {
    if (view.OwningThread().load(std::memory_order_acquire) == 0U) {
      ReturnStatus(ctx, x_status_success);
      return;
    }

    const std::int32_t rec = DecodeBeI32(view.RecursionCount().load(std::memory_order_acquire));
    if (rec > 1) {
      // Lock-free recursive leave: critical section remains held (0 mutexes).
      view.RecursionCount().store(EncodeBeI32(rec - 1), std::memory_order_release);
      (void)AtomicAddBeI32(view.LockCount(), -1, std::memory_order_acq_rel);
      ReturnStatus(ctx, x_status_success);
      return;
    }
    if (rec <= 0) {
      ReturnStatus(ctx, x_status_success);
      return;
    }

    // Lock-free uncontended final leave: clear ownership, then CAS lock_count 0 -> -1 (0 mutexes,
    // 0 WaitCoordinator notifications when uncontended!).
    view.RecursionCount().store(0U, std::memory_order_relaxed);
    view.OwningThread().store(0U, std::memory_order_relaxed);
    std::uint32_t expected_zero = 0U;
    if (view.LockCount().compare_exchange_strong(expected_zero, k_be_unlocked_lock_count,
                                                 std::memory_order_release,
                                                 std::memory_order_relaxed)) {
      ReturnStatus(ctx, x_status_success);
      return;
    }

    // Contended final leave: decrement lock_count and directly hand off ownership to the head
    // FIFO waiter on THIS critical section so tight re-enter loops cannot starve blocked waiters.
    const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
    WaitCoordinator& coord = ks.wait_coordinator();
    {
      WaitCoordinator::WakeBatch wake_batch;
      std::scoped_lock lock(coord.mutex());
      (void)AtomicAddBeI32(view.LockCount(), -1, std::memory_order_acq_rel);
      if (host_cs->waiter_count > 0) {
        host_cs->handoff_waiter =
            coord.SelectAndWakeOneKeyedWaiterLocked(host_cs.get(), &wake_batch);
        host_cs->released_for_waiter = (host_cs->handoff_waiter != nullptr);
      }
    }
    ReturnStatus(ctx, x_status_success);
    return;
  }

  // Fallback locked path for unaligned or non-direct-RW guest pointers.
  const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
  WaitCoordinator& coord = ks.wait_coordinator();

  {
    WaitCoordinator::WakeBatch wake_batch;
    std::scoped_lock lock(coord.mutex());
    if (host_cs->fallback_owner_thread_id != 0U && host_cs->fallback_recursion_count > 0) {
      --host_cs->fallback_recursion_count;
      if (host_cs->fallback_recursion_count == 0) {
        host_cs->fallback_owner_thread_id = 0U;
        if (host_cs->fallback_waiter_count > 0) {
          host_cs->fallback_handoff_waiter =
              coord.SelectAndWakeOneKeyedWaiterLocked(host_cs.get(), &wake_batch);
        }
      }
      SyncGuestCriticalSectionFallbackFields(ks.memory(), cs_ptr, *host_cs);
    }
  }
  ReturnStatus(ctx, x_status_success);
}

void AbandonCriticalSectionsOwnedBy(KernelState& ks, std::uint32_t kthread_guest_addr,
                                    std::uint32_t thread_id) {
  if (kthread_guest_addr == 0U && thread_id == 0U) {
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  if (state->critical_section_entry_count.load(std::memory_order_acquire) == 0U) {
    return;
  }

  // Snapshot tracked critical sections under sync_mutex, then release sync_mutex BEFORE locking
  // WaitCoordinator::mutex() so lock ordering stays strictly acyclic.
  std::vector<std::pair<std::uint32_t, std::shared_ptr<CriticalSectionHostState>>> snapshot;
  {
    std::scoped_lock lock(state->sync_mutex);
    snapshot.reserve(state->critical_sections.size());
    for (const auto& [ptr, entry] : state->critical_sections) {
      if (entry != nullptr) {
        snapshot.emplace_back(ptr, entry);
      }
    }
  }
  if (snapshot.empty()) {
    return;
  }

  const auto matches_owner = [&](std::uint32_t owner_id) noexcept {
    return owner_id != 0U && ((kthread_guest_addr != 0U && owner_id == kthread_guest_addr) ||
                              (thread_id != 0U && owner_id == thread_id));
  };

  WaitCoordinator& coord = ks.wait_coordinator();
  WaitCoordinator::WakeBatch wake_batch;
  std::scoped_lock lock(coord.mutex());

  for (const auto& [cs_ptr, host_cs] : snapshot) {
    if (FastGuestCsView view{}; TryGetFastGuestCs(ks.memory(), cs_ptr, &view)) {
      const std::uint32_t owner_id =
          base::ByteSwap(view.OwningThread().load(std::memory_order_acquire));
      if (matches_owner(owner_id)) {
        view.RecursionCount().store(0U, std::memory_order_relaxed);
        view.OwningThread().store(0U, std::memory_order_release);
        if (host_cs->waiter_count > 0) {
          view.LockCount().store(EncodeBeI32(host_cs->waiter_count - 1), std::memory_order_release);
          host_cs->handoff_waiter =
              coord.SelectAndWakeOneKeyedWaiterLocked(host_cs.get(), &wake_batch);
          host_cs->released_for_waiter = (host_cs->handoff_waiter != nullptr);
        } else {
          view.LockCount().store(k_be_unlocked_lock_count, std::memory_order_release);
        }
      }
    }
    if (matches_owner(host_cs->fallback_owner_thread_id)) {
      host_cs->fallback_owner_thread_id = 0U;
      host_cs->fallback_recursion_count = 0;
      SyncGuestCriticalSectionFallbackFields(ks.memory(), cs_ptr, *host_cs);
      if (host_cs->fallback_waiter_count > 0) {
        host_cs->fallback_handoff_waiter =
            coord.SelectAndWakeOneKeyedWaiterLocked(host_cs.get(), &wake_batch);
      }
    }
  }
}

void KfAcquireSpinLock(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t old_irql = CurrentIrql(ks, ctx);
  SetCurrentIrql(ks, ctx, 2U);  // DISPATCH_LEVEL
  AcquireGuestSpinLock(ks, lock_ptr);
  ReturnU32(ctx, old_irql);
}

void KfReleaseSpinLock(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t old_irql = ArgU32(ctx, 1U);
  ReleaseGuestSpinLock(ks, lock_ptr);
  SetCurrentIrql(ks, ctx, old_irql);
  if (old_irql == 0U) {
    if (XThread* cur = XThread::GetCurrentThread();
        cur != nullptr && cur->HasPendingApcsFast() && !cur->AreSpecialKernelApcsDisabled()) {
      (void)cur->DeliverPendingApcs(/*include_user_apcs=*/false);
    }
  }
  ReturnU32(ctx, 0U);
}

void KeAcquireSpinLockAtRaisedIrql(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  AcquireGuestSpinLock(ks, ArgGuestAddr(ctx, 0U));
  ReturnU32(ctx, 0U);
}

void KeReleaseSpinLockFromRaisedIrql(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ReleaseGuestSpinLock(ks, ArgGuestAddr(ctx, 0U));
  ReturnU32(ctx, 0U);
}

void KeTryToAcquireSpinLockAtRaisedIrql(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ReturnBool(ctx, TryAcquireGuestSpinLock(ks, ArgGuestAddr(ctx, 0U)));
}

void KeRaiseIrqlToDpcLevel(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t old_irql = CurrentIrql(ks, ctx);
  SetCurrentIrql(ks, ctx, 2U);
  ReturnU32(ctx, old_irql);
}

void KfRaiseIrql(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t new_irql = ArgU32(ctx, 0U);
  const std::uint32_t old_irql = CurrentIrql(ks, ctx);
  SetCurrentIrql(ks, ctx, new_irql);
  ReturnU32(ctx, old_irql);
}

void KfLowerIrql(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t new_irql = ArgU32(ctx, 0U);
  SetCurrentIrql(ks, ctx, new_irql);
  if (new_irql == 0U) {
    if (XThread* cur = XThread::GetCurrentThread();
        cur != nullptr && cur->HasPendingApcsFast() && !cur->AreSpecialKernelApcsDisabled()) {
      (void)cur->DeliverPendingApcs(/*include_user_apcs=*/false);
    }
  }
  ReturnU32(ctx, 0U);
}

void ExInitializeReadWriteLock(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  if (lock_ptr != 0U) {
    const auto rw = GetOrCreateRwLock(ks, lock_ptr);
    WaitCoordinator& coord = ks.wait_coordinator();
    {
      WaitCoordinator::WakeBatch wake_batch;
      std::scoped_lock lock(coord.mutex());
      rw->exclusive_owner_thread_id = 0U;
      rw->exclusive_recursion = 0U;
      rw->total_shared_count = 0U;
      rw->exclusive_waiters = 0U;
      rw->exclusive_handoff_waiter = nullptr;
      rw->shared_owners.clear();
      (void)coord.WakeKeyLocked(RwExclusiveWaitKey(rw.get()),
                                std::numeric_limits<std::uint32_t>::max(), &wake_batch);
      (void)coord.WakeKeyLocked(RwSharedWaitKey(rw.get()),
                                std::numeric_limits<std::uint32_t>::max(), &wake_batch);
    }
    if (memory::Memory* mem = ks.memory(); IsGuestRangeAllocated(mem, lock_ptr, 16U)) {
      mem->ZeroGuest(lock_ptr, 16U);
    }
  }
  ReturnU32(ctx, 0U);
}

void ExAcquireReadWriteLockExclusive(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  if (lock_ptr != 0U) {
    const auto rw = GetOrCreateRwLock(ks, lock_ptr);
    const std::uint32_t caller_id = XObject::CurrentWaiterThreadId();
    WaitCoordinator& coord = ks.wait_coordinator();
    WaitCoordinator::WakeBatch relay_batch;

    std::unique_lock lock(coord.mutex());
    if (rw->exclusive_owner_thread_id == caller_id) {
      ++rw->exclusive_recursion;
      SyncGuestRwLockWord(ks.memory(), lock_ptr, *rw);
      ReturnU32(ctx, 0U);
      return;
    }

    if (rw->exclusive_owner_thread_id != 0U || rw->total_shared_count > 0U ||
        rw->exclusive_handoff_waiter != nullptr) {
      ++rw->exclusive_waiters;
      {
        ScopedKeyedWaiter waiter(coord, RwExclusiveWaitKey(rw.get()), XThread::GetCurrentThread());
        while (rw->exclusive_handoff_waiter != &waiter.node &&
               (rw->exclusive_handoff_waiter != nullptr || rw->exclusive_owner_thread_id != 0U ||
                rw->total_shared_count != 0U) &&
               !IsWaitStopping(ks)) {
          coord.ParkLocked(lock, &waiter.node, /*has_timeout=*/false, {});
        }
        const bool was_handoff = (rw->exclusive_handoff_waiter == &waiter.node);
        waiter.EndLocked();
        if (rw->exclusive_waiters > 0U) {
          --rw->exclusive_waiters;
        }
        if (was_handoff) {
          rw->exclusive_handoff_waiter = nullptr;
        }
        if (IsWaitStopping(ks)) {
          if (rw->exclusive_owner_thread_id == 0U && rw->exclusive_handoff_waiter == nullptr) {
            if (rw->exclusive_waiters > 0U && rw->total_shared_count == 0U) {
              rw->exclusive_handoff_waiter = coord.SelectAndWakeOneKeyedWaiterLocked(
                  RwExclusiveWaitKey(rw.get()), &relay_batch);
            } else if (rw->exclusive_waiters == 0U) {
              (void)coord.WakeKeyLocked(RwSharedWaitKey(rw.get()),
                                        std::numeric_limits<std::uint32_t>::max(), &relay_batch);
            }
          }
          ReturnU32(ctx, 0U);
          return;
        }
      }
    }

    rw->exclusive_owner_thread_id = caller_id;
    rw->exclusive_recursion = 1U;
    SyncGuestRwLockWord(ks.memory(), lock_ptr, *rw);
  }
  ReturnU32(ctx, 0U);
}

void ExAcquireReadWriteLockShared(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  if (lock_ptr != 0U) {
    const auto rw = GetOrCreateRwLock(ks, lock_ptr);
    const std::uint32_t caller_id = XObject::CurrentWaiterThreadId();
    WaitCoordinator& coord = ks.wait_coordinator();

    std::unique_lock lock(coord.mutex());
    if (rw->exclusive_owner_thread_id == caller_id) {
      ++rw->exclusive_recursion;
      SyncGuestRwLockWord(ks.memory(), lock_ptr, *rw);
      ReturnU32(ctx, 0U);
      return;
    }

    const bool already_shared = rw->shared_owners.contains(caller_id);
    if (rw->exclusive_owner_thread_id != 0U || rw->exclusive_handoff_waiter != nullptr ||
        (!already_shared && rw->exclusive_waiters > 0U)) {
      ScopedKeyedWaiter waiter(coord, RwSharedWaitKey(rw.get()), XThread::GetCurrentThread());
      while ((rw->exclusive_owner_thread_id != 0U || rw->exclusive_handoff_waiter != nullptr ||
              (!already_shared && rw->exclusive_waiters > 0U)) &&
             !IsWaitStopping(ks)) {
        coord.ParkLocked(lock, &waiter.node, /*has_timeout=*/false, {});
      }
      waiter.EndLocked();
      if (IsWaitStopping(ks)) {
        ReturnU32(ctx, 0U);
        return;
      }
    }

    ++rw->shared_owners[caller_id];
    ++rw->total_shared_count;
    SyncGuestRwLockWord(ks.memory(), lock_ptr, *rw);
  }
  ReturnU32(ctx, 0U);
}

void ExReleaseReadWriteLock(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  if (lock_ptr != 0U) {
    const auto rw = GetOrCreateRwLock(ks, lock_ptr);
    const std::uint32_t caller_id = XObject::CurrentWaiterThreadId();
    WaitCoordinator& coord = ks.wait_coordinator();
    WaitCoordinator::WakeBatch wake_batch;

    std::scoped_lock lock(coord.mutex());
    if (rw->exclusive_owner_thread_id == caller_id && rw->exclusive_recursion > 0U) {
      --rw->exclusive_recursion;
      if (rw->exclusive_recursion == 0U) {
        rw->exclusive_owner_thread_id = 0U;
        if (rw->exclusive_waiters > 0U) {
          rw->exclusive_handoff_waiter =
              coord.SelectAndWakeOneKeyedWaiterLocked(RwExclusiveWaitKey(rw.get()), &wake_batch);
        } else {
          (void)coord.WakeKeyLocked(RwSharedWaitKey(rw.get()),
                                    std::numeric_limits<std::uint32_t>::max(), &wake_batch);
        }
      }
      SyncGuestRwLockWord(ks.memory(), lock_ptr, *rw);
    } else if (const auto it = rw->shared_owners.find(caller_id);
               it != rw->shared_owners.end() && it->second > 0U) {
      --it->second;
      if (it->second == 0U) {
        rw->shared_owners.erase(it);
      }
      if (rw->total_shared_count > 0U) {
        --rw->total_shared_count;
      }
      if (rw->total_shared_count == 0U && rw->exclusive_waiters > 0U &&
          rw->exclusive_owner_thread_id == 0U && rw->exclusive_handoff_waiter == nullptr) {
        rw->exclusive_handoff_waiter =
            coord.SelectAndWakeOneKeyedWaiterLocked(RwExclusiveWaitKey(rw.get()), &wake_batch);
      }
      SyncGuestRwLockWord(ks.memory(), lock_ptr, *rw);
    }
  }
  ReturnU32(ctx, 0U);
}

void KeLockL2(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void KeUnlockL2(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void KeEnableFpuExceptions(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void KeFlushCacheRange(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void KeSweepDcacheRange(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, 0U);
}

void KeSweepIcacheRange(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t base_addr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t size = ArgU32(ctx, 2U);
  if (ks.a64_backend() != nullptr && ks.a64_backend()->IsInitialized() && base_addr != 0U &&
      size != 0U) {
    (void)ks.a64_backend()->InvalidateGuestRange(base_addr, size);
  }
  ReturnU32(ctx, 0U);
}

void KeSaveFloatingPointState(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void KeRestoreFloatingPointState(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void KeSaveVectorUnitState(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

void KeRestoreVectorUnitState(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_success);
}

// ============================================================================
// TLS
// ============================================================================

void KeTlsAlloc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, ks.tls_allocator().AllocateSlot());
}

void KeTlsFree(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t slot = ArgU32(ctx, 0U);
  ReturnBool(ctx, ks.tls_allocator().FreeSlot(slot));
}

void KeTlsGetValue(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t slot = ArgU32(ctx, 0U);
  if (slot == 0U || slot > max_tls_slots) {
    ReturnU32(ctx, 0U);
    return;
  }
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnU32(ctx, cur->GetTlsValue(slot));
    return;
  }
  memory::Memory* mem = ks.memory();
  if (ctx.r[13] != 0ULL && mem != nullptr && mem->IsInitialized()) {
    // Non-XThread fallback: resolve unified Xenon negative-offset TLS slot `tls_base - 4 * slot`
    // via KPCR+0x00 (falling back to KTHREAD+0x68 if KPCR+0x00 is unpopulated).
    const auto kpcr_va = static_cast<std::uint32_t>(ctx.r[13]);
    const std::uint32_t byte_off = slot * static_cast<std::uint32_t>(sizeof(std::uint32_t));
    if (mem->shadow_page_table().LoadAddress(kpcr_va).IsAllocated()) {
      const auto kpcr_tls = mem->Read<std::uint32_t>(kpcr_va + offsetof(GuestKpcr, tls_ptr));
      std::uint32_t kthread_tls = 0U;
      const auto kthread_va =
          mem->Read<std::uint32_t>(kpcr_va + offsetof(GuestKpcr, current_thread));
      if (kthread_va != 0U && mem->shadow_page_table().LoadAddress(kthread_va).IsAllocated()) {
        kthread_tls = mem->Read<std::uint32_t>(kthread_va + offsetof(GuestKthread, tls_address));
      }
      const std::uint32_t candidates[2] = {kpcr_tls, kthread_tls};
      for (const std::uint32_t tls_base : candidates) {
        if (tls_base >= byte_off) {
          const std::uint32_t slot_va = tls_base - byte_off;
          if (IsGuestRangeAllocated(mem, slot_va, sizeof(std::uint32_t))) {
            ReturnU32(ctx, mem->Read<std::uint32_t>(slot_va));
            return;
          }
        }
      }
    }
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  const std::uint64_t key =
      (static_cast<std::uint64_t>(XObject::CurrentWaiterThreadId()) << 32U) | slot;
  if (const auto it = state->host_fallback_tls.find(key); it != state->host_fallback_tls.end()) {
    ReturnU32(ctx, it->second);
    return;
  }
  ReturnU32(ctx, 0U);
}

void KeTlsSetValue(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t slot = ArgU32(ctx, 0U);
  const std::uint32_t value = ArgU32(ctx, 1U);
  if (slot == 0U || slot > max_tls_slots) {
    ReturnBool(ctx, false);
    return;
  }
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnBool(ctx, cur->SetTlsValue(slot, value));
    return;
  }
  memory::Memory* mem = ks.memory();
  if (ctx.r[13] != 0ULL && mem != nullptr && mem->IsInitialized()) {
    // Non-XThread fallback: resolve unified Xenon negative-offset TLS slot `tls_base - 4 * slot`
    // via KPCR+0x00 (falling back to KTHREAD+0x68 if KPCR+0x00 is unpopulated).
    const auto kpcr_va = static_cast<std::uint32_t>(ctx.r[13]);
    const std::uint32_t byte_off = slot * static_cast<std::uint32_t>(sizeof(std::uint32_t));
    if (mem->shadow_page_table().LoadAddress(kpcr_va).IsAllocated()) {
      const auto kpcr_tls = mem->Read<std::uint32_t>(kpcr_va + offsetof(GuestKpcr, tls_ptr));
      std::uint32_t kthread_tls = 0U;
      const auto kthread_va =
          mem->Read<std::uint32_t>(kpcr_va + offsetof(GuestKpcr, current_thread));
      if (kthread_va != 0U && mem->shadow_page_table().LoadAddress(kthread_va).IsAllocated()) {
        kthread_tls = mem->Read<std::uint32_t>(kthread_va + offsetof(GuestKthread, tls_address));
      }
      const std::uint32_t candidates[2] = {kpcr_tls, kthread_tls};
      for (const std::uint32_t tls_base : candidates) {
        if (tls_base >= byte_off) {
          const std::uint32_t slot_va = tls_base - byte_off;
          if (IsGuestRangeWritable(mem, slot_va, sizeof(std::uint32_t))) {
            mem->Write<std::uint32_t>(slot_va, value);
            ReturnBool(ctx, true);
            return;
          }
        }
      }
    }
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  const std::uint64_t key =
      (static_cast<std::uint64_t>(XObject::CurrentWaiterThreadId()) << 32U) | slot;
  state->host_fallback_tls[key] = value;
  ReturnBool(ctx, true);
}

// ============================================================================
// Clocks & BugCheck
// ============================================================================

void KeQueryPerformanceFrequency(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // Exact Xbox 360 Xenon PowerPC timebase frequency: 49,875,000 Hz.
  ReturnU64(ctx, base::QueryGuestTickFrequency());
}

void KeQueryPerformanceCounter(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t opt_freq_ptr = ArgGuestAddr(ctx, 0U);
  if (opt_freq_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint64_t>(opt_freq_ptr, base::QueryGuestTickFrequency());
  }
  // Ordered CNTVCT_EL0 -> 49.875 MHz Xenon timebase (< 0.1% drift).
  ReturnU64(ctx, base::QueryGuestTickCount());
}

void KeQuerySystemTime(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t out_time_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint64_t ft = base::QueryGuestSystemTime();
  if (out_time_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint64_t>(out_time_ptr, ft);
  }
  UpdateGuestTimestampBundle(ks);
  ReturnU32(ctx, 0U);
}

void KeQueryInterruptTime(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UpdateGuestTimestampBundle(ks);
  ReturnU32(ctx, static_cast<std::uint32_t>(base::QueryHostUptimeNs() / 1'000'000ULL));
}

void NtSetSystemTime(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t new_time_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t old_time_ptr = ArgGuestAddr(ctx, 1U);
  if (mem == nullptr || !mem->IsInitialized() || new_time_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }
  const std::uint64_t prev_time = base::QueryGuestSystemTime();
  const auto new_time = mem->Read<std::uint64_t>(new_time_ptr);
  base::SetGuestSystemTimeBase(new_time);
  if (old_time_ptr != 0U) {
    mem->Write<std::uint64_t>(old_time_ptr, prev_time);
  }
  UpdateGuestTimestampBundle(ks);
  ReturnStatus(ctx, x_status_success);
}

void KeBugCheck(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t code = ArgU32(ctx, 0U);
  XELLO_LOG_ERROR(base::LogCategory::kKernel, "Guest KeBugCheck(0x{:08X})", code);
  GetXboxkrnlState(ks)->last_bugcheck_code.store(code, std::memory_order_release);
  ks.RequestTitleTermination(code);
  ReturnU32(ctx, 0U);
}

void KeBugCheckEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t code = ArgU32(ctx, 0U);
  const std::uint32_t p1 = ArgU32(ctx, 1U);
  const std::uint32_t p2 = ArgU32(ctx, 2U);
  const std::uint32_t p3 = ArgU32(ctx, 3U);
  const std::uint32_t p4 = ArgU32(ctx, 4U);
  XELLO_LOG_ERROR(
      base::LogCategory::kKernel,
      "Guest KeBugCheckEx(code=0x{:08X}, p1=0x{:08X}, p2=0x{:08X}, p3=0x{:08X}, p4=0x{:08X})", code,
      p1, p2, p3, p4);
  GetXboxkrnlState(ks)->last_bugcheck_code.store(code, std::memory_order_release);
  ks.RequestTitleTermination(code);
  ReturnU32(ctx, 0U);
}

void KeSetCurrentStackPointers(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t stack_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t thread_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t stack_alloc_base = ArgGuestAddr(ctx, 2U);
  const std::uint32_t stack_base = ArgGuestAddr(ctx, 3U);
  const std::uint32_t stack_limit = ArgGuestAddr(ctx, 4U);
  (void)stack_alloc_base;

  if (stack_ptr != 0U) {
    ctx.r[1] = stack_ptr;
  }
  if (ObjectRef<XThread> thr = ResolveGuestThreadPtr(ks, thread_ptr); thr) {
    thr->SetStackPointers(stack_base, stack_limit);
  } else if (memory::Memory* mem = ks.memory();
             IsGuestRangeAllocated(mem, thread_ptr, sizeof(GuestKthread))) {
    mem->Write<std::uint32_t>(
        thread_ptr + static_cast<std::uint32_t>(offsetof(GuestKthread, stack_base)), stack_base);
    mem->Write<std::uint32_t>(
        thread_ptr + static_cast<std::uint32_t>(offsetof(GuestKthread, stack_limit)), stack_limit);
  }
  ReturnBool(ctx, true);
}

void InterlockedFlushSList(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t header_ptr = ArgGuestAddr(ctx, 0U);
  if (!IsGuestRangeAllocated(mem, header_ptr, sizeof(std::uint64_t))) {
    ReturnU32(ctx, 0U);
    return;
  }

  // Standard 8-byte-aligned SLIST_HEADER: lock-free 64-bit CAS directly in guest RAM so HLE
  // InterlockedFlushSList synchronizes atomically with inline PPC lwarx/stwcx. SList ops.
  if ((header_ptr & 7U) == 0U) {
    auto* host_hdr = reinterpret_cast<std::uint64_t*>(mem->TranslateVirtual(header_ptr));
    std::atomic_ref<std::uint64_t> atomic_hdr(*host_hdr);
    std::uint64_t expected_raw = atomic_hdr.load(std::memory_order_acquire);
    while (true) {
      const std::uint64_t cur_be = base::ByteSwap(expected_raw);
      const auto head = static_cast<std::uint32_t>(cur_be >> 32U);
      const auto seq = static_cast<std::uint16_t>(cur_be & 0xFFFFU);
      const auto new_seq = static_cast<std::uint16_t>(seq + 1U);
      const std::uint64_t desired_raw = base::ByteSwap(static_cast<std::uint64_t>(new_seq));
      if (atomic_hdr.compare_exchange_weak(expected_raw, desired_raw, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
        ReturnU32(ctx, head);
        return;
      }
    }
  }

  // Misaligned fallback (avoids UB on std::atomic_ref<uint64_t>).
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  const auto head = mem->Read<std::uint32_t>(header_ptr + 0U);
  const auto seq = mem->Read<std::uint16_t>(header_ptr + 6U);
  mem->Write<std::uint32_t>(header_ptr + 0U, 0U);
  mem->Write<std::uint16_t>(header_ptr + 4U, 0U);
  mem->Write<std::uint16_t>(header_ptr + 6U, static_cast<std::uint16_t>(seq + 1U));
  ReturnU32(ctx, head);
}

void InterlockedPopEntrySList(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t header_ptr = ArgGuestAddr(ctx, 0U);
  if (!IsGuestRangeAllocated(mem, header_ptr, sizeof(std::uint64_t))) {
    ReturnU32(ctx, 0U);
    return;
  }

  if ((header_ptr & 7U) == 0U) {
    auto* host_hdr = reinterpret_cast<std::uint64_t*>(mem->TranslateVirtual(header_ptr));
    std::atomic_ref<std::uint64_t> atomic_hdr(*host_hdr);
    std::uint64_t expected_raw = atomic_hdr.load(std::memory_order_acquire);
    while (true) {
      const std::uint64_t cur_be = base::ByteSwap(expected_raw);
      const auto head = static_cast<std::uint32_t>(cur_be >> 32U);
      if (head == 0U || !IsGuestRangeAllocated(mem, head, sizeof(std::uint32_t))) {
        ReturnU32(ctx, 0U);
        return;
      }
      const auto next = mem->Read<std::uint32_t>(head);
      const auto depth = static_cast<std::uint16_t>((cur_be >> 16U) & 0xFFFFU);
      const auto seq = static_cast<std::uint16_t>(cur_be & 0xFFFFU);
      const auto new_depth =
          (depth > 0U) ? static_cast<std::uint16_t>(depth - 1U) : std::uint16_t{0U};
      const auto new_seq = static_cast<std::uint16_t>(seq + 1U);
      const std::uint64_t new_be = (static_cast<std::uint64_t>(next) << 32U) |
                                   (static_cast<std::uint64_t>(new_depth) << 16U) |
                                   static_cast<std::uint64_t>(new_seq);
      const std::uint64_t desired_raw = base::ByteSwap(new_be);
      if (atomic_hdr.compare_exchange_weak(expected_raw, desired_raw, std::memory_order_acq_rel,
                                           std::memory_order_acquire)) {
        ReturnU32(ctx, head);
        return;
      }
    }
  }

  // Misaligned fallback.
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  const auto head = mem->Read<std::uint32_t>(header_ptr + 0U);
  if (head == 0U || !IsGuestRangeAllocated(mem, head, sizeof(std::uint32_t))) {
    ReturnU32(ctx, 0U);
    return;
  }
  const auto next = mem->Read<std::uint32_t>(head);
  const auto depth = mem->Read<std::uint16_t>(header_ptr + 4U);
  const auto seq = mem->Read<std::uint16_t>(header_ptr + 6U);
  mem->Write<std::uint32_t>(header_ptr + 0U, next);
  mem->Write<std::uint16_t>(header_ptr + 4U,
                            depth > 0U ? static_cast<std::uint16_t>(depth - 1U) : 0U);
  mem->Write<std::uint16_t>(header_ptr + 6U, static_cast<std::uint16_t>(seq + 1U));
  ReturnU32(ctx, head);
}

}  // namespace xello::kernel::xboxkrnl
