// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/base/logging.h"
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
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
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
    return mem->Read<std::uint32_t>(cur->kpcr_guest_addr() + offsetof(GuestKpcr, current_irql));
  }
  if (ctx.r[13] != 0ULL && mem != nullptr && mem->IsInitialized()) {
    const auto kpcr_va = static_cast<std::uint32_t>(ctx.r[13]);
    if (mem->shadow_page_table().LoadAddress(kpcr_va).IsAllocated()) {
      return mem->Read<std::uint32_t>(kpcr_va + offsetof(GuestKpcr, current_irql));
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
  if (XThread* cur = XThread::GetCurrentThread();
      cur != nullptr && cur->kpcr_guest_addr() != 0U && mem != nullptr && mem->IsInitialized()) {
    mem->Write<std::uint32_t>(cur->kpcr_guest_addr() + offsetof(GuestKpcr, current_irql), new_irql);
    return;
  }
  if (ctx.r[13] != 0ULL && mem != nullptr && mem->IsInitialized()) {
    const auto kpcr_va = static_cast<std::uint32_t>(ctx.r[13]);
    if (mem->shadow_page_table().LoadAddress(kpcr_va).IsAllocated()) {
      mem->Write<std::uint32_t>(kpcr_va + offsetof(GuestKpcr, current_irql), new_irql);
      return;
    }
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  state->host_thread_irql[XObject::CurrentWaiterThreadId()] = new_irql;
}

[[nodiscard]] std::shared_ptr<CriticalSectionHostState> GetOrCreateCriticalSection(
    KernelState& ks, std::uint32_t cs_ptr) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  auto& entry = state->critical_sections[cs_ptr];
  if (!entry) {
    entry = std::make_shared<CriticalSectionHostState>();
  }
  return entry;
}

void SyncGuestCriticalSectionFields(memory::Memory* mem, std::uint32_t cs_ptr,
                                    const CriticalSectionHostState& cs) {
  if (mem == nullptr || !mem->IsInitialized() || cs_ptr == 0U) {
    return;
  }
  const std::int32_t lock_count =
      (cs.owner_thread_id == 0U) ? -1 : (cs.recursion_count - 1 + cs.waiter_count);
  mem->Write<std::uint32_t>(cs_ptr + offsetof(GuestRtlCriticalSection, lock_count),
                            static_cast<std::uint32_t>(lock_count));
  mem->Write<std::uint32_t>(cs_ptr + offsetof(GuestRtlCriticalSection, recursion_count),
                            static_cast<std::uint32_t>(cs.recursion_count));
  mem->Write<std::uint32_t>(cs_ptr + offsetof(GuestRtlCriticalSection, owning_thread),
                            cs.owner_thread_id);
}

[[nodiscard]] std::shared_ptr<std::shared_mutex> GetOrCreateRwLock(KernelState& ks,
                                                                   std::uint32_t lock_ptr) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  auto& entry = state->rw_locks[lock_ptr];
  if (!entry) {
    entry = std::make_shared<std::shared_mutex>();
  }
  return entry;
}

void AcquireGuestSpinLock(KernelState& ks, std::uint32_t lock_ptr) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || lock_ptr == 0U) {
    return;
  }
  if ((lock_ptr & 3U) != 0U) {
    return;
  }
  auto* host_word = reinterpret_cast<std::uint32_t*>(mem->TranslateVirtual(lock_ptr));
  const std::uint32_t token = base::ByteSwap(XObject::CurrentWaiterThreadId() | 1U);
  while (!ks.IsShuttingDown()) {
    std::uint32_t expected = 0U;
    if (__atomic_compare_exchange_n(host_word, &expected, token, /*weak=*/false, __ATOMIC_ACQUIRE,
                                    __ATOMIC_RELAXED)) {
      return;
    }
    std::this_thread::yield();
  }
}

void ReleaseGuestSpinLock(KernelState& ks, std::uint32_t lock_ptr) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || lock_ptr == 0U || (lock_ptr & 3U) != 0U) {
    return;
  }
  auto* host_word = reinterpret_cast<std::uint32_t*>(mem->TranslateVirtual(lock_ptr));
  __atomic_store_n(host_word, 0U, __ATOMIC_RELEASE);
}

[[nodiscard]] bool TryAcquireGuestSpinLock(KernelState& ks, std::uint32_t lock_ptr) {
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized() || lock_ptr == 0U || (lock_ptr & 3U) != 0U) {
    return false;
  }
  auto* host_word = reinterpret_cast<std::uint32_t*>(mem->TranslateVirtual(lock_ptr));
  const std::uint32_t token = base::ByteSwap(XObject::CurrentWaiterThreadId() | 1U);
  std::uint32_t expected = 0U;
  return __atomic_compare_exchange_n(host_word, &expected, token, /*weak=*/false, __ATOMIC_ACQUIRE,
                                     __ATOMIC_RELAXED);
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
  memory::Memory* mem = ks.memory();
  if (mem == nullptr || !mem->IsInitialized()) {
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  if (state->vars.ke_timestamp_bundle == 0U) {
    return;
  }
  GuestTimestampBundle bundle{};
  bundle.system_time = base::QueryGuestSystemTime();
  bundle.interrupt_time = static_cast<std::uint32_t>(base::QueryHostUptimeNs() / 1'000'000ULL);
  bundle.padding = 0U;
  mem->CopyToGuest(state->vars.ke_timestamp_bundle, &bundle, sizeof(bundle));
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
  if (raw < 0) {
    const std::uint64_t rel_100ns =
        (raw == std::numeric_limits<std::int64_t>::min())
            ? static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())
            : static_cast<std::uint64_t>(-raw);
    constexpr std::uint64_t max_100ns = std::numeric_limits<std::uint64_t>::max() / 100ULL;
    return (rel_100ns >= max_100ns) ? std::numeric_limits<std::uint64_t>::max()
                                    : (rel_100ns * 100ULL);
  }
  const std::uint64_t now_ft = base::QueryGuestSystemTime();
  const auto target_ft = static_cast<std::uint64_t>(raw);
  if (target_ft <= now_ft) {
    return 0ULL;
  }
  const std::uint64_t delta_100ns = target_ft - now_ft;
  constexpr std::uint64_t max_100ns = std::numeric_limits<std::uint64_t>::max() / 100ULL;
  return (delta_100ns >= max_100ns) ? std::numeric_limits<std::uint64_t>::max()
                                    : (delta_100ns * 100ULL);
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
        ks.object_table().RegisterGuestObject(guest_ptr, ev.Get());
        return ev;
      }
      break;
    }
    case k_dispatcher_mutant: {
      auto mut = MakeObject<XMutant>(&ks);
      if (mut->Initialize(signal_state <= 0)) {
        ks.object_table().RegisterGuestObject(guest_ptr, mut.Get());
        return mut;
      }
      break;
    }
    case k_dispatcher_semaphore: {
      const auto limit = static_cast<std::int32_t>(mem->Read<std::uint32_t>(guest_ptr + 16U));
      const auto max_count = std::max<std::int32_t>({1, limit, signal_state});
      const std::int32_t init_count = std::clamp<std::int32_t>(signal_state, 0, max_count);
      auto sem = MakeObject<XSemaphore>(&ks);
      if (sem->Initialize(init_count, max_count)) {
        ks.object_table().RegisterGuestObject(guest_ptr, sem.Get());
        return sem;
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
        ks.object_table().RegisterGuestObject(guest_ptr, timer.Get());
        return timer;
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
  params.stack_size = (stack_size == 0U) ? default_thread_stack_size : stack_size;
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

  std::uint32_t handle = x_invalid_handle_value;
  const std::uint32_t add_status = ks.object_table().AddHandle(thread, &handle);
  if (add_status != x_status_success) {
    thread->Terminate(0U);
    thread->Join();
    ReturnStatus(ctx, add_status);
    return;
  }

  if (mem != nullptr && mem->IsInitialized()) {
    if (handle_ptr != 0U) {
      mem->Write<std::uint32_t>(handle_ptr, handle);
    }
    if (thread_id_ptr != 0U) {
      mem->Write<std::uint32_t>(thread_id_ptr, thread->thread_id());
    }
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
}

void NtYieldExecution(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    (void)cur->DeliverPendingApcs();
  }
  std::this_thread::yield();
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
  const bool alertable = ArgU32(ctx, 3U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 4U);

  ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, object_ptr);
  if (!obj) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const std::optional<std::uint64_t> timeout_ns =
      (mem != nullptr && mem->IsInitialized()) ? ReadNtTimeoutNs(*mem, timeout_ptr) : std::nullopt;
  ReturnStatus(ctx, obj->Wait(timeout_ns, alertable));
}

void KeWaitForMultipleObjects(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t count = ArgU32(ctx, 0U);
  const std::uint32_t objects_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t wait_type = ArgU32(ctx, 2U);  // 0 = WaitAll, 1 = WaitAny
  const bool alertable = ArgU32(ctx, 5U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 6U);

  if (mem == nullptr || !mem->IsInitialized() || count == 0U || count > max_wait_objects ||
      objects_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::vector<ObjectRef<XObject>> refs;
  std::vector<XObject*> raw_ptrs;
  refs.reserve(count);
  raw_ptrs.reserve(count);

  for (std::uint32_t i = 0U; i < count; ++i) {
    const auto obj_guest_ptr = mem->Read<std::uint32_t>(objects_ptr + (i * 4U));
    ObjectRef<XObject> obj = ResolveKernelDispatcherObject(ks, obj_guest_ptr);
    if (!obj) {
      ReturnStatus(ctx, x_status_invalid_parameter);
      return;
    }
    raw_ptrs.push_back(obj.Get());
    refs.push_back(std::move(obj));
  }

  const std::optional<std::uint64_t> timeout_ns = ReadNtTimeoutNs(*mem, timeout_ptr);
  ReturnStatus(
      ctx, XObject::WaitMultiple(raw_ptrs, /*wait_all=*/wait_type == 0U, timeout_ns, alertable));
}

void NtWaitForSingleObjectEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const bool alertable = ArgU32(ctx, 2U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 3U);

  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  if (!obj) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  const std::optional<std::uint64_t> timeout_ns =
      (mem != nullptr && mem->IsInitialized()) ? ReadNtTimeoutNs(*mem, timeout_ptr) : std::nullopt;
  ReturnStatus(ctx, obj->Wait(timeout_ns, alertable));
}

void NtWaitForMultipleObjectsEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t count = ArgU32(ctx, 0U);
  const std::uint32_t handles_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t wait_type = ArgU32(ctx, 2U);  // 0 = WaitAll, 1 = WaitAny
  const bool alertable = ArgU32(ctx, 4U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 5U);

  if (mem == nullptr || !mem->IsInitialized() || count == 0U || count > max_wait_objects ||
      handles_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  std::vector<ObjectRef<XObject>> refs;
  std::vector<XObject*> raw_ptrs;
  refs.reserve(count);
  raw_ptrs.reserve(count);

  for (std::uint32_t i = 0U; i < count; ++i) {
    const auto handle = mem->Read<std::uint32_t>(handles_ptr + (i * 4U));
    ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
    if (!obj) {
      ReturnStatus(ctx, x_status_invalid_handle);
      return;
    }
    raw_ptrs.push_back(obj.Get());
    refs.push_back(std::move(obj));
  }

  const std::optional<std::uint64_t> timeout_ns = ReadNtTimeoutNs(*mem, timeout_ptr);
  ReturnStatus(
      ctx, XObject::WaitMultiple(raw_ptrs, /*wait_all=*/wait_type == 0U, timeout_ns, alertable));
}

void NtSignalAndWaitForSingleObjectEx(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t signal_handle = ArgU32(ctx, 0U);
  const std::uint32_t wait_handle = ArgU32(ctx, 1U);
  const bool alertable = ArgU32(ctx, 2U) != 0U;
  const std::uint32_t timeout_ptr = ArgGuestAddr(ctx, 4U);

  ObjectRef<XObject> signal_obj = ks.object_table().LookupObject(signal_handle);
  ObjectRef<XObject> wait_obj = ks.object_table().LookupObject(wait_handle);
  if (!signal_obj || !wait_obj) {
    ReturnStatus(ctx, x_status_invalid_handle);
    return;
  }

  std::uint32_t sig_status = x_status_success;
  switch (signal_obj->type()) {
    case ObjectType::kEvent:
      (void)static_cast<XEvent*>(signal_obj.Get())->Set();
      break;
    case ObjectType::kMutant:
      sig_status = static_cast<XMutant*>(signal_obj.Get())->ReleaseMutant();
      break;
    case ObjectType::kSemaphore:
      sig_status = static_cast<XSemaphore*>(signal_obj.Get())->Release(1);
      break;
    default:
      sig_status = x_status_object_type_mismatch;
      break;
  }
  if (sig_status != x_status_success) {
    ReturnStatus(ctx, sig_status);
    return;
  }

  const std::optional<std::uint64_t> timeout_ns =
      (mem != nullptr && mem->IsInitialized()) ? ReadNtTimeoutNs(*mem, timeout_ptr) : std::nullopt;
  ReturnStatus(ctx, wait_obj->Wait(timeout_ns, alertable));
}

void KeDelayExecutionThread(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const bool alertable = ArgU32(ctx, 1U) != 0U;
  const std::uint32_t interval_ptr = ArgGuestAddr(ctx, 2U);

  if (mem == nullptr || !mem->IsInitialized() || interval_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto interval_100ns = static_cast<std::int64_t>(mem->Read<std::uint64_t>(interval_ptr));
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnStatus(ctx, cur->DelayExecution(alertable, interval_100ns));
    return;
  }

  // Fallback for plain host threads (e.g., direct HLE unit tests).
  const std::optional<std::uint64_t> delay_ns = ReadNtTimeoutNs(*mem, interval_ptr);
  if (!delay_ns.has_value() || *delay_ns == 0ULL) {
    std::this_thread::yield();
  } else {
    std::this_thread::sleep_for(std::chrono::nanoseconds(*delay_ns));
  }
  ReturnStatus(ctx, x_status_success);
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
  if (dpc_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    GuestKeDpc dpc{};
    mem->CopyFromGuest(&dpc, dpc_ptr, sizeof(dpc));
    dpc_routine = dpc.deferred_routine.Value();
    dpc_context = dpc_ptr;
    dpc_arg1 = dpc.deferred_context.Value();
    dpc_arg2 = dpc.arg1.Value();
  }

  const bool was_armed = static_cast<XTimer*>(obj.Get())->SetTimer(due_time, period_ms, dpc_routine,
                                                                   dpc_context, dpc_arg1, dpc_arg2);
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
  if (dpc_ptr != 0U && mem != nullptr && mem->IsInitialized()) {
    GuestKeDpc dpc{};
    mem->CopyFromGuest(&dpc, dpc_ptr, sizeof(dpc));
    dpc_routine = dpc.deferred_routine.Value();
    dpc_context = dpc_ptr;
    dpc_arg1 = dpc.deferred_context.Value();
    dpc_arg2 = dpc.arg1.Value();
  }

  const bool was_armed = static_cast<XTimer*>(obj.Get())->SetTimer(due_time, 0U, dpc_routine,
                                                                   dpc_context, dpc_arg1, dpc_arg2);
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
  const bool was_armed = timer->SetTimer(due_time, period_ms, routine, routine_arg, 0U, 0U);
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

  if (mem == nullptr || !mem->IsInitialized() || apc_ptr == 0U) {
    ReturnBool(ctx, false);
    return;
  }

  GuestKeApc apc{};
  mem->CopyFromGuest(&apc, apc_ptr, sizeof(apc));
  if (apc.enqueued != 0U) {
    ReturnBool(ctx, false);
    return;
  }

  ObjectRef<XThread> target = ResolveGuestThreadPtr(ks, apc.thread_ptr.Value());
  if (!target) {
    ReturnBool(ctx, false);
    return;
  }

  apc.enqueued = 1U;
  apc.system_arg1 = arg1;
  apc.system_arg2 = arg2;
  mem->CopyToGuest(apc_ptr, &apc, sizeof(apc));

  const std::uint32_t routine =
      (apc.normal_routine.Value() != 0U) ? apc.normal_routine.Value() : apc.kernel_routine.Value();
  target->EnqueueApc(routine, apc.normal_context.Value(), arg1, arg2, apc.kernel_routine.Value());
  ReturnBool(ctx, true);
}

void KeRemoveQueueApc(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t apc_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || apc_ptr == 0U) {
    ReturnBool(ctx, false);
    return;
  }
  const auto enqueued = mem->Read<std::uint8_t>(apc_ptr + offsetof(GuestKeApc, enqueued));
  if (enqueued == 0U) {
    ReturnBool(ctx, false);
    return;
  }
  mem->Write<std::uint8_t>(apc_ptr + offsetof(GuestKeApc, enqueued), 0U);
  ReturnBool(ctx, true);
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
  thread->EnqueueApc(apc_routine, arg1, arg2, arg3);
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

  if (mem == nullptr || !mem->IsInitialized() || dpc_ptr == 0U) {
    ReturnBool(ctx, false);
    return;
  }

  GuestKeDpc dpc{};
  mem->CopyFromGuest(&dpc, dpc_ptr, sizeof(dpc));
  const std::uint32_t routine = dpc.deferred_routine.Value();
  if (routine == 0U) {
    ReturnBool(ctx, false);
    return;
  }

  dpc.arg1 = arg1;
  dpc.arg2 = arg2;
  mem->CopyToGuest(dpc_ptr, &dpc, sizeof(dpc));

  ks.QueueDpc(routine, dpc_ptr, dpc.deferred_context.Value(), arg1, arg2);
  ReturnBool(ctx, true);
}

// ============================================================================
// Critical Regions, Critical Sections, Spinlocks, IRQL, RW Locks, L2 & Cache
// ============================================================================

void KeEnterCriticalRegion(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  ++state->thread_critical_region_depth[XObject::CurrentWaiterThreadId()];
  ReturnU32(ctx, 0U);
}

void KeLeaveCriticalRegion(KernelState& ks, cpu::ppc::PPCContext& ctx) {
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

  GuestRtlCriticalSection guest_cs{};
  guest_cs.header.type = k_dispatcher_sync_event;
  guest_cs.header.size = 4U;
  guest_cs.header.signal_state = 0;
  guest_cs.lock_count = -1;
  guest_cs.recursion_count = 0;
  guest_cs.owning_thread = 0U;
  mem->CopyToGuest(cs_ptr, &guest_cs, sizeof(guest_cs));

  const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
  std::scoped_lock lock(host_cs->mutex);
  host_cs->owner_thread_id = 0U;
  host_cs->recursion_count = 0;
  host_cs->waiter_count = 0;
  ReturnStatus(ctx, x_status_success);
}

void RtlInitializeCriticalSectionAndSpinCount(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  RtlInitializeCriticalSection(ks, ctx);
}

void RtlEnterCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t cs_ptr = ArgGuestAddr(ctx, 0U);
  if (cs_ptr == 0U) {
    ReturnStatus(ctx, x_status_invalid_parameter);
    return;
  }

  const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
  const std::uint32_t caller_id = XObject::CurrentWaiterThreadId();

  std::unique_lock lock(host_cs->mutex);
  if (host_cs->owner_thread_id == caller_id) {
    ++host_cs->recursion_count;
    SyncGuestCriticalSectionFields(ks.memory(), cs_ptr, *host_cs);
    ReturnStatus(ctx, x_status_success);
    return;
  }

  if (host_cs->owner_thread_id != 0U) {
    ++host_cs->waiter_count;
    SyncGuestCriticalSectionFields(ks.memory(), cs_ptr, *host_cs);
    host_cs->cv.wait(lock, [&]() { return host_cs->owner_thread_id == 0U || ks.IsShuttingDown(); });
    --host_cs->waiter_count;
    if (ks.IsShuttingDown()) {
      ReturnStatus(ctx, x_status_cancelled);
      return;
    }
  }

  host_cs->owner_thread_id = caller_id;
  host_cs->recursion_count = 1;
  SyncGuestCriticalSectionFields(ks.memory(), cs_ptr, *host_cs);
  ReturnStatus(ctx, x_status_success);
}

void RtlTryEnterCriticalSection(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t cs_ptr = ArgGuestAddr(ctx, 0U);
  if (cs_ptr == 0U) {
    ReturnBool(ctx, false);
    return;
  }

  const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
  const std::uint32_t caller_id = XObject::CurrentWaiterThreadId();

  std::scoped_lock lock(host_cs->mutex);
  if (host_cs->owner_thread_id == 0U) {
    host_cs->owner_thread_id = caller_id;
    host_cs->recursion_count = 1;
    SyncGuestCriticalSectionFields(ks.memory(), cs_ptr, *host_cs);
    ReturnBool(ctx, true);
    return;
  }
  if (host_cs->owner_thread_id == caller_id) {
    ++host_cs->recursion_count;
    SyncGuestCriticalSectionFields(ks.memory(), cs_ptr, *host_cs);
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

  const auto host_cs = GetOrCreateCriticalSection(ks, cs_ptr);
  const std::uint32_t caller_id = XObject::CurrentWaiterThreadId();

  bool notify = false;
  {
    std::scoped_lock lock(host_cs->mutex);
    if (host_cs->owner_thread_id == caller_id && host_cs->recursion_count > 0) {
      --host_cs->recursion_count;
      if (host_cs->recursion_count == 0) {
        host_cs->owner_thread_id = 0U;
        notify = true;
      }
      SyncGuestCriticalSectionFields(ks.memory(), cs_ptr, *host_cs);
    }
  }
  if (notify) {
    host_cs->cv.notify_one();
  }
  ReturnStatus(ctx, x_status_success);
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
  SetCurrentIrql(ks, ctx, ArgU32(ctx, 0U));
  ReturnU32(ctx, 0U);
}

void ExInitializeReadWriteLock(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  if (lock_ptr != 0U) {
    (void)GetOrCreateRwLock(ks, lock_ptr);
    if (memory::Memory* mem = ks.memory(); mem != nullptr && mem->IsInitialized()) {
      mem->ZeroGuest(lock_ptr, 16U);
    }
  }
  ReturnU32(ctx, 0U);
}

void ExAcquireReadWriteLockExclusive(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  if (lock_ptr != 0U) {
    GetOrCreateRwLock(ks, lock_ptr)->lock();
    if (memory::Memory* mem = ks.memory(); mem != nullptr && mem->IsInitialized()) {
      mem->Write<std::uint32_t>(lock_ptr, 0x80000001U);
    }
  }
  ReturnU32(ctx, 0U);
}

void ExAcquireReadWriteLockShared(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  if (lock_ptr != 0U) {
    GetOrCreateRwLock(ks, lock_ptr)->lock_shared();
  }
  ReturnU32(ctx, 0U);
}

void ExReleaseReadWriteLock(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t lock_ptr = ArgGuestAddr(ctx, 0U);
  if (lock_ptr != 0U) {
    bool is_exclusive = false;
    if (memory::Memory* mem = ks.memory(); mem != nullptr && mem->IsInitialized()) {
      is_exclusive = (mem->Read<std::uint32_t>(lock_ptr) & 0x80000000U) != 0U;
      if (is_exclusive) {
        mem->Write<std::uint32_t>(lock_ptr, 0U);
      }
    }
    const auto rw = GetOrCreateRwLock(ks, lock_ptr);
    if (is_exclusive) {
      rw->unlock();
    } else {
      rw->unlock_shared();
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
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnU32(ctx, cur->GetTlsValue(slot));
    return;
  }
  memory::Memory* mem = ks.memory();
  if (ctx.r[13] != 0ULL && slot < max_tls_slots && mem != nullptr && mem->IsInitialized()) {
    const auto kpcr_va = static_cast<std::uint32_t>(ctx.r[13]);
    const auto tls_ptr = mem->Read<std::uint32_t>(kpcr_va);
    if (tls_ptr != 0U) {
      ReturnU32(ctx, mem->Read<std::uint32_t>(tls_ptr + (slot * 4U)));
      return;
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
  if (slot >= max_tls_slots) {
    ReturnBool(ctx, false);
    return;
  }
  if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
    ReturnBool(ctx, cur->SetTlsValue(slot, value));
    return;
  }
  memory::Memory* mem = ks.memory();
  if (ctx.r[13] != 0ULL && mem != nullptr && mem->IsInitialized()) {
    const auto kpcr_va = static_cast<std::uint32_t>(ctx.r[13]);
    const auto tls_ptr = mem->Read<std::uint32_t>(kpcr_va);
    if (tls_ptr != 0U) {
      mem->Write<std::uint32_t>(tls_ptr + (slot * 4U), value);
      ReturnBool(ctx, true);
      return;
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
  if (memory::Memory* mem = ks.memory();
      mem != nullptr && mem->IsInitialized() && thread_ptr != 0U) {
    // Store stack base/limit into KTHREAD fields (+0x5C / +0x60) when valid.
    mem->Write<std::uint32_t>(thread_ptr + 0x5CU, stack_base);
    mem->Write<std::uint32_t>(thread_ptr + 0x60U, stack_limit);
  }
  ReturnBool(ctx, true);
}

void InterlockedFlushSList(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t header_ptr = ArgGuestAddr(ctx, 0U);
  if (mem == nullptr || !mem->IsInitialized() || header_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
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
  if (mem == nullptr || !mem->IsInitialized() || header_ptr == 0U) {
    ReturnU32(ctx, 0U);
    return;
  }
  const auto state = GetXboxkrnlState(ks);
  std::scoped_lock lock(state->sync_mutex);
  const auto head = mem->Read<std::uint32_t>(header_ptr + 0U);
  if (head == 0U) {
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
