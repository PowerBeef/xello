// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/endian.h"
#include "xello/cpu/ppc/ppc_context.h"
#include "xello/kernel/xobject.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace xello::cpu::a64 {
struct ActiveGuestThreadState;
}  // namespace xello::cpu::a64

namespace xello::kernel {

class XexModule;

// ============================================================================
// Xbox 360 Hardware Threading Constants & Creation Flags
// ============================================================================

inline constexpr std::uint32_t max_hardware_threads = 6U;
inline constexpr std::uint32_t all_hardware_threads_mask = 0x3FU;
inline constexpr std::uint32_t default_thread_stack_size = 64U * 1024U;
inline constexpr std::uint32_t min_thread_stack_size = 16U * 1024U;
inline constexpr std::uint32_t max_thread_stack_size = 16U * 1024U * 1024U;
inline constexpr std::uint32_t max_tls_slots = 1024U;
inline constexpr std::uint32_t max_tls_modules = 64U;
inline constexpr std::uint32_t invalid_tls_slot = 0xFFFFFFFFU;

inline constexpr std::uint32_t x_create_suspended = 0x00000001U;
inline constexpr std::uint32_t x_thread_flag_system = 0x00000002U;
inline constexpr std::uint32_t x_thread_flag_tls_alloc = 0x00000008U;

// ============================================================================
// Guest-Visible Big-Endian NT Structures (KPCR & KTHREAD)
// ============================================================================

// Xbox 360 Kernel Processor Control Region (4 KiB), pointed to by PPC register r13.
struct GuestKpcr {
  base::be<std::uint32_t> tls_ptr;  // +0x000: static `.tls` base (slots 1..N at tls_ptr - 4*slot)
  std::uint8_t pad_004[0x2C];       // +0x004
  base::be<std::uint32_t> pcr_ptr;  // +0x030: self pointer to GuestKpcr
  std::uint8_t pad_034[0x3C];       // +0x034
  base::be<std::uint32_t> stack_base_ptr;  // +0x070: high end (top) of guest stack
  base::be<std::uint32_t> stack_end_ptr;   // +0x074: low end (limit) of guest stack
  std::uint8_t pad_078[0x88];              // +0x078
  base::be<std::uint32_t> current_thread;  // +0x100: pointer to GuestKthread
  std::uint8_t pad_104[0x07];              // +0x104..0x10A
  std::uint8_t current_irql;               // +0x10B: 0=PASSIVE, 2=DISPATCH (authentic 1-byte UCHAR)
  std::uint8_t current_cpu;                // +0x10C: hardware thread index (0..5)
  std::uint8_t pad_10d[0x43];              // +0x10D..0x14F
  base::be<std::uint32_t> dpc_active;      // +0x150: non-zero while executing a DPC
  std::uint8_t pad_154[0xEAC];             // +0x154..0xFFF
};

static_assert(sizeof(GuestKpcr) == 0x1000U);
static_assert(std::is_standard_layout_v<GuestKpcr>);
static_assert(std::is_trivially_copyable_v<GuestKpcr>);
static_assert(offsetof(GuestKpcr, tls_ptr) == 0x000U);
static_assert(offsetof(GuestKpcr, pcr_ptr) == 0x030U);
static_assert(offsetof(GuestKpcr, stack_base_ptr) == 0x070U);
static_assert(offsetof(GuestKpcr, stack_end_ptr) == 0x074U);
static_assert(offsetof(GuestKpcr, current_thread) == 0x100U);
static_assert(offsetof(GuestKpcr, current_irql) == 0x10BU);
static_assert(sizeof(GuestKpcr::current_irql) == 1U);
static_assert(offsetof(GuestKpcr, current_cpu) == 0x10CU);
static_assert(offsetof(GuestKpcr, dpc_active) == 0x150U);

// Xbox 360 Kernel Thread Control Block (X_KTHREAD), pointed to by KPCR+0x100.
//
// Field offsets follow the retail Xbox 360 X_KTHREAD layout that XDK titles inline:
//   GetCurrentThreadId(): lwz r11, 0x100(r13); lwz r3, 0x14C(r11)
//   GetLastError():       lwz r11, 0x100(r13); lwz r3, 0x160(r11)
//   KeSetCurrentStackPointers writes stack_base/stack_limit at +0x5C/+0x60.
struct GuestKthread {
  std::uint8_t type;                       // +0x000: 6 = ThreadObject
  std::uint8_t pad_001[3];                 // +0x001
  base::be<std::int32_t> signal_state;     // +0x004: 0=running, 1=terminated
  std::uint8_t pad_008[0x54];              // +0x008
  base::be<std::uint32_t> stack_base;      // +0x05C: high end (top) of stack
  base::be<std::uint32_t> stack_limit;     // +0x060: low end (limit) of stack
  base::be<std::uint32_t> stack_kernel;    // +0x064: kernel stack pointer
  base::be<std::uint32_t> tls_address;     // +0x068: unified Xenon TLS base (== KPCR::tls_ptr)
  std::uint8_t thread_state;               // +0x06C
  std::uint8_t alerted[2];                 // +0x06D
  std::uint8_t alertable;                  // +0x06F
  base::be<std::uint32_t> fiber_ptr;       // +0x070
  base::be<std::int32_t> priority;         // +0x074
  std::uint8_t pad_078[0x08];              // +0x078
  base::be<std::uint64_t> create_time;     // +0x080: FILETIME creation timestamp
  base::be<std::uint64_t> exit_time;       // +0x088: FILETIME exit timestamp
  base::be<std::uint32_t> exit_status;     // +0x090
  std::uint8_t pad_094[0x08];              // +0x094
  std::uint8_t current_cpu;                // +0x09C: hardware thread index (0..5)
  std::uint8_t pad_09d[0x03];              // +0x09D
  base::be<std::uint32_t> affinity_mask;   // +0x0A0: 6-bit mask (0x01..0x3F)
  std::uint8_t pad_0a4[0xA4];              // +0x0A4
  base::be<std::uint32_t> suspend_count;   // +0x148
  base::be<std::uint32_t> thread_id;       // +0x14C: guest thread ID (GetCurrentThreadId)
  base::be<std::uint32_t> start_address;   // +0x150: guest entry point
  std::uint8_t pad_154[0x0C];              // +0x154
  base::be<std::uint32_t> last_error;      // +0x160: Win32/Xbox last error (GetLastError)
  std::uint8_t pad_164[0x08];              // +0x164
  base::be<std::uint32_t> creation_flags;  // +0x16C
  base::be<std::uint32_t> process_type;    // +0x170: 0=idle, 1=user, 2=system
  std::uint8_t pad_174[0x8C];              // +0x174..0x1FF
};

static_assert(sizeof(GuestKthread) == 0x200U);
static_assert(std::is_standard_layout_v<GuestKthread>);
static_assert(std::is_trivially_copyable_v<GuestKthread>);
static_assert(offsetof(GuestKthread, signal_state) == 0x004U);
static_assert(offsetof(GuestKthread, stack_base) == 0x05CU);
static_assert(offsetof(GuestKthread, stack_limit) == 0x060U);
static_assert(offsetof(GuestKthread, stack_kernel) == 0x064U);
static_assert(offsetof(GuestKthread, tls_address) == 0x068U);
static_assert(offsetof(GuestKthread, fiber_ptr) == 0x070U);
static_assert(offsetof(GuestKthread, priority) == 0x074U);
static_assert(offsetof(GuestKthread, create_time) == 0x080U);
static_assert(offsetof(GuestKthread, current_cpu) == 0x09CU);
static_assert(offsetof(GuestKthread, affinity_mask) == 0x0A0U);
static_assert(offsetof(GuestKthread, suspend_count) == 0x148U);
static_assert(offsetof(GuestKthread, thread_id) == 0x14CU);
static_assert(offsetof(GuestKthread, start_address) == 0x150U);
static_assert(offsetof(GuestKthread, last_error) == 0x160U);
static_assert(offsetof(GuestKthread, creation_flags) == 0x16CU);
static_assert(offsetof(GuestKthread, process_type) == 0x170U);

// ============================================================================
// Guest TLS Slot Bitmap Allocator
// ============================================================================

class TlsAllocator {
 public:
  TlsAllocator() = default;

  [[nodiscard]] std::uint32_t AllocateSlot();
  bool FreeSlot(std::uint32_t slot);
  [[nodiscard]] bool IsSlotAllocated(std::uint32_t slot) const noexcept;
  [[nodiscard]] std::size_t AllocatedCount() const noexcept;
  void Reset() noexcept;

 private:
  mutable std::mutex mutex_;
  std::array<std::uint64_t, max_tls_slots / 64U> bitmap_{};
  std::size_t allocated_count_ = 0U;
};

// ============================================================================
// Fibers, APC & DPC Data Structures
// ============================================================================

// Saved architectural state for cooperative Xbox 360 guest fibers.
struct FiberState {
  std::uint32_t fiber_data_guest_ptr = 0U;
  std::uint32_t stack_base = 0U;
  std::uint32_t stack_limit = 0U;
  std::uint64_t r[cpu::ppc::num_gprs]{};
  std::uint64_t lr = 0U;
  std::uint64_t ctr = 0U;
  std::uint32_t cr_fields[cpu::ppc::num_cr_fields]{};
  std::uint32_t fpscr = 0U;
  std::uint32_t vscr = 0U;
  double f[cpu::ppc::num_fprs]{};
  cpu::ppc::Vec128 v[cpu::ppc::num_vrs]{};
};

// Asynchronous Procedure Call delivered to an XThread (kernel mode at PASSIVE_LEVEL outside
// critical regions; user mode strictly during alertable waits at PASSIVE_LEVEL).
struct ApcEntry {
  std::uint32_t routine = 0U;
  std::uint32_t arg1 = 0U;
  std::uint32_t arg2 = 0U;
  std::uint32_t arg3 = 0U;
  std::uint32_t kernel_routine = 0U;
  std::uint32_t guest_apc_ptr = 0U;
  std::uint8_t apc_mode = 1U;  // 0 = KernelMode, 1 = UserMode
  std::function<void()> host_callback;
};

// Deferred Procedure Call dispatched sequentially on KernelState's DPC worker thread.
struct DpcEntry {
  std::uint32_t routine = 0U;
  std::uint32_t context = 0U;
  std::uint32_t arg1 = 0U;
  std::uint32_t arg2 = 0U;
  std::uint32_t arg3 = 0U;
  std::uint32_t guest_dpc_ptr = 0U;
  // 0..5 temporarily sets KPCR/KTHREAD current_cpu during DPC execution; >= 6 keeps worker default.
  std::uint32_t target_cpu = 0xFFFFFFFFU;
  std::function<void()> host_callback;
};

struct XThreadCreateParams {
  std::uint32_t stack_size = default_thread_stack_size;
  std::uint32_t creation_flags = 0U;
  std::uint32_t start_address = 0U;
  std::uint32_t start_param = 0U;
  // 0..5 pins to a specific Xbox 360 hardware thread; >= 6 auto-assigns round-robin across 0..5.
  std::uint32_t hardware_thread = 0xFFFFFFFFU;
  std::string name;
};

// ============================================================================
// XThread: 1:1 Host POSIX Guest Thread with r13 KPCR/KTHREAD/TLS, APC & Fibers
// ============================================================================

class XThread : public XObject {
 public:
  static constexpr ObjectType object_type = ObjectType::kThread;

  XThread(KernelState* kernel_state, XThreadCreateParams params);
  ~XThread() override;

  // Allocates guest KPCR/KTHREAD/TLS/stack, binds r13 & r1, initializes PPCContext, and spawns
  // the 1:1 host POSIX thread scheduled via base::ThreadRole::kGuestCpu
  // (QOS_CLASS_USER_INTERACTIVE).
  [[nodiscard]] bool Create(bool register_in_kernel = true);

  // Decrements suspend count and wakes thread when count reaches 0.
  [[nodiscard]] std::uint32_t Resume(std::uint32_t* out_prev_suspend_count = nullptr);

  // Increments suspend count; thread pauses cleanly at next safepoint or before start.
  [[nodiscard]] std::uint32_t Suspend(std::uint32_t* out_prev_suspend_count = nullptr);

  // Blocks the calling thread until `suspend_count_ == 0` or termination/shutdown is requested.
  void WaitIfSuspended();

  // Lock-free suspend count query for zero-overhead HLE safepoint checks.
  [[nodiscard]] std::uint32_t suspend_count() const noexcept {
    return suspend_count_atomic_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsSuspendedFast() const noexcept {
    return suspend_count_atomic_.load(std::memory_order_acquire) != 0U;
  }

  // Requests termination with `exit_code`, wakes any suspend or object wait, and marks signaled.
  void Terminate(std::uint32_t exit_code);

  // Joins the underlying host thread (safe no-op if already joined or called from self).
  void Join();

  // Sets 6-bit Xbox 360 hardware thread affinity mask (bits 0..5); returns previous affinity mask.
  std::uint32_t SetAffinity(std::uint32_t affinity_mask);

  // Sets NT thread priority and updates guest KTHREAD.
  std::int32_t SetPriority(std::int32_t new_priority);

  // Sleeps for NT `interval_100ns` (<0 relative, >0 absolute FILETIME, 0 yield).
  // When `alertable` is true and `wait_mode != 0` (UserMode), wakes immediately on UserMode APC
  // delivery (x_status_user_apc) or Alert() (x_status_alerted).
  [[nodiscard]] std::uint32_t DelayExecution(bool alertable, std::int64_t interval_100ns,
                                             std::uint8_t wait_mode = 1U);

  // Yields execution cleanly, applying adaptive sub-millisecond backoff during sustained
  // zero-delay spin-wait streaks (`Sleep(0)` / `NtYieldExecution`) so high-core Apple Silicon
  // hosts do not saturate HLE dispatch or starve peer guest/GPU threads.
  void YieldExecution() noexcept;

  // Marks this thread as detached (no guest handle retained) so its guest stack, TLS, KPCR, and
  // KTHREAD are reaped automatically upon thread exit (`[S6-KRN-05]`).
  void MarkDetached();

  // Executes a guest PPC64 callback on this thread's PPCContext, preserving caller state and
  // unconditionally calling PPCFPSCR::InitHost() on host-to-guest re-entry!
  std::uint64_t ExecuteGuestCallback(std::uint32_t guest_routine, std::uint64_t arg1 = 0ULL,
                                     std::uint64_t arg2 = 0ULL, std::uint64_t arg3 = 0ULL,
                                     std::uint64_t arg4 = 0ULL, std::uint64_t arg5 = 0ULL);

  // Guest TLS value accessors backed directly by unified Xenon negative-offset slots at
  // `tls_static_addr_ - 4 * slot` (for 1-based slots `1 .. tls_slot_count_`).
  [[nodiscard]] std::uint32_t GetTlsValue(std::uint32_t slot) const;
  bool SetTlsValue(std::uint32_t slot, std::uint32_t value);

  // Returns the guest virtual address of unified 1-based TLS slot `slot`
  // (`tls_static_addr_ - 4 * slot`), or 0 if out of range / unallocated.
  [[nodiscard]] std::uint32_t TlsSlotGuestAddr(std::uint32_t slot) const noexcept {
    if (slot == 0U || slot > tls_slot_count_ || tls_static_addr_ == 0U) {
      return 0U;
    }
    const std::uint32_t byte_off = slot * static_cast<std::uint32_t>(sizeof(std::uint32_t));
    if (tls_static_addr_ < byte_off) {
      return 0U;
    }
    return tls_static_addr_ - byte_off;
  }

  // Populates unified negative TLS slot `tls_static_addr_ - 4 * module_tls_index` (for DLL
  // `module_tls_index >= 1`) with a per-thread static `.tls` copy, or initializes `default.xex`'s
  // static `.tls` block at `[tls_static_addr_, +tls_static_size_)` when `module_tls_index == 0`.
  void EnsureModuleTlsSlot(std::uint16_t module_tls_index, const XexModule& module);

  // Binds or notifies the host-thread `ActiveGuestThreadState` for cooperative JIT termination.
  cpu::a64::ActiveGuestThreadState* SwapActiveGuestState(cpu::a64::ActiveGuestThreadState* state);
  void BindActiveGuestState(cpu::a64::ActiveGuestThreadState* state);
  void NotifyCooperativeTermination();

  // Guest fiber save/restore/switch.
  void ConvertToFiber(std::uint32_t fiber_data_guest_ptr);
  void SaveFiberState(FiberState* out_state) const noexcept;
  void RestoreFiberState(const FiberState& state);
  void SwitchToFiber(const FiberState& target, FiberState* out_previous = nullptr);

  // Per-thread Xbox 360 kernel UserMode execution frame (used by `KeEnterUserMode` /
  // `KeLeaveUserMode` and UserMode `sc` trap dispatch for XNA `Netcfusermode.dll`).
  struct UserModeFrame {
    std::uint32_t trap_handler_va = 0U;
    std::uint32_t kernel_sp = 0U;
    std::uint32_t kernel_kpcr = 0U;
    std::uint32_t trap_frame_va = 0U;
    std::uint32_t leave_status = 0U;
    std::uint32_t redirect_pc = 0U;
    std::uint32_t current_user_pc = 0U;
    bool in_trap_handler = false;
    bool leave_requested = false;
    bool redirect_requested = false;
  };

  [[nodiscard]] std::vector<UserModeFrame>& user_mode_frames() noexcept {
    return user_mode_frames_;
  }
  [[nodiscard]] UserModeFrame* ActiveUserModeFrame() noexcept {
    return user_mode_frames_.empty() ? nullptr : &user_mode_frames_.back();
  }
  [[nodiscard]] std::uint32_t GetOrAllocateUserModeTrapFrame();

  // APC queue & alert management.
  void EnqueueApc(std::uint32_t routine, std::uint32_t arg1 = 0U, std::uint32_t arg2 = 0U,
                  std::uint32_t arg3 = 0U, std::uint32_t kernel_routine = 0U,
                  std::uint32_t guest_apc_ptr = 0U, std::uint8_t apc_mode = 1U);
  void EnqueueHostApc(std::function<void()> callback, std::uint8_t apc_mode = 1U);
  bool RemoveQueuedApc(std::uint32_t guest_apc_ptr);
  std::size_t DeliverPendingApcs(bool include_user_apcs = true);
  void Alert();
  [[nodiscard]] bool TestAlert();

  // Critical & guarded region APC disable depths + KPCR IRQL gating (`[KRN-NEW-04]`):
  //   - Special Kernel APCs (`apc_mode == 0 && routine == 0`) require IRQL == 0 &&
  //     `special_apc_disable_ == 0` (NOT blocked by `KeEnterCriticalRegion`!).
  //   - Normal Kernel APCs (`apc_mode == 0 && routine != 0`) additionally require
  //     `kernel_apc_disable_ == 0`.
  //   - User APCs (`apc_mode != 0`) additionally require an alertable wait.
  void EnterCriticalRegion() noexcept {
    kernel_apc_disable_.fetch_add(1, std::memory_order_acq_rel);
  }
  void LeaveCriticalRegion() noexcept {
    std::int32_t cur = kernel_apc_disable_.load(std::memory_order_acquire);
    while (cur > 0 && !kernel_apc_disable_.compare_exchange_weak(
                          cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
    }
  }
  void EnterGuardedRegion() noexcept {
    special_apc_disable_.fetch_add(1, std::memory_order_acq_rel);
  }
  void LeaveGuardedRegion() {
    std::int32_t cur = special_apc_disable_.load(std::memory_order_acquire);
    while (cur > 0 && !special_apc_disable_.compare_exchange_weak(
                          cur, cur - 1, std::memory_order_acq_rel, std::memory_order_acquire)) {
    }
    if (cur == 1 && GetCurrentThread() == this && HasPendingApcsFast() &&
        !AreSpecialKernelApcsDisabled()) {
      (void)DeliverPendingApcs(/*include_user_apcs=*/false);
    }
  }
  [[nodiscard]] std::uint8_t CurrentIrql() const noexcept;
  [[nodiscard]] bool AreSpecialKernelApcsDisabled() const noexcept {
    return special_apc_disable_.load(std::memory_order_acquire) > 0 || CurrentIrql() != 0U;
  }
  [[nodiscard]] bool AreNormalKernelApcsDisabled() const noexcept {
    return AreSpecialKernelApcsDisabled() ||
           kernel_apc_disable_.load(std::memory_order_acquire) > 0;
  }
  [[nodiscard]] bool AreApcsDisabled() const noexcept { return AreNormalKernelApcsDisabled(); }
  [[nodiscard]] std::int32_t kernel_apc_disable_count() const noexcept {
    return kernel_apc_disable_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::int32_t special_apc_disable_count() const noexcept {
    return special_apc_disable_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::int32_t apc_disable_count() const noexcept {
    return kernel_apc_disable_.load(std::memory_order_acquire) +
           special_apc_disable_.load(std::memory_order_acquire);
  }

  // Updates guest stack bounds (stack_base/stack_limit) in both host state and guest KPCR/KTHREAD.
  void SetStackPointers(std::uint32_t stack_base, std::uint32_t stack_limit) noexcept;

  // Thread-local current XThread lookup for fast HLE ordinal handlers.
  [[nodiscard]] static XThread* GetCurrentThread() noexcept;
  [[nodiscard]] static std::uint32_t GetCurrentThreadId() noexcept;

  // Releases guest RAM allocations (stack, KPCR, KTHREAD, TLS). Safe to call multiple times.
  void CleanupGuestResources();

  // Accessors.
  [[nodiscard]] std::uint32_t thread_id() const noexcept { return thread_id_; }
  [[nodiscard]] std::uint32_t processor_number() const noexcept {
    return processor_number_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t affinity_mask() const noexcept {
    return affinity_mask_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::int32_t priority() const noexcept {
    return priority_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint32_t last_error() const noexcept {
    return last_error_.load(std::memory_order_acquire);
  }
  void set_last_error(std::uint32_t error) noexcept;
  [[nodiscard]] std::int32_t wsa_last_error() const noexcept {
    return wsa_last_error_.load(std::memory_order_acquire);
  }
  void set_wsa_last_error(std::int32_t error) noexcept {
    wsa_last_error_.store(error, std::memory_order_release);
  }

  [[nodiscard]] std::uint32_t kpcr_guest_addr() const noexcept { return kpcr_guest_addr_; }
  [[nodiscard]] std::uint32_t kthread_guest_addr() const noexcept { return kthread_guest_addr_; }
  [[nodiscard]] std::uint32_t tls_directory_addr() const noexcept { return tls_directory_addr_; }
  [[nodiscard]] std::uint32_t tls_static_addr() const noexcept { return tls_static_addr_; }
  [[nodiscard]] std::uint32_t tls_static_size() const noexcept { return tls_static_size_; }
  [[nodiscard]] std::uint32_t tls_guest_addr() const noexcept { return tls_guest_addr_; }
  [[nodiscard]] std::uint32_t tls_slot_count() const noexcept { return tls_slot_count_; }
  [[nodiscard]] std::uint32_t stack_base() const noexcept { return stack_base_; }
  [[nodiscard]] std::uint32_t stack_limit() const noexcept { return stack_limit_; }
  [[nodiscard]] std::uint32_t start_address() const noexcept { return params_.start_address; }
  [[nodiscard]] std::uint32_t exit_code() const noexcept {
    return exit_code_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool is_running() const noexcept {
    return running_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool is_terminated() const noexcept {
    return terminated_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool IsTerminationRequested() const noexcept {
    return termination_requested_.load(std::memory_order_acquire);
  }

  [[nodiscard]] cpu::ppc::PPCContext* context() noexcept { return context_.get(); }
  [[nodiscard]] const cpu::ppc::PPCContext* context() const noexcept { return context_.get(); }

  // Invoked under WaitCoordinator::mutex() by XObject::WaitMultiple() and
  // XThread::DelayExecution().
  [[nodiscard]] bool HasPendingApcsLocked(bool include_user_apcs = true) const noexcept;
  [[nodiscard]] bool HasPendingUserApcsLocked() const noexcept;
  [[nodiscard]] bool HasDeliverableKernelApcsLocked() const noexcept;
  [[nodiscard]] bool HasDeliverableUserApcsLocked() const noexcept;
  [[nodiscard]] bool HasPendingApcsFast() const noexcept {
    return pending_apc_count_.load(std::memory_order_acquire) != 0U;
  }
  [[nodiscard]] bool IsAlertedFast() const noexcept {
    return alerted_atomic_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool ConsumeAlertedLocked() noexcept {
    const bool was = alerted_;
    alerted_ = false;
    alerted_atomic_.store(false, std::memory_order_release);
    return was;
  }

  // Targeted per-thread waiter slot linkage (guarded by wait_coordinator().mutex()) so
  // EnqueueApc / Alert / Terminate wake ONLY this thread instead of broadcasting to all threads.
  void AttachActiveWaiterLocked(WaiterNode* node) noexcept;
  void DetachActiveWaiterLocked(WaiterNode* node) noexcept;
  void WakeActiveWaitersLocked(WaitCoordinator& coord,
                               WaitCoordinator::WakeBatch* batch = nullptr) noexcept;

 protected:
  // Main thread execution hook. Subclasses (XHostThread) override this.
  virtual std::uint32_t Execute();

  [[nodiscard]] bool IsSignaledLocked(std::uint32_t waiter_thread_id, bool entered_wait,
                                      std::uint64_t wait_start_pulse_epoch) const noexcept override;
  [[nodiscard]] WaitAcquireResult TryAcquireLocked(
      std::uint32_t waiter_thread_id, bool entered_wait,
      std::uint64_t wait_start_pulse_epoch) noexcept override;
  void OnAllHandlesClosed() override;
  void OnPointerReferencesZero() override;

  XThreadCreateParams params_;
  std::unique_ptr<cpu::ppc::PPCContext> context_;

 private:
  bool AllocateGuestResources();
  void SyncGuestControlBlocks() noexcept;
  void ThreadMain();
  void TryReapExitedResources();

  std::uint32_t thread_id_ = 0U;
  std::atomic<std::uint32_t> processor_number_{0U};
  std::atomic<std::uint32_t> affinity_mask_{all_hardware_threads_mask};
  std::atomic<std::int32_t> priority_{0};
  std::atomic<std::uint32_t> last_error_{0U};
  std::atomic<std::int32_t> wsa_last_error_{0};
  std::atomic<std::uint32_t> exit_code_{0U};

  mutable std::mutex guest_resources_mutex_;
  std::uint32_t kpcr_guest_addr_ = 0U;
  std::atomic<std::uint32_t> kpcr_guest_addr_atomic_{0U};
  std::uint32_t kthread_guest_addr_ = 0U;
  std::uint32_t tls_alloc_base_ = 0U;
  std::uint32_t tls_directory_addr_ = 0U;
  std::uint32_t tls_static_addr_ = 0U;
  std::atomic<std::uint32_t> tls_static_addr_atomic_{0U};
  std::uint32_t tls_static_size_ = 0U;
  const XexModule* tls_static_initialized_module_ = nullptr;
  std::uint32_t tls_guest_addr_ = 0U;
  std::uint32_t tls_slot_count_ = max_tls_slots;
  std::vector<std::uint32_t> extra_tls_allocs_;
  std::uint32_t user_mode_trap_frame_va_ = 0U;
  std::vector<UserModeFrame> user_mode_frames_;
  std::uint32_t stack_limit_ = 0U;
  std::uint32_t stack_base_ = 0U;
  std::uint32_t stack_alloc_size_ = 0U;
  std::uint32_t fiber_data_ptr_ = 0U;
  std::uint64_t create_time_ = 0U;
  bool guest_resources_allocated_ = false;
  bool registered_in_kernel_ = false;

  std::thread host_thread_;
  mutable std::mutex lifecycle_mutex_;
  std::condition_variable suspend_cv_;
  std::condition_variable join_cv_;
  std::uint32_t suspend_count_ = 0U;
  std::atomic<std::uint32_t> suspend_count_atomic_{0U};
  bool created_ = false;
  bool join_in_progress_ = false;
  bool joined_ = false;

  std::mutex exit_mutex_;
  std::condition_variable exit_cv_;
  bool host_thread_exited_ = false;

  std::atomic<bool> running_{false};
  std::atomic<bool> terminated_{false};
  std::atomic<bool> termination_requested_{false};
  std::atomic<bool> reap_on_exit_{false};
  std::atomic<bool> thread_exited_for_reap_{false};
  std::atomic<bool> reaped_{false};
  mutable std::mutex active_guest_state_mutex_;
  cpu::a64::ActiveGuestThreadState* active_guest_state_ = nullptr;
  std::atomic<std::int32_t> kernel_apc_disable_{0};
  std::atomic<std::int32_t> special_apc_disable_{0};

  // Guarded by wait_coordinator().mutex().
  std::deque<ApcEntry> apc_queue_;
  bool alerted_ = false;
  WaiterNode* active_waiter_head_ = nullptr;

  // Lock-free mirrors of `apc_queue_.size()` and `alerted_` for the `DelayExecution(0)` fast path,
  // plus per-thread adaptive spin-yield tracking (only mutated on this thread's own host thread).
  std::atomic<std::uint32_t> pending_apc_count_{0U};
  std::atomic<bool> alerted_atomic_{false};
  std::uint64_t last_zero_yield_ns_ = 0ULL;
  std::uint32_t zero_yield_streak_ = 0U;
};

// ============================================================================
// XHostThread: Host C++23 Worker with Guest KPCR/Stack & Mandatory FPCR Init
// ============================================================================

class XHostThread final : public XThread {
 public:
  using HostEntryFn = std::function<std::uint32_t(XHostThread&)>;

  XHostThread(KernelState* kernel_state, std::string name, HostEntryFn host_fn,
              std::uint32_t stack_size = default_thread_stack_size,
              std::uint32_t creation_flags = 0U);
  ~XHostThread() override = default;

 protected:
  // Enforces ReXGlue/Xenia invariant: calls PPCFPSCR::InitHost() on entry and every guest re-entry!
  std::uint32_t Execute() override;

 private:
  HostEntryFn host_fn_;
};

// ============================================================================
// DpcDispatcher: Cleanly-Joinable DPC Worker with Guest KPCR/IRQL Context
// ============================================================================

class DpcDispatcher {
 public:
  DpcDispatcher() = default;
  ~DpcDispatcher();

  DpcDispatcher(const DpcDispatcher&) = delete;
  DpcDispatcher& operator=(const DpcDispatcher&) = delete;
  DpcDispatcher(DpcDispatcher&&) = delete;
  DpcDispatcher& operator=(DpcDispatcher&&) = delete;

  bool Start(KernelState* kernel_state);
  void Shutdown();

  [[nodiscard]] bool IsRunning() const noexcept;

  void QueueDpc(std::uint32_t routine, std::uint32_t context = 0U, std::uint32_t arg1 = 0U,
                std::uint32_t arg2 = 0U, std::uint32_t arg3 = 0U);
  void QueueDpcOnCpu(std::uint32_t target_cpu, std::uint32_t routine, std::uint32_t context = 0U,
                     std::uint32_t arg1 = 0U, std::uint32_t arg2 = 0U, std::uint32_t arg3 = 0U);
  void QueueHostDpc(std::function<void()> callback, std::uint32_t guest_dpc_ptr = 0U);

  [[nodiscard]] std::uint64_t dispatched_count() const noexcept {
    return dispatched_count_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::size_t PendingCount() const noexcept;

 private:
  void WorkerLoop(XHostThread& host_thread);

  KernelState* kernel_state_ = nullptr;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<DpcEntry> queue_;
  ObjectRef<XHostThread> worker_thread_;
  bool running_ = false;
  bool stop_requested_ = false;
  std::atomic<std::uint64_t> dispatched_count_{0U};
};

}  // namespace xello::kernel
