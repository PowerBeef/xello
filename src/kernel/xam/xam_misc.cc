// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xevent.h"
#include "xello/kernel/xex_headers.h"
#include "xello/kernel/xnotify_listener.h"
#include "xello/kernel/xthread.h"
#include "xello/kernel/xtimer.h"

#include "xam_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xello::kernel::xam {

namespace {

// Sentinel key registered in KernelState::object_table() via RegisterGuestObject so XamState
// is automatically torn down during KernelState::Shutdown() while VFS and Memory are still live.
constexpr std::uint32_t xam_state_anchor_key = 0xFFFFFFFCU;
constexpr std::uint32_t x_e_out_of_memory = 0x8007000EU;
constexpr std::uint32_t x_e_invalid_arg = 0x80070057U;
constexpr std::uint32_t x_e_not_impl = 0x80004001U;
constexpr std::uint32_t xparty_e_not_in_party = 0x807D0003U;
constexpr std::uint32_t x_app_id_xlivebase = 0x000000F9U;
constexpr std::uint32_t x_app_id_xmp = 0x000000FAU;
constexpr std::uint32_t x_app_id_xgi = 0x000000FBU;
constexpr std::uint32_t x_app_id_xam = 0x000000FEU;
constexpr std::uint32_t x_e_no_more_files = 0x80070012U;
constexpr std::uint32_t xam_msg_content_query_volume_device_type = 0x00020021U;
constexpr std::uint32_t xam_msg_enable_inactivity_processing = 0x00021012U;
constexpr std::uint32_t xmp_msg_override_bg_music = 0x00070002U;
constexpr std::uint32_t xmp_msg_restore_bg_music = 0x00070003U;
constexpr std::uint32_t xmp_msg_play_title_playlist = 0x00070004U;
constexpr std::uint32_t xmp_msg_stop = 0x00070005U;
constexpr std::uint32_t xmp_msg_pause = 0x00070006U;
constexpr std::uint32_t xmp_msg_next = 0x00070007U;
constexpr std::uint32_t xmp_msg_previous = 0x00070008U;
constexpr std::uint32_t xmp_msg_get_status = 0x00070009U;
constexpr std::uint32_t xmp_msg_get_volume = 0x0007000AU;
constexpr std::uint32_t xmp_msg_get_or_set_volume_b = 0x0007000BU;
constexpr std::uint32_t xmp_msg_set_volume_c = 0x0007000CU;
constexpr std::uint32_t xmp_msg_create_title_playlist = 0x0007000DU;
constexpr std::uint32_t xmp_msg_create_user_playlist = 0x0007000EU;
constexpr std::uint32_t xmp_msg_set_playback_mode = 0x00070011U;
constexpr std::uint32_t xmp_msg_delete_title_playlist = 0x00070013U;
constexpr std::uint32_t xmp_msg_get_info = 0x00070014U;
constexpr std::uint32_t xmp_msg_set_playback_controller = 0x0007001AU;
constexpr std::uint32_t xmp_msg_get_playback_controller = 0x0007001BU;
constexpr std::uint32_t xmp_msg_get_current_song = 0x0007001CU;
constexpr std::uint32_t xmp_msg_set_playback_behavior = 0x00070029U;
constexpr std::uint32_t xmp_msg_play_title_playlist_ex = 0x0007002BU;
constexpr std::uint32_t xmp_msg_create_title_playlist_ex = 0x0007002EU;
constexpr std::uint32_t xmp_msg_get_playlist_status = 0x00070038U;
constexpr std::uint32_t xmp_msg_capture_output = 0x0007003DU;
constexpr std::uint32_t xmp_msg_set_state_ex = 0x00070044U;
constexpr std::uint32_t xmp_msg_query_state_ex = 0x00070052U;
constexpr std::uint32_t xmp_state_idle = 0U;
constexpr std::uint32_t xmp_state_paused = 2U;
constexpr std::uint32_t xmp_controller_title = 0U;

constexpr std::uint32_t xgi_msg_user_set_context = 0x000B0006U;
constexpr std::uint32_t xgi_msg_user_set_property = 0x000B0007U;
constexpr std::uint32_t xgi_msg_user_write_achievements = 0x000B0008U;
constexpr std::uint32_t xgi_msg_session_create = 0x000B0010U;
constexpr std::uint32_t xgi_msg_session_delete = 0x000B0011U;
constexpr std::uint32_t xgi_msg_session_join = 0x000B0012U;
constexpr std::uint32_t xgi_msg_session_leave = 0x000B0013U;
constexpr std::uint32_t xgi_msg_session_start = 0x000B0014U;
constexpr std::uint32_t xgi_msg_session_end = 0x000B0015U;
constexpr std::uint32_t xgi_msg_session_arbitration_register = 0x000B0016U;
constexpr std::uint32_t xgi_msg_session_search = 0x000B0017U;
constexpr std::uint32_t xgi_msg_session_modify = 0x000B0018U;
constexpr std::uint32_t xgi_msg_session_migrate_host = 0x000B001AU;
constexpr std::uint32_t xgi_msg_session_flush_stats = 0x000B001BU;
constexpr std::uint32_t xgi_msg_session_write_stats = 0x000B001CU;
constexpr std::uint32_t xgi_msg_session_get_details = 0x000B001DU;
constexpr std::uint32_t xgi_msg_session_get_details_ex = 0x000B001EU;
constexpr std::uint32_t xgi_msg_user_set_context_ex = 0x000B0021U;
constexpr std::uint32_t xgi_msg_session_modify_skill = 0x000B0025U;
constexpr std::uint32_t xgi_msg_session_query_ext = 0x000B0026U;
constexpr std::size_t xgi_max_property_bytes = 4096U;
constexpr std::uint32_t xgi_max_achievement_batch = 256U;
constexpr std::size_t max_xam_task_workers = 4U;
constexpr std::uint32_t xam_task_worker_stack_size = 128U * 1024U;

// Bounded PASSIVE_LEVEL worker pool backing XamTaskSchedule and non-XThread CompleteOverlapped
// fallbacks so blocking XAM tasks never run at DISPATCH_LEVEL or starve DpcDispatcher.
class XamTaskWorkerPool {
 public:
  struct TaskItem {
    std::uint32_t callback = 0U;
    std::uint32_t arg1 = 0U;
    std::uint32_t arg2 = 0U;
    std::uint32_t arg3 = 0U;
    std::uint32_t arg4 = 0U;
    ObjectRef<detail::XamTaskObject> task_obj;
  };

  explicit XamTaskWorkerPool(KernelState* kernel_state) noexcept : kernel_state_(kernel_state) {}

  ~XamTaskWorkerPool() { Shutdown(); }

  XamTaskWorkerPool(const XamTaskWorkerPool&) = delete;
  XamTaskWorkerPool& operator=(const XamTaskWorkerPool&) = delete;

  bool Enqueue(TaskItem item) {
    if (kernel_state_ == nullptr || item.callback == 0U || kernel_state_->IsShuttingDown() ||
        kernel_state_->IsTitleTerminationRequested()) {
      return false;
    }

    {
      std::scoped_lock lock(mutex_);
      if (stop_requested_) {
        return false;
      }
      queue_.push_back(std::move(item));
      if (idle_workers_ == 0U && workers_.size() < max_xam_task_workers) {
        const std::string worker_name = "xello-xam-worker-" + std::to_string(workers_.size());
        auto worker = MakeObject<XHostThread>(
            kernel_state_, worker_name,
            [this](XHostThread& self) -> std::uint32_t {
              WorkerLoop(self);
              return 0U;
            },
            xam_task_worker_stack_size, 0U);
        if (worker->Create(/*register_in_kernel=*/false)) {
          workers_.push_back(std::move(worker));
        } else if (workers_.empty()) {
          queue_.pop_back();
          return false;
        }
      }
    }
    cv_.notify_one();
    return true;
  }

  void Shutdown() {
    std::deque<TaskItem> dropped;
    std::vector<ObjectRef<detail::XamTaskObject>> running;
    std::vector<ObjectRef<XHostThread>> to_join;
    {
      std::scoped_lock lock(mutex_);
      stop_requested_ = true;
      dropped.swap(queue_);
      running.swap(active_tasks_);
      to_join.swap(workers_);
    }

    for (const TaskItem& item : dropped) {
      if (item.task_obj) {
        item.task_obj->RequestCancel();
      }
    }
    for (const ObjectRef<detail::XamTaskObject>& task : running) {
      if (task) {
        task->RequestCancel();
      }
    }

    cv_.notify_all();
    if (kernel_state_ != nullptr) {
      kernel_state_->wait_coordinator().NotifyAll();
    }

    for (const ObjectRef<XHostThread>& worker : to_join) {
      if (worker) {
        worker->Terminate(0U);
      }
    }
    for (const ObjectRef<XHostThread>& worker : to_join) {
      if (worker) {
        worker->Join();
        worker->CleanupGuestResources();
      }
    }
    dropped.clear();
    running.clear();
    to_join.clear();
  }

 private:
  void WorkerLoop(XHostThread& host_thread) {
    while (true) {
      TaskItem item{};
      {
        std::unique_lock lock(mutex_);
        ++idle_workers_;
        cv_.wait(lock, [this]() { return stop_requested_ || !queue_.empty(); });
        --idle_workers_;
        if (stop_requested_) {
          return;
        }
        item = std::move(queue_.front());
        queue_.pop_front();
        if (item.task_obj) {
          active_tasks_.push_back(item.task_obj);
        }
      }

      const bool should_run = kernel_state_ != nullptr && !kernel_state_->IsShuttingDown() &&
                              !kernel_state_->IsTitleTerminationRequested() &&
                              (!item.task_obj || !item.task_obj->IsCancelled());
      if (should_run) {
        // Explicitly execute at PASSIVE_LEVEL (dpc_active = 0, current_irql = 0).
        if (host_thread.kpcr_guest_addr() != 0U && kernel_state_->memory() != nullptr &&
            kernel_state_->memory()->IsInitialized()) {
          auto* kpcr = reinterpret_cast<GuestKpcr*>(
              kernel_state_->memory()->TranslateVirtual(host_thread.kpcr_guest_addr()));
          kpcr->dpc_active = 0U;
          kpcr->current_irql = 0U;
        }
        (void)host_thread.ExecuteGuestCallback(item.callback, item.arg1, item.arg2, item.arg3,
                                               item.arg4);
      }

      if (item.task_obj) {
        std::scoped_lock lock(mutex_);
        std::erase_if(active_tasks_, [&item](const ObjectRef<detail::XamTaskObject>& active) {
          return active.Get() == item.task_obj.Get();
        });
      }
    }
  }

  KernelState* kernel_state_ = nullptr;
  std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<TaskItem> queue_;
  std::vector<ObjectRef<detail::XamTaskObject>> active_tasks_;
  std::vector<ObjectRef<XHostThread>> workers_;
  std::size_t idle_workers_ = 0U;
  bool stop_requested_ = false;
};

std::mutex& XamRegistryMutex() noexcept {
  static std::mutex m;
  return m;
}

std::unordered_map<const KernelState*, std::shared_ptr<XamState>>& XamRegistry() noexcept {
  static std::unordered_map<const KernelState*, std::shared_ptr<XamState>> map;
  return map;
}

std::unordered_map<const XamState*, std::shared_ptr<XamTaskWorkerPool>>&
XamTaskPoolRegistry() noexcept {
  static std::unordered_map<const XamState*, std::shared_ptr<XamTaskWorkerPool>> map;
  return map;
}

std::shared_ptr<XamTaskWorkerPool> GetOrCreateXamTaskPool(KernelState& ks) {
  XamState& xam = GetXamState(ks);
  std::scoped_lock lock(XamRegistryMutex());
  const auto reg_it = XamRegistry().find(&ks);
  if (reg_it == XamRegistry().end() || reg_it->second.get() != &xam) {
    return {};
  }
  auto& pool = XamTaskPoolRegistry()[&xam];
  if (!pool) {
    pool = std::make_shared<XamTaskWorkerPool>(&ks);
  }
  return pool;
}

class XamStateAnchor final : public XObject {
 public:
  XamStateAnchor(KernelState* ks, std::shared_ptr<XamState> state) noexcept
      : XObject(ks, ObjectType::kUndefined), state_(std::move(state)) {}

  ~XamStateAnchor() override {
    if (state_) {
      state_->Shutdown();
    }
    if (kernel_state_ != nullptr) {
      std::scoped_lock lock(XamRegistryMutex());
      const auto it = XamRegistry().find(kernel_state_);
      if (it != XamRegistry().end() && it->second == state_) {
        XamRegistry().erase(it);
      }
    }
  }

  [[nodiscard]] bool IsWaitable() const noexcept override { return false; }

 private:
  std::shared_ptr<XamState> state_;
};

std::shared_ptr<XamState> BindXamState(KernelState& ks, const XamConfig& config) {
  auto state = std::make_shared<XamState>(&ks, config);
  {
    std::scoped_lock lock(XamRegistryMutex());
    XamRegistry().insert_or_assign(&ks, state);
  }
  auto anchor = MakeObject<XamStateAnchor>(&ks, state);
  ks.object_table().RegisterGuestObject(xam_state_anchor_key, anchor.Get());
  return state;
}

// ============================================================================
// Notification Ordinals
// ============================================================================

std::uint32_t CreateNotifyListenerHandle(KernelState& ks, std::uint64_t mask,
                                         std::uint32_t max_version) {
  auto listener = MakeObject<XNotifyListener>(&ks);
  (void)listener->Initialize(mask, max_version);

  // Authentic Xbox 360 cold-boot behavior (`[P1-KRN-03.1]`): when a newly created listener
  // subscribes to `XNOTIFY_SYSTEM` and at least one local profile slot is already signed in
  // before the title registered its listener, seed an initial `XN_SYS_SIGNINCHANGED` carrying
  // the current signed-in slot bitmask on this listener alone (without spamming peer listeners).
  if ((mask & x_notify_area_system) != 0ULL) {
    if (const XamState* xam = FindXamState(ks); xam != nullptr) {
      const std::uint32_t signed_in_mask = xam->profile_manager().GetSignedInMask();
      if (signed_in_mask != 0U) {
        listener->EnqueueNotification(x_notify_sys_signin_changed, signed_in_mask);
      }
    }
  }

  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(listener, &handle) != x_status_success) {
    return 0U;
  }
  return handle;
}

// Ordinal 0x028A (650): XamNotifyCreateListener(mask)
void XamNotifyCreateListener_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint64_t mask = ArgU64(ctx, 0U);
  ReturnU32(ctx, CreateNotifyListenerHandle(ks, mask, 0U));
}

// Ordinal 0x0291 (657): XamNotifyCreateListenerInternal(mask, unk, max_version)
void XamNotifyCreateListenerInternal_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint64_t mask = ArgU64(ctx, 0U);
  const std::uint32_t max_version = ArgU32(ctx, 2U);
  ReturnU32(ctx, CreateNotifyListenerHandle(ks, mask, max_version));
}

// Ordinal 0x028B (651): XNotifyGetNext(handle, match_id, out_id_ptr, out_param_ptr)
void XNotifyGetNext_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t match_id = ArgU32(ctx, 1U);
  const std::uint32_t out_id_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t out_param_ptr = ArgGuestAddr(ctx, 3U);

  if (ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnBool(ctx, false);
    return;
  }

  ObjectRef<XNotifyListener> listener = ks.object_table().LookupObject<XNotifyListener>(handle);
  if (!listener) {
    ReturnBool(ctx, false);
    return;
  }

  std::uint32_t id = match_id;
  std::uint32_t param = 0U;
  bool dequeued = false;
  if (match_id != 0U) {
    dequeued = listener->DequeueNotificationById(match_id, &param);
  } else {
    dequeued = listener->DequeueNotification(&id, &param);
  }

  if (!dequeued) {
    ReturnBool(ctx, false);
    return;
  }

  if (out_id_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(out_id_ptr, id);
  }
  if (out_param_ptr != 0U) {
    ks.memory()->Write<std::uint32_t>(out_param_ptr, param);
  }
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XNotifyGetNext(h=0x{:08X}, match=0x{:08X}) -> id=0x{:08X} param=0x{:08X}",
                  handle, match_id, id, param);
  ReturnBool(ctx, true);
}

// Ordinal 0x028C (652): XNotifyPositionUI(position)
void XNotifyPositionUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_notify_ui_position(ArgU32(ctx, 0U));
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x028D (653): XNotifyDelayUI(delay_ms)
void XNotifyDelayUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_notify_ui_delay_ms(ArgU32(ctx, 0U));
  ReturnU32(ctx, x_error_success);
}

}  // namespace

struct XamState::AsyncUiHub {
  struct PendingItem {
    std::uint64_t id = 0U;
    std::uint32_t overlapped_ptr = 0U;
    ObjectRef<XTimer> timer;
  };

  std::mutex mutex;
  std::condition_variable completed_cv;
  std::uint64_t completion_epoch = 0U;
  KernelState* kernel_state = nullptr;
  std::uint64_t next_id = 1U;
  bool shut_down = false;
  std::vector<PendingItem> pending;
};

namespace {

constexpr std::uint32_t default_async_ui_delay_ms = 24U;  // ~1.5-2 VBlanks at 60 Hz (16-32 ms)

[[nodiscard]] constexpr std::uint32_t NormalizeEventHandle(std::uint32_t handle) noexcept {
  return (handle >= x_current_thread_handle) ? handle : (handle & ~1U);
}

void EmitUiResultNotifications(KernelState& ks, XamState& xam, UiDialogKind kind,
                               const UiDialogResponse& resp) {
  if (resp.result_code != x_error_success) {
    return;
  }
  if (kind == UiDialogKind::kSignin) {
    if (!xam.HasCustomUiCallback() && xam.profile_manager().GetSignedInMask() == 0U) {
      (void)xam.profile_manager().SignIn(0U, ProfileManager::MakeDefaultProfile(0U));
      // ProfileManager::SignIn already broadcast XN_SYS_SIGNINCHANGED; record the mask so
      // we do not emit a duplicate notification in the same completion.
      (void)xam.ShouldBroadcastSigninChanged(xam.profile_manager().GetSignedInMask());
    } else {
      const std::uint32_t signed_in_mask = xam.profile_manager().GetSignedInMask();
      if (xam.ShouldBroadcastSigninChanged(signed_in_mask)) {
        (void)ks.BroadcastNotification(x_notify_sys_signin_changed, signed_in_mask);
      }
    }
  } else if (kind == UiDialogKind::kDeviceSelector) {
    if (xam.ShouldBroadcastStorageChanged(resp.selected_device_id)) {
      (void)ks.BroadcastNotification(x_notify_sys_storage_devices_changed, 0U);
    }
  }
}

void ExecuteSystemUiDialog(
    KernelState& ks, cpu::ppc::PPCContext& ctx, const UiDialogRequest& req,
    std::uint32_t overlapped_ptr,
    std::function<void(KernelState&, const UiDialogResponse&)> write_outputs = {}) {
  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  XamState& xam = GetXamState(ks);
  UiDialogResponse resp = xam.DispatchUiDialog(req);
  const UiDialogKind dialog_kind = req.kind;
  const std::uint32_t result_code = resp.result_code;
  const std::uint32_t caller_tid =
      (XThread::GetCurrentThread() != nullptr) ? XThread::GetCurrentThread()->thread_id() : 0U;
  const bool defer_ui = (XThread::GetCurrentThread() != nullptr) || xam.force_async_ui_completion();

  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "ExecuteSystemUiDialog(kind={}, user={}, flags=0x{:X}, ov=0x{:08X}, defer={}) "
                  "-> res=0x{:X} dev={} btn={}",
                  static_cast<std::uint32_t>(dialog_kind), req.user_index, req.flags,
                  overlapped_ptr, defer_ui, result_code, resp.selected_device_id,
                  resp.selected_button);

  (void)ks.BroadcastNotification(x_notify_sys_ui, 1U);

  if (!defer_ui) {
    if (write_outputs) {
      write_outputs(ks, resp);
    }
    EmitUiResultNotifications(ks, xam, dialog_kind, resp);
    (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);
    if (overlapped_ptr != 0U) {
      const std::uint32_t ext_err = detail::ToOverlappedExtendedError(result_code);
      CompleteOverlapped(ks, overlapped_ptr, result_code, ext_err, 0U, caller_tid);
      ReturnU32(ctx, x_error_io_pending);
      return;
    }
    ReturnU32(ctx, result_code);
    return;
  }

  if (overlapped_ptr != 0U) {
    (void)BeginOverlapped(ks, overlapped_ptr);
    xam.ScheduleDeferredUiCompletion(
        overlapped_ptr, default_async_ui_delay_ms,
        [dialog_kind, resp = std::move(resp), overlapped_ptr, caller_tid,
         write_outputs = std::move(write_outputs)](KernelState& live_ks) {
          if (write_outputs) {
            write_outputs(live_ks, resp);
          }
          if (XamState* live_xam = FindXamState(live_ks); live_xam != nullptr) {
            EmitUiResultNotifications(live_ks, *live_xam, dialog_kind, resp);
          }
          (void)live_ks.BroadcastNotification(x_notify_sys_ui, 0U);
          const std::uint32_t ext_err = detail::ToOverlappedExtendedError(resp.result_code);
          CompleteOverlapped(live_ks, overlapped_ptr, resp.result_code, ext_err, 0U, caller_tid);
        });
    ReturnU32(ctx, x_error_io_pending);
    return;
  }

  if (write_outputs) {
    write_outputs(ks, resp);
  }
  xam.ScheduleDeferredUiCompletion(
      0U, default_async_ui_delay_ms, [dialog_kind, resp = std::move(resp)](KernelState& live_ks) {
        if (XamState* live_xam = FindXamState(live_ks); live_xam != nullptr) {
          EmitUiResultNotifications(live_ks, *live_xam, dialog_kind, resp);
        }
        (void)live_ks.BroadcastNotification(x_notify_sys_ui, 0U);
      });
  ReturnU32(ctx, result_code);
}

// ============================================================================
// System UI Dialog Ordinals (Headless Auto-Dismiss + Pluggable UI Callback)
// ============================================================================

// Ordinal 0x02BC (700): XamShowSigninUI(pane_count, flags)
void XamShowSigninUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t pane_count = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  (void)pane_count;

  UiDialogRequest req{};
  req.kind = UiDialogKind::kSignin;
  req.flags = flags;
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02BD (701): XamShowSigninUIEx(pane_count, flags, unk2, panes_ptr, unk4, overlapped_ptr)
void XamShowSigninUIEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t pane_count = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  const std::uint32_t panes_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t candidate_ov = ArgGuestAddr(ctx, 5U);
  const std::uint32_t overlapped_ptr =
      (candidate_ov != 0U && ks.memory() != nullptr &&
       detail::IsGuestRangeAccessible(*ks.memory(), candidate_ov, sizeof(GuestXamOverlapped),
                                      /*require_write=*/true))
          ? candidate_ov
          : 0U;

  UiDialogRequest req{};
  req.kind = UiDialogKind::kSignin;
  req.flags = flags;
  ExecuteSystemUiDialog(
      ks, ctx, req, overlapped_ptr,
      [panes_ptr, pane_count](KernelState& live_ks, const UiDialogResponse& resp) {
        if (resp.result_code == x_error_success && panes_ptr != 0U && live_ks.memory() != nullptr &&
            detail::IsGuestRangeAccessible(*live_ks.memory(), panes_ptr, sizeof(std::uint32_t),
                                           /*require_write=*/true)) {
          live_ks.memory()->Write<std::uint32_t>(panes_ptr, std::max(1U, pane_count));
        }
      });
}

// Ordinal 0x02C1 (705): XamShowKeyboardUI(user_index, flags, default_text_ptr, title_ptr,
//                                         description_ptr, result_buf_ptr, result_chars,
//                                         overlapped_ptr)
void XamShowKeyboardUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  const std::uint32_t default_text_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t title_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t desc_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t result_buf_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t result_chars = ArgU32(ctx, 6U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 7U);

  if (result_buf_ptr == 0U || result_chars == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(
          *ks.memory(), result_buf_ptr,
          static_cast<std::size_t>(result_chars) * sizeof(std::uint16_t),
          /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  UiDialogRequest req{};
  req.kind = UiDialogKind::kKeyboard;
  req.user_index = user_index;
  req.flags = flags;
  if (default_text_ptr != 0U) {
    req.default_input = detail::ReadGuestUtf16BeString(*ks.memory(), default_text_ptr, 512U);
  }
  if (title_ptr != 0U) {
    req.title = detail::ReadGuestUtf16BeString(*ks.memory(), title_ptr, 256U);
  }
  if (desc_ptr != 0U) {
    req.text = detail::ReadGuestUtf16BeString(*ks.memory(), desc_ptr, 512U);
  }

  ExecuteSystemUiDialog(
      ks, ctx, req, overlapped_ptr,
      [result_buf_ptr, result_chars](KernelState& live_ks, const UiDialogResponse& resp) {
        if (resp.result_code == x_error_success && result_buf_ptr != 0U && result_chars > 0U &&
            live_ks.memory() != nullptr && live_ks.memory()->IsInitialized()) {
          (void)detail::WriteGuestUtf16BeString(*live_ks.memory(), result_buf_ptr, resp.text_result,
                                                result_chars);
        }
      });
}

// Ordinal 0x02BF (703): DWORD XamShowFriendsUI(user_index)
void XamShowFriendsUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kFriends;
  req.user_index = ArgU32(ctx, 0U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02C0 (704): DWORD XamShowMessagesUI(user_index)
void XamShowMessagesUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kMessages;
  req.user_index = ArgU32(ctx, 0U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02C4 (708): DWORD XamShowGamerCardUI(user_index)
void XamShowGamerCardUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kGamerCard;
  req.user_index = ArgU32(ctx, 0U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02C5 (709): XamShowAchievementsUI(user_index)
void XamShowAchievementsUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kAchievements;
  req.user_index = ArgU32(ctx, 0U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02C6 (710): DWORD XamShowPlayerReviewUI(user_index, target_xuid)
void XamShowPlayerReviewUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kPlayerReview;
  req.user_index = ArgU32(ctx, 0U);
  req.target_xuid = ArgU64(ctx, 1U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02C7 (711) & 0x02E8 (744):
//   DWORD XamShowMarketplaceUI(user_index, entry_point, offer_id, content_categories)
//   DWORD XamShowMarketplaceUIEx(user_index, entry_point, offer_id, content_categories, flags)
void XamShowMarketplaceUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kMarketplace;
  req.user_index = ArgU32(ctx, 0U);
  req.entry_point = ArgU32(ctx, 1U);
  req.offer_id = ArgU64(ctx, 2U);
  req.content_type = ArgU32(ctx, 3U);
  req.flags = ArgU32(ctx, 4U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02C8 (712): DWORD XamShowPlayersUI(user_index)
void XamShowPlayersUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kPlayers;
  req.user_index = ArgU32(ctx, 0U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02CC (716):
//   DWORD XamShowMessageComposeUI(user_index, recipient_count, recipients_ptr, text_ptr)
void XamShowMessageComposeUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t recipient_count = ArgU32(ctx, 1U);
  const std::uint32_t recipients_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t text_ptr = ArgGuestAddr(ctx, 3U);

  UiDialogRequest req{};
  req.kind = UiDialogKind::kMessageCompose;
  req.user_index = user_index;
  if (ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (recipient_count > 0U && recipients_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), recipients_ptr, sizeof(std::uint64_t),
                                       /*require_write=*/false)) {
      req.target_xuid = ks.memory()->Read<std::uint64_t>(recipients_ptr);
    }
    if (text_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), text_ptr, sizeof(std::uint16_t),
                                       /*require_write=*/false)) {
      req.text = detail::ReadGuestUtf16BeString(*ks.memory(), text_ptr, 512U);
    }
  }
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02CE (718): DWORD XamShowFriendRequestUI(user_index, target_xuid)
void XamShowFriendRequestUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kFriendRequest;
  req.user_index = ArgU32(ctx, 0U);
  req.target_xuid = ArgU64(ctx, 1U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

void HandleShowMessageBoxUiCommon(KernelState& ks, cpu::ppc::PPCContext& ctx,
                                  std::uint32_t result_ptr, std::uint32_t overlapped_ptr) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t title_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t text_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t button_count = std::min(ArgU32(ctx, 3U), 3U);
  const std::uint32_t buttons_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t focus_button = ArgU32(ctx, 5U);
  const std::uint32_t flags = ArgU32(ctx, 6U);

  UiDialogRequest req{};
  req.kind = UiDialogKind::kMessageBox;
  req.user_index = user_index;
  req.focus_button = focus_button;
  req.flags = flags;
  if (ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (title_ptr != 0U) {
      req.title = detail::ReadGuestUtf16BeString(*ks.memory(), title_ptr, 256U);
    }
    if (text_ptr != 0U) {
      req.text = detail::ReadGuestUtf16BeString(*ks.memory(), text_ptr, 1024U);
    }
    if (buttons_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), buttons_ptr,
                                       static_cast<std::size_t>(button_count) * 4U,
                                       /*require_write=*/false)) {
      for (std::uint32_t i = 0U; i < button_count; ++i) {
        const auto btn_str_ptr = ks.memory()->Read<std::uint32_t>(buttons_ptr + (i * 4U));
        req.buttons.push_back(detail::ReadGuestUtf16BeString(*ks.memory(), btn_str_ptr, 128U));
      }
    }
  }

  ExecuteSystemUiDialog(ks, ctx, req, overlapped_ptr,
                        [result_ptr](KernelState& live_ks, const UiDialogResponse& resp) {
                          if (result_ptr != 0U && live_ks.memory() != nullptr &&
                              detail::IsGuestRangeAccessible(*live_ks.memory(), result_ptr,
                                                             sizeof(GuestMessageBoxResult),
                                                             /*require_write=*/true)) {
                            GuestMessageBoxResult res{};
                            res.button_pressed = resp.selected_button;
                            live_ks.memory()->CopyToGuest(result_ptr, &res, sizeof(res));
                          }
                        });
}

// Ordinal 0x02CA (714): XamShowMessageBoxUI(user_index, title_ptr, text_ptr, button_count,
//                                           buttons_ptr, focus_button, flags, result_ptr,
//                                           overlapped_ptr)
void XamShowMessageBoxUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t result_ptr = ArgGuestAddr(ctx, 7U);
  const std::uint32_t overlapped_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 8U) : ArgGuestAddr(ctx, 8U);
  HandleShowMessageBoxUiCommon(ks, ctx, result_ptr, overlapped_ptr);
}

// Ordinal 0x02DC (732): XamShowMessageBoxUIEx(user_index, title_ptr, text_ptr, button_count,
//                                             buttons_ptr, focus_button, flags, unk_arg,
//                                             result_ptr, overlapped_ptr)
// Retail 10-arg ABI verified in Forza 4 (0x8275F758) & Diablo III (0x823B1818):
// arg 7 (r10) is an extra Ex parameter, arg 8 (SP+0x54) is result_ptr, arg 9 (SP+0x5C) is
// overlapped_ptr.
void XamShowMessageBoxUIEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t result_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 8U) : ArgGuestAddr(ctx, 8U);
  const std::uint32_t overlapped_ptr =
      (ks.memory() != nullptr) ? ArgU32(*ks.memory(), ctx, 9U) : ArgGuestAddr(ctx, 9U);
  HandleShowMessageBoxUiCommon(ks, ctx, result_ptr, overlapped_ptr);
}

// Ordinal 0x02CB (715): XamShowDeviceSelectorUI(user_index, content_type, content_flags,
//                                               total_requested, out_device_id_ptr, overlapped_ptr)
void XamShowDeviceSelectorUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t content_type = ArgU32(ctx, 1U);
  const std::uint32_t content_flags = ArgU32(ctx, 2U);
  const std::uint64_t total_requested = ArgU64(ctx, 3U);
  const std::uint32_t out_device_id_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 5U);

  if (out_device_id_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_device_id_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  UiDialogRequest req{};
  req.kind = UiDialogKind::kDeviceSelector;
  req.user_index = user_index;
  req.flags = content_flags;
  req.content_type = content_type;
  req.total_requested = total_requested;

  ExecuteSystemUiDialog(ks, ctx, req, overlapped_ptr,
                        [out_device_id_ptr](KernelState& live_ks, const UiDialogResponse& resp) {
                          if (out_device_id_ptr != 0U && live_ks.memory() != nullptr &&
                              detail::IsGuestRangeAccessible(*live_ks.memory(), out_device_id_ptr,
                                                             sizeof(std::uint32_t),
                                                             /*require_write=*/true)) {
                            const std::uint32_t selected = (resp.result_code == x_error_success &&
                                                            resp.selected_device_id == 0U)
                                                               ? storage_device_id_hdd
                                                               : resp.selected_device_id;
                            live_ks.memory()->Write<std::uint32_t>(out_device_id_ptr, selected);
                          }
                        });
}

// Ordinal 0x02D5 (725): XamShowGamerCardUIForXUID(user_index, target_xuid)
void XamShowGamerCardUIForXUID_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kGamerCard;
  req.user_index = ArgU32(ctx, 0U);
  req.target_xuid = ArgU64(ctx, 1U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02D6 (726): DWORD XamShowForcedNameChangeUI(user_index)
void XamShowForcedNameChangeUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kForcedNameChange;
  req.user_index = ArgU32(ctx, 0U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02D7 (727): DWORD XamShowLiveUpsellUI(user_index, entry_point)
void XamShowLiveUpsellUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kLiveUpsell;
  req.user_index = ArgU32(ctx, 0U);
  req.entry_point = ArgU32(ctx, 1U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02D9 (729): XamShowDirtyDiscErrorUI(user_index)
void XamShowDirtyDiscErrorUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  XELLO_LOG_WARN(base::LogCategory::kKernel, "XamShowDirtyDiscErrorUI invoked for user {}",
                 user_index);

  UiDialogRequest req{};
  req.kind = UiDialogKind::kDirtyDiscError;
  req.user_index = user_index;
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x02E7 (743):
//   DWORD XamShowMarketplaceDownloadItemsUI(user_index, entry_point, offer_ids_ptr, offer_count,
//                                           out_result_ptr, overlapped_ptr)
void XamShowMarketplaceDownloadItemsUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t entry_point = ArgU32(ctx, 1U);
  const std::uint32_t offer_ids_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t offer_count = ArgU32(ctx, 3U);
  const std::uint32_t out_result_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 5U);

  UiDialogRequest req{};
  req.kind = UiDialogKind::kMarketplaceDownload;
  req.user_index = user_index;
  req.entry_point = entry_point;
  req.flags = offer_count;
  if (offer_count > 0U && offer_ids_ptr != 0U && ks.memory() != nullptr &&
      detail::IsGuestRangeAccessible(*ks.memory(), offer_ids_ptr, sizeof(std::uint64_t),
                                     /*require_write=*/false)) {
    req.offer_id = ks.memory()->Read<std::uint64_t>(offer_ids_ptr);
  }

  ExecuteSystemUiDialog(
      ks, ctx, req, overlapped_ptr,
      [out_result_ptr](KernelState& live_ks, const UiDialogResponse& resp) {
        if (out_result_ptr != 0U && live_ks.memory() != nullptr &&
            detail::IsGuestRangeAccessible(*live_ks.memory(), out_result_ptr, sizeof(std::uint32_t),
                                           /*require_write=*/true)) {
          live_ks.memory()->Write<std::uint32_t>(out_result_ptr, resp.result_code);
        }
      });
}

// Ordinal 0x02EC (748): BOOL XamIsUIActive()
void XamIsUIActive_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const XamState* xam = FindXamState(ks);
  ReturnBool(ctx, xam != nullptr && xam->IsSystemUiActive());
}

// Ordinal 0x0305 (773): DWORD XamShowPartyUI(user_index)
void XamShowPartyUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kParty;
  req.user_index = ArgU32(ctx, 0U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x030B (779): DWORD XamShowCommunitySessionsUI(user_index, flags)
void XamShowCommunitySessionsUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kCommunitySessions;
  req.user_index = ArgU32(ctx, 0U);
  req.flags = ArgU32(ctx, 1U);
  ExecuteSystemUiDialog(ks, ctx, req, /*overlapped_ptr=*/0U);
}

// Ordinal 0x09BB (2491): DWORD XamMediaVerificationCreate(hw_thread)
void XamMediaVerificationCreate_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0482 (1154): HRESULT XamXlfsInitializeUploadQueue(params_ptr, out_queue_handle_ptr)
// Offline Xbox Live File Share upload queue initializer: zeroes optional output handle and
// returns S_OK cleanly without networking.
void XamXlfsInitializeUploadQueue_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 1U);
  if (out_handle_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized() &&
      detail::IsGuestRangeAccessible(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    ks.memory()->Write<std::uint32_t>(out_handle_ptr, 0U);
  }
  ReturnHResult(ctx, x_error_success);
}

// ============================================================================
// Xbox LIVE Party Ordinals (0x0AFF, 0x0B00, 0x0B0B, 0x0B10)
// ============================================================================

// Ordinal 0x0AFF (2815): HRESULT XamPartyGetUserList(version_or_flags, out_user_list_ptr)
// Dynamically resolved by XNA RuntimeHost.xex (XPartyGetUserList passes version=1, pUserList).
// Offline consoles are not in an Xbox LIVE party: zero dwUserCount and return
// XPARTY_E_NOT_IN_PARTY.
void XamPartyGetUserList_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_user_list_ptr = ArgGuestAddr(ctx, 1U);
  if (out_user_list_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_user_list_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  ks.memory()->Write<std::uint32_t>(out_user_list_ptr, 0U);
  ReturnHResult(ctx, xparty_e_not_in_party);
}

// Ordinal 0x0B00 (2816): DWORD XamPartySendGameInvites(version, user_index, flags, overlapped_ptr)
void XamPartySendGameInvites_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 3U);
  if (overlapped_ptr != 0U) {
    if (ks.memory() == nullptr ||
        !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                        /*require_write=*/true)) {
      ReturnU32(ctx, x_error_invalid_parameter);
      return;
    }
    CompleteOverlapped(ks, overlapped_ptr, xparty_e_not_in_party, xparty_e_not_in_party, 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnHResult(ctx, xparty_e_not_in_party);
}

// Ordinal 0x0B0B (2827): HRESULT XamPartySetCustomData(version, user_index, flags, data_ptr,
//                                                      data_size)
void XamPartySetCustomData_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnHResult(ctx, xparty_e_not_in_party);
}

// Ordinal 0x0B10 (2832): HRESULT XamPartyGetBandwidth(version, out_bandwidth_ptr)
void XamPartyGetBandwidth_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_bandwidth_ptr = ArgGuestAddr(ctx, 1U);
  if (out_bandwidth_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized() &&
      detail::IsGuestRangeAccessible(*ks.memory(), out_bandwidth_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    ks.memory()->Write<std::uint32_t>(out_bandwidth_ptr, 0U);
  }
  ReturnHResult(ctx, xparty_e_not_in_party);
}

// ============================================================================
// Overlapped Result, Memory, ExecutionId, Locale/Language, Loader & Tasks
// ============================================================================

// Populates a clean-room deterministic 60-byte Xbox 360 XSESSION_INFO
// (8-byte XNKID + 36-byte XNADDR + 16-byte XNKEY) for offline sessions.
[[nodiscard]] std::array<std::uint8_t, detail::XSessionObject::session_info_bytes>
MakeOfflineSessionInfo(std::uint64_t nonce) noexcept {
  std::array<std::uint8_t, detail::XSessionObject::session_info_bytes> info{};
  // XNKID (0x00..0x07): mark local/system-link high nibble 0xAE + nonce mix.
  info[0] = 0xAEU;
  for (std::size_t i = 1U; i < 8U; ++i) {
    info[i] = static_cast<std::uint8_t>((nonce >> ((7U - i) * 8U)) & 0xFFU);
  }
  // XNADDR (0x08..0x2B): ina = 127.0.0.1, inaOnline = 127.0.0.1, wPortOnline = 3074 (BE),
  // abEnet = deterministic local MAC, abOnline = nonce-derived offline token.
  info[0x08] = 127U;
  info[0x0B] = 1U;
  info[0x0C] = 127U;
  info[0x0F] = 1U;
  info[0x10] = 0x0CU;  // 3074 >> 8
  info[0x11] = 0x02U;  // 3074 & 0xFF
  info[0x12] = 0x02U;  // Locally administered unicast MAC
  info[0x13] = 0x58U;  // 'X'
  info[0x14] = 0x45U;  // 'E'
  info[0x15] = 0x4CU;  // 'L'
  info[0x16] = static_cast<std::uint8_t>((nonce >> 8U) & 0xFFU);
  info[0x17] = static_cast<std::uint8_t>(nonce & 0xFFU);
  // XNKEY (0x2C..0x3B): deterministic non-zero 16-byte offline session key.
  for (std::size_t i = 0U; i < 16U; ++i) {
    info[0x2CU + i] = static_cast<std::uint8_t>(((nonce >> ((i % 8U) * 8U)) ^ (0x5AU + i)) & 0xFFU);
  }
  return info;
}

[[nodiscard]] ObjectRef<detail::XSessionObject> ResolveSessionObject(KernelState& ks,
                                                                     std::uint32_t obj_or_handle) {
  if (obj_or_handle == 0U) {
    return {};
  }
  if (ObjectRef<XObject> by_guest = ks.object_table().LookupByGuestPtr(obj_or_handle); by_guest) {
    if (auto* sess = dynamic_cast<detail::XSessionObject*>(by_guest.Get()); sess != nullptr) {
      return RetainObject(sess);
    }
  }
  if (ObjectRef<XObject> by_handle = ks.object_table().LookupObject(obj_or_handle); by_handle) {
    if (auto* sess = dynamic_cast<detail::XSessionObject*>(by_handle.Get()); sess != nullptr) {
      return RetainObject(sess);
    }
  }
  return {};
}

// Shared clean-room XMP (app 0xFA) dispatcher used by both XMsgInProcessCall and
// XMsgStartIORequest[Ex]. Returns a Win32 X_ERROR_* code (`x_error_success` on handled opcodes,
// `x_error_call_not_implemented` for unsupported sub-opcodes).
[[nodiscard]] std::uint32_t DispatchXmpMessage(KernelState& ks, std::uint32_t message,
                                               std::uint32_t buffer_ptr, std::uint32_t buffer_len) {
  memory::Memory* mem = ks.memory();
  XamState& xam = GetXamState(ks);
  const auto has_buf = [&](std::uint32_t needed) -> bool {
    return mem != nullptr && mem->IsInitialized() && buffer_ptr != 0U &&
           (buffer_len == 0U || buffer_len >= needed) &&
           detail::IsGuestRangeAccessible(*mem, buffer_ptr, needed, /*require_write=*/false);
  };

  switch (message) {
    case xmp_msg_override_bg_music:
      xam.XmpSetPlaybackController(xmp_controller_title);
      return x_error_success;
    case xmp_msg_restore_bg_music:
      xam.XmpSetPlaybackController(xmp_controller_title);
      xam.XmpSetPlaybackState(xmp_state_idle);
      return x_error_success;
    case xmp_msg_play_title_playlist:
    case xmp_msg_play_title_playlist_ex:
    case xmp_msg_stop:
      // No title audio stream synthesizer in XMP; stay cleanly stopped/idle so titles never stall
      // waiting on background XMP progress.
      xam.XmpSetPlaybackState(xmp_state_idle);
      return x_error_success;
    case xmp_msg_pause:
      xam.XmpSetPlaybackState(xmp_state_paused);
      return x_error_success;
    case xmp_msg_next:
    case xmp_msg_previous:
      return x_error_success;
    case xmp_msg_get_status: {
      // struct { uint32_t client; uint32_t out_state_ptr; }
      if (has_buf(8U)) {
        const auto out_state_ptr = mem->Read<std::uint32_t>(buffer_ptr + 4U);
        if (out_state_ptr != 0U &&
            detail::IsGuestRangeAccessible(*mem, out_state_ptr, 4U, /*require_write=*/true)) {
          mem->Write<std::uint32_t>(out_state_ptr, xam.XmpGetPlaybackState());
        }
      }
      return x_error_success;
    }
    case xmp_msg_get_volume: {
      // struct { uint32_t client; uint32_t out_volume_ptr; }
      if (has_buf(8U)) {
        const auto out_volume_ptr = mem->Read<std::uint32_t>(buffer_ptr + 4U);
        if (out_volume_ptr != 0U &&
            detail::IsGuestRangeAccessible(*mem, out_volume_ptr, 4U, /*require_write=*/true)) {
          mem->Write<std::uint32_t>(out_volume_ptr,
                                    std::bit_cast<std::uint32_t>(xam.XmpGetVolume()));
        }
      }
      return x_error_success;
    }
    case xmp_msg_get_or_set_volume_b: {
      // Retail XDK `XMPGetVolume` sends 0x0007000B with `{client, out_volume_ptr}` via
      // XMsgInProcessCall, while some synthetic callers pass a float volume directly at `+4`.
      if (has_buf(8U)) {
        const auto word1 = mem->Read<std::uint32_t>(buffer_ptr + 4U);
        if (word1 != 0U &&
            detail::IsGuestRangeAccessible(*mem, word1, 4U, /*require_write=*/true)) {
          mem->Write<std::uint32_t>(word1, std::bit_cast<std::uint32_t>(xam.XmpGetVolume()));
        } else {
          xam.XmpSetVolume(std::bit_cast<float>(word1));
        }
      }
      return x_error_success;
    }
    case xmp_msg_set_volume_c: {
      // Retail XDK `XMPSetVolume` sends 0x0007000C with `{uint32_t client; float volume;}`.
      if (has_buf(8U)) {
        const auto vol_bits = mem->Read<std::uint32_t>(buffer_ptr + 4U);
        xam.XmpSetVolume(std::bit_cast<float>(vol_bits));
      }
      return x_error_success;
    }
    case xmp_msg_create_title_playlist:
    case xmp_msg_create_user_playlist:
    case xmp_msg_create_title_playlist_ex: {
      const std::uint32_t playlist_handle = xam.XmpCreatePlaylist();
      // Retail XDK `XMPCreateTitlePlaylist` (36 B) stores `out_handle_ptr` at `+0x20`; smaller
      // 12 B variant (`0x0007000E`/`0x0007002E`) stores `out_handle_ptr` at `+0x08`.
      if (has_buf(36U)) {
        const auto out_handle_ptr = mem->Read<std::uint32_t>(buffer_ptr + 0x20U);
        if (out_handle_ptr != 0U &&
            detail::IsGuestRangeAccessible(*mem, out_handle_ptr, 4U, /*require_write=*/true)) {
          mem->Write<std::uint32_t>(out_handle_ptr, playlist_handle);
        }
      } else if (has_buf(12U)) {
        const auto out_handle_ptr = mem->Read<std::uint32_t>(buffer_ptr + 0x08U);
        if (out_handle_ptr != 0U &&
            detail::IsGuestRangeAccessible(*mem, out_handle_ptr, 4U, /*require_write=*/true)) {
          mem->Write<std::uint32_t>(out_handle_ptr, playlist_handle);
        }
      }
      return x_error_success;
    }
    case xmp_msg_delete_title_playlist: {
      // struct { uint32_t client; uint32_t playlist_handle; }
      if (has_buf(8U)) {
        const auto handle = mem->Read<std::uint32_t>(buffer_ptr + 4U);
        (void)xam.XmpDeletePlaylist(handle);
      }
      return x_error_success;
    }
    case xmp_msg_set_playback_controller: {
      // struct { uint32_t client; uint32_t controller; ... }
      if (has_buf(8U)) {
        const auto ctrl = mem->Read<std::uint32_t>(buffer_ptr + 4U);
        xam.XmpSetPlaybackController((ctrl <= 1U) ? ctrl : xmp_controller_title);
      }
      return x_error_success;
    }
    case xmp_msg_get_playback_controller: {
      // struct { uint32_t client; uint32_t out_controller_ptr; uint32_t out_locked_ptr; }
      if (has_buf(12U)) {
        const auto out_controller_ptr = mem->Read<std::uint32_t>(buffer_ptr + 4U);
        const auto out_locked_ptr = mem->Read<std::uint32_t>(buffer_ptr + 8U);
        if (out_controller_ptr != 0U &&
            detail::IsGuestRangeAccessible(*mem, out_controller_ptr, 4U, /*require_write=*/true)) {
          mem->Write<std::uint32_t>(out_controller_ptr, xam.XmpGetPlaybackController());
        }
        if (out_locked_ptr != 0U &&
            detail::IsGuestRangeAccessible(*mem, out_locked_ptr, 4U, /*require_write=*/true)) {
          mem->Write<std::uint32_t>(out_locked_ptr, 0U);
        }
      }
      return x_error_success;
    }
    case xmp_msg_set_playback_behavior: {
      if (has_buf(8U)) {
        xam.XmpSetPlaybackBehavior(mem->Read<std::uint32_t>(buffer_ptr + 4U));
      }
      return x_error_success;
    }
    case xmp_msg_set_playback_mode:
    case xmp_msg_get_info:
    case xmp_msg_get_current_song:
    case xmp_msg_get_playlist_status:
    case xmp_msg_capture_output:
    case xmp_msg_set_state_ex:
    case xmp_msg_query_state_ex: {
      // Zero any writable trailing output pointer if present so callers see deterministic state.
      if (has_buf(12U) && message == xmp_msg_get_playlist_status) {
        const auto out_ptr = mem->Read<std::uint32_t>(buffer_ptr + 8U);
        if (out_ptr != 0U &&
            detail::IsGuestRangeAccessible(*mem, out_ptr, 4U, /*require_write=*/true)) {
          mem->Write<std::uint32_t>(out_ptr, 0U);
        }
      }
      return x_error_success;
    }
    default:
      return x_error_call_not_implemented;
  }
}

// Clean-room XGI (app 0xFB) IPC dispatcher for XMsgStartIORequest[Ex]: offline sessions,
// achievements, and user contexts/properties (`[P1-KRN-03.3]`).
[[nodiscard]] std::uint32_t DispatchXgiMessage(KernelState& ks, std::uint32_t message,
                                               std::uint32_t buffer_ptr, std::uint32_t buffer_len) {
  memory::Memory* mem = ks.memory();
  XamState& xam = GetXamState(ks);
  const auto has_buf = [&](std::uint32_t needed) -> bool {
    return mem != nullptr && mem->IsInitialized() && buffer_ptr != 0U && buffer_len >= needed &&
           detail::IsGuestRangeAccessible(*mem, buffer_ptr, needed, /*require_write=*/false);
  };

  switch (message) {
    case xgi_msg_user_set_context:
    case xgi_msg_user_set_context_ex: {
      // { uint32_t user_index (+0x00), pad/xuid, uint32_t context_id (+0x10), uint32_t value
      // (+0x14) }
      if (!has_buf(24U)) {
        return x_error_invalid_parameter;
      }
      const auto user_index = mem->Read<std::uint32_t>(buffer_ptr + 0x00U);
      const auto context_id = mem->Read<std::uint32_t>(buffer_ptr + 0x10U);
      const auto value = mem->Read<std::uint32_t>(buffer_ptr + 0x14U);
      if (user_index < max_user_slots) {
        xam.XgiSetUserContext(user_index, context_id, value);
      }
      return x_error_success;
    }
    case xgi_msg_user_set_property: {
      // { uint32_t user_index (+0x00), ..., uint32_t prop_id (+0x10), uint32_t size (+0x14),
      //   uint32_t data_ptr (+0x18) }
      if (!has_buf(28U)) {
        return x_error_invalid_parameter;
      }
      const auto user_index = mem->Read<std::uint32_t>(buffer_ptr + 0x00U);
      const auto prop_id = mem->Read<std::uint32_t>(buffer_ptr + 0x10U);
      const auto data_size = mem->Read<std::uint32_t>(buffer_ptr + 0x14U);
      const auto data_ptr = mem->Read<std::uint32_t>(buffer_ptr + 0x18U);
      if (user_index < max_user_slots) {
        std::vector<std::uint8_t> bytes;
        if (data_size > 0U && data_size <= xgi_max_property_bytes && data_ptr != 0U &&
            detail::IsGuestRangeAccessible(*mem, data_ptr, data_size, /*require_write=*/false)) {
          bytes.resize(data_size);
          mem->CopyFromGuest(bytes.data(), data_ptr, data_size);
        }
        xam.XgiSetUserProperty(user_index, prop_id, std::move(bytes));
      }
      return x_error_success;
    }
    case xgi_msg_user_write_achievements: {
      // { uint32_t count (+0x00), uint32_t achievements_ptr (+0x04) }
      // Each XUSER_ACHIEVEMENT entry is 8 bytes: { be<uint32_t> user_index, be<uint32_t> ach_id }.
      if (!has_buf(8U)) {
        return x_error_invalid_parameter;
      }
      const auto count =
          std::min(mem->Read<std::uint32_t>(buffer_ptr + 0x00U), xgi_max_achievement_batch);
      const auto entries_ptr = mem->Read<std::uint32_t>(buffer_ptr + 0x04U);
      if (count > 0U) {
        if (entries_ptr == 0U ||
            !detail::IsGuestRangeAccessible(*mem, entries_ptr, static_cast<std::size_t>(count) * 8U,
                                            /*require_write=*/false)) {
          return x_error_invalid_parameter;
        }
        for (std::uint32_t i = 0U; i < count; ++i) {
          const std::uint32_t entry_va = entries_ptr + (i * 8U);
          const auto user_index = mem->Read<std::uint32_t>(entry_va + 0x00U);
          const auto ach_id = mem->Read<std::uint32_t>(entry_va + 0x04U);
          (void)xam.profile_manager().UnlockAchievement(user_index, ks.title_id(), ach_id);
        }
      }
      return x_error_success;
    }
    case xgi_msg_session_create: {
      // XGI_SESSION_CREATE (28 B):
      //   +0x00: uint32_t session_obj_ptr (from XamSessionRefObjByHandle, or handle)
      //   +0x04: uint32_t flags
      //   +0x08: uint32_t max_public_slots
      //   +0x0C: uint32_t max_private_slots
      //   +0x10: uint32_t user_index
      //   +0x14: uint32_t out_session_info_ptr (60-byte XSESSION_INFO)
      //   +0x18: uint32_t out_nonce_ptr (8-byte uint64_t)
      if (!has_buf(28U)) {
        return x_error_invalid_parameter;
      }
      const auto obj_ref = mem->Read<std::uint32_t>(buffer_ptr + 0x00U);
      const auto flags = mem->Read<std::uint32_t>(buffer_ptr + 0x04U);
      const auto max_public = mem->Read<std::uint32_t>(buffer_ptr + 0x08U);
      const auto max_private = mem->Read<std::uint32_t>(buffer_ptr + 0x0CU);
      const auto user_index = mem->Read<std::uint32_t>(buffer_ptr + 0x10U);
      const auto info_ptr = mem->Read<std::uint32_t>(buffer_ptr + 0x14U);
      const auto nonce_ptr = mem->Read<std::uint32_t>(buffer_ptr + 0x18U);

      ObjectRef<detail::XSessionObject> session = ResolveSessionObject(ks, obj_ref);
      const std::uint64_t nonce = xam.XgiAllocateSessionNonce();
      const auto session_info = MakeOfflineSessionInfo(nonce);
      if (session) {
        session->Configure(flags, user_index, max_public, max_private, nonce, session_info);
      } else if (obj_ref != 0U &&
                 detail::IsGuestRangeAccessible(*mem, obj_ref, sizeof(std::uint32_t),
                                                /*require_write=*/true)) {
        // Direct synthetic callers may pass an out_handle_ptr at +0x00 without calling @790 first.
        auto fresh = MakeObject<detail::XSessionObject>(&ks);
        std::uint32_t handle = x_invalid_handle_value;
        if (ks.object_table().AddHandle(fresh, &handle) != x_status_success) {
          return x_error_not_enough_memory;
        }
        fresh->SetHandle(handle);
        fresh->Configure(flags, user_index, max_public, max_private, nonce, session_info);
        mem->Write<std::uint32_t>(obj_ref, handle);
      }

      if (info_ptr != 0U && detail::IsGuestRangeAccessible(*mem, info_ptr, session_info.size(),
                                                           /*require_write=*/true)) {
        mem->CopyToGuest(info_ptr, session_info.data(), session_info.size());
      }
      if (nonce_ptr != 0U && detail::IsGuestRangeAccessible(*mem, nonce_ptr, sizeof(std::uint64_t),
                                                            /*require_write=*/true)) {
        mem->Write<std::uint64_t>(nonce_ptr, nonce);
      }
      return x_error_success;
    }
    case xgi_msg_session_delete: {
      if (!has_buf(4U)) {
        return x_error_invalid_parameter;
      }
      if (auto session = ResolveSessionObject(ks, mem->Read<std::uint32_t>(buffer_ptr + 0x00U));
          session) {
        session->MarkDeleted();
      }
      return x_error_success;
    }
    case xgi_msg_session_join: {
      // { uint32_t obj_ref (+0x00), uint32_t user_count (+0x04), ... }
      if (!has_buf(8U)) {
        return x_error_invalid_parameter;
      }
      if (auto session = ResolveSessionObject(ks, mem->Read<std::uint32_t>(buffer_ptr + 0x00U));
          session) {
        const auto count =
            std::max<std::uint32_t>(1U, mem->Read<std::uint32_t>(buffer_ptr + 0x04U));
        session->JoinMembers(count);
      }
      return x_error_success;
    }
    case xgi_msg_session_leave: {
      if (!has_buf(8U)) {
        return x_error_invalid_parameter;
      }
      if (auto session = ResolveSessionObject(ks, mem->Read<std::uint32_t>(buffer_ptr + 0x00U));
          session) {
        const auto count =
            std::max<std::uint32_t>(1U, mem->Read<std::uint32_t>(buffer_ptr + 0x04U));
        session->LeaveMembers(count);
      }
      return x_error_success;
    }
    case xgi_msg_session_start: {
      if (!has_buf(4U)) {
        return x_error_invalid_parameter;
      }
      if (auto session = ResolveSessionObject(ks, mem->Read<std::uint32_t>(buffer_ptr + 0x00U));
          session) {
        session->Start();
      }
      return x_error_success;
    }
    case xgi_msg_session_end: {
      if (!has_buf(4U)) {
        return x_error_invalid_parameter;
      }
      if (auto session = ResolveSessionObject(ks, mem->Read<std::uint32_t>(buffer_ptr + 0x00U));
          session) {
        session->End();
      }
      return x_error_success;
    }
    case xgi_msg_session_modify: {
      // { uint32_t obj_ref (+0x00), uint32_t flags (+0x04), uint32_t max_pub (+0x08),
      //   uint32_t max_priv (+0x0C) }
      if (!has_buf(16U)) {
        return x_error_invalid_parameter;
      }
      if (auto session = ResolveSessionObject(ks, mem->Read<std::uint32_t>(buffer_ptr + 0x00U));
          session) {
        session->Modify(mem->Read<std::uint32_t>(buffer_ptr + 0x04U),
                        mem->Read<std::uint32_t>(buffer_ptr + 0x08U),
                        mem->Read<std::uint32_t>(buffer_ptr + 0x0CU));
      }
      return x_error_success;
    }
    case xgi_msg_session_migrate_host: {
      // { uint32_t obj_ref (+0x00), uint32_t user_index (+0x04), ...,
      //   uint32_t out_session_info_ptr (+0x10 or +0x14) }
      if (!has_buf(20U)) {
        return x_error_invalid_parameter;
      }
      const auto obj_ref = mem->Read<std::uint32_t>(buffer_ptr + 0x00U);
      const std::uint64_t nonce = xam.XgiAllocateSessionNonce();
      const auto new_info = MakeOfflineSessionInfo(nonce);
      if (auto session = ResolveSessionObject(ks, obj_ref); session) {
        session->UpdateSessionInfo(new_info);
      }
      for (const std::uint32_t off : {0x10U, 0x14U}) {
        if (buffer_len >= off + 4U) {
          const auto info_ptr = mem->Read<std::uint32_t>(buffer_ptr + off);
          if (info_ptr != 0U && detail::IsGuestRangeAccessible(*mem, info_ptr, new_info.size(),
                                                               /*require_write=*/true)) {
            mem->CopyToGuest(info_ptr, new_info.data(), new_info.size());
            break;
          }
        }
      }
      return x_error_success;
    }
    case xgi_msg_session_get_details:
    case xgi_msg_session_get_details_ex: {
      // XGI_SESSION_GET_DETAILS (20..24 B):
      //   +0x00: uint32_t obj_ref
      //   +0x04: uint32_t buffer_size (or inout_size_ptr)
      //   +0x08: uint32_t out_details_ptr (XSESSION_LOCAL_DETAILS, >= 0x70 bytes)
      if (!has_buf(12U)) {
        return x_error_invalid_parameter;
      }
      const auto obj_ref = mem->Read<std::uint32_t>(buffer_ptr + 0x00U);
      const auto size_or_ptr = mem->Read<std::uint32_t>(buffer_ptr + 0x04U);
      const auto details_ptr = mem->Read<std::uint32_t>(buffer_ptr + 0x08U);
      std::uint32_t details_cap = size_or_ptr;
      if (size_or_ptr != 0U &&
          detail::IsGuestRangeAccessible(*mem, size_or_ptr, sizeof(std::uint32_t),
                                         /*require_write=*/true)) {
        details_cap = mem->Read<std::uint32_t>(size_or_ptr);
        constexpr std::uint32_t k_local_details_min_bytes = 0x70U;
        if (details_cap < k_local_details_min_bytes) {
          mem->Write<std::uint32_t>(size_or_ptr, k_local_details_min_bytes);
          return x_error_insufficient_buffer;
        }
        mem->Write<std::uint32_t>(size_or_ptr, k_local_details_min_bytes);
      }
      constexpr std::uint32_t k_local_details_bytes = 0x70U;
      if (details_ptr != 0U && details_cap >= k_local_details_bytes &&
          detail::IsGuestRangeAccessible(*mem, details_ptr, k_local_details_bytes,
                                         /*require_write=*/true)) {
        mem->ZeroGuest(details_ptr, k_local_details_bytes);
        if (auto session = ResolveSessionObject(ks, obj_ref); session) {
          const auto snap = session->Snapshot();
          // XSESSION_LOCAL_DETAILS layout (big-endian):
          //   +0x00 user_index, +0x04 game_type, +0x08 game_mode, +0x0C flags,
          //   +0x10 max_public_slots, +0x14 max_private_slots, +0x18 avail_public,
          //   +0x1C avail_private, +0x20 actual_member_count, +0x24 returned_member_count,
          //   +0x28 state, +0x30 nonce (u64), +0x38 XSESSION_INFO (60 B, 0x38..0x73).
          mem->Write<std::uint32_t>(details_ptr + 0x00U, snap.user_index);
          mem->Write<std::uint32_t>(details_ptr + 0x0CU, snap.flags);
          mem->Write<std::uint32_t>(details_ptr + 0x10U, snap.max_public_slots);
          mem->Write<std::uint32_t>(details_ptr + 0x14U, snap.max_private_slots);
          mem->Write<std::uint32_t>(details_ptr + 0x18U,
                                    (snap.max_public_slots > snap.member_count)
                                        ? (snap.max_public_slots - snap.member_count)
                                        : 0U);
          mem->Write<std::uint32_t>(details_ptr + 0x1CU, snap.max_private_slots);
          mem->Write<std::uint32_t>(details_ptr + 0x20U, snap.member_count);
          mem->Write<std::uint32_t>(details_ptr + 0x28U, snap.started ? 1U : 0U);
          mem->Write<std::uint64_t>(details_ptr + 0x30U, snap.nonce);
          if (details_cap >= 0x38U + snap.session_info.size() &&
              detail::IsGuestRangeAccessible(*mem, details_ptr + 0x38U, snap.session_info.size(),
                                             /*require_write=*/true)) {
            mem->CopyToGuest(details_ptr + 0x38U, snap.session_info.data(),
                             snap.session_info.size());
          }
        }
      }
      return x_error_success;
    }
    case xgi_msg_session_arbitration_register:
    case xgi_msg_session_search:
    case xgi_msg_session_flush_stats:
    case xgi_msg_session_write_stats:
    case xgi_msg_session_modify_skill:
    case xgi_msg_session_query_ext:
      return x_error_success;
    default:
      return x_error_call_not_implemented;
  }
}

// Ordinal 0x0316 (790): DWORD XamSessionCreateHandle(out_handle_ptr)
void XamSessionCreateHandle_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 0U);
  if (out_handle_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_handle_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  auto session = MakeObject<detail::XSessionObject>(&ks);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(session, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  session->SetHandle(handle);
  ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0317 (791): DWORD XamSessionRefObjByHandle(handle, out_obj_ptr)
void XamSessionRefObjByHandle_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t out_obj_ptr = ArgGuestAddr(ctx, 1U);
  if (out_obj_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_obj_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  auto* session = dynamic_cast<detail::XSessionObject*>(obj.Get());
  if (session == nullptr) {
    ReturnU32(ctx, x_error_invalid_handle);
    return;
  }
  const std::uint32_t priv_ptr = session->EnsurePrivateBuffer();
  if (priv_ptr == 0U) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }
  // Authentic Xbox 360 contract: callers release `*out_obj_ptr` via `ObDereferenceObject`.
  session->RetainPointerReference();
  ks.memory()->Write<std::uint32_t>(out_obj_ptr, priv_ptr);
  ReturnU32(ctx, x_error_success);
}

// ============================================================================
// Kinect / NUI Disconnected Ordinals (17559 Sensor Block — `[P1-KRN-03.4]`)
// ============================================================================

// Ordinal 0x0686 (1670): HRESULT XamXStudioRequest / NUI Studio Request
void XamXStudioRequest_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 1U);
  if (out_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized() &&
      detail::IsGuestRangeAccessible(*ks.memory(), out_ptr, sizeof(std::uint32_t),
                                     /*require_write=*/true)) {
    ks.memory()->Write<std::uint32_t>(out_ptr, 0U);
  }
  ReturnHResult(ctx, x_e_nui_device_not_connected);
}

// Ordinal 0x07E1 (2017): HRESULT XamNuiGetDepthCalibration / NUI System Config
void XamNuiGetDepthCalibration_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  if (out_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized() &&
      detail::IsGuestRangeAccessible(*ks.memory(), out_ptr, 16U, /*require_write=*/true)) {
    ks.memory()->ZeroGuest(out_ptr, 16U);
  }
  ReturnHResult(ctx, x_e_nui_device_not_connected);
}

// Ordinal 0x086D (2157): HRESULT XamNuiCameraTiltSetCallback
void XamNuiCameraTiltSetCallback_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnHResult(ctx, x_e_nui_device_not_connected);
}

// Ordinal 0x0885 (2181): HRESULT XamNuiGetDeviceStatus(status_ptr)
// Xbox 360 X_NUI_DEVICE_STATUS (24 bytes): dwStatus sits at +0x0C and MUST carry
// E_NUI_DEVICE_NOT_CONNECTED (0x83010001) so callers inspecting status->dwStatus never treat
// a zeroed struct as S_OK (Kinect attached).
void XamNuiGetDeviceStatus_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t status_ptr = ArgGuestAddr(ctx, 0U);
  constexpr std::uint32_t k_nui_device_status_bytes = 24U;
  if (status_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized() &&
      detail::IsGuestRangeAccessible(*ks.memory(), status_ptr, k_nui_device_status_bytes,
                                     /*require_write=*/true)) {
    ks.memory()->ZeroGuest(status_ptr, k_nui_device_status_bytes);
    ks.memory()->Write<std::uint32_t>(status_ptr + 0x0CU, x_e_nui_device_not_connected);
  }
  ReturnHResult(ctx, x_e_nui_device_not_connected);
}

// Clean-room handler for remaining 17559 NUI sensor ordinals: never report S_OK when no Kinect
// sensor is attached on macOS.
void XamNuiDeviceNotConnected_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnHResult(ctx, x_e_nui_device_not_connected);
}

// Ordinal 0x01F4 (500):
//   HRESULT XMsgInProcessCall(app_id, message, arg1, arg2)
// Synchronous in-process message dispatch to built-in XAM system apps (notably 0xFA = XMP
// background music player).
void XMsgInProcessCall_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t app_id = ArgU32(ctx, 0U);
  const std::uint32_t message = ArgU32(ctx, 1U);
  const std::uint32_t arg1 = ArgGuestAddr(ctx, 2U);

  if (app_id == x_app_id_xmp) {
    const std::uint32_t err = DispatchXmpMessage(ks, message, arg1, /*buffer_len=*/0U);
    if (err == x_error_success) {
      ReturnHResult(ctx, x_error_success);
      return;
    }
    if (err != x_error_call_not_implemented) {
      ReturnHResult(ctx, detail::ToOverlappedExtendedError(err));
      return;
    }
  } else if (app_id == x_app_id_xam) {
    if (message == xam_msg_enable_inactivity_processing) {
      // XEnableScreenSaver / inactivity processing toggle: arg1 -> uint32_t enable_flag.
      ReturnHResult(ctx, x_error_success);
      return;
    }
    if (message == detail::xam_msg_content_aggregate_enumerate) {
      ReturnHResult(ctx, detail::HandleContentAggregateEnumerateMessage(ks, arg1));
      return;
    }
    if (message == detail::xam_msg_content_aggregate_close) {
      ReturnHResult(ctx, x_error_success);
      return;
    }
  } else if (app_id == x_app_id_xlivebase || app_id == x_app_id_xgi) {
    if (message == detail::xam_msg_friends_enumerate) {
      ReturnHResult(ctx, x_e_no_more_files);
      return;
    }
    if (message == detail::xam_msg_friends_close) {
      ReturnHResult(ctx, x_error_success);
      return;
    }
  }

  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XMsgInProcessCall(app=0x{:X}, msg=0x{:08X}, arg1=0x{:08X}) -> E_NOTIMPL", app_id,
                  message, arg1);
  ReturnHResult(ctx, x_e_not_impl);
}

// Ordinal 0x01F5 (501):
//   XMsgCompleteIORequest(overlapped_ptr, status, extended_error, bytes_transferred)
void XMsgCompleteIORequest_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t status = ArgU32(ctx, 1U);
  const std::uint32_t extended_error = ArgU32(ctx, 2U);
  const std::uint32_t bytes_transferred = ArgU32(ctx, 3U);

  if (overlapped_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XMsgCompleteIORequest(ov=0x{:08X}, status=0x{:X}, ext=0x{:08X}, bytes={})",
                  overlapped_ptr, status, extended_error, bytes_transferred);
  CompleteOverlapped(ks, overlapped_ptr, status, extended_error, bytes_transferred);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01F7 (503):
//   XMsgStartIORequest(app_id, message, overlapped_ptr, buffer_ptr, buffer_len)
// Ordinal 0x01FC (508):
//   XMsgStartIORequestEx(app_id, message, overlapped_ptr, buffer_ptr, buffer_len, unknown_ptr)
void XMsgStartIORequest_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t app_id = ArgU32(ctx, 0U);
  const std::uint32_t message = ArgU32(ctx, 1U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t buffer_len = ArgU32(ctx, 4U);
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XMsgStartIORequest(app=0x{:X}, msg=0x{:08X}, ov=0x{:08X}, len={})", app_id,
                  message, overlapped_ptr, buffer_len);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "XMsgStartIORequest: unmapped or read-only overlapped_ptr 0x{:08X}",
                   overlapped_ptr);
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  std::uint32_t result_err = x_error_success;

  if (app_id == x_app_id_xmp) {
    result_err = DispatchXmpMessage(ks, message, buffer_ptr, buffer_len);
  } else if (app_id == x_app_id_xgi) {
    result_err = DispatchXgiMessage(ks, message, buffer_ptr, buffer_len);
  } else if (app_id == x_app_id_xam && message == xam_msg_content_query_volume_device_type &&
             ks.memory() != nullptr && ks.memory()->IsInitialized() && buffer_ptr != 0U &&
             buffer_len >= 0x48U &&
             detail::IsGuestRangeAccessible(*ks.memory(), buffer_ptr, 0x48U,
                                            /*require_write=*/false)) {
    // XContentQueryVolumeDeviceType (app=0xFE, msg=0x00020021):
    //   0x00..0x3F: char root_name[64]
    //   0x40:       uint32_t process_type_flag
    //   0x44:       uint32_t out_device_type_ptr (XCONTENTDEVICETYPE_HDD=1, MU=2)
    //   0x48:       uint32_t overlapped_ptr
    const std::string root_name = ReadGuestString(*ks.memory(), buffer_ptr, 64U);
    const auto out_type_ptr = ks.memory()->Read<std::uint32_t>(buffer_ptr + 0x44U);
    if (out_type_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), out_type_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      std::uint32_t device_type = storage_device_type_hdd;
      if (root_name.size() >= 2U && (root_name[0] == 'm' || root_name[0] == 'M') &&
          (root_name[1] == 'u' || root_name[1] == 'U')) {
        device_type = storage_device_type_mu;
      }
      ks.memory()->Write<std::uint32_t>(out_type_ptr, device_type);
      XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                      "XContentQueryVolumeDeviceType(root='{}') -> device_type={}", root_name,
                      device_type);
    }
  }

  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, result_err,
                       detail::ToOverlappedExtendedError(result_err), 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  if (result_err != x_error_success) {
    ReturnHResult(ctx, (result_err == x_error_call_not_implemented)
                           ? x_e_not_impl
                           : detail::ToOverlappedExtendedError(result_err));
    return;
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01F8 (504): XMsgCancelIORequest(overlapped_ptr, wait)
void XMsgCancelIORequest_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 0U);
  if (overlapped_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  if (GetXamState(ks).CancelPendingUiOverlapped(overlapped_ptr)) {
    (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);
  }
  GuestXamOverlapped ov{};
  ks.memory()->CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
  const std::uint32_t res = ov.result.Value();
  if (res == x_status_pending || res == x_error_io_pending) {
    CompleteOverlapped(ks, overlapped_ptr, x_error_cancelled,
                       detail::ToOverlappedExtendedError(x_error_cancelled), 0U);
  }
  ReturnU32(ctx, x_error_success);
}

// ============================================================================
// XCustom Guide Dynamic Action Ordinals (0x01DA..0x01DF — Halo 4 / Forza 4)
// ============================================================================

// Ordinal 0x01DA (474): XCustomSetDynamicActions(user_index, xuid, actions_ptr, action_count)
void XCustomSetDynamicActions_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01DB (475): XCustomGetLastActionPress(out_user_ptr, out_action_id_ptr, out_xuid_ptr)
void XCustomGetLastActionPress_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_user_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_action_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_xuid_ptr = ArgGuestAddr(ctx, 2U);
  if (ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (out_user_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), out_user_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(out_user_ptr, 0U);
    }
    if (out_action_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), out_action_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(out_action_ptr, 0U);
    }
    if (out_xuid_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), out_xuid_ptr, sizeof(std::uint64_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint64_t>(out_xuid_ptr, 0ULL);
    }
  }
  // No pending Xbox Guide custom gamercard action pressed in offline mode.
  ReturnU32(ctx, x_error_not_found);
}

// Ordinal 0x01DD (477): XCustomRegisterDynamicActions()
void XCustomRegisterDynamicActions_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01DE (478): XCustomUnregisterDynamicActions()
void XCustomUnregisterDynamicActions_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01DF (479): BOOL XCustomGetCurrentGamercard(out_user_index_ptr, out_xuid_ptr)
void XCustomGetCurrentGamercard_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_user_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_xuid_ptr = ArgGuestAddr(ctx, 1U);
  if (ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (out_user_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), out_user_ptr, sizeof(std::uint32_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint32_t>(out_user_ptr, 0U);
    }
    if (out_xuid_ptr != 0U &&
        detail::IsGuestRangeAccessible(*ks.memory(), out_xuid_ptr, sizeof(std::uint64_t),
                                       /*require_write=*/true)) {
      ks.memory()->Write<std::uint64_t>(out_xuid_ptr, 0ULL);
    }
  }
  // No active Xbox Guide gamercard overlay is open.
  ReturnBool(ctx, false);
}

// Ordinal 0x030C (780):
//   XamVoiceCreate(user_index, max_attached_packets, out_voice_ptr)
// Allocates a tracked 64-byte guest voice context so titles polling XamVoiceHeadsetPresent /
// XamVoiceSubmitPacket / XamVoiceClose observe a clean non-null handle with no headset attached.
void XamVoiceCreate_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t max_attached_packets = ArgU32(ctx, 1U);
  const std::uint32_t out_voice_ptr = ArgGuestAddr(ctx, 2U);

  if (out_voice_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), out_voice_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true)) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  if (user_index >= 4U && user_index != 0xFFU) {
    ks.memory()->Write<std::uint32_t>(out_voice_ptr, 0U);
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }

  const std::uint32_t voice_ctx = ks.AllocateKernelMemory(0x40U, 0x10U);
  if (voice_ctx == 0U) {
    ks.memory()->Write<std::uint32_t>(out_voice_ptr, 0U);
    ReturnHResult(ctx, x_e_out_of_memory);
    return;
  }
  ks.memory()->Write<std::uint32_t>(voice_ctx + 0x00U, user_index);
  ks.memory()->Write<std::uint32_t>(voice_ctx + 0x04U, max_attached_packets);
  GetXamState(ks).TrackVoiceContext(voice_ctx);
  ks.memory()->Write<std::uint32_t>(out_voice_ptr, voice_ctx);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x030D (781): BOOL XamVoiceHeadsetPresent(voice_ptr)
void XamVoiceHeadsetPresent_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // No Xbox 360 chat headset attached on host; return FALSE (0).
  ReturnBool(ctx, false);
}

// Ordinal 0x030E (782): HRESULT XamVoiceSubmitPacket(voice_ptr, flags, packet_ptr)
void XamVoiceSubmitPacket_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t voice_ptr = ArgGuestAddr(ctx, 0U);
  if (voice_ptr == 0U) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x030F (783): HRESULT XamVoiceClose(voice_ptr)
void XamVoiceClose_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t voice_ptr = ArgGuestAddr(ctx, 0U);
  if (voice_ptr == 0U) {
    ReturnHResult(ctx, x_e_invalid_arg);
    return;
  }
  if (GetXamState(ks).ReleaseVoiceContext(voice_ptr)) {
    ks.FreeKernelMemory(voice_ptr);
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0497 (1175): BOOL XamVoiceIsActiveProcess()
// Reports whether the current process owns an active Xbox Live voice chat session (FALSE offline).
void XamVoiceIsActiveProcess_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnBool(ctx, false);
}

// Ordinal 0x01FB (507) & 0x043B (1083): XamGetOverlappedResult / XGetOverlappedResult
void XamGetOverlappedResult_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_length_ptr = ArgGuestAddr(ctx, 1U);
  const bool wait = (ArgU32(ctx, 2U) != 0U);

  if (overlapped_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                      /*require_write=*/false)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  GuestXamOverlapped ov{};
  ks.memory()->CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
  std::uint32_t res = ov.result.Value();

  if (res == x_status_pending || res == x_error_io_pending) {
    if (!wait) {
      ReturnU32(ctx, x_error_io_incomplete);
      return;
    }
    const std::uint32_t event_handle = NormalizeEventHandle(ov.event.Value());
    bool waited_event = false;
    if (event_handle != 0U && event_handle != x_invalid_handle_value) {
      if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(event_handle); ev) {
        waited_event = true;
        (void)ev->Wait(std::nullopt, false);
        if (!detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr,
                                            sizeof(GuestXamOverlapped),
                                            /*require_write=*/false)) {
          ReturnU32(ctx, x_error_invalid_parameter);
          return;
        }
        ks.memory()->CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
        res = ov.result.Value();
      }
    }
    if (!waited_event && (res == x_status_pending || res == x_error_io_pending)) {
      if (XamState* xam = FindXamState(ks);
          xam != nullptr && xam->HasPendingUiOverlapped(overlapped_ptr)) {
        xam->WaitForPendingOverlapped(overlapped_ptr, 5000U);
        if (!detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr,
                                            sizeof(GuestXamOverlapped),
                                            /*require_write=*/false)) {
          ReturnU32(ctx, x_error_invalid_parameter);
          return;
        }
        ks.memory()->CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
        res = ov.result.Value();
      }
    }
    if (res == x_status_pending || res == x_error_io_pending) {
      ReturnU32(ctx, x_error_io_incomplete);
      return;
    }
  }

  if (out_length_ptr != 0U) {
    if (!detail::IsGuestRangeAccessible(*ks.memory(), out_length_ptr, sizeof(std::uint32_t),
                                        /*require_write=*/true)) {
      ReturnU32(ctx, x_error_invalid_parameter);
      return;
    }
    ks.memory()->Write<std::uint32_t>(out_length_ptr, ov.length.Value());
  }
  ReturnU32(ctx, res);
}

// Ordinal 0x043A (1082): XGetOverlappedExtendedError
void XGetOverlappedExtendedError_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 0U);
  if (overlapped_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_success);
    return;
  }
  if (!detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                      /*require_write=*/false)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  GuestXamOverlapped ov{};
  ks.memory()->CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
  ReturnHResult(ctx, ov.extended_error.Value());
}

// Ordinal 0x01EA (490): XamAlloc(flags, size, out_ptr)
void XamAlloc_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t flags = ArgU32(ctx, 0U);
  (void)flags;
  const std::uint32_t size = ArgU32(ctx, 1U);
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 2U);

  if (out_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  const std::size_t alloc_size = std::max<std::size_t>(size, 16U);
  const std::uint32_t addr = ks.AllocateKernelMemory(alloc_size, 16U);
  if (addr == 0U) {
    ks.memory()->Write<std::uint32_t>(out_ptr, 0U);
    ReturnHResult(ctx, x_e_out_of_memory);
    return;
  }
  ks.memory()->Write<std::uint32_t>(out_ptr, addr);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01EC (492): XamFree(guest_ptr)
void XamFree_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t guest_ptr = ArgGuestAddr(ctx, 0U);
  if (guest_ptr != 0U) {
    ks.FreeKernelMemory(guest_ptr);
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0282 (642): XamGetSystemVersion()
void XamGetSystemVersion_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // Standard retail kernel/dashboard version 2.0.17559.0 encoded as Xbox 360 version word:
  // (major << 28) | (minor << 24) | (build << 8) | qfe = 0x20449700U.
  ReturnU32(ctx, (2U << 28U) | (0U << 24U) | (17559U << 8U) | 0U);
}

// Ordinal 0x0280 (640): XamGetExecutionId(out_exec_id_ptr)
void XamGetExecutionId_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_ptr = ArgGuestAddr(ctx, 0U);
  if (out_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  XamState& xam = GetXamState(ks);
  std::uint32_t exec_addr = xam.cached_execution_id_guest_ptr();
  if (exec_addr == 0U) {
    exec_addr = ks.AllocateKernelMemory(sizeof(Xex2RawExecutionInfo), 16U);
    if (exec_addr == 0U) {
      ReturnHResult(ctx, x_e_out_of_memory);
      return;
    }
    xam.set_cached_execution_id_guest_ptr(exec_addr);
  }

  Xex2RawExecutionInfo raw{};
  if (const XexModule* mod = ks.executable_module();
      mod != nullptr && mod->headers().execution_info.has_value()) {
    const Xex2ExecutionInfo& src = *mod->headers().execution_info;
    raw.media_id = src.media_id;
    raw.version = src.version.raw;
    raw.base_version = src.base_version.raw;
    raw.title_id = src.title_id;
    raw.platform = src.platform;
    raw.executable_type = src.executable_type;
    raw.disc_number = src.disc_number;
    raw.disc_count = src.disc_count;
    raw.savegame_id = src.savegame_id;
  } else {
    raw.media_id = ks.media_id();
    raw.version = 0x00000001U;
    raw.base_version = 0x00000001U;
    raw.title_id = ks.title_id();
    raw.platform = 0U;
    raw.executable_type = 0U;
    raw.disc_number = 1U;
    raw.disc_count = 1U;
    raw.savegame_id = ks.title_id();
  }

  ks.memory()->CopyToGuest(exec_addr, &raw, sizeof(raw));
  ks.memory()->Write<std::uint32_t>(out_ptr, exec_addr);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x03CA (970): XGetAudioFlags()
void XGetAudioFlags_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // Stereo + Dolby Digital (AC3) enabled (matches XCONFIG_USER_AUDIO_FLAGS = 0x00010001).
  ReturnU32(ctx, 0x00010001U);
}

// Ordinal 0x03CB (971): XGetAVPack()
void XGetAVPack_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // Report HDTV / HDMI AV pack connected (0x00030000 = XC_VIDEO_AV_PACK_HDTV / HDMI).
  ReturnU32(ctx, 0x00030000U);
}

// Ordinal 0x03CC (972): XGetGameRegion()
void XGetGameRegion_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // North America / NTSC-U (0x00FF, matching ExConsoleGameRegion).
  ReturnU32(ctx, 0x000000FFU);
}

// Ordinal 0x03CF (975): XGetVideoFlags()
void XGetVideoFlags_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // Widescreen + 720p HDTV enabled (0x00050000).
  ReturnU32(ctx, 0x00050000U);
}

// Ordinal 0x03D0 (976): XGetVideoStandard()
void XGetVideoStandard_Shim(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  // NTSC-M (1).
  ReturnU32(ctx, 1U);
}

// Ordinal 0x03D1 (977): XGetVideoMode(XVIDEO_MODE* mode)
void XGetVideoMode_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  xboxkrnl::VdQueryVideoMode(ks, ctx);
}

// Ordinal 0x03CE (974) & 0x04A9 (1193): XapipGetLocale / XamGetLocale
void XamGetLocale_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, GetXamState(ks).locale());
}

// Ordinal 0x05D7 (1495): XGetLocale() -> XC_LOCALE_* (e.g. 36 / 0x24 = XC_LOCALE_UNITED_STATES)
void XGetLocale_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, GetXamState(ks).system_locale());
}

// Ordinal 0x03CD (973) & 0x03D2 (978): XGetLanguage / XamGetLanguage
void XamGetLanguage_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, GetXamState(ks).language());
}

// Ordinal 0x01CF (463): XamGetCurrentTitleId()
void XamGetCurrentTitleId_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  ReturnU32(ctx, ks.title_id());
}

// Ordinal 0x01A6 (422): XamLoaderSetLaunchData(data_ptr, data_size)
void XamLoaderSetLaunchData_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t data_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t data_size = ArgU32(ctx, 1U);

  if (data_size == 0U || data_ptr == 0U) {
    GetXamState(ks).SetLaunchData({});
    ReturnU32(ctx, x_error_success);
    return;
  }
  if (ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const std::uint32_t clamped = std::min(data_size, 1024U * 1024U);
  std::vector<std::uint8_t> bytes(clamped);
  ks.memory()->CopyFromGuest(bytes.data(), data_ptr, clamped);
  GetXamState(ks).SetLaunchData(std::move(bytes));
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01A7 (423): XamLoaderGetLaunchDataSize(out_size_ptr)
void XamLoaderGetLaunchDataSize_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t out_size_ptr = ArgGuestAddr(ctx, 0U);
  if (out_size_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  const std::vector<std::uint8_t> data = GetXamState(ks).GetLaunchData();
  ks.memory()->Write<std::uint32_t>(out_size_ptr, static_cast<std::uint32_t>(data.size()));
  ReturnU32(ctx, data.empty() ? x_error_not_found : x_error_success);
}

// Ordinal 0x01A8 (424): XamLoaderGetLaunchData(buffer_ptr, buffer_size)
void XamLoaderGetLaunchData_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t buffer_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t buffer_size = ArgU32(ctx, 1U);
  if (buffer_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  const std::vector<std::uint8_t> data = GetXamState(ks).GetLaunchData();
  if (data.empty()) {
    ReturnU32(ctx, x_error_not_found);
    return;
  }
  const std::size_t copy_len = std::min<std::size_t>(buffer_size, data.size());
  if (copy_len > 0U) {
    ks.memory()->CopyToGuest(buffer_ptr, data.data(), copy_len);
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01A4 (420): XamLoaderLaunchTitle(raw_name_ptr, flags)
void XamLoaderLaunchTitle_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);

  LaunchTitleRequest req{};
  req.flags = flags;
  req.requested = true;
  if (name_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    req.target_path = ReadGuestString(*ks.memory(), name_ptr, 512U);
  }
  XELLO_LOG_INFO(base::LogCategory::kKernel, "XamLoaderLaunchTitle('{}', flags=0x{:X})",
                 req.target_path, flags);
  GetXamState(ks).RecordLaunchTitleRequest(std::move(req));
  ks.RequestTitleTermination(0U);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01A5 (421): XamLoaderLaunchTitleEx(raw_name_ptr, mount_path_ptr, cmdline_ptr, flags)
void XamLoaderLaunchTitleEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t name_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t mount_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t cmdline_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t flags = ArgU32(ctx, 3U);

  LaunchTitleRequest req{};
  req.flags = flags;
  req.requested = true;
  if (ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (name_ptr != 0U) {
      req.target_path = ReadGuestString(*ks.memory(), name_ptr, 512U);
    }
    if (mount_ptr != 0U) {
      req.mount_path = ReadGuestString(*ks.memory(), mount_ptr, 512U);
    }
    if (cmdline_ptr != 0U) {
      req.command_line = ReadGuestString(*ks.memory(), cmdline_ptr, 1024U);
    }
  }
  XELLO_LOG_INFO(base::LogCategory::kKernel,
                 "XamLoaderLaunchTitleEx('{}', mount='{}', flags=0x{:X})", req.target_path,
                 req.mount_path, flags);
  GetXamState(ks).RecordLaunchTitleRequest(std::move(req));
  ks.RequestTitleTermination(0U);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01A9 (425): XamLoaderTerminateTitle()
void XamLoaderTerminateTitle_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  XELLO_LOG_INFO(base::LogCategory::kKernel, "XamLoaderTerminateTitle()");
  ks.RequestTitleTermination(0U);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01AF (431): XamTaskSchedule(callback_ptr, param_ptr, attributes_ptr, out_handle_ptr)
void XamTaskSchedule_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t callback_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t param_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 3U);

  auto task = MakeObject<detail::XamTaskObject>(&ks, callback_ptr, param_ptr);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(task, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }

  if (out_handle_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    ks.memory()->Write<std::uint32_t>(out_handle_ptr, handle);
  }
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamTaskSchedule(cb=0x{:08X}, param=0x{:08X}) -> handle=0x{:08X}", callback_ptr,
                  param_ptr, handle);
  if (callback_ptr != 0U && ks.a64_backend() != nullptr) {
    if (const auto pool = GetOrCreateXamTaskPool(ks); pool) {
      (void)pool->Enqueue(XamTaskWorkerPool::TaskItem{
          .callback = callback_ptr,
          .arg1 = param_ptr,
          .arg2 = handle,
          .arg3 = 0U,
          .arg4 = 0U,
          .task_obj = task,
      });
    }
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01B1 (433): XamTaskCloseHandle(task_handle)
void XamTaskCloseHandle_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  if (ObjectRef<XObject> obj = ks.object_table().LookupObject(handle); obj) {
    if (auto* task = dynamic_cast<detail::XamTaskObject*>(obj.Get()); task != nullptr) {
      task->RequestCancel();
    }
  }
  const std::uint32_t status = ks.object_table().RemoveHandle(handle);
  ReturnU32(ctx, (status == x_status_success) ? x_error_success : x_error_invalid_handle);
}

// Ordinal 0x01B2 (434): XamTaskCancel(task_handle)
void XamTaskCancel_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
  auto* task = dynamic_cast<detail::XamTaskObject*>(obj.Get());
  if (task == nullptr) {
    ReturnU32(ctx, x_error_invalid_handle);
    return;
  }
  task->RequestCancel();
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01B3 (435): XamTaskShouldExit(task_handle)
void XamTaskShouldExit_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  bool should_exit = ks.IsTitleTerminationRequested() || ks.IsShuttingDown();
  if (!should_exit && handle != 0U && handle != x_invalid_handle_value) {
    if (ObjectRef<XObject> obj = ks.object_table().LookupObject(handle); obj) {
      if (const auto* task = dynamic_cast<const detail::XamTaskObject*>(obj.Get());
          task != nullptr) {
        should_exit = task->IsCancelled();
      }
    }
  }
  ReturnBool(ctx, should_exit);
}

}  // namespace

// ============================================================================
// XamState Implementation
// ============================================================================

XamState::XamState(KernelState* kernel_state, const XamConfig& config)
    : kernel_state_(kernel_state),
      profile_manager_(kernel_state, config.profile_root),
      content_manager_(kernel_state, (kernel_state != nullptr) ? kernel_state->vfs() : nullptr,
                       config.content_root),
      ui_callback_(config.ui_callback),
      async_ui_hub_(std::make_shared<AsyncUiHub>()),
      language_(config.language),
      locale_(config.locale),
      system_locale_(config.system_locale) {
  async_ui_hub_->kernel_state = kernel_state;
  // Only override the dynamic `xam.license_mask` CVar when the caller specified a custom mask.
  if (config.license_mask != default_offline_license_mask) {
    content_manager_.SetLicenseMask(config.license_mask);
  }
  for (const std::filesystem::path& dlc_dir : config.dlc_search_dirs) {
    (void)content_manager_.RegisterDlcSearchDirectory(dlc_dir);
  }
  if (!config.optional_system_update_dir.empty() && kernel_state != nullptr &&
      kernel_state->vfs() != nullptr) {
    optional_system_assets_ =
        MountOptionalSystemAssets(*kernel_state->vfs(), config.optional_system_update_dir);
  }
}

XamState::~XamState() {
  Shutdown();
}

void XamState::Shutdown() {
  if (shut_down_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }
  if (async_ui_hub_) {
    std::vector<AsyncUiHub::PendingItem> pending_to_cancel;
    {
      std::scoped_lock lock(async_ui_hub_->mutex);
      async_ui_hub_->shut_down = true;
      async_ui_hub_->kernel_state = nullptr;
      ++async_ui_hub_->completion_epoch;
      pending_to_cancel.swap(async_ui_hub_->pending);
    }
    async_ui_hub_->completed_cv.notify_all();
    for (const auto& item : pending_to_cancel) {
      if (item.timer) {
        (void)item.timer->Cancel();
      }
    }
  }
  std::shared_ptr<XamTaskWorkerPool> task_pool;
  {
    std::scoped_lock lock(XamRegistryMutex());
    if (const auto it = XamTaskPoolRegistry().find(this); it != XamTaskPoolRegistry().end()) {
      task_pool = std::move(it->second);
      XamTaskPoolRegistry().erase(it);
    }
  }
  if (task_pool) {
    task_pool->Shutdown();
  }
  std::unordered_map<std::uint32_t, OpenCacheHandleInfo> leaked_cache_handles;
  {
    std::scoped_lock lock(mutex_);
    voice_contexts_.clear();
    leaked_cache_handles.swap(cache_state_.open_handles);
    cache_state_ = CacheRuntimeState{};
    avatar_state_ = AvatarRuntimeState{};
    xmp_state_ = XmpRuntimeState{};
    xgi_state_ = XgiRuntimeState{};
  }
  if (kernel_state_ != nullptr) {
    for (const auto& [handle, info] : leaked_cache_handles) {
      (void)info;
      (void)kernel_state_->object_table().RemoveHandle(handle);
    }
  }
  content_manager_.Shutdown();
}

std::uint32_t XamState::XmpGetPlaybackState() const noexcept {
  std::scoped_lock lock(mutex_);
  return xmp_state_.playback_state;
}

void XamState::XmpSetPlaybackState(std::uint32_t state) noexcept {
  std::scoped_lock lock(mutex_);
  xmp_state_.playback_state = state;
}

std::uint32_t XamState::XmpGetPlaybackController() const noexcept {
  std::scoped_lock lock(mutex_);
  return xmp_state_.playback_controller;
}

void XamState::XmpSetPlaybackController(std::uint32_t controller) noexcept {
  std::scoped_lock lock(mutex_);
  xmp_state_.playback_controller = controller;
}

void XamState::XmpSetPlaybackBehavior(std::uint32_t behavior) noexcept {
  std::scoped_lock lock(mutex_);
  xmp_state_.playback_behavior = behavior;
}

float XamState::XmpGetVolume() const noexcept {
  std::scoped_lock lock(mutex_);
  return xmp_state_.volume;
}

void XamState::XmpSetVolume(float volume) noexcept {
  std::scoped_lock lock(mutex_);
  if (volume >= 0.0F && volume <= 1.0F) {
    xmp_state_.volume = volume;
  } else if (volume < 0.0F) {
    xmp_state_.volume = 0.0F;
  } else if (volume > 1.0F) {
    xmp_state_.volume = 1.0F;
  }
}

std::uint32_t XamState::XmpCreatePlaylist() {
  std::scoped_lock lock(mutex_);
  std::uint32_t handle = xmp_state_.next_playlist_handle++;
  if (handle == 0U) {
    handle = xmp_state_.next_playlist_handle++;
  }
  xmp_state_.playlist_handles.insert(handle);
  return handle;
}

bool XamState::XmpDeletePlaylist(std::uint32_t playlist_handle) {
  std::scoped_lock lock(mutex_);
  return xmp_state_.playlist_handles.erase(playlist_handle) > 0U;
}

bool XamState::XmpHasPlaylist(std::uint32_t playlist_handle) const {
  std::scoped_lock lock(mutex_);
  return xmp_state_.playlist_handles.contains(playlist_handle);
}

std::uint64_t XamState::XgiAllocateSessionNonce() noexcept {
  std::scoped_lock lock(mutex_);
  return xgi_state_.next_session_nonce++;
}

void XamState::XgiSetUserContext(std::uint32_t user_index, std::uint32_t context_id,
                                 std::uint32_t value) {
  if (user_index >= max_user_slots) {
    return;
  }
  std::scoped_lock lock(mutex_);
  xgi_state_.user_contexts[user_index][context_id] = value;
}

std::optional<std::uint32_t> XamState::XgiGetUserContext(std::uint32_t user_index,
                                                         std::uint32_t context_id) const {
  if (user_index >= max_user_slots) {
    return std::nullopt;
  }
  std::scoped_lock lock(mutex_);
  const auto& map = xgi_state_.user_contexts[user_index];
  if (const auto it = map.find(context_id); it != map.end()) {
    return it->second;
  }
  return std::nullopt;
}

void XamState::XgiSetUserProperty(std::uint32_t user_index, std::uint32_t property_id,
                                  std::vector<std::uint8_t> data) {
  if (user_index >= max_user_slots) {
    return;
  }
  std::scoped_lock lock(mutex_);
  xgi_state_.user_properties[user_index][property_id] = std::move(data);
}

std::optional<std::vector<std::uint8_t>> XamState::XgiGetUserProperty(
    std::uint32_t user_index, std::uint32_t property_id) const {
  if (user_index >= max_user_slots) {
    return std::nullopt;
  }
  std::scoped_lock lock(mutex_);
  const auto& map = xgi_state_.user_properties[user_index];
  if (const auto it = map.find(property_id); it != map.end()) {
    return it->second;
  }
  return std::nullopt;
}

void XamState::InitializeAvatar(std::uint32_t coordinate_system, std::uint32_t flags) noexcept {
  std::scoped_lock lock(mutex_);
  avatar_state_.initialized = true;
  avatar_state_.coordinate_system = coordinate_system;
  avatar_state_.init_flags = flags;
}

void XamState::ShutdownAvatar() noexcept {
  std::scoped_lock lock(mutex_);
  avatar_state_.initialized = false;
  avatar_state_.coordinate_system = 0U;
  avatar_state_.init_flags = 0U;
  avatar_state_.custom_asset_count = 0U;
}

bool XamState::IsAvatarInitialized() const noexcept {
  std::scoped_lock lock(mutex_);
  return avatar_state_.initialized;
}

void XamState::SetAvatarManifest(
    std::uint32_t user_index,
    const std::array<std::uint8_t, avatar_metadata_bytes>& manifest) noexcept {
  if (user_index >= max_user_slots) {
    return;
  }
  std::scoped_lock lock(mutex_);
  avatar_state_.user_manifests[user_index] = manifest;
  avatar_state_.has_custom_manifest[user_index] = true;
}

bool XamState::TryGetAvatarManifest(
    std::uint32_t user_index,
    std::array<std::uint8_t, avatar_metadata_bytes>* out_manifest) const noexcept {
  if (user_index >= max_user_slots || out_manifest == nullptr) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  if (!avatar_state_.has_custom_manifest[user_index]) {
    return false;
  }
  *out_manifest = avatar_state_.user_manifests[user_index];
  return true;
}

std::uint32_t XamState::IncrementAvatarCustomAssetCount() noexcept {
  std::scoped_lock lock(mutex_);
  return ++avatar_state_.custom_asset_count;
}

std::uint32_t XamState::NextAvatarRandomSequence() noexcept {
  std::scoped_lock lock(mutex_);
  return ++avatar_state_.random_counter;
}

void XamState::TrackVoiceContext(std::uint32_t guest_ptr) {
  if (guest_ptr == 0U) {
    return;
  }
  std::scoped_lock lock(mutex_);
  if (std::ranges::find(voice_contexts_, guest_ptr) == voice_contexts_.end()) {
    voice_contexts_.push_back(guest_ptr);
  }
}

bool XamState::ReleaseVoiceContext(std::uint32_t guest_ptr) {
  if (guest_ptr == 0U) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  return std::erase(voice_contexts_, guest_ptr) > 0U;
}

bool XamState::HasVoiceContext(std::uint32_t guest_ptr) const {
  if (guest_ptr == 0U) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  return std::ranges::find(voice_contexts_, guest_ptr) != voice_contexts_.end();
}

void XamState::TrackCacheHandle(std::uint32_t handle, std::uint32_t file_type, std::uint64_t key) {
  if (handle == 0U || handle == x_invalid_handle_value) {
    return;
  }
  std::scoped_lock lock(mutex_);
  cache_state_.open_handles[handle] = OpenCacheHandleInfo{
      .file_type = file_type,
      .key = key,
  };
  cache_state_.entries_by_type[file_type].insert(key);
}

bool XamState::UntrackCacheHandle(std::uint32_t handle, bool remove_cached_entry) {
  if (handle == 0U || handle == x_invalid_handle_value) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  const auto it = cache_state_.open_handles.find(handle);
  if (it == cache_state_.open_handles.end()) {
    return false;
  }
  const OpenCacheHandleInfo info = it->second;
  cache_state_.open_handles.erase(it);
  if (remove_cached_entry) {
    const bool still_pinned =
        std::ranges::any_of(cache_state_.open_handles, [&info](const auto& kv) {
          return kv.second.file_type == info.file_type && kv.second.key == info.key;
        });
    if (!still_pinned) {
      if (const auto type_it = cache_state_.entries_by_type.find(info.file_type);
          type_it != cache_state_.entries_by_type.end()) {
        type_it->second.erase(info.key);
        if (type_it->second.empty()) {
          cache_state_.entries_by_type.erase(type_it);
        }
      }
    }
  }
  return true;
}

bool XamState::HasOpenCacheHandle(std::uint32_t handle) const {
  if (handle == 0U || handle == x_invalid_handle_value) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  return cache_state_.open_handles.contains(handle);
}

std::size_t XamState::OpenCacheHandleCount() const {
  std::scoped_lock lock(mutex_);
  return cache_state_.open_handles.size();
}

std::size_t XamState::CachedEntryCount(std::uint32_t file_type) const {
  std::scoped_lock lock(mutex_);
  if (file_type == 0U) {
    std::size_t total = 0U;
    for (const auto& [type, keys] : cache_state_.entries_by_type) {
      (void)type;
      total += keys.size();
    }
    return total;
  }
  const auto it = cache_state_.entries_by_type.find(file_type);
  return (it != cache_state_.entries_by_type.end()) ? it->second.size() : 0U;
}

std::size_t XamState::ResetCacheEntries(std::uint32_t file_type) {
  std::scoped_lock lock(mutex_);
  ++cache_state_.reset_count;
  std::size_t removed = 0U;
  auto prune_type = [&](std::uint32_t target_type, std::unordered_set<std::uint64_t>& keys) {
    for (auto key_it = keys.begin(); key_it != keys.end();) {
      const std::uint64_t key = *key_it;
      const bool pinned =
          std::ranges::any_of(cache_state_.open_handles, [target_type, key](const auto& kv) {
            return kv.second.file_type == target_type && kv.second.key == key;
          });
      if (!pinned) {
        key_it = keys.erase(key_it);
        ++removed;
      } else {
        ++key_it;
      }
    }
  };
  if (file_type == 0U) {
    for (auto type_it = cache_state_.entries_by_type.begin();
         type_it != cache_state_.entries_by_type.end();) {
      prune_type(type_it->first, type_it->second);
      if (type_it->second.empty()) {
        type_it = cache_state_.entries_by_type.erase(type_it);
      } else {
        ++type_it;
      }
    }
  } else if (const auto type_it = cache_state_.entries_by_type.find(file_type);
             type_it != cache_state_.entries_by_type.end()) {
    prune_type(file_type, type_it->second);
    if (type_it->second.empty()) {
      cache_state_.entries_by_type.erase(type_it);
    }
  }
  return removed;
}

std::uint32_t XamState::cache_reset_count() const noexcept {
  std::scoped_lock lock(mutex_);
  return cache_state_.reset_count;
}

void XamState::SetUiCallback(UiDialogCallback callback) {
  std::scoped_lock lock(mutex_);
  ui_callback_ = std::move(callback);
}

bool XamState::HasCustomUiCallback() const noexcept {
  std::scoped_lock lock(mutex_);
  return static_cast<bool>(ui_callback_);
}

UiDialogResponse XamState::DispatchUiDialog(const UiDialogRequest& request) const {
  UiDialogCallback cb;
  {
    std::scoped_lock lock(mutex_);
    cb = ui_callback_;
  }
  if (cb) {
    return cb(request);
  }

  // Headless auto-dismiss fallback producing valid deterministic responses.
  UiDialogResponse resp{};
  resp.result_code = x_error_success;
  resp.selected_device_id = storage_device_id_hdd;
  if (request.kind == UiDialogKind::kMessageBox) {
    if (!request.buttons.empty()) {
      resp.selected_button = std::min<std::uint32_t>(
          request.focus_button, static_cast<std::uint32_t>(request.buttons.size() - 1U));
    } else {
      resp.selected_button = request.focus_button;
    }
  } else if (request.kind == UiDialogKind::kKeyboard) {
    resp.text_result =
        request.default_input.empty() ? std::string(default_gamertag) : request.default_input;
  }
  return resp;
}

void XamState::SetLaunchData(std::vector<std::uint8_t> data) {
  std::scoped_lock lock(mutex_);
  launch_data_ = std::move(data);
}

std::vector<std::uint8_t> XamState::GetLaunchData() const {
  std::scoped_lock lock(mutex_);
  return launch_data_;
}

void XamState::RecordLaunchTitleRequest(LaunchTitleRequest request) {
  std::scoped_lock lock(mutex_);
  launch_title_request_ = std::move(request);
}

LaunchTitleRequest XamState::GetLaunchTitleRequest() const {
  std::scoped_lock lock(mutex_);
  return launch_title_request_;
}

void XamState::ClearLaunchTitleRequest() {
  std::scoped_lock lock(mutex_);
  launch_title_request_ = LaunchTitleRequest{};
}

bool XamState::ShouldBroadcastSigninChanged(std::uint32_t signed_in_mask) noexcept {
  std::scoped_lock lock(mutex_);
  if (!has_announced_signin_mask_ || announced_signin_mask_ != signed_in_mask) {
    has_announced_signin_mask_ = true;
    announced_signin_mask_ = signed_in_mask;
    return true;
  }
  return false;
}

bool XamState::ShouldBroadcastStorageChanged(std::uint32_t device_id) noexcept {
  std::scoped_lock lock(mutex_);
  if (!has_announced_storage_device_ || announced_storage_device_id_ != device_id) {
    has_announced_storage_device_ = true;
    announced_storage_device_id_ = device_id;
    return true;
  }
  return false;
}

void XamState::ScheduleDeferredUiCompletion(std::uint32_t overlapped_guest_ptr,
                                            std::uint32_t delay_ms,
                                            std::function<void(KernelState&)> on_complete) {
  if (!on_complete || kernel_state_ == nullptr || !async_ui_hub_ ||
      shut_down_.load(std::memory_order_acquire) || kernel_state_->IsShuttingDown() ||
      kernel_state_->IsTitleTerminationRequested()) {
    return;
  }
  if (!kernel_state_->timer_wheel().IsRunning()) {
    kernel_state_->timer_wheel().Start();
  }

  auto timer = MakeObject<XTimer>(kernel_state_);
  (void)timer->Initialize(TimerType::kNotificationTimer, &kernel_state_->timer_wheel());

  std::uint64_t item_id = 0U;
  std::vector<ObjectRef<XTimer>> replaced_timers;
  {
    std::scoped_lock lock(async_ui_hub_->mutex);
    if (async_ui_hub_->shut_down || async_ui_hub_->kernel_state == nullptr) {
      return;
    }
    if (overlapped_guest_ptr != 0U) {
      for (auto it = async_ui_hub_->pending.begin(); it != async_ui_hub_->pending.end();) {
        if (it->overlapped_ptr == overlapped_guest_ptr) {
          replaced_timers.push_back(std::move(it->timer));
          it = async_ui_hub_->pending.erase(it);
        } else {
          ++it;
        }
      }
    }
    item_id = async_ui_hub_->next_id++;
    async_ui_hub_->pending.push_back(AsyncUiHub::PendingItem{
        .id = item_id,
        .overlapped_ptr = overlapped_guest_ptr,
        .timer = timer,
    });
  }
  for (const auto& old_t : replaced_timers) {
    if (old_t) {
      (void)old_t->Cancel();
    }
  }

  const std::shared_ptr<AsyncUiHub> hub = async_ui_hub_;
  timer->SetHostCallback([hub, item_id, cb = std::move(on_complete)]() {
    KernelState* live_ks = nullptr;
    {
      std::scoped_lock lock(hub->mutex);
      if (hub->shut_down || hub->kernel_state == nullptr) {
        return;
      }
      const auto it = std::ranges::find_if(
          hub->pending, [item_id](const AsyncUiHub::PendingItem& p) { return p.id == item_id; });
      if (it == hub->pending.end()) {
        return;
      }
      live_ks = hub->kernel_state;
      hub->pending.erase(it);
    }
    if (live_ks != nullptr && !live_ks->IsShuttingDown() &&
        !live_ks->IsTitleTerminationRequested()) {
      cb(*live_ks);
    }
  });

  const std::int64_t rel_100ns = -static_cast<std::int64_t>(std::max(1U, delay_ms)) * 10'000LL;
  (void)timer->SetTimer(rel_100ns, 0U);
}

bool XamState::CancelPendingUiOverlapped(std::uint32_t overlapped_guest_ptr) {
  if (overlapped_guest_ptr == 0U || !async_ui_hub_) {
    return false;
  }
  std::vector<ObjectRef<XTimer>> cancelled;
  {
    std::scoped_lock lock(async_ui_hub_->mutex);
    for (auto it = async_ui_hub_->pending.begin(); it != async_ui_hub_->pending.end();) {
      if (it->overlapped_ptr == overlapped_guest_ptr) {
        cancelled.push_back(std::move(it->timer));
        it = async_ui_hub_->pending.erase(it);
      } else {
        ++it;
      }
    }
    if (!cancelled.empty()) {
      ++async_ui_hub_->completion_epoch;
    }
  }
  if (!cancelled.empty()) {
    async_ui_hub_->completed_cv.notify_all();
  }
  for (const auto& t : cancelled) {
    if (t) {
      (void)t->Cancel();
    }
  }
  return !cancelled.empty();
}

bool XamState::HasPendingUiOverlapped(std::uint32_t overlapped_guest_ptr) const {
  if (overlapped_guest_ptr == 0U || !async_ui_hub_) {
    return false;
  }
  std::scoped_lock lock(async_ui_hub_->mutex);
  if (async_ui_hub_->shut_down) {
    return false;
  }
  return std::ranges::any_of(async_ui_hub_->pending,
                             [overlapped_guest_ptr](const AsyncUiHub::PendingItem& item) {
                               return item.overlapped_ptr == overlapped_guest_ptr;
                             });
}

bool XamState::IsSystemUiActive() const noexcept {
  if (!async_ui_hub_) {
    return false;
  }
  std::scoped_lock lock(async_ui_hub_->mutex);
  return !async_ui_hub_->shut_down && !async_ui_hub_->pending.empty();
}

void XamState::NotifyOverlappedCompleted() noexcept {
  if (!async_ui_hub_) {
    return;
  }
  {
    std::scoped_lock lock(async_ui_hub_->mutex);
    ++async_ui_hub_->completion_epoch;
  }
  async_ui_hub_->completed_cv.notify_all();
}

void XamState::WaitForPendingOverlapped(std::uint32_t overlapped_guest_ptr,
                                        std::uint32_t timeout_ms) {
  if (overlapped_guest_ptr == 0U || !async_ui_hub_ || kernel_state_ == nullptr ||
      kernel_state_->memory() == nullptr) {
    return;
  }
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(std::max(1U, timeout_ms));
  std::unique_lock lock(async_ui_hub_->mutex);
  while (!async_ui_hub_->shut_down && !kernel_state_->IsShuttingDown() &&
         !kernel_state_->IsTitleTerminationRequested()) {
    if (detail::IsGuestRangeAccessible(*kernel_state_->memory(), overlapped_guest_ptr,
                                       sizeof(GuestXamOverlapped), /*require_write=*/false)) {
      GuestXamOverlapped ov{};
      kernel_state_->memory()->CopyFromGuest(&ov, overlapped_guest_ptr, sizeof(ov));
      const std::uint32_t res = ov.result.Value();
      if (res != x_status_pending && res != x_error_io_pending) {
        return;
      }
    } else {
      return;
    }
    const std::uint64_t seen_epoch = async_ui_hub_->completion_epoch;
    if (std::chrono::steady_clock::now() >= deadline) {
      return;
    }
    (void)async_ui_hub_->completed_cv.wait_until(lock, deadline, [&]() {
      return async_ui_hub_->shut_down || async_ui_hub_->completion_epoch != seen_epoch;
    });
  }
}

// ============================================================================
// Top-Level XAM Registry, Overlapped Helper & Registration
// ============================================================================

bool BeginOverlapped(KernelState& ks, std::uint32_t overlapped_guest_ptr) {
  if (overlapped_guest_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    return false;
  }
  if (!detail::IsGuestRangeAccessible(*ks.memory(), overlapped_guest_ptr,
                                      sizeof(GuestXamOverlapped),
                                      /*require_write=*/true)) {
    return false;
  }
  GuestXamOverlapped ov{};
  ks.memory()->CopyFromGuest(&ov, overlapped_guest_ptr, sizeof(ov));
  ov.result = x_error_io_pending;
  ov.length = 0U;
  ov.extended_error = 0U;
  ks.memory()->CopyToGuest(overlapped_guest_ptr, &ov, sizeof(ov));
  std::atomic_thread_fence(std::memory_order_release);

  const std::uint32_t event_handle = NormalizeEventHandle(ov.event.Value());
  if (event_handle != 0U && event_handle != x_invalid_handle_value) {
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(event_handle); ev) {
      (void)ev->Reset();
    }
  }
  return true;
}

void CompleteOverlapped(KernelState& ks, std::uint32_t overlapped_guest_ptr, std::uint32_t result,
                        std::uint32_t extended_error, std::uint32_t length,
                        std::uint32_t submitting_thread_id) {
  if (overlapped_guest_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    return;
  }
  if (!detail::IsGuestRangeAccessible(*ks.memory(), overlapped_guest_ptr,
                                      sizeof(GuestXamOverlapped),
                                      /*require_write=*/true)) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "CompleteOverlapped: ignoring unmapped or read-only guest ptr 0x{:08X}",
                   overlapped_guest_ptr);
    return;
  }

  GuestXamOverlapped ov{};
  ks.memory()->CopyFromGuest(&ov, overlapped_guest_ptr, sizeof(ov));
  ov.result = result;
  ov.length = length;
  ov.extended_error = extended_error;
  ks.memory()->CopyToGuest(overlapped_guest_ptr, &ov, sizeof(ov));
  std::atomic_thread_fence(std::memory_order_release);

  const std::uint32_t event_handle = NormalizeEventHandle(ov.event.Value());
  if (event_handle != 0U && event_handle != x_invalid_handle_value) {
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(event_handle); ev) {
      (void)ev->Set();
    }
  }

  if (XamState* xam = FindXamState(ks); xam != nullptr) {
    xam->NotifyOverlappedCompleted();
  }

  const std::uint32_t completion_routine = ov.completion_routine.Value() & ~1U;
  const std::uint32_t completion_context = ov.completion_context.Value();
  if (completion_routine != 0U && ks.a64_backend() != nullptr) {
    ObjectRef<XThread> target_thread;
    if (submitting_thread_id != 0U) {
      target_thread = ks.GetThreadById(submitting_thread_id);
    } else if (XThread* cur = XThread::GetCurrentThread(); cur != nullptr) {
      target_thread = RetainObject(cur);
    }
    if (target_thread && !target_thread->is_terminated()) {
      // Queue PXOVERLAPPED_COMPLETION_ROUTINE(dwErrorCode, dwNumberOfBytesTransferred,
      // pCompletionContext) as a user APC on the submitting XThread.
      target_thread->EnqueueApc(completion_routine, result, length, completion_context);
    } else if (const auto pool = GetOrCreateXamTaskPool(ks); pool) {
      // Non-XThread fallback: dispatch on PASSIVE_LEVEL XAM worker instead of DpcDispatcher.
      (void)pool->Enqueue(XamTaskWorkerPool::TaskItem{
          .callback = completion_routine,
          .arg1 = result,
          .arg2 = length,
          .arg3 = completion_context,
          .arg4 = 0U,
          .task_obj = {},
      });
    }
  }
}

XamState& GetXamState(KernelState& ks) {
  {
    std::scoped_lock lock(XamRegistryMutex());
    if (const auto it = XamRegistry().find(&ks); it != XamRegistry().end() && it->second) {
      return *it->second;
    }
  }
  return *BindXamState(ks, XamConfig{});
}

XamState* FindXamState(const KernelState& ks) {
  std::scoped_lock lock(XamRegistryMutex());
  const auto it = XamRegistry().find(&ks);
  return (it != XamRegistry().end()) ? it->second.get() : nullptr;
}

void StopXamTasks(KernelState& ks) {
  std::shared_ptr<XamTaskWorkerPool> pool;
  {
    std::scoped_lock lock(XamRegistryMutex());
    if (const auto xam_it = XamRegistry().find(&ks);
        xam_it != XamRegistry().end() && xam_it->second) {
      if (const auto pool_it = XamTaskPoolRegistry().find(xam_it->second.get());
          pool_it != XamTaskPoolRegistry().end()) {
        pool = std::move(pool_it->second);
        XamTaskPoolRegistry().erase(pool_it);
      }
    }
  }
  if (pool) {
    pool->Shutdown();
  }
}

void ShutdownXam(KernelState& ks) {
  std::shared_ptr<XamState> removed;
  {
    std::scoped_lock lock(XamRegistryMutex());
    if (const auto it = XamRegistry().find(&ks); it != XamRegistry().end()) {
      removed = std::move(it->second);
      XamRegistry().erase(it);
    }
  }
  detail::ShutdownXamNet(ks);
  ks.object_table().UnregisterGuestObject(xam_state_anchor_key);
  if (removed) {
    removed->Shutdown();
  }
}

// Ordinal 0x02B4 (692): DWORD XamCacheOpenFile(PXAM_CACHE_FILE_HEADER entry)
void XamCacheOpenFile_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t entry_ptr = ArgGuestAddr(ctx, 0U);
  if (entry_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), entry_ptr, sizeof(GuestXamCacheFileHeader),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  GuestXamCacheFileHeader hdr{};
  ks.memory()->CopyFromGuest(&hdr, entry_ptr, sizeof(hdr));
  XamState& xam = GetXamState(ks);

  // If the caller re-opens an entry slot that still holds a tracked handle, release it first so
  // repeated opens never leak ObjectTable entries.
  const std::uint32_t prior_handle = hdr.handle.Value();
  if (prior_handle != 0U && prior_handle != x_invalid_handle_value &&
      xam.HasOpenCacheHandle(prior_handle)) {
    (void)xam.UntrackCacheHandle(prior_handle, /*remove_cached_entry=*/false);
    (void)ks.object_table().RemoveHandle(prior_handle);
  }

  const std::uint32_t file_type = hdr.file_type.Value();
  const std::uint64_t cache_key = hdr.key.Value();
  auto cache_obj = MakeObject<detail::XamCacheFileObject>(&ks, file_type, cache_key, entry_ptr);
  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(cache_obj, &handle) != x_status_success) {
    ReturnU32(ctx, x_error_not_enough_memory);
    return;
  }

  xam.TrackCacheHandle(handle, file_type, cache_key);
  ks.memory()->Write<std::uint32_t>(entry_ptr, handle);
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamCacheOpenFile(entry=0x{:08X}, type=0x{:X}, key=0x{:016X}) -> handle=0x{:08X}",
                  entry_ptr, file_type, cache_key, handle);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x02B5 (693): DWORD XamCacheCloseFile(PXAM_CACHE_FILE_HEADER entry, DWORD flags)
void XamCacheCloseFile_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t entry_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  if (entry_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized() ||
      !detail::IsGuestRangeAccessible(*ks.memory(), entry_ptr, sizeof(GuestXamCacheFileHeader),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  const auto handle = ks.memory()->Read<std::uint32_t>(entry_ptr);
  if (handle != 0U && handle != x_invalid_handle_value) {
    XamState& xam = GetXamState(ks);
    const bool tracked = xam.UntrackCacheHandle(handle, /*remove_cached_entry=*/flags != 0U);
    ObjectRef<XObject> obj = ks.object_table().LookupObject(handle);
    if (tracked || dynamic_cast<detail::XamCacheFileObject*>(obj.Get()) != nullptr) {
      obj.Reset();
      (void)ks.object_table().RemoveHandle(handle);
    }
    ks.memory()->Write<std::uint32_t>(entry_ptr, 0U);
  }
  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "XamCacheCloseFile(entry=0x{:08X}, handle=0x{:08X}, flags=0x{:X})", entry_ptr,
                  handle, flags);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x02B7 (695): DWORD XamCacheReset(DWORD file_type)
void XamCacheReset_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t file_type = ArgU32(ctx, 0U);
  const std::size_t evicted = GetXamState(ks).ResetCacheEntries(file_type);
  XELLO_LOG_DEBUG(base::LogCategory::kKernel, "XamCacheReset(type=0x{:X}) -> evicted={}", file_type,
                  evicted);
  ReturnU32(ctx, x_error_success);
}

std::size_t RegisterXamMiscExports(KernelState& ks) {
  constexpr std::string_view lib = "xam.xex";
  detail::RegisterHleOrdinal(ks, lib, 0x01A4U, "XamLoaderLaunchTitle", &XamLoaderLaunchTitle_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01A5U, "XamLoaderLaunchTitleEx",
                             &XamLoaderLaunchTitleEx_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01A6U, "XamLoaderSetLaunchData",
                             &XamLoaderSetLaunchData_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01A7U, "XamLoaderGetLaunchDataSize",
                             &XamLoaderGetLaunchDataSize_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01A8U, "XamLoaderGetLaunchData",
                             &XamLoaderGetLaunchData_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01A9U, "XamLoaderTerminateTitle",
                             &XamLoaderTerminateTitle_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01AFU, "XamTaskSchedule", &XamTaskSchedule_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01B1U, "XamTaskCloseHandle", &XamTaskCloseHandle_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01B2U, "XamTaskCancel", &XamTaskCancel_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01B3U, "XamTaskShouldExit", &XamTaskShouldExit_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01CFU, "XamGetCurrentTitleId", &XamGetCurrentTitleId_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01DAU, "XCustomSetDynamicActions",
                             &XCustomSetDynamicActions_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01DBU, "XCustomGetLastActionPress",
                             &XCustomGetLastActionPress_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01DCU, "XCustomGetLastActionPressEx",
                             &XCustomGetLastActionPress_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01DDU, "XCustomRegisterDynamicActions",
                             &XCustomRegisterDynamicActions_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01DEU, "XCustomUnregisterDynamicActions",
                             &XCustomUnregisterDynamicActions_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01DFU, "XCustomGetCurrentGamercard",
                             &XCustomGetCurrentGamercard_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01EAU, "XamAlloc", &XamAlloc_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01ECU, "XamFree", &XamFree_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01F4U, "XMsgInProcessCall", &XMsgInProcessCall_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01F5U, "XMsgCompleteIORequest",
                             &XMsgCompleteIORequest_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01F7U, "XMsgStartIORequest", &XMsgStartIORequest_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01F8U, "XMsgCancelIORequest", &XMsgCancelIORequest_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01FBU, "XamGetOverlappedResult",
                             &XamGetOverlappedResult_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01FCU, "XMsgStartIORequestEx", &XMsgStartIORequest_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0280U, "XamGetExecutionId", &XamGetExecutionId_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0282U, "XamGetSystemVersion", &XamGetSystemVersion_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x028AU, "XamNotifyCreateListener",
                             &XamNotifyCreateListener_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x028BU, "XNotifyGetNext", &XNotifyGetNext_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x028CU, "XNotifyPositionUI", &XNotifyPositionUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x028DU, "XNotifyDelayUI", &XNotifyDelayUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0291U, "XamNotifyCreateListenerInternal",
                             &XamNotifyCreateListenerInternal_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02B4U, "XamCacheOpenFile", &XamCacheOpenFile_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02B5U, "XamCacheCloseFile", &XamCacheCloseFile_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02B7U, "XamCacheReset", &XamCacheReset_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02BCU, "XamShowSigninUI", &XamShowSigninUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02BDU, "XamShowSigninUIEx", &XamShowSigninUIEx_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02BFU, "XamShowFriendsUI", &XamShowFriendsUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02C0U, "XamShowMessagesUI", &XamShowMessagesUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02C1U, "XamShowKeyboardUI", &XamShowKeyboardUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02C4U, "XamShowGamerCardUI", &XamShowGamerCardUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02C5U, "XamShowAchievementsUI",
                             &XamShowAchievementsUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02C6U, "XamShowPlayerReviewUI",
                             &XamShowPlayerReviewUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02C7U, "XamShowMarketplaceUI", &XamShowMarketplaceUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02C8U, "XamShowPlayersUI", &XamShowPlayersUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02CAU, "XamShowMessageBoxUI", &XamShowMessageBoxUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02CBU, "XamShowDeviceSelectorUI",
                             &XamShowDeviceSelectorUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02CCU, "XamShowMessageComposeUI",
                             &XamShowMessageComposeUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02CEU, "XamShowFriendRequestUI",
                             &XamShowFriendRequestUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02D5U, "XamShowGamerCardUIForXUID",
                             &XamShowGamerCardUIForXUID_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02D6U, "XamShowForcedNameChangeUI",
                             &XamShowForcedNameChangeUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02D7U, "XamShowLiveUpsellUI", &XamShowLiveUpsellUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02D9U, "XamShowDirtyDiscErrorUI",
                             &XamShowDirtyDiscErrorUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02DCU, "XamShowMessageBoxUIEx",
                             &XamShowMessageBoxUIEx_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02E7U, "XamShowMarketplaceDownloadItemsUI",
                             &XamShowMarketplaceDownloadItemsUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02E8U, "XamShowMarketplaceUIEx",
                             &XamShowMarketplaceUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02ECU, "XamIsUIActive", &XamIsUIActive_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0305U, "XamShowPartyUI", &XamShowPartyUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x030BU, "XamShowCommunitySessionsUI",
                             &XamShowCommunitySessionsUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x030CU, "XamVoiceCreate", &XamVoiceCreate_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x030DU, "XamVoiceHeadsetPresent",
                             &XamVoiceHeadsetPresent_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x030EU, "XamVoiceSubmitPacket", &XamVoiceSubmitPacket_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x030FU, "XamVoiceClose", &XamVoiceClose_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0316U, "XamSessionCreateHandle",
                             &XamSessionCreateHandle_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0317U, "XamSessionRefObjByHandle",
                             &XamSessionRefObjByHandle_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03CAU, "XGetAudioFlags", &XGetAudioFlags_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03CBU, "XGetAVPack", &XGetAVPack_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03CCU, "XGetGameRegion", &XGetGameRegion_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03CDU, "XGetLanguage", &XamGetLanguage_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03CEU, "XapipGetLocale", &XamGetLocale_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03CFU, "XGetVideoFlags", &XGetVideoFlags_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03D0U, "XGetVideoStandard", &XGetVideoStandard_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03D1U, "XGetVideoMode", &XGetVideoMode_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x03D2U, "XamGetLanguage", &XamGetLanguage_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x043AU, "XGetOverlappedExtendedError",
                             &XGetOverlappedExtendedError_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x043BU, "XGetOverlappedResult",
                             &XamGetOverlappedResult_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0482U, "XamXlfsInitializeUploadQueue",
                             &XamXlfsInitializeUploadQueue_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0497U, "XamVoiceIsActiveProcess",
                             &XamVoiceIsActiveProcess_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x04A9U, "XamGetLocale", &XamGetLocale_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05D7U, "XGetLocale", &XGetLocale_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0686U, "XamXStudioRequest", &XamXStudioRequest_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x07E1U, "XamNuiGetDepthCalibration",
                             &XamNuiGetDepthCalibration_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0849U, "XamNuiIdentityGetSessionId",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x084AU, "XamNuiIdentityIdentifyWithBiometric",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0863U, "XamNuiSkeletonGetBestSkeletonIndex",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0865U, "XamNuiGetDeviceSerialNumber",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0869U, "XamNuiCameraElevationGetAngle",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x086AU, "XamNuiCameraElevationSetAngle",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x086DU, "XamNuiCameraTiltSetCallback",
                             &XamNuiCameraTiltSetCallback_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0870U, "XamNuiCameraTiltReportStatus",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0873U, "XamNuiEnableChatMic",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0880U, "XamNuiIsDeviceReady",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0881U, "XamNuiGetLoadedHud",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0883U, "XamNuiCameraRememberFloor",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0885U, "XamNuiGetDeviceStatus",
                             &XamNuiGetDeviceStatus_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0895U, "XamNuiCameraTiltGetStatus",
                             &XamNuiDeviceNotConnected_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x09BBU, "XamMediaVerificationCreate",
                             &XamMediaVerificationCreate_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x09C4U, "XamBackgroundDownloadSetMode",
                             [](KernelState& state, cpu::ppc::PPCContext& ctx) {
                               GetXamState(state).set_background_download_mode(ArgU32(ctx, 0U));
                               ReturnU32(ctx, x_error_success);
                             });
  detail::RegisterHleOrdinal(ks, lib, 0x0AFFU, "XamPartyGetUserList", &XamPartyGetUserList_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0B00U, "XamPartySendGameInvites",
                             &XamPartySendGameInvites_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0B0BU, "XamPartySetCustomData",
                             &XamPartySetCustomData_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0B10U, "XamPartyGetBandwidth", &XamPartyGetBandwidth_Shim);
  return 101U;
}

std::size_t RegisterXamExports(KernelState& ks, const XamConfig& config) {
  ShutdownXam(ks);
  (void)BindXamState(ks, config);

  std::size_t count = 0U;
  count += RegisterXamInputExports(ks);
  count += RegisterXamUserExports(ks);
  count += RegisterXamContentExports(ks);
  count += RegisterXamMiscExports(ks);
  count += RegisterXamNetExports(ks);
  count += RegisterXamAvatarExports(ks);
  return count;
}

}  // namespace xello::kernel::xam
