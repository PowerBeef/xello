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
#include <atomic>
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
constexpr std::uint32_t xmp_msg_get_status = 0x00070009U;
constexpr std::uint32_t xmp_msg_get_volume = 0x0007000AU;
constexpr std::uint32_t xmp_msg_set_volume = 0x0007000BU;
constexpr std::uint32_t xmp_msg_set_playback_controller = 0x0007001AU;
constexpr std::uint32_t xmp_msg_get_playback_controller = 0x0007001BU;
constexpr std::uint32_t xmp_msg_set_playback_behavior = 0x00070029U;
constexpr std::uint32_t xmp_state_idle = 0U;
constexpr std::uint32_t xmp_controller_title = 0U;
constexpr std::uint32_t xmp_volume_one_bits = 0x3F800000U;  // IEEE-754 1.0f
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

// Ordinal 0x028A (650): XamNotifyCreateListener(mask)
void XamNotifyCreateListener_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint64_t mask = ArgU64(ctx, 0U);
  auto listener = MakeObject<XNotifyListener>(&ks);
  (void)listener->Initialize(mask, 0U);

  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(listener, &handle) != x_status_success) {
    ReturnU32(ctx, 0U);
    return;
  }
  ReturnU32(ctx, handle);
}

// Ordinal 0x0291 (657): XamNotifyCreateListenerInternal(mask, unk, max_version)
void XamNotifyCreateListenerInternal_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint64_t mask = ArgU64(ctx, 0U);
  const std::uint32_t max_version = ArgU32(ctx, 2U);
  auto listener = MakeObject<XNotifyListener>(&ks);
  (void)listener->Initialize(mask, max_version);

  std::uint32_t handle = x_invalid_handle_value;
  if (ks.object_table().AddHandle(listener, &handle) != x_status_success) {
    ReturnU32(ctx, 0U);
    return;
  }
  ReturnU32(ctx, handle);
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
      const std::uint32_t ext_err = (result_code == x_error_success) ? 0U : result_code;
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
          const std::uint32_t ext_err =
              (resp.result_code == x_error_success) ? 0U : resp.result_code;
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

// Ordinal 0x01F4 (500):
//   HRESULT XMsgInProcessCall(app_id, message, arg1, arg2)
// Synchronous in-process message dispatch to built-in XAM system apps (notably 0xFA = XMP
// background music player).
void XMsgInProcessCall_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t app_id = ArgU32(ctx, 0U);
  const std::uint32_t message = ArgU32(ctx, 1U);
  const std::uint32_t arg1 = ArgGuestAddr(ctx, 2U);

  if (app_id == x_app_id_xmp) {
    memory::Memory* mem = ks.memory();
    switch (message) {
      case xmp_msg_get_status: {
        // arg1 -> struct { uint32_t client; uint32_t out_state_ptr; }
        if (mem != nullptr && mem->IsInitialized() && arg1 != 0U &&
            detail::IsGuestRangeAccessible(*mem, arg1, 8U, /*require_write=*/false)) {
          const auto out_state_ptr = mem->Read<std::uint32_t>(arg1 + 4U);
          if (out_state_ptr != 0U &&
              detail::IsGuestRangeAccessible(*mem, out_state_ptr, 4U, /*require_write=*/true)) {
            mem->Write<std::uint32_t>(out_state_ptr, xmp_state_idle);
          }
        }
        ReturnHResult(ctx, x_error_success);
        return;
      }
      case xmp_msg_get_volume: {
        // arg1 -> struct { uint32_t client; uint32_t out_volume_ptr; }
        if (mem != nullptr && mem->IsInitialized() && arg1 != 0U &&
            detail::IsGuestRangeAccessible(*mem, arg1, 8U, /*require_write=*/false)) {
          const auto out_volume_ptr = mem->Read<std::uint32_t>(arg1 + 4U);
          if (out_volume_ptr != 0U &&
              detail::IsGuestRangeAccessible(*mem, out_volume_ptr, 4U, /*require_write=*/true)) {
            mem->Write<std::uint32_t>(out_volume_ptr, xmp_volume_one_bits);
          }
        }
        ReturnHResult(ctx, x_error_success);
        return;
      }
      case xmp_msg_get_playback_controller: {
        // arg1 -> struct { uint32_t client; uint32_t out_controller_ptr; uint32_t out_locked_ptr; }
        // Title owns playback control (controller = 0, locked = 0) when no guide music is active.
        if (mem != nullptr && mem->IsInitialized() && arg1 != 0U &&
            detail::IsGuestRangeAccessible(*mem, arg1, 12U, /*require_write=*/false)) {
          const auto out_controller_ptr = mem->Read<std::uint32_t>(arg1 + 4U);
          const auto out_locked_ptr = mem->Read<std::uint32_t>(arg1 + 8U);
          if (out_controller_ptr != 0U &&
              detail::IsGuestRangeAccessible(*mem, out_controller_ptr, 4U,
                                             /*require_write=*/true)) {
            mem->Write<std::uint32_t>(out_controller_ptr, xmp_controller_title);
          }
          if (out_locked_ptr != 0U &&
              detail::IsGuestRangeAccessible(*mem, out_locked_ptr, 4U, /*require_write=*/true)) {
            mem->Write<std::uint32_t>(out_locked_ptr, 0U);
          }
        }
        ReturnHResult(ctx, x_error_success);
        return;
      }
      case xmp_msg_override_bg_music:
      case xmp_msg_restore_bg_music:
      case xmp_msg_set_volume:
      case xmp_msg_set_playback_controller:
      case xmp_msg_set_playback_behavior:
        ReturnHResult(ctx, x_error_success);
        return;
      default:
        // Unrecognized XMP control message: succeed harmlessly when in XMP 0x0007xxxx family.
        if ((message & 0xFFFF0000U) == 0x00070000U) {
          ReturnHResult(ctx, x_error_success);
          return;
        }
        break;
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

  // XContentQueryVolumeDeviceType (app=0xFE, msg=0x00020021):
  //   0x00..0x3F: char root_name[64]
  //   0x40:       uint32_t process_type_flag
  //   0x44:       uint32_t out_device_type_ptr (XCONTENTDEVICETYPE_HDD=1, MU=2)
  //   0x48:       uint32_t overlapped_ptr
  if (app_id == x_app_id_xam && message == xam_msg_content_query_volume_device_type &&
      ks.memory() != nullptr && ks.memory()->IsInitialized() && buffer_ptr != 0U &&
      buffer_len >= 0x48U &&
      detail::IsGuestRangeAccessible(*ks.memory(), buffer_ptr, 0x48U, /*require_write=*/false)) {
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
    if (ks.memory() == nullptr ||
        !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                        /*require_write=*/true)) {
      XELLO_LOG_WARN(base::LogCategory::kKernel,
                     "XMsgStartIORequest: unmapped or read-only overlapped_ptr 0x{:08X}",
                     overlapped_ptr);
      ReturnU32(ctx, x_error_invalid_parameter);
      return;
    }
    CompleteOverlapped(ks, overlapped_ptr, x_error_success, 0U, 0U);
    ReturnU32(ctx, x_error_io_pending);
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
    CompleteOverlapped(ks, overlapped_ptr, x_error_cancelled, x_error_cancelled, 0U);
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
  {
    std::scoped_lock lock(mutex_);
    voice_contexts_.clear();
    avatar_state_ = AvatarRuntimeState{};
  }
  content_manager_.Shutdown();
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
  detail::RegisterHleOrdinal(ks, lib, 0x0497U, "XamVoiceIsActiveProcess",
                             &XamVoiceIsActiveProcess_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x04A9U, "XamGetLocale", &XamGetLocale_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x05D7U, "XGetLocale", &XGetLocale_Shim);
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
  return 79U;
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
