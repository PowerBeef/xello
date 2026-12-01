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

#include "xam_internal.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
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

std::mutex& XamRegistryMutex() noexcept {
  static std::mutex m;
  return m;
}

std::unordered_map<const KernelState*, std::shared_ptr<XamState>>& XamRegistry() noexcept {
  static std::unordered_map<const KernelState*, std::shared_ptr<XamState>> map;
  return map;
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

  (void)ks.BroadcastNotification(x_notify_sys_ui, 1U);
  const UiDialogResponse resp = GetXamState(ks).DispatchUiDialog(req);
  (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);
  const std::uint32_t signed_in_mask = GetXamState(ks).profile_manager().GetSignedInMask();
  (void)ks.BroadcastNotification(x_notify_sys_signin_changed, signed_in_mask);
  ReturnU32(ctx, resp.result_code);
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

  UiDialogRequest req{};
  req.kind = UiDialogKind::kKeyboard;
  req.user_index = user_index;
  req.flags = flags;
  if (ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    if (default_text_ptr != 0U) {
      req.default_input = detail::ReadGuestUtf16BeString(*ks.memory(), default_text_ptr, 512U);
    }
    if (title_ptr != 0U) {
      req.title = detail::ReadGuestUtf16BeString(*ks.memory(), title_ptr, 256U);
    }
    if (desc_ptr != 0U) {
      req.text = detail::ReadGuestUtf16BeString(*ks.memory(), desc_ptr, 512U);
    }
  }

  (void)ks.BroadcastNotification(x_notify_sys_ui, 1U);
  const UiDialogResponse resp = GetXamState(ks).DispatchUiDialog(req);
  (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);

  if (resp.result_code == x_error_success && result_buf_ptr != 0U && result_chars > 0U &&
      ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    (void)detail::WriteGuestUtf16BeString(*ks.memory(), result_buf_ptr, resp.text_result,
                                          result_chars);
  }

  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, resp.result_code, resp.result_code, 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, resp.result_code);
}

// Ordinal 0x02C5 (709): XamShowAchievementsUI(user_index)
void XamShowAchievementsUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kAchievements;
  req.user_index = ArgU32(ctx, 0U);

  (void)ks.BroadcastNotification(x_notify_sys_ui, 1U);
  const UiDialogResponse resp = GetXamState(ks).DispatchUiDialog(req);
  (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);
  ReturnU32(ctx, resp.result_code);
}

// Ordinal 0x02CA (714) & 0x02DC (732): XamShowMessageBoxUI / XamShowMessageBoxUIEx
void XamShowMessageBoxUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t title_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t text_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t button_count = std::min(ArgU32(ctx, 3U), 3U);
  const std::uint32_t buttons_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t focus_button = ArgU32(ctx, 5U);
  const std::uint32_t flags = ArgU32(ctx, 6U);
  const std::uint32_t result_ptr = ArgGuestAddr(ctx, 7U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 8U);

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
    if (buttons_ptr != 0U) {
      for (std::uint32_t i = 0U; i < button_count; ++i) {
        const auto btn_str_ptr = ks.memory()->Read<std::uint32_t>(buttons_ptr + (i * 4U));
        req.buttons.push_back(detail::ReadGuestUtf16BeString(*ks.memory(), btn_str_ptr, 128U));
      }
    }
  }

  (void)ks.BroadcastNotification(x_notify_sys_ui, 1U);
  const UiDialogResponse resp = GetXamState(ks).DispatchUiDialog(req);
  (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);

  if (result_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    GuestMessageBoxResult res{};
    res.button_pressed = resp.selected_button;
    ks.memory()->CopyToGuest(result_ptr, &res, sizeof(res));
  }

  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, resp.result_code, resp.result_code, 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, resp.result_code);
}

// Ordinal 0x02CB (715): XamShowDeviceSelectorUI(user_index, content_type, content_flags,
//                                               total_requested, out_device_id_ptr, overlapped_ptr)
void XamShowDeviceSelectorUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t content_flags = ArgU32(ctx, 2U);
  const std::uint32_t out_device_id_ptr = ArgGuestAddr(ctx, 4U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 5U);

  UiDialogRequest req{};
  req.kind = UiDialogKind::kDeviceSelector;
  req.user_index = user_index;
  req.flags = content_flags;

  (void)ks.BroadcastNotification(x_notify_sys_ui, 1U);
  const UiDialogResponse resp = GetXamState(ks).DispatchUiDialog(req);
  (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);

  if (out_device_id_ptr != 0U && ks.memory() != nullptr && ks.memory()->IsInitialized()) {
    ks.memory()->Write<std::uint32_t>(out_device_id_ptr, resp.selected_device_id);
  }

  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, resp.result_code, resp.result_code, 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, resp.result_code);
}

// Ordinal 0x02D5 (725): XamShowGamerCardUIForXUID(user_index, target_xuid)
void XamShowGamerCardUIForXUID_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  UiDialogRequest req{};
  req.kind = UiDialogKind::kGamerCard;
  req.user_index = ArgU32(ctx, 0U);
  req.target_xuid = ArgU64(ctx, 1U);

  (void)ks.BroadcastNotification(x_notify_sys_ui, 1U);
  const UiDialogResponse resp = GetXamState(ks).DispatchUiDialog(req);
  (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);
  ReturnU32(ctx, resp.result_code);
}

// Ordinal 0x02D9 (729): XamShowDirtyDiscErrorUI(user_index)
void XamShowDirtyDiscErrorUI_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  XELLO_LOG_WARN(base::LogCategory::kKernel, "XamShowDirtyDiscErrorUI invoked for user {}",
                 user_index);

  UiDialogRequest req{};
  req.kind = UiDialogKind::kDirtyDiscError;
  req.user_index = user_index;

  (void)ks.BroadcastNotification(x_notify_sys_ui, 1U);
  const UiDialogResponse resp = GetXamState(ks).DispatchUiDialog(req);
  (void)ks.BroadcastNotification(x_notify_sys_ui, 0U);
  ReturnU32(ctx, resp.result_code);
}

// ============================================================================
// Overlapped Result, Memory, ExecutionId, Locale/Language, Loader & Tasks
// ============================================================================

// Ordinal 0x01F7 (503): XMsgStartIORequest(app, message, buffer_ptr, buffer_len, overlapped_ptr)
void XMsgStartIORequest_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 4U);
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, x_error_success, 0U);
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01FB (507) & 0x043B (1083): XamGetOverlappedResult / XGetOverlappedResult
void XamGetOverlappedResult_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t out_length_ptr = ArgGuestAddr(ctx, 1U);
  const bool wait = (ArgU32(ctx, 2U) != 0U);

  if (overlapped_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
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
    const std::uint32_t event_handle = ov.event.Value();
    if (event_handle != 0U && event_handle != x_invalid_handle_value) {
      if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(event_handle); ev) {
        (void)ev->Wait(std::nullopt, false);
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
  GuestXamOverlapped ov{};
  ks.memory()->CopyFromGuest(&ov, overlapped_ptr, sizeof(ov));
  ReturnU32(ctx, ov.extended_error.Value());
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
    ReturnU32(ctx, x_e_out_of_memory);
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
  // Standard retail kernel/dashboard version (2.0.17559.0 encoded as Xbox 360 version word).
  ReturnU32(ctx, 0x20004497U);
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
      ReturnU32(ctx, x_e_out_of_memory);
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
  if (callback_ptr != 0U && ks.a64_backend() != nullptr) {
    ks.QueueDpc(callback_ptr, param_ptr, handle, 0U, 0U);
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
    : profile_manager_(kernel_state, config.profile_root),
      content_manager_(kernel_state, (kernel_state != nullptr) ? kernel_state->vfs() : nullptr,
                       config.content_root),
      ui_callback_(config.ui_callback),
      language_(config.language),
      locale_(config.locale) {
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
  content_manager_.Shutdown();
}

void XamState::SetUiCallback(UiDialogCallback callback) {
  std::scoped_lock lock(mutex_);
  ui_callback_ = std::move(callback);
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

// ============================================================================
// Top-Level XAM Registry, Overlapped Helper & Registration
// ============================================================================

void CompleteOverlapped(KernelState& ks, std::uint32_t overlapped_guest_ptr, std::uint32_t result,
                        std::uint32_t extended_error, std::uint32_t length) {
  if (overlapped_guest_ptr == 0U || ks.memory() == nullptr || !ks.memory()->IsInitialized()) {
    return;
  }

  GuestXamOverlapped ov{};
  ks.memory()->CopyFromGuest(&ov, overlapped_guest_ptr, sizeof(ov));
  ov.result = result;
  ov.length = length;
  ov.extended_error = extended_error;
  ks.memory()->CopyToGuest(overlapped_guest_ptr, &ov, sizeof(ov));
  std::atomic_thread_fence(std::memory_order_release);

  const std::uint32_t event_handle = ov.event.Value();
  if (event_handle != 0U && event_handle != x_invalid_handle_value) {
    if (ObjectRef<XEvent> ev = ks.object_table().LookupObject<XEvent>(event_handle); ev) {
      (void)ev->Set();
    }
  }

  const std::uint32_t completion_routine = ov.completion_routine.Value();
  if (completion_routine != 0U && ks.a64_backend() != nullptr) {
    ks.QueueDpc(completion_routine, result, length, overlapped_guest_ptr,
                ov.completion_context.Value());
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

void ShutdownXam(KernelState& ks) {
  std::shared_ptr<XamState> removed;
  {
    std::scoped_lock lock(XamRegistryMutex());
    if (const auto it = XamRegistry().find(&ks); it != XamRegistry().end()) {
      removed = std::move(it->second);
      XamRegistry().erase(it);
    }
  }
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
  detail::RegisterHleOrdinal(ks, lib, 0x01EAU, "XamAlloc", &XamAlloc_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01ECU, "XamFree", &XamFree_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01F7U, "XMsgStartIORequest", &XMsgStartIORequest_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01FBU, "XamGetOverlappedResult",
                             &XamGetOverlappedResult_Shim);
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
  detail::RegisterHleOrdinal(ks, lib, 0x02C1U, "XamShowKeyboardUI", &XamShowKeyboardUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02C5U, "XamShowAchievementsUI",
                             &XamShowAchievementsUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02CAU, "XamShowMessageBoxUI", &XamShowMessageBoxUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02CBU, "XamShowDeviceSelectorUI",
                             &XamShowDeviceSelectorUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02D5U, "XamShowGamerCardUIForXUID",
                             &XamShowGamerCardUIForXUID_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02D9U, "XamShowDirtyDiscErrorUI",
                             &XamShowDirtyDiscErrorUI_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02DCU, "XamShowMessageBoxUIEx", &XamShowMessageBoxUI_Shim);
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
  detail::RegisterHleOrdinal(ks, lib, 0x04A9U, "XamGetLocale", &XamGetLocale_Shim);
  return 41U;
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
  return count;
}

}  // namespace xello::kernel::xam
