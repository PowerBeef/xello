// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/clock.h"
#include "xello/hid/input_system.h"
#include "xello/hid/xinput_state.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xam.h"

#include "xam_internal.h"

#include <cstddef>
#include <cstdint>

namespace xello::kernel::xam {

namespace {

constexpr std::uint32_t input_flag_gamepad = 0x00000001U;
constexpr std::uint32_t input_flag_any_user = 0x01000000U;

[[nodiscard]] constexpr std::uint32_t ToOverlappedExtendedError(std::uint32_t err) noexcept {
  if (err == x_error_success || (err & 0x80000000U) != 0U) {
    return err;
  }
  return 0x80070000U | (err & 0x0000FFFFU);
}

[[nodiscard]] GuestXInputGamepad ToGuestGamepad(const hid::XInputGamepad& src) noexcept {
  GuestXInputGamepad dst{};
  dst.buttons = src.buttons;
  dst.left_trigger = src.left_trigger;
  dst.right_trigger = src.right_trigger;
  dst.thumb_lx = src.thumb_lx;
  dst.thumb_ly = src.thumb_ly;
  dst.thumb_rx = src.thumb_rx;
  dst.thumb_ry = src.thumb_ry;
  return dst;
}

[[nodiscard]] std::uint32_t ResolveInputUserIndex(hid::IInputSystem& hid,
                                                  std::uint32_t requested_index) {
  if (requested_index != hid::user_index_any) {
    return requested_index;
  }
  hid::XInputState probe{};
  for (std::uint32_t i = 0U; i < hid::max_input_users; ++i) {
    if (hid.GetState(i, &probe) == hid::InputResult::kSuccess) {
      return i;
    }
  }
  return requested_index;
}

void HandleGetCapabilitiesCommon(KernelState& ks, cpu::ppc::PPCContext& ctx,
                                 std::uint32_t user_index, std::uint32_t flags,
                                 std::uint32_t caps_guest_ptr) {
  if (caps_guest_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), caps_guest_ptr, sizeof(GuestXInputCapabilities),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  hid::IInputSystem* hid = ks.input_system();
  if (hid == nullptr) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }

  // Non-gamepad peripheral probes (XINPUT_FLAG_KEYBOARD = 0x02, XINPUT_FLAG_MIC = 0x20, etc.)
  // report ERROR_DEVICE_NOT_CONNECTED cleanly rather than ERROR_INVALID_PARAMETER.
  const std::uint32_t dev_type_flags = flags & 0x000000FFU;
  if (dev_type_flags != 0U && (dev_type_flags & input_flag_gamepad) == 0U) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }

  const std::uint32_t sanitized_flags = dev_type_flags & input_flag_gamepad;
  const std::uint32_t requested_user =
      ((flags & input_flag_any_user) != 0U) ? hid::user_index_any : user_index;
  const std::uint32_t resolved_user = ResolveInputUserIndex(*hid, requested_user);

  hid::XInputCapabilities host_caps{};
  const hid::InputResult res = hid->GetCapabilities(resolved_user, sanitized_flags, &host_caps);
  if (res != hid::InputResult::kSuccess) {
    ReturnU32(ctx, static_cast<std::uint32_t>(res));
    return;
  }

  GuestXInputCapabilities guest_caps{};
  guest_caps.type = host_caps.type;
  guest_caps.sub_type = host_caps.sub_type;
  guest_caps.flags = host_caps.flags;
  guest_caps.gamepad = ToGuestGamepad(host_caps.gamepad);
  guest_caps.vibration.left_motor_speed = host_caps.vibration.left_motor_speed;
  guest_caps.vibration.right_motor_speed = host_caps.vibration.right_motor_speed;

  ks.memory()->CopyToGuest(caps_guest_ptr, &guest_caps, sizeof(guest_caps));
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0190 (400): XamInputGetCapabilities(user_index, flags, caps_ptr)
void XamInputGetCapabilities_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  const std::uint32_t caps_ptr = ArgGuestAddr(ctx, 2U);
  HandleGetCapabilitiesCommon(ks, ctx, user_index, flags, caps_ptr);
}

// Ordinal 0x02AD (685): XamInputGetCapabilitiesEx(unk, user_index, flags, caps_ptr)
void XamInputGetCapabilitiesEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t unk = ArgU32(ctx, 0U);
  (void)unk;
  const std::uint32_t user_index = ArgU32(ctx, 1U);
  const std::uint32_t flags = ArgU32(ctx, 2U);
  const std::uint32_t caps_ptr = ArgGuestAddr(ctx, 3U);
  HandleGetCapabilitiesCommon(ks, ctx, user_index, flags, caps_ptr);
}

// Ordinal 0x0191 (401): XamInputGetState(user_index, flags, state_ptr)
void XamInputGetState_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 2U);
  if (state_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), state_ptr, sizeof(GuestXInputState),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  if ((flags & 0x00000003U) != 0U && (flags & input_flag_gamepad) == 0U) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }

  hid::IInputSystem* hid = ks.input_system();
  if (hid == nullptr) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }

  const std::uint32_t requested_user =
      ((flags & input_flag_any_user) != 0U) ? hid::user_index_any : user_index;
  const std::uint32_t resolved_user = ResolveInputUserIndex(*hid, requested_user);
  hid::XInputState host_state{};
  const hid::InputResult res = hid->GetState(resolved_user, &host_state);
  if (res != hid::InputResult::kSuccess) {
    ReturnU32(ctx, static_cast<std::uint32_t>(res));
    return;
  }

  GuestXInputState guest_state{};
  guest_state.packet_number = host_state.packet_number;
  guest_state.gamepad = ToGuestGamepad(host_state.gamepad);
  ks.memory()->CopyToGuest(state_ptr, &guest_state, sizeof(guest_state));
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0192 (402): XamInputSetState(user_index, flags, vibration_ptr, overlapped_ptr)
void XamInputSetState_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  const std::uint32_t vib_ptr = ArgGuestAddr(ctx, 2U);
  const std::uint32_t overlapped_ptr = ArgGuestAddr(ctx, 3U);

  if (overlapped_ptr != 0U &&
      (ks.memory() == nullptr ||
       !detail::IsGuestRangeAccessible(*ks.memory(), overlapped_ptr, sizeof(GuestXamOverlapped),
                                       /*require_write=*/true))) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }

  if (vib_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), vib_ptr, sizeof(GuestXInputVibration),
                                      /*require_write=*/false)) {
    if (overlapped_ptr != 0U) {
      CompleteOverlapped(ks, overlapped_ptr, x_error_invalid_parameter,
                         ToOverlappedExtendedError(x_error_invalid_parameter));
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, x_error_invalid_parameter);
    }
    return;
  }

  hid::IInputSystem* hid = ks.input_system();
  if (hid == nullptr) {
    if (overlapped_ptr != 0U) {
      CompleteOverlapped(ks, overlapped_ptr, x_error_device_not_connected,
                         ToOverlappedExtendedError(x_error_device_not_connected));
      ReturnU32(ctx, x_error_io_pending);
    } else {
      ReturnU32(ctx, x_error_device_not_connected);
    }
    return;
  }

  GuestXInputVibration guest_vib{};
  ks.memory()->CopyFromGuest(&guest_vib, vib_ptr, sizeof(guest_vib));
  const hid::XInputVibration host_vib{
      .left_motor_speed = guest_vib.left_motor_speed.Value(),
      .right_motor_speed = guest_vib.right_motor_speed.Value(),
  };

  const std::uint32_t requested_user =
      ((flags & input_flag_any_user) != 0U) ? hid::user_index_any : user_index;
  const std::uint32_t resolved_user = ResolveInputUserIndex(*hid, requested_user);
  const auto res = static_cast<std::uint32_t>(hid->SetState(resolved_user, host_vib));
  if (overlapped_ptr != 0U) {
    CompleteOverlapped(ks, overlapped_ptr, res, ToOverlappedExtendedError(res));
    ReturnU32(ctx, x_error_io_pending);
    return;
  }
  ReturnU32(ctx, res);
}

// Ordinal 0x0193 (403): XamInputGetKeystroke(user_index, flags, keystroke_ptr)
void XamInputGetKeystroke_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  const std::uint32_t keystroke_ptr = ArgGuestAddr(ctx, 2U);

  if (keystroke_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), keystroke_ptr, sizeof(GuestXInputKeystroke),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  hid::IInputSystem* hid = ks.input_system();
  if (hid == nullptr) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }

  const std::uint32_t requested_user =
      ((flags & input_flag_any_user) != 0U) ? hid::user_index_any : user_index;
  hid::XInputKeystroke host_ks{};
  const hid::InputResult res = hid->GetKeystroke(requested_user, flags, &host_ks);
  if (res != hid::InputResult::kSuccess) {
    ReturnU32(ctx, static_cast<std::uint32_t>(res));
    return;
  }

  GuestXInputKeystroke guest_ks{};
  guest_ks.virtual_key = host_ks.virtual_key;
  guest_ks.unicode = host_ks.unicode;
  guest_ks.flags = host_ks.flags;
  guest_ks.user_index = host_ks.user_index;
  guest_ks.hid_code = host_ks.hid_code;
  ks.memory()->CopyToGuest(keystroke_ptr, &guest_ks, sizeof(guest_ks));
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0194 (404): XamInputEnableAutobind(enable)
void XamInputEnableAutobind_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).set_input_autobind_enabled(ArgU32(ctx, 0U) != 0U);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0195 (405): XamInputRawState(user_index, state_ptr)
void XamInputRawState_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  const std::uint32_t state_ptr = ArgGuestAddr(ctx, 1U);
  if (state_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), state_ptr, sizeof(GuestXInputState),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  hid::IInputSystem* hid = ks.input_system();
  if (hid == nullptr) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }
  hid::XInputState host_state{};
  const std::uint32_t resolved_user = ResolveInputUserIndex(*hid, user_index);
  const hid::InputResult res = hid->GetRawState(resolved_user, &host_state);
  if (res != hid::InputResult::kSuccess) {
    ReturnU32(ctx, static_cast<std::uint32_t>(res));
    return;
  }
  GuestXInputState guest_state{};
  guest_state.packet_number = host_state.packet_number;
  guest_state.gamepad = ToGuestGamepad(host_state.gamepad);
  ks.memory()->CopyToGuest(state_ptr, &guest_state, sizeof(guest_state));
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x0198 (408): XamInputGetKeystrokeEx(user_index_ptr, flags, keystroke_ptr)
void XamInputGetKeystrokeEx_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t flags = ArgU32(ctx, 1U);
  const std::uint32_t keystroke_ptr = ArgGuestAddr(ctx, 2U);

  if (user_index_ptr == 0U || keystroke_ptr == 0U || ks.memory() == nullptr ||
      !detail::IsGuestRangeAccessible(*ks.memory(), user_index_ptr, sizeof(std::uint32_t),
                                      /*require_write=*/true) ||
      !detail::IsGuestRangeAccessible(*ks.memory(), keystroke_ptr, sizeof(GuestXInputKeystroke),
                                      /*require_write=*/true)) {
    ReturnU32(ctx, x_error_invalid_parameter);
    return;
  }
  hid::IInputSystem* hid = ks.input_system();
  if (hid == nullptr) {
    ReturnU32(ctx, x_error_device_not_connected);
    return;
  }

  const auto user_index = ks.memory()->Read<std::uint32_t>(user_index_ptr);
  const std::uint32_t requested_user =
      ((flags & input_flag_any_user) != 0U) ? hid::user_index_any : user_index;
  hid::XInputKeystroke host_ks{};
  const hid::InputResult res = hid->GetKeystroke(requested_user, flags, &host_ks);
  if (res != hid::InputResult::kSuccess) {
    ReturnU32(ctx, static_cast<std::uint32_t>(res));
    return;
  }

  ks.memory()->Write<std::uint32_t>(user_index_ptr, static_cast<std::uint32_t>(host_ks.user_index));

  GuestXInputKeystroke guest_ks{};
  guest_ks.virtual_key = host_ks.virtual_key;
  guest_ks.unicode = host_ks.unicode;
  guest_ks.flags = host_ks.flags;
  guest_ks.user_index = host_ks.user_index;
  guest_ks.hid_code = host_ks.hid_code;
  ks.memory()->CopyToGuest(keystroke_ptr, &guest_ks, sizeof(guest_ks));
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01A0 (416): XamEnableInactivityProcessing(user_index, enable)
void XamEnableInactivityProcessing_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t user_index = ArgU32(ctx, 0U);
  (void)user_index;
  const bool enable = (ArgU32(ctx, 1U) != 0U);
  GetXamState(ks).set_inactivity_processing_enabled(enable);
  ReturnU32(ctx, x_error_success);
}

// Ordinal 0x01A1 (417): XamResetInactivity()
void XamResetInactivity_Shim(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  GetXamState(ks).RecordInactivityReset(base::QueryHostUptimeNs());
  ReturnU32(ctx, x_error_success);
}

}  // namespace

std::size_t RegisterXamInputExports(KernelState& ks) {
  constexpr std::string_view lib = "xam.xex";
  detail::RegisterHleOrdinal(ks, lib, 0x0190U, "XamInputGetCapabilities",
                             &XamInputGetCapabilities_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0191U, "XamInputGetState", &XamInputGetState_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0192U, "XamInputSetState", &XamInputSetState_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0193U, "XamInputGetKeystroke", &XamInputGetKeystroke_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0194U, "XamInputEnableAutobind",
                             &XamInputEnableAutobind_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0195U, "XamInputRawState", &XamInputRawState_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x0198U, "XamInputGetKeystrokeEx",
                             &XamInputGetKeystrokeEx_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01A0U, "XamEnableInactivityProcessing",
                             &XamEnableInactivityProcessing_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x01A1U, "XamResetInactivity", &XamResetInactivity_Shim);
  detail::RegisterHleOrdinal(ks, lib, 0x02ADU, "XamInputGetCapabilitiesEx",
                             &XamInputGetCapabilitiesEx_Shim);
  return 10U;
}

}  // namespace xello::kernel::xam
