// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/hid/input_system.h"

namespace xmetal::hid {

NullInputSystem::NullInputSystem() noexcept {
  users_[0].connected = true;
}

bool NullInputSystem::Initialize() {
  initialized_.store(true, std::memory_order_release);
  return true;
}

void NullInputSystem::Shutdown() {
  std::scoped_lock lock(mutex_);
  for (std::size_t i = 0U; i < users_.size(); ++i) {
    users_[i].state = XInputState{};
    users_[i].last_vibration = XInputVibration{};
    users_[i].connected = (i == 0U);
  }
  keystroke_queue_.clear();
  initialized_.store(false, std::memory_order_release);
}

InputResult NullInputSystem::GetState(std::uint32_t user_index, XInputState* out_state) {
  if (out_state == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  std::scoped_lock lock(mutex_);
  if (!users_[user_index].connected) {
    return InputResult::kDeviceNotConnected;
  }
  *out_state = users_[user_index].state;
  return InputResult::kSuccess;
}

InputResult NullInputSystem::SetState(std::uint32_t user_index, const XInputVibration& vibration) {
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  std::scoped_lock lock(mutex_);
  if (!users_[user_index].connected) {
    return InputResult::kDeviceNotConnected;
  }
  users_[user_index].last_vibration = vibration;
  return InputResult::kSuccess;
}

InputResult NullInputSystem::GetCapabilities(std::uint32_t user_index, std::uint32_t flags,
                                             XInputCapabilities* out_caps) {
  if (out_caps == nullptr) {
    return InputResult::kInvalidParameter;
  }
  if (flags != 0U && (flags & xinput_flag_gamepad) == 0U) {
    return InputResult::kInvalidParameter;
  }
  if (user_index >= max_input_users) {
    return InputResult::kDeviceNotConnected;
  }

  std::scoped_lock lock(mutex_);
  if (!users_[user_index].connected) {
    return InputResult::kDeviceNotConnected;
  }

  XInputCapabilities caps{};
  caps.type = xinput_devtype_gamepad;
  caps.sub_type = xinput_devsubtype_gamepad;
  caps.flags = xinput_caps_ffb_supported;
  caps.gamepad.buttons = xinput_button_standard_mask;
  caps.gamepad.left_trigger = 0xFFU;
  caps.gamepad.right_trigger = 0xFFU;
  caps.gamepad.thumb_lx = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_ly = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_rx = static_cast<std::int16_t>(0xFFC0);
  caps.gamepad.thumb_ry = static_cast<std::int16_t>(0xFFC0);
  caps.vibration.left_motor_speed = 0xFF00U;
  caps.vibration.right_motor_speed = 0xFF00U;
  *out_caps = caps;
  return InputResult::kSuccess;
}

InputResult NullInputSystem::GetKeystroke(std::uint32_t user_index, std::uint32_t flags,
                                          XInputKeystroke* out_keystroke) {
  (void)flags;
  if (out_keystroke == nullptr) {
    return InputResult::kInvalidParameter;
  }

  std::scoped_lock lock(mutex_);
  if (user_index != user_index_any) {
    if (user_index >= max_input_users || !users_[user_index].connected) {
      return InputResult::kDeviceNotConnected;
    }
  } else {
    bool any_connected = false;
    for (const auto& slot : users_) {
      if (slot.connected) {
        any_connected = true;
        break;
      }
    }
    if (!any_connected) {
      return InputResult::kDeviceNotConnected;
    }
  }

  for (auto it = keystroke_queue_.begin(); it != keystroke_queue_.end(); ++it) {
    const bool user_matches = (user_index == user_index_any) ? (it->user_index < max_input_users &&
                                                                users_[it->user_index].connected)
                                                             : (it->user_index == user_index);
    if (user_matches) {
      *out_keystroke = *it;
      keystroke_queue_.erase(it);
      return InputResult::kSuccess;
    }
  }

  return InputResult::kEmpty;
}

void NullInputSystem::SetVirtualState(std::uint32_t user_index, const XInputGamepad& gamepad) {
  if (user_index >= max_input_users) {
    return;
  }

  std::scoped_lock lock(mutex_);
  auto& slot = users_[user_index];
  if (slot.state.gamepad != gamepad) {
    slot.state.gamepad = gamepad;
    ++slot.state.packet_number;
  }
}

std::string_view NullInputSystem::BackendName() const noexcept {
  return "null";
}

void NullInputSystem::SetUserConnected(std::uint32_t user_index, bool connected) {
  if (user_index >= max_input_users) {
    return;
  }
  std::scoped_lock lock(mutex_);
  users_[user_index].connected = connected;
}

bool NullInputSystem::IsUserConnected(std::uint32_t user_index) const noexcept {
  if (user_index >= max_input_users) {
    return false;
  }
  std::scoped_lock lock(mutex_);
  return users_[user_index].connected;
}

XInputVibration NullInputSystem::GetLastVibration(std::uint32_t user_index) const noexcept {
  if (user_index >= max_input_users) {
    return XInputVibration{};
  }
  std::scoped_lock lock(mutex_);
  return users_[user_index].last_vibration;
}

void NullInputSystem::PushVirtualKeystroke(const XInputKeystroke& keystroke) {
  std::scoped_lock lock(mutex_);
  keystroke_queue_.push_back(keystroke);
}

}  // namespace xmetal::hid
