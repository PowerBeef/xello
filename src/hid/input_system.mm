// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/hid/input_system.h"

#include "xmetal/base/version.h"

#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

namespace xmetal::hid {

std::string_view NullInputSystem::BackendName() const noexcept { return "null"; }

std::string_view ModuleName() noexcept {
  (void)xmetal::base::ModuleName();
  return "xmetal-hid";
}

}  // namespace xmetal::hid
