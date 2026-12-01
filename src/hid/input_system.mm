// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/hid/input_system.h"

#include "xello/base/version.h"

#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

namespace xello::hid {

std::string_view ModuleName() noexcept {
  (void)xello::base::ModuleName();
  return "xello-hid";
}

}  // namespace xello::hid
