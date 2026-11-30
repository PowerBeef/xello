// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/audio_system.h"

#include "xmetal/memory/module_info.h"

namespace xmetal::apu {

std::string_view NullAudioSystem::BackendName() const noexcept {
  return "null";
}

std::string_view ModuleName() noexcept {
  (void)xmetal::memory::ModuleName();
  return "xmetal-apu";
}

}  // namespace xmetal::apu
