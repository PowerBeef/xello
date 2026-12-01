// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/kernel/module_info.h"

#include "xello/apu/audio_system.h"
#include "xello/cpu/a64/module_info.h"
#include "xello/cpu/ppc/module_info.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/hid/input_system.h"
#include "xello/memory/module_info.h"
#include "xello/vfs/module_info.h"

#include <mspack/mspack.h>

namespace xello::kernel {

std::string_view ModuleName() noexcept {
  (void)xello::memory::ModuleName();
  (void)xello::vfs::ModuleName();
  (void)xello::cpu::ppc::ModuleName();
  (void)xello::cpu::a64::ModuleName();
  (void)xello::gpu::ModuleName();
  (void)xello::apu::ModuleName();
  (void)xello::hid::ModuleName();
  (void)MspackLibraryVersion();
  return "xello-kernel";
}

int MspackLibraryVersion() noexcept {
  return mspack_version(MSPACK_VER_LIBRARY);
}

}  // namespace xello::kernel
