// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/kernel/module_info.h"

#include "xmetal/apu/audio_system.h"
#include "xmetal/cpu/a64/module_info.h"
#include "xmetal/cpu/ppc/module_info.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/hid/input_system.h"
#include "xmetal/memory/module_info.h"
#include "xmetal/vfs/module_info.h"

#include <mspack/mspack.h>

namespace xmetal::kernel {

std::string_view ModuleName() noexcept {
  (void)xmetal::memory::ModuleName();
  (void)xmetal::vfs::ModuleName();
  (void)xmetal::cpu::ppc::ModuleName();
  (void)xmetal::cpu::a64::ModuleName();
  (void)xmetal::gpu::ModuleName();
  (void)xmetal::apu::ModuleName();
  (void)xmetal::hid::ModuleName();
  (void)MspackLibraryVersion();
  return "xmetal-kernel";
}

int MspackLibraryVersion() noexcept {
  return mspack_version(MSPACK_VER_LIBRARY);
}

}  // namespace xmetal::kernel
