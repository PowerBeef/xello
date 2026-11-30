// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/runtime/emulator.h"

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/version.h"
#include "xmetal/cpu/a64/module_info.h"
#include "xmetal/cpu/aot/module_info.h"
#include "xmetal/cpu/hir/module_info.h"
#include "xmetal/cpu/ppc/module_info.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/gpu/metal4/metal4_graphics_system.h"
#include "xmetal/gpu/ucode/module_info.h"
#include "xmetal/hid/input_system.h"
#include "xmetal/kernel/module_info.h"
#include "xmetal/memory/module_info.h"
#include "xmetal/vfs/module_info.h"

#include <array>

namespace xmetal::runtime {

Emulator::Emulator() noexcept : host_telemetry_(xmetal::base::QueryHostTelemetry()) {}

std::span<const std::string_view> Emulator::LinkedModules() noexcept {
  static const std::array<std::string_view, 14> modules = {
      xmetal::base::ModuleName(),       xmetal::memory::ModuleName(),
      xmetal::cpu::hir::ModuleName(),   xmetal::cpu::ppc::ModuleName(),
      xmetal::cpu::a64::ModuleName(),   xmetal::cpu::aot::ModuleName(),
      xmetal::vfs::ModuleName(),        xmetal::gpu::ModuleName(),
      xmetal::gpu::ucode::ModuleName(), xmetal::gpu::metal4::ModuleName(),
      xmetal::apu::ModuleName(),        xmetal::hid::ModuleName(),
      xmetal::kernel::ModuleName(),     ModuleName(),
  };
  return modules;
}

std::size_t Emulator::LinkedModuleCount() noexcept {
  return LinkedModules().size();
}

std::string_view ModuleName() noexcept {
  return "xmetal-runtime";
}

}  // namespace xmetal::runtime
