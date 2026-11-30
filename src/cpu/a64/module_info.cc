// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/a64/module_info.h"

#include "xmetal/cpu/hir/module_info.h"
#include "xmetal/cpu/ppc/module_info.h"
#include "xmetal/memory/module_info.h"

#include <xbyak_aarch64.h>

namespace xmetal::cpu::a64 {

std::string_view ModuleName() noexcept {
  (void)xmetal::cpu::hir::ModuleName();
  (void)xmetal::cpu::ppc::ModuleName();
  (void)xmetal::memory::ModuleName();
  return "xmetal-cpu-a64";
}

std::string_view AssemblerVersion() noexcept {
  const Xbyak_aarch64::Error ok(Xbyak_aarch64::ERR_NONE);
  (void)ok;
  return Xbyak_aarch64::CodeGenerator::getVersionString();
}

}  // namespace xmetal::cpu::a64
