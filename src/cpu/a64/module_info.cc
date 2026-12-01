// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/module_info.h"

#include "xello/cpu/hir/module_info.h"
#include "xello/cpu/ppc/module_info.h"
#include "xello/memory/module_info.h"

#include <xbyak_aarch64.h>

namespace xello::cpu::a64 {

std::string_view ModuleName() noexcept {
  (void)xello::cpu::hir::ModuleName();
  (void)xello::cpu::ppc::ModuleName();
  (void)xello::memory::ModuleName();
  return "xello-cpu-a64";
}

std::string_view AssemblerVersion() noexcept {
  const Xbyak_aarch64::Error ok(Xbyak_aarch64::ERR_NONE);
  (void)ok;
  return Xbyak_aarch64::CodeGenerator::getVersionString();
}

}  // namespace xello::cpu::a64
