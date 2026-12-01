// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/aot/module_info.h"

#include "xello/cpu/a64/module_info.h"
#include "xello/cpu/hir/module_info.h"
#include "xello/cpu/ppc/module_info.h"

namespace xello::cpu::aot {

std::string_view ModuleName() noexcept {
  (void)xello::cpu::hir::ModuleName();
  (void)xello::cpu::ppc::ModuleName();
  (void)xello::cpu::a64::ModuleName();
  return "xello-cpu-aot";
}

}  // namespace xello::cpu::aot
