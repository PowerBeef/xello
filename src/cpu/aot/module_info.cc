// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/aot/module_info.h"

#include "xmetal/cpu/a64/module_info.h"
#include "xmetal/cpu/hir/module_info.h"
#include "xmetal/cpu/ppc/module_info.h"

namespace xmetal::cpu::aot {

std::string_view ModuleName() noexcept {
  (void)xmetal::cpu::hir::ModuleName();
  (void)xmetal::cpu::ppc::ModuleName();
  (void)xmetal::cpu::a64::ModuleName();
  return "xmetal-cpu-aot";
}

}  // namespace xmetal::cpu::aot
