// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/ppc/module_info.h"

#include "xmetal/cpu/hir/module_info.h"
#include "xmetal/memory/module_info.h"

namespace xmetal::cpu::ppc {

std::string_view ModuleName() noexcept {
  (void)xmetal::cpu::hir::ModuleName();
  (void)xmetal::memory::ModuleName();
  return "xmetal-cpu-ppc";
}

}  // namespace xmetal::cpu::ppc
