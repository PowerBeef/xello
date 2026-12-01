// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/ppc/module_info.h"

#include "xello/cpu/hir/module_info.h"
#include "xello/memory/module_info.h"

namespace xello::cpu::ppc {

std::string_view ModuleName() noexcept {
  (void)xello::cpu::hir::ModuleName();
  (void)xello::memory::ModuleName();
  return "xello-cpu-ppc";
}

}  // namespace xello::cpu::ppc
