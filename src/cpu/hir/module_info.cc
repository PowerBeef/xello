// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/module_info.h"

#include "xello/base/version.h"

namespace xello::cpu::hir {

std::string_view ModuleName() noexcept {
  (void)xello::base::ModuleName();
  return "xello-cpu-hir";
}

}  // namespace xello::cpu::hir
