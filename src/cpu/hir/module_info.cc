// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/hir/module_info.h"

#include "xmetal/base/version.h"

namespace xmetal::cpu::hir {

std::string_view ModuleName() noexcept {
  (void)xmetal::base::ModuleName();
  return "xmetal-cpu-hir";
}

}  // namespace xmetal::cpu::hir
