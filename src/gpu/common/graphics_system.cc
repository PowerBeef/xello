// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/common/graphics_system.h"

#include "xello/memory/module_info.h"

namespace xello::gpu {

std::string_view ModuleName() noexcept {
  (void)xello::memory::ModuleName();
  return "xello-gpu-common";
}

}  // namespace xello::gpu
