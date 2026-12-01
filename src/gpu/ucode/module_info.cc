// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/ucode/module_info.h"

#include "xello/gpu/common/graphics_system.h"

namespace xello::gpu::ucode {

std::string_view ModuleName() noexcept {
  (void)xello::gpu::ModuleName();
  return "xello-gpu-ucode";
}

}  // namespace xello::gpu::ucode
