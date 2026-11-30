// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/ucode/module_info.h"

#include "xmetal/gpu/common/graphics_system.h"

namespace xmetal::gpu::ucode {

std::string_view ModuleName() noexcept {
  (void)xmetal::gpu::ModuleName();
  return "xmetal-gpu-ucode";
}

}  // namespace xmetal::gpu::ucode
