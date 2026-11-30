// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/common/graphics_system.h"

#include "xmetal/memory/module_info.h"

namespace xmetal::gpu {

std::string_view NullGraphicsSystem::BackendName() const noexcept {
  return "null";
}

std::string_view ModuleName() noexcept {
  (void)xmetal::memory::ModuleName();
  return "xmetal-gpu-common";
}

}  // namespace xmetal::gpu
