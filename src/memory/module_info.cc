// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/memory/module_info.h"

#include <tlsf.h>

namespace xmetal::memory {

std::string_view ModuleName() noexcept {
  return "xmetal-memory";
}

std::size_t TlsfControlBlockBytes() noexcept {
  return tlsf_size();
}

}  // namespace xmetal::memory
