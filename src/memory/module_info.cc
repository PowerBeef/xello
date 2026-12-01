// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/memory/module_info.h"

#include <tlsf.h>

namespace xello::memory {

std::string_view ModuleName() noexcept {
  return "xello-memory";
}

std::size_t TlsfControlBlockBytes() noexcept {
  return tlsf_size();
}

}  // namespace xello::memory
