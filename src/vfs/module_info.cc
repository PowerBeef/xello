// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/vfs/module_info.h"

#include "xello/base/version.h"

#include <zstd.h>

namespace xello::vfs {

std::string_view ModuleName() noexcept {
  (void)xello::base::ModuleName();
  (void)ZstdVersionNumber();
  return "xello-vfs";
}

std::uint32_t ZstdVersionNumber() noexcept {
  return static_cast<std::uint32_t>(ZSTD_versionNumber());
}

}  // namespace xello::vfs
