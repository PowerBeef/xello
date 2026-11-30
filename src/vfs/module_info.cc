// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/vfs/module_info.h"

#include "xmetal/base/version.h"

#include <zstd.h>

namespace xmetal::vfs {

std::string_view ModuleName() noexcept {
  (void)xmetal::base::ModuleName();
  (void)ZstdVersionNumber();
  return "xmetal-vfs";
}

std::uint32_t ZstdVersionNumber() noexcept {
  return static_cast<std::uint32_t>(ZSTD_versionNumber());
}

}  // namespace xmetal::vfs
