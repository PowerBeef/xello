// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string_view>

namespace xello::kernel {

std::string_view ModuleName() noexcept;
int MspackLibraryVersion() noexcept;

}  // namespace xello::kernel
