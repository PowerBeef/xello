// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string_view>

namespace xmetal::kernel {

std::string_view ModuleName() noexcept;
int MspackLibraryVersion() noexcept;

}  // namespace xmetal::kernel
