// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string_view>

namespace xmetal::vfs {

std::string_view ModuleName() noexcept;
std::uint32_t ZstdVersionNumber() noexcept;

}  // namespace xmetal::vfs
