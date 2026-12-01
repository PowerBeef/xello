// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <string_view>

namespace xello::memory {

std::string_view ModuleName() noexcept;
std::size_t TlsfControlBlockBytes() noexcept;

}  // namespace xello::memory
