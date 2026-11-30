// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <string_view>

namespace xmetal::memory {

std::string_view ModuleName() noexcept;
std::size_t TlsfControlBlockBytes() noexcept;

}  // namespace xmetal::memory
