// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string_view>

namespace xmetal::cpu::a64 {

std::string_view ModuleName() noexcept;
std::string_view AssemblerVersion() noexcept;

}  // namespace xmetal::cpu::a64
