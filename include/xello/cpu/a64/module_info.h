// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string_view>

namespace xello::cpu::a64 {

std::string_view ModuleName() noexcept;
std::string_view AssemblerVersion() noexcept;

}  // namespace xello::cpu::a64
