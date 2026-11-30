// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string_view>

namespace xmetal::base {

struct VersionDetails {
  std::string_view version;
  std::string_view build_config;
  std::string_view compiler;
  std::string_view target_arch;
  std::uint32_t module_count;
};

const VersionDetails& VersionInfo() noexcept;
const char* VersionString() noexcept;
const char* BuildConfigString() noexcept;
std::string_view ModuleName() noexcept;

}  // namespace xmetal::base
