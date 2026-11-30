// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/version.h"

#ifndef XMETAL_VERSION_STRING
#define XMETAL_VERSION_STRING "0.1.0"
#endif

#ifndef XMETAL_BUILD_CONFIG
#define XMETAL_BUILD_CONFIG "Debug"
#endif

namespace xmetal::base {

namespace {

constexpr std::uint32_t total_module_count = 15U;

}  // namespace

const VersionDetails& VersionInfo() noexcept {
  static const VersionDetails details{
      .version = XMETAL_VERSION_STRING,
      .build_config = XMETAL_BUILD_CONFIG,
      .compiler = __VERSION__,
      .target_arch = "arm64",
      .module_count = total_module_count,
  };
  return details;
}

const char* VersionString() noexcept {
  return XMETAL_VERSION_STRING;
}

const char* BuildConfigString() noexcept {
  return XMETAL_BUILD_CONFIG;
}

std::string_view ModuleName() noexcept {
  return "xmetal-base";
}

}  // namespace xmetal::base
