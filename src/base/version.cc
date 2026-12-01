// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/version.h"

#ifndef XELLO_VERSION_STRING
#define XELLO_VERSION_STRING "0.1.0"
#endif

#ifndef XELLO_BUILD_CONFIG
#define XELLO_BUILD_CONFIG "Debug"
#endif

namespace xello::base {

namespace {

constexpr std::uint32_t total_module_count = 15U;

}  // namespace

const VersionDetails& VersionInfo() noexcept {
  static const VersionDetails details{
      .version = XELLO_VERSION_STRING,
      .build_config = XELLO_BUILD_CONFIG,
      .compiler = __VERSION__,
      .target_arch = "arm64",
      .module_count = total_module_count,
  };
  return details;
}

const char* VersionString() noexcept {
  return XELLO_VERSION_STRING;
}

const char* BuildConfigString() noexcept {
  return XELLO_BUILD_CONFIG;
}

std::string_view ModuleName() noexcept {
  return "xello-base";
}

}  // namespace xello::base
