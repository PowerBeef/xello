# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-base
  SOURCES
    version.cc
    host_telemetry.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/version.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/host_telemetry.h
  PUBLIC_DEPS
    spdlog::spdlog
    tomlplusplus::tomlplusplus
)
