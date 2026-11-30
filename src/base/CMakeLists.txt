# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-base
  SOURCES
    clock.cc
    cvar.cc
    host_telemetry.cc
    logging.cc
    threading.cc
    version.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/bit_ops.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/clock.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/crc32.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/cvar.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/endian.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/host_telemetry.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/logging.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/profiling.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/threading.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/base/version.h
  PUBLIC_DEPS
    spdlog::spdlog
    tomlplusplus::tomlplusplus
)
