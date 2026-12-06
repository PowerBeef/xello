# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-base
  SOURCES
    clock.cc
    cvar.cc
    host_telemetry.cc
    logging.cc
    threading.cc
    version.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/base/bit_ops.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/clock.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/crc32.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/cvar.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/endian.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/host_telemetry.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/logging.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/profiling.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/threading.h
    ${PROJECT_SOURCE_DIR}/include/xello/base/version.h
  PUBLIC_DEPS
    spdlog::spdlog
  PRIVATE_DEPS
    tomlplusplus::tomlplusplus
)
