# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-bridge
  SOURCES
    xmetal_bridge.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/bridge/xmetal_bridge_types.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/bridge/xmetal_bridge.h
  PUBLIC_DEPS
    xmetal::runtime
)
