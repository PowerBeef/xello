# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-bridge
  SOURCES
    xello_bridge.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/bridge/xello_bridge_types.h
    ${PROJECT_SOURCE_DIR}/include/xello/bridge/xello_bridge.h
  PUBLIC_DEPS
    xello::runtime
)
