# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-gpu-common
  SOURCES
    graphics_system.cc
    null_graphics_system.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/graphics_system.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
)
