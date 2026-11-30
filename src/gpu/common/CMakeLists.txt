# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-gpu-common
  SOURCES
    command_processor.cc
    graphics_system.cc
    null_graphics_system.cc
    register_file.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/command_processor.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/graphics_system.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/pm4.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/registers.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/xenos.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
)
