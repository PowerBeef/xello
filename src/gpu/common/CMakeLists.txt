# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-gpu-common
  SOURCES
    command_processor.cc
    edram_math.cc
    graphics_system.cc
    null_graphics_system.cc
    primitive_processor.cc
    register_file.cc
    texture_tiling.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/command_processor.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/edram_math.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/graphics_system.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/pm4.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/primitive_processor.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/registers.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/texture_tiling.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/common/xenos.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
)
