# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-gpu-common
  SOURCES
    command_processor.cc
    edram_math.cc
    graphics_system.cc
    null_graphics_system.cc
    primitive_processor.cc
    register_file.cc
    texture_tiling.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/common/command_processor.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/common/edram_math.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/common/graphics_system.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/common/pm4.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/common/primitive_processor.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/common/registers.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/common/texture_tiling.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/common/xenos.h
  PUBLIC_DEPS
    xello::base
  PRIVATE_DEPS
    xello::memory
)
