# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-gpu-ucode
  SOURCES
    module_info.cc
    msl4_emitter.cc
    ucode_analyzer.cc
    ucode_decoder.cc
    ucode_ir.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/ucode/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/ucode/msl4_emitter.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/ucode/ucode.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/ucode/ucode_analyzer.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/ucode/ucode_decoder.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/ucode/ucode_ir.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::gpu-common
)
