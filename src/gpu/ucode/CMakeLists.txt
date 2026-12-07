# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-gpu-ucode
  SOURCES
    module_info.cc
    msl4_emit_alu_cf.cc
    msl4_emit_fetch_memexport.cc
    msl4_emit_mesh_tess.cc
    msl4_emit_preamble.cc
    msl4_emitter.cc
    ucode_analyzer.cc
    ucode_decoder.cc
    ucode_ir.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/ucode/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/ucode/msl4_emitter.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/ucode/ucode.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/ucode/ucode_analyzer.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/ucode/ucode_decoder.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/ucode/ucode_ir.h
  PUBLIC_DEPS
    xello::base
  PRIVATE_DEPS
    xello::gpu-common
)
