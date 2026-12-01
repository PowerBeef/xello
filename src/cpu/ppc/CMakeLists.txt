# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-cpu-ppc
  SOURCES
    module_info.cc
    ppc_cfg.cc
    ppc_decoder.cc
    ppc_disasm.cc
    ppc_emit_alu.cc
    ppc_emit_control.cc
    ppc_emit_fpu.cc
    ppc_emit_memory.cc
    ppc_emit_vmx128.cc
    ppc_fpscr.cc
    ppc_frontend.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/ppc/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/ppc/ppc_cfg.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/ppc/ppc_context.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/ppc/ppc_decoder.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/ppc/ppc_fpscr.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/ppc/ppc_frontend.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/ppc/ppc_opcode.h
  PUBLIC_DEPS
    xello::base
    xello::memory
    xello::cpu-hir
)
