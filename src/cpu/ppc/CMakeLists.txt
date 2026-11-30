# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-cpu-ppc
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
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/ppc/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/ppc/ppc_cfg.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/ppc/ppc_context.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/ppc/ppc_decoder.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/ppc/ppc_fpscr.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/ppc/ppc_frontend.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/ppc/ppc_opcode.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
    xmetal::cpu-hir
)
