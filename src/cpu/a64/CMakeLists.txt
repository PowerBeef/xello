# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-cpu-a64
  SOURCES
    a64_backend.cc
    a64_code_cache.cc
    a64_cpu_features.cc
    a64_emitter.cc
    a64_exception_handler.cc
    a64_reservation.cc
    a64_seq_alu.cc
    a64_seq_ctrl.cc
    a64_seq_fpu.cc
    a64_seq_mem.cc
    a64_seq_vec.cc
    jit_code_writer.cc
    jit_symbol_table.cc
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/a64_backend.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/a64_code_cache.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/a64_cpu_features.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/a64_emitter.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/a64_exception_handler.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/a64_reservation.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/jit_code_writer.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/jit_symbol_table.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/a64/module_info.h
  PUBLIC_DEPS
    xello::base
    xello::memory
    xello::cpu-hir
    xello::cpu-ppc
    xbyak_aarch64::xbyak_aarch64
)
