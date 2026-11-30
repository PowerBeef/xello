# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Platform-agnostic SSA HIR module: depends on xmetal::base ONLY.

xmetal_add_library(xmetal-cpu-hir
  SOURCES
    hir_builder.cc
    hir_module.cc
    hir_opcodes.cc
    hir_pass.cc
    module_info.cc
    passes/constant_propagation_pass.cc
    passes/context_promotion_pass.cc
    passes/control_flow_analysis_pass.cc
    passes/control_flow_simplification_pass.cc
    passes/dead_code_elimination_pass.cc
    passes/memory_sequence_combination_pass.cc
    passes/register_allocation_pass.cc
    passes/simplification_pass.cc
    passes/value_reduction_pass.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/hir_block.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/hir_builder.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/hir_instr.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/hir_module.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/hir_opcodes.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/hir_pass.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/hir_types.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/hir_value.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/module_info.h
  PUBLIC_DEPS
    xmetal::base
)
