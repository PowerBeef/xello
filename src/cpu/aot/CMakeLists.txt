# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-cpu-aot
  SOURCES
    aot_cache_manager.cc
    aot_compiler.cc
    aot_format.cc
    aot_loader.cc
    cfg_profiler.cc
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/aot/aot_cache_manager.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/aot/aot_compiler.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/aot/aot_format.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/aot/aot_loader.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/aot/cfg_profiler.h
    ${PROJECT_SOURCE_DIR}/include/xello/cpu/aot/module_info.h
  PUBLIC_DEPS
    xello::base
    xello::cpu-hir
    xello::cpu-ppc
    xello::cpu-a64
  PRIVATE_DEPS
    zstd::libzstd_static
    xbyak_aarch64::xbyak_aarch64
)
