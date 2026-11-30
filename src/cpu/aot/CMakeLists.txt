# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-cpu-aot
  SOURCES
    aot_cache_manager.cc
    aot_compiler.cc
    aot_format.cc
    aot_loader.cc
    cfg_profiler.cc
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/aot/aot_cache_manager.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/aot/aot_compiler.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/aot/aot_format.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/aot/aot_loader.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/aot/cfg_profiler.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/aot/module_info.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::cpu-hir
    xmetal::cpu-ppc
    xmetal::cpu-a64
  PRIVATE_DEPS
    zstd::libzstd_static
    xbyak_aarch64::xbyak_aarch64
)
