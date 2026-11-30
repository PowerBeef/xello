# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-cpu-aot
  SOURCES
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/aot/module_info.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::cpu-hir
    xmetal::cpu-ppc
    xmetal::cpu-a64
  PRIVATE_DEPS
    zstd::libzstd_static
)
