# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-cpu-ppc
  SOURCES
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/ppc/module_info.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
    xmetal::cpu-hir
)
