# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-cpu-a64
  SOURCES
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/a64/module_info.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
    xmetal::cpu-hir
    xmetal::cpu-ppc
    xbyak_aarch64::xbyak_aarch64
)
