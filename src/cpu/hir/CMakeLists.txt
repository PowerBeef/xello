# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Platform-agnostic SSA HIR module: depends on xmetal::base ONLY.

xmetal_add_library(xmetal-cpu-hir
  SOURCES
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/cpu/hir/module_info.h
  PUBLIC_DEPS
    xmetal::base
)
