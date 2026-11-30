# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-kernel
  SOURCES
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/module_info.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
    xmetal::vfs
    xmetal::cpu-ppc
    xmetal::cpu-a64
    xmetal::gpu-common
    xmetal::apu
    xmetal::hid
  PRIVATE_DEPS
    mspack::mspack
)
