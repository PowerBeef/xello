# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-runtime
  SOURCES
    emulator.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/runtime/emulator.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
    xmetal::cpu-ppc
    xmetal::cpu-hir
    xmetal::cpu-a64
    xmetal::cpu-aot
    xmetal::vfs
    xmetal::kernel
    xmetal::gpu-common
    xmetal::gpu-ucode
    xmetal::gpu-metal4
    xmetal::apu
    xmetal::hid
)
