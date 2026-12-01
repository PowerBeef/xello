# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-runtime
  SOURCES
    emulator.cc
    patcher.cc
    playtest_harness.cc
    telemetry.cc
    title_profile.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/runtime/emulator.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/runtime/patcher.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/runtime/playtest_harness.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/runtime/telemetry.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/runtime/title_profile.h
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
