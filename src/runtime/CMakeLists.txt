# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-runtime
  SOURCES
    emulator.cc
    patcher.cc
    playtest_harness.cc
    telemetry.cc
    title_profile.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/runtime/emulator.h
    ${PROJECT_SOURCE_DIR}/include/xello/runtime/patcher.h
    ${PROJECT_SOURCE_DIR}/include/xello/runtime/playtest_harness.h
    ${PROJECT_SOURCE_DIR}/include/xello/runtime/telemetry.h
    ${PROJECT_SOURCE_DIR}/include/xello/runtime/title_profile.h
  PUBLIC_DEPS
    xello::base
    xello::memory
    xello::cpu-ppc
    xello::cpu-hir
    xello::cpu-a64
    xello::cpu-aot
    xello::vfs
    xello::kernel
    xello::gpu-common
    xello::gpu-ucode
    xello::gpu-metal4
    xello::apu
    xello::hid
    xello::net
)
