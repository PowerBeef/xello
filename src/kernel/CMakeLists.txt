# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-kernel
  SOURCES
    export_resolver.cc
    hle_abi.cc
    kernel_state.cc
    loader/xex_decrypt.cc
    loader/xex_headers.cc
    loader/xex_loader.cc
    module_info.cc
    object_table.cc
    xboxkrnl/xboxkrnl_ldi.cc
    xevent.cc
    xfile.cc
    xmutant.cc
    xnotify_listener.cc
    xobject.cc
    xsemaphore.cc
    xthread.cc
    xtimer.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/export_resolver.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/hle_abi.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/kernel_state.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/object_table.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xevent.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xex_headers.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xex_module.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xfile.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xmutant.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xnotify_listener.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xobject.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xsemaphore.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xthread.h
    ${PROJECT_SOURCE_DIR}/include/xello/kernel/xtimer.h
  PUBLIC_DEPS
    xello::base
    xello::memory
    xello::vfs
    xello::cpu-ppc
  PRIVATE_DEPS
    xello::cpu-hir
    xello::cpu-a64
    xello::gpu-common
    xello::apu
    xello::hid
    xello::net
    tomlplusplus::tomlplusplus
    mspack::mspack
)

# Per-subsystem kernel HLE sources (disjoint ownership for parallel Phase 3 workers).
include(xboxkrnl/CMakeLists.txt)
include(xam/CMakeLists.txt)
include(xbdm/CMakeLists.txt)
