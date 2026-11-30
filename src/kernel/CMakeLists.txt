# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-kernel
  SOURCES
    export_resolver.cc
    hle_abi.cc
    kernel_state.cc
    loader/xex_decrypt.cc
    loader/xex_headers.cc
    loader/xex_loader.cc
    module_info.cc
    object_table.cc
    xevent.cc
    xfile.cc
    xmutant.cc
    xnotify_listener.cc
    xobject.cc
    xsemaphore.cc
    xthread.cc
    xtimer.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/export_resolver.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/hle_abi.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/kernel_state.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/object_table.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xevent.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xex_headers.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xex_module.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xfile.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xmutant.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xnotify_listener.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xobject.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xsemaphore.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xthread.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xtimer.h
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

# Per-subsystem kernel HLE sources (disjoint ownership for parallel Phase 3 workers).
include(xboxkrnl/CMakeLists.txt)
include(xam/CMakeLists.txt)
include(xbdm/CMakeLists.txt)
