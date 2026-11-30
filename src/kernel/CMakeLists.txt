# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-kernel
  SOURCES
    export_resolver.cc
    loader/xex_decrypt.cc
    loader/xex_headers.cc
    loader/xex_loader.cc
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/export_resolver.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xex_headers.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/kernel/xex_module.h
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
