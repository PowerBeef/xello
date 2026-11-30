# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-memory
  SOURCES
    dirty_tracker.cc
    guest_allocator.cc
    heap.cc
    memory.cc
    mmio.cc
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/memory/dirty_tracker.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/memory/guest_allocator.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/memory/heap.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/memory/memory.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/memory/mmio.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/memory/module_info.h
  PUBLIC_DEPS
    xmetal::base
    tlsf::tlsf
)
