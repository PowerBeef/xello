# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-memory
  SOURCES
    dirty_tracker.cc
    guest_allocator.cc
    heap.cc
    memory.cc
    mmio.cc
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/memory/dirty_tracker.h
    ${PROJECT_SOURCE_DIR}/include/xello/memory/guest_allocator.h
    ${PROJECT_SOURCE_DIR}/include/xello/memory/heap.h
    ${PROJECT_SOURCE_DIR}/include/xello/memory/memory.h
    ${PROJECT_SOURCE_DIR}/include/xello/memory/mmio.h
    ${PROJECT_SOURCE_DIR}/include/xello/memory/module_info.h
  PRIVATE_DEPS
    xello::base
    tlsf::tlsf
)
