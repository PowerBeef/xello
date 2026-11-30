# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_executable(xmetal-tests
  SOURCES
    phase0_smoke_test.cc
  DEPS
    xmetal::runtime
    xmetal::bridge
    Catch2::Catch2WithMain
)

# Per-module unit test registration (disjoint ownership for parallel Phase 1+ workers).
add_subdirectory(base)
add_subdirectory(memory)
add_subdirectory(vfs)
add_subdirectory(kernel)

catch_discover_tests(xmetal-tests)
