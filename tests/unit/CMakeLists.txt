# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_executable(xello-tests
  SOURCES
    phase0_smoke_test.cc
  DEPS
    xello::runtime
    xello::bridge
    Catch2::Catch2WithMain
)

target_compile_options(xello-tests PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
)

# Per-module unit test registration (disjoint ownership for parallel Phase 1+ workers).
add_subdirectory(base)
add_subdirectory(memory)
add_subdirectory(vfs)
add_subdirectory(kernel)
add_subdirectory(cpu/hir)
add_subdirectory(cpu/ppc)
add_subdirectory(cpu/a64)
add_subdirectory(cpu/aot)
add_subdirectory(runtime)
add_subdirectory(gpu/common)
add_subdirectory(gpu/ucode)
add_subdirectory(gpu/metal4)
add_subdirectory(apu)
add_subdirectory(hid)
add_subdirectory(net)

catch_discover_tests(xello-tests)
