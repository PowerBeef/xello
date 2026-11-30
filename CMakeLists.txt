# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# X-Metal root CMake 4.5+ build graph:
#   - 15 acyclic C++23 / Obj-C++23 static libraries (build/<preset>/lib/)
#   - Pinned offline third_party/ submodules (isolated from xmetal-* warnings)
#   - xmetal-cli headless CLI & xmetal-tests Catch2/CTest suite

cmake_minimum_required(VERSION 4.0)

include(cmake/SetupAppleToolchain.cmake)

project(XMetal
  VERSION 0.1.0
  DESCRIPTION "Ground-up Xbox 360 emulator engineered natively for Apple Silicon, macOS 27, and Metal 4.1"
  LANGUAGES C CXX OBJC OBJCXX
)

if(NOT APPLE)
  message(FATAL_ERROR "X-Metal targets macOS 27.0+ on Apple Silicon exclusively.")
endif()

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  message(FATAL_ERROR
    "X-Metal must be compiled with Apple Clang 21 (found ${CMAKE_CXX_COMPILER_ID}). "
    "Use CMakePresets.json (macos-arm64-debug / profile / release).")
endif()

if(NOT DEFINED XMETAL_BUILD_CONFIG OR XMETAL_BUILD_CONFIG STREQUAL "")
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(XMETAL_BUILD_CONFIG "Debug" CACHE STRING "X-Metal build configuration label" FORCE)
  elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    set(XMETAL_BUILD_CONFIG "Profile" CACHE STRING "X-Metal build configuration label" FORCE)
  else()
    set(XMETAL_BUILD_CONFIG "Release" CACHE STRING "X-Metal build configuration label" FORCE)
  endif()
endif()

option(XMETAL_BUILD_CLI "Build xmetal-cli headless executable" ON)
option(XMETAL_BUILD_TESTS "Build xmetal-tests Catch2 unit test suite" ON)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

include(cmake/XMetalTargets.cmake)

# ==============================================================================
# Pinned third_party/ Submodules (strictly isolated from xmetal-* warning flags)
# ==============================================================================

# 1. spdlog (MIT, static -> build/<preset>/lib/libspdlog.a)
set(SPDLOG_BUILD_EXAMPLE OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_EXAMPLE_HO OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_TESTS_HO OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_BENCH OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_PIC ON CACHE BOOL "" FORCE)
set(SPDLOG_BUILD_WARNINGS OFF CACHE BOOL "" FORCE)
set(SPDLOG_INSTALL OFF CACHE BOOL "" FORCE)
set(SPDLOG_SYSTEM_INCLUDES ON CACHE BOOL "" FORCE)
add_subdirectory(third_party/spdlog SYSTEM EXCLUDE_FROM_ALL)
set_target_properties(spdlog PROPERTIES
  DEBUG_POSTFIX ""
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 2. tomlplusplus (MIT, header-only interface target)
set(tomlplusplus_REGENERATE OFF CACHE BOOL "" FORCE)
set(tomlplusplus_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(tomlplusplus_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(tomlplusplus_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(tomlplusplus_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/tomlplusplus SYSTEM EXCLUDE_FROM_ALL)

# 3. tlsf (BSD-3-Clause, static -> build/<preset>/lib/libtlsf.a)
# Upstream tlsf has no CMakeLists.txt; wrap cleanly without modifying third_party/tlsf/.
add_library(tlsf STATIC
  third_party/tlsf/tlsf.c
)
add_library(tlsf::tlsf ALIAS tlsf)
target_include_directories(tlsf SYSTEM PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/tlsf>
)
set_target_properties(tlsf PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 4. xbyak_aarch64 (Apache-2.0, static -> build/<preset>/lib/libxbyak_aarch64.a)
# Wrapped directly to avoid upstream export(PACKAGE) ~/.cmake writes, hardcoded -O3,
# and CMake < 3.10 deprecation notices while keeping third_party/xbyak_aarch64/ unmodified.
add_library(xbyak_aarch64 STATIC
  third_party/xbyak_aarch64/src/xbyak_aarch64_impl.cpp
  third_party/xbyak_aarch64/src/util_impl.cpp
)
add_library(xbyak_aarch64::xbyak_aarch64 ALIAS xbyak_aarch64)
target_include_directories(xbyak_aarch64 SYSTEM PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/xbyak_aarch64>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/xbyak_aarch64/src>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/xbyak_aarch64/xbyak_aarch64>
)
set_target_properties(xbyak_aarch64 PROPERTIES
  CXX_STANDARD 17
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 5. zstd (BSD-3-Clause, static -> build/<preset>/lib/libzstd.a)
set(ZSTD_BUILD_STATIC ON CACHE BOOL "" FORCE)
set(ZSTD_BUILD_SHARED OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_PROGRAMS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_CONTRIB OFF CACHE BOOL "" FORCE)
set(ZSTD_BUILD_DEPRECATED OFF CACHE BOOL "" FORCE)
set(ZSTD_LEGACY_SUPPORT OFF CACHE BOOL "" FORCE)
set(ZSTD_FRAMEWORK OFF CACHE BOOL "" FORCE)
add_subdirectory(third_party/zstd/build/cmake SYSTEM EXCLUDE_FROM_ALL)
add_library(zstd::libzstd_static ALIAS libzstd_static)
set_target_properties(libzstd_static PROPERTIES
  POSITION_INDEPENDENT_CODE ON
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 6. ZArchive (MIT, static -> build/<preset>/lib/libzarchive.a)
# Wrapped directly so ZArchive links strictly against our pinned offline libzstd_static
# submodule (never a host Homebrew/vcpkg zstd) and omits the standalone CLI tool.
add_library(zarchive STATIC
  third_party/zarchive/src/zarchivewriter.cpp
  third_party/zarchive/src/zarchivereader.cpp
  third_party/zarchive/src/sha_256.c
)
add_library(ZArchive::zarchive ALIAS zarchive)
target_include_directories(zarchive SYSTEM PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/zarchive/include>
)
target_link_libraries(zarchive PRIVATE zstd::libzstd_static)
set_target_properties(zarchive PROPERTIES
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS OFF
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
  POSITION_INDEPENDENT_CODE ON
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 7. libmspack (LGPL-2.1, SHARED -> build/<preset>/lib/libmspack.dylib)
# Per ADR-1 & ADR-4, libmspack MUST be built strictly as a dynamic library with
# @rpath/libmspack.dylib install name and embedded/signed in X-Metal.app/Contents/Frameworks/
# (NEVER merged into libxmetal_core.a). Wrapped cleanly with zero upstream modifications.
add_library(mspack SHARED
  third_party/libmspack/libmspack/mspack/system.c
  third_party/libmspack/libmspack/mspack/cabc.c
  third_party/libmspack/libmspack/mspack/cabd.c
  third_party/libmspack/libmspack/mspack/chmc.c
  third_party/libmspack/libmspack/mspack/chmd.c
  third_party/libmspack/libmspack/mspack/hlpc.c
  third_party/libmspack/libmspack/mspack/hlpd.c
  third_party/libmspack/libmspack/mspack/litc.c
  third_party/libmspack/libmspack/mspack/litd.c
  third_party/libmspack/libmspack/mspack/kwajc.c
  third_party/libmspack/libmspack/mspack/kwajd.c
  third_party/libmspack/libmspack/mspack/szddc.c
  third_party/libmspack/libmspack/mspack/szddd.c
  third_party/libmspack/libmspack/mspack/oabc.c
  third_party/libmspack/libmspack/mspack/oabd.c
  third_party/libmspack/libmspack/mspack/lzxc.c
  third_party/libmspack/libmspack/mspack/lzxd.c
  third_party/libmspack/libmspack/mspack/mszipc.c
  third_party/libmspack/libmspack/mspack/mszipd.c
  third_party/libmspack/libmspack/mspack/qtmc.c
  third_party/libmspack/libmspack/mspack/qtmd.c
  third_party/libmspack/libmspack/mspack/lzssd.c
  third_party/libmspack/libmspack/mspack/crc32.c
)
add_library(mspack::mspack ALIAS mspack)
target_include_directories(mspack SYSTEM PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/libmspack/libmspack>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/third_party/libmspack/libmspack/mspack>
)
target_compile_definitions(mspack PRIVATE
  HAVE_INTTYPES_H=1
  HAVE_LIMITS_H=1
  HAVE_FSEEKO=1
  HAVE_TOWLOWER=1
  SIZEOF_OFF_T=8
)
set_target_properties(mspack PROPERTIES
  OUTPUT_NAME "mspack"
  C_STANDARD 11
  C_STANDARD_REQUIRED ON
  C_EXTENSIONS ON
  POSITION_INDEPENDENT_CODE ON
  MACOSX_RPATH ON
  INSTALL_NAME_DIR "@rpath"
  BUILD_WITH_INSTALL_RPATH ON
  BUILD_WITH_INSTALL_NAME_DIR ON
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
)

# 8. Catch2 v3 (BSL-1.0, test-only -> build/<preset>/test_lib/ so it never enters libxmetal_core.a)
if(XMETAL_BUILD_TESTS)
  set(CATCH_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
  set(CATCH_INSTALL_EXTRAS OFF CACHE BOOL "" FORCE)
  set(CATCH_DEVELOPMENT_BUILD OFF CACHE BOOL "" FORCE)
  add_subdirectory(third_party/catch2 SYSTEM EXCLUDE_FROM_ALL)
  set_target_properties(Catch2 Catch2WithMain PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_lib"
  )
endif()

# ==============================================================================
# 15 Core X-Metal Libraries (Strict Acyclic Topological DAG Order)
# ==============================================================================
add_subdirectory(src/base)          # 1.  xmetal-base
add_subdirectory(src/memory)        # 2.  xmetal-memory
add_subdirectory(src/cpu/hir)       # 3.  xmetal-cpu-hir (xmetal-base ONLY)
add_subdirectory(src/cpu/ppc)       # 4.  xmetal-cpu-ppc
add_subdirectory(src/cpu/a64)       # 5.  xmetal-cpu-a64
add_subdirectory(src/cpu/aot)       # 6.  xmetal-cpu-aot
add_subdirectory(src/vfs)           # 7.  xmetal-vfs
add_subdirectory(src/gpu/common)    # 8.  xmetal-gpu-common
add_subdirectory(src/gpu/ucode)     # 9.  xmetal-gpu-ucode
add_subdirectory(src/gpu/metal4)    # 10. xmetal-gpu-metal4
add_subdirectory(src/apu)           # 11. xmetal-apu
add_subdirectory(src/hid)           # 12. xmetal-hid
add_subdirectory(src/kernel)        # 13. xmetal-kernel
add_subdirectory(src/runtime)       # 14. xmetal-runtime
add_subdirectory(src/bridge)        # 15. xmetal-bridge

# ==============================================================================
# Headless CLI & Automated CTest Unit Test Suite
# ==============================================================================
if(XMETAL_BUILD_CLI)
  add_subdirectory(src/cli)
endif()

if(XMETAL_BUILD_TESTS)
  enable_testing()
  include(Catch)
  add_subdirectory(tests/unit)
endif()
