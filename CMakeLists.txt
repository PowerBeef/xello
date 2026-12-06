# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Xello root CMake 4.5+ build graph:
#   - 16 acyclic C++23 / Obj-C++23 static libraries (build/<preset>/lib/)
#   - Pinned offline third_party/ submodules (isolated from xello-* warnings)
#   - xello-cli headless CLI & xello-tests Catch2/CTest suite

cmake_minimum_required(VERSION 4.0)

include(cmake/SetupAppleToolchain.cmake)

project(Xello
  VERSION 0.1.0
  DESCRIPTION "Ground-up Xbox 360 emulator engineered natively for Apple Silicon, macOS 27, and Metal 4.1"
  LANGUAGES C CXX OBJC OBJCXX
)

if(NOT APPLE)
  message(FATAL_ERROR "Xello targets macOS 27.0+ on Apple Silicon exclusively.")
endif()

if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
  message(FATAL_ERROR
    "Xello must be compiled with Apple Clang 21 (found ${CMAKE_CXX_COMPILER_ID}). "
    "Use CMakePresets.json (macos-arm64-debug / profile / release).")
endif()

if(NOT DEFINED XELLO_BUILD_CONFIG OR XELLO_BUILD_CONFIG STREQUAL "")
  if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    set(XELLO_BUILD_CONFIG "Debug" CACHE STRING "Xello build configuration label" FORCE)
  elseif(CMAKE_BUILD_TYPE STREQUAL "RelWithDebInfo")
    set(XELLO_BUILD_CONFIG "Profile" CACHE STRING "Xello build configuration label" FORCE)
  else()
    set(XELLO_BUILD_CONFIG "Release" CACHE STRING "Xello build configuration label" FORCE)
  endif()
endif()

option(XELLO_BUILD_CLI "Build xello-cli headless executable" ON)
option(XELLO_BUILD_TESTS "Build xello-tests Catch2 unit test suite" ON)

set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")

include(cmake/XelloTargets.cmake)

# ==============================================================================
# Pinned third_party/ Submodules (strictly isolated from xello-* warning flags)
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
# @rpath/libmspack.dylib install name and embedded/signed in Xello.app/Contents/Frameworks/
# (NEVER merged into libxello_core.a). Wrapped cleanly with zero upstream modifications.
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

# 8. ffmpeg-xma (LGPL-2.1, SHARED -> build/<preset>/lib/libavutil.dylib + libavcodec.dylib)
# Per ADR-1 & ADR-4, minimal XMA1/XMA2/WMAPro FFmpeg MUST be built strictly as dynamic
# libraries with @rpath/libavutil.dylib and @rpath/libavcodec.dylib install names, built
# out-of-tree into build/ffmpeg-xma/<preset>/ (zero writes inside third_party/ffmpeg-xma/),
# and embedded/signed in Xello.app/Contents/Frameworks/ (NEVER merged into libxello_core.a).
string(TOLOWER "${XELLO_BUILD_CONFIG}" _xello_cfg_lower)
set(XELLO_FFMPEG_PRESET "macos-arm64-${_xello_cfg_lower}")
set(XELLO_FFMPEG_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build/ffmpeg-xma/${XELLO_FFMPEG_PRESET}")
set(XELLO_FFMPEG_INCLUDE_DIR "${XELLO_FFMPEG_BUILD_DIR}/include")
set(XELLO_FFMPEG_AVUTIL_DYLIB "${CMAKE_BINARY_DIR}/lib/libavutil.dylib")
set(XELLO_FFMPEG_AVCODEC_DYLIB "${CMAKE_BINARY_DIR}/lib/libavcodec.dylib")

file(MAKE_DIRECTORY "${XELLO_FFMPEG_INCLUDE_DIR}")

set(_xello_ffmpeg_deps
  "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_ffmpeg_xma.sh"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/configure"
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/.git/modules/third_party/ffmpeg-xma/HEAD")
  list(APPEND _xello_ffmpeg_deps
    "${CMAKE_CURRENT_SOURCE_DIR}/.git/modules/third_party/ffmpeg-xma/HEAD"
  )
endif()
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/.git")
  if(IS_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/.git")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/.git/HEAD")
      list(APPEND _xello_ffmpeg_deps
        "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/.git/HEAD"
      )
    endif()
  else()
    file(READ "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/.git" _xello_ffmpeg_git_ref LIMIT 256)
    string(STRIP "${_xello_ffmpeg_git_ref}" _xello_ffmpeg_git_ref)
    if(_xello_ffmpeg_git_ref MATCHES "^gitdir: (.+)$")
      set(_xello_ffmpeg_gitdir "${CMAKE_MATCH_1}")
      if(NOT IS_ABSOLUTE "${_xello_ffmpeg_gitdir}")
        get_filename_component(_xello_ffmpeg_gitdir
          "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/${_xello_ffmpeg_gitdir}"
          ABSOLUTE
        )
      endif()
      if(EXISTS "${_xello_ffmpeg_gitdir}/HEAD")
        list(APPEND _xello_ffmpeg_deps "${_xello_ffmpeg_gitdir}/HEAD")
      endif()
    endif()
  endif()
endif()
file(GLOB_RECURSE _xello_ffmpeg_sources
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/libavcodec/*.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/libavcodec/*.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/libavcodec/*.S"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/libavutil/*.c"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/libavutil/*.h"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/ffmpeg-xma/libavutil/*.S"
)
list(APPEND _xello_ffmpeg_deps ${_xello_ffmpeg_sources})
list(REMOVE_DUPLICATES _xello_ffmpeg_deps)

add_custom_command(
  OUTPUT
    "${XELLO_FFMPEG_AVUTIL_DYLIB}"
    "${XELLO_FFMPEG_AVCODEC_DYLIB}"
    "${XELLO_FFMPEG_INCLUDE_DIR}/libavcodec/avcodec.h"
    "${XELLO_FFMPEG_INCLUDE_DIR}/libavutil/avutil.h"
    "${XELLO_FFMPEG_INCLUDE_DIR}/libavutil/avconfig.h"
  COMMAND "${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_ffmpeg_xma.sh"
          "${XELLO_FFMPEG_PRESET}"
          "${CMAKE_BINARY_DIR}/lib"
  DEPENDS
    ${_xello_ffmpeg_deps}
  COMMENT "Building minimal LGPL-2.1 ffmpeg-xma shared libraries (${XELLO_FFMPEG_PRESET})"
  VERBATIM
)

add_custom_target(ffmpeg_xma_build
  DEPENDS
    "${XELLO_FFMPEG_AVUTIL_DYLIB}"
    "${XELLO_FFMPEG_AVCODEC_DYLIB}"
    "${XELLO_FFMPEG_INCLUDE_DIR}/libavcodec/avcodec.h"
    "${XELLO_FFMPEG_INCLUDE_DIR}/libavutil/avutil.h"
    "${XELLO_FFMPEG_INCLUDE_DIR}/libavutil/avconfig.h"
)

add_library(ffmpeg_xma::avutil SHARED IMPORTED GLOBAL)
set_target_properties(ffmpeg_xma::avutil PROPERTIES
  IMPORTED_LOCATION "${XELLO_FFMPEG_AVUTIL_DYLIB}"
  IMPORTED_SONAME "@rpath/libavutil.dylib"
  INTERFACE_INCLUDE_DIRECTORIES "${XELLO_FFMPEG_INCLUDE_DIR}"
  INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${XELLO_FFMPEG_INCLUDE_DIR}"
)
add_dependencies(ffmpeg_xma::avutil ffmpeg_xma_build)

add_library(ffmpeg_xma::avcodec SHARED IMPORTED GLOBAL)
set_target_properties(ffmpeg_xma::avcodec PROPERTIES
  IMPORTED_LOCATION "${XELLO_FFMPEG_AVCODEC_DYLIB}"
  IMPORTED_SONAME "@rpath/libavcodec.dylib"
  INTERFACE_INCLUDE_DIRECTORIES "${XELLO_FFMPEG_INCLUDE_DIR}"
  INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${XELLO_FFMPEG_INCLUDE_DIR}"
  INTERFACE_LINK_LIBRARIES "ffmpeg_xma::avutil"
)
add_dependencies(ffmpeg_xma::avcodec ffmpeg_xma_build)

# 9. Catch2 v3 (BSL-1.0, test-only -> build/<preset>/test_lib/ so it never enters libxello_core.a)
if(XELLO_BUILD_TESTS)
  set(CATCH_INSTALL_DOCS OFF CACHE BOOL "" FORCE)
  set(CATCH_INSTALL_EXTRAS OFF CACHE BOOL "" FORCE)
  set(CATCH_DEVELOPMENT_BUILD OFF CACHE BOOL "" FORCE)
  add_subdirectory(third_party/catch2 SYSTEM EXCLUDE_FROM_ALL)
  set_target_properties(Catch2 Catch2WithMain PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/test_lib"
  )
endif()

# ==============================================================================
# 16 Core Xello Libraries (Strict Acyclic Topological DAG Order)
# ==============================================================================
add_subdirectory(src/base)          # 1.  xello-base
add_subdirectory(src/memory)        # 2.  xello-memory
add_subdirectory(src/cpu/hir)       # 3.  xello-cpu-hir (xello-base ONLY)
add_subdirectory(src/cpu/ppc)       # 4.  xello-cpu-ppc
add_subdirectory(src/cpu/a64)       # 5.  xello-cpu-a64
add_subdirectory(src/cpu/aot)       # 6.  xello-cpu-aot
add_subdirectory(src/vfs)           # 7.  xello-vfs
add_subdirectory(src/gpu/common)    # 8.  xello-gpu-common
add_subdirectory(src/gpu/ucode)     # 9.  xello-gpu-ucode
add_subdirectory(src/gpu/metal4)    # 10. xello-gpu-metal4
add_subdirectory(src/apu)           # 11. xello-apu
add_subdirectory(src/hid)           # 12. xello-hid
add_subdirectory(src/net)           # 13. xello-net
add_subdirectory(src/kernel)        # 14. xello-kernel
add_subdirectory(src/runtime)       # 15. xello-runtime
add_subdirectory(src/bridge)        # 16. xello-bridge

# ==============================================================================
# Headless CLI & Automated CTest Unit Test Suite
# ==============================================================================
if(XELLO_BUILD_CLI)
  add_subdirectory(src/cli)
endif()

if(XELLO_BUILD_TESTS)
  enable_testing()
  include(Catch)
  add_subdirectory(tests/unit)
  # Test-only third-party header dependencies (phase0_smoke_test, vfs_test,
  # aot_hardening_test) kept off library PUBLIC_DEPS per [P1-BUILD-04].
  target_link_libraries(xello-tests PRIVATE
    tlsf::tlsf
    tomlplusplus::tomlplusplus
    ZArchive::zarchive
    zstd::libzstd_static
  )
endif()
