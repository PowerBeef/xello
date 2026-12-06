# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Pins Apple Clang 21 (XcodeDefault toolchain), C++23, arm64, macOS 27.0,
# compile_commands.json generation, and optional ccache acceleration.

include_guard(GLOBAL)

set(_xello_xcode_toolchain_bin
    "/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin")

if(NOT EXISTS "${_xello_xcode_toolchain_bin}/clang" OR NOT EXISTS "${_xello_xcode_toolchain_bin}/clang++")
  message(FATAL_ERROR
    "Xello requires Apple Clang 21 from Xcode.app at ${_xello_xcode_toolchain_bin}. "
    "Homebrew LLVM must not be used for linking Xello binaries.")
endif()

set(CMAKE_C_COMPILER "${_xello_xcode_toolchain_bin}/clang" CACHE FILEPATH "Apple Clang C compiler" FORCE)
set(CMAKE_CXX_COMPILER "${_xello_xcode_toolchain_bin}/clang++" CACHE FILEPATH "Apple Clang C++ compiler" FORCE)
set(CMAKE_OBJC_COMPILER "${_xello_xcode_toolchain_bin}/clang" CACHE FILEPATH "Apple Clang Objective-C compiler" FORCE)
set(CMAKE_OBJCXX_COMPILER "${_xello_xcode_toolchain_bin}/clang++" CACHE FILEPATH "Apple Clang Objective-C++ compiler" FORCE)

set(CMAKE_OSX_ARCHITECTURES "arm64" CACHE STRING "Target architecture (Apple Silicon arm64)" FORCE)
set(CMAKE_OSX_DEPLOYMENT_TARGET "27.0" CACHE STRING "Minimum supported macOS deployment target" FORCE)

set(CMAKE_C_STANDARD 17 CACHE STRING "Default C standard" FORCE)
set(CMAKE_C_STANDARD_REQUIRED ON CACHE BOOL "Require C standard" FORCE)
set(CMAKE_C_EXTENSIONS OFF CACHE BOOL "Disable GNU C extensions" FORCE)

set(CMAKE_CXX_STANDARD 23 CACHE STRING "Default C++ standard" FORCE)
set(CMAKE_CXX_STANDARD_REQUIRED ON CACHE BOOL "Require C++23 standard" FORCE)
set(CMAKE_CXX_EXTENSIONS OFF CACHE BOOL "Disable GNU C++ extensions" FORCE)

set(CMAKE_OBJCXX_STANDARD 23 CACHE STRING "Default Objective-C++ standard" FORCE)
set(CMAKE_OBJCXX_STANDARD_REQUIRED ON CACHE BOOL "Require Objective-C++23 standard" FORCE)
set(CMAKE_OBJCXX_EXTENSIONS OFF CACHE BOOL "Disable GNU Objective-C++ extensions" FORCE)

set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE BOOL "Emit compile_commands.json for clang-tidy" FORCE)
set(CMAKE_POSITION_INDEPENDENT_CODE ON CACHE BOOL "Build position-independent static archives" FORCE)

option(XELLO_ENABLE_CCACHE "Use ccache compiler launcher when available" ON)
if(XELLO_ENABLE_CCACHE)
  find_program(XELLO_CCACHE_EXECUTABLE
    NAMES ccache
    HINTS /opt/homebrew/bin /usr/local/bin
  )
  if(XELLO_CCACHE_EXECUTABLE)
    set(CMAKE_C_COMPILER_LAUNCHER "${XELLO_CCACHE_EXECUTABLE}" CACHE STRING "C compiler launcher" FORCE)
    set(CMAKE_CXX_COMPILER_LAUNCHER "${XELLO_CCACHE_EXECUTABLE}" CACHE STRING "C++ compiler launcher" FORCE)
    set(CMAKE_OBJC_COMPILER_LAUNCHER "${XELLO_CCACHE_EXECUTABLE}" CACHE STRING "ObjC compiler launcher" FORCE)
    set(CMAKE_OBJCXX_COMPILER_LAUNCHER "${XELLO_CCACHE_EXECUTABLE}" CACHE STRING "ObjC++ compiler launcher" FORCE)
  endif()
endif()

# Retain real DWARF N_OSO object paths for Release ThinLTO binaries so nm -pa
# and dsymutil can symbolize Release artifacts cleanly. Using a per-target path
# relative to CMAKE_BINARY_DIR avoids parallel-link races and spaces in paths;
# Apple ld canonicalizes N_OSO entries to the absolute path on disk.
if(NOT DEFINED _XELLO_LTO_OSO_CONFIGURED)
  set(_XELLO_LTO_OSO_CONFIGURED TRUE)
  add_link_options(
    "$<$<AND:$<CONFIG:Release>,$<OR:$<STREQUAL:$<TARGET_PROPERTY:TYPE>,EXECUTABLE>,$<STREQUAL:$<TARGET_PROPERTY:TYPE>,SHARED_LIBRARY>>>:LINKER:-object_path_lto,lto_$<TARGET_PROPERTY:NAME>.tmp>"
  )
endif()
