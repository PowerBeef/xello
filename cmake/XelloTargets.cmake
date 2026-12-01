# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Target helpers for Xello C++23 / Obj-C++23 libraries and executables.
# Strict -Wall -Wextra -Werror flags are scoped EXCLUSIVELY to xello-* targets
# and never leak onto third_party/ submodules.

include_guard(GLOBAL)

# Optional sanitizer instrumentation scoped EXCLUSIVELY to xello-* targets so third_party/
# submodules are never globally instrumented (BUG-17).
set(XELLO_SANITIZER "" CACHE STRING
  "Scoped sanitizer mode for xello-* targets only (empty, asan, or tsan)")
set_property(CACHE XELLO_SANITIZER PROPERTY STRINGS "" "asan" "tsan")

function(xello_apply_strict_warnings target_name)
  target_compile_options(${target_name} PRIVATE
    -Wall
    -Wextra
    -Werror
  )
endfunction()

function(xello_apply_sanitizers target_name)
  string(TOLOWER "${XELLO_SANITIZER}" _xello_san)
  if(_xello_san STREQUAL "")
    return()
  elseif(_xello_san STREQUAL "asan")
    target_compile_options(${target_name} PRIVATE
      -fno-omit-frame-pointer
      -fsanitize=address,undefined
      -fno-sanitize-recover=all
    )
    target_compile_definitions(${target_name} PRIVATE
      XELLO_SANITIZER=1
      # Disable libc++ ASan container-overflow annotations in xello-* targets so
      # linking uninstrumented third_party/ static libs (Catch2, spdlog) does not
      # trip false-positive container-overflow ODR checks.
      __SANITIZER_DISABLE_CONTAINER_OVERFLOW__=1
    )
    set(_xello_san_link_flags -fsanitize=address,undefined)
  elseif(_xello_san STREQUAL "tsan")
    target_compile_options(${target_name} PRIVATE
      -fno-omit-frame-pointer
      -fsanitize=thread
    )
    target_compile_definitions(${target_name} PRIVATE XELLO_SANITIZER=1)
    set(_xello_san_link_flags -fsanitize=thread)
  else()
    message(FATAL_ERROR
      "Unsupported XELLO_SANITIZER='${XELLO_SANITIZER}' (expected '', 'asan', or 'tsan')")
  endif()

  get_target_property(_xello_target_type ${target_name} TYPE)
  if(_xello_target_type STREQUAL "STATIC_LIBRARY")
    target_link_options(${target_name} INTERFACE ${_xello_san_link_flags})
  else()
    target_link_options(${target_name} PRIVATE ${_xello_san_link_flags})
  endif()
endfunction()

function(xello_apply_target_defaults target_name)
  xello_apply_strict_warnings(${target_name})
  xello_apply_sanitizers(${target_name})
endfunction()

function(xello_add_library target_name)
  set(options)
  set(one_value_args)
  set(multi_value_args
    SOURCES
    HEADERS
    PUBLIC_DEPS
    PRIVATE_DEPS
    FRAMEWORKS
    COMPILE_DEFINITIONS
  )
  cmake_parse_arguments(ARG "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN})

  if(NOT target_name MATCHES "^xello-")
    message(FATAL_ERROR "xello_add_library target '${target_name}' must start with 'xello-'")
  endif()
  if(NOT ARG_SOURCES)
    message(FATAL_ERROR "xello_add_library(${target_name}) requires at least one source file")
  endif()

  string(REGEX REPLACE "^xello-" "" short_name "${target_name}")

  add_library(${target_name} STATIC ${ARG_SOURCES} ${ARG_HEADERS})
  add_library(xello::${short_name} ALIAS ${target_name})

  target_include_directories(${target_name}
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )

  target_compile_features(${target_name} PUBLIC cxx_std_23)
  xello_apply_target_defaults(${target_name})

  target_compile_definitions(${target_name} PRIVATE
    XELLO_VERSION_STRING="${PROJECT_VERSION}"
    XELLO_BUILD_CONFIG="${XELLO_BUILD_CONFIG}"
    ${ARG_COMPILE_DEFINITIONS}
  )

  if(ARG_PUBLIC_DEPS)
    target_link_libraries(${target_name} PUBLIC ${ARG_PUBLIC_DEPS})
  endif()

  if(ARG_PRIVATE_DEPS)
    target_link_libraries(${target_name} PRIVATE ${ARG_PRIVATE_DEPS})
  endif()

  foreach(fw IN LISTS ARG_FRAMEWORKS)
    target_link_libraries(${target_name} PRIVATE "-framework ${fw}")
  endforeach()

  set_target_properties(${target_name} PROPERTIES
    ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib"
    POSITION_INDEPENDENT_CODE ON
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    OBJCXX_STANDARD 23
    OBJCXX_STANDARD_REQUIRED ON
    OBJCXX_EXTENSIONS OFF
  )
endfunction()

function(xello_add_executable target_name)
  set(options)
  set(one_value_args)
  set(multi_value_args
    SOURCES
    DEPS
    COMPILE_DEFINITIONS
  )
  cmake_parse_arguments(ARG "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN})

  if(NOT target_name MATCHES "^xello-")
    message(FATAL_ERROR "xello_add_executable target '${target_name}' must start with 'xello-'")
  endif()

  add_executable(${target_name} ${ARG_SOURCES})

  target_include_directories(${target_name}
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}
  )

  target_compile_features(${target_name} PRIVATE cxx_std_23)
  xello_apply_target_defaults(${target_name})

  target_compile_definitions(${target_name} PRIVATE
    XELLO_VERSION_STRING="${PROJECT_VERSION}"
    XELLO_BUILD_CONFIG="${XELLO_BUILD_CONFIG}"
    ${ARG_COMPILE_DEFINITIONS}
  )

  if(ARG_DEPS)
    target_link_libraries(${target_name} PRIVATE ${ARG_DEPS})
  endif()

  set_target_properties(${target_name} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin"
    MACOSX_RPATH ON
    BUILD_RPATH "@executable_path/../lib;@loader_path/../lib"
    INSTALL_RPATH "@executable_path/../lib;@loader_path/../lib"
    BUILD_WITH_INSTALL_RPATH ON
    CXX_STANDARD 23
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
  )
endfunction()
