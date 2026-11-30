# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Target helpers for X-Metal C++23 / Obj-C++23 libraries and executables.
# Strict -Wall -Wextra -Werror flags are scoped EXCLUSIVELY to xmetal-* targets
# and never leak onto third_party/ submodules.

include_guard(GLOBAL)

function(xmetal_apply_strict_warnings target_name)
  target_compile_options(${target_name} PRIVATE
    -Wall
    -Wextra
    -Werror
  )
endfunction()

function(xmetal_add_library target_name)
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

  if(NOT target_name MATCHES "^xmetal-")
    message(FATAL_ERROR "xmetal_add_library target '${target_name}' must start with 'xmetal-'")
  endif()
  if(NOT ARG_SOURCES)
    message(FATAL_ERROR "xmetal_add_library(${target_name}) requires at least one source file")
  endif()

  string(REGEX REPLACE "^xmetal-" "" short_name "${target_name}")

  add_library(${target_name} STATIC ${ARG_SOURCES} ${ARG_HEADERS})
  add_library(xmetal::${short_name} ALIAS ${target_name})

  target_include_directories(${target_name}
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )

  target_compile_features(${target_name} PUBLIC cxx_std_23)
  xmetal_apply_strict_warnings(${target_name})

  target_compile_definitions(${target_name} PRIVATE
    XMETAL_VERSION_STRING="${PROJECT_VERSION}"
    XMETAL_BUILD_CONFIG="${XMETAL_BUILD_CONFIG}"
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

function(xmetal_add_executable target_name)
  set(options)
  set(one_value_args)
  set(multi_value_args
    SOURCES
    DEPS
    COMPILE_DEFINITIONS
  )
  cmake_parse_arguments(ARG "${options}" "${one_value_args}" "${multi_value_args}" ${ARGN})

  if(NOT target_name MATCHES "^xmetal-")
    message(FATAL_ERROR "xmetal_add_executable target '${target_name}' must start with 'xmetal-'")
  endif()

  add_executable(${target_name} ${ARG_SOURCES})

  target_include_directories(${target_name}
    PRIVATE
      ${PROJECT_SOURCE_DIR}/include
      ${CMAKE_CURRENT_SOURCE_DIR}
  )

  target_compile_features(${target_name} PRIVATE cxx_std_23)
  xmetal_apply_strict_warnings(${target_name})

  target_compile_definitions(${target_name} PRIVATE
    XMETAL_VERSION_STRING="${PROJECT_VERSION}"
    XMETAL_BUILD_CONFIG="${XMETAL_BUILD_CONFIG}"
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
