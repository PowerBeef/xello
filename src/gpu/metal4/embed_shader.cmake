# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Generates a C++23 raw-string header embedding a single .metal shader source file.
# Invoked at build time by src/gpu/metal4/CMakeLists.txt:
#   cmake -DINPUT=<src.metal> -DOUTPUT=<out.h> -DVAR_NAME=<ident> -P embed_shader.cmake

if(NOT DEFINED INPUT OR NOT DEFINED OUTPUT OR NOT DEFINED VAR_NAME)
  message(FATAL_ERROR "embed_shader.cmake requires -DINPUT, -DOUTPUT, and -DVAR_NAME")
endif()

file(READ "${INPUT}" SHADER_SOURCE)
string(FIND "${SHADER_SOURCE}" ")XELLO_GEN_MSL\"" HAS_COLLISION)
if(NOT HAS_COLLISION EQUAL -1)
  message(FATAL_ERROR "Shader ${INPUT} contains raw-string delimiter )XELLO_GEN_MSL\"")
endif()

get_filename_component(INPUT_BASENAME "${INPUT}" NAME)
get_filename_component(OUTPUT_DIR "${OUTPUT}" DIRECTORY)
file(MAKE_DIRECTORY "${OUTPUT_DIR}")

file(WRITE "${OUTPUT}"
"// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// AUTO-GENERATED from ${INPUT_BASENAME} -- DO NOT EDIT MANUALLY.

#pragma once

#include <string_view>

namespace xello::gpu::metal4::embedded_shaders {

// clang-format off
inline constexpr std::string_view ${VAR_NAME} = R\"XELLO_GEN_MSL(${SHADER_SOURCE})XELLO_GEN_MSL\";
// clang-format on

}  // namespace xello::gpu::metal4::embedded_shaders
")
