# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-gpu-metal4
  SOURCES
    display_link.mm
    edram_manager.mm
    edram_pass_continuation.mm
    edram_rov.mm
    edram_surface_cache.mm
    edram_tier_sync.mm
    mesh_pipeline.mm
    metal4_barrier_tracker.mm
    metal4_context.mm
    metal4_graphics_system.mm
    metal4_gs_constants.mm
    metal4_gs_draw_dispatch.mm
    metal4_gs_resolve_readback.mm
    metal4_gs_vrr_present.mm
    metalfx_presenter.mm
    neural_optical_flow.mm
    pipeline_cache.mm
    pipeline_cache_archive_io.mm
    pipeline_cache_key_hash.mm
    pipeline_cache_mesh_tess.mm
    pipeline_cache_render.mm
    texture_cache.mm
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/display_link.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/edram_manager.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/edram_rov.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/mesh_pipeline.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/metal4_barrier_tracker.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/metal4_context.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/metal4_graphics_system.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/metalfx_presenter.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/neural_optical_flow.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/pipeline_cache.h
    ${PROJECT_SOURCE_DIR}/include/xello/gpu/metal4/texture_cache.h
  PUBLIC_DEPS
    xello::base
    xello::memory
    xello::gpu-common
    xello::gpu-ucode
  FRAMEWORKS
    CoreGraphics
    Metal
    MetalFX
    QuartzCore
    Foundation
)

target_include_directories(xello-gpu-metal4 PRIVATE
  ${PROJECT_SOURCE_DIR}/shaders
  ${CMAKE_CURRENT_BINARY_DIR}/generated_shaders
)

# Sprint #13 P2-GPU-17 & Sprint #15 Wave 0: Generate C++ raw-string headers directly from canonical
# .metal shaders so mesh_pipeline.mm, metalfx_presenter.mm, and edram_tier_sync.mm carry zero
# hand-copied MSL source strings.
set(XELLO_METAL4_GENERATED_SHADERS_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated_shaders")
set(XELLO_METAL4_EMBED_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/embed_shader.cmake")
set(XELLO_METAL4_GENERATED_SHADER_HEADERS "")

function(xello_add_embedded_metal_shader SHADER_REL_PATH HEADER_NAME VAR_NAME)
  set(_input "${PROJECT_SOURCE_DIR}/shaders/${SHADER_REL_PATH}")
  set(_output "${XELLO_METAL4_GENERATED_SHADERS_DIR}/${HEADER_NAME}")
  add_custom_command(
    OUTPUT "${_output}"
    COMMAND ${CMAKE_COMMAND}
      -DINPUT=${_input}
      -DOUTPUT=${_output}
      -DVAR_NAME=${VAR_NAME}
      -P "${XELLO_METAL4_EMBED_SCRIPT}"
    DEPENDS "${_input}" "${XELLO_METAL4_EMBED_SCRIPT}"
    COMMENT "Embedding Metal 4.1 shader ${SHADER_REL_PATH} -> ${HEADER_NAME}"
    VERBATIM
  )
  list(APPEND XELLO_METAL4_GENERATED_SHADER_HEADERS "${_output}")
  set(XELLO_METAL4_GENERATED_SHADER_HEADERS "${XELLO_METAL4_GENERATED_SHADER_HEADERS}" PARENT_SCOPE)
endfunction()

xello_add_embedded_metal_shader(
  "edram/edram_tier_sync.metal"
  "embedded_edram_tier_sync.h"
  "k_edram_tier_sync_msl"
)
xello_add_embedded_metal_shader(
  "primitives/prim_rect_quad_mesh.metal"
  "embedded_prim_rect_quad_mesh.h"
  "k_prim_rect_quad_mesh_msl"
)
xello_add_embedded_metal_shader(
  "primitives/prim_point_sprite_mesh.metal"
  "embedded_prim_point_sprite_mesh.h"
  "k_prim_point_sprite_mesh_msl"
)
xello_add_embedded_metal_shader(
  "primitives/tess_patch_mesh.metal"
  "embedded_tess_patch_mesh.h"
  "k_tess_patch_mesh_msl"
)
xello_add_embedded_metal_shader(
  "presentation/present_blit.metal"
  "embedded_present_blit.h"
  "k_present_blit_msl"
)

target_sources(xello-gpu-metal4 PRIVATE
  ${XELLO_METAL4_GENERATED_SHADER_HEADERS}
)

# Sprint #13 P1-BUILD-03: Never embed local developer source paths into Release binaries.
target_compile_definitions(xello-gpu-metal4 PRIVATE
  $<$<NOT:$<CONFIG:Release>>:XELLO_SHADERS_DIR="${PROJECT_SOURCE_DIR}/shaders">
)

target_compile_options(xello-gpu-metal4 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
)
