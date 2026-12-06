# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-gpu-metal4
  SOURCES
    display_link.mm
    edram_manager.mm
    edram_rov.mm
    mesh_pipeline.mm
    metal4_barrier_tracker.mm
    metal4_context.mm
    metal4_graphics_system.mm
    metalfx_presenter.mm
    neural_optical_flow.mm
    pipeline_cache.mm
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
)

target_compile_definitions(xello-gpu-metal4 PRIVATE
  XELLO_SHADERS_DIR="${PROJECT_SOURCE_DIR}/shaders"
)

target_compile_options(xello-gpu-metal4 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
)
