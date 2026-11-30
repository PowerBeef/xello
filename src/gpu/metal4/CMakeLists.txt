# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-gpu-metal4
  SOURCES
    display_link.mm
    edram_manager.mm
    edram_rov.mm
    mesh_pipeline.mm
    metal4_barrier_tracker.mm
    metal4_context.mm
    metal4_graphics_system.mm
    metalfx_presenter.mm
    pipeline_cache.mm
    texture_cache.mm
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/display_link.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/edram_manager.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/edram_rov.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/mesh_pipeline.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/metal4_barrier_tracker.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/metal4_context.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/metal4_graphics_system.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/metalfx_presenter.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/pipeline_cache.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/texture_cache.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
    xmetal::gpu-common
    xmetal::gpu-ucode
  FRAMEWORKS
    CoreGraphics
    Metal
    MetalFX
    QuartzCore
    Foundation
)

target_include_directories(xmetal-gpu-metal4 PRIVATE
  ${PROJECT_SOURCE_DIR}/shaders
)

target_compile_definitions(xmetal-gpu-metal4 PRIVATE
  XMETAL_SHADERS_DIR="${PROJECT_SOURCE_DIR}/shaders"
)

target_compile_options(xmetal-gpu-metal4 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
)
