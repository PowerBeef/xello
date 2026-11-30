# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-gpu-metal4
  SOURCES
    metal4_barrier_tracker.mm
    metal4_context.mm
    metal4_graphics_system.mm
    pipeline_cache.mm
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/metal4_barrier_tracker.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/metal4_context.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/metal4_graphics_system.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/gpu/metal4/pipeline_cache.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
    xmetal::gpu-common
    xmetal::gpu-ucode
  FRAMEWORKS
    Metal
    MetalFX
    QuartzCore
    Foundation
)

target_compile_options(xmetal-gpu-metal4 PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
)
