# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-apu
  SOURCES
    audio_system.cc
    auhal_audio_system.cc
    auhal_driver.cc
    null_audio_system.cc
    vdsp_mixer.cc
    xaudio_bridge.cc
    xma_context.cc
    xma_decoder.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/audio_system.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/auhal_audio_system.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/auhal_driver.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/spsc_ring_buffer.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/vdsp_mixer.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/xaudio_bridge.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/xma_context.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/xma_decoder.h
  PUBLIC_DEPS
    xmetal::base
    xmetal::memory
  PRIVATE_DEPS
    ffmpeg_xma::avcodec
    ffmpeg_xma::avutil
  FRAMEWORKS
    AudioToolbox
    CoreAudio
    Accelerate
    CoreFoundation
)
