# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-apu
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
    ${PROJECT_SOURCE_DIR}/include/xello/apu/audio_system.h
    ${PROJECT_SOURCE_DIR}/include/xello/apu/auhal_audio_system.h
    ${PROJECT_SOURCE_DIR}/include/xello/apu/auhal_driver.h
    ${PROJECT_SOURCE_DIR}/include/xello/apu/spsc_ring_buffer.h
    ${PROJECT_SOURCE_DIR}/include/xello/apu/vdsp_mixer.h
    ${PROJECT_SOURCE_DIR}/include/xello/apu/xaudio_bridge.h
    ${PROJECT_SOURCE_DIR}/include/xello/apu/xma_context.h
    ${PROJECT_SOURCE_DIR}/include/xello/apu/xma_decoder.h
  PUBLIC_DEPS
    xello::base
  PRIVATE_DEPS
    xello::memory
    ffmpeg_xma::avcodec
    ffmpeg_xma::avutil
  FRAMEWORKS
    AudioToolbox
    CoreAudio
    Accelerate
    CoreFoundation
)
