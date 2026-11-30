# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-apu
  SOURCES
    audio_system.cc
    null_audio_system.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/apu/audio_system.h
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
