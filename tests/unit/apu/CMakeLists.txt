# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xmetal-apu.

target_sources(xmetal-tests PRIVATE
  auhal_audio_system_test.cc
  spsc_ring_buffer_test.cc
  vdsp_mixer_test.cc
  xma_decoder_test.cc
)
