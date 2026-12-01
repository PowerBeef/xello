# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-apu.

target_sources(xello-tests PRIVATE
  hardening_apu_test.cc
  auhal_audio_system_test.cc
  spsc_ring_buffer_test.cc
  vdsp_mixer_test.cc
  xma_decoder_test.cc
)
