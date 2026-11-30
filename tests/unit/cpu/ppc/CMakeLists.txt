# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xmetal-cpu-ppc.
# Register new test translation units via target_sources(xmetal-tests PRIVATE ...).

target_sources(xmetal-tests PRIVATE
  ppc_cfg_test.cc
  ppc_context_fpscr_test.cc
  ppc_decoder_test.cc
  ppc_emit_test.cc
  ppc_live_corpus_test.cc
)
