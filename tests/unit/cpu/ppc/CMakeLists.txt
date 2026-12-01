# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-cpu-ppc.
# Register new test translation units via target_sources(xello-tests PRIVATE ...).

target_sources(xello-tests PRIVATE
  ppc_cfg_test.cc
  ppc_context_fpscr_test.cc
  ppc_decoder_test.cc
  ppc_emit_test.cc
  ppc_live_corpus_test.cc
)
