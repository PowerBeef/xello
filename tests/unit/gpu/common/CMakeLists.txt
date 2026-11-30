# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xmetal-gpu-common.
# Register new test translation units via target_sources(xmetal-tests PRIVATE ...).

target_sources(xmetal-tests PRIVATE
  edram_tiling_prim_test.cc
  pm4_test.cc
)
