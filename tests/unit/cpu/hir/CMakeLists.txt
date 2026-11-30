# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xmetal-cpu-hir.
# Register new test translation units via target_sources(xmetal-tests PRIVATE ...).

target_sources(xmetal-tests PRIVATE
  hir_core_test.cc
  hir_coverage_test.cc
  hir_passes_test.cc
)
