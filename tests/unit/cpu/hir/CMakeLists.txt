# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-cpu-hir.
# Register new test translation units via target_sources(xello-tests PRIVATE ...).

target_sources(xello-tests PRIVATE
  hir_core_test.cc
  hir_coverage_test.cc
  hir_passes_test.cc
)
