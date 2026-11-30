# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xmetal-cpu-a64.
# Register new test translation units via target_sources(xmetal-tests PRIVATE ...).

target_sources(xmetal-tests PRIVATE
  a64_concurrency_smc_test.cc
  a64_coverage_e2e_test.cc
  a64_ops_test.cc
  ppc_a64_e2e_test.cc
)
