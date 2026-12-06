# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-cpu-a64.
# Register new test translation units via target_sources(xello-tests PRIVATE ...).

target_sources(xello-tests PRIVATE
  a64_bink_idct_test.cc
  a64_concurrency_smc_test.cc
  a64_coverage_e2e_test.cc
  a64_emit_perf_test.cc
  a64_hardening_test.cc
  a64_ops_test.cc
  a64_oracle_equivalence_test.cc
  a64_sprint3_opt_test.cc
  ppc_a64_e2e_test.cc
)
