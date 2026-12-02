# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-cpu-aot.

target_sources(xello-tests PRIVATE
  aot_cache_test.cc
  aot_hardening_test.cc
  aot_sprint3_opt_test.cc
  aot_sprint5_opt_test.cc
  aot_tier_parity_test.cc
)
