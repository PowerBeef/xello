# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-runtime and Wave 3A subsystem interfaces.

target_sources(xello-tests PRIVATE
  hardening_runtime_test.cc
  emulator_e2e_test.cc
  phase6_e2e_test.cc
  phase8_e2e_test.cc
  phase9_bridge_test.cc
  playtest_harness_test.cc
  profile_patcher_telemetry_test.cc
  subsystem_interfaces_test.cc
)
