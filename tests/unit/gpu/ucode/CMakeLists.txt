# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-gpu-ucode.
# Register new test translation units via target_sources(xello-tests PRIVATE ...).

target_sources(xello-tests PRIVATE
  ucode_test.cc
)
