# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-memory.
# Register new test translation units via target_sources(xello-tests PRIVATE ...).

target_sources(xello-tests PRIVATE
  dirty_tracker_test.cc
  guest_allocator_test.cc
  hardening_memory_test.cc
  memory_test.cc
  mmio_test.cc
)
