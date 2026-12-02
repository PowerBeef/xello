# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-vfs.
# Register new test translation units via target_sources(xello-tests PRIVATE ...).

target_sources(xello-tests PRIVATE
  hardening_vfs_test.cc
  sprint9_disc_tu_save_test.cc
  vfs_test.cc
)
