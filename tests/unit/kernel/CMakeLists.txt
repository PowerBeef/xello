# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xello-kernel.

target_sources(xello-tests PRIVATE
  hardening_sync_test.cc
  hardening_kernel_test.cc
  kernel_core_test.cc
  xam_xbdm_test.cc
  xboxkrnl_test.cc
  xex_loader_test.cc
)
