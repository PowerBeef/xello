# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xmetal-kernel.

target_sources(xmetal-tests PRIVATE
  kernel_core_test.cc
  xam_xbdm_test.cc
  xboxkrnl_test.cc
  xex_loader_test.cc
)
