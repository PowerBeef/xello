# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit & E2E tests for xmetal-gpu-metal4.

target_sources(xmetal-tests PRIVATE
  edram_texture_test.mm
  metal4_core_test.mm
)
