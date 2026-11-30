# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-subsystem kernel HLE sources for xbdm.xex.
# Register translation units via target_sources(xmetal-kernel PRIVATE ${CMAKE_CURRENT_LIST_DIR}/...).

target_sources(xmetal-kernel PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/xbdm.cc
)
