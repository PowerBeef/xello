# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-subsystem kernel HLE sources for xbdm.xex.
# Register translation units via target_sources(xello-kernel PRIVATE ${CMAKE_CURRENT_LIST_DIR}/...).

target_sources(xello-kernel PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/xbdm.cc
)
