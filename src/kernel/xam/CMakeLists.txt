# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-subsystem kernel HLE sources for xam.xex.
# Register translation units via target_sources(xello-kernel PRIVATE ${CMAKE_CURRENT_LIST_DIR}/...).

target_sources(xello-kernel PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/content_manager.cc
  ${CMAKE_CURRENT_LIST_DIR}/profile_manager.cc
  ${CMAKE_CURRENT_LIST_DIR}/xam_avatar.cc
  ${CMAKE_CURRENT_LIST_DIR}/xam_content.cc
  ${CMAKE_CURRENT_LIST_DIR}/xam_input.cc
  ${CMAKE_CURRENT_LIST_DIR}/xam_misc.cc
  ${CMAKE_CURRENT_LIST_DIR}/xam_net.cc
  ${CMAKE_CURRENT_LIST_DIR}/xam_user.cc
)
