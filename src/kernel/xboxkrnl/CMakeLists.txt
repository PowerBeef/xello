# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-subsystem kernel HLE sources for xboxkrnl.exe.
# Register translation units via target_sources(xmetal-kernel PRIVATE ${CMAKE_CURRENT_LIST_DIR}/...).

target_sources(xmetal-kernel PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_audio.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_crypto_rtl_misc.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_io.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_memory.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_ordinals.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_threading.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_video.cc
)
