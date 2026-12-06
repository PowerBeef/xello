# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-subsystem kernel HLE sources for xboxkrnl.exe.
# Register translation units via target_sources(xello-kernel PRIVATE ${CMAKE_CURRENT_LIST_DIR}/...).

target_sources(xello-kernel PRIVATE
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_audio.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_io.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_memory.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_module_hal.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_ordinals.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_rtl_string_printf.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_seh_unwind.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_threading.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_video.cc
  ${CMAKE_CURRENT_LIST_DIR}/xboxkrnl_xe_crypt.cc
)
