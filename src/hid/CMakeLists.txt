# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-hid
  SOURCES
    gamepad_mapping.cc
    gc_driver.mm
    input_system.mm
    keyboard_driver.mm
    mac_input_system.mm
    null_input_system.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/hid/gamepad_mapping.h
    ${PROJECT_SOURCE_DIR}/include/xello/hid/gc_driver.h
    ${PROJECT_SOURCE_DIR}/include/xello/hid/input_system.h
    ${PROJECT_SOURCE_DIR}/include/xello/hid/keyboard_driver.h
    ${PROJECT_SOURCE_DIR}/include/xello/hid/mac_input_system.h
    ${PROJECT_SOURCE_DIR}/include/xello/hid/xinput_state.h
  PUBLIC_DEPS
    xello::base
  FRAMEWORKS
    GameController
    CoreHaptics
    Foundation
    AppKit
)

target_compile_options(xello-hid PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
)
