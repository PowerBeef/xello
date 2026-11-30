# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-hid
  SOURCES
    input_system.mm
    null_input_system.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/hid/input_system.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/hid/xinput_state.h
  PUBLIC_DEPS
    xmetal::base
  FRAMEWORKS
    GameController
    CoreHaptics
    Foundation
    AppKit
)

target_compile_options(xmetal-hid PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
)
