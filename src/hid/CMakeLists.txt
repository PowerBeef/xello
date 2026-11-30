# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-hid
  SOURCES
    input_system.mm
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/hid/input_system.h
  PUBLIC_DEPS
    xmetal::base
  FRAMEWORKS
    GameController
    CoreHaptics
    Foundation
)
