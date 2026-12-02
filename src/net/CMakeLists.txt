# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-net
  SOURCES
    mac_network_system.mm
    null_network_system.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/net/mac_network_system.h
    ${PROJECT_SOURCE_DIR}/include/xello/net/network_system.h
  PUBLIC_DEPS
    xello::base
  FRAMEWORKS
    Network
    Foundation
)

target_compile_options(xello-net PRIVATE
  $<$<COMPILE_LANGUAGE:OBJC,OBJCXX>:-fobjc-arc>
)
