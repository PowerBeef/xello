# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-bridge
  SOURCES
    bridge_internal.h
    bridge_lifecycle.cc
    bridge_package_probe.cc
    bridge_settings.cc
    xello_bridge.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/bridge/xello_bridge_types.h
    ${PROJECT_SOURCE_DIR}/include/xello/bridge/xello_bridge.h
  PRIVATE_DEPS
    xello::runtime
    xello::base
    xello::memory
    xello::cpu-hir
    xello::cpu-a64
    xello::cpu-aot
    xello::vfs
    xello::kernel
    xello::gpu-common
    xello::gpu-metal4
    xello::apu
    xello::hid
    xello::net
    tomlplusplus::tomlplusplus
  FRAMEWORKS
    CoreFoundation
)
