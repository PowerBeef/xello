# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause

xello_add_library(xello-vfs
  SOURCES
    module_info.cc
    gdfx_parser.cc
    virtual_file_system.cc
    overlay_device.cc
    disc_image_device.cc
    zarchive_device.cc
    stfs_container_device.cc
    xcontent_device.cc
    host_path_device.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/vfs_file.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/vfs_entry.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/vfs_device.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/virtual_file_system.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/overlay_device.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/disc_image_device.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/zarchive_device.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/stfs_container_device.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/xcontent_device.h
    ${PROJECT_SOURCE_DIR}/include/xello/vfs/host_path_device.h
  PRIVATE_DEPS
    xello::base
    ZArchive::zarchive
    zstd::libzstd_static
)
