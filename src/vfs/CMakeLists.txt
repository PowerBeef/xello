# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-vfs
  SOURCES
    module_info.cc
    gdfx_parser.cc
    virtual_file_system.cc
    disc_image_device.cc
    zarchive_device.cc
    stfs_container_device.cc
    xcontent_device.cc
    host_path_device.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/module_info.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/vfs_file.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/vfs_entry.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/vfs_device.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/virtual_file_system.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/disc_image_device.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/zarchive_device.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/stfs_container_device.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/xcontent_device.h
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/host_path_device.h
  PUBLIC_DEPS
    xmetal::base
    ZArchive::zarchive
    zstd::libzstd_static
)
