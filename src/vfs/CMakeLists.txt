# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause

xmetal_add_library(xmetal-vfs
  SOURCES
    module_info.cc
  HEADERS
    ${PROJECT_SOURCE_DIR}/include/xmetal/vfs/module_info.h
  PUBLIC_DEPS
    xmetal::base
    ZArchive::zarchive
    zstd::libzstd_static
)
