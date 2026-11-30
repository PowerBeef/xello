# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit tests for xmetal-base.
# Register new test translation units via target_sources(xmetal-tests PRIVATE ...).

target_sources(xmetal-tests PRIVATE
  clock_test.cc
  cvar_test.cc
  endian_bitops_crc32_test.cc
  logging_profiling_test.cc
  threading_test.cc
)

set_source_files_properties(cvar_test.cc PROPERTIES
  COMPILE_DEFINITIONS
    "XMETAL_DEFAULT_CONFIG_PATH=\"${PROJECT_SOURCE_DIR}/config/default.config.toml\""
)
