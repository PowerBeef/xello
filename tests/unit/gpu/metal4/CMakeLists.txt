# Copyright (c) 2026 X-Metal Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit & E2E tests for xmetal-gpu-metal4.

target_sources(xmetal-tests PRIVATE
  edram_rov_test.mm
  edram_texture_test.mm
  mesh_pipeline_test.mm
  metal4_core_test.mm
  metalfx_display_test.mm
  phase7_memexport_test.mm
  shader_archive_test.mm
)

target_include_directories(xmetal-tests PRIVATE
  ${PROJECT_SOURCE_DIR}/shaders
)
