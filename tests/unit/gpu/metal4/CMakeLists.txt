# Copyright (c) 2026 Xello Contributors
# SPDX-License-Identifier: BSD-3-Clause
#
# Per-module unit & E2E tests for xello-gpu-metal4.

target_sources(xello-tests PRIVATE
  edram_rov_test.mm
  edram_texture_test.mm
  mesh_pipeline_test.mm
  metal4_core_test.mm
  metalfx_display_test.mm
  phase7_memexport_test.mm
  shader_archive_test.mm
  sprint12_neural_flow_test.mm
  sprint2_d3d9_test.mm
  sprint3_metal4_test.mm
  sprint9_uma_lru_test.mm
)

target_include_directories(xello-tests PRIVATE
  ${PROJECT_SOURCE_DIR}/shaders
)
