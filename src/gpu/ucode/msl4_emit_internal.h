// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/ucode/msl4_emitter.h"

#include <array>
#include <cstdint>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu::ucode::detail {

struct EmitterContext {
  const ShaderModule& module;
  const EmitOptions& options;
  std::uint32_t gpr_array_size = 16U;
  bool memexport_active = false;
  bool ps_memexport_guard = false;
  bool rov_mode = false;
  bool domain_mode = false;
  bool compute_mode = false;
  bool void_vs_mode = false;
  bool mesh_vs_mode = false;
  bool tess_mesh_mode = false;
  bool emit_alpha_test = false;
  bool dual_source_hw = false;
  bool dual_source_prog = false;
  bool has_color0 = true;
  std::uint8_t active_color_mask = 0x1U;
  bool uses_vfetch = false;
  bool uses_tex_state = false;
  std::array<EdramBlendMode, max_color_targets> active_rt_blend_modes = {
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
  };
  std::uint8_t prog_blend_read_mask = 0U;
  std::array<TextureDimension, max_texture_bindings> declared_texture_dims{};
  std::array<bool, max_texture_bindings> has_declared_texture{};
  std::set<std::uint32_t> used_rgb_vfetch_slots;
  std::set<std::uint32_t> used_samplers;
  std::vector<std::string> warnings;
};

[[nodiscard]] constexpr bool IsRgbTextureBufferEligible(
    VertexFormat format, std::uint8_t stride, std::int32_t offset, std::uint32_t fetch_slot,
    bool is_signed = false, bool is_normalized = true, bool signed_rf_mode = false) noexcept {
  return !(is_signed && is_normalized && signed_rf_mode) &&
         VertexFormatIsPacked3Component(format) && ((stride % 3U) == 0U) && offset >= 0 &&
         ((offset % 3) == 0) && (vfetch_texture_buffer_base + fetch_slot) < 128U;
}

// Formatting, register indexing, subroutine signature, and masked assignment helpers
// (msl4_emit_preamble.cc).
[[nodiscard]] std::string Indent(std::uint32_t level);
[[nodiscard]] std::string FormatFloat(float v);
[[nodiscard]] std::string_view FormatMslChannel(SwizzleChannel ch) noexcept;
[[nodiscard]] std::string FormatGprIndex(std::uint32_t base, bool is_relative,
                                         RelativeRegister rel_reg, std::uint32_t max_gprs);
[[nodiscard]] std::string_view TextureTypeMsl(TextureDimension dim) noexcept;
[[nodiscard]] std::string FormatSubroutineParams(const EmitterContext& ctx);
[[nodiscard]] std::string FormatSubroutineCallArgs(const EmitterContext& ctx);
void EmitMaskedAssignVector(std::string_view lhs, std::string_view rhs_vec, std::uint8_t mask,
                            std::ostringstream& out, std::uint32_t indent);
void EmitMaskedAssignScalar(std::string_view lhs, std::string_view rhs_scalar, std::uint8_t mask,
                            std::ostringstream& out, std::uint32_t indent);

// Common preamble, eDRAM/ROV output-merger helpers, stage structs, and epilogue
// (msl4_emit_preamble.cc).
void EmitCommonPreamble(std::ostringstream& out, bool needs_vfetch_helpers, bool uses_memexport,
                        bool uses_cube_alu, bool uses_cube_tfetch, bool uses_transcendentals,
                        bool needs_compare_helper, bool uses_tex_sample,
                        bool uses_border_color_frac, bool emit_ps_memexport_queue = false,
                        std::uint32_t ps_memexport_queue_cap = 4U);
void EmitEdramBlendHelpers(std::ostringstream& out, bool uses_7e3, bool uses_pwl,
                           bool uses_16expand, bool uses_prog_blend_read);
void EmitRovEdramHelpers(std::ostringstream& out);
void EmitStageStructs(const ShaderModule& module, const EmitOptions& options, bool dual_source_hw,
                      bool dual_source_prog, std::ostringstream& out);
void EmitShaderEpilogue(const EmitterContext& ctx, std::ostringstream& out, std::uint32_t indent,
                        bool emit_void_return);

// Pull-model vfetch, texture fetch, and memexport emission (msl4_emit_fetch_memexport.cc).
void EmitVFetchHelpers(std::ostringstream& out);
void EmitMemExportHelpers(std::ostringstream& out, bool emit_ps_memexport_queue = false,
                          std::uint32_t ps_queue_capacity = 4U);
void EmitVFetchStmt(const IrVFetchStmt& vf, EmitterContext& ctx, std::ostringstream& out,
                    std::uint32_t indent);
void EmitTFetchStmt(const IrTFetchStmt& tf, EmitterContext& ctx, std::ostringstream& out,
                    std::uint32_t indent);
void EmitMemExportExportStmt(const IrExportStmt& ex, const std::string& src, bool scalar_src,
                             EmitterContext& ctx, std::ostringstream& out, std::uint32_t indent);

// ALU, export, kill, and control-flow block emission (msl4_emit_alu_cf.cc).
void EmitBlock(const ShaderBlock& block, EmitterContext& ctx, std::ostringstream& out,
               std::uint32_t indent, bool inside_subroutine, std::uint32_t saved_al_depth = 0U);

// Mesh-callable VS and hardware tessellation helpers & entry points (msl4_emit_mesh_tess.cc).
void EmitMeshCallableHelpers(std::ostringstream& out, bool emit_ucp);
void EmitTessDomainHelpers(std::ostringstream& out, bool emit_mesh_harness, bool emit_ucp);
void EmitMeshCallableEntry(const EmitterContext& ctx, std::string_view entry,
                           std::ostringstream& out);
void EmitTessMeshEntries(const EmitterContext& ctx, std::string_view entry,
                         std::string_view domain_fn_name, std::ostringstream& out);
void EmitTessComputeEntry(const EmitterContext& ctx, std::string_view entry,
                          std::string_view domain_fn_name, std::ostringstream& out);

}  // namespace xello::gpu::ucode::detail
