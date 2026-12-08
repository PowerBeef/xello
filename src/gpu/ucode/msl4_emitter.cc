// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/ucode/msl4_emitter.h"

#include "xello/gpu/common/registers.h"

#include "msl4_emit_internal.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <format>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace xello::gpu::ucode {

namespace {

void CheckModuleFeatures(const ShaderBlock& block, const detail::EmitterContext& ctx,
                         bool& uses_vfetch, bool& uses_cube_alu, bool& uses_cube_tfetch,
                         bool& uses_transcendentals, bool& uses_tex_state, bool& uses_tex_sample,
                         bool& uses_border_color_frac) {
  for (const auto& stmt : block.stmts) {
    if (stmt.kind == ShaderStmtKind::kVFetch) {
      uses_vfetch = true;
    } else if (stmt.kind == ShaderStmtKind::kAlu) {
      if (stmt.alu.has_vector && stmt.alu.vector_opc == AluVectorOpcode::kCube) {
        uses_cube_alu = true;
      }
      if (stmt.alu.has_scalar) {
        switch (stmt.alu.scalar_opc) {
          case AluScalarOpcode::kExpIeee:
          case AluScalarOpcode::kLogClamp:
          case AluScalarOpcode::kLogIeee:
          case AluScalarOpcode::kRecipClamp:
          case AluScalarOpcode::kRecipFf:
          case AluScalarOpcode::kRecipIeee:
          case AluScalarOpcode::kRecipSqClamp:
          case AluScalarOpcode::kRecipSqFf:
          case AluScalarOpcode::kRecipSqIeee:
            uses_transcendentals = true;
            break;
          default:
            break;
        }
      }
    } else if (stmt.kind == ShaderStmtKind::kTFetch) {
      uses_tex_state = true;
      if (stmt.tfetch.opcode == FetchOpcode::kTextureFetch) {
        uses_tex_sample = true;
      } else if (stmt.tfetch.opcode == FetchOpcode::kGetTextureBorderColorFrac) {
        uses_border_color_frac = true;
      }
      const TextureDimension eff_dim = (stmt.tfetch.fetch_slot < max_texture_bindings &&
                                        ctx.has_declared_texture[stmt.tfetch.fetch_slot])
                                           ? ctx.declared_texture_dims[stmt.tfetch.fetch_slot]
                                           : stmt.tfetch.dimension;
      if (eff_dim == TextureDimension::kCube) {
        uses_cube_tfetch = true;
      }
    } else if (stmt.kind == ShaderStmtKind::kIf) {
      CheckModuleFeatures(stmt.if_stmt.then_stmts, ctx, uses_vfetch, uses_cube_alu,
                          uses_cube_tfetch, uses_transcendentals, uses_tex_state, uses_tex_sample,
                          uses_border_color_frac);
      CheckModuleFeatures(stmt.if_stmt.else_stmts, ctx, uses_vfetch, uses_cube_alu,
                          uses_cube_tfetch, uses_transcendentals, uses_tex_state, uses_tex_sample,
                          uses_border_color_frac);
    } else if (stmt.kind == ShaderStmtKind::kLoop) {
      CheckModuleFeatures(stmt.loop_stmt.body, ctx, uses_vfetch, uses_cube_alu, uses_cube_tfetch,
                          uses_transcendentals, uses_tex_state, uses_tex_sample,
                          uses_border_color_frac);
    } else if (stmt.kind == ShaderStmtKind::kCfStateMachine) {
      for (const auto& cf_case : stmt.cf_state_machine.cases) {
        CheckModuleFeatures(cf_case.body, ctx, uses_vfetch, uses_cube_alu, uses_cube_tfetch,
                            uses_transcendentals, uses_tex_state, uses_tex_sample,
                            uses_border_color_frac);
      }
    }
  }
}

}  // namespace

EmitResult EmitMsl4(const ShaderModule& module, const EmitOptions& options) {
  EmitResult result{};
  const ShaderMetadata& meta = module.metadata;

  if (options.tessellation_domain_mode && module.shader_type != ShaderType::kVertex) {
    result.error = "tessellation_domain_mode is only valid for vertex shaders.";
    return result;
  }
  if (options.compute_memexport_mode && module.shader_type != ShaderType::kVertex) {
    result.error = "compute_memexport_mode is only valid for vertex shaders.";
    return result;
  }
  if (options.rasterization_disabled_memexport && module.shader_type != ShaderType::kVertex) {
    result.error = "rasterization_disabled_memexport is only valid for vertex shaders.";
    return result;
  }
  if (options.rov_edram_mode && module.shader_type != ShaderType::kPixel) {
    result.error = "rov_edram_mode is only valid for pixel shaders.";
    return result;
  }
  if (options.emit_mesh_callable_vs && module.shader_type != ShaderType::kVertex) {
    result.error = "emit_mesh_callable_vs is only valid for vertex shaders.";
    return result;
  }
  if (options.emit_mesh_callable_vs &&
      (options.tessellation_domain_mode || options.emit_tess_mesh_vs ||
       options.compute_memexport_mode || options.rasterization_disabled_memexport)) {
    result.error =
        "emit_mesh_callable_vs cannot be combined with domain/tess/compute/void memexport modes.";
    return result;
  }
  if (options.emit_tess_mesh_vs && module.shader_type != ShaderType::kVertex) {
    result.error = "emit_tess_mesh_vs is only valid for vertex shaders.";
    return result;
  }
  if (options.emit_tess_mesh_vs &&
      (options.compute_memexport_mode || options.rasterization_disabled_memexport)) {
    result.error = "emit_tess_mesh_vs cannot be combined with compute/void memexport modes.";
    return result;
  }

  const bool tess_mesh_mode =
      options.emit_tess_mesh_vs && module.shader_type == ShaderType::kVertex;
  const bool domain_mode = (options.tessellation_domain_mode || tess_mesh_mode) &&
                           module.shader_type == ShaderType::kVertex;
  const bool compute_mode =
      options.compute_memexport_mode && module.shader_type == ShaderType::kVertex;
  const bool void_vs_mode = options.rasterization_disabled_memexport && !domain_mode &&
                            !compute_mode && module.shader_type == ShaderType::kVertex;
  const bool mesh_vs_mode =
      options.emit_mesh_callable_vs && module.shader_type == ShaderType::kVertex;
  const bool rov_mode = options.rov_edram_mode && module.shader_type == ShaderType::kPixel;
  const bool memexport_active = meta.uses_memexport && options.enable_memexport;
  const bool param_gen_active =
      options.param_gen_enable && module.shader_type == ShaderType::kPixel;
  const bool tier_a_alpha_test =
      options.emit_alpha_test && module.shader_type == ShaderType::kPixel && !rov_mode;

  std::string default_entry;
  if (tess_mesh_mode) {
    default_entry = std::string(tess_tri_mesh_entry_point_name);
  } else if (domain_mode && !compute_mode) {
    default_entry = "xenos_domain_eval";
  } else if (domain_mode && compute_mode) {
    default_entry = std::string(tess_compute_entry_point_name);
  } else if (mesh_vs_mode) {
    default_entry = std::string(mesh_vs_entry_point_name);
  } else if (compute_mode) {
    default_entry = "xenos_cs_memexport_main";
  } else if (void_vs_mode) {
    default_entry = "xenos_vs_memexport_main";
  } else if (rov_mode) {
    default_entry = "xenos_ps_rov_main";
  } else {
    default_entry = (module.shader_type == ShaderType::kVertex) ? "xenos_vs_main" : "xenos_ps_main";
  }
  const std::string entry =
      !options.entry_point_name.empty() ? options.entry_point_name : default_entry;
  result.entry_point_name = entry;
  result.uses_rov_edram = rov_mode;
  result.is_tessellation_domain = domain_mode;
  result.is_compute_memexport = compute_mode;
  result.is_rasterization_disabled_memexport = void_vs_mode;
  result.is_mesh_callable_vs = mesh_vs_mode;
  result.is_tess_mesh_vs = tess_mesh_mode;
  result.uses_param_gen = param_gen_active;
  if (memexport_active) {
    result.memexport_info.active = true;
    result.memexport_info.requires_device_alias_barrier = true;
    result.memexport_info.requires_shared_event_signal = true;
    result.memexport_info.stream_mask =
        (meta.memexport_stream_mask != 0U) ? meta.memexport_stream_mask : 0x1U;
    result.memexport_info.data_register_mask = meta.memexport_data_mask;
    result.memexport_info.stream_const_indices = meta.memexport_stream_const_indices;
  }

  std::uint32_t gpr_needed =
      meta.uses_dynamic_indexing ? max_gpr_count : std::max(meta.max_gpr_used, 16U);
  if (param_gen_active) {
    gpr_needed =
        std::max<std::uint32_t>(gpr_needed, static_cast<std::uint32_t>(options.param_gen_pos) + 1U);
  }
  const bool dual_source_rt0_req =
      options.dual_source_blend_rt0 && module.shader_type == ShaderType::kPixel && !rov_mode;
  const std::uint8_t active_color_mask =
      (module.shader_type == ShaderType::kPixel)
          ? (dual_source_rt0_req
                 ? static_cast<std::uint8_t>(0x1U)
                 : ((meta.color_target_mask != 0U) ? meta.color_target_mask
                                                   : static_cast<std::uint8_t>(0x1U)))
          : 0U;

  detail::EmitterContext ctx{
      .module = module,
      .options = options,
      .gpr_array_size = std::clamp<std::uint32_t>(gpr_needed, 16U, max_gpr_count),
      .memexport_active = memexport_active,
      .ps_memexport_guard = (module.shader_type == ShaderType::kPixel) && memexport_active,
      .rov_mode = rov_mode,
      .domain_mode = domain_mode,
      .compute_mode = compute_mode,
      .void_vs_mode = void_vs_mode,
      .mesh_vs_mode = mesh_vs_mode,
      .tess_mesh_mode = tess_mesh_mode,
      .emit_alpha_test = tier_a_alpha_test,
      .dual_source_hw = false,
      .dual_source_prog = false,
      .has_color0 = (active_color_mask & 0x1U) != 0U,
      .active_color_mask = active_color_mask,
      .uses_tex_state = false,
      .active_rt_blend_modes = {},
      .prog_blend_read_mask = 0U,
      .declared_texture_dims = {},
      .has_declared_texture = {},
      .used_rgb_vfetch_slots = {},
      .used_samplers = {},
      .warnings = {},
  };

  bool needs_raw_vfetch_helpers = false;
  if (options.use_rgb_texture_buffers_vfetch) {
    for (const auto& vb : meta.vertex_bindings) {
      if (detail::IsRgbTextureBufferEligible(vb.format, vb.stride, vb.offset, vb.fetch_slot,
                                             vb.is_signed, vb.is_normalized, vb.signed_rf_mode)) {
        if (ctx.used_rgb_vfetch_slots.insert(vb.fetch_slot).second) {
          result.rgb_vfetch_bindings.push_back(RgbVFetchBinding{
              .fetch_slot = vb.fetch_slot,
              .texture_index = vfetch_texture_buffer_base + vb.fetch_slot,
              .format = vb.format,
              .stride_dwords = vb.stride,
              .offset_dwords = vb.offset,
              .is_signed = vb.is_signed,
              .is_normalized = vb.is_normalized,
              .uses_computed_index = vb.uses_computed_index,
          });
        } else {
          for (auto& existing : result.rgb_vfetch_bindings) {
            if (existing.fetch_slot == vb.fetch_slot) {
              existing.stride_dwords = std::max(existing.stride_dwords, vb.stride);
              existing.offset_dwords = std::max(existing.offset_dwords, vb.offset);
              existing.uses_computed_index = existing.uses_computed_index || vb.uses_computed_index;
              break;
            }
          }
        }
      } else {
        needs_raw_vfetch_helpers = true;
      }
    }
  } else {
    needs_raw_vfetch_helpers = !meta.vertex_bindings.empty();
  }
  for (const auto& tb : meta.texture_bindings) {
    if (tb.fetch_slot < max_texture_bindings) {
      ctx.declared_texture_dims[tb.fetch_slot] = tb.dimension;
      ctx.has_declared_texture[tb.fetch_slot] = true;
    }
    ctx.used_samplers.insert(tb.fetch_slot & (max_sampler_bindings - 1U));
  }

  // Evaluate Phase 5 Apple Silicon Programmable Blending requirements on pixel shaders.
  std::array<EdramBlendMode, max_color_targets> active_rt_blend_modes = {
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
  };
  bool uses_7e3 = rov_mode;
  bool uses_pwl = rov_mode;
  bool uses_16expand = rov_mode;
  std::uint8_t prog_blend_read_mask = 0U;
  if (module.shader_type == ShaderType::kPixel && !rov_mode) {
    for (std::uint32_t i = 0U; i < max_color_targets; ++i) {
      if ((active_color_mask & (1U << i)) == 0U) {
        continue;
      }
      const EdramBlendMode mode = options.EffectiveEdramBlendMode(i);
      active_rt_blend_modes[i] = mode;
      if (mode == EdramBlendMode::k7e3ClampQuantize) {
        uses_7e3 = true;
      } else if (mode == EdramBlendMode::kPwlGamma) {
        uses_pwl = true;
      } else if (mode == EdramBlendMode::k16Expand) {
        uses_16expand = true;
      }
      if (mode != EdramBlendMode::kNone && options.enable_programmable_blend_read) {
        prog_blend_read_mask = static_cast<std::uint8_t>(prog_blend_read_mask | (1U << i));
      }
    }
  }
  ctx.active_rt_blend_modes = active_rt_blend_modes;
  ctx.prog_blend_read_mask = prog_blend_read_mask;
  ctx.dual_source_hw = dual_source_rt0_req && ((prog_blend_read_mask & 0x1U) == 0U);
  ctx.dual_source_prog = dual_source_rt0_req && ((prog_blend_read_mask & 0x1U) != 0U);
  result.programmable_blend_rt_mask = prog_blend_read_mask;

  bool uses_cube_alu = false;
  bool uses_cube_tfetch = false;
  for (const auto& tb : meta.texture_bindings) {
    if (tb.dimension == TextureDimension::kCube) {
      uses_cube_tfetch = true;
    }
  }
  bool uses_transcendentals = false;
  bool uses_tex_sample = false;
  bool uses_border_color_frac = false;
  ctx.uses_vfetch = !meta.vertex_bindings.empty();
  CheckModuleFeatures(module.main_block, ctx, ctx.uses_vfetch, uses_cube_alu, uses_cube_tfetch,
                      uses_transcendentals, ctx.uses_tex_state, uses_tex_sample,
                      uses_border_color_frac);
  for (const auto& sub : module.subroutines) {
    CheckModuleFeatures(sub.body, ctx, ctx.uses_vfetch, uses_cube_alu, uses_cube_tfetch,
                        uses_transcendentals, ctx.uses_tex_state, uses_tex_sample,
                        uses_border_color_frac);
  }
  if (ctx.uses_vfetch && !options.use_rgb_texture_buffers_vfetch && meta.vertex_bindings.empty()) {
    needs_raw_vfetch_helpers = true;
  }
  if (uses_tex_sample) {
    uses_pwl = true;
  }

  std::uint32_t ps_memexport_queue_cap = 4U;
  if (ctx.ps_memexport_guard) {
    const auto count_ps_exports = [](const auto& self, const ShaderBlock& blk,
                                     bool in_loop) noexcept -> std::uint32_t {
      std::uint32_t total = 0U;
      for (const auto& st : blk.stmts) {
        switch (st.kind) {
          case ShaderStmtKind::kExport:
            if (st.export_stmt.target == IrExportTarget::kMemExportAddr) {
              total += in_loop ? 16U : 1U;
            }
            break;
          case ShaderStmtKind::kIf:
            total += std::max(self(self, st.if_stmt.then_stmts, in_loop),
                              self(self, st.if_stmt.else_stmts, in_loop));
            break;
          case ShaderStmtKind::kLoop:
            total += self(self, st.loop_stmt.body, true);
            break;
          case ShaderStmtKind::kCfStateMachine:
            for (const auto& c : st.cf_state_machine.cases) {
              total += self(self, c.body, in_loop || c.is_loop_start);
            }
            break;
          default:
            break;
        }
      }
      return total;
    };
    std::uint32_t analyzed = count_ps_exports(count_ps_exports, module.main_block, false);
    for (const auto& sub : module.subroutines) {
      analyzed += count_ps_exports(count_ps_exports, sub.body, false);
    }
    ps_memexport_queue_cap = std::clamp<std::uint32_t>(analyzed, 4U, 16U);
  }

  std::ostringstream out;
  detail::EmitCommonPreamble(out, needs_raw_vfetch_helpers, memexport_active, uses_cube_alu,
                             uses_cube_tfetch, uses_transcendentals, tier_a_alpha_test,
                             uses_tex_sample, uses_border_color_frac, ctx.ps_memexport_guard,
                             ps_memexport_queue_cap);
  detail::EmitEdramBlendHelpers(out, uses_7e3, uses_pwl, uses_16expand,
                                rov_mode || prog_blend_read_mask != 0U);
  if (rov_mode) {
    detail::EmitRovEdramHelpers(out);
  }
  detail::EmitStageStructs(module, options, ctx.dual_source_hw, ctx.dual_source_prog, out);

  // Forward-declare and emit subroutines (called via kCondCall).
  if (!module.subroutines.empty()) {
    const std::string sub_params = detail::FormatSubroutineParams(ctx);
    for (const auto& sub : module.subroutines) {
      out << std::format("static void {}(\n    {});\n", sub.name, sub_params);
    }
    out << '\n';
    for (const auto& sub : module.subroutines) {
      out << std::format("static void {}(\n    {}) {{\n", sub.name, sub_params);
      out << "  (void)r; (void)pv; (void)ps; (void)a0; (void)aL; (void)p0; (void)out;\n";
      out << "  (void)sys; (void)float_consts; (void)fetch_consts; (void)guest_ram;\n";
      if (ctx.dual_source_prog) {
        out << "  (void)dual_src1;\n";
      }
      if (ctx.uses_vfetch) {
        out << "  (void)vfetch_latched_vidx;\n";
      }
      if (ctx.uses_tex_state || !meta.texture_bindings.empty()) {
        out << "  (void)tex_reg_lod; (void)tex_grad_h; (void)tex_grad_v;\n";
      }
      if (memexport_active) {
        out << "  (void)memexport_addr; (void)memexport_addr_valid;\n";
        out << "  (void)memexport_stream_idx; (void)memexport_data; "
               "(void)memexport_written_mask;\n";
        if (ctx.ps_memexport_guard) {
          out << "  (void)memexport_killed; (void)memexport_ps_q;\n";
        }
      }
      detail::EmitBlock(sub.body, ctx, out, 1U, true);
      out << "}\n\n";
    }
  }

  // Entry point signature with canonical Metal 4.1 bindless argument-table bindings.
  const std::string domain_fn_name =
      (domain_mode && (compute_mode || tess_mesh_mode)) ? std::string("xenos_domain_eval") : entry;
  const bool helper_callable_sig = domain_mode || mesh_vs_mode;
  if (domain_mode) {
    out << std::format("inline XelloDomainVertexOut {}(\n", domain_fn_name);
    out << "    float3 domain_uvw,\n";
    out << "    float4 domain_indices,\n";
    out << "    constant XelloSystemConstants& sys,\n";
    out << "    constant float4* float_consts,\n";
    out << "    constant XelloFetchConstants& fetch_consts,\n";
  } else if (mesh_vs_mode) {
    out << std::format("inline XelloVsEvalOut {}(\n", mesh_vs_eval_function_name);
    out << "    uint vertex_id,\n";
    out << "    constant XelloSystemConstants& sys,\n";
    out << "    constant float4* float_consts,\n";
    out << "    constant XelloFetchConstants& fetch_consts,\n";
  } else if (compute_mode) {
    out << std::format("kernel void {}(\n", entry);
    out << "    uint vertex_id [[thread_position_in_grid]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
  } else if (void_vs_mode) {
    out << std::format("vertex void {}(\n", entry);
    out << "    uint vertex_id [[vertex_id]],\n";
    out << "    uint instance_id [[instance_id]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
  } else if (module.shader_type == ShaderType::kVertex) {
    out << std::format("vertex StageInOut {}(\n", entry);
    out << "    uint vertex_id [[vertex_id]],\n";
    out << "    uint instance_id [[instance_id]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
  } else if (rov_mode) {
    out << std::format("fragment void {}(\n", entry);
    out << "    StageInOut stage_in [[stage_in]],\n";
    out << "    bool is_front_facing [[front_facing]],\n";
    out << "    uint sample_id [[sample_id]],\n";
    out << "    uint sample_mask_in [[sample_mask]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
  } else {
    out << std::format("fragment PixelOut {}(\n", entry);
    out << "    StageInOut stage_in [[stage_in]],\n";
    out << "    bool is_front_facing [[front_facing]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
  }

  std::vector<std::string> extra_decls;
  extra_decls.reserve(meta.texture_bindings.size() + ctx.used_rgb_vfetch_slots.size() +
                      ctx.used_samplers.size() + max_color_targets + 2U);
  if (rov_mode) {
    extra_decls.push_back(std::format("    constant XelloRovOmParams& rov_params [[buffer({})]]",
                                      rov_om_params_buffer_index));
    extra_decls.push_back(
        std::format("    device uint* edram_rov_buffer [[buffer({}), raster_order_group(0)]]",
                    rov_edram_buffer_index));
    extra_decls.push_back(
        std::format("    device atomic_uint* rov_occlusion_counter [[buffer({})]]",
                    rov_occlusion_buffer_index));
  }
  for (const auto& tb : meta.texture_bindings) {
    if (helper_callable_sig) {
      extra_decls.push_back(
          std::format("    {} tex_{}", detail::TextureTypeMsl(tb.dimension), tb.fetch_slot));
    } else {
      extra_decls.push_back(std::format("    {} tex_{} [[texture({})]]",
                                        detail::TextureTypeMsl(tb.dimension), tb.fetch_slot,
                                        texture_binding_base + tb.fetch_slot));
    }
  }
  for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
    if (helper_callable_sig) {
      extra_decls.push_back(
          std::format("    texture_buffer<float, access::read> vfetch_rgb_{}", vf_slot));
    } else {
      extra_decls.push_back(
          std::format("    texture_buffer<float, access::read> vfetch_rgb_{} [[texture({})]]",
                      vf_slot, vfetch_texture_buffer_base + vf_slot));
    }
  }
  for (const std::uint32_t smp_slot : ctx.used_samplers) {
    if (helper_callable_sig) {
      extra_decls.push_back(std::format("    sampler smp_{}", smp_slot));
    } else {
      extra_decls.push_back(std::format("    sampler smp_{} [[sampler({})]]", smp_slot,
                                        sampler_binding_base + smp_slot));
    }
  }
  for (std::uint32_t i = 0U; i < max_color_targets; ++i) {
    if ((prog_blend_read_mask & (1U << i)) != 0U) {
      extra_decls.push_back(std::format("    float4 dst_color{0} [[color({0})]]", i));
    }
  }

  if (helper_callable_sig) {
    out << std::format("    device {}uint* guest_ram{}\n", memexport_active ? "" : "const ",
                       !extra_decls.empty() ? "," : ") {");
  } else {
    out << std::format("    device {}uint* guest_ram [[buffer({})]]{}\n",
                       memexport_active ? "" : "const ", guest_ram_buffer_index,
                       !extra_decls.empty() ? "," : ") {");
  }
  for (std::size_t i = 0U; i < extra_decls.size(); ++i) {
    out << extra_decls[i] << ((i + 1U < extra_decls.size()) ? ",\n" : ") {\n");
  }

  // Silence unused argument warnings cleanly.
  out << "  (void)sys;\n";
  out << "  (void)float_consts;\n";
  out << "  (void)fetch_consts;\n";
  out << "  (void)guest_ram;\n";
  if (rov_mode) {
    out << "  (void)rov_occlusion_counter;\n";
  }

  // Initialize Xenos register file, previous vector/scalar results, address/loop/predicate state.
  out << std::format("  float4 r[{}];\n", ctx.gpr_array_size);
  out << std::format("  for (uint i = 0u; i < {}u; ++i) {{ r[i] = float4(0.0f); }}\n",
                     ctx.gpr_array_size);
  out << "  float4 pv = float4(0.0f);\n";
  out << "  float ps = 0.0f;\n";
  out << "  int a0 = 0;\n";
  out << "  int aL = 0;\n";
  out << "  bool p0 = false;\n";
  out << "  (void)pv; (void)ps; (void)a0; (void)aL; (void)p0;\n";

  if (ctx.uses_vfetch) {
    out << "  int vfetch_latched_vidx = 0;\n";
    out << "  (void)vfetch_latched_vidx;\n";
  }
  if (ctx.uses_tex_state || !meta.texture_bindings.empty()) {
    out << "  float tex_reg_lod = 0.0f;\n";
    out << "  float3 tex_grad_h = float3(0.0f);\n";
    out << "  float3 tex_grad_v = float3(0.0f);\n";
    out << "  (void)tex_reg_lod; (void)tex_grad_h; (void)tex_grad_v;\n";
  }

  if (memexport_active) {
    out << "  uint4 memexport_addr = uint4(0u);\n";
    out << "  bool memexport_addr_valid = false;\n";
    out << "  uint memexport_stream_idx = 0u;\n";
    out << "  float4 memexport_data[5] = { float4(0.0f), float4(0.0f), float4(0.0f),\n";
    out << "                               float4(0.0f), float4(0.0f) };\n";
    out << "  uint memexport_written_mask = 0u;\n";
    out << "  (void)memexport_addr; (void)memexport_addr_valid;\n";
    out << "  (void)memexport_stream_idx; (void)memexport_data; (void)memexport_written_mask;\n";
    if (ctx.ps_memexport_guard) {
      out << "  bool memexport_killed = false;\n";
      out << "  XelloPsMemExportQueue memexport_ps_q = {};\n";
      out << "  (void)memexport_killed; (void)memexport_ps_q;\n";
    }
  }

  if (domain_mode) {
    // Authentic ATI Xenos R500 hardware tessellation domain VS ABI:
    //   - Implicit QuadPatch: r[0] = (patch_index, u_sym, v_sym, 0) where u_sym/v_sym in [0, 0.5],
    //                         r[1] = (QUADID, 0, 0, 0)
    //   - Implicit Tri/Line:  r[0] = (u, v, w, 0) / (u, 0, 0, 0), r[1] = (patch_index, 0, 0, 0)
    //   - CP-indexed patches: r[0] = (u, v, w, 0) / (u, v, 0, 0), r[1] = (cp0, cp1, cp2, cp3)
    out << "  r[0] = float4(domain_uvw.x, domain_uvw.y, domain_uvw.z, 0.0f);\n";
    out << "  r[1] = domain_indices;\n";
    out << "  XelloDomainVertexOut out = {};\n";
    out << "  out.position = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
  } else if (mesh_vs_mode) {
    out << "  r[0].x = float(int(vertex_id) + sys.vfetch_base_vertex);\n";
    out << "  r[0].y = 0.0f;\n";
    out << "  XelloVsEvalOut out = {};\n";
    out << "  out.position = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
    out << "  out.point_size = 0.0f;\n";
  } else if (compute_mode) {
    out << "  r[0].x = float(int(vertex_id) + sys.vfetch_base_vertex);\n";
    out << "  r[0].y = 0.0f;\n";
    out << "  StageInOut out = {};\n";
    out << "  out.position = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
    out << "  (void)out;\n";
  } else if (void_vs_mode) {
    out << "  (void)instance_id;\n";
    out << "  r[0].x = float(int(vertex_id) + sys.vfetch_base_vertex);\n";
    out << "  r[0].y = float(instance_id);\n";
    out << "  StageInOut out = {};\n";
    out << "  out.position = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
    out << "  (void)out;\n";
  } else if (module.shader_type == ShaderType::kVertex) {
    out << "  (void)instance_id;\n";
    out << "  r[0].x = float(int(vertex_id) + sys.vfetch_base_vertex);\n";
    out << "  r[0].y = float(instance_id);\n";
    out << "  StageInOut out = {};\n";
    out << "  out.position = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
  } else {
    if (!rov_mode && !param_gen_active) {
      out << "  (void)stage_in;\n";
      out << "  (void)is_front_facing;\n";
    }
    const std::uint16_t interp_mask =
        options.emit_all_interpolators ? 0xFFFFU : meta.interpolator_mask;
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      if ((interp_mask & (1U << i)) != 0U) {
        out << std::format("  r[{0}] = stage_in.interp{0};\n", i);
      }
    }
    if (param_gen_active && options.param_gen_pos < ctx.gpr_array_size) {
      out << "  // Xenos SQ_PROGRAM_CNTL::param_gen -> VPOS.xy + VFACE sign bit on .x + "
             "point sprite .zw.\n";
      out << "  {\n";
      out << "    float2 pg_vpos = floor(stage_in.position.xy) +\n";
      out << "        (((sys.d3d9_state_flags & 0x10u) != 0u) ? float2(0.5f) : float2(0.0f)) -\n";
      out << "        sys.window_offset;\n";
      out << "    float pg_x = is_front_facing\n";
      out << "        ? fabs(pg_vpos.x)\n";
      out << "        : as_type<float>(as_type<uint>(fabs(pg_vpos.x)) | 0x80000000u);\n";
      if (options.ps_point_sprite_coord_input) {
        out << std::format(
            "    r[{}] = float4(pg_x, pg_vpos.y, stage_in.point_coord.x, "
            "stage_in.point_coord.y);\n",
            static_cast<std::uint32_t>(options.param_gen_pos));
      } else {
        out << std::format("    r[{}] = float4(pg_x, pg_vpos.y, 0.0f, 0.0f);\n",
                           static_cast<std::uint32_t>(options.param_gen_pos));
      }
      out << "  }\n";
    }
    if (rov_mode) {
      out << "  // Evaluate screen-space depth derivatives in uniform quad control flow before "
             "any kill/branch.\n";
      out << "  const float rov_dz_dx = dfdx(stage_in.position.z);\n";
      out << "  const float rov_dz_dy = dfdy(stage_in.position.z);\n";
      out << "  XelloRovPixelOut out = {};\n";
    } else {
      out << "  PixelOut out = {};\n";
      if (ctx.dual_source_prog) {
        out << "  float4 dual_src1 = float4(0.0f);\n";
        out << "  (void)dual_src1;\n";
      }
      if (meta.writes_depth) {
        out << "  out.depth = stage_in.position.z;\n";
      }
    }
  }

  out << '\n';
  detail::EmitBlock(module.main_block, ctx, out, 1U, false);
  out << '\n';

  detail::EmitShaderEpilogue(ctx, out, 1U, false);
  out << "}\n";

  if (mesh_vs_mode) {
    detail::EmitMeshCallableEntry(ctx, entry, out);
  }

  if (tess_mesh_mode) {
    detail::EmitTessMeshEntries(ctx, entry, domain_fn_name, out);
  }

  if (domain_mode && compute_mode) {
    detail::EmitTessComputeEntry(ctx, entry, domain_fn_name, out);
  }

  result.msl_source = out.str();
  result.warnings = std::move(ctx.warnings);
  result.ok = true;
  return result;
}

std::uint32_t PackD3D9StateFlags(const RegisterFile& regs, bool half_pixel_offset_enable) noexcept {
  const RbColorControl color_control = regs.rb_color_control();
  const bool depth_only = (regs.rb_mode_control().edram_mode() == EdramMode::kDepthOnly);
  const PaClVteCntl vte = regs.pa_cl_vte_cntl();
  const InterpolatorQualifierMasks interp_q = ComputeInterpolatorQualifierMasks(regs);
  return PackD3D9StateFlags(!depth_only && color_control.alpha_test_enable(),
                            static_cast<std::uint32_t>(color_control.alpha_func()),
                            regs.pa_su_vtx_cntl().pix_center(), vte.vtx_xy_fmt(), vte.vtx_z_fmt(),
                            vte.vtx_w0_fmt(), regs.pa_cl_clip_cntl().dx_clip_space_def(),
                            half_pixel_offset_enable,
                            regs.pa_su_sc_mode_cntl().provoking_vtx_last(), interp_q.flat_mask);
}

void PopulateUserClipPlanes(const RegisterFile& regs, XelloSystemConstantsLayout* out) noexcept {
  if (out == nullptr) {
    return;
  }
  const PaClClipCntl clip = regs.pa_cl_clip_cntl();
  if (clip.clip_disable() || clip.ucp_ena() == 0U) {
    out->user_clip_plane_mask = 0U;
    out->user_clip_planes = {};
    return;
  }
  out->user_clip_plane_mask =
      (clip.ucp_ena() & 0x3FU) | (clip.ucp_cull_only_ena() ? (1U << 6U) : 0U);
  const auto planes = regs.GetUserClipPlanes();
  for (std::uint32_t i = 0U; i < user_clip_plane_count; ++i) {
    out->user_clip_planes[i] = {planes[i].x, planes[i].y, planes[i].z, planes[i].w};
  }
}

InterpolatorQualifierMasks ComputeInterpolatorQualifierMasks(const RegisterFile& regs) noexcept {
  InterpolatorQualifierMasks masks{};
  const SqInterpolatorCntl ic = regs.sq_interpolator_cntl();
  // Distinguish an uninitialized RegisterFile (raw == 0 && never written -> default smooth/center)
  // from an explicitly programmed all-flat SQ_INTERPOLATOR_CNTL == 0x00000000.
  const bool has_interpolator_cntl =
      (ic.raw != 0U) || regs.IsRegisterDirty(Register::kSqInterpolatorCntl);
  if (!has_interpolator_cntl) {
    return masks;
  }
  const SqProgramCntl prog = regs.sq_program_cntl();
  const SqContextMisc misc = regs.sq_context_misc();
  const std::uint32_t param_gen_excl_mask =
      (prog.param_gen() && misc.param_gen_pos() < max_interpolators) ? ~(1U << misc.param_gen_pos())
                                                                     : 0xFFFFU;
  // SQ_INTERPOLATOR_CNTL[15:0] param_shade: bit i == 0 => flat, bit i == 1 => smooth.
  // Uninitialized register (never written && ic.raw == 0) already returned early above;
  // param_gen_pos (VPOS/VFACE) is per-pixel rasterizer-generated and never flat/centroid qualified.
  const std::uint32_t param_shade = ic.param_shade();
  const std::uint32_t flat_bits = (~param_shade) & param_gen_excl_mask & 0xFFFFU;
  masks.flat_mask = static_cast<std::uint16_t>(flat_bits);
  // MSAA centroid qualification only applies when MSAA > 1x.
  const bool msaa_active = regs.rb_surface_info().msaa_samples() != MsaaSamples::k1X;
  if (msaa_active) {
    const std::uint32_t sample_cntl = misc.sc_sample_cntl();
    if (sample_cntl == 0U) {
      // kCentroidsOnly: all non-flat interpolators use centroid sampling.
      masks.centroid_mask =
          static_cast<std::uint16_t>((~flat_bits) & param_gen_excl_mask & 0xFFFFU);
    } else if (sample_cntl == 2U) {
      // kCentroidsAndCenters: SQ_INTERPOLATOR_CNTL[31:16] sampling_pattern bit i == 0 => centroid.
      const std::uint32_t sampling_pattern = ic.sampling_pattern();
      masks.centroid_mask = static_cast<std::uint16_t>((~sampling_pattern) & (~flat_bits) &
                                                       param_gen_excl_mask & 0xFFFFU);
    }
  }
  return masks;
}

CompiledShader CompileUcodeToMsl4(std::span<const std::uint32_t> dwords, ShaderType type,
                                  const EmitOptions& emit_options, DecodeOptions decode_options,
                                  AnalyzeOptions analyze_options) {
  CompiledShader compiled{};

  DecodeResult decoded = DecodeShader(dwords, type, decode_options);
  if (!decoded.ok) {
    compiled.error = std::move(decoded.error);
    return compiled;
  }
  compiled.decoded = std::move(decoded.shader);

  AnalyzeResult analyzed = AnalyzeAndLiftShader(compiled.decoded, analyze_options);
  if (!analyzed.ok) {
    compiled.error = std::move(analyzed.error);
    return compiled;
  }
  compiled.ir_module = std::move(analyzed.module);
  compiled.warnings = std::move(analyzed.warnings);

  EmitResult emitted = EmitMsl4(compiled.ir_module, emit_options);
  if (!emitted.ok) {
    compiled.error = std::move(emitted.error);
    return compiled;
  }
  compiled.msl_source = std::move(emitted.msl_source);
  compiled.entry_point_name = std::move(emitted.entry_point_name);
  compiled.rgb_vfetch_bindings = std::move(emitted.rgb_vfetch_bindings);
  compiled.programmable_blend_rt_mask = emitted.programmable_blend_rt_mask;
  compiled.memexport_info = emitted.memexport_info;
  compiled.uses_rov_edram = emitted.uses_rov_edram;
  compiled.is_tessellation_domain = emitted.is_tessellation_domain;
  compiled.is_compute_memexport = emitted.is_compute_memexport;
  compiled.is_rasterization_disabled_memexport = emitted.is_rasterization_disabled_memexport;
  compiled.is_mesh_callable_vs = emitted.is_mesh_callable_vs;
  compiled.is_tess_mesh_vs = emitted.is_tess_mesh_vs;
  compiled.uses_param_gen = emitted.uses_param_gen;
  compiled.warnings.insert(compiled.warnings.end(), emitted.warnings.begin(),
                           emitted.warnings.end());
  compiled.ok = true;
  return compiled;
}

}  // namespace xello::gpu::ucode
