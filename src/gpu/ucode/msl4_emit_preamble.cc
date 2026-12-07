// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/bit_ops.h"

#include "msl4_emit_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <sstream>
#include <string>
#include <string_view>

namespace xello::gpu::ucode::detail {

namespace {

std::string WriteMaskSwizzle(std::uint8_t mask) {
  static constexpr std::array<char, 4U> k_lanes = {'x', 'y', 'z', 'w'};
  std::string out;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((mask & (1U << i)) != 0U) {
      out.push_back(k_lanes[i]);
    }
  }
  return out;
}

std::uint32_t MaskCount(std::uint8_t mask) noexcept {
  return xello::base::PopCount(static_cast<std::uint32_t>(mask & 0xFU));
}

const char* OutputStructTypeName(const EmitterContext& ctx) noexcept {
  if (ctx.domain_mode) {
    return "XelloDomainVertexOut";
  }
  if (ctx.mesh_vs_mode) {
    return "XelloVsEvalOut";
  }
  if (ctx.rov_mode) {
    return "XelloRovPixelOut";
  }
  return (ctx.module.shader_type == ShaderType::kVertex) ? "StageInOut" : "PixelOut";
}

// Emits the Tier-B ROV eDRAM output-merger directly inside the fragment void entry function so
// every load/store operates directly on `edram_rov_buffer [[buffer(5), raster_order_group(0)]]`
// without passing it through an unattributed pointer parameter (preserving AGX ROV interlocks).
void EmitRovEdramOmCommitInline(std::ostringstream& out, const std::string& pad) {
  out << pad << "  uint2 pixel_coord = uint2(stage_in.position.xy);\n";
  out << pad << "  float base_frag_z = out.writes_depth ? out.depth : stage_in.position.z;\n";
  out << pad << "  bool rov_wrote_ds_on_fail = false;\n";
  out << pad << "  uint rov_passed_samples = 0u;\n";
  out << pad << "  bool rov_alpha_pass = true;\n";
  out << pad
      << "  // 1. Alpha Test (RB_COLORCONTROL::alpha_test_enable against sys.alpha_test_ref).\n";
  out << pad << "  if ((rov_params.flags & (1u << 5u)) != 0u) {\n";
  out << pad << "    const uint alpha_func = (rov_params.flags >> 6u) & 7u;\n";
  out << pad
      << "    rov_alpha_pass = xenos_rov_compare_f32(out.color0.a, sys.alpha_test_ref, "
         "alpha_func);\n";
  out << pad << "  }\n";
  out << pad << "  if (rov_alpha_pass) {\n";
  out << pad << "    const uint pitch_32 = rov_params.edram_pitch_tiles & 0xFFFFu;\n";
  out << pad << "    const uint pitch_64_raw = rov_params.edram_pitch_tiles >> 16u;\n";
  out << pad
      << "    const uint pitch_64 = (pitch_64_raw != 0u) ? pitch_64_raw : (pitch_32 * 2u);\n";
  out << pad << "    const uint sample_count = (rov_params.msaa_samples >= 2u) ? 4u\n";
  out << pad << "                            : ((rov_params.msaa_samples == 1u) ? 2u : 1u);\n";
  out << pad << "    const bool raw_dc = (rov_params.flags & (1u << 1u)) != 0u;\n";
  out << pad << "    const uint dc = rov_params.depth_control;\n";
  out << pad << "    const bool stencil_en = raw_dc ? ((dc & 1u) != 0u) : false;\n";
  out << pad
      << "    const bool depth_test_en = raw_dc ? (((dc >> 1u) & 1u) != 0u) : ((dc & 1u) != 0u);\n";
  out << pad
      << "    const bool depth_write_en = raw_dc ? (((dc >> 2u) & 1u) != 0u) : ((dc & 2u) != "
         "0u);\n";
  out << pad << "    const uint depth_func = raw_dc ? ((dc >> 4u) & 7u) : ((dc >> 2u) & 7u);\n";
  out << pad << "    const bool backface_en = raw_dc ? (((dc >> 7u) & 1u) != 0u) : false;\n";
  out << pad << "    const bool is_d24fs8 = raw_dc ? ((rov_params.flags & (1u << 2u)) != 0u)\n";
  out << pad << "                                  : ((dc & 32u) != 0u);\n";
  out << pad << "    const bool round_ne = (rov_params.flags & (1u << 3u)) != 0u;\n";
  out << pad << "    const bool depth_bounds_en = (rov_params.flags & (1u << 4u)) != 0u;\n";
  out << pad << "    const bool swap_depth_cols = (rov_params.flags & 1u) != 0u;\n";
  out << pad << "    const bool use_bf = (!is_front_facing) && backface_en;\n";
  out << pad << "    const uint st_func = use_bf ? ((dc >> 20u) & 7u) : ((dc >> 8u) & 7u);\n";
  out << pad << "    const uint st_fail_op = use_bf ? ((dc >> 23u) & 7u) : ((dc >> 11u) & 7u);\n";
  out << pad << "    const uint st_zpass_op = use_bf ? ((dc >> 26u) & 7u) : ((dc >> 14u) & 7u);\n";
  out << pad << "    const uint st_zfail_op = use_bf ? ((dc >> 29u) & 7u) : ((dc >> 17u) & 7u);\n";
  out << pad
      << "    const uint srm = use_bf ? rov_params.stencil_ref_mask_bf : "
         "rov_params.stencil_ref_mask;\n";
  out << pad << "    const uint st_ref = srm & 0xFFu;\n";
  out << pad << "    const uint st_read_mask = (srm >> 8u) & 0xFFu;\n";
  out << pad << "    const uint st_write_mask = (srm >> 16u) & 0xFFu;\n";
  out << pad << "    const uint min_bound_d24 = ((rov_params.stencil_ref_mask >> 24u) << 16u) |\n";
  out << pad << "                               (rov_params.depth_bounds_lo16 & 0xFFFFu);\n";
  out << pad
      << "    const uint max_bound_d24 = ((rov_params.stencil_ref_mask_bf >> 24u) << 16u) |\n";
  out << pad << "                               (rov_params.depth_bounds_lo16 >> 16u);\n";
  out << pad << "    const float poly_offset =\n";
  out << pad << "        out.writes_depth ? 0.0f\n";
  out << pad
      << "                         : xenos_rov_compute_poly_offset(rov_dz_dx, rov_dz_dy, "
         "is_front_facing,\n";
  out << pad << "                                                         rov_params);\n";
  out << pad
      << "    const bool ds_active = depth_test_en || depth_write_en || stencil_en || "
         "depth_bounds_en;\n";
  out << pad << "    float4 rt_colors[4] = { out.color0, out.color1, out.color2, out.color3 };\n";
  out << pad << "    if (sys.rt_color_exp_bias_packed != 0u) {\n";
  out << pad << "      for (uint rt_eb_i = 0u; rt_eb_i < 4u; ++rt_eb_i) {\n";
  out << pad
      << "        const int rt_eb = int((sys.rt_color_exp_bias_packed >> (rt_eb_i * 8u)) << 24u) "
         ">> 24;\n";
  out << pad
      << "        if (rt_eb != 0) { rt_colors[rt_eb_i].rgb = ldexp(rt_colors[rt_eb_i].rgb, "
         "int3(rt_eb)); }\n";
  out << pad << "      }\n";
  out << pad << "    }\n";
  // AGX G18G dispatches [[raster_order_group(0)]] fragment functions at sample frequency when
  // rasterSampleCount > 1 while still passing the full-pixel primitive mask in [[sample_mask]].
  // Bind [[sample_id]] and execute the output-merger strictly for this invocation's `sample_id`
  // so interior MSAA pixels never double/quadruple-blend relative to partial-coverage edges.
  out << pad << "    const uint s = sample_id;\n";
  out << pad << "    if (s < sample_count && ((sample_mask_in & (1u << s)) != 0u)) {\n";
  out << pad << "      bool sample_passed = true;\n";
  out << pad << "      if (ds_active) {\n";
  out << pad << "        const uint dw = xenos_rov_sample_word_offset(\n";
  out << pad << "            pixel_coord, s, rov_params.depth_edram_base, pitch_32,\n";
  out << pad << "            rov_params.msaa_samples, false, swap_depth_cols);\n";
  out << pad << "        const uint old_ds = edram_rov_buffer[dw];\n";
  out << pad << "        const uint old_d24 = (old_ds >> 8u) & 0xFFFFFFu;\n";
  out << pad << "        const uint old_s8 = old_ds & 0xFFu;\n";
  out << pad
      << "        if (depth_bounds_en && (old_d24 < min_bound_d24 || old_d24 > max_bound_d24)) {\n";
  out << pad << "          sample_passed = false;\n";
  out << pad << "        }\n";
  out << pad << "        uint out_d24 = old_d24;\n";
  out << pad << "        uint out_s8 = old_s8;\n";
  out << pad << "        if (sample_passed && stencil_en) {\n";
  out << pad << "          const bool st_pass =\n";
  out << pad
      << "              xenos_rov_compare_u32(st_ref & st_read_mask, old_s8 & st_read_mask, "
         "st_func);\n";
  out << pad << "          if (!st_pass) {\n";
  out << pad
      << "            const uint updated = xenos_rov_apply_stencil_op(old_s8, st_ref, "
         "st_fail_op);\n";
  out << pad << "            out_s8 = (old_s8 & ~st_write_mask) | (updated & st_write_mask);\n";
  out << pad << "            const uint new_ds = (out_d24 << 8u) | out_s8;\n";
  out << pad
      << "            if (new_ds != old_ds) { edram_rov_buffer[dw] = new_ds; rov_wrote_ds_on_fail "
         "= true; }\n";
  out << pad << "            sample_passed = false;\n";
  out << pad << "          }\n";
  out << pad << "        }\n";
  out << pad << "        if (sample_passed) {\n";
  out << pad << "          bool z_pass = true;\n";
  out << pad << "          uint src_d24 = old_d24;\n";
  out << pad << "          if (depth_test_en || depth_write_en) {\n";
  out << pad
      << "            // Under [[sample_id]], MSL 4.1 hardware-interpolates stage_in.position.z "
         "at sample `s`.\n";
  out << pad << "            const float sample_z = base_frag_z + poly_offset;\n";
  out << pad << "            src_d24 = is_d24fs8 ? xenos_rov_float32_to_20e4(sample_z, round_ne)\n";
  out << pad << "                                : xenos_rov_pack_unorm24(sample_z);\n";
  out << pad << "            if (depth_test_en) {\n";
  out << pad << "              z_pass = xenos_rov_compare_u32(src_d24, old_d24, depth_func);\n";
  out << pad << "            }\n";
  out << pad << "          }\n";
  out << pad << "          if (!z_pass) {\n";
  out << pad << "            if (stencil_en) {\n";
  out << pad
      << "              const uint updated = xenos_rov_apply_stencil_op(old_s8, st_ref, "
         "st_zfail_op);\n";
  out << pad << "              out_s8 = (old_s8 & ~st_write_mask) | (updated & st_write_mask);\n";
  out << pad << "              const uint new_ds = (out_d24 << 8u) | out_s8;\n";
  out << pad
      << "              if (new_ds != old_ds) { edram_rov_buffer[dw] = new_ds; "
         "rov_wrote_ds_on_fail = true; }\n";
  out << pad << "            }\n";
  out << pad << "            sample_passed = false;\n";
  out << pad << "          } else {\n";
  out << pad << "            if (depth_write_en && (depth_test_en || !raw_dc)) {\n";
  out << pad << "              out_d24 = src_d24;\n";
  out << pad << "            }\n";
  out << pad << "            if (stencil_en) {\n";
  out << pad
      << "              const uint updated = xenos_rov_apply_stencil_op(old_s8, st_ref, "
         "st_zpass_op);\n";
  out << pad << "              out_s8 = (old_s8 & ~st_write_mask) | (updated & st_write_mask);\n";
  out << pad << "            }\n";
  out << pad << "            const uint new_ds = (out_d24 << 8u) | out_s8;\n";
  out << pad << "            if (new_ds != old_ds) { edram_rov_buffer[dw] = new_ds; }\n";
  out << pad << "          }\n";
  out << pad << "        }\n";
  out << pad << "      }\n";
  out << pad << "      if (sample_passed) {\n";
  out << pad << "        ++rov_passed_samples;\n";
  out << pad << "        for (uint rt = 0u; rt < 4u; ++rt) {\n";
  out << pad << "          if ((rov_params.color_rt_mask & (1u << rt)) == 0u) { continue; }\n";
  out << pad << "          if ((out.color_written_mask & (1u << rt)) == 0u) { continue; }\n";
  out << pad << "          const uint wmask = rov_params.color_write_masks[rt] & 0xFu;\n";
  out << pad << "          if (wmask == 0u) { continue; }\n";
  out << pad << "          const uint fmt = rov_params.color_formats[rt];\n";
  out << pad << "          const bool rt_64bpp = xenos_rov_is_64bpp(fmt);\n";
  out << pad << "          const uint cw = xenos_rov_sample_word_offset(\n";
  out << pad << "              pixel_coord, s, rov_params.color_edram_base[rt],\n";
  out << pad << "              rt_64bpp ? pitch_64 : pitch_32, rov_params.msaa_samples,\n";
  out << pad << "              rt_64bpp, false);\n";
  out << pad << "          const bool need_dst_read =\n";
  out << pad
      << "              ((rov_params.blend_controls[rt] & 0x8000u) != 0u) || (wmask != 0xFu);\n";
  out << pad << "          float4 dst_c = float4(0.0f);\n";
  out << pad << "          if (need_dst_read) {\n";
  out << pad << "            const uint dst_lo = edram_rov_buffer[cw];\n";
  out << pad << "            const uint dst_hi = rt_64bpp ? edram_rov_buffer[cw + 1u] : 0u;\n";
  out << pad << "            dst_c = xenos_rov_unpack_color(dst_lo, dst_hi, fmt);\n";
  out << pad << "          }\n";
  out << pad
      << "          const float4 blended = xenos_programmable_blend(rt_colors[rt], rt_colors[1], "
         "dst_c,\n";
  out << pad
      << "                                                     rov_params.blend_controls[rt],\n";
  out << pad
      << "                                                     rov_params.blend_constant);\n";
  out << pad << "          const float4 final_c = float4(\n";
  out << pad << "              (wmask & 1u) != 0u ? blended.r : dst_c.r,\n";
  out << pad << "              (wmask & 2u) != 0u ? blended.g : dst_c.g,\n";
  out << pad << "              (wmask & 4u) != 0u ? blended.b : dst_c.b,\n";
  out << pad << "              (wmask & 8u) != 0u ? blended.a : dst_c.a);\n";
  out << pad << "          const uint2 packed = xenos_rov_pack_color(fmt, final_c);\n";
  out << pad << "          edram_rov_buffer[cw] = packed.x;\n";
  out << pad << "          if (rt_64bpp) { edram_rov_buffer[cw + 1u] = packed.y; }\n";
  out << pad << "        }\n";
  out << pad << "      }\n";
  out << pad << "    }\n";
  out << pad << "    if (rov_passed_samples != 0u && ((rov_params.flags & (1u << 12u)) != 0u)) {\n";
  out << pad << "      atomic_fetch_add_explicit(rov_occlusion_counter, rov_passed_samples,\n";
  out << pad << "                                memory_order_relaxed);\n";
  out << pad << "    }\n";
  out << pad << "    if (rov_passed_samples == 0u && rov_wrote_ds_on_fail) {\n";
  out << pad
      << "      atomic_thread_fence(mem_flags::mem_device, memory_order_relaxed, "
         "thread_scope_device);\n";
  out << pad << "    }\n";
  out << pad << "  }\n";
}

}  // namespace

std::string Indent(std::uint32_t level) {
  std::string out(static_cast<std::size_t>(level) * 2U, ' ');
  return out;
}

std::string FormatFloat(float v) {
  if (!std::isfinite(v)) {
    return "0.0f";
  }
  if (v == 0.0F) {
    return "0.0f";
  }
  std::string s = std::format("{:.8g}", v);
  if (s.find('.') == std::string::npos && s.find('e') == std::string::npos &&
      s.find('E') == std::string::npos) {
    s += ".0";
  }
  s += 'f';
  return s;
}

std::string_view FormatMslChannel(SwizzleChannel ch) noexcept {
  switch (ch) {
    case SwizzleChannel::kX:
      return "x";
    case SwizzleChannel::kY:
      return "y";
    case SwizzleChannel::kZ:
      return "z";
    case SwizzleChannel::kW:
      return "w";
    default:
      return "x";
  }
}

std::string FormatGprIndex(std::uint32_t base, bool is_relative, RelativeRegister rel_reg,
                           std::uint32_t max_gprs) {
  if (!is_relative) {
    const std::uint32_t clamped = std::min(base, max_gprs - 1U);
    return std::format("r[{}]", clamped);
  }
  const char* reg_name = (rel_reg == RelativeRegister::kLoopAL) ? "aL" : "a0";
  return std::format("r[clamp(int({}) + {}, 0, {})]", base, reg_name, max_gprs - 1U);
}

std::string_view TextureTypeMsl(TextureDimension dim) noexcept {
  switch (dim) {
    case TextureDimension::k1D:
      return "texture1d<float, access::sample>";
    case TextureDimension::k2D:
      return "texture2d<float, access::sample>";
    case TextureDimension::k3D:
      return "texture3d<float, access::sample>";
    case TextureDimension::kCube:
      return "texturecube<float, access::sample>";
  }
  return "texture2d<float, access::sample>";
}

std::string FormatSubroutineParams(const EmitterContext& ctx) {
  const auto& meta = ctx.module.metadata;
  const char* out_type = OutputStructTypeName(ctx);
  std::string params = std::format(
      "thread float4* r, thread float4& pv, thread float& ps,\n"
      "    thread int& a0, thread int& aL, thread bool& p0,\n"
      "    thread {}& out,\n"
      "    constant XelloSystemConstants& sys,\n"
      "    constant float4* float_consts,\n"
      "    constant XelloFetchConstants& fetch_consts,\n"
      "    device {}uint* guest_ram",
      out_type, ctx.memexport_active ? "" : "const ");

  if (ctx.uses_vfetch) {
    params += ",\n    thread int& vfetch_latched_vidx";
  }
  if (ctx.uses_tex_state || !meta.texture_bindings.empty()) {
    params +=
        ",\n    thread float& tex_reg_lod, thread float3& tex_grad_h, thread float3& "
        "tex_grad_v";
  }
  if (ctx.memexport_active) {
    params +=
        ",\n    thread uint4& memexport_addr, thread bool& memexport_addr_valid,\n"
        "    thread uint& memexport_stream_idx, thread float4* memexport_data,\n"
        "    thread uint& memexport_written_mask";
    if (ctx.ps_memexport_guard) {
      params +=
          ",\n    thread bool& memexport_killed, thread XelloPsMemExportQueue& memexport_ps_q";
    }
  }
  if (ctx.dual_source_prog) {
    params += ",\n    thread float4& dual_src1";
  }
  for (const auto& tb : meta.texture_bindings) {
    params += std::format(",\n    {} tex_{}", TextureTypeMsl(tb.dimension), tb.fetch_slot);
  }
  for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
    params += std::format(",\n    texture_buffer<float, access::read> vfetch_rgb_{}", vf_slot);
  }
  for (const std::uint32_t smp_slot : ctx.used_samplers) {
    params += std::format(",\n    sampler smp_{}", smp_slot);
  }
  return params;
}

std::string FormatSubroutineCallArgs(const EmitterContext& ctx) {
  const auto& meta = ctx.module.metadata;
  std::string args = "r, pv, ps, a0, aL, p0, out, sys, float_consts, fetch_consts, guest_ram";
  if (ctx.uses_vfetch) {
    args += ", vfetch_latched_vidx";
  }
  if (ctx.uses_tex_state || !meta.texture_bindings.empty()) {
    args += ", tex_reg_lod, tex_grad_h, tex_grad_v";
  }
  if (ctx.memexport_active) {
    args +=
        ", memexport_addr, memexport_addr_valid, memexport_stream_idx, memexport_data, "
        "memexport_written_mask";
    if (ctx.ps_memexport_guard) {
      args += ", memexport_killed, memexport_ps_q";
    }
  }
  if (ctx.dual_source_prog) {
    args += ", dual_src1";
  }
  for (const auto& tb : meta.texture_bindings) {
    args += std::format(", tex_{}", tb.fetch_slot);
  }
  for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
    args += std::format(", vfetch_rgb_{}", vf_slot);
  }
  for (const std::uint32_t smp_slot : ctx.used_samplers) {
    args += std::format(", smp_{}", smp_slot);
  }
  return args;
}

void EmitMaskedAssignVector(std::string_view lhs, std::string_view rhs_vec, std::uint8_t mask,
                            std::ostringstream& out, std::uint32_t indent) {
  const std::string pad = Indent(indent);
  const std::uint8_t m = mask & 0xFU;
  if (m == 0U) {
    return;
  }
  if (m == 0xFU) {
    out << pad << std::format("{} = {};\n", lhs, rhs_vec);
  } else {
    const std::string sw = WriteMaskSwizzle(m);
    out << pad << std::format("{0}.{1} = ({2}).{1};\n", lhs, sw, rhs_vec);
  }
}

void EmitMaskedAssignScalar(std::string_view lhs, std::string_view rhs_scalar, std::uint8_t mask,
                            std::ostringstream& out, std::uint32_t indent) {
  const std::string pad = Indent(indent);
  const std::uint8_t m = mask & 0xFU;
  if (m == 0U) {
    return;
  }
  const std::uint32_t cnt = MaskCount(m);
  if (m == 0xFU) {
    out << pad << std::format("{} = float4({});\n", lhs, rhs_scalar);
  } else if (cnt == 1U) {
    out << pad << std::format("{}.{} = {};\n", lhs, WriteMaskSwizzle(m), rhs_scalar);
  } else {
    out << pad << std::format("{}.{} = float{}({});\n", lhs, WriteMaskSwizzle(m), cnt, rhs_scalar);
  }
}

void EmitEdramBlendHelpers(std::ostringstream& out, bool uses_7e3, bool uses_pwl,
                           bool uses_16expand, bool uses_prog_blend_read) {
  if (uses_7e3) {
    out << "// Exact Xenos 7e3 (FP10: 3-bit exp bias 3, 7-bit mantissa, range [0, 31.875] + 2b "
           "A)\n";
    out << "inline uint xenos_float32_to_7e3(float x) {\n";
    out << "  if (!(x > 0.0f)) { return 0u; }\n";
    out << "  if (x >= 31.875f) { return 0x3FFu; }\n";
    out << "  uint bits = as_type<uint>(x);\n";
    out << "  if (bits < 0x3E800000u) { return uint(rint(x * 512.0f)); }\n";
    out << "  uint shifted = bits - 0x3E000000u;\n";
    out << "  uint round_bias = 0x7FFFu + ((shifted >> 16u) & 1u);\n";
    out << "  return min((shifted + round_bias) >> 16u, 0x3FFu);\n";
    out << "}\n\n";

    out << "inline float xenos_7e3_to_float32(uint v) {\n";
    out << "  uint c = v & 0x3FFu;\n";
    out << "  uint e = c >> 7u;\n";
    out << "  uint m = c & 0x7Fu;\n";
    out << "  if (e == 0u) { return float(m) * (1.0f / 512.0f); }\n";
    out << "  return as_type<float>(((e + 124u) << 23u) | (m << 16u));\n";
    out << "}\n\n";

    out << "inline float4 xenos_quantize_7e3(float4 c) {\n";
    out << "  return float4(xenos_7e3_to_float32(xenos_float32_to_7e3(c.r)),\n";
    out << "                xenos_7e3_to_float32(xenos_float32_to_7e3(c.g)),\n";
    out << "                xenos_7e3_to_float32(xenos_float32_to_7e3(c.b)),\n";
    out << "                rint(saturate(c.a) * 3.0f) * (1.0f / 3.0f));\n";
    out << "}\n\n";
  }

  if (uses_pwl) {
    out << "// Exact Xbox 360 4-segment Piecewise-Linear (PWL) Gamma curve helpers.\n";
    out << "inline float xenos_pwl_encode_scalar(float x) {\n";
    out << "  float c = saturate(x);\n";
    out << "  if (c < 0.0625f) { return c * 4.0f; }\n";
    out << "  if (c < 0.125f) { return c * 2.0f + 0.125f; }\n";
    out << "  if (c < 0.5f) { return c + 0.25f; }\n";
    out << "  return c * 0.5f + 0.5f;\n";
    out << "}\n\n";

    out << "inline float xenos_pwl_decode_scalar(float y) {\n";
    out << "  float c = saturate(y);\n";
    out << "  if (c < 0.25f) { return c * 0.25f; }\n";
    out << "  if (c < 0.375f) { return c * 0.5f - 0.0625f; }\n";
    out << "  if (c < 0.75f) { return c - 0.25f; }\n";
    out << "  return c * 2.0f - 1.0f;\n";
    out << "}\n\n";

    out << "inline float4 xenos_pwl_encode(float4 c) {\n";
    out << "  return float4(xenos_pwl_encode_scalar(c.r), xenos_pwl_encode_scalar(c.g),\n";
    out << "                xenos_pwl_encode_scalar(c.b), saturate(c.a));\n";
    out << "}\n\n";

    out << "inline float4 xenos_pwl_decode(float4 c) {\n";
    out << "  return float4(xenos_pwl_decode_scalar(c.r), xenos_pwl_decode_scalar(c.g),\n";
    out << "                xenos_pwl_decode_scalar(c.b), saturate(c.a));\n";
    out << "}\n\n";

    out << "inline float3 xenos_pwl_decode_rgb(float3 c) {\n";
    out << "  return float3(xenos_pwl_decode_scalar(c.r), xenos_pwl_decode_scalar(c.g),\n";
    out << "                xenos_pwl_decode_scalar(c.b));\n";
    out << "}\n\n";
  }

  if (uses_16expand) {
    out << "// Exact Xenos EDRAM 16_16 / 16_16_16_16_EXPAND signed [-32, 32] clamp & quantize.\n";
    out << "inline float4 xenos_clamp_16expand(float4 c) {\n";
    out << "  float4 cl = clamp(c, float4(-32.0f), float4(32.0f));\n";
    out << "  return rint(cl * (32767.0f / 32.0f)) * (32.0f / 32767.0f);\n";
    out << "}\n\n";
  }

  if (uses_prog_blend_read) {
    out << "// Apple Silicon Tile Memory Programmable Blending (Xenos RB_BLENDCONTROL).\n";
    out << "inline float4 xenos_blend_factor(uint factor, float4 src, float4 src1, float4 dst,\n";
    out << "                                 float4 bc) {\n";
    out << "  switch (factor & 0x1Fu) {\n";
    out << "    case 0u:  return float4(0.0f);\n";
    out << "    case 1u:  return float4(1.0f);\n";
    out << "    case 4u:  return src;\n";
    out << "    case 5u:  return float4(1.0f) - src;\n";
    out << "    case 6u:  return float4(src.a);\n";
    out << "    case 7u:  return float4(1.0f - src.a);\n";
    out << "    case 8u:  return dst;\n";
    out << "    case 9u:  return float4(1.0f) - dst;\n";
    out << "    case 10u: return float4(dst.a);\n";
    out << "    case 11u: return float4(1.0f - dst.a);\n";
    out << "    case 12u: return bc;\n";
    out << "    case 13u: return float4(1.0f) - bc;\n";
    out << "    case 14u: return float4(bc.a);\n";
    out << "    case 15u: return float4(1.0f - bc.a);\n";
    out << "    case 16u: return float4(float3(min(src.a, 1.0f - dst.a)), 1.0f);\n";
    out << "    case 17u: return src1;\n";
    out << "    case 18u: return float4(1.0f) - src1;\n";
    out << "    case 19u: return float4(src1.a);\n";
    out << "    case 20u: return float4(1.0f - src1.a);\n";
    out << "    default:  return float4(1.0f);\n";
    out << "  }\n";
    out << "}\n\n";

    out << "inline float3 xenos_blend_op3(uint op, float3 s, float3 d) {\n";
    out << "  switch (op & 7u) {\n";
    out << "    case 1u: return s - d;\n";
    out << "    case 2u: return min(s, d);\n";
    out << "    case 3u: return max(s, d);\n";
    out << "    case 4u: return d - s;\n";
    out << "    default: return s + d;\n";
    out << "  }\n";
    out << "}\n\n";

    out << "inline float xenos_blend_op1(uint op, float s, float d) {\n";
    out << "  switch (op & 7u) {\n";
    out << "    case 1u: return s - d;\n";
    out << "    case 2u: return min(s, d);\n";
    out << "    case 3u: return max(s, d);\n";
    out << "    case 4u: return d - s;\n";
    out << "    default: return s + d;\n";
    out << "  }\n";
    out << "}\n\n";

    out << "inline float4 xenos_programmable_blend(float4 src, float4 src1, float4 dst, uint "
           "ctrl,\n";
    out << "                                       float4 bc) {\n";
    out << "  if ((ctrl & 0x8000u) == 0u) { return src; }\n";
    out << "  float3 sf_rgb = xenos_blend_factor(ctrl & 0x1Fu, src, src1, dst, bc).rgb;\n";
    out << "  float3 df_rgb = xenos_blend_factor((ctrl >> 8u) & 0x1Fu, src, src1, dst, bc).rgb;\n";
    out << "  uint rgb_op = (ctrl >> 5u) & 7u;\n";
    out << "  float3 out_rgb = (rgb_op == 2u || rgb_op == 3u)\n";
    out << "      ? xenos_blend_op3(rgb_op, src.rgb, dst.rgb)\n";
    out << "      : xenos_blend_op3(rgb_op, xenos_mul(float4(src.rgb, 0.0f), float4(sf_rgb, "
           "0.0f)).rgb,\n";
    out << "                        xenos_mul(float4(dst.rgb, 0.0f), float4(df_rgb, 0.0f)).rgb);\n";
    out << "  float sf_a = xenos_blend_factor((ctrl >> 16u) & 0x1Fu, src, src1, dst, bc).a;\n";
    out << "  float df_a = xenos_blend_factor((ctrl >> 24u) & 0x1Fu, src, src1, dst, bc).a;\n";
    out << "  uint a_op = (ctrl >> 21u) & 7u;\n";
    out << "  float out_a = (a_op == 2u || a_op == 3u)\n";
    out << "      ? xenos_blend_op1(a_op, src.a, dst.a)\n";
    out << "      : xenos_blend_op1(a_op, xenos_mul(src.a, sf_a), xenos_mul(dst.a, df_a));\n";
    out << "  return float4(out_rgb, out_a);\n";
    out << "}\n\n";
  }
}

void EmitRovEdramHelpers(std::ostringstream& out) {
  out << "// Tier-B Bit-Exact ROV Output-Merger helper (10 MiB raw eDRAM buffer, 80x16 tiles).\n";
  out << "#ifndef XELLO_ROV_OM_HELPER_DEFINED\n";
  out << "#define XELLO_ROV_OM_HELPER_DEFINED\n\n";

  out << "struct alignas(16) XelloRovOmParams {\n";
  out << "  uint edram_pitch_tiles;\n";
  out << "  uint msaa_samples;\n";
  out << "  uint color_rt_mask;\n";
  out << "  uint depth_control;\n";
  out << "  uint depth_edram_base;\n";
  out << "  uint color_edram_base[4];\n";
  out << "  uint color_formats[4];\n";
  out << "  uint color_write_masks[4];\n";
  out << "  uint blend_controls[4];\n";
  out << "  uint reserved_0;\n";
  out << "  uint flags;\n";
  out << "  uint stencil_ref_mask;\n";
  out << "  uint stencil_ref_mask_bf;\n";
  out << "  uint depth_bounds_lo16;\n";
  out << "  float poly_offset_scale;\n";
  out << "  float poly_offset_offset;\n";
  out << "  float4 blend_constant;\n";
  out << "};\n";
  out << "static_assert(sizeof(XelloRovOmParams) == 128u, \"XelloRovOmParams size\");\n\n";

  out << "struct XelloRovPixelOut {\n";
  out << "  float4 color0;\n";
  out << "  float4 color1;\n";
  out << "  float4 color2;\n";
  out << "  float4 color3;\n";
  out << "  float depth;\n";
  out << "  uint color_written_mask;\n";
  out << "  bool writes_depth;\n";
  out << "  bool killed;\n";
  out << "};\n\n";

  out << "// Exact Xenos 20e4 (D24FS8) float depth <-> IEEE FP32 (matching edram_rov_om.metal).\n";
  out << "inline uint xenos_rov_float32_to_20e4(float x, bool round_nearest_even) {\n";
  out << "  // Clamp to [0.0, 2.0 - 2^-20] (0x3FFFFFF8u) so subnormal scaling never hits +Inf.\n";
  out << "  const float c = clamp(select(0.0f, x, x > 0.0f), 0.0f, as_type<float>(0x3FFFFFF8u));\n";
  out << "  const uint bits = as_type<uint>(c);\n";
  out << "  // 2^34 = as_type<float>(0x50800000u) -> exact exponent addition, zero mantissa "
         "loss.\n";
  out << "  const float scaled = c * as_type<float>(0x50800000u);\n";
  out << "  const uint sub_res = round_nearest_even ? uint(rint(scaled)) : uint(trunc(scaled));\n";
  out << "  const uint shifted = bits - 0x38000000u;\n";
  out << "  const uint norm_res = round_nearest_even ? ((shifted + 3u + ((shifted >> 3u) & 1u)) "
         ">> 3u)\n";
  out << "                                           : (shifted >> 3u);\n";
  out << "  return select(norm_res, sub_res, bits < 0x38800000u);\n";
  out << "}\n\n";

  out << "inline float xenos_rov_20e4_to_float32(uint bits24) {\n";
  out << "  const uint d24 = bits24 & 0xFFFFFFu;\n";
  out << "  const float sub_val = float(d24) * as_type<float>(0x2E800000u);\n";
  out << "  const float norm_val = as_type<float>((d24 + 0x07000000u) << 3u);\n";
  out << "  return select(norm_val, sub_val, d24 < 0x100000u);\n";
  out << "}\n\n";

  out << "inline uint xenos_rov_pack_unorm24(float v) {\n";
  out << "  const float c = clamp(select(0.0f, v, v > 0.0f), 0.0f, 1.0f);\n";
  out << "  return min(uint(rint(c * 16777215.0f)), 0xFFFFFFu);\n";
  out << "}\n\n";

  out << "// Exact 32-bit word index into 10 MiB raw eDRAM (matches EdramSampleOffsetBytes).\n";
  out << "inline uint xenos_rov_sample_word_offset(uint2 px, uint sample_idx, uint edram_base,\n";
  out << "                                         uint pitch_tiles, uint msaa_samples,\n";
  out << "                                         bool is_64bpp, bool swap_depth_columns) {\n";
  out << "  const uint msaa = min(msaa_samples, 2u);\n";
  out << "  const uint w_shift = 2u - ((msaa == 2u) ? 1u : 0u) - (is_64bpp ? 1u : 0u);\n";
  out << "  const uint tile_w = 20u << w_shift;\n";
  out << "  const uint tile_x = (px.x / 20u) >> w_shift;\n";
  out << "  const uint local_px = px.x - tile_x * tile_w;\n";
  out << "  const uint h_shift = (msaa == 0u) ? 4u : 3u;\n";
  out << "  const uint tile_y = px.y >> h_shift;\n";
  out << "  const uint local_py = px.y & ((1u << h_shift) - 1u);\n";
  out << "  const uint tile_idx = (edram_base + tile_y * pitch_tiles + tile_x) & 0x7FFu;\n";
  out << "  const uint msaa_x_scale = (msaa == 2u) ? 2u : 1u;\n";
  out << "  const uint msaa_y_scale = (msaa == 0u) ? 1u : 2u;\n";
  out << "  const uint sub_x = (msaa == 2u) ? ((sample_idx >> 1u) & 1u) : 0u;\n";
  out << "  const uint sub_y = (msaa == 0u) ? 0u : (sample_idx & 1u);\n";
  out << "  const uint sx = (local_px * msaa_x_scale + sub_x) * (is_64bpp ? 2u : 1u);\n";
  out << "  const uint sy = local_py * msaa_y_scale + sub_y;\n";
  out << "  const uint final_sx = swap_depth_columns ? ((sx < 40u) ? (sx + 40u) : (sx - 40u)) : "
         "sx;\n";
  out << "  return tile_idx * 1280u + sy * 80u + final_sx;\n";
  out << "}\n\n";

  out << "inline bool xenos_rov_compare_u32(uint lhs, uint rhs, uint func) {\n";
  out << "  switch (func & 7u) {\n";
  out << "    case 0u: return false;\n";
  out << "    case 1u: return lhs < rhs;\n";
  out << "    case 2u: return lhs == rhs;\n";
  out << "    case 3u: return lhs <= rhs;\n";
  out << "    case 4u: return lhs > rhs;\n";
  out << "    case 5u: return lhs != rhs;\n";
  out << "    case 6u: return lhs >= rhs;\n";
  out << "    default: return true;\n";
  out << "  }\n";
  out << "}\n\n";

  out << "inline bool xenos_rov_compare_f32(float lhs, float rhs, uint func) {\n";
  out << "  switch (func & 7u) {\n";
  out << "    case 0u: return false;\n";
  out << "    case 1u: return lhs < rhs;\n";
  out << "    case 2u: return lhs == rhs;\n";
  out << "    case 3u: return lhs <= rhs;\n";
  out << "    case 4u: return lhs > rhs;\n";
  out << "    case 5u: return lhs != rhs;\n";
  out << "    case 6u: return lhs >= rhs;\n";
  out << "    default: return true;\n";
  out << "  }\n";
  out << "}\n\n";

  out << "inline uint xenos_rov_apply_stencil_op(uint cur, uint ref_val, uint op) {\n";
  out << "  switch (op & 7u) {\n";
  out << "    case 0u: return cur;\n";
  out << "    case 1u: return 0u;\n";
  out << "    case 2u: return ref_val & 0xFFu;\n";
  out << "    case 3u: return min(cur + 1u, 255u);\n";
  out << "    case 4u: return (cur > 0u) ? (cur - 1u) : 0u;\n";
  out << "    case 5u: return (~cur) & 0xFFu;\n";
  out << "    case 6u: return (cur + 1u) & 0xFFu;\n";
  out << "    case 7u: return (cur - 1u) & 0xFFu;\n";
  out << "    default: return cur;\n";
  out << "  }\n";
  out << "}\n\n";

  out << "inline float xenos_rov_compute_poly_offset(float dz_dx, float dz_dy,\n";
  out << "                                           bool is_front_facing,\n";
  out << "                                           constant XelloRovOmParams& rov_params) {\n";
  out << "  const bool front_en = (rov_params.flags & (1u << 9u)) != 0u;\n";
  out << "  const bool back_en = (rov_params.flags & (1u << 10u)) != 0u;\n";
  out << "  if (!(is_front_facing ? front_en : back_en)) {\n";
  out << "    return 0.0f;\n";
  out << "  }\n";
  out << "  float scale = rov_params.poly_offset_scale;\n";
  out << "  float offset = rov_params.poly_offset_offset;\n";
  out << "  if ((rov_params.flags & (1u << 11u)) != 0u) {\n";
  out << "    const half2 scales = as_type<half2>(as_type<uint>(rov_params.poly_offset_scale));\n";
  out << "    const half2 offsets = "
         "as_type<half2>(as_type<uint>(rov_params.poly_offset_offset));\n";
  out << "    scale = is_front_facing ? float(scales.x) : float(scales.y);\n";
  out << "    offset = is_front_facing ? float(offsets.x) : float(offsets.y);\n";
  out << "  }\n";
  out << "  const float max_slope = max(fabs(dz_dx), fabs(dz_dy));\n";
  out << "  return max_slope * scale + offset;\n";
  out << "}\n\n";

  out << "inline bool xenos_rov_is_64bpp(uint fmt) {\n";
  out << "  return fmt == 5u || fmt == 7u || fmt == 15u;\n";
  out << "}\n\n";

  out << "inline float4 xenos_rov_unpack_color(uint lo, uint hi, uint fmt) {\n";
  out << "  switch (fmt & 0xFu) {\n";
  out << "    case 1u: { // k_8_8_8_8_GAMMA (PWL)\n";
  out << "      float4 enc = float4(float(lo & 0xFFu), float((lo >> 8u) & 0xFFu),\n";
  out << "                          float((lo >> 16u) & 0xFFu), float(lo >> 24u)) * (1.0f / "
         "255.0f);\n";
  out << "      return xenos_pwl_decode(enc);\n";
  out << "    }\n";
  out << "    case 2u:\n";
  out << "    case 10u: { // k_2_10_10_10 / k_2_10_10_10_AS_16_16_16_16 (32bpp in eDRAM)\n";
  out << "      return float4(float(lo & 0x3FFu) / 1023.0f, float((lo >> 10u) & 0x3FFu) / "
         "1023.0f,\n";
  out << "                    float((lo >> 20u) & 0x3FFu) / 1023.0f, float(lo >> 30u) / 3.0f);\n";
  out << "    }\n";
  out << "    case 3u:\n";
  out << "    case 12u: { // k_2_10_10_10_FLOAT / k_2_10_10_10_FLOAT_AS_16_16_16_16 (7e3 32bpp)\n";
  out << "      return float4(xenos_7e3_to_float32(lo & 0x3FFu),\n";
  out << "                    xenos_7e3_to_float32((lo >> 10u) & 0x3FFu),\n";
  out << "                    xenos_7e3_to_float32((lo >> 20u) & 0x3FFu),\n";
  out << "                    float(lo >> 30u) * (1.0f / 3.0f));\n";
  out << "    }\n";
  out << "    case 4u: { // k_16_16 (signed 16_EXPAND [-32, 32])\n";
  out << "      int2 s = int2(int(lo << 16u) >> 16, int(lo) >> 16);\n";
  out << "      return float4(float2(s) * (32.0f / 32767.0f), 0.0f, 1.0f);\n";
  out << "    }\n";
  out << "    case 5u: { // k_16_16_16_16 (signed 16_EXPAND 64bpp)\n";
  out << "      int4 s = int4(int(lo << 16u) >> 16, int(lo) >> 16,\n";
  out << "                    int(hi << 16u) >> 16, int(hi) >> 16);\n";
  out << "      return float4(s) * (32.0f / 32767.0f);\n";
  out << "    }\n";
  out << "    case 6u: { // k_16_16_FLOAT\n";
  out << "      half2 h = as_type<half2>(lo);\n";
  out << "      return float4(float(h.x), float(h.y), 0.0f, 1.0f);\n";
  out << "    }\n";
  out << "    case 7u: { // k_16_16_16_16_FLOAT (64bpp)\n";
  out << "      half2 h0 = as_type<half2>(lo);\n";
  out << "      half2 h1 = as_type<half2>(hi);\n";
  out << "      return float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));\n";
  out << "    }\n";
  out << "    case 14u: { // k_32_FLOAT\n";
  out << "      return float4(as_type<float>(lo), 0.0f, 0.0f, 1.0f);\n";
  out << "    }\n";
  out << "    case 15u: { // k_32_32_FLOAT\n";
  out << "      return float4(as_type<float>(lo), as_type<float>(hi), 0.0f, 1.0f);\n";
  out << "    }\n";
  out << "    default: { // k_8_8_8_8\n";
  out << "      return float4(float(lo & 0xFFu), float((lo >> 8u) & 0xFFu),\n";
  out << "                    float((lo >> 16u) & 0xFFu), float(lo >> 24u)) * (1.0f / 255.0f);\n";
  out << "    }\n";
  out << "  }\n";
  out << "}\n\n";

  out << "inline uint2 xenos_rov_pack_color(uint fmt, float4 c) {\n";
  out << "  switch (fmt & 0xFu) {\n";
  out << "    case 1u: { // k_8_8_8_8_GAMMA (PWL)\n";
  out << "      float4 enc = xenos_pwl_encode(c);\n";
  out << "      uint4 u = uint4(rint(saturate(enc) * 255.0f));\n";
  out << "      return uint2((u.r & 0xFFu) | ((u.g & 0xFFu) << 8u) |\n";
  out << "                   ((u.b & 0xFFu) << 16u) | ((u.a & 0xFFu) << 24u), 0u);\n";
  out << "    }\n";
  out << "    case 2u:\n";
  out << "    case 10u: { // k_2_10_10_10 / k_2_10_10_10_AS_16_16_16_16 (32bpp in eDRAM)\n";
  out << "      uint3 rgb = uint3(rint(saturate(c.rgb) * 1023.0f));\n";
  out << "      uint a = uint(rint(saturate(c.a) * 3.0f));\n";
  out << "      return uint2((rgb.r & 0x3FFu) | ((rgb.g & 0x3FFu) << 10u) |\n";
  out << "                   ((rgb.b & 0x3FFu) << 20u) | ((a & 0x3u) << 30u), 0u);\n";
  out << "    }\n";
  out << "    case 3u:\n";
  out << "    case 12u: { // k_2_10_10_10_FLOAT / k_2_10_10_10_FLOAT_AS_16_16_16_16 (7e3 32bpp)\n";
  out << "      uint r = xenos_float32_to_7e3(c.r);\n";
  out << "      uint g = xenos_float32_to_7e3(c.g);\n";
  out << "      uint b = xenos_float32_to_7e3(c.b);\n";
  out << "      uint a = uint(rint(saturate(c.a) * 3.0f));\n";
  out << "      return uint2((r & 0x3FFu) | ((g & 0x3FFu) << 10u) |\n";
  out << "                   ((b & 0x3FFu) << 20u) | ((a & 0x3u) << 30u), 0u);\n";
  out << "    }\n";
  out << "    case 4u: { // k_16_16 (signed 16_EXPAND [-32, 32])\n";
  out << "      float4 q = xenos_clamp_16expand(c);\n";
  out << "      int2 s = int2(clamp(rint(q.xy * (32767.0f / 32.0f)), -32768.0f, 32767.0f));\n";
  out << "      return uint2((uint(s.x) & 0xFFFFu) | ((uint(s.y) & 0xFFFFu) << 16u), 0u);\n";
  out << "    }\n";
  out << "    case 5u: { // k_16_16_16_16 (signed 16_EXPAND 64bpp)\n";
  out << "      float4 q = xenos_clamp_16expand(c);\n";
  out << "      int4 s = int4(clamp(rint(q * (32767.0f / 32.0f)), -32768.0f, 32767.0f));\n";
  out << "      return uint2((uint(s.x) & 0xFFFFu) | ((uint(s.y) & 0xFFFFu) << 16u),\n";
  out << "                   (uint(s.z) & 0xFFFFu) | ((uint(s.w) & 0xFFFFu) << 16u));\n";
  out << "    }\n";
  out << "    case 6u: { // k_16_16_FLOAT\n";
  out << "      return uint2(as_type<uint>(half2(half(c.x), half(c.y))), 0u);\n";
  out << "    }\n";
  out << "    case 7u: { // k_16_16_16_16_FLOAT (64bpp)\n";
  out << "      return uint2(as_type<uint>(half2(half(c.x), half(c.y))),\n";
  out << "                   as_type<uint>(half2(half(c.z), half(c.w))));\n";
  out << "    }\n";
  out << "    case 14u: { // k_32_FLOAT\n";
  out << "      return uint2(as_type<uint>(c.x), 0u);\n";
  out << "    }\n";
  out << "    case 15u: { // k_32_32_FLOAT\n";
  out << "      return uint2(as_type<uint>(c.x), as_type<uint>(c.y));\n";
  out << "    }\n";
  out << "    default: { // k_8_8_8_8\n";
  out << "      uint4 u = uint4(rint(saturate(c) * 255.0f));\n";
  out << "      return uint2((u.r & 0xFFu) | ((u.g & 0xFFu) << 8u) |\n";
  out << "                   ((u.b & 0xFFu) << 16u) | ((u.a & 0xFFu) << 24u), 0u);\n";
  out << "    }\n";
  out << "  }\n";
  out << "}\n\n";

  out << "#endif  // XELLO_ROV_OM_HELPER_DEFINED\n\n";
}

void EmitCommonPreamble(std::ostringstream& out, bool needs_vfetch_helpers, bool uses_memexport,
                        bool uses_cube_alu, bool uses_cube_tfetch, bool uses_transcendentals,
                        bool needs_compare_helper, bool uses_tex_sample,
                        bool uses_border_color_frac, bool emit_ps_memexport_queue,
                        std::uint32_t ps_memexport_queue_cap) {
  out << "// Auto-generated by Xello Direct UCODE -> SSA IR -> MSL 4.1 Compiler\n";
  out << "// Target: Metal Shading Language 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)\n\n";
  out << "#include <metal_stdlib>\n";
  out << "using namespace metal;\n\n";

  // Canonical [[buffer(0)]] XelloSystemConstants.
  out << "struct XelloSystemConstants {\n";
  out << "  float4 viewport_scale;\n";
  out << "  float4 viewport_offset;\n";
  out << "  float ndc_z_scale;\n";
  out << "  float ndc_z_offset;\n";
  out << "  int vfetch_base_vertex;\n";
  out << "  float alpha_test_ref;\n";
  out << "  float2 pixel_pos_offset;\n";
  out << "  uint reserved_0;\n";
  out << "  uint padding_0;\n";
  out << "  uint bool_constants[8];\n";
  out << "  uint loop_constants[32];\n";
  out << "  uint d3d9_state_flags;\n";
  out << "  uint padding_1;\n";
  out << "  float2 ndc_xy_scale;\n";
  out << "  float2 ndc_xy_offset;\n";
  out << "  float2 window_offset;\n";
  out << "  float4 user_clip_planes[6];\n";
  out << "  uint user_clip_plane_mask;\n";
  out << "  uint texture_pwl_gamma_mask;\n";
  out << "  uint rt_color_exp_bias_packed;\n";
  out << "  uint padding_2;\n";
  out << "  float4 blend_constant;\n";
  out << "  uint edram_blend_control[4];\n";
  out << "};\n";
  out << "static_assert(sizeof(XelloSystemConstants) == 400u, \"XelloSystemConstants size\");\n\n";

  // Canonical [[buffer(2)]] XelloFetchConstants.
  out << "struct XelloFetchConstants {\n";
  out << "  uint2 vertex_fetch[96];\n";
  out << "  uint4 texture_fetch[32];\n";
  out << "  uint4 memexport_streams[4];\n";
  out << "};\n\n";

  // Exact Xenos safe math helpers (0 * Inf == 0 under MTLMathModeSafe).
  out << "inline float xenos_mul(float a, float b) {\n";
  out << "  return select(a * b, 0.0f, a == 0.0f || b == 0.0f);\n";
  out << "}\n\n";

  out << "inline float4 xenos_mul(float4 a, float4 b) {\n";
  out << "  return select(a * b, float4(0.0f), (a == 0.0f) || (b == 0.0f));\n";
  out << "}\n\n";

  out << "inline float xenos_max(float a, float b) {\n";
  out << "  return select(b, a, a >= b);\n";
  out << "}\n\n";

  out << "inline float4 xenos_max(float4 a, float4 b) {\n";
  out << "  return select(b, a, a >= b);\n";
  out << "}\n\n";

  out << "inline float xenos_min(float a, float b) {\n";
  out << "  return select(b, a, a < b);\n";
  out << "}\n\n";

  out << "inline float4 xenos_min(float4 a, float4 b) {\n";
  out << "  return select(b, a, a < b);\n";
  out << "}\n\n";

  out << "inline bool xenos_bool_const(constant XelloSystemConstants& sys, uint idx) {\n";
  out << "  return ((sys.bool_constants[(idx >> 5u) & 7u] >> (idx & 31u)) & 1u) != 0u;\n";
  out << "}\n\n";

  if (needs_compare_helper) {
    out << "inline bool xenos_compare(float lhs, float rhs, uint func) {\n";
    out << "  switch (func & 7u) {\n";
    out << "    case 0u: return false;\n";
    out << "    case 1u: return lhs < rhs;\n";
    out << "    case 2u: return lhs == rhs;\n";
    out << "    case 3u: return lhs <= rhs;\n";
    out << "    case 4u: return lhs > rhs;\n";
    out << "    case 5u: return lhs != rhs;\n";
    out << "    case 6u: return lhs >= rhs;\n";
    out << "    default: return true;\n";
    out << "  }\n";
    out << "}\n\n";
  }

  if (uses_transcendentals) {
    out << "inline float xenos_rcp(float x) {\n";
    out << "  return 1.0f / x;\n";
    out << "}\n\n";

    out << "inline float xenos_rcpc(float x) {\n";
    out << "  float r = 1.0f / x;\n";
    out << "  return clamp(r, -FLT_MAX, FLT_MAX);\n";
    out << "}\n\n";

    out << "inline float xenos_rcpf(float x) {\n";
    out << "  float r = 1.0f / x;\n";
    out << "  return isinf(r) ? 0.0f : r;\n";
    out << "}\n\n";

    out << "inline float xenos_rsq(float x) {\n";
    out << "  return rsqrt(x);\n";
    out << "}\n\n";

    out << "inline float xenos_rsqc(float x) {\n";
    out << "  float r = rsqrt(x);\n";
    out << "  return clamp(r, -FLT_MAX, FLT_MAX);\n";
    out << "}\n\n";

    out << "inline float xenos_rsqf(float x) {\n";
    out << "  float r = rsqrt(x);\n";
    out << "  return isinf(r) ? 0.0f : r;\n";
    out << "}\n\n";

    out << "inline float xenos_log2(float x) {\n";
    out << "  return log2(x);\n";
    out << "}\n\n";

    out << "inline float xenos_log2c(float x) {\n";
    out << "  return (x == 0.0f) ? -FLT_MAX : log2(x);\n";
    out << "}\n\n";

    out << "inline float xenos_exp2(float x) {\n";
    out << "  return exp2(x);\n";
    out << "}\n\n";
  }

  if (uses_cube_alu) {
    out << "inline float4 xenos_cube(float4 a, float4 b) {\n";
    out << "  // ATI Xenos CUBEv: a=(z,z,x,y), b=(y,x,z,z) -> (tc, sc, 2*ma, face_id)\n";
    out << "  float ax = fabs(a.z);\n";
    out << "  float ay = fabs(a.w);\n";
    out << "  float az = fabs(a.x);\n";
    out << "  if (az >= ax && az >= ay) {\n";
    out << "    float face = (a.x < 0.0f) ? 5.0f : 4.0f;\n";
    out << "    float sc = (a.x < 0.0f) ? -b.y : b.y;\n";
    out << "    return float4(-b.x, sc, 2.0f * a.x, face);\n";
    out << "  } else if (ay >= ax) {\n";
    out << "    float face = (a.w < 0.0f) ? 3.0f : 2.0f;\n";
    out << "    float tc = (a.w < 0.0f) ? -b.z : b.z;\n";
    out << "    return float4(tc, b.y, 2.0f * a.w, face);\n";
    out << "  } else {\n";
    out << "    float face = (a.z < 0.0f) ? 1.0f : 0.0f;\n";
    out << "    float sc = (a.z < 0.0f) ? b.z : -b.z;\n";
    out << "    return float4(-b.x, sc, 2.0f * a.z, face);\n";
    out << "  }\n";
    out << "}\n\n";
  }

  if (uses_tex_sample) {
    out << "// D3D9-GAP-11: Decodes SQ_TEX_4[21:12] signed 10-bit S5.5 sampler LOD bias.\n";
    out << "inline float xenos_sampler_lod_bias(constant XelloFetchConstants& fc, uint slot) {\n";
    out << "  return float(int(fc.texture_fetch[slot & 31u].w << 10u) >> 22) * (1.0f / 32.0f);\n";
    out << "}\n\n";

    out << "inline float xenos_snap_axis_point(float coord, uint dim) {\n";
    out << "  float d = max(float(dim), 1.0f);\n";
    out << "  return (floor(coord * d) + 0.5f) / d;\n";
    out << "}\n\n";

    out << "inline float xenos_vol_z_coord(constant XelloFetchConstants& fc, uint slot, float "
           "cz,\n";
    out << "                               uint depth) {\n";
    out << "  return ((fc.texture_fetch[slot & 31u].z & 0x10000u) != 0u)\n";
    out << "             ? xenos_snap_axis_point(cz, depth)\n";
    out << "             : cz;\n";
    out << "}\n\n";
  }

  if (uses_border_color_frac) {
    out << "// D3D9-GAP-11: Xenos getBCF (kGetTextureBorderColorFrac) bilinear border fraction.\n";
    out << "inline float xenos_border_axis_inside(float coord, float dim, uint clamp_mode, "
           "bool unnorm) {\n";
    out << "  if (clamp_mode == 6u) {\n";
    out << "    float t = (unnorm ? coord : (coord * dim)) - 0.5f;\n";
    out << "    return saturate(min(t + 1.0f, dim - t));\n";
    out << "  }\n";
    out << "  if (clamp_mode == 7u) {\n";
    out << "    float t = (unnorm ? fabs(coord) : (fabs(coord) * dim)) - 0.5f;\n";
    out << "    return saturate(dim - t);\n";
    out << "  }\n";
    out << "  return 1.0f;\n";
    out << "}\n\n";

    out << "inline float xenos_border_color_frac(constant XelloFetchConstants& fc, uint slot,\n";
    out << "                                     float3 coord, uint dim_count, bool unnorm) {\n";
    out << "  if (dim_count == 0u) {\n";
    out << "    return 0.0f;\n";
    out << "  }\n";
    out << "  uint4 tf = fc.texture_fetch[slot & 31u];\n";
    out << "  uint meta = tf.w;\n";
    out << "  uint tex_w = tf.x & 0xFFFFu;\n";
    out << "  uint tex_h = ((tf.x >> 16u) != 0u) ? (tf.x >> 16u) : tf.y;\n";
    out << "  uint tex_d = ((tf.x >> 16u) != 0u) ? (tf.y & 0xFFFFu) : tf.z;\n";
    out << "  float inside = xenos_border_axis_inside(coord.x, max(float(tex_w), 1.0f),\n";
    out << "                                          (meta >> 22u) & 7u, unnorm);\n";
    out << "  if (dim_count >= 2u) {\n";
    out << "    inside *= xenos_border_axis_inside(coord.y, max(float(tex_h), 1.0f),\n";
    out << "                                       (meta >> 25u) & 7u, unnorm);\n";
    out << "  }\n";
    out << "  if (dim_count >= 3u) {\n";
    out << "    inside *= xenos_border_axis_inside(coord.z, max(float(tex_d), 1.0f),\n";
    out << "                                       (meta >> 28u) & 7u, unnorm);\n";
    out << "  }\n";
    out << "  return saturate(1.0f - inside);\n";
    out << "}\n\n";
  }

  if (uses_cube_alu || uses_cube_tfetch) {
    out << "// Reconstructs a 3D cube-map direction vector from Xenos tfetchCube coordinates:\n";
    out << "// (s_biased in [1,2], t_biased in [1,2], face_id in 0..5 = +X,-X,+Y,-Y,+Z,-Z).\n";
    out << "inline float3 xenos_cube_face_uv_to_dir(float s_biased, float t_biased, float "
           "face_id) {\n";
    out << "  const float u = (s_biased - 1.5f) * 2.0f;\n";
    out << "  const float v = (t_biased - 1.5f) * 2.0f;\n";
    out << "  const float safe_face = isfinite(face_id) ? face_id : 0.0f;\n";
    out << "  const uint face = uint(clamp(floor(safe_face + 0.5f), 0.0f, 5.0f));\n";
    out << "  switch (face) {\n";
    out << "    case 0u: return float3(1.0f, -v, -u);\n";
    out << "    case 1u: return float3(-1.0f, -v, u);\n";
    out << "    case 2u: return float3(u, 1.0f, v);\n";
    out << "    case 3u: return float3(u, -1.0f, -v);\n";
    out << "    case 4u: return float3(u, -v, 1.0f);\n";
    out << "    default: return float3(-u, -v, -1.0f);\n";
    out << "  }\n";
    out << "}\n\n";
  }

  if (needs_vfetch_helpers || uses_memexport) {
    out << "// Endian swap helpers for big-endian Xbox 360 guest RAM.\n";
    out << "inline uint xenos_swap_none(uint v) { return v; }\n";
    out << "inline uint xenos_swap_8in16(uint v) {\n";
    out << "  return ((v & 0x00FF00FFu) << 8u) | ((v >> 8u) & 0x00FF00FFu);\n";
    out << "}\n";
    out << "inline uint xenos_swap_8in32(uint v) {\n";
    out << "  return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) |\n";
    out << "         ((v >> 8u) & 0x0000FF00u) | ((v >> 24u) & 0x000000FFu);\n";
    out << "}\n";
    out << "inline uint xenos_swap_16in32(uint v) {\n";
    out << "  return (v << 16u) | (v >> 16u);\n";
    out << "}\n";
    out << "inline uint xenos_swap_u32(uint v, uint endian) {\n";
    out << "  switch (endian & 3u) {\n";
    out << "    case 1u: return xenos_swap_8in16(v);\n";
    out << "    case 2u: return xenos_swap_8in32(v);\n";
    out << "    case 3u: return xenos_swap_16in32(v);\n";
    out << "    default: return xenos_swap_none(v);\n";
    out << "  }\n";
    out << "}\n\n";
  }

  if (needs_vfetch_helpers) {
    EmitVFetchHelpers(out);
  }
  if (uses_memexport) {
    EmitMemExportHelpers(out, emit_ps_memexport_queue, ps_memexport_queue_cap);
  }
}

void EmitStageStructs(const ShaderModule& module, const EmitOptions& options, bool dual_source_hw,
                      bool dual_source_prog, std::ostringstream& out) {
  const auto& meta = module.metadata;
  const bool tess_mesh_mode =
      options.emit_tess_mesh_vs && module.shader_type == ShaderType::kVertex;
  const bool domain_mode = (options.tessellation_domain_mode || tess_mesh_mode) &&
                           module.shader_type == ShaderType::kVertex;
  const bool mesh_vs_mode =
      options.emit_mesh_callable_vs && module.shader_type == ShaderType::kVertex;
  const std::uint16_t interp_mask =
      (options.emit_all_interpolators || mesh_vs_mode || tess_mesh_mode) ? 0xFFFFU
                                                                         : meta.interpolator_mask;
  const bool compute_only =
      options.compute_memexport_mode && !domain_mode && module.shader_type == ShaderType::kVertex;
  const bool void_vs_mode = options.rasterization_disabled_memexport && !domain_mode &&
                            !options.compute_memexport_mode &&
                            module.shader_type == ShaderType::kVertex;
  const bool rov_mode = options.rov_edram_mode && module.shader_type == ShaderType::kPixel;
  const bool emit_ucp = options.emit_user_clip_planes &&
                        module.shader_type == ShaderType::kVertex &&
                        (!domain_mode || tess_mesh_mode) && !compute_only && !void_vs_mode;

  if (domain_mode) {
    out << "struct XelloDomainVertexOut {\n";
    out << "  float4 position;\n";
    if (meta.writes_point_size) {
      out << "  float point_size;\n";
    }
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      if ((interp_mask & (1U << i)) != 0U) {
        out << std::format("  float4 interp{};\n", i);
      }
    }
    if (tess_mesh_mode && emit_ucp) {
      out << "  float clip_dist[6];\n";
    }
    out << "};\n\n";

    if (tess_mesh_mode) {
      out << "struct StageInOut {\n";
      if (options.enable_invariant_position) {
        out << "  float4 position [[position, invariant]];\n";
      } else {
        out << "  float4 position [[position]];\n";
      }
      if (emit_ucp) {
        out << "  float clip_dist [[clip_distance]][6];\n";
      }
      for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
        out << std::format("  float4 interp{0} [[user(interp{0})]];\n", i);
      }
      out << "};\n\n";
      out << "using XelloTessTriMeshOutput = metal::mesh<StageInOut, void, 36, 36, "
             "metal::topology::triangle>;\n";
      out << "using XelloTessLineMeshOutput = metal::mesh<StageInOut, void, 20, 20, "
             "metal::topology::line>;\n\n";
      EmitTessDomainHelpers(out, /*emit_mesh_harness=*/true, emit_ucp);
    } else if (options.compute_memexport_mode) {
      EmitTessDomainHelpers(out, /*emit_mesh_harness=*/false, /*emit_ucp=*/false);
    }
    return;
  }

  if (mesh_vs_mode) {
    out << "struct XelloVsEvalOut {\n";
    out << "  float4 position;\n";
    out << "  float point_size;\n";
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      out << std::format("  float4 interp{};\n", i);
    }
    if (emit_ucp) {
      out << "  float clip_dist[6];\n";
    }
    out << "};\n\n";

    out << "struct StageInOut {\n";
    if (options.enable_invariant_position) {
      out << "  float4 position [[position, invariant]];\n";
    } else {
      out << "  float4 position [[position]];\n";
    }
    if (emit_ucp) {
      out << "  float clip_dist [[clip_distance]][6];\n";
    }
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      out << std::format("  float4 interp{0} [[user(interp{0})]];\n", i);
    }
    out << "  float2 point_coord [[user(xello_point_coord)]];\n";
    out << "};\n\n";

    out << "using XelloMeshOutput = metal::mesh<StageInOut, void, 4, 2, "
           "metal::topology::triangle>;\n\n";
    EmitMeshCallableHelpers(out, emit_ucp);
    return;
  }

  out << "struct StageInOut {\n";
  if (compute_only || void_vs_mode) {
    out << "  float4 position;\n";
    if (meta.writes_point_size) {
      out << "  float point_size;\n";
    }
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      if ((interp_mask & (1U << i)) != 0U) {
        out << std::format("  float4 interp{};\n", i);
      }
    }
  } else {
    if (module.shader_type == ShaderType::kVertex && options.enable_invariant_position) {
      out << "  float4 position [[position, invariant]];\n";
    } else {
      out << "  float4 position [[position]];\n";
    }
    if (module.shader_type == ShaderType::kVertex && meta.writes_point_size) {
      out << "  float point_size [[point_size]];\n";
    }
    if (emit_ucp) {
      out << "  float clip_dist [[clip_distance]][6];\n";
    }
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      if ((interp_mask & (1U << i)) != 0U) {
        const bool is_real_ps_interp = module.shader_type == ShaderType::kPixel &&
                                       (meta.interpolator_mask & (1U << i)) != 0U &&
                                       (!options.param_gen_enable || i != options.param_gen_pos);
        if (is_real_ps_interp && (options.interpolator_flat_mask & (1U << i)) != 0U) {
          out << std::format("  float4 interp{0} [[user(interp{0}), flat]];\n", i);
        } else if (is_real_ps_interp && (options.interpolator_centroid_mask & (1U << i)) != 0U) {
          out << std::format("  float4 interp{0} [[user(interp{0}), centroid_perspective]];\n", i);
        } else {
          out << std::format("  float4 interp{0} [[user(interp{0})]];\n", i);
        }
      }
    }
    if (module.shader_type == ShaderType::kPixel && options.ps_point_sprite_coord_input) {
      out << "  float2 point_coord [[user(xello_point_coord)]];\n";
    }
  }
  out << "};\n\n";

  if (module.shader_type == ShaderType::kPixel && !rov_mode) {
    out << "struct PixelOut {\n";
    if (dual_source_hw) {
      out << "  float4 color0 [[color(0), index(0)]];\n";
      out << "  float4 color1 [[color(0), index(1)]];\n";
    } else if (dual_source_prog) {
      out << "  float4 color0 [[color(0)]];\n";
    } else {
      const std::uint8_t color_mask =
          (meta.color_target_mask != 0U) ? meta.color_target_mask : 0x1U;
      for (std::uint32_t i = 0U; i < max_color_targets; ++i) {
        if ((color_mask & (1U << i)) != 0U) {
          out << std::format("  float4 color{0} [[color({0})]];\n", i);
        }
      }
    }
    if (meta.writes_depth) {
      out << "  float depth [[depth(any)]];\n";
    }
    out << "};\n\n";
  }
}

void EmitShaderEpilogue(const EmitterContext& ctx, std::ostringstream& out, std::uint32_t indent,
                        bool emit_void_return) {
  const std::string pad = Indent(indent);
  if (ctx.memexport_active && !ctx.ps_memexport_guard) {
    out << pad
        << "xenos_memexport_flush(guest_ram, fetch_consts, memexport_addr, "
           "memexport_addr_valid,\n";
    out << pad
        << "                      memexport_stream_idx, memexport_data, "
           "memexport_written_mask);\n";
  }

  if ((ctx.compute_mode && !ctx.domain_mode) || ctx.void_vs_mode) {
    if (emit_void_return) {
      out << pad << "return;\n";
    }
  } else if (ctx.domain_mode || ctx.mesh_vs_mode || ctx.module.shader_type == ShaderType::kVertex) {
    if (!ctx.compute_mode) {
      out << pad
          << "// D3D9 / Xenos PA_CL_VTE_CNTL & folded signed viewport / half-pixel / clip Z.\n";
      out << pad << "if ((sys.d3d9_state_flags & 0x80u) != 0u) {\n";
      out << pad
          << "  out.position.w = (out.position.w != 0.0f) ? (1.0f / out.position.w) : 1.0f;\n";
      out << pad << "}\n";
      out << pad << "if ((sys.d3d9_state_flags & 0x20u) != 0u) {\n";
      out << pad << "  out.position.xy *= out.position.w;\n";
      out << pad << "}\n";
      out << pad << "if ((sys.d3d9_state_flags & 0x40u) != 0u) {\n";
      out << pad << "  out.position.z *= out.position.w;\n";
      out << pad << "}\n";
      if ((!ctx.domain_mode || ctx.tess_mesh_mode) && ctx.options.emit_user_clip_planes) {
        out << pad
            << "// D3D9-GAP-10: Xenos PA_CL_UCP_0..5 user clip planes in guest clip space.\n";
        out << pad << "for (uint ucp_i = 0u; ucp_i < 6u; ++ucp_i) {\n";
        out << pad
            << "  out.clip_dist[ucp_i] = ((sys.user_clip_plane_mask & (1u << ucp_i)) != 0u)\n";
        out << pad << "      ? dot(out.position, sys.user_clip_planes[ucp_i]) : 1.0f;\n";
        out << pad << "}\n";
      }
      out << pad
          << "out.position.xy = out.position.xy * sys.ndc_xy_scale + sys.ndc_xy_offset * "
             "out.position.w;\n";
      out << pad
          << "out.position.z = out.position.z * sys.ndc_z_scale + out.position.w * "
             "sys.ndc_z_offset;\n";
    }
    out << pad << "return out;\n";
  } else if (ctx.rov_mode) {
    out << pad << "if (!out.killed) {\n";
    EmitRovEdramOmCommitInline(out, pad);
    out << pad << "  if (rov_passed_samples != 0u) {\n";
    if (ctx.ps_memexport_guard) {
      // S6-GPU-04: Commit PS memexport strictly AFTER ROV alpha/depth-bounds/stencil/Z pass,
      // and at most once per covered pixel on the lowest covered sample under [[sample_id]].
      out << pad << "    if (!memexport_killed) {\n";
      out << pad << "      if ((sample_mask_in & ((1u << sample_id) - 1u)) == 0u) {\n";
      out << pad
          << "        xenos_ps_memexport_commit_all(guest_ram, fetch_consts, memexport_ps_q, "
             "memexport_addr,\n";
      out << pad
          << "                                      memexport_addr_valid, memexport_stream_idx, "
             "memexport_data,\n";
      out << pad << "                                      memexport_written_mask);\n";
      out << pad << "      }\n";
      out << pad << "    }\n";
    }
    out << pad << "  } else if (!rov_wrote_ds_on_fail) {\n";
    out << pad << "    discard_fragment();\n";
    out << pad << "  }\n";
    out << pad << "} else {\n";
    out << pad << "  discard_fragment();\n";
    out << pad << "}\n";
    if (emit_void_return) {
      out << pad << "return;\n";
    }
  } else {
    if (ctx.emit_alpha_test) {
      out << pad << "// Tier-A fixed-function alpha test (RB_COLORCONTROL::alpha_test_enable).\n";
      out << pad << "if ((sys.d3d9_state_flags & 1u) != 0u) {\n";
      out << pad << "  uint alpha_func = (sys.d3d9_state_flags >> 1u) & 7u;\n";
      out << pad
          << std::format("  if (!xenos_compare({}, sys.alpha_test_ref, alpha_func)) {{\n",
                         ctx.has_color0 ? "out.color0.a" : "0.0f");
      if (ctx.ps_memexport_guard) {
        out << pad << "    memexport_killed = true;\n";
      }
      out << pad << "    discard_fragment();\n";
      out << pad << "  }\n";
      out << pad << "}\n";
    }
    if (ctx.ps_memexport_guard) {
      out << pad << "if (!memexport_killed) {\n";
      out << pad
          << "  xenos_ps_memexport_commit_all(guest_ram, fetch_consts, memexport_ps_q, "
             "memexport_addr,\n";
      out << pad
          << "                                memexport_addr_valid, memexport_stream_idx, "
             "memexport_data,\n";
      out << pad << "                                memexport_written_mask);\n";
      out << pad << "}\n";
    }
    out << pad << "// Per-RT RB_COLOR_INFO::color_exp_bias (after alpha test & PS memexport).\n";
    out << pad << "if (sys.rt_color_exp_bias_packed != 0u) {\n";
    for (std::uint32_t i = 0U; i < max_color_targets; ++i) {
      if ((ctx.active_color_mask & (1U << i)) != 0U) {
        out << pad << "  {\n";
        out << pad
            << std::format(
                   "    const int rt_eb = int((sys.rt_color_exp_bias_packed >> {}u) << 24u) >> "
                   "24;\n",
                   i * 8U);
        out << pad
            << std::format(
                   "    if (rt_eb != 0) {{ out.color{0}.rgb = ldexp(out.color{0}.rgb, "
                   "int3(rt_eb)); }}\n",
                   i);
        out << pad << "  }\n";
      }
    }
    out << pad << "}\n";
    for (std::uint32_t i = 0U; i < max_color_targets; ++i) {
      const EdramBlendMode mode = ctx.active_rt_blend_modes[i];
      if (mode == EdramBlendMode::kNone) {
        continue;
      }
      const bool read_dst = (ctx.prog_blend_read_mask & (1U << i)) != 0U;
      const char* src1_expr = (i == 0U && ctx.dual_source_prog) ? "dual_src1" : "float4(0.0f)";
      if (mode == EdramBlendMode::k7e3ClampQuantize) {
        if (read_dst) {
          // Preserve full-precision shader output (including src.a) entering the Xenos eDRAM
          // blender; only the existing eDRAM destination and the post-blend result are quantized
          // to 7e3 RGB + 2-bit alpha (matching Xenos hardware and Tier-B ROV).
          out << pad
              << std::format(
                     "out.color{0} = xenos_quantize_7e3(xenos_programmable_blend("
                     "out.color{0}, {1}, xenos_quantize_7e3(dst_color{0}), "
                     "sys.edram_blend_control[{0}], sys.blend_constant));\n",
                     i, src1_expr);
        } else {
          out << pad << std::format("out.color{0} = xenos_quantize_7e3(out.color{0});\n", i);
        }
      } else if (mode == EdramBlendMode::kPwlGamma) {
        if (read_dst) {
          out << pad
              << std::format(
                     "out.color{0} = xenos_pwl_encode(xenos_programmable_blend("
                     "saturate(out.color{0}), {1}, xenos_pwl_decode(dst_color{0}), "
                     "sys.edram_blend_control[{0}], sys.blend_constant));\n",
                     i, src1_expr);
        } else {
          out << pad << std::format("out.color{0} = xenos_pwl_encode(out.color{0});\n", i);
        }
      } else if (mode == EdramBlendMode::k16Expand) {
        if (read_dst) {
          out << pad
              << std::format(
                     "out.color{0} = xenos_clamp_16expand(xenos_programmable_blend("
                     "xenos_clamp_16expand(out.color{0}), {1}, "
                     "xenos_clamp_16expand(dst_color{0}), "
                     "sys.edram_blend_control[{0}], sys.blend_constant));\n",
                     i, src1_expr);
        } else {
          out << pad << std::format("out.color{0} = xenos_clamp_16expand(out.color{0});\n", i);
        }
      }
    }
    out << pad << "return out;\n";
  }
}

}  // namespace xello::gpu::ucode::detail
