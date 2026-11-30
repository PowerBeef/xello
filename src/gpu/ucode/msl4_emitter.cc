// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/ucode/msl4_emitter.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::gpu::ucode {

namespace {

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
  return xmetal::base::PopCount(static_cast<std::uint32_t>(mask & 0xFU));
}

std::string FormatMslSwizzle(const IrSwizzle& swiz) {
  if (swiz.IsIdentity()) {
    return {};
  }
  std::string out = ".";
  for (const auto ch : swiz.channels) {
    switch (ch) {
      case SwizzleChannel::kX:
        out.push_back('x');
        break;
      case SwizzleChannel::kY:
        out.push_back('y');
        break;
      case SwizzleChannel::kZ:
        out.push_back('z');
        break;
      case SwizzleChannel::kW:
        out.push_back('w');
        break;
      default:
        out.push_back('x');
        break;
    }
  }
  return out;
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

std::string FormatConstIndex(std::uint32_t base, bool is_relative, RelativeRegister rel_reg) {
  if (!is_relative) {
    return std::format("float_consts[{}]", base & 0xFFU);
  }
  const char* reg_name = (rel_reg == RelativeRegister::kLoopAL) ? "aL" : "a0";
  return std::format("float_consts[clamp(int({}) + {}, 0, 255)]", base, reg_name);
}

std::string EmitVectorOperand(const IrOperand& op, std::uint32_t max_gprs) {
  std::string expr;
  switch (op.kind) {
    case IrOperandKind::kGpr:
      expr = FormatGprIndex(op.index, op.is_relative, op.rel_reg, max_gprs) +
             FormatMslSwizzle(op.swizzle);
      break;
    case IrOperandKind::kFloatConst:
      expr = FormatConstIndex(op.index, op.is_relative, op.rel_reg) + FormatMslSwizzle(op.swizzle);
      break;
    case IrOperandKind::kPrevVector:
      expr = "pv" + FormatMslSwizzle(op.swizzle);
      break;
    case IrOperandKind::kPrevScalar:
      expr = "float4(ps)";
      break;
    case IrOperandKind::kImmediate:
      return std::format("float4({}, {}, {}, {})", FormatFloat(op.imm[0]), FormatFloat(op.imm[1]),
                         FormatFloat(op.imm[2]), FormatFloat(op.imm[3]));
  }
  if (op.abs) {
    expr = std::format("fabs({})", expr);
  }
  if (op.negate) {
    expr = std::format("(-{})", expr);
  }
  return expr;
}

std::string EmitScalarOperand(const IrOperand& op, std::uint32_t max_gprs) {
  std::string expr;
  switch (op.kind) {
    case IrOperandKind::kGpr:
      expr = std::format("{}.{}", FormatGprIndex(op.index, op.is_relative, op.rel_reg, max_gprs),
                         FormatMslChannel(op.swizzle.channels[0]));
      break;
    case IrOperandKind::kFloatConst:
      expr = std::format("{}.{}", FormatConstIndex(op.index, op.is_relative, op.rel_reg),
                         FormatMslChannel(op.swizzle.channels[0]));
      break;
    case IrOperandKind::kPrevVector:
      expr = std::format("pv.{}", FormatMslChannel(op.swizzle.channels[0]));
      break;
    case IrOperandKind::kPrevScalar:
      expr = "ps";
      break;
    case IrOperandKind::kImmediate:
      return FormatFloat(op.imm[0]);
  }
  if (op.abs) {
    expr = std::format("fabs({})", expr);
  }
  if (op.negate) {
    expr = std::format("(-{})", expr);
  }
  return expr;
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

[[nodiscard]] constexpr bool IsRgbTextureBufferEligible(VertexFormat format, std::uint8_t stride,
                                                        std::int32_t offset,
                                                        std::uint32_t fetch_slot) noexcept {
  return VertexFormatIsPacked3Component(format) && ((stride % 3U) == 0U) && offset >= 0 &&
         ((offset % 3) == 0) && (vfetch_texture_buffer_base + fetch_slot) < 128U;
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
    out << "inline float4 xenos_blend_factor(uint factor, float4 src, float4 dst, float4 bc) {\n";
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

    out << "inline float4 xenos_programmable_blend(float4 src, float4 dst, uint ctrl,\n";
    out << "                                       uint blend_const_rgba8) {\n";
    out << "  if ((ctrl & 0x8000u) == 0u) { return src; }\n";
    out << "  float4 bc = float4(float(blend_const_rgba8 & 0xFFu),\n";
    out << "                     float((blend_const_rgba8 >> 8u) & 0xFFu),\n";
    out << "                     float((blend_const_rgba8 >> 16u) & 0xFFu),\n";
    out << "                     float(blend_const_rgba8 >> 24u)) * (1.0f / 255.0f);\n";
    out << "  float3 sf_rgb = xenos_blend_factor(ctrl & 0x1Fu, src, dst, bc).rgb;\n";
    out << "  float3 df_rgb = xenos_blend_factor((ctrl >> 8u) & 0x1Fu, src, dst, bc).rgb;\n";
    out << "  uint rgb_op = (ctrl >> 5u) & 7u;\n";
    out << "  float3 out_rgb = (rgb_op == 2u || rgb_op == 3u)\n";
    out << "      ? xenos_blend_op3(rgb_op, src.rgb, dst.rgb)\n";
    out << "      : xenos_blend_op3(rgb_op, xenos_mul(float4(src.rgb, 0.0f), float4(sf_rgb, "
           "0.0f)).rgb,\n";
    out << "                        xenos_mul(float4(dst.rgb, 0.0f), float4(df_rgb, 0.0f)).rgb);\n";
    out << "  float sf_a = xenos_blend_factor((ctrl >> 16u) & 0x1Fu, src, dst, bc).a;\n";
    out << "  float df_a = xenos_blend_factor((ctrl >> 24u) & 0x1Fu, src, dst, bc).a;\n";
    out << "  uint a_op = (ctrl >> 21u) & 7u;\n";
    out << "  float out_a = (a_op == 2u || a_op == 3u)\n";
    out << "      ? xenos_blend_op1(a_op, src.a, dst.a)\n";
    out << "      : xenos_blend_op1(a_op, xenos_mul(src.a, sf_a), xenos_mul(dst.a, df_a));\n";
    out << "  return float4(out_rgb, out_a);\n";
    out << "}\n\n";
  }
}

void EmitCommonPreamble(std::ostringstream& out, bool needs_vfetch_helpers, bool uses_memexport,
                        bool uses_cube, bool uses_transcendentals) {
  out << "// Auto-generated by X-Metal Direct UCODE -> SSA IR -> MSL 4.1 Compiler\n";
  out << "// Target: Metal Shading Language 4.1 (MTLLanguageVersion4_1, MTLMathModeSafe)\n\n";
  out << "#include <metal_stdlib>\n";
  out << "using namespace metal;\n\n";

  // Canonical [[buffer(0)]] XMetalSystemConstants.
  out << "struct XMetalSystemConstants {\n";
  out << "  float4 viewport_scale;\n";
  out << "  float4 viewport_offset;\n";
  out << "  float ndc_z_scale;\n";
  out << "  float ndc_z_offset;\n";
  out << "  int vfetch_base_vertex;\n";
  out << "  float alpha_test_ref;\n";
  out << "  float2 pixel_pos_offset;\n";
  out << "  uint edram_format_flags;\n";
  out << "  uint padding_0;\n";
  out << "  uint bool_constants[8];\n";
  out << "  uint loop_constants[32];\n";
  out << "};\n\n";

  // Canonical [[buffer(2)]] XMetalFetchConstants.
  out << "struct XMetalFetchConstants {\n";
  out << "  uint2 vertex_fetch[96];\n";
  out << "  uint4 texture_fetch[32];\n";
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

  out << "inline bool xenos_bool_const(constant XMetalSystemConstants& sys, uint idx) {\n";
  out << "  return ((sys.bool_constants[(idx >> 5u) & 7u] >> (idx & 31u)) & 1u) != 0u;\n";
  out << "}\n\n";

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

  if (uses_cube) {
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
    out << "// Pull-model vfetch helpers reading directly from zero-copy UMA guest_ram.\n";
    out << "inline uint xenos_load_u32(device const uint* guest_ram, uint word_idx, uint endian) "
           "{\n";
    out << "  return xenos_swap_u32(guest_ram[word_idx & 0x07FFFFFFu], endian);\n";
    out << "}\n\n";

    out << "inline float xenos_norm_s(int v, float scale) {\n";
    out << "  return max(float(v) * scale, -1.0f);\n";
    out << "}\n\n";

    out << "inline float4 xenos_vfetch_32_float(device const uint* ram, uint w, uint e) {\n";
    out << "  return float4(as_type<float>(xenos_load_u32(ram, w, e)), 0.0f, 0.0f, 1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_32_32_float(device const uint* ram, uint w, uint e) {\n";
    out << "  return float4(as_type<float>(xenos_load_u32(ram, w, e)),\n";
    out << "                as_type<float>(xenos_load_u32(ram, w + 1u, e)), 0.0f, 1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_32_32_32_float(device const uint* ram, uint w, uint e) {\n";
    out << "  return float4(as_type<float>(xenos_load_u32(ram, w, e)),\n";
    out << "                as_type<float>(xenos_load_u32(ram, w + 1u, e)),\n";
    out << "                as_type<float>(xenos_load_u32(ram, w + 2u, e)), 1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_32_32_32_32_float(device const uint* ram, uint w, uint e) "
           "{\n";
    out << "  return float4(as_type<float>(xenos_load_u32(ram, w, e)),\n";
    out << "                as_type<float>(xenos_load_u32(ram, w + 1u, e)),\n";
    out << "                as_type<float>(xenos_load_u32(ram, w + 2u, e)),\n";
    out << "                as_type<float>(xenos_load_u32(ram, w + 3u, e)));\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_16_16_float(device const uint* ram, uint w, uint e) {\n";
    out << "  half2 h = as_type<half2>(xenos_load_u32(ram, w, e));\n";
    out << "  return float4(float(h.x), float(h.y), 0.0f, 1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_16_16_16_16_float(device const uint* ram, uint w, uint e) "
           "{\n";
    out << "  half2 lo = as_type<half2>(xenos_load_u32(ram, w, e));\n";
    out << "  half2 hi = as_type<half2>(xenos_load_u32(ram, w + 1u, e));\n";
    out << "  return float4(float(lo.x), float(lo.y), float(hi.x), float(hi.y));\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_8_8_8_8(device const uint* ram, uint w, uint e,\n";
    out << "                                   bool is_signed, bool is_norm) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int4 s = int4(int(raw << 24u) >> 24, int(raw << 16u) >> 24,\n";
    out << "                  int(raw << 8u) >> 24, int(raw) >> 24);\n";
    out << "    return is_norm ? max(float4(s) / 127.0f, float4(-1.0f)) : float4(s);\n";
    out << "  }\n";
    out << "  uint4 u = uint4(raw & 0xFFu, (raw >> 8u) & 0xFFu, (raw >> 16u) & 0xFFu, raw >> "
           "24u);\n";
    out << "  return is_norm ? (float4(u) / 255.0f) : float4(u);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_d3dcolor(device const uint* ram, uint w, uint e) {\n";
    out << "  float4 rgba = xenos_vfetch_8_8_8_8(ram, w, e, false, true);\n";
    out << "  return rgba.zyxw;\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_2_10_10_10(device const uint* ram, uint w, uint e,\n";
    out << "                                      bool is_signed, bool is_norm) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int x = int(raw << 22u) >> 22;\n";
    out << "    int y = int(raw << 12u) >> 22;\n";
    out << "    int z = int(raw << 2u) >> 22;\n";
    out << "    int a = int(raw) >> 30;\n";
    out << "    return is_norm ? float4(xenos_norm_s(x, 1.0f / 511.0f),\n";
    out << "                            xenos_norm_s(y, 1.0f / 511.0f),\n";
    out << "                            xenos_norm_s(z, 1.0f / 511.0f),\n";
    out << "                            xenos_norm_s(a, 1.0f))\n";
    out << "                   : float4(float(x), float(y), float(z), float(a));\n";
    out << "  }\n";
    out << "  float4 u = float4(float(raw & 0x3FFu), float((raw >> 10u) & 0x3FFu),\n";
    out << "                    float((raw >> 20u) & 0x3FFu), float(raw >> 30u));\n";
    out << "  return is_norm ? (u / float4(1023.0f, 1023.0f, 1023.0f, 3.0f)) : u;\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_16_16(device const uint* ram, uint w, uint e,\n";
    out << "                                 bool is_signed, bool is_norm) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int x = int(raw << 16u) >> 16;\n";
    out << "    int y = int(raw) >> 16;\n";
    out << "    return is_norm ? float4(xenos_norm_s(x, 1.0f / 32767.0f),\n";
    out << "                            xenos_norm_s(y, 1.0f / 32767.0f), 0.0f, 1.0f)\n";
    out << "                   : float4(float(x), float(y), 0.0f, 1.0f);\n";
    out << "  }\n";
    out << "  float2 u = float2(float(raw & 0xFFFFu), float(raw >> 16u));\n";
    out << "  return is_norm ? float4(u / 65535.0f, 0.0f, 1.0f) : float4(u, 0.0f, 1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_16_16_16_16(device const uint* ram, uint w, uint e,\n";
    out << "                                       bool is_signed, bool is_norm) {\n";
    out << "  uint lo = xenos_load_u32(ram, w, e);\n";
    out << "  uint hi = xenos_load_u32(ram, w + 1u, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int4 s = int4(int(lo << 16u) >> 16, int(lo) >> 16,\n";
    out << "                  int(hi << 16u) >> 16, int(hi) >> 16);\n";
    out << "    return is_norm ? max(float4(s) / 32767.0f, float4(-1.0f)) : float4(s);\n";
    out << "  }\n";
    out << "  uint4 u = uint4(lo & 0xFFFFu, lo >> 16u, hi & 0xFFFFu, hi >> 16u);\n";
    out << "  return is_norm ? (float4(u) / 65535.0f) : float4(u);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_10_11_11(device const uint* ram, uint w, uint e,\n";
    out << "                                    bool is_signed, bool is_norm) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int x = int(raw << 21u) >> 21;\n";
    out << "    int y = int(raw << 10u) >> 21;\n";
    out << "    int z = int(raw) >> 22;\n";
    out << "    return is_norm ? float4(xenos_norm_s(x, 1.0f / 1023.0f),\n";
    out << "                            xenos_norm_s(y, 1.0f / 1023.0f),\n";
    out << "                            xenos_norm_s(z, 1.0f / 511.0f), 1.0f)\n";
    out << "                   : float4(float(x), float(y), float(z), 1.0f);\n";
    out << "  }\n";
    out << "  float3 u = float3(float(raw & 0x7FFu), float((raw >> 11u) & 0x7FFu), float(raw >> "
           "22u));\n";
    out << "  return is_norm ? float4(u / float3(2047.0f, 2047.0f, 1023.0f), 1.0f) : float4(u, "
           "1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_11_11_10(device const uint* ram, uint w, uint e,\n";
    out << "                                    bool is_signed, bool is_norm) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int x = int(raw << 22u) >> 22;\n";
    out << "    int y = int(raw << 11u) >> 21;\n";
    out << "    int z = int(raw) >> 21;\n";
    out << "    return is_norm ? float4(xenos_norm_s(x, 1.0f / 511.0f),\n";
    out << "                            xenos_norm_s(y, 1.0f / 1023.0f),\n";
    out << "                            xenos_norm_s(z, 1.0f / 1023.0f), 1.0f)\n";
    out << "                   : float4(float(x), float(y), float(z), 1.0f);\n";
    out << "  }\n";
    out << "  float3 u = float3(float(raw & 0x3FFu), float((raw >> 10u) & 0x7FFu), float(raw >> "
           "21u));\n";
    out << "  return is_norm ? float4(u / float3(1023.0f, 2047.0f, 2047.0f), 1.0f) : float4(u, "
           "1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_32_int(device const uint* ram, uint w, uint e,\n";
    out << "                                  uint comps, bool is_signed, bool is_norm) {\n";
    out << "  float4 res = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
    out << "  for (uint i = 0u; i < comps; ++i) {\n";
    out << "    uint raw = xenos_load_u32(ram, w + i, e);\n";
    out << "    if (is_signed) {\n";
    out << "      int sv = int(raw);\n";
    out << "      res[i] = is_norm ? max(float(sv) / 2147483647.0f, -1.0f) : float(sv);\n";
    out << "    } else {\n";
    out << "      res[i] = is_norm ? (float(raw) / 4294967295.0f) : float(raw);\n";
    out << "    }\n";
    out << "  }\n";
    out << "  return res;\n";
    out << "}\n\n";
  }
}

struct EmitterContext {
  const ShaderModule& module;
  const EmitOptions& options;
  std::uint32_t gpr_array_size = 16U;
  bool uses_tex_state = false;
  std::array<TextureDimension, max_texture_bindings> declared_texture_dims{};
  std::array<bool, max_texture_bindings> has_declared_texture{};
  std::set<std::uint32_t> used_rgb_vfetch_slots;
  std::set<std::uint32_t> used_samplers;
  std::vector<std::string> warnings;
};

std::string FormatSubroutineParams(const EmitterContext& ctx) {
  const auto& meta = ctx.module.metadata;
  const char* out_type =
      (ctx.module.shader_type == ShaderType::kVertex) ? "StageInOut" : "PixelOut";
  std::string params = std::format(
      "thread float4* r, thread float4& pv, thread float& ps,\n"
      "    thread int& a0, thread int& aL, thread bool& p0,\n"
      "    thread {}& out,\n"
      "    constant XMetalSystemConstants& sys,\n"
      "    constant float4* float_consts,\n"
      "    constant XMetalFetchConstants& fetch_consts,\n"
      "    device {}uint* guest_ram",
      out_type, meta.uses_memexport ? "" : "const ");

  if (ctx.uses_tex_state || !meta.texture_bindings.empty()) {
    params +=
        ",\n    thread float& tex_reg_lod, thread float3& tex_grad_h, thread float3& "
        "tex_grad_v";
  }
  if (meta.uses_memexport) {
    params += ",\n    thread uint4& memexport_addr";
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
  if (ctx.uses_tex_state || !meta.texture_bindings.empty()) {
    args += ", tex_reg_lod, tex_grad_h, tex_grad_v";
  }
  if (meta.uses_memexport) {
    args += ", memexport_addr";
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

void CheckModuleFeatures(const ShaderBlock& block, bool& uses_cube, bool& uses_transcendentals,
                         bool& uses_tex_state) {
  for (const auto& stmt : block.stmts) {
    if (stmt.kind == ShaderStmtKind::kAlu) {
      if (stmt.alu.has_vector && stmt.alu.vector_opc == AluVectorOpcode::kCube) {
        uses_cube = true;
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
    } else if (stmt.kind == ShaderStmtKind::kIf) {
      CheckModuleFeatures(stmt.if_stmt.then_stmts, uses_cube, uses_transcendentals, uses_tex_state);
      CheckModuleFeatures(stmt.if_stmt.else_stmts, uses_cube, uses_transcendentals, uses_tex_state);
    } else if (stmt.kind == ShaderStmtKind::kLoop) {
      CheckModuleFeatures(stmt.loop_stmt.body, uses_cube, uses_transcendentals, uses_tex_state);
    }
  }
}

void EmitVectorAluExpr(const IrAluStmt& alu, const EmitterContext& ctx, std::ostringstream& out,
                       std::uint32_t indent, bool declare_var) {
  const std::string pad = Indent(indent);
  const std::string var = std::format("v_{}", alu.vector_ssa_id);
  const std::string a = (alu.vector_operand_count >= 1U)
                            ? EmitVectorOperand(alu.vector_operands[0], ctx.gpr_array_size)
                            : "float4(0.0f)";
  const std::string b = (alu.vector_operand_count >= 2U)
                            ? EmitVectorOperand(alu.vector_operands[1], ctx.gpr_array_size)
                            : "float4(0.0f)";
  const std::string c = (alu.vector_operand_count >= 3U)
                            ? EmitVectorOperand(alu.vector_operands[2], ctx.gpr_array_size)
                            : "float4(0.0f)";

  std::string rhs;
  switch (alu.vector_opc) {
    case AluVectorOpcode::kAdd:
      rhs = std::format("({} + {})", a, b);
      break;
    case AluVectorOpcode::kMul:
      rhs = std::format("xenos_mul({}, {})", a, b);
      break;
    case AluVectorOpcode::kMax:
      rhs = (alu.vector_operands[0] == alu.vector_operands[1])
                ? a
                : std::format("xenos_max({}, {})", a, b);
      break;
    case AluVectorOpcode::kMin:
      rhs = (alu.vector_operands[0] == alu.vector_operands[1])
                ? a
                : std::format("xenos_min({}, {})", a, b);
      break;
    case AluVectorOpcode::kSeq:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} == {})", a, b);
      break;
    case AluVectorOpcode::kSgt:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} > {})", a, b);
      break;
    case AluVectorOpcode::kSge:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} >= {})", a, b);
      break;
    case AluVectorOpcode::kSne:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} != {})", a, b);
      break;
    case AluVectorOpcode::kFrac:
      rhs = std::format("fract({})", a);
      break;
    case AluVectorOpcode::kTrunc:
      rhs = std::format("trunc({})", a);
      break;
    case AluVectorOpcode::kFloor:
      rhs = std::format("floor({})", a);
      break;
    case AluVectorOpcode::kMulAdd:
      rhs = std::format("(xenos_mul({}, {}) + {})", a, b, c);
      break;
    case AluVectorOpcode::kCndEq:
      rhs = std::format("select({}, {}, {} == 0.0f)", c, b, a);
      break;
    case AluVectorOpcode::kCndGe:
      rhs = std::format("select({}, {}, {} >= 0.0f)", c, b, a);
      break;
    case AluVectorOpcode::kCndGt:
      rhs = std::format("select({}, {}, {} > 0.0f)", c, b, a);
      break;
    case AluVectorOpcode::kDot4: {
      out << pad << std::format("float4 {}_p = xenos_mul({}, {});\n", var, a, b);
      rhs = std::format("float4({0}_p.x + {0}_p.y + {0}_p.z + {0}_p.w)", var);
      break;
    }
    case AluVectorOpcode::kDot3: {
      out << pad << std::format("float4 {}_p = xenos_mul({}, {});\n", var, a, b);
      rhs = std::format("float4({0}_p.x + {0}_p.y + {0}_p.z)", var);
      break;
    }
    case AluVectorOpcode::kDot2Add: {
      out << pad << std::format("float4 {}_p = xenos_mul({}, {});\n", var, a, b);
      rhs = std::format("float4({0}_p.x + {0}_p.y + ({1}).x)", var, c);
      break;
    }
    case AluVectorOpcode::kCube:
      rhs = std::format("xenos_cube({}, {})", a, b);
      break;
    case AluVectorOpcode::kMax4: {
      out << pad << std::format("float4 {}_m = {};\n", var, a);
      rhs = std::format(
          "float4(xenos_max(xenos_max({0}_m.x, {0}_m.y), xenos_max({0}_m.z, {0}_m.w)))", var);
      break;
    }
    case AluVectorOpcode::kPredSetEqPush:
    case AluVectorOpcode::kPredSetNePush:
    case AluVectorOpcode::kPredSetGtPush:
    case AluVectorOpcode::kPredSetGePush: {
      const char* cmp =
          (alu.vector_opc == AluVectorOpcode::kPredSetEqPush)
              ? "=="
              : ((alu.vector_opc == AluVectorOpcode::kPredSetNePush)
                     ? "!="
                     : ((alu.vector_opc == AluVectorOpcode::kPredSetGtPush) ? ">" : ">="));
      out << pad << std::format("float4 {}_a = {};\n", var, a);
      out << pad << std::format("float4 {}_b = {};\n", var, b);
      out << pad << std::format("p0 = ({0}_a.w == 0.0f) && ({0}_b.w {1} 0.0f);\n", var, cmp);
      rhs = std::format(
          "float4((({0}_a.x == 0.0f) && ({0}_b.x {1} 0.0f)) ? 0.0f : ({0}_a.x + 1.0f))", var, cmp);
      break;
    }
    case AluVectorOpcode::kKillEq:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} == {})", a, b);
      break;
    case AluVectorOpcode::kKillGt:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} > {})", a, b);
      break;
    case AluVectorOpcode::kKillGe:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} >= {})", a, b);
      break;
    case AluVectorOpcode::kKillNe:
      rhs = std::format("select(float4(0.0f), float4(1.0f), {} != {})", a, b);
      break;
    case AluVectorOpcode::kDst: {
      out << pad << std::format("float4 {}_a = {};\n", var, a);
      out << pad << std::format("float4 {}_b = {};\n", var, b);
      rhs = std::format("float4(1.0f, xenos_mul({0}_a.y, {0}_b.y), {0}_a.z, {0}_b.w)", var);
      break;
    }
    case AluVectorOpcode::kMovA: {
      out << pad << std::format("float4 {}_a = {};\n", var, a);
      out << pad << std::format("a0 = clamp(int(floor({}_a.w + 0.5f)), -256, 255);\n", var);
      rhs = std::format("xenos_max({}_a, {})", var, b);
      break;
    }
  }

  if (alu.vector_clamp) {
    rhs = std::format("saturate({})", rhs);
  }
  out << pad << std::format("{}{} = {};\n", declare_var ? "float4 " : "", var, rhs);
}

void EmitScalarAluExpr(const IrAluStmt& alu, const EmitterContext& ctx, std::ostringstream& out,
                       std::uint32_t indent, bool declare_var) {
  const std::string pad = Indent(indent);
  const std::string var = std::format("s_{}", alu.scalar_ssa_id);
  const std::string a = (alu.scalar_operand_count >= 1U)
                            ? EmitScalarOperand(alu.scalar_operands[0], ctx.gpr_array_size)
                            : "0.0f";
  const std::string b = (alu.scalar_operand_count >= 2U)
                            ? EmitScalarOperand(alu.scalar_operands[1], ctx.gpr_array_size)
                            : "0.0f";

  std::string rhs;
  switch (alu.scalar_opc) {
    case AluScalarOpcode::kAdds:
    case AluScalarOpcode::kAddPrev:
    case AluScalarOpcode::kAddConst0:
    case AluScalarOpcode::kAddConst1:
      rhs = std::format("({} + {})", a, b);
      break;
    case AluScalarOpcode::kMuls:
    case AluScalarOpcode::kMulPrev:
    case AluScalarOpcode::kMulConst0:
    case AluScalarOpcode::kMulConst1:
      rhs = std::format("xenos_mul({}, {})", a, b);
      break;
    case AluScalarOpcode::kMulPrev2:
      rhs = std::format(
          "((ps == -FLT_MAX || !isfinite(ps) || ps <= 0.0f) ? -FLT_MAX : xenos_mul({}, ps))", a);
      break;
    case AluScalarOpcode::kMaxs:
      rhs = std::format("xenos_max({}, {})", a, b);
      break;
    case AluScalarOpcode::kMins:
      rhs = std::format("xenos_min({}, {})", a, b);
      break;
    case AluScalarOpcode::kSeqs:
      rhs = std::format("(({} == 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kSgts:
      rhs = std::format("(({} > 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kSges:
      rhs = std::format("(({} >= 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kSnes:
      rhs = std::format("(({} != 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kFracs:
      rhs = std::format("fract({})", a);
      break;
    case AluScalarOpcode::kTruncs:
      rhs = std::format("trunc({})", a);
      break;
    case AluScalarOpcode::kFloors:
      rhs = std::format("floor({})", a);
      break;
    case AluScalarOpcode::kExpIeee:
      rhs = std::format("xenos_exp2({})", a);
      break;
    case AluScalarOpcode::kLogClamp:
      rhs = std::format("xenos_log2c({})", a);
      break;
    case AluScalarOpcode::kLogIeee:
      rhs = std::format("xenos_log2({})", a);
      break;
    case AluScalarOpcode::kRecipClamp:
      rhs = std::format("xenos_rcpc({})", a);
      break;
    case AluScalarOpcode::kRecipFf:
      rhs = std::format("xenos_rcpf({})", a);
      break;
    case AluScalarOpcode::kRecipIeee:
      rhs = std::format("xenos_rcp({})", a);
      break;
    case AluScalarOpcode::kRecipSqClamp:
      rhs = std::format("xenos_rsqc({})", a);
      break;
    case AluScalarOpcode::kRecipSqFf:
      rhs = std::format("xenos_rsqf({})", a);
      break;
    case AluScalarOpcode::kRecipSqIeee:
      rhs = std::format("xenos_rsq({})", a);
      break;
    case AluScalarOpcode::kMovAs:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("a0 = clamp(int(floor({}_a + 0.5f)), -256, 255);\n", var);
      rhs = std::format("xenos_max({}_a, {})", var, b);
      break;
    case AluScalarOpcode::kMovAFloor:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("a0 = clamp(int(floor({}_a)), -256, 255);\n", var);
      rhs = std::format("xenos_max({}_a, {})", var, b);
      break;
    case AluScalarOpcode::kSubs:
    case AluScalarOpcode::kSubPrev:
    case AluScalarOpcode::kSubConst0:
    case AluScalarOpcode::kSubConst1:
      rhs = std::format("({} - {})", a, b);
      break;
    case AluScalarOpcode::kPredSetEq:
    case AluScalarOpcode::kPredSetNe:
    case AluScalarOpcode::kPredSetGt:
    case AluScalarOpcode::kPredSetGe: {
      const char* cmp =
          (alu.scalar_opc == AluScalarOpcode::kPredSetEq)
              ? "=="
              : ((alu.scalar_opc == AluScalarOpcode::kPredSetNe)
                     ? "!="
                     : ((alu.scalar_opc == AluScalarOpcode::kPredSetGt) ? ">" : ">="));
      out << pad << std::format("p0 = ({} {} 0.0f);\n", a, cmp);
      rhs = "p0 ? 0.0f : 1.0f";
      break;
    }
    case AluScalarOpcode::kPredSetInv:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("p0 = ({}_a == 1.0f);\n", var);
      rhs = std::format("p0 ? 0.0f : (({0}_a == 0.0f) ? 1.0f : {0}_a)", var);
      break;
    case AluScalarOpcode::kPredSetPop:
      out << pad << std::format("float {}_a = {} - 1.0f;\n", var, a);
      out << pad << std::format("p0 = ({}_a <= 0.0f);\n", var);
      rhs = std::format("p0 ? 0.0f : {}_a", var);
      break;
    case AluScalarOpcode::kPredSetClr:
      out << pad << "p0 = false;\n";
      rhs = "FLT_MAX";
      break;
    case AluScalarOpcode::kPredSetRestore:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("p0 = ({}_a == 0.0f);\n", var);
      rhs = std::format("{}_a", var);
      break;
    case AluScalarOpcode::kKillEq:
      rhs = std::format("(({} == 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kKillGt:
      rhs = std::format("(({} > 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kKillGe:
      rhs = std::format("(({} >= 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kKillNe:
      rhs = std::format("(({} != 0.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kKillOne:
      rhs = std::format("(({} == 1.0f) ? 1.0f : 0.0f)", a);
      break;
    case AluScalarOpcode::kSqrtIeee:
      rhs = std::format("sqrt({})", a);
      break;
    case AluScalarOpcode::kSin:
      rhs = std::format("sin({})", a);
      break;
    case AluScalarOpcode::kCos:
      rhs = std::format("cos({})", a);
      break;
    case AluScalarOpcode::kRetainPrev:
      rhs = "ps";
      break;
    case AluScalarOpcode::kReserved41:
      rhs = "0.0f";
      break;
  }

  if (alu.scalar_clamp) {
    rhs = std::format("saturate({})", rhs);
  }
  out << pad << std::format("{}{} = {};\n", declare_var ? "float " : "", var, rhs);
}

void EmitMaskedAssignVector(const std::string& lhs, const std::string& rhs_vec, std::uint8_t mask,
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

void EmitMaskedAssignScalar(const std::string& lhs, const std::string& rhs_scalar,
                            std::uint8_t mask, std::ostringstream& out, std::uint32_t indent) {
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

void EmitFetchSwizzleAssign(const std::string& dst_reg_expr, const std::string& fetched_var,
                            const IrSwizzle& swiz, std::uint8_t write_mask, std::ostringstream& out,
                            std::uint32_t indent) {
  static constexpr std::array<char, 4U> k_dst_lane = {'x', 'y', 'z', 'w'};
  const std::string pad = Indent(indent);
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((write_mask & (1U << i)) == 0U) {
      continue;
    }
    const auto ch = swiz.channels[i];
    if (ch == SwizzleChannel::kKeep || ch == SwizzleChannel::kUnused) {
      continue;
    }
    std::string val;
    switch (ch) {
      case SwizzleChannel::kX:
        val = fetched_var + ".x";
        break;
      case SwizzleChannel::kY:
        val = fetched_var + ".y";
        break;
      case SwizzleChannel::kZ:
        val = fetched_var + ".z";
        break;
      case SwizzleChannel::kW:
        val = fetched_var + ".w";
        break;
      case SwizzleChannel::kZero:
        val = "0.0f";
        break;
      case SwizzleChannel::kOne:
        val = "1.0f";
        break;
      default:
        continue;
    }
    out << pad << std::format("{}.{} = {};\n", dst_reg_expr, k_dst_lane[i], val);
  }
}

void EmitVFetchStmt(const IrVFetchStmt& vf, EmitterContext& ctx, std::ostringstream& out,
                    std::uint32_t indent) {
  const std::string pad = Indent(indent);
  if (ctx.options.emit_debug_comments) {
    out << pad
        << std::format("// [slot {:03}] {} vf{} fmt={} stride={} offset={}\n", vf.slot_index,
                       vf.is_mini_fetch ? "vfetch_mini" : "vfetch_full", vf.fetch_slot,
                       VertexFormatName(vf.format), vf.stride, vf.offset);
  }

  std::uint32_t inner = indent;
  if (vf.pred_select) {
    out << pad << std::format("if ({}p0) {{\n", vf.pred_condition ? "" : "!");
    ++inner;
  }
  const std::string ip = Indent(inner);
  const std::string var = std::format("vf_{}", vf.ssa_id);
  const std::string src_expr = std::format(
      "{}.{}",
      FormatGprIndex(vf.src_reg, vf.src_reg_am, RelativeRegister::kAddressA0, ctx.gpr_array_size),
      FormatMslChannel(vf.src_channel));

  if (ctx.options.use_rgb_texture_buffers_vfetch &&
      IsRgbTextureBufferEligible(vf.format, vf.stride, vf.offset, vf.fetch_slot)) {
    const std::uint32_t stride_elems = static_cast<std::uint32_t>(vf.stride) / 3U;
    const std::int32_t offset_elems = vf.offset / 3;
    out << ip
        << std::format("int {0}_vidx = int({1}) + sys.vfetch_base_vertex;\n", var,
                       vf.is_index_rounded ? std::format("round({})", src_expr) : src_expr);
    if (stride_elems == 1U && offset_elems == 0) {
      out << ip << std::format("uint {0}_elem = uint(max(0, {0}_vidx));\n", var);
    } else {
      out << ip
          << std::format("uint {0}_elem = uint(max(0, {0}_vidx * {1} + ({2})));\n", var,
                         static_cast<std::int32_t>(stride_elems), offset_elems);
    }
    out << ip
        << std::format("float4 {0} = float4(vfetch_rgb_{1}.read({0}_elem).xyz, 1.0f);\n", var,
                       vf.fetch_slot);
  } else {
    out << ip
        << std::format("uint2 {0}_fc = fetch_consts.vertex_fetch[{1}u];\n", var,
                       vf.fetch_slot % max_vertex_fetch_slots);
    out << ip
        << std::format("int {0}_vidx = int({1}) + sys.vfetch_base_vertex;\n", var,
                       vf.is_index_rounded ? std::format("round({})", src_expr) : src_expr);
    out << ip
        << std::format("uint {0}_word = ({0}_fc.x >> 2u) + uint(max(0, {0}_vidx * {1} + ({2})));\n",
                       var, static_cast<std::int32_t>(vf.stride), vf.offset);
    out << ip << std::format("uint {0}_end = {0}_fc.y >> 30u;\n", var);

    const char* s_flag = vf.is_signed ? "true" : "false";
    const char* n_flag = vf.is_normalized ? "true" : "false";
    std::string call;
    switch (vf.format) {
      case VertexFormat::k32_32_32_32Float:
        call = std::format("xenos_vfetch_32_32_32_32_float(guest_ram, {0}_word, {0}_end)", var);
        break;
      case VertexFormat::k32_32_32Float:
        call = std::format("xenos_vfetch_32_32_32_float(guest_ram, {0}_word, {0}_end)", var);
        break;
      case VertexFormat::k32_32Float:
        call = std::format("xenos_vfetch_32_32_float(guest_ram, {0}_word, {0}_end)", var);
        break;
      case VertexFormat::k32Float:
        call = std::format("xenos_vfetch_32_float(guest_ram, {0}_word, {0}_end)", var);
        break;
      case VertexFormat::k16_16_16_16Float:
        call = std::format("xenos_vfetch_16_16_16_16_float(guest_ram, {0}_word, {0}_end)", var);
        break;
      case VertexFormat::k16_16Float:
        call = std::format("xenos_vfetch_16_16_float(guest_ram, {0}_word, {0}_end)", var);
        break;
      case VertexFormat::k8_8_8_8:
        call = std::format("xenos_vfetch_8_8_8_8(guest_ram, {0}_word, {0}_end, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k2_10_10_10:
        call = std::format("xenos_vfetch_2_10_10_10(guest_ram, {0}_word, {0}_end, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k16_16:
        call = std::format("xenos_vfetch_16_16(guest_ram, {0}_word, {0}_end, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k16_16_16_16:
        call = std::format("xenos_vfetch_16_16_16_16(guest_ram, {0}_word, {0}_end, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k10_11_11:
        call = std::format("xenos_vfetch_10_11_11(guest_ram, {0}_word, {0}_end, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k11_11_10:
        call = std::format("xenos_vfetch_11_11_10(guest_ram, {0}_word, {0}_end, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k32:
        call = std::format("xenos_vfetch_32_int(guest_ram, {0}_word, {0}_end, 1u, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k32_32:
        call = std::format("xenos_vfetch_32_int(guest_ram, {0}_word, {0}_end, 2u, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k32_32_32_32:
        call = std::format("xenos_vfetch_32_int(guest_ram, {0}_word, {0}_end, 4u, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k8:
      case VertexFormat::k8_8:
        call = std::format("xenos_vfetch_8_8_8_8(guest_ram, {0}_word, {0}_end, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k16:
        call = std::format("xenos_vfetch_16_16(guest_ram, {0}_word, {0}_end, {1}, {2})", var,
                           s_flag, n_flag);
        break;
      case VertexFormat::k16Float:
        call = std::format("xenos_vfetch_16_16_float(guest_ram, {0}_word, {0}_end)", var);
        break;
      default:
        call = std::format("xenos_vfetch_32_32_32_32_float(guest_ram, {0}_word, {0}_end)", var);
        break;
    }
    out << ip << std::format("float4 {} = {};\n", var, call);
  }

  if (vf.exp_adjust != 0) {
    out << ip
        << std::format("{0} = ldexp({0}, int4({1}));\n", var,
                       static_cast<std::int32_t>(vf.exp_adjust));
  }

  const std::string dst_expr =
      FormatGprIndex(vf.dst_reg, vf.dst_reg_am, RelativeRegister::kAddressA0, ctx.gpr_array_size);
  EmitFetchSwizzleAssign(dst_expr, var, vf.dst_swizzle, vf.dst_write_mask, out, inner);

  if (vf.pred_select) {
    out << pad << "}\n";
  }
}

void EmitTFetchStmt(const IrTFetchStmt& tf, EmitterContext& ctx, std::ostringstream& out,
                    std::uint32_t indent) {
  const std::string pad = Indent(indent);
  if (ctx.options.emit_debug_comments) {
    out << pad
        << std::format("// [slot {:03}] {}{} tf{}\n", tf.slot_index, FetchOpcodeName(tf.opcode),
                       TextureDimensionName(tf.dimension), tf.fetch_slot);
  }

  std::uint32_t inner = indent;
  if (tf.pred_select) {
    out << pad << std::format("if ({}p0) {{\n", tf.pred_condition ? "" : "!");
    ++inner;
  }
  const std::string ip = Indent(inner);
  const std::string var = std::format("tf_{}", tf.ssa_id);
  const std::string src_gpr =
      FormatGprIndex(tf.src_reg, tf.src_reg_am, RelativeRegister::kAddressA0, ctx.gpr_array_size);

  if (tf.opcode == FetchOpcode::kSetTextureLod) {
    out << ip
        << std::format("tex_reg_lod = {}.{};\n", src_gpr, FormatMslChannel(tf.src_swizzle[0]));
    if (tf.pred_select) {
      out << pad << "}\n";
    }
    return;
  }
  if (tf.opcode == FetchOpcode::kSetTextureGradientsH) {
    out << ip
        << std::format("tex_grad_h = float3({0}.{1}, {0}.{2}, {0}.{3});\n", src_gpr,
                       FormatMslChannel(tf.src_swizzle[0]), FormatMslChannel(tf.src_swizzle[1]),
                       FormatMslChannel(tf.src_swizzle[2]));
    if (tf.pred_select) {
      out << pad << "}\n";
    }
    return;
  }
  if (tf.opcode == FetchOpcode::kSetTextureGradientsV) {
    out << ip
        << std::format("tex_grad_v = float3({0}.{1}, {0}.{2}, {0}.{3});\n", src_gpr,
                       FormatMslChannel(tf.src_swizzle[0]), FormatMslChannel(tf.src_swizzle[1]),
                       FormatMslChannel(tf.src_swizzle[2]));
    if (tf.pred_select) {
      out << pad << "}\n";
    }
    return;
  }

  const std::string tex = std::format("tex_{}", tf.fetch_slot);
  const std::string smp = std::format("smp_{}", tf.fetch_slot & (max_sampler_bindings - 1U));
  const bool is_pixel = (ctx.module.shader_type == ShaderType::kPixel);
  const TextureDimension eff_dim =
      (tf.fetch_slot < max_texture_bindings && ctx.has_declared_texture[tf.fetch_slot])
          ? ctx.declared_texture_dims[tf.fetch_slot]
          : tf.dimension;

  const std::string cx = std::format("{}.{}", src_gpr, FormatMslChannel(tf.src_swizzle[0]));
  const std::string cy = std::format("{}.{}", src_gpr, FormatMslChannel(tf.src_swizzle[1]));
  const std::string cz = std::format("{}.{}", src_gpr, FormatMslChannel(tf.src_swizzle[2]));

  std::string coord_expr;
  switch (eff_dim) {
    case TextureDimension::k1D:
      coord_expr = cx;
      if (tf.unnormalized_coords) {
        coord_expr = std::format("({}) / max(float({}.get_width()), 1.0f)", coord_expr, tex);
      }
      break;
    case TextureDimension::k2D:
      coord_expr = std::format("float2({}, {})", cx, cy);
      if (tf.unnormalized_coords) {
        coord_expr = std::format(
            "({0}) / max(float2(float({1}.get_width()), float({1}.get_height())), float2(1.0f))",
            coord_expr, tex);
      }
      break;
    case TextureDimension::k3D:
      coord_expr = std::format("float3({}, {}, {})", cx, cy, cz);
      if (tf.unnormalized_coords) {
        coord_expr = std::format(
            "({0}) / max(float3(float({1}.get_width()), float({1}.get_height()), "
            "float({1}.get_depth())), float3(1.0f))",
            coord_expr, tex);
      }
      break;
    case TextureDimension::kCube:
      coord_expr = std::format("float3({}, {}, {})", cx, cy, cz);
      break;
  }

  if (tf.opcode == FetchOpcode::kGetTextureComputedLod) {
    if (is_pixel && eff_dim != TextureDimension::k1D) {
      out << ip
          << std::format(
                 "float4 {} = float4({}.calculate_clamped_lod({}, {}), "
                 "{}.calculate_unclamped_lod({}, {}), 0.0f, 0.0f);\n",
                 var, tex, smp, coord_expr, tex, smp, coord_expr);
    } else {
      out << ip << std::format("float4 {} = float4(0.0f);\n", var);
    }
  } else if (tf.opcode == FetchOpcode::kGetTextureGradients) {
    if (is_pixel) {
      out << ip << std::format("float2 {}_uv = float2({}, {});\n", var, cx, cy);
      out << ip << std::format("float4 {0} = float4(dfdx({0}_uv), dfdy({0}_uv));\n", var);
    } else {
      out << ip << std::format("float4 {} = float4(0.0f);\n", var);
    }
  } else if (tf.opcode == FetchOpcode::kGetTextureWeights) {
    if (eff_dim == TextureDimension::k2D) {
      out << ip
          << std::format(
                 "float4 {} = float4(fract(float2({}, {}) * float2(float({}.get_width()), "
                 "float({}.get_height())) - 0.5f), 0.0f, 0.0f);\n",
                 var, cx, cy, tex, tex);
    } else {
      out << ip << std::format("float4 {} = float4(0.0f);\n", var);
    }
  } else if (tf.opcode == FetchOpcode::kGetTextureBorderColorFrac) {
    out << ip << std::format("float4 {} = float4(0.0f);\n", var);
  } else {
    // Standard texture sample (kTextureFetch).
    // Note: MSL texture1d has no mip levels or texel offsets, so extra_args stays empty for 1D.
    std::string extra_args;
    if (eff_dim != TextureDimension::k1D) {
      if (tf.use_register_gradients) {
        if (eff_dim == TextureDimension::k2D) {
          extra_args = ", gradient2d(tex_grad_h.xy, tex_grad_v.xy)";
        } else if (eff_dim == TextureDimension::k3D) {
          extra_args = ", gradient3d(tex_grad_h, tex_grad_v)";
        } else if (eff_dim == TextureDimension::kCube) {
          extra_args = ", gradientcube(tex_grad_h, tex_grad_v)";
        }
      } else if (tf.use_register_lod) {
        extra_args = std::format(", level(tex_reg_lod + {}.w)", src_gpr);
      } else if (!is_pixel || !tf.use_computed_lod) {
        // Vertex shaders and non-computed-LOD fetches require explicit level() in MSL 4.1.
        const float bias_val = static_cast<float>(tf.lod_bias) / 16.0F;
        extra_args = std::format(", level({})", FormatFloat(std::max(0.0F, bias_val)));
      } else if (tf.lod_bias != 0) {
        const float bias_val = static_cast<float>(tf.lod_bias) / 16.0F;
        extra_args = std::format(", bias({})", FormatFloat(bias_val));
      }

      // Apply integer texel offset when non-zero (Metal supports int2/int3 offsets for 2D/3D).
      if (tf.offset_x != 0 || tf.offset_y != 0 || tf.offset_z != 0) {
        const int ox = std::clamp(static_cast<int>(tf.offset_x) / 2, -8, 7);
        const int oy = std::clamp(static_cast<int>(tf.offset_y) / 2, -8, 7);
        const int oz = std::clamp(static_cast<int>(tf.offset_z) / 2, -8, 7);
        if (eff_dim == TextureDimension::k2D) {
          extra_args += std::format(", int2({}, {})", ox, oy);
        } else if (eff_dim == TextureDimension::k3D) {
          extra_args += std::format(", int3({}, {}, {})", ox, oy, oz);
        }
      }
    }

    out << ip
        << std::format("float4 {} = {}.sample({}, {}{});\n", var, tex, smp, coord_expr, extra_args);
  }

  const std::string dst_expr =
      FormatGprIndex(tf.dst_reg, tf.dst_reg_am, RelativeRegister::kAddressA0, ctx.gpr_array_size);
  EmitFetchSwizzleAssign(dst_expr, var, tf.dst_swizzle, tf.dst_write_mask, out, inner);

  if (tf.pred_select) {
    out << pad << "}\n";
  }
}

void EmitBlock(const ShaderBlock& block, EmitterContext& ctx, std::ostringstream& out,
               std::uint32_t indent, bool inside_subroutine) {
  const std::string pad = Indent(indent);
  for (const auto& stmt : block.stmts) {
    switch (stmt.kind) {
      case ShaderStmtKind::kAlu: {
        const auto& alu = stmt.alu;
        if (ctx.options.emit_debug_comments) {
          out << pad << std::format("// [slot {:03}] alu", alu.slot_index);
          if (alu.has_vector) {
            out << ' ' << AluVectorOpcodeName(alu.vector_opc);
          }
          if (alu.has_scalar) {
            out << " || " << AluScalarOpcodeName(alu.scalar_opc);
          }
          out << '\n';
        }

        const bool predicated = alu.pred_select == AluPredicateSelect::kEqual ||
                                alu.pred_select == AluPredicateSelect::kNotEqual;

        // Evaluate BOTH vector and scalar expressions before committing GPR writes.
        // Keep SSA variables in enclosing scope so immediately following kExport / kKill can read
        // them, while guarding any predicated side effects (p0/a0/pv/ps/GPR writes) inside if.
        std::uint32_t commit_indent = indent;
        if (predicated) {
          if (alu.has_vector) {
            out << pad << std::format("float4 v_{} = float4(0.0f);\n", alu.vector_ssa_id);
          }
          if (alu.has_scalar) {
            out << pad << std::format("float s_{} = 0.0f;\n", alu.scalar_ssa_id);
          }
          out << pad << std::format("if ({}p0) {{\n", alu.pred_condition ? "" : "!");
          ++commit_indent;
          if (alu.has_vector) {
            EmitVectorAluExpr(alu, ctx, out, commit_indent, false);
          }
          if (alu.has_scalar) {
            EmitScalarAluExpr(alu, ctx, out, commit_indent, false);
          }
        } else {
          if (alu.has_vector) {
            EmitVectorAluExpr(alu, ctx, out, indent, true);
          }
          if (alu.has_scalar) {
            EmitScalarAluExpr(alu, ctx, out, indent, true);
          }
        }
        const std::string cpad = Indent(commit_indent);

        if (alu.has_vector) {
          out << cpad << std::format("pv = v_{};\n", alu.vector_ssa_id);
          if (alu.vector_writes_gpr && alu.vector_write_mask != 0U) {
            const std::string dst = FormatGprIndex(alu.vector_dst_gpr, alu.vector_dst_rel,
                                                   alu.relative_addressing, ctx.gpr_array_size);
            EmitMaskedAssignVector(dst, std::format("v_{}", alu.vector_ssa_id),
                                   alu.vector_write_mask, out, commit_indent);
          }
        }
        if (alu.has_scalar) {
          out << cpad << std::format("ps = s_{};\n", alu.scalar_ssa_id);
          if (alu.scalar_writes_gpr && alu.scalar_write_mask != 0U) {
            const std::string dst = FormatGprIndex(alu.scalar_dst_gpr, alu.scalar_dst_rel,
                                                   alu.relative_addressing, ctx.gpr_array_size);
            EmitMaskedAssignScalar(dst, std::format("s_{}", alu.scalar_ssa_id),
                                   alu.scalar_write_mask, out, commit_indent);
          }
        }

        if (predicated) {
          out << pad << "}\n";
        }
        break;
      }

      case ShaderStmtKind::kVFetch:
        EmitVFetchStmt(stmt.vfetch, ctx, out, indent);
        break;

      case ShaderStmtKind::kTFetch:
        EmitTFetchStmt(stmt.tfetch, ctx, out, indent);
        break;

      case ShaderStmtKind::kExport: {
        const auto& ex = stmt.export_stmt;
        const bool predicated = ex.pred_select == AluPredicateSelect::kEqual ||
                                ex.pred_select == AluPredicateSelect::kNotEqual;
        std::uint32_t inner = indent;
        if (predicated) {
          out << pad << std::format("if ({}p0) {{\n", ex.pred_condition ? "" : "!");
          ++inner;
        }
        const std::string ip = Indent(inner);
        const std::string src = ex.is_scalar_source ? std::format("s_{}", ex.source_ssa_id)
                                                    : std::format("v_{}", ex.source_ssa_id);

        switch (ex.target) {
          case IrExportTarget::kPosition:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              if (ex.is_scalar_source) {
                EmitMaskedAssignScalar("out.position", src, ex.write_mask, out, inner);
              } else {
                EmitMaskedAssignVector("out.position", src, ex.write_mask, out, inner);
              }
            }
            break;
          case IrExportTarget::kPointSize:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              out << ip
                  << std::format("out.point_size = {};\n",
                                 ex.is_scalar_source ? src : (src + ".x"));
            }
            break;
          case IrExportTarget::kInterpolator:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              const std::string dst = std::format("out.interp{}", ex.target_index);
              if (ex.is_scalar_source) {
                EmitMaskedAssignScalar(dst, src, ex.write_mask, out, inner);
              } else {
                EmitMaskedAssignVector(dst, src, ex.write_mask, out, inner);
              }
            }
            break;
          case IrExportTarget::kColor:
            if (ctx.module.shader_type == ShaderType::kPixel) {
              const std::string dst = std::format("out.color{}", ex.target_index);
              if (ex.is_scalar_source) {
                EmitMaskedAssignScalar(dst, src, ex.write_mask, out, inner);
              } else {
                EmitMaskedAssignVector(dst, src, ex.write_mask, out, inner);
              }
            }
            break;
          case IrExportTarget::kDepth:
            if (ctx.module.shader_type == ShaderType::kPixel) {
              out << ip
                  << std::format("out.depth = {};\n", ex.is_scalar_source ? src : (src + ".x"));
            }
            break;
          case IrExportTarget::kMemExportAddr:
            out << ip
                << std::format("memexport_addr = as_type<uint4>({});\n",
                               ex.is_scalar_source ? std::format("float4({})", src) : src);
            break;
          case IrExportTarget::kMemExportData: {
            const std::string vec_src = ex.is_scalar_source ? std::format("float4({})", src) : src;
            out << ip
                << std::format(
                       "uint mem_base_{0} = ((memexport_addr.x >> 2u) + {1}u) & 0x07FFFFFFu;\n",
                       ex.source_ssa_id, static_cast<std::uint32_t>(ex.target_index) * 4U);
            out << ip
                << std::format("uint4 mem_bits_{0} = as_type<uint4>({1});\n", ex.source_ssa_id,
                               vec_src);
            out << ip
                << std::format("guest_ram[mem_base_{0} + 0u] = xenos_swap_8in32(mem_bits_{0}.x);\n",
                               ex.source_ssa_id);
            out << ip
                << std::format("guest_ram[mem_base_{0} + 1u] = xenos_swap_8in32(mem_bits_{0}.y);\n",
                               ex.source_ssa_id);
            out << ip
                << std::format("guest_ram[mem_base_{0} + 2u] = xenos_swap_8in32(mem_bits_{0}.z);\n",
                               ex.source_ssa_id);
            out << ip
                << std::format("guest_ram[mem_base_{0} + 3u] = xenos_swap_8in32(mem_bits_{0}.w);\n",
                               ex.source_ssa_id);
            break;
          }
          case IrExportTarget::kNone:
            break;
        }

        if (predicated) {
          out << pad << "}\n";
        }
        break;
      }

      case ShaderStmtKind::kKill: {
        const auto& k = stmt.kill;
        if (ctx.module.shader_type != ShaderType::kPixel) {
          if (ctx.options.emit_debug_comments) {
            out << pad << "// kill ignored in vertex stage\n";
          }
          break;
        }
        const bool predicated = k.pred_select == AluPredicateSelect::kEqual ||
                                k.pred_select == AluPredicateSelect::kNotEqual;
        const std::string cond = k.is_scalar ? std::format("(s_{} != 0.0f)", k.source_ssa_id)
                                             : std::format("any(v_{} != 0.0f)", k.source_ssa_id);
        if (predicated) {
          out << pad
              << std::format("if ({}p0 && {}) {{ discard_fragment(); }}\n",
                             k.pred_condition ? "" : "!", cond);
        } else {
          out << pad << std::format("if ({}) {{ discard_fragment(); }}\n", cond);
        }
        break;
      }

      case ShaderStmtKind::kIf: {
        const auto& i = stmt.if_stmt;
        std::string cond;
        if (i.is_predicated) {
          cond = i.expected_condition ? "p0" : "!p0";
        } else {
          const std::string bc = std::format("xenos_bool_const(sys, {}u)", i.bool_addr);
          cond = i.expected_condition ? bc : std::format("!{}", bc);
        }
        out << pad << std::format("if ({}) {{\n", cond);
        EmitBlock(i.then_stmts, ctx, out, indent + 1U, inside_subroutine);
        if (!i.else_stmts.stmts.empty()) {
          out << pad << "} else {\n";
          EmitBlock(i.else_stmts, ctx, out, indent + 1U, inside_subroutine);
        }
        out << pad << "}\n";
        break;
      }

      case ShaderStmtKind::kLoop: {
        const auto& l = stmt.loop_stmt;
        const std::uint32_t lc_idx = l.loop_const_index & (max_loop_constants - 1U);
        out << pad << "{\n";
        const std::string ip = Indent(indent + 1U);
        out << ip << std::format("uint loop_ctrl = sys.loop_constants[{}u];\n", lc_idx);
        out << ip << "uint loop_count = loop_ctrl & 0xFFu;\n";
        out << ip << "int loop_start = int((loop_ctrl >> 8u) & 0xFFu);\n";
        out << ip << "int loop_step = int(char((loop_ctrl >> 16u) & 0xFFu));\n";
        out << ip << "int saved_aL = aL;\n";
        out << ip << "for (uint loop_iter = 0u; loop_iter < loop_count; ++loop_iter) {\n";
        out << Indent(indent + 2U) << "aL = loop_start + int(loop_iter) * loop_step;\n";
        EmitBlock(l.body, ctx, out, indent + 2U, inside_subroutine);
        if (l.has_predicated_break) {
          out << Indent(indent + 2U)
              << std::format("if ({}p0) {{ break; }}\n", l.break_condition ? "" : "!");
        }
        out << ip << "}\n";
        out << ip << "aL = saved_aL;\n";
        out << pad << "}\n";
        break;
      }

      case ShaderStmtKind::kCall: {
        const auto& c = stmt.call_stmt;
        const std::string call_expr =
            std::format("{}({});", c.target_name, FormatSubroutineCallArgs(ctx));
        if (c.is_unconditional) {
          out << pad << call_expr << '\n';
        } else if (c.is_predicated) {
          out << pad
              << std::format("if ({}p0) {{ {} }}\n", c.expected_condition ? "" : "!", call_expr);
        } else {
          const std::string bc = std::format("xenos_bool_const(sys, {}u)", c.bool_addr);
          out << pad
              << std::format("if ({}{}) {{ {} }}\n", c.expected_condition ? "" : "!", bc,
                             call_expr);
        }
        break;
      }

      case ShaderStmtKind::kReturn:
        if (inside_subroutine) {
          out << pad << "return;\n";
        }
        break;
    }
  }
}

void EmitStageStructs(const ShaderModule& module, const EmitOptions& options,
                      std::ostringstream& out) {
  const auto& meta = module.metadata;
  const std::uint16_t interp_mask =
      options.emit_all_interpolators ? 0xFFFFU : meta.interpolator_mask;

  out << "struct StageInOut {\n";
  if (module.shader_type == ShaderType::kVertex && options.enable_invariant_position) {
    out << "  float4 position [[position, invariant]];\n";
  } else {
    out << "  float4 position [[position]];\n";
  }
  if (module.shader_type == ShaderType::kVertex && meta.writes_point_size) {
    out << "  float point_size [[point_size]];\n";
  }
  for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
    if ((interp_mask & (1U << i)) != 0U) {
      out << std::format("  float4 interp{0} [[user(interp{0})]];\n", i);
    }
  }
  out << "};\n\n";

  if (module.shader_type == ShaderType::kPixel) {
    out << "struct PixelOut {\n";
    const std::uint8_t color_mask = (meta.color_target_mask != 0U) ? meta.color_target_mask : 0x1U;
    for (std::uint32_t i = 0U; i < max_color_targets; ++i) {
      if ((color_mask & (1U << i)) != 0U) {
        out << std::format("  float4 color{0} [[color({0})]];\n", i);
      }
    }
    if (meta.writes_depth) {
      out << "  float depth [[depth(any)]];\n";
    }
    out << "};\n\n";
  }
}

}  // namespace

EmitResult EmitMsl4(const ShaderModule& module, const EmitOptions& options) {
  EmitResult result{};
  const ShaderMetadata& meta = module.metadata;

  const std::string entry =
      !options.entry_point_name.empty()
          ? options.entry_point_name
          : (module.shader_type == ShaderType::kVertex ? "xenos_vs_main" : "xenos_ps_main");
  result.entry_point_name = entry;

  EmitterContext ctx{
      .module = module,
      .options = options,
      .gpr_array_size = std::clamp<std::uint32_t>(
          meta.uses_dynamic_indexing ? max_gpr_count : std::max(meta.max_gpr_used, 16U), 16U,
          max_gpr_count),
      .uses_tex_state = false,
      .declared_texture_dims = {},
      .has_declared_texture = {},
      .used_rgb_vfetch_slots = {},
      .used_samplers = {},
      .warnings = {},
  };

  bool needs_raw_vfetch_helpers = false;
  if (options.use_rgb_texture_buffers_vfetch) {
    for (const auto& vb : meta.vertex_bindings) {
      if (IsRgbTextureBufferEligible(vb.format, vb.stride, vb.offset, vb.fetch_slot)) {
        if (ctx.used_rgb_vfetch_slots.insert(vb.fetch_slot).second) {
          result.rgb_vfetch_bindings.push_back(RgbVFetchBinding{
              .fetch_slot = vb.fetch_slot,
              .texture_index = vfetch_texture_buffer_base + vb.fetch_slot,
              .format = vb.format,
              .stride_dwords = vb.stride,
              .offset_dwords = vb.offset,
              .is_signed = vb.is_signed,
              .is_normalized = vb.is_normalized,
          });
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
  const std::uint8_t active_color_mask =
      (module.shader_type == ShaderType::kPixel)
          ? ((meta.color_target_mask != 0U) ? meta.color_target_mask : 0x1U)
          : 0U;
  std::array<EdramBlendMode, max_color_targets> active_rt_blend_modes = {
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
      EdramBlendMode::kNone,
  };
  bool uses_7e3 = false;
  bool uses_pwl = false;
  bool uses_16expand = false;
  std::uint8_t prog_blend_read_mask = 0U;
  if (module.shader_type == ShaderType::kPixel) {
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
  result.programmable_blend_rt_mask = prog_blend_read_mask;

  bool uses_cube = false;
  bool uses_transcendentals = false;
  CheckModuleFeatures(module.main_block, uses_cube, uses_transcendentals, ctx.uses_tex_state);
  for (const auto& sub : module.subroutines) {
    CheckModuleFeatures(sub.body, uses_cube, uses_transcendentals, ctx.uses_tex_state);
  }

  std::ostringstream out;
  EmitCommonPreamble(out, needs_raw_vfetch_helpers, meta.uses_memexport, uses_cube,
                     uses_transcendentals);
  EmitEdramBlendHelpers(out, uses_7e3, uses_pwl, uses_16expand, prog_blend_read_mask != 0U);
  EmitStageStructs(module, options, out);

  // Forward-declare and emit subroutines (called via kCondCall).
  if (!module.subroutines.empty()) {
    const std::string sub_params = FormatSubroutineParams(ctx);
    for (const auto& sub : module.subroutines) {
      out << std::format("static void {}(\n    {});\n", sub.name, sub_params);
    }
    out << '\n';
    for (const auto& sub : module.subroutines) {
      out << std::format("static void {}(\n    {}) {{\n", sub.name, sub_params);
      out << "  (void)r; (void)pv; (void)ps; (void)a0; (void)aL; (void)p0; (void)out;\n";
      out << "  (void)sys; (void)float_consts; (void)fetch_consts; (void)guest_ram;\n";
      if (ctx.uses_tex_state || !meta.texture_bindings.empty()) {
        out << "  (void)tex_reg_lod; (void)tex_grad_h; (void)tex_grad_v;\n";
      }
      if (meta.uses_memexport) {
        out << "  (void)memexport_addr;\n";
      }
      EmitBlock(sub.body, ctx, out, 1U, true);
      out << "}\n\n";
    }
  }

  // Entry point signature with canonical Metal 4.1 bindless argument-table bindings.
  if (module.shader_type == ShaderType::kVertex) {
    out << std::format("vertex StageInOut {}(\n", entry);
    out << "    uint vertex_id [[vertex_id]],\n";
    out << "    uint instance_id [[instance_id]],\n";
  } else {
    out << std::format("fragment PixelOut {}(\n", entry);
    out << "    StageInOut stage_in [[stage_in]],\n";
    out << "    bool is_front_facing [[front_facing]],\n";
  }

  out << std::format("    constant XMetalSystemConstants& sys [[buffer({})]],\n",
                     system_constants_buffer_index);
  out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                     float_constants_buffer_index);
  out << std::format("    constant XMetalFetchConstants& fetch_consts [[buffer({})]],\n",
                     fetch_constants_buffer_index);

  const bool has_extra_bindings = !meta.texture_bindings.empty() || !ctx.used_samplers.empty() ||
                                  !ctx.used_rgb_vfetch_slots.empty() || prog_blend_read_mask != 0U;

  out << std::format("    device {}uint* guest_ram [[buffer({})]]{}\n",
                     meta.uses_memexport ? "" : "const ", guest_ram_buffer_index,
                     has_extra_bindings ? "," : ") {");

  std::vector<std::string> extra_decls;
  extra_decls.reserve(meta.texture_bindings.size() + ctx.used_rgb_vfetch_slots.size() +
                      ctx.used_samplers.size() + max_color_targets);
  for (const auto& tb : meta.texture_bindings) {
    extra_decls.push_back(std::format("    {} tex_{} [[texture({})]]", TextureTypeMsl(tb.dimension),
                                      tb.fetch_slot, texture_binding_base + tb.fetch_slot));
  }
  for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
    extra_decls.push_back(
        std::format("    texture_buffer<float, access::read> vfetch_rgb_{} [[texture({})]]",
                    vf_slot, vfetch_texture_buffer_base + vf_slot));
  }
  for (const std::uint32_t smp_slot : ctx.used_samplers) {
    extra_decls.push_back(std::format("    sampler smp_{} [[sampler({})]]", smp_slot,
                                      sampler_binding_base + smp_slot));
  }
  for (std::uint32_t i = 0U; i < max_color_targets; ++i) {
    if ((prog_blend_read_mask & (1U << i)) != 0U) {
      extra_decls.push_back(std::format("    float4 dst_color{0} [[color({0})]]", i));
    }
  }
  for (std::size_t i = 0U; i < extra_decls.size(); ++i) {
    out << extra_decls[i] << ((i + 1U < extra_decls.size()) ? ",\n" : ") {\n");
  }

  // Silence unused argument warnings cleanly.
  out << "  (void)sys;\n";
  out << "  (void)float_consts;\n";
  out << "  (void)fetch_consts;\n";
  out << "  (void)guest_ram;\n";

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

  if (ctx.uses_tex_state || !meta.texture_bindings.empty()) {
    out << "  float tex_reg_lod = 0.0f;\n";
    out << "  float3 tex_grad_h = float3(0.0f);\n";
    out << "  float3 tex_grad_v = float3(0.0f);\n";
    out << "  (void)tex_reg_lod; (void)tex_grad_h; (void)tex_grad_v;\n";
  }

  if (meta.uses_memexport) {
    out << "  uint4 memexport_addr = uint4(0u);\n";
    out << "  (void)memexport_addr;\n";
  }

  if (module.shader_type == ShaderType::kVertex) {
    out << "  (void)instance_id;\n";
    out << "  r[0].x = float(vertex_id);\n";
    out << "  r[0].y = float(instance_id);\n";
    out << "  StageInOut out = {};\n";
    out << "  out.position = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
  } else {
    out << "  (void)stage_in;\n";
    out << "  (void)is_front_facing;\n";
    const std::uint16_t interp_mask =
        options.emit_all_interpolators ? 0xFFFFU : meta.interpolator_mask;
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      if ((interp_mask & (1U << i)) != 0U) {
        out << std::format("  r[{0}] = stage_in.interp{0};\n", i);
      }
    }
    out << "  PixelOut out = {};\n";
  }

  out << '\n';
  EmitBlock(module.main_block, ctx, out, 1U, false);
  out << '\n';

  if (module.shader_type == ShaderType::kVertex) {
    out << "  // Xenos clip-space Z -> Metal [0, 1] NDC adjustment.\n";
    out << "  out.position.z = out.position.z * sys.ndc_z_scale + out.position.w * "
           "sys.ndc_z_offset;\n";
  } else {
    for (std::uint32_t i = 0U; i < max_color_targets; ++i) {
      const EdramBlendMode mode = active_rt_blend_modes[i];
      if (mode == EdramBlendMode::kNone) {
        continue;
      }
      const bool read_dst = (prog_blend_read_mask & (1U << i)) != 0U;
      if (mode == EdramBlendMode::k7e3ClampQuantize) {
        if (read_dst) {
          out << std::format(
              "  out.color{0} = xenos_quantize_7e3(xenos_programmable_blend("
              "xenos_quantize_7e3(out.color{0}), xenos_quantize_7e3(dst_color{0}), "
              "sys.edram_format_flags, sys.padding_0));\n",
              i);
        } else {
          out << std::format("  out.color{0} = xenos_quantize_7e3(out.color{0});\n", i);
        }
      } else if (mode == EdramBlendMode::kPwlGamma) {
        if (read_dst) {
          out << std::format(
              "  out.color{0} = xenos_pwl_encode(xenos_programmable_blend("
              "saturate(out.color{0}), xenos_pwl_decode(dst_color{0}), "
              "sys.edram_format_flags, sys.padding_0));\n",
              i);
        } else {
          out << std::format("  out.color{0} = xenos_pwl_encode(out.color{0});\n", i);
        }
      } else if (mode == EdramBlendMode::k16Expand) {
        if (read_dst) {
          out << std::format(
              "  out.color{0} = xenos_clamp_16expand(xenos_programmable_blend("
              "xenos_clamp_16expand(out.color{0}), xenos_clamp_16expand(dst_color{0}), "
              "sys.edram_format_flags, sys.padding_0));\n",
              i);
        } else {
          out << std::format("  out.color{0} = xenos_clamp_16expand(out.color{0});\n", i);
        }
      }
    }
  }
  out << "  return out;\n";
  out << "}\n";

  result.msl_source = out.str();
  result.warnings = std::move(ctx.warnings);
  result.ok = true;
  return result;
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
  compiled.warnings.insert(compiled.warnings.end(), emitted.warnings.begin(),
                           emitted.warnings.end());
  compiled.ok = true;
  return compiled;
}

}  // namespace xmetal::gpu::ucode
