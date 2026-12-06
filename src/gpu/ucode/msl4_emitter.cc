// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/ucode/msl4_emitter.h"

#include "xello/gpu/common/registers.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu::ucode {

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
  return xello::base::PopCount(static_cast<std::uint32_t>(mask & 0xFU));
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

[[nodiscard]] constexpr bool IsRgbTextureBufferEligible(
    VertexFormat format, std::uint8_t stride, std::int32_t offset, std::uint32_t fetch_slot,
    bool is_signed = false, bool is_normalized = true, bool signed_rf_mode = false) noexcept {
  return !(is_signed && is_normalized && signed_rf_mode) &&
         VertexFormatIsPacked3Component(format) && ((stride % 3U) == 0U) && offset >= 0 &&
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

void EmitMemExportHelpers(std::ostringstream& out, bool emit_ps_memexport_queue = false,
                          std::uint32_t ps_queue_capacity = 4U) {
  out << "// Zero-copy UMA memexport scatter-write helpers (device uint* guest_ram "
         "[[buffer(3)]]).\n";
  out << "inline uint xenos_memexport_decode_index(uint4 ea_bits) {\n";
  out << "  // Xenos GPU_MEMEXPORT_STREAM_CONSTANT adds integer element index to 0x4B000000 "
         "(2^23).\n";
  out << "  if ((ea_bits.y & 0xFF800000u) == 0x4B000000u) {\n";
  out << "    return ea_bits.y & 0x007FFFFFu;\n";
  out << "  }\n";
  out << "  if ((ea_bits.x & 0xFF800000u) == 0x4B000000u) {\n";
  out << "    return ea_bits.x & 0x007FFFFFu;\n";
  out << "  }\n";
  out << "  if ((ea_bits.x & 0xFF800000u) == 0u) {\n";
  out << "    return ea_bits.x & 0x007FFFFFu;\n";
  out << "  }\n";
  out << "  float f = as_type<float>(ea_bits.x);\n";
  out << "  if (!isfinite(f) || f < 0.0f) {\n";
  out << "    return 0xFFFFFFFFu;\n";
  out << "  }\n";
  out << "  return uint(f);\n";
  out << "}\n\n";

  out << "inline uint xenos_memexport_format_dwords(uint fmt) {\n";
  out << "  switch (fmt & 0x3Fu) {\n";
  out << "    case 0x06u:\n";
  out << "    case 0x07u:\n";
  out << "    case 0x10u:\n";
  out << "    case 0x11u:\n";
  out << "    case 0x19u:\n";
  out << "    case 0x1Fu:\n";
  out << "    case 0x24u:\n";
  out << "      return 1u;\n";
  out << "    case 0x1Au:\n";
  out << "    case 0x20u:\n";
  out << "    case 0x25u:\n";
  out << "      return 2u;\n";
  out << "    case 0x39u:\n";
  out << "      return 3u;\n";
  out << "    default:\n";
  out << "      return 4u;\n";
  out << "  }\n";
  out << "}\n\n";

  out << "inline void xenos_memexport_write(device uint* guest_ram, uint4 stream_const,\n";
  out << "                                  uint4 ea_bits, uint em_index, float4 val) {\n";
  out << "  if (stream_const.y == 0u && (ea_bits.x >> 30u) == 1u && "
         "(ea_bits.z >> 20u) == 0x4B0u) {\n";
  out << "    uint dyn_base = ea_bits.x & 0x07FFFFFFu;\n";
  out << "    uint dyn_max = ((ea_bits.w & 0xFF800000u) == 0x4B000000u)\n";
  out << "                       ? (ea_bits.w & 0x007FFFFFu)\n";
  out << "                       : ea_bits.w;\n";
  out << "    uint raw_endian = ea_bits.z & 0x7u;\n";
  out << "    uint dyn_endian = (raw_endian <= 3u) ? raw_endian : 2u;\n";
  out << "    uint dyn_fmt = (ea_bits.z >> 8u) & 0x3Fu;\n";
  out << "    uint dyn_signed = (ea_bits.z >> 17u) & 1u;\n";
  out << "    uint dyn_norm = (((ea_bits.z >> 16u) & 1u) == 0u) ? 1u : 0u;\n";
  out << "    uint dyn_swap_rb = (ea_bits.z >> 19u) & 1u;\n";
  out << "    stream_const = uint4(dyn_base, dyn_max,\n";
  out << "                         dyn_fmt | (dyn_endian << 6u) | (dyn_signed << 8u) |\n";
  out << "                             (dyn_norm << 9u) | (dyn_swap_rb << 10u),\n";
  out << "                         0u);\n";
  out << "  }\n";
  out << "  uint base_dwords = stream_const.x & 0x07FFFFFFu;\n";
  out << "  uint max_elements = stream_const.y;\n";
  out << "  if (max_elements == 0u) { return; }\n";
  out << "  uint elem_base = xenos_memexport_decode_index(ea_bits);\n";
  out << "  if (elem_base == 0xFFFFFFFFu) { return; }\n";
  out << "  uint elem_idx = elem_base + em_index;\n";
  out << "  if (elem_idx < elem_base || elem_idx >= max_elements) { return; }\n";
  out << "  uint fmt = stream_const.z & 0x3Fu;\n";
  out << "  uint endian = (stream_const.z >> 6u) & 3u;\n";
  out << "  bool is_signed = ((stream_const.z >> 8u) & 1u) != 0u;\n";
  out << "  bool is_norm = ((stream_const.z >> 9u) & 1u) != 0u;\n";
  out << "  bool swap_rb = ((stream_const.z >> 10u) & 1u) != 0u;\n";
  out << "  uint dwords = xenos_memexport_format_dwords(fmt);\n";
  out << "  uint explicit_stride = (stream_const.z >> 16u) & 0xFFu;\n";
  out << "  uint stride = (explicit_stride != 0u) ? explicit_stride : dwords;\n";
  out << "  ulong word_offset64 = ulong(base_dwords) + ulong(elem_idx) * ulong(stride);\n";
  out << "  if (word_offset64 + ulong(dwords) > 0x08000000ul) { return; }\n";
  out << "  uint word_offset = uint(word_offset64);\n";
  out << "  int exp_adj = int(char(stream_const.w & 0xFFu));\n";
  out << "  if (exp_adj != 0) { val = ldexp(val, int4(exp_adj)); }\n";
  out << "  switch (fmt) {\n";
  out << "    case 0x24u: { // k_32_FLOAT\n";
  out << "      guest_ram[word_offset] = xenos_swap_u32(as_type<uint>(val.x), endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x25u: { // k_32_32_FLOAT\n";
  out << "      guest_ram[word_offset + 0u] = xenos_swap_u32(as_type<uint>(val.x), endian);\n";
  out << "      guest_ram[word_offset + 1u] = xenos_swap_u32(as_type<uint>(val.y), endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x39u: { // k_32_32_32_FLOAT\n";
  out << "      guest_ram[word_offset + 0u] = xenos_swap_u32(as_type<uint>(val.x), endian);\n";
  out << "      guest_ram[word_offset + 1u] = xenos_swap_u32(as_type<uint>(val.y), endian);\n";
  out << "      guest_ram[word_offset + 2u] = xenos_swap_u32(as_type<uint>(val.z), endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x1Fu: { // k_16_16_FLOAT\n";
  out << "      uint lo = as_type<uint>(half2(half(val.x), half(val.y)));\n";
  out << "      guest_ram[word_offset] = xenos_swap_u32(lo, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x20u: { // k_16_16_16_16_FLOAT\n";
  out << "      uint lo = as_type<uint>(half2(half(val.x), half(val.y)));\n";
  out << "      uint hi = as_type<uint>(half2(half(val.z), half(val.w)));\n";
  out << "      guest_ram[word_offset + 0u] = xenos_swap_u32(lo, endian);\n";
  out << "      guest_ram[word_offset + 1u] = xenos_swap_u32(hi, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x19u: { // k_16_16\n";
  out << "      uint packed = 0u;\n";
  out << "      if (is_signed) {\n";
  out << "        float2 sv = is_norm ? clamp(val.xy, -1.0f, 1.0f) * 32767.0f : val.xy;\n";
  out << "        int2 si = int2(clamp(rint(sv), -32768.0f, 32767.0f));\n";
  out << "        packed = (uint(si.x) & 0xFFFFu) | ((uint(si.y) & 0xFFFFu) << 16u);\n";
  out << "      } else {\n";
  out << "        float2 uv = is_norm ? saturate(val.xy) * 65535.0f : val.xy;\n";
  out << "        uint2 ui = uint2(clamp(rint(uv), 0.0f, 65535.0f));\n";
  out << "        packed = (ui.x & 0xFFFFu) | ((ui.y & 0xFFFFu) << 16u);\n";
  out << "      }\n";
  out << "      guest_ram[word_offset] = xenos_swap_u32(packed, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x1Au: { // k_16_16_16_16\n";
  out << "      uint lo = 0u;\n";
  out << "      uint hi = 0u;\n";
  out << "      if (is_signed) {\n";
  out << "        float4 sv = is_norm ? clamp(val, -1.0f, 1.0f) * 32767.0f : val;\n";
  out << "        int4 si = int4(clamp(rint(sv), -32768.0f, 32767.0f));\n";
  out << "        lo = (uint(si.x) & 0xFFFFu) | ((uint(si.y) & 0xFFFFu) << 16u);\n";
  out << "        hi = (uint(si.z) & 0xFFFFu) | ((uint(si.w) & 0xFFFFu) << 16u);\n";
  out << "      } else {\n";
  out << "        float4 uv = is_norm ? saturate(val) * 65535.0f : val;\n";
  out << "        uint4 ui = uint4(clamp(rint(uv), 0.0f, 65535.0f));\n";
  out << "        lo = (ui.x & 0xFFFFu) | ((ui.y & 0xFFFFu) << 16u);\n";
  out << "        hi = (ui.z & 0xFFFFu) | ((ui.w & 0xFFFFu) << 16u);\n";
  out << "      }\n";
  out << "      guest_ram[word_offset + 0u] = xenos_swap_u32(lo, endian);\n";
  out << "      guest_ram[word_offset + 1u] = xenos_swap_u32(hi, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x06u: { // k_8_8_8_8\n";
  out << "      float4 c = swap_rb ? val.zyxw : val;\n";
  out << "      uint packed = 0u;\n";
  out << "      if (is_signed) {\n";
  out << "        float4 sv = is_norm ? clamp(c, -1.0f, 1.0f) * 127.0f : c;\n";
  out << "        int4 si = int4(clamp(rint(sv), -128.0f, 127.0f));\n";
  out << "        packed = (uint(si.x) & 0xFFu) | ((uint(si.y) & 0xFFu) << 8u) |\n";
  out << "                 ((uint(si.z) & 0xFFu) << 16u) | ((uint(si.w) & 0xFFu) << 24u);\n";
  out << "      } else {\n";
  out << "        float4 uv = is_norm ? saturate(c) * 255.0f : c;\n";
  out << "        uint4 ui = uint4(clamp(rint(uv), 0.0f, 255.0f));\n";
  out << "        packed = (ui.x & 0xFFu) | ((ui.y & 0xFFu) << 8u) |\n";
  out << "                 ((ui.z & 0xFFu) << 16u) | ((ui.w & 0xFFu) << 24u);\n";
  out << "      }\n";
  out << "      guest_ram[word_offset] = xenos_swap_u32(packed, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x07u: { // k_2_10_10_10\n";
  out << "      float4 c = swap_rb ? val.zyxw : val;\n";
  out << "      uint packed = 0u;\n";
  out << "      if (is_signed) {\n";
  out << "        float3 sxyz = is_norm ? clamp(c.xyz, -1.0f, 1.0f) * 511.0f : c.xyz;\n";
  out << "        float sw = is_norm ? clamp(c.w, -1.0f, 1.0f) : c.w;\n";
  out << "        int3 ixyz = int3(clamp(rint(sxyz), -512.0f, 511.0f));\n";
  out << "        int iw = int(clamp(rint(sw), -2.0f, 1.0f));\n";
  out << "        packed = (uint(ixyz.x) & 0x3FFu) | ((uint(ixyz.y) & 0x3FFu) << 10u) |\n";
  out << "                 ((uint(ixyz.z) & 0x3FFu) << 20u) | ((uint(iw) & 0x3u) << 30u);\n";
  out << "      } else {\n";
  out << "        float3 uxyz = is_norm ? saturate(c.xyz) * 1023.0f : c.xyz;\n";
  out << "        float uw = is_norm ? saturate(c.w) * 3.0f : c.w;\n";
  out << "        uint3 ixyz = uint3(clamp(rint(uxyz), 0.0f, 1023.0f));\n";
  out << "        uint iw = uint(clamp(rint(uw), 0.0f, 3.0f));\n";
  out << "        packed = (ixyz.x & 0x3FFu) | ((ixyz.y & 0x3FFu) << 10u) |\n";
  out << "                 ((ixyz.z & 0x3FFu) << 20u) | ((iw & 0x3u) << 30u);\n";
  out << "      }\n";
  out << "      guest_ram[word_offset] = xenos_swap_u32(packed, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x10u: { // k_10_11_11\n";
  out << "      uint packed = 0u;\n";
  out << "      if (is_signed) {\n";
  out << "        float2 sxy = is_norm ? clamp(val.xy, -1.0f, 1.0f) * 1023.0f : val.xy;\n";
  out << "        float sz = is_norm ? clamp(val.z, -1.0f, 1.0f) * 511.0f : val.z;\n";
  out << "        int2 ixy = int2(clamp(rint(sxy), -1024.0f, 1023.0f));\n";
  out << "        int iz = int(clamp(rint(sz), -512.0f, 511.0f));\n";
  out << "        packed = (uint(ixy.x) & 0x7FFu) | ((uint(ixy.y) & 0x7FFu) << 11u) |\n";
  out << "                 ((uint(iz) & 0x3FFu) << 22u);\n";
  out << "      } else {\n";
  out << "        float2 uxy = is_norm ? saturate(val.xy) * 2047.0f : val.xy;\n";
  out << "        float uz = is_norm ? saturate(val.z) * 1023.0f : val.z;\n";
  out << "        uint2 ixy = uint2(clamp(rint(uxy), 0.0f, 2047.0f));\n";
  out << "        uint iz = uint(clamp(rint(uz), 0.0f, 1023.0f));\n";
  out << "        packed = (ixy.x & 0x7FFu) | ((ixy.y & 0x7FFu) << 11u) | ((iz & 0x3FFu) << "
         "22u);\n";
  out << "      }\n";
  out << "      guest_ram[word_offset] = xenos_swap_u32(packed, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    case 0x11u: { // k_11_11_10\n";
  out << "      uint packed = 0u;\n";
  out << "      if (is_signed) {\n";
  out << "        float sx = is_norm ? clamp(val.x, -1.0f, 1.0f) * 511.0f : val.x;\n";
  out << "        float2 syz = is_norm ? clamp(val.yz, -1.0f, 1.0f) * 1023.0f : val.yz;\n";
  out << "        int ix = int(clamp(rint(sx), -512.0f, 511.0f));\n";
  out << "        int2 iyz = int2(clamp(rint(syz), -1024.0f, 1023.0f));\n";
  out << "        packed = (uint(ix) & 0x3FFu) | ((uint(iyz.x) & 0x7FFu) << 10u) |\n";
  out << "                 ((uint(iyz.y) & 0x7FFu) << 21u);\n";
  out << "      } else {\n";
  out << "        float ux = is_norm ? saturate(val.x) * 1023.0f : val.x;\n";
  out << "        float2 uyz = is_norm ? saturate(val.yz) * 2047.0f : val.yz;\n";
  out << "        uint ix = uint(clamp(rint(ux), 0.0f, 1023.0f));\n";
  out << "        uint2 iyz = uint2(clamp(rint(uyz), 0.0f, 2047.0f));\n";
  out << "        packed = (ix & 0x3FFu) | ((iyz.x & 0x7FFu) << 10u) | ((iyz.y & 0x7FFu) << "
         "21u);\n";
  out << "      }\n";
  out << "      guest_ram[word_offset] = xenos_swap_u32(packed, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "    default: { // k_32_32_32_32_FLOAT\n";
  out << "      uint4 bits = as_type<uint4>(val);\n";
  out << "      guest_ram[word_offset + 0u] = xenos_swap_u32(bits.x, endian);\n";
  out << "      guest_ram[word_offset + 1u] = xenos_swap_u32(bits.y, endian);\n";
  out << "      guest_ram[word_offset + 2u] = xenos_swap_u32(bits.z, endian);\n";
  out << "      guest_ram[word_offset + 3u] = xenos_swap_u32(bits.w, endian);\n";
  out << "      break;\n";
  out << "    }\n";
  out << "  }\n";
  out << "}\n\n";

  out << "inline void xenos_memexport_flush(\n";
  out << "    device uint* guest_ram,\n";
  out << "    constant XelloFetchConstants& fetch_consts,\n";
  out << "    thread uint4& memexport_addr,\n";
  out << "    thread bool& memexport_addr_valid,\n";
  out << "    thread uint& memexport_stream_idx,\n";
  out << "    thread float4* memexport_data,\n";
  out << "    thread uint& memexport_written_mask) {\n";
  out << "  if (memexport_addr_valid && memexport_written_mask != 0u) {\n";
  out << "    uint4 sc = fetch_consts.memexport_streams[memexport_stream_idx & 3u];\n";
  out << "    for (uint em = 0u; em < 5u; ++em) {\n";
  out << "      if ((memexport_written_mask & (1u << em)) != 0u) {\n";
  out << "        xenos_memexport_write(guest_ram, sc, memexport_addr, em, memexport_data[em]);\n";
  out << "        memexport_data[em] = float4(0.0f);\n";
  out << "      }\n";
  out << "    }\n";
  out << "    memexport_written_mask = 0u;\n";
  out << "  }\n";
  out << "  memexport_addr_valid = false;\n";
  out << "}\n\n";
  if (emit_ps_memexport_queue) {
    const std::uint32_t cap = std::clamp<std::uint32_t>(ps_queue_capacity, 4U, 16U);
    out << "struct XelloPsMemExportQueue {\n";
    out << "  uint count;\n";
    out << std::format("  uint4 addr[{}];\n", cap);
    out << std::format("  uint stream_idx[{}];\n", cap);
    out << std::format("  uint mask[{}];\n", cap);
    out << std::format("  float4 data[{}][5];\n", cap);
    out << "};\n\n";

    out << "inline void xenos_ps_memexport_stage(\n";
    out << "    device uint* guest_ram,\n";
    out << "    constant XelloFetchConstants& fetch_consts,\n";
    out << "    thread XelloPsMemExportQueue& q,\n";
    out << "    thread uint4& ea_bits,\n";
    out << "    thread bool& ea_valid,\n";
    out << "    uint stream_idx,\n";
    out << "    thread float4* em_data,\n";
    out << "    thread uint& written_mask) {\n";
    out << "  (void)guest_ram;\n";
    out << "  (void)fetch_consts;\n";
    out << "  if (!ea_valid || written_mask == 0u) {\n";
    out << "    written_mask = 0u;\n";
    out << "    ea_valid = false;\n";
    out << "    return;\n";
    out << "  }\n";
    out << std::format("  if (q.count < {}u) {{\n", cap);
    out << "    uint slot = q.count++;\n";
    out << "    q.addr[slot] = ea_bits;\n";
    out << "    q.stream_idx[slot] = stream_idx;\n";
    out << "    q.mask[slot] = written_mask;\n";
    out << "    for (uint i = 0u; i < 5u; ++i) {\n";
    out << "      q.data[slot][i] = em_data[i];\n";
    out << "      em_data[i] = float4(0.0f);\n";
    out << "    }\n";
    out << "  } else {\n";
    out << "    for (uint i = 0u; i < 5u; ++i) { em_data[i] = float4(0.0f); }\n";
    out << "  }\n";
    out << "  written_mask = 0u;\n";
    out << "  ea_valid = false;\n";
    out << "}\n\n";

    out << "inline void xenos_ps_memexport_commit_all(\n";
    out << "    device uint* guest_ram,\n";
    out << "    constant XelloFetchConstants& fetch_consts,\n";
    out << "    thread XelloPsMemExportQueue& q,\n";
    out << "    thread uint4& ea_bits,\n";
    out << "    thread bool& ea_valid,\n";
    out << "    uint stream_idx,\n";
    out << "    thread float4* em_data,\n";
    out << "    thread uint& written_mask) {\n";
    out << "  if (simd_is_helper_thread()) {\n";
    out << "    q.count = 0u;\n";
    out << "    written_mask = 0u;\n";
    out << "    ea_valid = false;\n";
    out << "    return;\n";
    out << "  }\n";
    out << "  for (uint s = 0u; s < q.count; ++s) {\n";
    out << "    bool v = true;\n";
    out << "    uint st = q.stream_idx[s];\n";
    out << "    uint m = q.mask[s];\n";
    out << "    float4 d[5] = { q.data[s][0], q.data[s][1], q.data[s][2], q.data[s][3], "
           "q.data[s][4] };\n";
    out << "    xenos_memexport_flush(guest_ram, fetch_consts, q.addr[s], v, st, d, m);\n";
    out << "  }\n";
    out << "  q.count = 0u;\n";
    out << "  xenos_memexport_flush(guest_ram, fetch_consts, ea_bits, ea_valid, stream_idx, "
           "em_data, written_mask);\n";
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

void EmitCommonPreamble(std::ostringstream& out, bool needs_vfetch_helpers, bool uses_memexport,
                        bool uses_cube_alu, bool uses_cube_tfetch, bool uses_transcendentals,
                        bool needs_compare_helper, bool uses_tex_sample,
                        bool uses_border_color_frac, bool emit_ps_memexport_queue = false,
                        std::uint32_t ps_memexport_queue_cap = 4U) {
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
  out << "  uint edram_format_flags;\n";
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
  out << "};\n";
  out << "static_assert(sizeof(XelloSystemConstants) == 384u, \"XelloSystemConstants size\");\n\n";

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
    out << "// Pull-model vfetch helpers reading directly from zero-copy UMA guest_ram.\n";
    out << "inline uint xenos_load_u32(device const uint* guest_ram, uint word_idx, uint endian) "
           "{\n";
    out << "  return xenos_swap_u32(guest_ram[word_idx & 0x07FFFFFFu], endian);\n";
    out << "}\n\n";

    out << "inline float xenos_norm_s(int v, float scale, float inv_range = 0.0f,\n";
    out << "                          bool rf_no_zero = false) {\n";
    out << "  return rf_no_zero ? ((2.0f * float(v) + 1.0f) * inv_range)\n";
    out << "                    : max(float(v) * scale, -1.0f);\n";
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
    out << "                                   bool is_signed, bool is_norm,\n";
    out << "                                   bool rf_no_zero = false) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int4 s = int4(int(raw << 24u) >> 24, int(raw << 16u) >> 24,\n";
    out << "                  int(raw << 8u) >> 24, int(raw) >> 24);\n";
    out << "    if (!is_norm) { return float4(s); }\n";
    out << "    return rf_no_zero ? ((2.0f * float4(s) + 1.0f) * (1.0f / 255.0f))\n";
    out << "                      : max(float4(s) / 127.0f, float4(-1.0f));\n";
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
    out << "                                      bool is_signed, bool is_norm,\n";
    out << "                                      bool rf_no_zero = false) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int x = int(raw << 22u) >> 22;\n";
    out << "    int y = int(raw << 12u) >> 22;\n";
    out << "    int z = int(raw << 2u) >> 22;\n";
    out << "    int a = int(raw) >> 30;\n";
    out << "    return is_norm ? float4(xenos_norm_s(x, 1.0f / 511.0f, 1.0f / 1023.0f, "
           "rf_no_zero),\n";
    out << "                            xenos_norm_s(y, 1.0f / 511.0f, 1.0f / 1023.0f, "
           "rf_no_zero),\n";
    out << "                            xenos_norm_s(z, 1.0f / 511.0f, 1.0f / 1023.0f, "
           "rf_no_zero),\n";
    out << "                            xenos_norm_s(a, 1.0f, 1.0f / 3.0f, rf_no_zero))\n";
    out << "                   : float4(float(x), float(y), float(z), float(a));\n";
    out << "  }\n";
    out << "  float4 u = float4(float(raw & 0x3FFu), float((raw >> 10u) & 0x3FFu),\n";
    out << "                    float((raw >> 20u) & 0x3FFu), float(raw >> 30u));\n";
    out << "  return is_norm ? (u / float4(1023.0f, 1023.0f, 1023.0f, 3.0f)) : u;\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_16_16(device const uint* ram, uint w, uint e,\n";
    out << "                                 bool is_signed, bool is_norm,\n";
    out << "                                 bool rf_no_zero = false) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int x = int(raw << 16u) >> 16;\n";
    out << "    int y = int(raw) >> 16;\n";
    out << "    return is_norm\n";
    out << "               ? float4(xenos_norm_s(x, 1.0f / 32767.0f, 1.0f / 65535.0f, "
           "rf_no_zero),\n";
    out << "                        xenos_norm_s(y, 1.0f / 32767.0f, 1.0f / 65535.0f, "
           "rf_no_zero),\n";
    out << "                        0.0f, 1.0f)\n";
    out << "               : float4(float(x), float(y), 0.0f, 1.0f);\n";
    out << "  }\n";
    out << "  float2 u = float2(float(raw & 0xFFFFu), float(raw >> 16u));\n";
    out << "  return is_norm ? float4(u / 65535.0f, 0.0f, 1.0f) : float4(u, 0.0f, 1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_16_16_16_16(device const uint* ram, uint w, uint e,\n";
    out << "                                       bool is_signed, bool is_norm,\n";
    out << "                                       bool rf_no_zero = false) {\n";
    out << "  uint lo = xenos_load_u32(ram, w, e);\n";
    out << "  uint hi = xenos_load_u32(ram, w + 1u, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int4 s = int4(int(lo << 16u) >> 16, int(lo) >> 16,\n";
    out << "                  int(hi << 16u) >> 16, int(hi) >> 16);\n";
    out << "    if (!is_norm) { return float4(s); }\n";
    out << "    return rf_no_zero ? ((2.0f * float4(s) + 1.0f) * (1.0f / 65535.0f))\n";
    out << "                      : max(float4(s) / 32767.0f, float4(-1.0f));\n";
    out << "  }\n";
    out << "  uint4 u = uint4(lo & 0xFFFFu, lo >> 16u, hi & 0xFFFFu, hi >> 16u);\n";
    out << "  return is_norm ? (float4(u) / 65535.0f) : float4(u);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_10_11_11(device const uint* ram, uint w, uint e,\n";
    out << "                                    bool is_signed, bool is_norm,\n";
    out << "                                    bool rf_no_zero = false) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int x = int(raw << 21u) >> 21;\n";
    out << "    int y = int(raw << 10u) >> 21;\n";
    out << "    int z = int(raw) >> 22;\n";
    out << "    return is_norm ? float4(xenos_norm_s(x, 1.0f / 1023.0f, 1.0f / 2047.0f, "
           "rf_no_zero),\n";
    out << "                            xenos_norm_s(y, 1.0f / 1023.0f, 1.0f / 2047.0f, "
           "rf_no_zero),\n";
    out << "                            xenos_norm_s(z, 1.0f / 511.0f, 1.0f / 1023.0f, "
           "rf_no_zero),\n";
    out << "                            1.0f)\n";
    out << "                   : float4(float(x), float(y), float(z), 1.0f);\n";
    out << "  }\n";
    out << "  float3 u = float3(float(raw & 0x7FFu), float((raw >> 11u) & 0x7FFu), float(raw >> "
           "22u));\n";
    out << "  return is_norm ? float4(u / float3(2047.0f, 2047.0f, 1023.0f), 1.0f) : float4(u, "
           "1.0f);\n";
    out << "}\n";

    out << "inline float4 xenos_vfetch_11_11_10(device const uint* ram, uint w, uint e,\n";
    out << "                                    bool is_signed, bool is_norm,\n";
    out << "                                    bool rf_no_zero = false) {\n";
    out << "  uint raw = xenos_load_u32(ram, w, e);\n";
    out << "  if (is_signed) {\n";
    out << "    int x = int(raw << 22u) >> 22;\n";
    out << "    int y = int(raw << 11u) >> 21;\n";
    out << "    int z = int(raw) >> 21;\n";
    out << "    return is_norm ? float4(xenos_norm_s(x, 1.0f / 511.0f, 1.0f / 1023.0f, "
           "rf_no_zero),\n";
    out << "                            xenos_norm_s(y, 1.0f / 1023.0f, 1.0f / 2047.0f, "
           "rf_no_zero),\n";
    out << "                            xenos_norm_s(z, 1.0f / 1023.0f, 1.0f / 2047.0f, "
           "rf_no_zero),\n";
    out << "                            1.0f)\n";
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
  if (uses_memexport) {
    EmitMemExportHelpers(out, emit_ps_memexport_queue, ps_memexport_queue_cap);
  }
}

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

void CheckModuleFeatures(const ShaderBlock& block, const EmitterContext& ctx, bool& uses_vfetch,
                         bool& uses_cube_alu, bool& uses_cube_tfetch, bool& uses_transcendentals,
                         bool& uses_tex_state, bool& uses_tex_sample,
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

void EmitVectorAluExpr(const IrAluStmt& alu, const EmitterContext& ctx, std::ostringstream& out,
                       std::uint32_t indent, bool declare_var,
                       std::optional<std::string>& pending_a0,
                       std::optional<std::string>& pending_p0) {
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
      // Xenos R500 setp_*_push evaluates both p0 and the pushed counter consistently from .w.
      out << pad
          << std::format("bool {0}_p0 = ({0}_a.w == 0.0f) && ({0}_b.w {1} 0.0f);\n", var, cmp);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("float4({0}_p0 ? 0.0f : ({0}_a.w + 1.0f))", var);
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
      out << pad
          << std::format("int {0}_a0 = clamp(int(floor({0}_a.w + 0.5f)), -256, 255);\n", var);
      pending_a0 = std::format("{}_a0", var);
      rhs = std::format("xenos_max({}_a, {})", var, b);
      break;
    }
    default:
      rhs = "float4(0.0f)";
      break;
  }

  if (alu.vector_clamp) {
    rhs = std::format("saturate({})", rhs);
  }
  out << pad << std::format("{}{} = {};\n", declare_var ? "float4 " : "", var, rhs);
}

void EmitScalarAluExpr(const IrAluStmt& alu, const EmitterContext& ctx, std::ostringstream& out,
                       std::uint32_t indent, bool declare_var,
                       std::optional<std::string>& pending_a0,
                       std::optional<std::string>& pending_p0) {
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
      out << pad << std::format("int {0}_a0 = clamp(int(floor({0}_a + 0.5f)), -256, 255);\n", var);
      pending_a0 = std::format("{}_a0", var);
      rhs = std::format("xenos_max({}_a, {})", var, b);
      break;
    case AluScalarOpcode::kMovAFloor:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("int {0}_a0 = clamp(int(floor({0}_a)), -256, 255);\n", var);
      pending_a0 = std::format("{}_a0", var);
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
      out << pad << std::format("bool {}_p0 = ({} {} 0.0f);\n", var, a, cmp);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("{}_p0 ? 0.0f : 1.0f", var);
      break;
    }
    case AluScalarOpcode::kPredSetInv:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("bool {0}_p0 = ({0}_a == 1.0f);\n", var);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("{0}_p0 ? 0.0f : (({0}_a == 0.0f) ? 1.0f : {0}_a)", var);
      break;
    case AluScalarOpcode::kPredSetPop:
      out << pad << std::format("float {}_a = {} - 1.0f;\n", var, a);
      out << pad << std::format("bool {0}_p0 = ({0}_a <= 0.0f);\n", var);
      pending_p0 = std::format("{}_p0", var);
      rhs = std::format("{0}_p0 ? 0.0f : {0}_a", var);
      break;
    case AluScalarOpcode::kPredSetClr:
      pending_p0 = "false";
      rhs = "FLT_MAX";
      break;
    case AluScalarOpcode::kPredSetRestore:
      out << pad << std::format("float {}_a = {};\n", var, a);
      out << pad << std::format("bool {0}_p0 = ({0}_a == 0.0f);\n", var);
      pending_p0 = std::format("{}_p0", var);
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
    default:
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

  if (vf.dst_write_mask == 0U) {
    if (!vf.is_mini_fetch) {
      out << ip
          << std::format("vfetch_latched_vidx = int({});\n",
                         vf.is_index_rounded ? std::format("round({})", src_expr) : src_expr);
    }
    if (vf.pred_select) {
      out << pad << "}\n";
    }
    return;
  }

  if (ctx.options.use_rgb_texture_buffers_vfetch &&
      IsRgbTextureBufferEligible(vf.format, vf.stride, vf.offset, vf.fetch_slot, vf.is_signed,
                                 vf.is_normalized, vf.signed_rf_mode)) {
    const std::uint32_t stride_elems = static_cast<std::uint32_t>(vf.stride) / 3U;
    const std::int32_t offset_elems = vf.offset / 3;
    // VGT_INDX_OFFSET (sys.vfetch_base_vertex) is applied once in the VS prologue (r[0].x).
    if (vf.uses_latched_vidx) {
      out << ip << std::format("int {0}_vidx = vfetch_latched_vidx;\n", var);
    } else {
      out << ip
          << std::format("int {0}_vidx = int({1});\n", var,
                         vf.is_index_rounded ? std::format("round({})", src_expr) : src_expr);
      if (!vf.is_mini_fetch) {
        out << ip << std::format("vfetch_latched_vidx = {0}_vidx;\n", var);
      }
    }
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
    if (vf.uses_latched_vidx) {
      out << ip << std::format("int {0}_vidx = vfetch_latched_vidx;\n", var);
    } else {
      out << ip
          << std::format("int {0}_vidx = int({1});\n", var,
                         vf.is_index_rounded ? std::format("round({})", src_expr) : src_expr);
      if (!vf.is_mini_fetch) {
        out << ip << std::format("vfetch_latched_vidx = {0}_vidx;\n", var);
      }
    }
    out << ip
        << std::format("uint {0}_word = ({0}_fc.x >> 2u) + uint(max(0, {0}_vidx * {1} + ({2})));\n",
                       var, static_cast<std::int32_t>(vf.stride), vf.offset);
    out << ip << std::format("uint {0}_end = {0}_fc.y >> 30u;\n", var);

    const char* s_flag = vf.is_signed ? "true" : "false";
    const char* n_flag = vf.is_normalized ? "true" : "false";
    const char* rf_tail = (vf.is_signed && vf.is_normalized && vf.signed_rf_mode) ? ", true" : "";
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
        call = std::format("xenos_vfetch_8_8_8_8(guest_ram, {0}_word, {0}_end, {1}, {2}{3})", var,
                           s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k2_10_10_10:
        call = std::format("xenos_vfetch_2_10_10_10(guest_ram, {0}_word, {0}_end, {1}, {2}{3})",
                           var, s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k16_16:
        call = std::format("xenos_vfetch_16_16(guest_ram, {0}_word, {0}_end, {1}, {2}{3})", var,
                           s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k16_16_16_16:
        call = std::format("xenos_vfetch_16_16_16_16(guest_ram, {0}_word, {0}_end, {1}, {2}{3})",
                           var, s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k10_11_11:
        call = std::format("xenos_vfetch_10_11_11(guest_ram, {0}_word, {0}_end, {1}, {2}{3})", var,
                           s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k11_11_10:
        call = std::format("xenos_vfetch_11_11_10(guest_ram, {0}_word, {0}_end, {1}, {2}{3})", var,
                           s_flag, n_flag, rf_tail);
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
        call = std::format("xenos_vfetch_8_8_8_8(guest_ram, {0}_word, {0}_end, {1}, {2}{3})", var,
                           s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k16:
        call = std::format("xenos_vfetch_16_16(guest_ram, {0}_word, {0}_end, {1}, {2}{3})", var,
                           s_flag, n_flag, rf_tail);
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
      coord_expr = std::format("xenos_cube_face_uv_to_dir({}, {}, {})", cx, cy, cz);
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
    const std::uint32_t dim_count = (eff_dim == TextureDimension::k1D)   ? 1U
                                    : (eff_dim == TextureDimension::k2D) ? 2U
                                    : (eff_dim == TextureDimension::k3D) ? 3U
                                                                         : 0U;
    out << ip
        << std::format(
               "float4 {} = float4(xenos_border_color_frac(fetch_consts, {}u, float3({}, {}, {}), "
               "{}u, {}));\n",
               var, tf.fetch_slot & 31U, cx, (dim_count >= 2U) ? cy : std::string("0.0f"),
               (dim_count >= 3U) ? cz : std::string("0.0f"), dim_count,
               tf.unnormalized_coords ? "true" : "false");
  } else {
    // Standard texture sample (kTextureFetch).
    // Note: MSL texture1d has no mip levels or texel offsets, so extra_args stays empty for 1D.
    const std::uint32_t tex_slot_idx = tf.fetch_slot & 31U;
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
        if (tf.lod_bias != 0) {
          const float bias_val = static_cast<float>(tf.lod_bias) / 16.0F;
          extra_args = std::format(", level(tex_reg_lod + {})", FormatFloat(bias_val));
        } else {
          extra_args = ", level(tex_reg_lod)";
        }
      } else if (!is_pixel || !tf.use_computed_lod) {
        // Vertex shaders and non-computed-LOD fetches require explicit level() in MSL 4.1.
        const float bias_val = static_cast<float>(tf.lod_bias) / 16.0F;
        extra_args = std::format(", level({})", FormatFloat(std::max(0.0F, bias_val)));
      } else if (tf.lod_bias != 0) {
        const float bias_val = static_cast<float>(tf.lod_bias) / 16.0F;
        extra_args = std::format(", bias({} + xenos_sampler_lod_bias(fetch_consts, {}u))",
                                 FormatFloat(bias_val), tex_slot_idx);
      } else {
        extra_args = std::format(", bias(xenos_sampler_lod_bias(fetch_consts, {}u))", tex_slot_idx);
      }

      // Xenos R500 tfetch offset_{x,y,z} is signed 4.1 fixed-point in HALF-TEXELS (e.g. +1 = +0.5
      // texels for 3D LUT centering or shadow PCF). Use Metal's native int2/int3 texel offset
      // fast-path when all axes are even integers inside [-8, 7]; otherwise fold exact fractional
      // half-texel offsets directly into the sample coordinate below.
      const bool has_offset = (tf.offset_x != 0 || tf.offset_y != 0 || tf.offset_z != 0);
      const bool native_int_offset_ok =
          (eff_dim == TextureDimension::k2D || eff_dim == TextureDimension::k3D) &&
          ((tf.offset_x % 2) == 0) && ((tf.offset_y % 2) == 0) && ((tf.offset_z % 2) == 0) &&
          tf.offset_x >= -16 && tf.offset_x <= 14 && tf.offset_y >= -16 && tf.offset_y <= 14 &&
          tf.offset_z >= -16 && tf.offset_z <= 14;
      if (has_offset && native_int_offset_ok) {
        const int ox = static_cast<int>(tf.offset_x) / 2;
        const int oy = static_cast<int>(tf.offset_y) / 2;
        const int oz = static_cast<int>(tf.offset_z) / 2;
        if (eff_dim == TextureDimension::k2D) {
          extra_args += std::format(", int2({}, {})", ox, oy);
        } else if (eff_dim == TextureDimension::k3D) {
          extra_args += std::format(", int3({}, {}, {})", ox, oy, oz);
        }
      }
    }

    const bool has_any_offset = (tf.offset_x != 0 || tf.offset_y != 0 || tf.offset_z != 0);
    const bool use_native_int_off =
        (eff_dim == TextureDimension::k2D || eff_dim == TextureDimension::k3D) &&
        ((tf.offset_x % 2) == 0) && ((tf.offset_y % 2) == 0) && ((tf.offset_z % 2) == 0) &&
        tf.offset_x >= -16 && tf.offset_x <= 14 && tf.offset_y >= -16 && tf.offset_y <= 14 &&
        tf.offset_z >= -16 && tf.offset_z <= 14;
    const bool fold_frac_offset = has_any_offset && !use_native_int_off;
    auto apply_axis_offset = [&](const std::string& coord, std::int8_t half_texels,
                                 const char* dim_getter) -> std::string {
      if (!fold_frac_offset || half_texels == 0) {
        return coord;
      }
      const float texel_off = static_cast<float>(half_texels) * 0.5F;
      if (tf.unnormalized_coords) {
        return std::format("({} + {})", coord, FormatFloat(texel_off));
      }
      return std::format("({} + ({} / max(float({}.{}()), 1.0f)))", coord, FormatFloat(texel_off),
                         tex, dim_getter);
    };

    const std::string eff_cx = apply_axis_offset(cx, tf.offset_x, "get_width");
    const std::string eff_cy = apply_axis_offset(cy, tf.offset_y, "get_height");
    const std::string eff_cz = apply_axis_offset(cz, tf.offset_z, "get_depth");

    std::string sample_coord = coord_expr;
    const bool force_xy_point =
        (tf.mag_filter == TextureFilter::kPoint && tf.min_filter == TextureFilter::kPoint);
    if (tf.unnormalized_coords) {
      if (fold_frac_offset) {
        if (eff_dim == TextureDimension::k1D) {
          sample_coord = std::format("({}) / max(float({}.get_width()), 1.0f)", eff_cx, tex);
        } else if (eff_dim == TextureDimension::k2D) {
          sample_coord = std::format(
              "(float2({0}, {1})) / max(float2(float({2}.get_width()), float({2}.get_height())), "
              "float2(1.0f))",
              eff_cx, eff_cy, tex);
        } else if (eff_dim == TextureDimension::k3D) {
          sample_coord = std::format(
              "(float3({0}, {1}, {2})) / max(float3(float({3}.get_width()), "
              "float({3}.get_height()), float({3}.get_depth())), float3(1.0f))",
              eff_cx, eff_cy, eff_cz, tex);
        }
      }
    } else {
      if (eff_dim == TextureDimension::k1D && fold_frac_offset) {
        sample_coord = eff_cx;
      } else if (eff_dim == TextureDimension::k2D && (force_xy_point || fold_frac_offset)) {
        const std::string sx =
            force_xy_point ? std::format("xenos_snap_axis_point({}, {}.get_width())", eff_cx, tex)
                           : eff_cx;
        const std::string sy =
            force_xy_point ? std::format("xenos_snap_axis_point({}, {}.get_height())", eff_cy, tex)
                           : eff_cy;
        sample_coord = std::format("float2({}, {})", sx, sy);
      } else if (eff_dim == TextureDimension::k3D) {
        const std::string sx =
            force_xy_point ? std::format("xenos_snap_axis_point({}, {}.get_width())", eff_cx, tex)
                           : eff_cx;
        const std::string sy =
            force_xy_point ? std::format("xenos_snap_axis_point({}, {}.get_height())", eff_cy, tex)
                           : eff_cy;
        std::string sz = eff_cz;
        if (tf.vol_mag_filter == TextureFilter::kPoint &&
            tf.vol_min_filter == TextureFilter::kPoint) {
          sz = std::format("xenos_snap_axis_point({}, {}.get_depth())", eff_cz, tex);
        } else if (tf.vol_mag_filter == TextureFilter::kUseFetchConst &&
                   tf.vol_min_filter == TextureFilter::kUseFetchConst) {
          sz = std::format("xenos_vol_z_coord(fetch_consts, {}u, {}, {}.get_depth())", tex_slot_idx,
                           eff_cz, tex);
        }
        sample_coord = std::format("float3({}, {}, {})", sx, sy, sz);
      }
    }

    out << ip
        << std::format("float4 {} = {}.sample({}, {}{});\n", var, tex, smp, sample_coord,
                       extra_args);
    out << ip << "{\n";
    out << ip
        << std::format(
               "  const uint tex_bias_mask = (fetch_consts.texture_fetch[{}u].z >> 12u) & 0xFu;\n",
               tex_slot_idx);
    out << ip << "  if (tex_bias_mask != 0u) {\n";
    out << ip
        << std::format("    if ((tex_bias_mask & 1u) != 0u) {{ {0}.x = {0}.x * 2.0f - 1.0f; }}\n",
                       var);
    out << ip
        << std::format("    if ((tex_bias_mask & 2u) != 0u) {{ {0}.y = {0}.y * 2.0f - 1.0f; }}\n",
                       var);
    out << ip
        << std::format("    if ((tex_bias_mask & 4u) != 0u) {{ {0}.z = {0}.z * 2.0f - 1.0f; }}\n",
                       var);
    out << ip
        << std::format("    if ((tex_bias_mask & 8u) != 0u) {{ {0}.w = {0}.w * 2.0f - 1.0f; }}\n",
                       var);
    out << ip << "  }\n";
    out << ip << "}\n";
    out << ip
        << std::format(
               "if ((((sys.texture_pwl_gamma_mask >> {0}u) & 1u) != 0u) || "
               "((fetch_consts.texture_fetch[{0}u].w & 0x80000000u) != 0u)) {{\n",
               tex_slot_idx);
    out << ip << std::format("  {0}.rgb = xenos_pwl_decode_rgb({0}.rgb);\n", var);
    out << ip << "}\n";
    out << ip << "{\n";
    out << ip
        << std::format("  const int tex_ea = int(fetch_consts.texture_fetch[{}u].z << 9u) >> 26;\n",
                       tex_slot_idx);
    out << ip << std::format("  if (tex_ea != 0) {{ {0} = ldexp({0}, int4(tex_ea)); }}\n", var);
    out << ip << "}\n";
  }

  const std::string dst_expr =
      FormatGprIndex(tf.dst_reg, tf.dst_reg_am, RelativeRegister::kAddressA0, ctx.gpr_array_size);
  EmitFetchSwizzleAssign(dst_expr, var, tf.dst_swizzle, tf.dst_write_mask, out, inner);

  if (tf.pred_select) {
    out << pad << "}\n";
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
                     "sys.edram_format_flags, sys.blend_constant));\n",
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
                     "sys.edram_format_flags, sys.blend_constant));\n",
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
                     "sys.edram_format_flags, sys.blend_constant));\n",
                     i, src1_expr);
        } else {
          out << pad << std::format("out.color{0} = xenos_clamp_16expand(out.color{0});\n", i);
        }
      }
    }
    out << pad << "return out;\n";
  }
}

void EmitBlock(const ShaderBlock& block, EmitterContext& ctx, std::ostringstream& out,
               std::uint32_t indent, bool inside_subroutine, std::uint32_t saved_al_depth = 0U) {
  const std::string pad = Indent(indent);
  std::optional<std::uint32_t> snapshot_p0_slot;
  std::string snapshot_p0_var;

  for (std::size_t stmt_idx = 0U; stmt_idx < block.stmts.size(); ++stmt_idx) {
    const auto& stmt = block.stmts[stmt_idx];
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
        const bool mutates_p0 = (alu.has_vector && IsAluVectorPredPush(alu.vector_opc)) ||
                                (alu.has_scalar && IsAluScalarPredOp(alu.scalar_opc));
        bool paired_predicated_side_effect = false;
        if (mutates_p0) {
          for (std::size_t next_idx = stmt_idx + 1U; next_idx < block.stmts.size(); ++next_idx) {
            const auto& next_stmt = block.stmts[next_idx];
            if (next_stmt.kind == ShaderStmtKind::kExport &&
                next_stmt.export_stmt.slot_index == alu.slot_index) {
              if (next_stmt.export_stmt.pred_select == AluPredicateSelect::kEqual ||
                  next_stmt.export_stmt.pred_select == AluPredicateSelect::kNotEqual) {
                paired_predicated_side_effect = true;
              }
            } else if (next_stmt.kind == ShaderStmtKind::kKill &&
                       next_stmt.kill.slot_index == alu.slot_index) {
              if (next_stmt.kill.pred_select == AluPredicateSelect::kEqual ||
                  next_stmt.kill.pred_select == AluPredicateSelect::kNotEqual) {
                paired_predicated_side_effect = true;
              }
            } else {
              break;
            }
          }
        }
        if (paired_predicated_side_effect) {
          snapshot_p0_slot = alu.slot_index;
          snapshot_p0_var = std::format("slot_p0_{}_{}", alu.slot_index, stmt_idx);
          out << pad << std::format("const bool {} = p0;\n", snapshot_p0_var);
        } else {
          snapshot_p0_slot.reset();
          snapshot_p0_var.clear();
        }

        // Evaluate BOTH vector and scalar expressions before committing a0/p0/pv/ps/GPR writes
        // (preserving simultaneous dual-issue read-before-write semantics).
        std::optional<std::string> vec_pending_a0;
        std::optional<std::string> vec_pending_p0;
        std::optional<std::string> sca_pending_a0;
        std::optional<std::string> sca_pending_p0;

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
            EmitVectorAluExpr(alu, ctx, out, commit_indent, false, vec_pending_a0, vec_pending_p0);
          }
          if (alu.has_scalar) {
            EmitScalarAluExpr(alu, ctx, out, commit_indent, false, sca_pending_a0, sca_pending_p0);
          }
        } else {
          if (alu.has_vector) {
            EmitVectorAluExpr(alu, ctx, out, indent, true, vec_pending_a0, vec_pending_p0);
          }
          if (alu.has_scalar) {
            EmitScalarAluExpr(alu, ctx, out, indent, true, sca_pending_a0, sca_pending_p0);
          }
        }
        const std::string cpad = Indent(commit_indent);

        if (vec_pending_a0.has_value()) {
          out << cpad << std::format("a0 = {};\n", *vec_pending_a0);
        }
        if (sca_pending_a0.has_value()) {
          out << cpad << std::format("a0 = {};\n", *sca_pending_a0);
        }
        if (vec_pending_p0.has_value()) {
          out << cpad << std::format("p0 = ({});\n", *vec_pending_p0);
        }
        if (sca_pending_p0.has_value()) {
          out << cpad << std::format("p0 = ({});\n", *sca_pending_p0);
        }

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
        snapshot_p0_slot.reset();
        EmitVFetchStmt(stmt.vfetch, ctx, out, indent);
        break;

      case ShaderStmtKind::kTFetch:
        snapshot_p0_slot.reset();
        EmitTFetchStmt(stmt.tfetch, ctx, out, indent);
        break;

      case ShaderStmtKind::kExport: {
        const auto& ex = stmt.export_stmt;
        const bool predicated = ex.pred_select == AluPredicateSelect::kEqual ||
                                ex.pred_select == AluPredicateSelect::kNotEqual;
        const std::string pred_expr =
            (snapshot_p0_slot.has_value() && *snapshot_p0_slot == ex.slot_index)
                ? snapshot_p0_var
                : std::string("p0");
        std::uint32_t inner = indent;
        if (predicated) {
          out << pad << std::format("if ({}{}) {{\n", ex.pred_condition ? "" : "!", pred_expr);
          ++inner;
        }
        const std::string ip = Indent(inner);
        const bool is_const_zero = (ex.source_ssa_id == export_const_zero_ssa_id);
        const bool is_const_one = (ex.source_ssa_id == export_const_one_ssa_id);
        const bool scalar_src = ex.is_scalar_source || is_const_zero || is_const_one;
        const std::string src =
            is_const_zero
                ? std::string("0.0f")
                : (is_const_one ? std::string("1.0f")
                                : (ex.is_scalar_source ? std::format("s_{}", ex.source_ssa_id)
                                                       : std::format("v_{}", ex.source_ssa_id)));

        switch (ex.target) {
          case IrExportTarget::kPosition:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              if (scalar_src) {
                EmitMaskedAssignScalar("out.position", src, ex.write_mask, out, inner);
              } else {
                EmitMaskedAssignVector("out.position", src, ex.write_mask, out, inner);
              }
            }
            break;
          case IrExportTarget::kPointSize:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              out << ip << std::format("out.point_size = {};\n", scalar_src ? src : (src + ".x"));
            }
            break;
          case IrExportTarget::kInterpolator:
            if (ctx.module.shader_type == ShaderType::kVertex) {
              const std::string dst = std::format("out.interp{}", ex.target_index);
              if (scalar_src) {
                EmitMaskedAssignScalar(dst, src, ex.write_mask, out, inner);
              } else {
                EmitMaskedAssignVector(dst, src, ex.write_mask, out, inner);
              }
            }
            break;
          case IrExportTarget::kColor:
            if (ctx.module.shader_type == ShaderType::kPixel) {
              std::string dst;
              if (ctx.dual_source_prog) {
                if (ex.target_index == 0U) {
                  dst = "out.color0";
                } else if (ex.target_index == 1U) {
                  dst = "dual_src1";
                }
              } else if (ctx.dual_source_hw) {
                if (ex.target_index <= 1U) {
                  dst = std::format("out.color{}", ex.target_index);
                }
              } else if (ctx.rov_mode ||
                         ((ctx.active_color_mask & (1U << ex.target_index)) != 0U)) {
                dst = std::format("out.color{}", ex.target_index);
              }
              if (!dst.empty()) {
                if (scalar_src) {
                  EmitMaskedAssignScalar(dst, src, ex.write_mask, out, inner);
                } else {
                  EmitMaskedAssignVector(dst, src, ex.write_mask, out, inner);
                }
                if (ctx.rov_mode && ex.target_index < max_color_targets) {
                  out << ip
                      << std::format("out.color_written_mask |= {}u;\n", (1U << ex.target_index));
                }
              }
            }
            break;
          case IrExportTarget::kDepth:
            if (ctx.module.shader_type == ShaderType::kPixel) {
              std::string depth_val = src;
              if (!scalar_src) {
                const char* lane = ".x";
                if ((ex.write_mask & 0x1U) != 0U) {
                  lane = ".x";
                } else if ((ex.write_mask & 0x2U) != 0U) {
                  lane = ".y";
                } else if ((ex.write_mask & 0x4U) != 0U) {
                  lane = ".z";
                } else if ((ex.write_mask & 0x8U) != 0U) {
                  lane = ".w";
                }
                depth_val = src + lane;
              }
              out << ip << std::format("out.depth = {};\n", depth_val);
              if (ctx.rov_mode) {
                out << ip << "out.writes_depth = true;\n";
              }
            }
            break;
          case IrExportTarget::kMemExportAddr:
            if (ctx.memexport_active) {
              const std::uint32_t me_indent = ctx.ps_memexport_guard ? (inner + 1U) : inner;
              const std::string me_ip = Indent(me_indent);
              if (ctx.ps_memexport_guard) {
                out << ip << "if (!memexport_killed) {\n";
              }
              out << me_ip << "if (memexport_addr_valid && memexport_written_mask != 0u) {\n";
              if (ctx.ps_memexport_guard) {
                out << me_ip
                    << "  xenos_ps_memexport_stage(guest_ram, fetch_consts, memexport_ps_q, "
                       "memexport_addr,\n";
                out << me_ip
                    << "                           memexport_addr_valid, memexport_stream_idx, "
                       "memexport_data,\n";
                out << me_ip << "                           memexport_written_mask);\n";
              } else {
                out << me_ip
                    << "  xenos_memexport_flush(guest_ram, fetch_consts, memexport_addr, "
                       "memexport_addr_valid,\n";
                out << me_ip
                    << "                        memexport_stream_idx, memexport_data, "
                       "memexport_written_mask);\n";
              }
              out << me_ip << "}\n";
              out << me_ip
                  << std::format("memexport_addr = as_type<uint4>({});\n",
                                 scalar_src ? std::format("float4({})", src) : src);
              out << me_ip << "memexport_addr_valid = true;\n";
              out << me_ip
                  << std::format("memexport_stream_idx = {}u;\n",
                                 ex.memexport_stream_index & (max_memexport_streams - 1U));
              if (ctx.ps_memexport_guard) {
                out << ip << "}\n";
              }
            } else if (ctx.options.emit_debug_comments) {
              out << ip << "// memexport eA suppressed (enable_memexport == false)\n";
            }
            break;
          case IrExportTarget::kMemExportData: {
            if (ctx.memexport_active) {
              const std::uint32_t me_indent = ctx.ps_memexport_guard ? (inner + 1U) : inner;
              const std::string me_ip = Indent(me_indent);
              if (ctx.ps_memexport_guard) {
                out << ip << "if (!memexport_killed) {\n";
              }
              const std::uint32_t em_idx =
                  std::min<std::uint32_t>(ex.target_index, max_memexport_data_regs - 1U);
              const std::string dst = std::format("memexport_data[{}u]", em_idx);
              if (scalar_src) {
                EmitMaskedAssignScalar(dst, src, ex.write_mask, out, me_indent);
              } else {
                EmitMaskedAssignVector(dst, src, ex.write_mask, out, me_indent);
              }
              out << me_ip << std::format("memexport_written_mask |= {}u;\n", (1U << em_idx));
              if (ctx.ps_memexport_guard) {
                out << ip << "}\n";
              }
            } else if (ctx.options.emit_debug_comments) {
              out << ip << "// memexport eM suppressed (enable_memexport == false)\n";
            }
            break;
          }
          case IrExportTarget::kMemExportCommit: {
            if (ctx.memexport_active) {
              if (ctx.ps_memexport_guard) {
                out << ip << "if (!memexport_killed) {\n";
                out << ip
                    << "  xenos_ps_memexport_stage(guest_ram, fetch_consts, memexport_ps_q, "
                       "memexport_addr,\n";
                out << ip
                    << "                           memexport_addr_valid, memexport_stream_idx, "
                       "memexport_data,\n";
                out << ip << "                           memexport_written_mask);\n";
                out << ip << "}\n";
              } else {
                out << ip
                    << "xenos_memexport_flush(guest_ram, fetch_consts, memexport_addr, "
                       "memexport_addr_valid,\n";
                out << ip
                    << "                      memexport_stream_idx, memexport_data, "
                       "memexport_written_mask);\n";
              }
            }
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
        const std::string pred_expr =
            (snapshot_p0_slot.has_value() && *snapshot_p0_slot == k.slot_index) ? snapshot_p0_var
                                                                                : std::string("p0");
        const std::string cond = k.is_scalar ? std::format("(s_{} != 0.0f)", k.source_ssa_id)
                                             : std::format("any(v_{} != 0.0f)", k.source_ssa_id);
        const char* kill_action =
            ctx.rov_mode ? (ctx.ps_memexport_guard
                                ? "memexport_killed = true; memexport_ps_q.count = 0u; "
                                  "memexport_addr_valid = false; memexport_written_mask = 0u; "
                                  "out.killed = true; discard_fragment(); return;"
                                : "out.killed = true; discard_fragment(); return;")
                         : (ctx.ps_memexport_guard
                                ? "memexport_killed = true; memexport_ps_q.count = 0u; "
                                  "memexport_addr_valid = false; memexport_written_mask = 0u; "
                                  "discard_fragment();"
                                : "discard_fragment();");
        if (predicated) {
          out << pad
              << std::format("if ({}{} && {}) {{ {} }}\n", k.pred_condition ? "" : "!", pred_expr,
                             cond, kill_action);
        } else {
          out << pad << std::format("if ({}) {{ {} }}\n", cond, kill_action);
        }
        break;
      }

      case ShaderStmtKind::kIf: {
        snapshot_p0_slot.reset();
        const auto& i = stmt.if_stmt;
        std::string cond;
        if (i.is_predicated) {
          cond = i.expected_condition ? "p0" : "!p0";
        } else {
          const std::string bc = std::format("xenos_bool_const(sys, {}u)", i.bool_addr);
          cond = i.expected_condition ? bc : std::format("!{}", bc);
        }
        out << pad << std::format("if ({}) {{\n", cond);
        EmitBlock(i.then_stmts, ctx, out, indent + 1U, inside_subroutine, saved_al_depth);
        if (!i.else_stmts.stmts.empty()) {
          out << pad << "} else {\n";
          EmitBlock(i.else_stmts, ctx, out, indent + 1U, inside_subroutine, saved_al_depth);
        }
        out << pad << "}\n";
        break;
      }

      case ShaderStmtKind::kLoop: {
        snapshot_p0_slot.reset();
        const auto& l = stmt.loop_stmt;
        const std::uint32_t lc_idx = l.loop_const_index & (max_loop_constants - 1U);
        out << pad << "{\n";
        const std::string ip = Indent(indent + 1U);
        out << ip << std::format("uint loop_ctrl = sys.loop_constants[{}u];\n", lc_idx);
        out << ip << "uint loop_count = loop_ctrl & 0xFFu;\n";
        if (!l.is_repeat) {
          out << ip << "int loop_start = int((loop_ctrl >> 8u) & 0xFFu);\n";
          out << ip << "int loop_step = int(char((loop_ctrl >> 16u) & 0xFFu));\n";
          out << ip << std::format("int saved_aL_{} = aL;\n", saved_al_depth);
        }
        out << ip << "for (uint loop_iter = 0u; loop_iter < loop_count; ++loop_iter) {\n";
        if (!l.is_repeat) {
          out << Indent(indent + 2U) << "aL = loop_start + int(loop_iter) * loop_step;\n";
        }
        EmitBlock(l.body, ctx, out, indent + 2U, inside_subroutine,
                  l.is_repeat ? saved_al_depth : (saved_al_depth + 1U));
        if (l.has_predicated_break) {
          out << Indent(indent + 2U)
              << std::format("if ({}p0) {{ break; }}\n", l.break_condition ? "" : "!");
        }
        out << ip << "}\n";
        if (!l.is_repeat) {
          out << ip << std::format("aL = saved_aL_{};\n", saved_al_depth);
        }
        out << pad << "}\n";
        break;
      }

      case ShaderStmtKind::kCall: {
        snapshot_p0_slot.reset();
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
        if (ctx.rov_mode) {
          out << pad << "if (out.killed) { return; }\n";
        }
        break;
      }

      case ShaderStmtKind::kReturn:
        snapshot_p0_slot.reset();
        if (inside_subroutine) {
          if (saved_al_depth > 0U) {
            out << pad << "aL = saved_aL_0;\n";
          }
          out << pad << "return;\n";
        }
        break;

      case ShaderStmtKind::kBreak:
        snapshot_p0_slot.reset();
        out << pad << "break;\n";
        break;

      case ShaderStmtKind::kContinue:
        snapshot_p0_slot.reset();
        out << pad << "continue;\n";
        break;

      case ShaderStmtKind::kEndShader:
        snapshot_p0_slot.reset();
        if (inside_subroutine) {
          if (saved_al_depth > 0U) {
            out << pad << "aL = saved_aL_0;\n";
          }
          out << pad << "return;\n";
        } else {
          EmitShaderEpilogue(ctx, out, indent, true);
        }
        break;

      case ShaderStmtKind::kCfStateMachine: {
        snapshot_p0_slot.reset();
        const auto& sm = stmt.cf_state_machine;
        bool has_loops = false;
        for (const auto& cf_case : sm.cases) {
          if (cf_case.is_loop_start || cf_case.is_loop_end) {
            has_loops = true;
            break;
          }
        }
        out << pad << "{\n";
        const std::string ip = Indent(indent + 1U);
        const std::string cp = Indent(indent + 2U);
        const std::string bp = Indent(indent + 3U);
        out << ip << std::format("uint cf_pc = {}u;\n", sm.entry_cf_index);
        out << ip << "uint cf_guard = 0u;\n";
        if (has_loops) {
          out << ip << "uint cf_loop_rem[4] = { 0u, 0u, 0u, 0u };\n";
          out << ip << "int cf_loop_step[4] = { 0, 0, 0, 0 };\n";
          out << ip << "int cf_loop_saved_al[4] = { 0, 0, 0, 0 };\n";
          out << ip << "bool cf_loop_is_repeat[4] = { false, false, false, false };\n";
          out << ip << "uint cf_loop_depth = 0u;\n";
        }
        out << ip
            << std::format("while (cf_pc != {}u && cf_guard++ < 65536u) {{\n", sm.exit_cf_index);
        out << cp << "switch (cf_pc) {\n";
        for (const auto& cf_case : sm.cases) {
          out << cp << std::format("  case {}u: {{\n", cf_case.cf_index);
          EmitBlock(cf_case.body, ctx, out, indent + 4U, inside_subroutine, saved_al_depth);
          if (cf_case.ends_shader) {
            if (inside_subroutine) {
              if (has_loops) {
                out << bp << "  if (cf_loop_depth > 0u) { aL = cf_loop_saved_al[0]; }\n";
              }
              if (saved_al_depth > 0U) {
                out << bp << "  aL = saved_aL_0;\n";
              }
              out << bp << "  return;\n";
            } else {
              EmitShaderEpilogue(ctx, out, indent + 4U, true);
            }
          } else if (cf_case.returns_subroutine) {
            if (inside_subroutine) {
              if (has_loops) {
                out << bp << "  if (cf_loop_depth > 0u) { aL = cf_loop_saved_al[0]; }\n";
              }
              if (saved_al_depth > 0U) {
                out << bp << "  aL = saved_aL_0;\n";
              }
              out << bp << "  return;\n";
            } else {
              out << bp << std::format("  cf_pc = {}u;\n", sm.exit_cf_index);
              out << bp << "  break;\n";
            }
          } else if (cf_case.has_jump) {
            if (cf_case.jump.is_unconditional) {
              out << bp << std::format("  cf_pc = {}u;\n", cf_case.jump.target_cf_index);
            } else {
              std::string jcond;
              if (cf_case.jump.is_predicated) {
                jcond = cf_case.jump.expected_condition ? "p0" : "!p0";
              } else {
                const std::string bc =
                    std::format("xenos_bool_const(sys, {}u)", cf_case.jump.bool_addr);
                jcond = cf_case.jump.expected_condition ? bc : std::format("!{}", bc);
              }
              out << bp
                  << std::format("  cf_pc = ({}) ? {}u : {}u;\n", jcond,
                                 cf_case.jump.target_cf_index, cf_case.next_cf_index);
            }
            out << bp << "  break;\n";
          } else if (cf_case.is_loop_start) {
            const std::uint32_t lc_idx = cf_case.loop_const_index & (max_loop_constants - 1U);
            const std::uint32_t skip_pc = (cf_case.loop_pair_cf_index < sm.exit_cf_index)
                                              ? (cf_case.loop_pair_cf_index + 1U)
                                              : sm.exit_cf_index;
            out << bp << std::format("  uint lc = sys.loop_constants[{}u];\n", lc_idx);
            out << bp << "  uint lcnt = lc & 0xFFu;\n";
            out << bp << std::format("  if (lcnt == 0u) {{ cf_pc = {}u; break; }}\n", skip_pc);
            out << bp << "  if (cf_loop_depth < 4u) {\n";
            out << bp << "    cf_loop_rem[cf_loop_depth] = lcnt;\n";
            out << bp << "    cf_loop_step[cf_loop_depth] = int(char((lc >> 16u) & 0xFFu));\n";
            out << bp << "    cf_loop_saved_al[cf_loop_depth] = aL;\n";
            out << bp
                << std::format("    cf_loop_is_repeat[cf_loop_depth] = {};\n",
                               cf_case.loop_is_repeat ? "true" : "false");
            if (!cf_case.loop_is_repeat) {
              out << bp << "    aL = int((lc >> 8u) & 0xFFu);\n";
            }
            out << bp << "    ++cf_loop_depth;\n";
            out << bp << "  }\n";
            out << bp << std::format("  cf_pc = {}u;\n", cf_case.next_cf_index);
            out << bp << "  break;\n";
          } else if (cf_case.is_loop_end) {
            out << bp << "  if (cf_loop_depth > 0u) {\n";
            if (cf_case.loop_has_predicated_break) {
              out << bp
                  << std::format("    bool lbrk = {}p0;\n",
                                 cf_case.loop_break_condition ? "" : "!");
            } else {
              out << bp << "    bool lbrk = false;\n";
            }
            out << bp << "    if (!lbrk && cf_loop_rem[cf_loop_depth - 1u] > 1u) {\n";
            out << bp << "      --cf_loop_rem[cf_loop_depth - 1u];\n";
            out << bp << "      if (!cf_loop_is_repeat[cf_loop_depth - 1u]) {\n";
            out << bp << "        aL += cf_loop_step[cf_loop_depth - 1u];\n";
            out << bp << "      }\n";
            out << bp << std::format("      cf_pc = {}u;\n", cf_case.loop_pair_cf_index + 1U);
            out << bp << "      break;\n";
            out << bp << "    }\n";
            out << bp << "    --cf_loop_depth;\n";
            out << bp << "    if (!cf_loop_is_repeat[cf_loop_depth]) {\n";
            out << bp << "      aL = cf_loop_saved_al[cf_loop_depth];\n";
            out << bp << "    }\n";
            out << bp << "  }\n";
            out << bp << std::format("  cf_pc = {}u;\n", cf_case.next_cf_index);
            out << bp << "  break;\n";
          } else {
            out << bp << std::format("  cf_pc = {}u;\n", cf_case.next_cf_index);
            out << bp << "  break;\n";
          }
          out << cp << "  }\n";
        }
        out << cp << std::format("  default: cf_pc = {}u; break;\n", sm.exit_cf_index);
        out << cp << "}\n";
        out << ip << "}\n";
        out << pad << "}\n";
        break;
      }
    }
  }
}

void EmitMeshCallableHelpers(std::ostringstream& out, bool emit_ucp) {
  out << "struct XelloMeshDrawParams {\n";
  out << "  uint primitive_kind;\n";
  out << "  uint flags;\n";
  out << "  uint index_base_bytes;\n";
  out << "  uint index_endian;\n";
  out << "  uint index_count;\n";
  out << "  uint primitive_count;\n";
  out << "  uint reset_index;\n";
  out << "  uint padding0;\n";
  out << "  float2 point_size_px;\n";
  out << "  float2 point_minmax_px;\n";
  out << "  float2 viewport_size_px;\n";
  out << "  uint2 padding1;\n";
  out << "};\n\n";

  out << "inline uint xenos_mesh_swap_u32(uint v, uint endian) {\n";
  out << "  const uint e = endian & 3u;\n";
  out << "  if (e == 2u) {\n";
  out << "    return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) |\n";
  out << "           ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);\n";
  out << "  }\n";
  out << "  if (e == 1u) {\n";
  out << "    return ((v & 0x00FF00FFu) << 8u) | ((v & 0xFF00FF00u) >> 8u);\n";
  out << "  }\n";
  out << "  if (e == 3u) {\n";
  out << "    return (v << 16u) | (v >> 16u);\n";
  out << "  }\n";
  out << "  return v;\n";
  out << "}\n\n";

  out << "inline uint xenos_mesh_fetch_index(device const uint* ram,\n";
  out << "                                   device const uint* imm_indices,\n";
  out << "                                   constant XelloMeshDrawParams& mp,\n";
  out << "                                   uint elem_idx) {\n";
  out << "  const bool use_imm = (mp.flags & 8u) != 0u;\n";
  out << "  device const uint* src = use_imm ? imm_indices : ram;\n";
  out << "  if ((mp.flags & 2u) != 0u) {\n";
  out << "    const uint raw_off = mp.index_base_bytes + elem_idx * 4u;\n";
  out << "    const uint byte_off = use_imm ? raw_off : (raw_off & 0x1FFFFFFFu);\n";
  out << "    const uint word_idx = use_imm ? (byte_off >> 2u) : ((byte_off >> 2u) & "
         "0x07FFFFFFu);\n";
  out << "    return xenos_mesh_swap_u32(src[word_idx], mp.index_endian);\n";
  out << "  }\n";
  out << "  const uint raw_off = mp.index_base_bytes + elem_idx * 2u;\n";
  out << "  const uint masked_off = use_imm ? raw_off : (raw_off & 0x1FFFFFFFu);\n";
  out << "  const uint e = mp.index_endian & 3u;\n";
  out << "  const uint byte_off = (e == 2u || e == 3u) ? (masked_off ^ 2u) : masked_off;\n";
  out << "  const uint word_idx = use_imm ? (byte_off >> 2u) : ((byte_off >> 2u) & 0x07FFFFFFu);\n";
  out << "  const uint raw_word = src[word_idx];\n";
  out << "  const uint shift = ((byte_off & 2u) != 0u) ? 16u : 0u;\n";
  out << "  const uint v16 = (raw_word >> shift) & 0xFFFFu;\n";
  out << "  if (e == 1u || e == 2u) {\n";
  out << "    return ((v16 >> 8u) | ((v16 & 0xFFu) << 8u)) & 0xFFFFu;\n";
  out << "  }\n";
  out << "  return v16;\n";
  out << "}\n\n";

  out << "inline float2 xenos_mesh_clip_to_ndc2(float4 c) {\n";
  out << "  const float inv_w = (fabs(c.w) > 1e-6f) ? (1.0f / c.w) : 1.0f;\n";
  out << "  return c.xy * inv_w;\n";
  out << "}\n\n";

  // Returns 0 for diagonal (v1,v2) [v3=v1+v2-v0], 1 for (v0,v2) [v3=v0+v2-v1],
  // 2 for (v0,v1) [v3=v0+v1-v2]. Matches authentic Xenos VGT D3DPT_RECTLIST rules.
  out << "inline uint xenos_mesh_resolve_rect_diag(float4 c0, float4 c1, float4 c2,\n";
  out << "                                         float2 viewport_scale) {\n";
  out << "  const float2 p0 = xenos_mesh_clip_to_ndc2(c0);\n";
  out << "  const float2 p1 = xenos_mesh_clip_to_ndc2(c1);\n";
  out << "  const float2 p2 = xenos_mesh_clip_to_ndc2(c2);\n";
  out << "  constexpr float kEps = 1e-5f;\n";
  out << "  if ((fabs(p1.x - p0.x) <= kEps && fabs(p2.y - p0.y) <= kEps) ||\n";
  out << "      (fabs(p1.y - p0.y) <= kEps && fabs(p2.x - p0.x) <= kEps)) {\n";
  out << "    return 0u;\n";
  out << "  }\n";
  out << "  if ((fabs(p0.x - p1.x) <= kEps && fabs(p2.y - p1.y) <= kEps) ||\n";
  out << "      (fabs(p0.y - p1.y) <= kEps && fabs(p2.x - p1.x) <= kEps)) {\n";
  out << "    return 1u;\n";
  out << "  }\n";
  out << "  if ((fabs(p0.x - p2.x) <= kEps && fabs(p1.y - p2.y) <= kEps) ||\n";
  out << "      (fabs(p0.y - p2.y) <= kEps && fabs(p1.x - p2.x) <= kEps)) {\n";
  out << "    return 2u;\n";
  out << "  }\n";
  out << "  const float max_w = max(1.0f, max(fabs(c0.w), max(fabs(c1.w), fabs(c2.w))));\n";
  out << "  const bool w_agrees =\n";
  out << "      (fabs(c0.w - c1.w) <= 1e-4f * max_w) && (fabs(c0.w - c2.w) <= 1e-4f * max_w);\n";
  out << "  if (w_agrees) {\n";
  out << "    const float2 s0 = p0 * viewport_scale;\n";
  out << "    const float2 s1 = p1 * viewport_scale;\n";
  out << "    const float2 s2 = p2 * viewport_scale;\n";
  out << "    const float2 e01 = s1 - s0;\n";
  out << "    const float2 e02 = s2 - s0;\n";
  out << "    const float2 e12 = s2 - s1;\n";
  out << "    const float l01 = length(e01);\n";
  out << "    const float l02 = length(e02);\n";
  out << "    const float l12 = length(e12);\n";
  out << "    if (l01 > 1e-6f && l02 > 1e-6f && l12 > 1e-6f) {\n";
  out << "      const float cos0 = fabs(dot(e01, e02)) / (l01 * l02);\n";
  out << "      const float cos1 = fabs(dot(-e01, e12)) / (l01 * l12);\n";
  out << "      const float cos2 = fabs(dot(-e02, -e12)) / (l02 * l12);\n";
  out << "      constexpr float kOrthoTol = 1e-3f;\n";
  out << "      if (cos0 <= kOrthoTol && cos0 + kOrthoTol < min(cos1, cos2)) {\n";
  out << "        return 0u;\n";
  out << "      }\n";
  out << "      if (cos1 <= kOrthoTol && cos1 + kOrthoTol < min(cos0, cos2)) {\n";
  out << "        return 1u;\n";
  out << "      }\n";
  out << "      if (cos2 <= kOrthoTol && cos2 + kOrthoTol < min(cos0, cos1)) {\n";
  out << "        return 2u;\n";
  out << "      }\n";
  out << "    }\n";
  out << "  }\n";
  out << "  if (c0.w > 1e-6f && c1.w > 1e-6f && c2.w > 1e-6f) {\n";
  out << "    if ((c1.w + c2.w - c0.w) > 1e-6f) {\n";
  out << "      return 0u;\n";
  out << "    }\n";
  out << "    if ((c0.w + c2.w - c1.w) > 1e-6f) {\n";
  out << "      return 1u;\n";
  out << "    }\n";
  out << "    if ((c0.w + c1.w - c2.w) > 1e-6f) {\n";
  out << "      return 2u;\n";
  out << "    }\n";
  out << "  }\n";
  out << "  return 0u;\n";
  out << "}\n\n";

  out << "inline XelloVsEvalOut xenos_mesh_extrapolate_vertex(XelloVsEvalOut a,\n";
  out << "                                                    XelloVsEvalOut b,\n";
  out << "                                                    XelloVsEvalOut c) {\n";
  out << "  XelloVsEvalOut v;\n";
  out << "  float4 pos = (a.position + b.position) - c.position;\n";
  out << "  if (a.position.w > 1e-6f && b.position.w > 1e-6f && c.position.w > 1e-6f &&\n";
  out << "      pos.w <= 1e-6f) {\n";
  out << "    const float safe_w = min(a.position.w, b.position.w);\n";
  out << "    const float3 ndc3 = (a.position.xyz / a.position.w) +\n";
  out << "                        (b.position.xyz / b.position.w) -\n";
  out << "                        (c.position.xyz / c.position.w);\n";
  out << "    pos = float4(ndc3 * safe_w, safe_w);\n";
  out << "  }\n";
  out << "  v.position = pos;\n";
  out << "  v.point_size = (a.point_size + b.point_size) - c.point_size;\n";
  for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
    out << std::format("  v.interp{0} = (a.interp{0} + b.interp{0}) - c.interp{0};\n", i);
  }
  if (emit_ucp) {
    out << "  for (uint ci = 0u; ci < 6u; ++ci) {\n";
    out << "    v.clip_dist[ci] = (a.clip_dist[ci] + b.clip_dist[ci]) - c.clip_dist[ci];\n";
    out << "  }\n";
  }
  out << "  return v;\n";
  out << "}\n\n";

  out << "inline StageInOut xenos_mesh_to_stage_out(XelloVsEvalOut v, float2 point_coord) {\n";
  out << "  StageInOut s;\n";
  out << "  s.position = v.position;\n";
  for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
    out << std::format("  s.interp{0} = v.interp{0};\n", i);
  }
  if (emit_ucp) {
    out << "  for (uint ci = 0u; ci < 6u; ++ci) {\n";
    out << "    s.clip_dist[ci] = v.clip_dist[ci];\n";
    out << "  }\n";
  }
  out << "  s.point_coord = point_coord;\n";
  out << "  return s;\n";
  out << "}\n\n";

  out << "inline XelloVsEvalOut xenos_mesh_apply_flat_provoking(XelloVsEvalOut ev,\n";
  out << "                                                      XelloVsEvalOut prov,\n";
  out << "                                                      uint flat_mask) {\n";
  out << "  if (flat_mask == 0u) {\n";
  out << "    return ev;\n";
  out << "  }\n";
  for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
    out << std::format(
        "  if ((flat_mask & (1u << {0}u)) != 0u) {{ ev.interp{0} = prov.interp{0}; }}\n", i);
  }
  out << "  return ev;\n";
  out << "}\n\n";
}

void EmitTessDomainHelpers(std::ostringstream& out, bool emit_mesh_harness, bool emit_ucp) {
  out << "constant uint kXenosTessTileSize = 4u;\n";
  out << "constant uint kXenosTessMaxLevel = 16u;\n";
  out << "constant uint kXenosTessTopoTriangle = 0u;\n";
  out << "constant uint kXenosTessTopoQuad = 1u;\n";
  out << "constant uint kXenosTessTopoLine = 2u;\n";
  out << "constant uint kXenosTessModeDiscrete = 0u;\n";
  out << "constant uint kXenosTessModeAdaptive = 2u;\n";
  out << "constant uint kXenosTessFlagIndexed = 1u << 0u;\n";
  out << "constant uint kXenosTessFlagIndex32 = 1u << 1u;\n";
  out << "constant uint kXenosTessFlagAdaptiveGuestFactors = 1u << 2u;\n";
  out << "constant uint kXenosTessFlagImmediateData = 1u << 3u;\n";
  out << "constant uint kXenosTessFlagPatchIndexFromIb = 1u << 4u;\n";
  out << "constant uint kXenosTessFlagCpIndexedPatches = 1u << 5u;\n\n";

  out << "struct alignas(16) XelloTessDrawParams {\n";
  out << "  uint patch_topology;\n";
  out << "  uint tess_mode;\n";
  out << "  uint patch_count;\n";
  out << "  uint flags;\n";
  out << "  uint index_base_bytes;\n";
  out << "  uint index_endian;\n";
  out << "  uint index_count;\n";
  out << "  int base_vertex;\n";
  out << "  float min_tess_level;\n";
  out << "  float max_tess_level;\n";
  out << "  float uniform_tess_level;\n";
  out << "  uint adaptive_factors_stride_floats;\n";
  out << "  float4 edge_factors;\n";
  out << "  float inside_factor_u;\n";
  out << "  float inside_factor_v;\n";
  out << "  uint adaptive_factors_base_bytes;\n";
  out << "  uint adaptive_factors_endian;\n";
  out << "};\n\n";

  if (emit_mesh_harness) {
    out << "struct alignas(16) XelloTessObjectPayload {\n";
    out << "  uint patch_index;\n";
    out << "  uint patch_topology;\n";
    out << "  uint tess_mode;\n";
    out << "  uint is_adaptive_mismatched;\n";
    out << "  uint4 edge_segs;\n";
    out << "  uint inside_seg_u;\n";
    out << "  uint inside_seg_v;\n";
    out << "  uint tiles_u;\n";
    out << "  uint tiles_v;\n";
    out << "  float4 clamped_edge_factors;\n";
    out << "  float clamped_inside_u;\n";
    out << "  float clamped_inside_v;\n";
    out << "  uint interior_tg_count;\n";
    out << "  uint total_mesh_tgs;\n";
    out << "  uint4 cp_indices;\n";
    out << "  uint is_cp_indexed;\n";
    out << "  uint pad0;\n";
    out << "  uint pad1;\n";
    out << "  uint pad2;\n";
    out << "};\n\n";
  }

  out << "inline uint xenos_tess_swap_u32(uint v, uint endian) {\n";
  out << "  const uint e = endian & 3u;\n";
  out << "  if (e == 2u) {\n";
  out << "    return ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) |\n";
  out << "           ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);\n";
  out << "  }\n";
  out << "  if (e == 1u) {\n";
  out << "    return ((v & 0x00FF00FFu) << 8u) | ((v & 0xFF00FF00u) >> 8u);\n";
  out << "  }\n";
  out << "  if (e == 3u) {\n";
  out << "    return (v << 16u) | (v >> 16u);\n";
  out << "  }\n";
  out << "  return v;\n";
  out << "}\n\n";

  out << "inline uint xenos_tess_read_u32(device const uint* ram,\n";
  out << "                                device const uint* imm,\n";
  out << "                                bool use_imm, uint byte_off, uint endian) {\n";
  out << "  device const uint* src = use_imm ? imm : ram;\n";
  out << "  const uint masked = use_imm ? byte_off : (byte_off & 0x1FFFFFFFu);\n";
  out << "  const uint word_idx = use_imm ? (masked >> 2u) : ((masked >> 2u) & 0x07FFFFFFu);\n";
  out << "  return xenos_tess_swap_u32(src[word_idx], endian);\n";
  out << "}\n\n";

  out << "inline uint xenos_tess_fetch_index(device const uint* ram,\n";
  out << "                                   device const uint* imm,\n";
  out << "                                   constant XelloTessDrawParams& tp,\n";
  out << "                                   uint elem_idx) {\n";
  out << "  const bool use_imm = (tp.flags & kXenosTessFlagImmediateData) != 0u;\n";
  out << "  if (tp.index_count != 0u && elem_idx >= tp.index_count) {\n";
  out << "    return 0u;\n";
  out << "  }\n";
  out << "  if ((tp.flags & kXenosTessFlagIndex32) != 0u) {\n";
  out << "    return xenos_tess_read_u32(ram, imm, use_imm,\n";
  out << "                               tp.index_base_bytes + elem_idx * 4u, tp.index_endian);\n";
  out << "  }\n";
  out << "  device const uint* src = use_imm ? imm : ram;\n";
  out << "  const uint raw_off = tp.index_base_bytes + elem_idx * 2u;\n";
  out << "  const uint masked_off = use_imm ? raw_off : (raw_off & 0x1FFFFFFFu);\n";
  out << "  const uint e = tp.index_endian & 3u;\n";
  out << "  const uint byte_off = (e == 2u || e == 3u) ? (masked_off ^ 2u) : masked_off;\n";
  out << "  const uint word_idx = use_imm ? (byte_off >> 2u) : ((byte_off >> 2u) & 0x07FFFFFFu);\n";
  out << "  const uint raw_word = src[word_idx];\n";
  out << "  const uint shift = ((byte_off & 2u) != 0u) ? 16u : 0u;\n";
  out << "  const uint v16 = (raw_word >> shift) & 0xFFFFu;\n";
  out << "  if (e == 1u || e == 2u) {\n";
  out << "    return ((v16 >> 8u) | ((v16 & 0xFFu) << 8u)) & 0xFFFFu;\n";
  out << "  }\n";
  out << "  return v16;\n";
  out << "}\n\n";

  out << "inline void xenos_tess_resolve_patch_indices(device const uint* ram,\n";
  out << "                                             device const uint* imm,\n";
  out << "                                             constant XelloTessDrawParams& tp,\n";
  out << "                                             uint patch_id,\n";
  out << "                                             thread uint& out_patch_index,\n";
  out << "                                             thread uint4& out_cp_indices,\n";
  out << "                                             thread uint& out_is_cp_indexed) {\n";
  out << "  out_patch_index = uint(max(0, int(patch_id) + tp.base_vertex));\n";
  out << "  out_cp_indices = uint4(0u);\n";
  out << "  out_is_cp_indexed = 0u;\n";
  out << "  if ((tp.flags & kXenosTessFlagCpIndexedPatches) != 0u) {\n";
  out << "    out_is_cp_indexed = 1u;\n";
  out << "    const uint cp_count = (tp.patch_topology == kXenosTessTopoQuad)\n";
  out << "                              ? 4u\n";
  out << "                              : ((tp.patch_topology == kXenosTessTopoLine) ? 2u : 3u);\n";
  out << "    const bool use_ib = (tp.flags & kXenosTessFlagIndexed) != 0u;\n";
  out << "    for (uint k = 0u; k < cp_count; ++k) {\n";
  out << "      const uint stream_idx = patch_id * cp_count + k;\n";
  out << "      const uint raw_idx = use_ib ? xenos_tess_fetch_index(ram, imm, tp, stream_idx) : "
         "stream_idx;\n";
  out << "      out_cp_indices[k] = uint(max(0, int(raw_idx) + tp.base_vertex));\n";
  out << "    }\n";
  out << "    out_patch_index = out_cp_indices.x;\n";
  out << "  } else if ((tp.flags & kXenosTessFlagPatchIndexFromIb) != 0u) {\n";
  out << "    const uint raw_idx = xenos_tess_fetch_index(ram, imm, tp, patch_id);\n";
  out << "    out_patch_index = uint(max(0, int(raw_idx) + tp.base_vertex));\n";
  out << "  }\n";
  out << "}\n\n";

  out << "inline float4 xenos_tess_build_domain_indices(uint patch_topology,\n";
  out << "                                              uint patch_index,\n";
  out << "                                              uint4 cp_indices,\n";
  out << "                                              uint is_cp_indexed,\n";
  out << "                                              float3 domain_uvw) {\n";
  out << "  if (is_cp_indexed != 0u) {\n";
  out << "    return float4(cp_indices);\n";
  out << "  }\n";
  out << "  if (patch_topology == kXenosTessTopoQuad) {\n";
  out << "    const uint quad_id = (domain_uvw.y > 0.5f) ? ((domain_uvw.x > 0.5f) ? 2u : 3u)\n";
  out << "                                               : ((domain_uvw.x > 0.5f) ? 1u : 0u);\n";
  out << "    return float4(float(quad_id), float(patch_index), 0.0f, 0.0f);\n";
  out << "  }\n";
  out << "  return float4(float(patch_index), 0.0f, 0.0f, 0.0f);\n";
  out << "}\n\n";

  out << "inline float xenos_tess_clamp_factor(float raw_f, float min_lvl, float max_lvl) {\n";
  out << "  const float lo = clamp(min_lvl, 1.0f, float(kXenosTessMaxLevel));\n";
  out << "  const float hi = clamp(max_lvl, lo, float(kXenosTessMaxLevel));\n";
  out << "  if (isnan(raw_f) || isinf(raw_f)) {\n";
  out << "    return lo;\n";
  out << "  }\n";
  out << "  return clamp(raw_f, lo, hi);\n";
  out << "}\n\n";

  out << "inline uint xenos_tess_factor_to_segments(float clamped_f, uint tess_mode) {\n";
  out << "  if (tess_mode == kXenosTessModeDiscrete) {\n";
  out << "    return clamp(uint(floor(clamped_f)), 1u, kXenosTessMaxLevel);\n";
  out << "  }\n";
  out << "  if (clamped_f <= 1.0f) {\n";
  out << "    return 1u;\n";
  out << "  }\n";
  out << "  const uint half_n = max(1u, uint(ceil(clamped_f * 0.5f)));\n";
  out << "  return clamp(half_n * 2u, 2u, kXenosTessMaxLevel);\n";
  out << "}\n\n";

  out << "inline float xenos_tess_eval_coord(uint idx, uint segs, float clamped_f,\n";
  out << "                                   uint tess_mode) {\n";
  out << "  if (segs <= 1u) {\n";
  out << "    return (idx == 0u) ? 0.0f : 1.0f;\n";
  out << "  }\n";
  out << "  if (idx == 0u) {\n";
  out << "    return 0.0f;\n";
  out << "  }\n";
  out << "  if (idx >= segs) {\n";
  out << "    return 1.0f;\n";
  out << "  }\n";
  out << "  if (tess_mode == kXenosTessModeDiscrete || clamped_f >= float(segs)) {\n";
  out << "    return float(idx) / float(segs);\n";
  out << "  }\n";
  out << "  const uint half_n = segs >> 1u;\n";
  out << "  if (idx == half_n) {\n";
  out << "    return 0.5f;\n";
  out << "  }\n";
  out << "  if (idx < half_n) {\n";
  out << "    return min(0.5f, float(idx) / max(clamped_f, 1.0f));\n";
  out << "  }\n";
  out << "  const uint mirror = segs - idx;\n";
  out << "  return 1.0f - min(0.5f, float(mirror) / max(clamped_f, 1.0f));\n";
  out << "}\n\n";

  out << "inline void xenos_tess_read_adaptive_factors(device const uint* ram,\n";
  out << "                                             device const uint* imm,\n";
  out << "                                             constant XelloTessDrawParams& tp,\n";
  out << "                                             uint patch_id,\n";
  out << "                                             thread float4& out_edges,\n";
  out << "                                             thread float& out_in_u,\n";
  out << "                                             thread float& out_in_v) {\n";
  out << "  const bool use_imm = (tp.flags & kXenosTessFlagImmediateData) != 0u;\n";
  out << "  const uint stride = max(tp.adaptive_factors_stride_floats, 1u);\n";
  out << "  const uint fbase = tp.adaptive_factors_base_bytes + patch_id * stride * 4u;\n";
  out << "  const uint e = tp.adaptive_factors_endian;\n";
  out << "  const float f0 = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 0u, "
         "e));\n";
  out << "  if (stride == 1u) {\n";
  out << "    out_edges = float4(f0);\n";
  out << "    out_in_u = f0;\n";
  out << "    out_in_v = f0;\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  const float f1 = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 4u, "
         "e));\n";
  out << "  if (stride == 2u) {\n";
  out << "    out_edges = float4(f0, f1, f0, f1);\n";
  out << "    out_in_u = f0;\n";
  out << "    out_in_v = f1;\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  const float f2 = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 8u, "
         "e));\n";
  out << "  if (stride == 3u) {\n";
  out << "    out_edges = float4(f0, f1, f2, 1.0f);\n";
  out << "    const float avg = (f0 + f1 + f2) * (1.0f / 3.0f);\n";
  out << "    out_in_u = avg;\n";
  out << "    out_in_v = avg;\n";
  out << "    return;\n";
  out << "  }\n";
  out << "  const float f3 = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 12u, "
         "e));\n";
  out << "  out_edges = float4(f0, f1, f2, f3);\n";
  out << "  if (stride >= 6u) {\n";
  out << "    out_in_u = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 16u, e));\n";
  out << "    out_in_v = as_type<float>(xenos_tess_read_u32(ram, imm, use_imm, fbase + 20u, e));\n";
  out << "  } else {\n";
  out << "    out_in_u = 0.5f * (f0 + f2);\n";
  out << "    out_in_v = 0.5f * (f1 + f3);\n";
  out << "  }\n";
  out << "}\n\n";

  if (emit_mesh_harness) {
    out << "inline StageInOut xenos_tess_to_stage_out(XelloDomainVertexOut v) {\n";
    out << "  StageInOut s;\n";
    out << "  s.position = v.position;\n";
    for (std::uint32_t i = 0U; i < max_interpolators; ++i) {
      out << std::format("  s.interp{0} = v.interp{0};\n", i);
    }
    if (emit_ucp) {
      out << "  for (uint ci = 0u; ci < 6u; ++ci) {\n";
      out << "    s.clip_dist[ci] = v.clip_dist[ci];\n";
      out << "  }\n";
    }
    out << "  return s;\n";
    out << "}\n\n";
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
    out << "  float4 position [[position]];\n";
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

  EmitterContext ctx{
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
      if (IsRgbTextureBufferEligible(vb.format, vb.stride, vb.offset, vb.fetch_slot, vb.is_signed,
                                     vb.is_normalized, vb.signed_rf_mode)) {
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
  EmitCommonPreamble(out, needs_raw_vfetch_helpers, memexport_active, uses_cube_alu,
                     uses_cube_tfetch, uses_transcendentals, tier_a_alpha_test, uses_tex_sample,
                     uses_border_color_frac, ctx.ps_memexport_guard, ps_memexport_queue_cap);
  EmitEdramBlendHelpers(out, uses_7e3, uses_pwl, uses_16expand,
                        rov_mode || prog_blend_read_mask != 0U);
  if (rov_mode) {
    EmitRovEdramHelpers(out);
  }
  EmitStageStructs(module, options, ctx.dual_source_hw, ctx.dual_source_prog, out);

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
      EmitBlock(sub.body, ctx, out, 1U, true);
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
          std::format("    {} tex_{}", TextureTypeMsl(tb.dimension), tb.fetch_slot));
    } else {
      extra_decls.push_back(std::format("    {} tex_{} [[texture({})]]",
                                        TextureTypeMsl(tb.dimension), tb.fetch_slot,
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
    //   r[0] = BARYCENTRIC / parametric domain coordinates (u, v, w, 0) / (u, v, 0, 0) / (u, 0, 0,
    //   0) r[1] = INDEX / QUADID / CP indices (Tri/Line: patch_index; Quad: (QUADID, patch_index);
    //          CP-indexed: (cp0, cp1, cp2, cp3))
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
  EmitBlock(module.main_block, ctx, out, 1U, false);
  out << '\n';

  EmitShaderEpilogue(ctx, out, 1U, false);
  out << "}\n";

  if (mesh_vs_mode) {
    out << '\n';
    out << std::format("[[mesh]] void {}(\n", entry);
    out << "    XelloMeshOutput m,\n";
    out << "    uint lid [[thread_index_in_threadgroup]],\n";
    out << "    uint prim_id [[threadgroup_position_in_grid]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
    out << std::format("    device {}uint* guest_ram [[buffer({})]],\n",
                       memexport_active ? "" : "const ", guest_ram_buffer_index);

    std::vector<std::string> m_decls;
    std::string eval_args = "vid, sys, float_consts, fetch_consts, guest_ram";
    for (const auto& tb : meta.texture_bindings) {
      m_decls.push_back(std::format("    {} tex_{} [[texture({})]]", TextureTypeMsl(tb.dimension),
                                    tb.fetch_slot, texture_binding_base + tb.fetch_slot));
      eval_args += std::format(", tex_{}", tb.fetch_slot);
    }
    for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
      m_decls.push_back(
          std::format("    texture_buffer<float, access::read> vfetch_rgb_{} [[texture({})]]",
                      vf_slot, vfetch_texture_buffer_base + vf_slot));
      eval_args += std::format(", vfetch_rgb_{}", vf_slot);
    }
    for (const std::uint32_t smp_slot : ctx.used_samplers) {
      m_decls.push_back(std::format("    sampler smp_{} [[sampler({})]]", smp_slot,
                                    sampler_binding_base + smp_slot));
      eval_args += std::format(", smp_{}", smp_slot);
    }
    out << std::format("    constant XelloMeshDrawParams& mesh_params [[buffer({})]],\n",
                       mesh_draw_params_buffer_index);
    out << std::format("    device const uint* mesh_immediate_indices [[buffer({})]]{}\n",
                       mesh_immediate_indices_buffer_index, !m_decls.empty() ? "," : ") {");
    for (std::size_t i = 0U; i < m_decls.size(); ++i) {
      out << m_decls[i] << ((i + 1U < m_decls.size()) ? ",\n" : ") {\n");
    }

    out << "  threadgroup XelloVsEvalOut tg_verts[4];\n";
    out << "  threadgroup uint tg_lane_skip[4];\n";
    out << "  const uint lane = lid & 3u;\n";
    out << "  const bool prim_valid = (prim_id < mesh_params.primitive_count);\n";
    out << "  const uint kind = mesh_params.primitive_kind;\n";
    out << "  const uint verts_per_prim = (kind == 0u) ? 3u : ((kind == 1u) ? 4u : 1u);\n";
    out << "  const bool is_indexed = (mesh_params.flags & 1u) != 0u;\n";
    out << "  const bool is_index32 = (mesh_params.flags & 2u) != 0u;\n";
    out << "  const bool reset_ena = (mesh_params.flags & 4u) != 0u;\n";
    out << "  const uint effective_reset = is_index32 ? mesh_params.reset_index\n";
    out << "                                          : (mesh_params.reset_index & 0xFFFFu);\n";
    out << "  const uint base_elem = prim_id * verts_per_prim;\n";
    out << "  const bool lane_active = prim_valid && (lane < verts_per_prim);\n";
    out << "  uint lane_skip = prim_valid ? 0u : 1u;\n";
    out << "  uint vid = 0u;\n";
    out << "  if (lane_active) {\n";
    out << "    const uint elem_idx = base_elem + lane;\n";
    out << "    if (elem_idx >= mesh_params.index_count) {\n";
    out << "      lane_skip = 1u;\n";
    out << "    } else {\n";
    out << "      vid = is_indexed ? xenos_mesh_fetch_index(guest_ram, mesh_immediate_indices, "
           "mesh_params, elem_idx) : elem_idx;\n";
    out << "      if (reset_ena && vid == effective_reset) {\n";
    out << "        lane_skip = 1u;\n";
    out << "      }\n";
    out << "    }\n";
    out << "  }\n";
    out << "  tg_lane_skip[lane] = lane_skip;\n";
    out << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    out << "  if ((tg_lane_skip[0] | tg_lane_skip[1] | tg_lane_skip[2] | tg_lane_skip[3]) != "
           "0u) {\n";
    out << "    if (lane == 0u) {\n";
    out << "      m.set_primitive_count(0u);\n";
    out << "    }\n";
    out << "    return;\n";
    out << "  }\n";
    out << "  if (lane_active) {\n";
    out << std::format("    tg_verts[lane] = {}({});\n", mesh_vs_eval_function_name, eval_args);
    out << "  }\n";
    out << "  threadgroup_barrier(mem_flags::mem_threadgroup);\n";
    out << std::format(
        "  const bool prov_last = {} || ((mesh_params.flags & {}u) != 0u) ||\n"
        "                         ((sys.d3d9_state_flags & {}u) != 0u);\n",
        options.provoking_vtx_last ? "true" : "false", mesh_flag_provoking_vtx_last,
        d3d9_flag_provoking_vtx_last);
    out << std::format("  const uint flat_mask = ((sys.d3d9_state_flags >> {}u) | {}u) & {}u;\n",
                       d3d9_flat_interp_shift,
                       static_cast<std::uint32_t>(options.interpolator_flat_mask),
                       static_cast<std::uint32_t>(meta.interpolator_mask));
    out << "  if (kind == 0u) {\n";
    out << "    const uint diag = xenos_mesh_resolve_rect_diag(\n";
    out << "        tg_verts[0].position, tg_verts[1].position, tg_verts[2].position,\n";
    out << "        max(mesh_params.viewport_size_px, float2(1.0f)));\n";
    out << "    XelloVsEvalOut ev;\n";
    out << "    if (lane < 3u) {\n";
    out << "      ev = tg_verts[lane];\n";
    out << "    } else if (diag == 1u) {\n";
    out << "      ev = xenos_mesh_extrapolate_vertex(tg_verts[0], tg_verts[2], tg_verts[1]);\n";
    out << "    } else if (diag == 2u) {\n";
    out << "      ev = xenos_mesh_extrapolate_vertex(tg_verts[0], tg_verts[1], tg_verts[2]);\n";
    out << "    } else {\n";
    out << "      ev = xenos_mesh_extrapolate_vertex(tg_verts[1], tg_verts[2], tg_verts[0]);\n";
    out << "    }\n";
    out << "    ev = xenos_mesh_apply_flat_provoking(ev, tg_verts[prov_last ? 2u : 0u], "
           "flat_mask);\n";
    out << "    m.set_vertex(lane, xenos_mesh_to_stage_out(ev, float2(0.0f)));\n";
    out << "    if (lane == 0u) {\n";
    out << "      m.set_primitive_count(2u);\n";
    out << "      if (diag == 1u) {\n";
    out << "        if (prov_last) {\n";
    out << "          m.set_index(0u, 2u);\n";
    out << "          m.set_index(1u, 0u);\n";
    out << "          m.set_index(2u, 1u);\n";
    out << "          m.set_index(3u, 2u);\n";
    out << "          m.set_index(4u, 3u);\n";
    out << "          m.set_index(5u, 0u);\n";
    out << "        } else {\n";
    out << "          m.set_index(0u, 0u);\n";
    out << "          m.set_index(1u, 1u);\n";
    out << "          m.set_index(2u, 2u);\n";
    out << "          m.set_index(3u, 0u);\n";
    out << "          m.set_index(4u, 2u);\n";
    out << "          m.set_index(5u, 3u);\n";
    out << "        }\n";
    out << "      } else if (diag == 2u) {\n";
    out << "        if (prov_last) {\n";
    out << "          m.set_index(0u, 2u);\n";
    out << "          m.set_index(1u, 0u);\n";
    out << "          m.set_index(2u, 3u);\n";
    out << "          m.set_index(3u, 2u);\n";
    out << "          m.set_index(4u, 3u);\n";
    out << "          m.set_index(5u, 1u);\n";
    out << "        } else {\n";
    out << "          m.set_index(0u, 0u);\n";
    out << "          m.set_index(1u, 1u);\n";
    out << "          m.set_index(2u, 2u);\n";
    out << "          m.set_index(3u, 0u);\n";
    out << "          m.set_index(4u, 3u);\n";
    out << "          m.set_index(5u, 1u);\n";
    out << "        }\n";
    out << "      } else if (prov_last) {\n";
    out << "        m.set_index(0u, 2u);\n";
    out << "        m.set_index(1u, 0u);\n";
    out << "        m.set_index(2u, 1u);\n";
    out << "        m.set_index(3u, 2u);\n";
    out << "        m.set_index(4u, 1u);\n";
    out << "        m.set_index(5u, 3u);\n";
    out << "      } else {\n";
    out << "        m.set_index(0u, 0u);\n";
    out << "        m.set_index(1u, 1u);\n";
    out << "        m.set_index(2u, 2u);\n";
    out << "        m.set_index(3u, 1u);\n";
    out << "        m.set_index(4u, 3u);\n";
    out << "        m.set_index(5u, 2u);\n";
    out << "      }\n";
    out << "    }\n";
    out << "  } else if (kind == 1u) {\n";
    out << "    XelloVsEvalOut ev = xenos_mesh_apply_flat_provoking(\n";
    out << "        tg_verts[lane], tg_verts[prov_last ? 3u : 0u], flat_mask);\n";
    out << "    m.set_vertex(lane, xenos_mesh_to_stage_out(ev, float2(0.0f)));\n";
    out << "    if (lane == 0u) {\n";
    out << "      m.set_primitive_count(2u);\n";
    out << "      if (prov_last) {\n";
    out << "        m.set_index(0u, 3u);\n";
    out << "        m.set_index(1u, 0u);\n";
    out << "        m.set_index(2u, 1u);\n";
    out << "        m.set_index(3u, 3u);\n";
    out << "        m.set_index(4u, 1u);\n";
    out << "        m.set_index(5u, 2u);\n";
    out << "      } else {\n";
    out << "        m.set_index(0u, 0u);\n";
    out << "        m.set_index(1u, 1u);\n";
    out << "        m.set_index(2u, 2u);\n";
    out << "        m.set_index(3u, 0u);\n";
    out << "        m.set_index(4u, 2u);\n";
    out << "        m.set_index(5u, 3u);\n";
    out << "      }\n";
    out << "    }\n";
    out << "  } else {\n";
    out << "    XelloVsEvalOut ev = tg_verts[0];\n";
    if (meta.writes_point_size) {
      out << "    float2 size_px = (ev.point_size > 0.0f) ? float2(ev.point_size)\n";
      out << "                                            : mesh_params.point_size_px;\n";
    } else {
      out << "    float2 size_px = mesh_params.point_size_px;\n";
    }
    out << "    size_px = clamp(size_px, float2(mesh_params.point_minmax_px.x),\n";
    out << "                    float2(mesh_params.point_minmax_px.y));\n";
    out << "    float2 half_clip = (size_px / max(mesh_params.viewport_size_px, float2(1.0f))) *\n";
    out << "                       ev.position.w;\n";
    out << "    float sx = ((lane & 1u) != 0u) ? 1.0f : -1.0f;\n";
    out << "    float sy = ((lane & 2u) != 0u) ? -1.0f : 1.0f;\n";
    out << "    ev.position.xy += float2(sx * half_clip.x, sy * half_clip.y);\n";
    out << "    float2 pcoord = float2(((lane & 1u) != 0u) ? 1.0f : 0.0f,\n";
    out << "                           ((lane & 2u) != 0u) ? 1.0f : 0.0f);\n";
    out << "    m.set_vertex(lane, xenos_mesh_to_stage_out(ev, pcoord));\n";
    out << "    if (lane == 0u) {\n";
    out << "      m.set_primitive_count(2u);\n";
    out << "      m.set_index(0u, 0u);\n";
    out << "      m.set_index(1u, 1u);\n";
    out << "      m.set_index(2u, 2u);\n";
    out << "      m.set_index(3u, 1u);\n";
    out << "      m.set_index(4u, 3u);\n";
    out << "      m.set_index(5u, 2u);\n";
    out << "    }\n";
    out << "  }\n";
    out << "}\n";
  }

  if (tess_mesh_mode) {
    std::vector<std::string> tm_decls;
    std::string tm_args = "dom, dom_idx, sys, float_consts, fetch_consts, guest_ram";
    for (const auto& tb : meta.texture_bindings) {
      tm_decls.push_back(std::format("    {} tex_{} [[texture({})]]", TextureTypeMsl(tb.dimension),
                                     tb.fetch_slot, texture_binding_base + tb.fetch_slot));
      tm_args += std::format(", tex_{}", tb.fetch_slot);
    }
    for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
      tm_decls.push_back(
          std::format("    texture_buffer<float, access::read> vfetch_rgb_{} [[texture({})]]",
                      vf_slot, vfetch_texture_buffer_base + vf_slot));
      tm_args += std::format(", vfetch_rgb_{}", vf_slot);
    }
    for (const std::uint32_t smp_slot : ctx.used_samplers) {
      tm_decls.push_back(std::format("    sampler smp_{} [[sampler({})]]", smp_slot,
                                     sampler_binding_base + smp_slot));
      tm_args += std::format(", smp_{}", smp_slot);
    }

    // 1. Object Shader: resolve patch_index & discrete/continuous/adaptive tess factors -> payload.
    out << '\n';
    out << std::format("[[object]] void {}(\n", tess_object_entry_point_name);
    out << std::format("    device const uint* guest_ram [[buffer({})]],\n",
                       guest_ram_buffer_index);
    out << std::format("    constant XelloTessDrawParams& tess_params [[buffer({})]],\n",
                       tess_draw_params_buffer_index);
    out << std::format("    device const uint* tess_immediate_data [[buffer({})]],\n",
                       tess_immediate_buffer_index);
    out << "    object_data XelloTessObjectPayload& payload [[payload]],\n";
    out << "    mesh_grid_properties out_grid,\n";
    out << "    uint patch_id [[threadgroup_position_in_grid]],\n";
    out << "    uint tid [[thread_position_in_threadgroup]]) {\n";
    out << "  if (tid != 0u) {\n";
    out << "    return;\n";
    out << "  }\n";
    out << "  if (patch_id >= tess_params.patch_count) {\n";
    out << "    payload.total_mesh_tgs = 0u;\n";
    out << "    out_grid.set_threadgroups_per_grid(uint3(0u, 1u, 1u));\n";
    out << "    return;\n";
    out << "  }\n";
    out << "  uint resolved_patch_idx = 0u;\n";
    out << "  uint4 resolved_cp_indices = uint4(0u);\n";
    out << "  uint is_cp_indexed = 0u;\n";
    out << "  xenos_tess_resolve_patch_indices(guest_ram, tess_immediate_data, tess_params,\n";
    out << "                                   patch_id, resolved_patch_idx, "
           "resolved_cp_indices,\n";
    out << "                                   is_cp_indexed);\n";
    out << "  float4 raw_edges = float4(tess_params.uniform_tess_level);\n";
    out << "  float raw_in_u = tess_params.uniform_tess_level;\n";
    out << "  float raw_in_v = tess_params.uniform_tess_level;\n";
    out << "  if (tess_params.tess_mode == kXenosTessModeAdaptive) {\n";
    out << "    if ((tess_params.flags & kXenosTessFlagAdaptiveGuestFactors) != 0u) {\n";
    out << "      xenos_tess_read_adaptive_factors(guest_ram, tess_immediate_data, tess_params,\n";
    out << "                                       patch_id, raw_edges, raw_in_u, raw_in_v);\n";
    out << "    } else {\n";
    out << "      raw_edges = tess_params.edge_factors;\n";
    out << "      raw_in_u = tess_params.inside_factor_u;\n";
    out << "      raw_in_v = tess_params.inside_factor_v;\n";
    out << "    }\n";
    out << "  }\n";
    out << "  const float4 ce = float4(\n";
    out << "      xenos_tess_clamp_factor(raw_edges.x, tess_params.min_tess_level, "
           "tess_params.max_tess_level),\n";
    out << "      xenos_tess_clamp_factor(raw_edges.y, tess_params.min_tess_level, "
           "tess_params.max_tess_level),\n";
    out << "      xenos_tess_clamp_factor(raw_edges.z, tess_params.min_tess_level, "
           "tess_params.max_tess_level),\n";
    out << "      xenos_tess_clamp_factor(raw_edges.w, tess_params.min_tess_level, "
           "tess_params.max_tess_level));\n";
    out << "  const float ci_u = xenos_tess_clamp_factor(raw_in_u, tess_params.min_tess_level, "
           "tess_params.max_tess_level);\n";
    out << "  const float ci_v = xenos_tess_clamp_factor(raw_in_v, tess_params.min_tess_level, "
           "tess_params.max_tess_level);\n";
    out << "  const uint4 es = uint4(\n";
    out << "      xenos_tess_factor_to_segments(ce.x, tess_params.tess_mode),\n";
    out << "      xenos_tess_factor_to_segments(ce.y, tess_params.tess_mode),\n";
    out << "      xenos_tess_factor_to_segments(ce.z, tess_params.tess_mode),\n";
    out << "      xenos_tess_factor_to_segments(ce.w, tess_params.tess_mode));\n";
    out << "  const uint in_u = xenos_tess_factor_to_segments(ci_u, tess_params.tess_mode);\n";
    out << "  const uint in_v = xenos_tess_factor_to_segments(ci_v, tess_params.tess_mode);\n";
    out << "  uint mismatched = 0u;\n";
    out << "  uint tiles_u = 1u;\n";
    out << "  uint tiles_v = 1u;\n";
    out << "  uint interior_tgs = 0u;\n";
    out << "  uint total_tgs = 1u;\n";
    out << "  if (tess_params.patch_topology == kXenosTessTopoQuad) {\n";
    out << "    const bool uniform_quad = (es.x == es.z) && (es.y == es.w) && (in_u == es.x) && "
           "(in_v == es.y);\n";
    out << "    if (uniform_quad) {\n";
    out << "      mismatched = 0u;\n";
    out << "      tiles_u = (in_u + kXenosTessTileSize - 1u) / kXenosTessTileSize;\n";
    out << "      tiles_v = (in_v + kXenosTessTileSize - 1u) / kXenosTessTileSize;\n";
    out << "      interior_tgs = tiles_u * tiles_v;\n";
    out << "      total_tgs = interior_tgs;\n";
    out << "    } else {\n";
    out << "      mismatched = 1u;\n";
    out << "      if (in_u <= 1u || in_v <= 1u) {\n";
    out << "        tiles_u = 0u;\n";
    out << "        tiles_v = 0u;\n";
    out << "        interior_tgs = 0u;\n";
    out << "        total_tgs = 4u;\n";
    out << "      } else {\n";
    out << "        const uint inner_u = (in_u > 2u) ? (in_u - 2u) : 0u;\n";
    out << "        const uint inner_v = (in_v > 2u) ? (in_v - 2u) : 0u;\n";
    out << "        tiles_u = (inner_u > 0u) ? ((inner_u + kXenosTessTileSize - 1u) / "
           "kXenosTessTileSize) : 0u;\n";
    out << "        tiles_v = (inner_v > 0u) ? ((inner_v + kXenosTessTileSize - 1u) / "
           "kXenosTessTileSize) : 0u;\n";
    out << "        interior_tgs = tiles_u * tiles_v;\n";
    out << "        total_tgs = interior_tgs + 4u;\n";
    out << "      }\n";
    out << "    }\n";
    out << "  } else if (tess_params.patch_topology == kXenosTessTopoTriangle) {\n";
    out << "    const bool uniform_tri = (es.x == es.y) && (es.y == es.z) && (in_u == es.x);\n";
    out << "    if (uniform_tri) {\n";
    out << "      mismatched = 0u;\n";
    out << "      tiles_u = in_u;\n";
    out << "      tiles_v = 1u;\n";
    out << "      interior_tgs = in_u;\n";
    out << "      total_tgs = in_u;\n";
    out << "    } else {\n";
    out << "      mismatched = 1u;\n";
    out << "      if (in_u <= 2u) {\n";
    out << "        tiles_u = 0u;\n";
    out << "        tiles_v = 0u;\n";
    out << "        interior_tgs = 0u;\n";
    out << "        total_tgs = 3u;\n";
    out << "      } else {\n";
    out << "        const uint m = in_u - 3u;\n";
    out << "        tiles_u = m;\n";
    out << "        tiles_v = 1u;\n";
    out << "        interior_tgs = m;\n";
    out << "        total_tgs = interior_tgs + 3u;\n";
    out << "      }\n";
    out << "    }\n";
    out << "  } else {\n";
    out << "    mismatched = 0u;\n";
    out << "    tiles_u = 1u;\n";
    out << "    tiles_v = 1u;\n";
    out << "    interior_tgs = 1u;\n";
    out << "    total_tgs = 1u;\n";
    out << "  }\n";
    out << "  payload.patch_index = resolved_patch_idx;\n";
    out << "  payload.patch_topology = tess_params.patch_topology;\n";
    out << "  payload.tess_mode = tess_params.tess_mode;\n";
    out << "  payload.is_adaptive_mismatched = mismatched;\n";
    out << "  payload.edge_segs = es;\n";
    out << "  payload.inside_seg_u = in_u;\n";
    out << "  payload.inside_seg_v = in_v;\n";
    out << "  payload.tiles_u = tiles_u;\n";
    out << "  payload.tiles_v = tiles_v;\n";
    out << "  payload.clamped_edge_factors = ce;\n";
    out << "  payload.clamped_inside_u = ci_u;\n";
    out << "  payload.clamped_inside_v = ci_v;\n";
    out << "  payload.interior_tg_count = interior_tgs;\n";
    out << "  payload.total_mesh_tgs = total_tgs;\n";
    out << "  payload.cp_indices = resolved_cp_indices;\n";
    out << "  payload.is_cp_indexed = is_cp_indexed;\n";
    out << "  payload.pad0 = 0u;\n";
    out << "  payload.pad1 = 0u;\n";
    out << "  payload.pad2 = 0u;\n";
    out << "  out_grid.set_threadgroups_per_grid(uint3(total_tgs, 1u, 1u));\n";
    out << "}\n\n";

    // 2. Mesh Shader (Triangles & Quads): evaluates guest xenos_domain_eval() -> all 16 interps.
    out << std::format("[[mesh]] void {}(\n", entry);
    out << "    XelloTessTriMeshOutput out_mesh,\n";
    out << "    const object_data XelloTessObjectPayload& payload [[payload]],\n";
    out << "    uint mesh_tg_id [[threadgroup_position_in_grid]],\n";
    out << "    uint tid [[thread_position_in_threadgroup]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
    out << std::format("    device {}uint* guest_ram [[buffer({})]]{}\n",
                       memexport_active ? "" : "const ", guest_ram_buffer_index,
                       !tm_decls.empty() ? "," : ") {");
    for (std::size_t i = 0U; i < tm_decls.size(); ++i) {
      out << tm_decls[i] << ((i + 1U < tm_decls.size()) ? ",\n" : ") {\n");
    }
    out << "  if (mesh_tg_id >= payload.total_mesh_tgs) {\n";
    out << "    if (tid == 0u) { out_mesh.set_primitive_count(0u); }\n";
    out << "    return;\n";
    out << "  }\n";
    out << "  if (payload.patch_topology == kXenosTessTopoQuad) {\n";
    out << "    if (payload.is_adaptive_mismatched == 0u) {\n";
    out << "      const uint tile_x = mesh_tg_id % payload.tiles_u;\n";
    out << "      const uint tile_y = mesh_tg_id / payload.tiles_u;\n";
    out << "      const uint u0 = tile_x * kXenosTessTileSize;\n";
    out << "      const uint v0 = tile_y * kXenosTessTileSize;\n";
    out << "      const uint q_u = min(kXenosTessTileSize, payload.inside_seg_u - u0);\n";
    out << "      const uint q_v = min(kXenosTessTileSize, payload.inside_seg_v - v0);\n";
    out << "      const uint v_w = q_u + 1u;\n";
    out << "      const uint v_h = q_v + 1u;\n";
    out << "      const uint v_count = v_w * v_h;\n";
    out << "      const uint p_count = q_u * q_v * 2u;\n";
    out << "      if (tid == 0u) { out_mesh.set_primitive_count(p_count); }\n";
    out << "      for (uint vi = tid; vi < v_count; vi += 32u) {\n";
    out << "        const uint lu = vi % v_w;\n";
    out << "        const uint lv = vi / v_w;\n";
    out << "        const float u = xenos_tess_eval_coord(u0 + lu, payload.inside_seg_u, "
           "payload.clamped_inside_u, payload.tess_mode);\n";
    out << "        const float v = xenos_tess_eval_coord(v0 + lv, payload.inside_seg_v, "
           "payload.clamped_inside_v, payload.tess_mode);\n";
    out << "        const float3 dom = float3(u, v, 0.0f);\n";
    out << "        const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "            payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
    out << "            payload.is_cp_indexed, dom);\n";
    out << std::format("        out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                       domain_fn_name, tm_args);
    out << "      }\n";
    out << "      for (uint qi = tid; qi < q_u * q_v; qi += 32u) {\n";
    out << "        const uint lu = qi % q_u;\n";
    out << "        const uint lv = qi / q_u;\n";
    out << "        const uint i00 = lv * v_w + lu;\n";
    out << "        const uint i10 = i00 + 1u;\n";
    out << "        const uint i01 = i00 + v_w;\n";
    out << "        const uint i11 = i01 + 1u;\n";
    out << "        const uint base_i = qi * 6u;\n";
    out << "        out_mesh.set_index(base_i + 0u, i00);\n";
    out << "        out_mesh.set_index(base_i + 1u, i10);\n";
    out << "        out_mesh.set_index(base_i + 2u, i11);\n";
    out << "        out_mesh.set_index(base_i + 3u, i00);\n";
    out << "        out_mesh.set_index(base_i + 4u, i11);\n";
    out << "        out_mesh.set_index(base_i + 5u, i01);\n";
    out << "      }\n";
    out << "      return;\n";
    out << "    }\n";
    // Adaptive Quad: Center-fan split into 4 Mesh TGs (1 per side, <=18 verts, <=16 tris)
    out << "    if (payload.inside_seg_u <= 1u || payload.inside_seg_v <= 1u) {\n";
    out << "      const uint side = mesh_tg_id & 3u;\n";
    out << "      const uint n_edge = payload.edge_segs[side];\n";
    out << "      const float f_edge = payload.clamped_edge_factors[side];\n";
    out << "      const uint v_count = n_edge + 2u;\n";
    out << "      if (tid == 0u) { out_mesh.set_primitive_count(n_edge); }\n";
    out << "      for (uint vi = tid; vi < v_count; vi += 32u) {\n";
    out << "        float2 uv = float2(0.5f, 0.5f);\n";
    out << "        if (vi > 0u) {\n";
    out << "          const float t = xenos_tess_eval_coord(vi - 1u, n_edge, f_edge, "
           "payload.tess_mode);\n";
    out << "          if (side == 0u) { uv = float2(t, 0.0f); }\n";
    out << "          else if (side == 1u) { uv = float2(1.0f, t); }\n";
    out << "          else if (side == 2u) { uv = float2(1.0f - t, 1.0f); }\n";
    out << "          else { uv = float2(0.0f, 1.0f - t); }\n";
    out << "        }\n";
    out << "        const float3 dom = float3(uv.x, uv.y, 0.0f);\n";
    out << "        const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "            payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
    out << "            payload.is_cp_indexed, dom);\n";
    out << std::format("        out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                       domain_fn_name, tm_args);
    out << "      }\n";
    out << "      for (uint pi = tid; pi < n_edge; pi += 32u) {\n";
    out << "        out_mesh.set_index(pi * 3u + 0u, 0u);\n";
    out << "        out_mesh.set_index(pi * 3u + 1u, 1u + pi);\n";
    out << "        out_mesh.set_index(pi * 3u + 2u, 2u + pi);\n";
    out << "      }\n";
    out << "      return;\n";
    out << "    }\n";
    // Adaptive Quad: Interior 4x4 tiles
    out << "    if (mesh_tg_id < payload.interior_tg_count) {\n";
    out << "      const uint tile_x = mesh_tg_id % payload.tiles_u;\n";
    out << "      const uint tile_y = mesh_tg_id / payload.tiles_u;\n";
    out << "      const uint inner_u = payload.inside_seg_u - 2u;\n";
    out << "      const uint inner_v = payload.inside_seg_v - 2u;\n";
    out << "      const uint u0 = tile_x * kXenosTessTileSize;\n";
    out << "      const uint v0 = tile_y * kXenosTessTileSize;\n";
    out << "      const uint q_u = min(kXenosTessTileSize, inner_u - u0);\n";
    out << "      const uint q_v = min(kXenosTessTileSize, inner_v - v0);\n";
    out << "      const uint v_w = q_u + 1u;\n";
    out << "      const uint v_h = q_v + 1u;\n";
    out << "      const uint v_count = v_w * v_h;\n";
    out << "      const uint p_count = q_u * q_v * 2u;\n";
    out << "      if (tid == 0u) { out_mesh.set_primitive_count(p_count); }\n";
    out << "      for (uint vi = tid; vi < v_count; vi += 32u) {\n";
    out << "        const uint lu = vi % v_w;\n";
    out << "        const uint lv = vi / v_w;\n";
    out << "        const float u = xenos_tess_eval_coord(1u + u0 + lu, payload.inside_seg_u, "
           "payload.clamped_inside_u, payload.tess_mode);\n";
    out << "        const float v = xenos_tess_eval_coord(1u + v0 + lv, payload.inside_seg_v, "
           "payload.clamped_inside_v, payload.tess_mode);\n";
    out << "        const float3 dom = float3(u, v, 0.0f);\n";
    out << "        const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "            payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
    out << "            payload.is_cp_indexed, dom);\n";
    out << std::format("        out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                       domain_fn_name, tm_args);
    out << "      }\n";
    out << "      for (uint qi = tid; qi < q_u * q_v; qi += 32u) {\n";
    out << "        const uint lu = qi % q_u;\n";
    out << "        const uint lv = qi / q_u;\n";
    out << "        const uint i00 = lv * v_w + lu;\n";
    out << "        const uint i10 = i00 + 1u;\n";
    out << "        const uint i01 = i00 + v_w;\n";
    out << "        const uint i11 = i01 + 1u;\n";
    out << "        const uint base_i = qi * 6u;\n";
    out << "        out_mesh.set_index(base_i + 0u, i00);\n";
    out << "        out_mesh.set_index(base_i + 1u, i10);\n";
    out << "        out_mesh.set_index(base_i + 2u, i11);\n";
    out << "        out_mesh.set_index(base_i + 3u, i00);\n";
    out << "        out_mesh.set_index(base_i + 4u, i11);\n";
    out << "        out_mesh.set_index(base_i + 5u, i01);\n";
    out << "      }\n";
    out << "      return;\n";
    out << "    }\n";
    // Adaptive Quad: 4 watertight border zippers
    out << "    const uint side = mesh_tg_id - payload.interior_tg_count;\n";
    out << "    const uint n_outer = payload.edge_segs[side];\n";
    out << "    const float f_outer = payload.clamped_edge_factors[side];\n";
    out << "    const uint m_inner = ((side & 1u) == 0u) ? (payload.inside_seg_u - 2u) : "
           "(payload.inside_seg_v - 2u);\n";
    out << "    const uint v_count = (n_outer + 1u) + (m_inner + 1u);\n";
    out << "    const uint p_count = n_outer + m_inner;\n";
    out << "    if (tid == 0u) { out_mesh.set_primitive_count(p_count); }\n";
    out << "    const float u_in_lo = xenos_tess_eval_coord(1u, payload.inside_seg_u, "
           "payload.clamped_inside_u, payload.tess_mode);\n";
    out << "    const float u_in_hi = xenos_tess_eval_coord(payload.inside_seg_u - 1u, "
           "payload.inside_seg_u, payload.clamped_inside_u, payload.tess_mode);\n";
    out << "    const float v_in_lo = xenos_tess_eval_coord(1u, payload.inside_seg_v, "
           "payload.clamped_inside_v, payload.tess_mode);\n";
    out << "    const float v_in_hi = xenos_tess_eval_coord(payload.inside_seg_v - 1u, "
           "payload.inside_seg_v, payload.clamped_inside_v, payload.tess_mode);\n";
    out << "    for (uint vi = tid; vi < v_count; vi += 32u) {\n";
    out << "      float2 uv = float2(0.0f);\n";
    out << "      if (vi <= n_outer) {\n";
    out << "        const float t = xenos_tess_eval_coord(vi, n_outer, f_outer, "
           "payload.tess_mode);\n";
    out << "        if (side == 0u) { uv = float2(t, 0.0f); }\n";
    out << "        else if (side == 1u) { uv = float2(1.0f, t); }\n";
    out << "        else if (side == 2u) { uv = float2(1.0f - t, 1.0f); }\n";
    out << "        else { uv = float2(0.0f, 1.0f - t); }\n";
    out << "      } else {\n";
    out << "        const uint k = vi - (n_outer + 1u);\n";
    out << "        if (side == 0u) {\n";
    out << "          uv = float2(xenos_tess_eval_coord(1u + k, payload.inside_seg_u, "
           "payload.clamped_inside_u, payload.tess_mode), v_in_lo);\n";
    out << "        } else if (side == 1u) {\n";
    out << "          uv = float2(u_in_hi, xenos_tess_eval_coord(1u + k, payload.inside_seg_v, "
           "payload.clamped_inside_v, payload.tess_mode));\n";
    out << "        } else if (side == 2u) {\n";
    out << "          uv = float2(xenos_tess_eval_coord(payload.inside_seg_u - 1u - k, "
           "payload.inside_seg_u, payload.clamped_inside_u, payload.tess_mode), v_in_hi);\n";
    out << "        } else {\n";
    out << "          uv = float2(u_in_lo, xenos_tess_eval_coord(payload.inside_seg_v - 1u - k, "
           "payload.inside_seg_v, payload.clamped_inside_v, payload.tess_mode));\n";
    out << "        }\n";
    out << "      }\n";
    out << "      const float3 dom = float3(uv.x, uv.y, 0.0f);\n";
    out << "      const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "          payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
    out << "          payload.is_cp_indexed, dom);\n";
    out << std::format("      out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                       domain_fn_name, tm_args);
    out << "    }\n";
    out << "    if (tid == 0u) {\n";
    out << "      const uint inner_base = n_outer + 1u;\n";
    out << "      uint oi = 0u;\n";
    out << "      uint ii = 0u;\n";
    out << "      uint pi = 0u;\n";
    out << "      while (oi < n_outer || ii < m_inner) {\n";
    out << "        const bool step_outer = (ii >= m_inner) ||\n";
    out << "            (oi < n_outer && ((oi + 1u) * (m_inner + 1u) <= (ii + 1u) * (n_outer + "
           "1u)));\n";
    out << "        if (step_outer) {\n";
    out << "          out_mesh.set_index(pi * 3u + 0u, oi);\n";
    out << "          out_mesh.set_index(pi * 3u + 1u, oi + 1u);\n";
    out << "          out_mesh.set_index(pi * 3u + 2u, inner_base + ii);\n";
    out << "          ++oi;\n";
    out << "        } else {\n";
    out << "          out_mesh.set_index(pi * 3u + 0u, oi);\n";
    out << "          out_mesh.set_index(pi * 3u + 1u, inner_base + ii + 1u);\n";
    out << "          out_mesh.set_index(pi * 3u + 2u, inner_base + ii);\n";
    out << "          ++ii;\n";
    out << "        }\n";
    out << "        ++pi;\n";
    out << "      }\n";
    out << "    }\n";
    out << "    return;\n";
    out << "  }\n";
    // Case 2: Triangle Patch (1-row uniform/inner bands, 3-TG adaptive center-fan, or 3 zippers)
    out << "  const bool emit_tri_band = (payload.is_adaptive_mismatched == 0u) ||\n";
    out << "      (payload.inside_seg_u >= 3u && mesh_tg_id < payload.interior_tg_count);\n";
    out << "  if (emit_tri_band) {\n";
    out << "    const bool is_uniform = (payload.is_adaptive_mismatched == 0u);\n";
    out << "    const uint n_order = is_uniform ? payload.inside_seg_u : (payload.inside_seg_u - "
           "3u);\n";
    out << "    const float band_factor = is_uniform ? payload.clamped_inside_u : "
           "float(n_order);\n";
    out << "    const uint band_mode = is_uniform ? payload.tess_mode : kXenosTessModeDiscrete;\n";
    out << "    const float inv_ni = 1.0f / float(max(payload.inside_seg_u, 1u));\n";
    out << "    const float major = 1.0f - 2.0f * inv_ni;\n";
    out << "    const float3 corner_a = is_uniform ? float3(1.0f, 0.0f, 0.0f) : float3(major, "
           "inv_ni, inv_ni);\n";
    out << "    const float3 corner_b = is_uniform ? float3(0.0f, 1.0f, 0.0f) : float3(inv_ni, "
           "major, inv_ni);\n";
    out << "    const float3 corner_c = is_uniform ? float3(0.0f, 0.0f, 1.0f) : float3(inv_ni, "
           "inv_ni, major);\n";
    out << "    const uint r0 = mesh_tg_id;\n";
    out << "    const uint k = n_order - r0;\n";
    out << "    const uint v_total = 2u * k + 1u;\n";
    out << "    const uint p_total = 2u * k - 1u;\n";
    out << "    if (tid == 0u) { out_mesh.set_primitive_count(p_total); }\n";
    out << "    for (uint vi = tid; vi < v_total; vi += 32u) {\n";
    out << "      const bool is_next = (vi >= (k + 1u));\n";
    out << "      const uint r = is_next ? (r0 + 1u) : r0;\n";
    out << "      const uint c = is_next ? (vi - (k + 1u)) : vi;\n";
    out << "      const uint a_idx = (n_order >= (r + c)) ? (n_order - r - c) : 0u;\n";
    out << "      const float w_raw = xenos_tess_eval_coord(r, n_order, band_factor, band_mode);\n";
    out << "      const float v_raw = xenos_tess_eval_coord(c, n_order, band_factor, band_mode);\n";
    out << "      const float u_raw = xenos_tess_eval_coord(a_idx, n_order, band_factor, "
           "band_mode);\n";
    out << "      const float sum = max(u_raw + v_raw + w_raw, 1e-6f);\n";
    out << "      const float3 dom = (u_raw / sum) * corner_a + (v_raw / sum) * corner_b + (w_raw "
           "/ "
           "sum) * corner_c;\n";
    out << "      const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "          payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
    out << "          payload.is_cp_indexed, dom);\n";
    out << std::format("      out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                       domain_fn_name, tm_args);
    out << "    }\n";
    out << "    const uint nxt_row = k + 1u;\n";
    out << "    for (uint c = tid; c < k; c += 32u) {\n";
    out << "      const uint p0 = c * 2u;\n";
    out << "      out_mesh.set_index(p0 * 3u + 0u, c);\n";
    out << "      out_mesh.set_index(p0 * 3u + 1u, c + 1u);\n";
    out << "      out_mesh.set_index(p0 * 3u + 2u, nxt_row + c);\n";
    out << "      if (c + 1u < k) {\n";
    out << "        const uint p1 = p0 + 1u;\n";
    out << "        out_mesh.set_index(p1 * 3u + 0u, c + 1u);\n";
    out << "        out_mesh.set_index(p1 * 3u + 1u, nxt_row + c + 1u);\n";
    out << "        out_mesh.set_index(p1 * 3u + 2u, nxt_row + c);\n";
    out << "      }\n";
    out << "    }\n";
    out << "    return;\n";
    out << "  }\n";
    // Adaptive Triangle: Center-fan split into 3 Mesh TGs (1 per side, <=18 verts, <=16 tris)
    out << "  if (payload.inside_seg_u <= 2u) {\n";
    out << "    const uint side = mesh_tg_id;\n";
    out << "    const uint n_edge = payload.edge_segs[side];\n";
    out << "    const float f_edge = payload.clamped_edge_factors[side];\n";
    out << "    const uint v_count = n_edge + 2u;\n";
    out << "    if (tid == 0u) { out_mesh.set_primitive_count(n_edge); }\n";
    out << "    for (uint vi = tid; vi < v_count; vi += 32u) {\n";
    out << "      float3 dom = float3(1.0f / 3.0f);\n";
    out << "      if (vi > 0u) {\n";
    out << "        const float t = xenos_tess_eval_coord(vi - 1u, n_edge, f_edge, "
           "payload.tess_mode);\n";
    out << "        if (side == 0u) { dom = float3(1.0f - t, t, 0.0f); }\n";
    out << "        else if (side == 1u) { dom = float3(0.0f, 1.0f - t, t); }\n";
    out << "        else { dom = float3(t, 0.0f, 1.0f - t); }\n";
    out << "      }\n";
    out << "      const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "          payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
    out << "          payload.is_cp_indexed, dom);\n";
    out << std::format("      out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                       domain_fn_name, tm_args);
    out << "    }\n";
    out << "    for (uint pi = tid; pi < n_edge; pi += 32u) {\n";
    out << "      out_mesh.set_index(pi * 3u + 0u, 0u);\n";
    out << "      out_mesh.set_index(pi * 3u + 1u, 1u + pi);\n";
    out << "      out_mesh.set_index(pi * 3u + 2u, 2u + pi);\n";
    out << "    }\n";
    out << "    return;\n";
    out << "  }\n";
    // Adaptive Triangle: 3 watertight border zippers
    out << "  const float inv_ni = 1.0f / float(payload.inside_seg_u);\n";
    out << "  const float major = 1.0f - 2.0f * inv_ni;\n";
    out << "  const float3 in_a = float3(major, inv_ni, inv_ni);\n";
    out << "  const float3 in_b = float3(inv_ni, major, inv_ni);\n";
    out << "  const float3 in_c = float3(inv_ni, inv_ni, major);\n";
    out << "  const uint m_inner = payload.inside_seg_u - 3u;\n";
    out << "  const uint side = mesh_tg_id - payload.interior_tg_count;\n";
    out << "  const uint n_outer = payload.edge_segs[side];\n";
    out << "  const float f_outer = payload.clamped_edge_factors[side];\n";
    out << "  const uint v_count = (n_outer + 1u) + (m_inner + 1u);\n";
    out << "  const uint p_count = n_outer + m_inner;\n";
    out << "  if (tid == 0u) { out_mesh.set_primitive_count(p_count); }\n";
    out << "  float3 out_s = float3(1.0f, 0.0f, 0.0f);\n";
    out << "  float3 out_e = float3(0.0f, 1.0f, 0.0f);\n";
    out << "  float3 in_s = in_a;\n";
    out << "  float3 in_e = in_b;\n";
    out << "  if (side == 1u) {\n";
    out << "    out_s = float3(0.0f, 1.0f, 0.0f);\n";
    out << "    out_e = float3(0.0f, 0.0f, 1.0f);\n";
    out << "    in_s = in_b;\n";
    out << "    in_e = in_c;\n";
    out << "  } else if (side == 2u) {\n";
    out << "    out_s = float3(0.0f, 0.0f, 1.0f);\n";
    out << "    out_e = float3(1.0f, 0.0f, 0.0f);\n";
    out << "    in_s = in_c;\n";
    out << "    in_e = in_a;\n";
    out << "  }\n";
    out << "  for (uint vi = tid; vi < v_count; vi += 32u) {\n";
    out << "    float3 dom;\n";
    out << "    if (vi <= n_outer) {\n";
    out << "      const float t = xenos_tess_eval_coord(vi, n_outer, f_outer, "
           "payload.tess_mode);\n";
    out << "      dom = mix(out_s, out_e, t);\n";
    out << "    } else {\n";
    out << "      const uint k = vi - (n_outer + 1u);\n";
    out << "      const float t = (m_inner > 0u) ? (float(k) / float(m_inner)) : 0.0f;\n";
    out << "      dom = mix(in_s, in_e, t);\n";
    out << "    }\n";
    out << "    const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "        payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
    out << "        payload.is_cp_indexed, dom);\n";
    out << std::format("    out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                       domain_fn_name, tm_args);
    out << "  }\n";
    out << "  if (tid == 0u) {\n";
    out << "    const uint inner_base = n_outer + 1u;\n";
    out << "    uint oi = 0u;\n";
    out << "    uint ii = 0u;\n";
    out << "    uint pi = 0u;\n";
    out << "    while (oi < n_outer || ii < m_inner) {\n";
    out << "      const bool step_outer = (ii >= m_inner) ||\n";
    out << "          (oi < n_outer && ((oi + 1u) * (m_inner + 1u) <= (ii + 1u) * (n_outer + "
           "1u)));\n";
    out << "      if (step_outer) {\n";
    out << "        out_mesh.set_index(pi * 3u + 0u, oi);\n";
    out << "        out_mesh.set_index(pi * 3u + 1u, oi + 1u);\n";
    out << "        out_mesh.set_index(pi * 3u + 2u, inner_base + ii);\n";
    out << "        ++oi;\n";
    out << "      } else {\n";
    out << "        out_mesh.set_index(pi * 3u + 0u, oi);\n";
    out << "        out_mesh.set_index(pi * 3u + 1u, inner_base + ii + 1u);\n";
    out << "        out_mesh.set_index(pi * 3u + 2u, inner_base + ii);\n";
    out << "        ++ii;\n";
    out << "      }\n";
    out << "      ++pi;\n";
    out << "    }\n";
    out << "  }\n";
    out << "}\n\n";

    // 3. Mesh Shader (Lines): kLinePatch tessellation calling guest xenos_domain_eval().
    out << std::format("[[mesh]] void {}(\n", tess_line_mesh_entry_point_name);
    out << "    XelloTessLineMeshOutput out_mesh,\n";
    out << "    const object_data XelloTessObjectPayload& payload [[payload]],\n";
    out << "    uint mesh_tg_id [[threadgroup_position_in_grid]],\n";
    out << "    uint tid [[thread_position_in_threadgroup]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
    out << std::format("    device {}uint* guest_ram [[buffer({})]]{}\n",
                       memexport_active ? "" : "const ", guest_ram_buffer_index,
                       !tm_decls.empty() ? "," : ") {");
    for (std::size_t i = 0U; i < tm_decls.size(); ++i) {
      out << tm_decls[i] << ((i + 1U < tm_decls.size()) ? ",\n" : ") {\n");
    }
    out << "  if (mesh_tg_id >= payload.total_mesh_tgs) {\n";
    out << "    if (tid == 0u) { out_mesh.set_primitive_count(0u); }\n";
    out << "    return;\n";
    out << "  }\n";
    out << "  const uint segs = clamp(payload.edge_segs.x, 1u, kXenosTessMaxLevel);\n";
    out << "  const uint v_count = segs + 1u;\n";
    out << "  if (tid == 0u) { out_mesh.set_primitive_count(segs); }\n";
    out << "  for (uint vi = tid; vi < v_count; vi += 32u) {\n";
    out << "    const float u = xenos_tess_eval_coord(vi, segs, payload.clamped_edge_factors.x, "
           "payload.tess_mode);\n";
    out << "    const float3 dom = float3(u, 0.0f, 0.0f);\n";
    out << "    const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "        payload.patch_topology, payload.patch_index, payload.cp_indices,\n";
    out << "        payload.is_cp_indexed, dom);\n";
    out << std::format("    out_mesh.set_vertex(vi, xenos_tess_to_stage_out({}({})));\n",
                       domain_fn_name, tm_args);
    out << "  }\n";
    out << "  for (uint si = tid; si < segs; si += 32u) {\n";
    out << "    out_mesh.set_index(si * 2u + 0u, si);\n";
    out << "    out_mesh.set_index(si * 2u + 1u, si + 1u);\n";
    out << "  }\n";
    out << "}\n";
  }

  if (domain_mode && compute_mode) {
    out << '\n';
    out << std::format("kernel void {}(\n", entry);
    out << "    uint2 gid [[thread_position_in_grid]],\n";
    out << std::format("    constant XelloSystemConstants& sys [[buffer({})]],\n",
                       system_constants_buffer_index);
    out << std::format("    constant float4* float_consts [[buffer({})]],\n",
                       float_constants_buffer_index);
    out << std::format("    constant XelloFetchConstants& fetch_consts [[buffer({})]],\n",
                       fetch_constants_buffer_index);
    out << std::format("    device {}uint* guest_ram [[buffer({})]],\n",
                       memexport_active ? "" : "const ", guest_ram_buffer_index);
    out << std::format("    constant XelloTessDrawParams& tess_params [[buffer({})]],\n",
                       tess_draw_params_buffer_index);
    std::vector<std::string> k_decls;
    std::string k_args = "dom, dom_idx, sys, float_consts, fetch_consts, guest_ram";
    for (const auto& tb : meta.texture_bindings) {
      k_decls.push_back(std::format("    {} tex_{} [[texture({})]]", TextureTypeMsl(tb.dimension),
                                    tb.fetch_slot, texture_binding_base + tb.fetch_slot));
      k_args += std::format(", tex_{}", tb.fetch_slot);
    }
    for (const std::uint32_t vf_slot : ctx.used_rgb_vfetch_slots) {
      k_decls.push_back(
          std::format("    texture_buffer<float, access::read> vfetch_rgb_{} [[texture({})]]",
                      vf_slot, vfetch_texture_buffer_base + vf_slot));
      k_args += std::format(", vfetch_rgb_{}", vf_slot);
    }
    for (const std::uint32_t smp_slot : ctx.used_samplers) {
      k_decls.push_back(std::format("    sampler smp_{} [[sampler({})]]", smp_slot,
                                    sampler_binding_base + smp_slot));
      k_args += std::format(", smp_{}", smp_slot);
    }
    out << std::format("    device const uint* tess_immediate_data [[buffer({})]]{}\n",
                       tess_immediate_buffer_index, !k_decls.empty() ? "," : ") {");
    for (std::size_t i = 0U; i < k_decls.size(); ++i) {
      out << k_decls[i] << ((i + 1U < k_decls.size()) ? ",\n" : ") {\n");
    }
    out << "  const uint local_vtx = gid.x;\n";
    out << "  const uint patch_id = gid.y;\n";
    out << "  if (patch_id >= tess_params.patch_count) {\n";
    out << "    return;\n";
    out << "  }\n";
    out << "  float4 raw_edges = float4(tess_params.uniform_tess_level);\n";
    out << "  float raw_u = tess_params.uniform_tess_level;\n";
    out << "  float raw_v = tess_params.uniform_tess_level;\n";
    out << "  if (tess_params.tess_mode == kXenosTessModeAdaptive) {\n";
    out << "    if ((tess_params.flags & kXenosTessFlagAdaptiveGuestFactors) != 0u) {\n";
    out << "      xenos_tess_read_adaptive_factors(guest_ram, tess_immediate_data, tess_params,\n";
    out << "                                       patch_id, raw_edges, raw_u, raw_v);\n";
    out << "    } else {\n";
    out << "      raw_edges = tess_params.edge_factors;\n";
    out << "      raw_u = tess_params.inside_factor_u;\n";
    out << "      raw_v = tess_params.inside_factor_v;\n";
    out << "    }\n";
    out << "  }\n";
    out << "  const float cu = xenos_tess_clamp_factor(\n";
    out << "      (tess_params.patch_topology == 2u && tess_params.tess_mode == "
           "kXenosTessModeAdaptive)\n";
    out << "          ? raw_edges.x : raw_u,\n";
    out << "      tess_params.min_tess_level, tess_params.max_tess_level);\n";
    out << "  const float cv = xenos_tess_clamp_factor(raw_v, tess_params.min_tess_level,\n";
    out << "                                           tess_params.max_tess_level);\n";
    out << "  const uint nu = xenos_tess_factor_to_segments(cu, tess_params.tess_mode);\n";
    out << "  const uint nv = xenos_tess_factor_to_segments(cv, tess_params.tess_mode);\n";
    out << "  float3 dom = float3(0.0f);\n";
    out << "  if (tess_params.patch_topology == kXenosTessTopoTriangle) {\n";
    out << "    const uint verts_per_patch = ((nu + 1u) * (nu + 2u)) / 2u;\n";
    out << "    if (local_vtx >= verts_per_patch) { return; }\n";
    out << "    uint row = 0u;\n";
    out << "    uint rem = local_vtx;\n";
    out << "    while (row <= nu && rem >= (nu - row + 1u)) {\n";
    out << "      rem -= (nu - row + 1u);\n";
    out << "      ++row;\n";
    out << "    }\n";
    out << "    const uint col = rem;\n";
    out << "    const uint a_idx = (nu >= (row + col)) ? (nu - row - col) : 0u;\n";
    out << "    const float w_raw = xenos_tess_eval_coord(row, nu, cu, tess_params.tess_mode);\n";
    out << "    const float v_raw = xenos_tess_eval_coord(col, nu, cu, tess_params.tess_mode);\n";
    out << "    const float u_raw = xenos_tess_eval_coord(a_idx, nu, cu, tess_params.tess_mode);\n";
    out << "    const float sum = max(u_raw + v_raw + w_raw, 1e-6f);\n";
    out << "    dom = float3(u_raw / sum, v_raw / sum, w_raw / sum);\n";
    out << "  } else if (tess_params.patch_topology == kXenosTessTopoQuad) {\n";
    out << "    const uint verts_per_patch = (nu + 1u) * (nv + 1u);\n";
    out << "    if (local_vtx >= verts_per_patch) { return; }\n";
    out << "    const uint iu = local_vtx % (nu + 1u);\n";
    out << "    const uint iv = local_vtx / (nu + 1u);\n";
    out << "    dom = float3(xenos_tess_eval_coord(iu, nu, cu, tess_params.tess_mode),\n";
    out << "                 xenos_tess_eval_coord(iv, nv, cv, tess_params.tess_mode), 0.0f);\n";
    out << "  } else {\n";
    out << "    const uint verts_per_patch = nu + 1u;\n";
    out << "    if (local_vtx >= verts_per_patch) { return; }\n";
    out << "    dom = float3(xenos_tess_eval_coord(local_vtx, nu, cu, tess_params.tess_mode), "
           "0.0f, "
           "0.0f);\n";
    out << "  }\n";
    out << "  uint patch_index = 0u;\n";
    out << "  uint4 cp_indices = uint4(0u);\n";
    out << "  uint is_cp_indexed = 0u;\n";
    out << "  xenos_tess_resolve_patch_indices(guest_ram, tess_immediate_data, tess_params,\n";
    out << "                                   patch_id, patch_index, cp_indices, "
           "is_cp_indexed);\n";
    out << "  const float4 dom_idx = xenos_tess_build_domain_indices(\n";
    out << "      tess_params.patch_topology, patch_index, cp_indices, is_cp_indexed, dom);\n";
    out << std::format("  (void){}({});\n", domain_fn_name, k_args);
    out << "}\n";
  }

  result.msl_source = out.str();
  result.warnings = std::move(ctx.warnings);
  result.ok = true;
  return result;
}

std::uint32_t PackD3D9StateFlags(const RegisterFile& regs, bool half_pixel_offset_enable) noexcept {
  const RbColorControl color_control = regs.rb_color_control();
  const PaClVteCntl vte = regs.pa_cl_vte_cntl();
  const InterpolatorQualifierMasks interp_q = ComputeInterpolatorQualifierMasks(regs);
  return PackD3D9StateFlags(
      color_control.alpha_test_enable(), static_cast<std::uint32_t>(color_control.alpha_func()),
      regs.pa_su_vtx_cntl().pix_center(), vte.vtx_xy_fmt(), vte.vtx_z_fmt(), vte.vtx_w0_fmt(),
      regs.pa_cl_clip_cntl().dx_clip_space_def(), half_pixel_offset_enable,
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
  if (ic.raw == 0U) {
    return masks;
  }
  const SqProgramCntl prog = regs.sq_program_cntl();
  const SqContextMisc misc = regs.sq_context_misc();
  const std::uint32_t param_gen_excl_mask =
      (prog.param_gen() && misc.param_gen_pos() < max_interpolators) ? ~(1U << misc.param_gen_pos())
                                                                     : 0xFFFFU;
  // SQ_INTERPOLATOR_CNTL[15:0] param_shade: bit i == 0 => flat, bit i == 1 => smooth.
  // Uninitialized register (ic.raw == 0) already returned early above; param_gen_pos (VPOS/VFACE)
  // is per-pixel rasterizer-generated and never flat/centroid qualified.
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
