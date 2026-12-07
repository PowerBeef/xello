// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "msl4_emit_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <format>
#include <sstream>
#include <string>
#include <string_view>

namespace xello::gpu::ucode::detail {

namespace {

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

}  // namespace

void EmitVFetchHelpers(std::ostringstream& out) {
  out << "// Pull-model vfetch helpers reading directly from zero-copy UMA guest_ram.\n";
  out << "inline uint xenos_load_u32(device const uint* guest_ram, long word_idx, uint limit,\n";
  out << "                           uint endian) {\n";
  out << "  if (word_idx < 0l || ulong(word_idx) >= min(ulong(limit), 0x08000000ul)) {\n";
  out << "    return 0u;\n";
  out << "  }\n";
  out << "  return xenos_swap_u32(guest_ram[uint(word_idx) & 0x07FFFFFFu], endian);\n";
  out << "}\n\n";

  out << "inline float xenos_norm_s(int v, float scale, float inv_range = 0.0f,\n";
  out << "                          bool rf_no_zero = false) {\n";
  out << "  return rf_no_zero ? ((2.0f * float(v) + 1.0f) * inv_range)\n";
  out << "                    : max(float(v) * scale, -1.0f);\n";
  out << "}\n\n";

  out << "inline float4 xenos_vfetch_32_float(device const uint* ram, long w, uint lim, uint e) "
         "{\n";
  out << "  return float4(as_type<float>(xenos_load_u32(ram, w, lim, e)), 0.0f, 0.0f, 1.0f);\n";
  out << "}\n";

  out << "inline float4 xenos_vfetch_32_32_float(device const uint* ram, long w, uint lim,\n";
  out << "                                       uint e) {\n";
  out << "  return float4(as_type<float>(xenos_load_u32(ram, w, lim, e)),\n";
  out << "                as_type<float>(xenos_load_u32(ram, w + 1l, lim, e)), 0.0f, 1.0f);\n";
  out << "}\n";

  out << "inline float4 xenos_vfetch_32_32_32_float(device const uint* ram, long w, uint lim,\n";
  out << "                                          uint e) {\n";
  out << "  return float4(as_type<float>(xenos_load_u32(ram, w, lim, e)),\n";
  out << "                as_type<float>(xenos_load_u32(ram, w + 1l, lim, e)),\n";
  out << "                as_type<float>(xenos_load_u32(ram, w + 2l, lim, e)), 1.0f);\n";
  out << "}\n";

  out << "inline float4 xenos_vfetch_32_32_32_32_float(device const uint* ram, long w, uint "
         "lim,\n";
  out << "                                             uint e) {\n";
  out << "  return float4(as_type<float>(xenos_load_u32(ram, w, lim, e)),\n";
  out << "                as_type<float>(xenos_load_u32(ram, w + 1l, lim, e)),\n";
  out << "                as_type<float>(xenos_load_u32(ram, w + 2l, lim, e)),\n";
  out << "                as_type<float>(xenos_load_u32(ram, w + 3l, lim, e)));\n";
  out << "}\n";

  out << "inline float4 xenos_vfetch_16_16_float(device const uint* ram, long w, uint lim,\n";
  out << "                                       uint e) {\n";
  out << "  half2 h = as_type<half2>(xenos_load_u32(ram, w, lim, e));\n";
  out << "  return float4(float(h.x), float(h.y), 0.0f, 1.0f);\n";
  out << "}\n";

  out << "inline float4 xenos_vfetch_16_16_16_16_float(device const uint* ram, long w, uint "
         "lim,\n";
  out << "                                             uint e) {\n";
  out << "  half2 lo = as_type<half2>(xenos_load_u32(ram, w, lim, e));\n";
  out << "  half2 hi = as_type<half2>(xenos_load_u32(ram, w + 1l, lim, e));\n";
  out << "  return float4(float(lo.x), float(lo.y), float(hi.x), float(hi.y));\n";
  out << "}\n";

  out << "inline float4 xenos_vfetch_8_8_8_8(device const uint* ram, long w, uint lim, uint e,\n";
  out << "                                   bool is_signed, bool is_norm,\n";
  out << "                                   bool rf_no_zero = false) {\n";
  out << "  uint raw = xenos_load_u32(ram, w, lim, e);\n";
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

  out << "inline float4 xenos_vfetch_d3dcolor(device const uint* ram, long w, uint lim, uint e) "
         "{\n";
  out << "  float4 rgba = xenos_vfetch_8_8_8_8(ram, w, lim, e, false, true);\n";
  out << "  return rgba.zyxw;\n";
  out << "}\n";

  out << "inline float4 xenos_vfetch_2_10_10_10(device const uint* ram, long w, uint lim, uint "
         "e,\n";
  out << "                                      bool is_signed, bool is_norm,\n";
  out << "                                      bool rf_no_zero = false) {\n";
  out << "  uint raw = xenos_load_u32(ram, w, lim, e);\n";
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

  out << "inline float4 xenos_vfetch_16_16(device const uint* ram, long w, uint lim, uint e,\n";
  out << "                                 bool is_signed, bool is_norm,\n";
  out << "                                 bool rf_no_zero = false) {\n";
  out << "  uint raw = xenos_load_u32(ram, w, lim, e);\n";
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

  out << "inline float4 xenos_vfetch_16_16_16_16(device const uint* ram, long w, uint lim, uint "
         "e,\n";
  out << "                                       bool is_signed, bool is_norm,\n";
  out << "                                       bool rf_no_zero = false) {\n";
  out << "  uint lo = xenos_load_u32(ram, w, lim, e);\n";
  out << "  uint hi = xenos_load_u32(ram, w + 1l, lim, e);\n";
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

  out << "inline float4 xenos_vfetch_10_11_11(device const uint* ram, long w, uint lim, uint e,\n";
  out << "                                    bool is_signed, bool is_norm,\n";
  out << "                                    bool rf_no_zero = false) {\n";
  out << "  uint raw = xenos_load_u32(ram, w, lim, e);\n";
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

  out << "inline float4 xenos_vfetch_11_11_10(device const uint* ram, long w, uint lim, uint e,\n";
  out << "                                    bool is_signed, bool is_norm,\n";
  out << "                                    bool rf_no_zero = false) {\n";
  out << "  uint raw = xenos_load_u32(ram, w, lim, e);\n";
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

  out << "inline float4 xenos_vfetch_32_int(device const uint* ram, long w, uint lim, uint e,\n";
  out << "                                  uint comps, bool is_signed, bool is_norm) {\n";
  out << "  float4 res = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
  out << "  for (uint i = 0u; i < comps; ++i) {\n";
  out << "    uint raw = xenos_load_u32(ram, w + long(i), lim, e);\n";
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

void EmitMemExportHelpers(std::ostringstream& out, bool emit_ps_memexport_queue,
                          std::uint32_t ps_queue_capacity) {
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
    // Compute signed base_word + signed (vidx * stride + offset) BEFORE bounds-checking so
    // negative signed vfetch offsets relative to fc.x are never prematurely clamped to 0, and
    // enforce fc.y[29:0] (size_dwords) per-word upper bounds cleanly.
    out << ip
        << std::format("long {0}_word = long({0}_fc.x >> 2u) + long({0}_vidx * {1} + ({2}));\n",
                       var, static_cast<std::int32_t>(vf.stride), vf.offset);
    out << ip << std::format("uint {0}_size = {0}_fc.y & 0x3FFFFFFFu;\n", var);
    out << ip
        << std::format("uint {0}_limit = ({0}_size != 0u) ? (({0}_fc.x >> 2u) + {0}_size) : 0u;\n",
                       var);
    out << ip << std::format("uint {0}_end = {0}_fc.y >> 30u;\n", var);

    const char* s_flag = vf.is_signed ? "true" : "false";
    const char* n_flag = vf.is_normalized ? "true" : "false";
    const char* rf_tail = (vf.is_signed && vf.is_normalized && vf.signed_rf_mode) ? ", true" : "";
    std::string call;
    switch (vf.format) {
      case VertexFormat::k32_32_32_32Float:
        call = std::format(
            "xenos_vfetch_32_32_32_32_float(guest_ram, {0}_word, {0}_limit, {0}_end)", var);
        break;
      case VertexFormat::k32_32_32Float:
        call = std::format("xenos_vfetch_32_32_32_float(guest_ram, {0}_word, {0}_limit, {0}_end)",
                           var);
        break;
      case VertexFormat::k32_32Float:
        call =
            std::format("xenos_vfetch_32_32_float(guest_ram, {0}_word, {0}_limit, {0}_end)", var);
        break;
      case VertexFormat::k32Float:
        call = std::format("xenos_vfetch_32_float(guest_ram, {0}_word, {0}_limit, {0}_end)", var);
        break;
      case VertexFormat::k16_16_16_16Float:
        call = std::format(
            "xenos_vfetch_16_16_16_16_float(guest_ram, {0}_word, {0}_limit, {0}_end)", var);
        break;
      case VertexFormat::k16_16Float:
        call =
            std::format("xenos_vfetch_16_16_float(guest_ram, {0}_word, {0}_limit, {0}_end)", var);
        break;
      case VertexFormat::k8_8_8_8:
        call = std::format(
            "xenos_vfetch_8_8_8_8(guest_ram, {0}_word, {0}_limit, {0}_end, {1}, {2}{3})", var,
            s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k2_10_10_10:
        call = std::format(
            "xenos_vfetch_2_10_10_10(guest_ram, {0}_word, {0}_limit, {0}_end, {1}, {2}{3})", var,
            s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k16_16:
        call =
            std::format("xenos_vfetch_16_16(guest_ram, {0}_word, {0}_limit, {0}_end, {1}, {2}{3})",
                        var, s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k16_16_16_16:
        call = std::format(
            "xenos_vfetch_16_16_16_16(guest_ram, {0}_word, {0}_limit, {0}_end, {1}, {2}{3})", var,
            s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k10_11_11:
        call = std::format(
            "xenos_vfetch_10_11_11(guest_ram, {0}_word, {0}_limit, {0}_end, {1}, {2}{3})", var,
            s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k11_11_10:
        call = std::format(
            "xenos_vfetch_11_11_10(guest_ram, {0}_word, {0}_limit, {0}_end, {1}, {2}{3})", var,
            s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k32:
        call = std::format(
            "xenos_vfetch_32_int(guest_ram, {0}_word, {0}_limit, {0}_end, 1u, {1}, {2})", var,
            s_flag, n_flag);
        break;
      case VertexFormat::k32_32:
        call = std::format(
            "xenos_vfetch_32_int(guest_ram, {0}_word, {0}_limit, {0}_end, 2u, {1}, {2})", var,
            s_flag, n_flag);
        break;
      case VertexFormat::k32_32_32_32:
        call = std::format(
            "xenos_vfetch_32_int(guest_ram, {0}_word, {0}_limit, {0}_end, 4u, {1}, {2})", var,
            s_flag, n_flag);
        break;
      case VertexFormat::k8:
      case VertexFormat::k8_8:
        call = std::format(
            "xenos_vfetch_8_8_8_8(guest_ram, {0}_word, {0}_limit, {0}_end, {1}, {2}{3})", var,
            s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k16:
        call =
            std::format("xenos_vfetch_16_16(guest_ram, {0}_word, {0}_limit, {0}_end, {1}, {2}{3})",
                        var, s_flag, n_flag, rf_tail);
        break;
      case VertexFormat::k16Float:
        call =
            std::format("xenos_vfetch_16_16_float(guest_ram, {0}_word, {0}_limit, {0}_end)", var);
        break;
      default:
        call = std::format(
            "xenos_vfetch_32_32_32_32_float(guest_ram, {0}_word, {0}_limit, {0}_end)", var);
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
      // Authentic ATI Xenos R500 `getGradients` channel layout: (dfdx(u), dfdy(u), dfdx(v),
      // dfdy(v)). Retail Loop-Blinn vector-font shaders use `getGradients1D r0.x__y, r2.x` to
      // fetch `(dfdx(r2.x), dfdy(r2.x))` into `(r0.x, r0.w)`.
      out << ip << std::format("float2 {}_uv = float2({}, {});\n", var, cx, cy);
      out << ip << std::format("float2 {}_dx = dfdx({}_uv);\n", var, var);
      out << ip << std::format("float2 {}_dy = dfdy({}_uv);\n", var, var);
      out << ip
          << std::format("float4 {0} = float4({0}_dx.x, {0}_dy.x, {0}_dx.y, {0}_dy.y);\n", var);
    } else {
      out << ip << std::format("float4 {} = float4(0.0f);\n", var);
    }
  } else if (tf.opcode == FetchOpcode::kGetTextureWeights) {
    if (eff_dim == TextureDimension::k1D) {
      if (tf.unnormalized_coords) {
        out << ip
            << std::format("float4 {} = float4(fract({} - 0.5f), 0.0f, 0.0f, 0.0f);\n", var, cx);
      } else {
        out << ip
            << std::format(
                   "float4 {} = float4(fract({} * float({}.get_width()) - 0.5f), "
                   "0.0f, 0.0f, 0.0f);\n",
                   var, cx, tex);
      }
    } else if (eff_dim == TextureDimension::k2D) {
      if (tf.unnormalized_coords) {
        out << ip
            << std::format("float4 {} = float4(fract(float2({}, {}) - 0.5f), 0.0f, 0.0f);\n", var,
                           cx, cy);
      } else {
        out << ip
            << std::format(
                   "float4 {} = float4(fract(float2({}, {}) * float2(float({}.get_width()), "
                   "float({}.get_height())) - 0.5f), 0.0f, 0.0f);\n",
                   var, cx, cy, tex, tex);
      }
    } else if (eff_dim == TextureDimension::k3D) {
      if (tf.unnormalized_coords) {
        out << ip
            << std::format("float4 {} = float4(fract(float3({}, {}, {}) - 0.5f), 0.0f);\n", var, cx,
                           cy, cz);
      } else {
        out << ip
            << std::format(
                   "float4 {} = float4(fract(float3({}, {}, {}) * float3(float({}.get_width()), "
                   "float({}.get_height()), float({}.get_depth())) - 0.5f), 0.0f);\n",
                   var, cx, cy, cz, tex, tex, tex);
      }
    } else {
      // Cube: Xenos getWeightsCube receives face-biased (s, t) in [1, 2].
      if (tf.unnormalized_coords) {
        out << ip
            << std::format("float4 {} = float4(fract(float2({}, {}) - 0.5f), 0.0f, 0.0f);\n", var,
                           cx, cy);
      } else {
        out << ip
            << std::format(
                   "float4 {} = float4(fract(float2({} - 1.0f, {} - 1.0f) * "
                   "float2(float({}.get_width()), float({}.get_height())) - 0.5f), 0.0f, 0.0f);\n",
                   var, cx, cy, tex, tex);
      }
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
      const float instr_bias_val = static_cast<float>(tf.lod_bias) / 16.0F;
      if (tf.mip_filter == TextureFilter::kBaseMap) {
        // MipFilter=basemap disables mipmap selection and forces sampling from base level 0.
        extra_args = ", level(0.0f)";
      } else if (tf.use_register_gradients) {
        if (tf.lod_bias != 0) {
          const std::string grad_scale = FormatFloat(std::exp2(instr_bias_val));
          if (eff_dim == TextureDimension::k2D) {
            extra_args =
                std::format(", gradient2d(tex_grad_h.xy * {0}, tex_grad_v.xy * {0})", grad_scale);
          } else if (eff_dim == TextureDimension::k3D) {
            extra_args =
                std::format(", gradient3d(tex_grad_h * {0}, tex_grad_v * {0})", grad_scale);
          } else if (eff_dim == TextureDimension::kCube) {
            extra_args =
                std::format(", gradientcube(tex_grad_h * {0}, tex_grad_v * {0})", grad_scale);
          }
        } else if (eff_dim == TextureDimension::k2D) {
          extra_args = ", gradient2d(tex_grad_h.xy, tex_grad_v.xy)";
        } else if (eff_dim == TextureDimension::k3D) {
          extra_args = ", gradient3d(tex_grad_h, tex_grad_v)";
        } else if (eff_dim == TextureDimension::kCube) {
          extra_args = ", gradientcube(tex_grad_h, tex_grad_v)";
        }
      } else if (tf.use_register_lod) {
        if (tf.lod_bias > 0) {
          extra_args = std::format(", level(tex_reg_lod + {})", FormatFloat(instr_bias_val));
        } else if (tf.lod_bias < 0) {
          extra_args = std::format(", level(tex_reg_lod - {})", FormatFloat(-instr_bias_val));
        } else {
          extra_args = ", level(tex_reg_lod)";
        }
      } else if (!is_pixel || !tf.use_computed_lod) {
        // Vertex shaders and non-computed-LOD fetches require explicit level() in MSL 4.1;
        // honor both per-instruction lod_bias and sampler SQ_TEX_4 lod_bias before clamping.
        if (tf.lod_bias != 0) {
          extra_args =
              std::format(", level(max(0.0f, {} + xenos_sampler_lod_bias(fetch_consts, {}u)))",
                          FormatFloat(instr_bias_val), tex_slot_idx);
        } else {
          extra_args = std::format(", level(max(0.0f, xenos_sampler_lod_bias(fetch_consts, {}u)))",
                                   tex_slot_idx);
        }
      } else if (tf.lod_bias != 0) {
        extra_args = std::format(", bias({} + xenos_sampler_lod_bias(fetch_consts, {}u))",
                                 FormatFloat(instr_bias_val), tex_slot_idx);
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

void EmitMemExportExportStmt(const IrExportStmt& ex, const std::string& src, bool scalar_src,
                             EmitterContext& ctx, std::ostringstream& out, std::uint32_t indent) {
  const std::string ip = Indent(indent);
  switch (ex.target) {
    case IrExportTarget::kMemExportAddr:
      if (ctx.memexport_active) {
        const std::uint32_t me_indent = ctx.ps_memexport_guard ? (indent + 1U) : indent;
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
        const std::uint32_t me_indent = ctx.ps_memexport_guard ? (indent + 1U) : indent;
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
    default:
      break;
  }
}

}  // namespace xello::gpu::ucode::detail
