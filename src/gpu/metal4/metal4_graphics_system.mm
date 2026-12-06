// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/metal4_graphics_system.h"

#include "metal4_internal.h"
#include "presentation/present_types.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/base/threading.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/primitive_processor.h"
#include "xello/gpu/common/registers.h"
#include "xello/gpu/ucode/module_info.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/memory/dirty_tracker.h"
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"
#include "xello/memory/module_info.h"

#include <mach/mach_time.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace xello::gpu::metal4 {

namespace {

constexpr std::uint32_t k_min_vblank_interval_us = 100U;
constexpr std::uint32_t k_min_rt_dim = 1U;
constexpr std::uint32_t k_max_rt_dim = 4096U;
constexpr std::size_t k_readback_row_alignment = 256U;
constexpr std::string_view k_readback_mode_cvar_name = "gpu.readback_mode";
constexpr std::string_view k_half_pixel_offset_cvar_name = "gpu.half_pixel_offset";
constexpr std::string_view k_resolution_scale_cvar_name = "gpu.resolution_scale";
constexpr std::uint32_t k_min_resolution_scale = 1U;
constexpr std::uint32_t k_max_resolution_scale = 3U;
constexpr std::uint32_t k_reg_dc_lut_pwl_data = 0x1925U;
constexpr std::uint32_t k_identity_swizzle_word = 0x688U;
constexpr std::uint32_t k_swap_rb_swizzle_word = 0x60AU;

// Avivo display controller D1MODE_INT_STATUS / D1MODE_VBLANK_STATUS (MMIO 0x7FC86544 -> reg
// 0x1951): retail d3d9.lib's VBlank ISR tests bit 0 (0x1) before running its VBlank handler
// (clearing SCRATCH_REG1 for VSync-throttled titles) and acknowledges via MMIO write.
constexpr std::uint32_t k_reg_d1mode_int_status = 0x1951U;
constexpr std::uint32_t k_d1mode_vblank_status_bit = 0x1U;

[[nodiscard]] MTLCompareFunction MapCompareFunction(CompareFunction fn) noexcept {
  switch (fn) {
    case CompareFunction::kNever:
      return MTLCompareFunctionNever;
    case CompareFunction::kLess:
      return MTLCompareFunctionLess;
    case CompareFunction::kEqual:
      return MTLCompareFunctionEqual;
    case CompareFunction::kLessEqual:
      return MTLCompareFunctionLessEqual;
    case CompareFunction::kGreater:
      return MTLCompareFunctionGreater;
    case CompareFunction::kNotEqual:
      return MTLCompareFunctionNotEqual;
    case CompareFunction::kGreaterEqual:
      return MTLCompareFunctionGreaterEqual;
    case CompareFunction::kAlways:
      return MTLCompareFunctionAlways;
  }
  return MTLCompareFunctionAlways;
}

[[nodiscard]] MTLStencilOperation MapStencilOp(StencilOp op) noexcept {
  switch (op) {
    case StencilOp::kKeep:
      return MTLStencilOperationKeep;
    case StencilOp::kZero:
      return MTLStencilOperationZero;
    case StencilOp::kReplace:
      return MTLStencilOperationReplace;
    case StencilOp::kIncrClamp:
      return MTLStencilOperationIncrementClamp;
    case StencilOp::kDecrClamp:
      return MTLStencilOperationDecrementClamp;
    case StencilOp::kInvert:
      return MTLStencilOperationInvert;
    case StencilOp::kIncrWrap:
      return MTLStencilOperationIncrementWrap;
    case StencilOp::kDecrWrap:
      return MTLStencilOperationDecrementWrap;
  }
  return MTLStencilOperationKeep;
}

// D3D9-GAP-04: Canonical 64-bit Tier-A MTLDepthStencilState cache key. Fields that do not affect
// the resulting Metal state (Z func/write when Z is disabled, stencil fields when stencil is
// disabled, back-face fields when two-sided stencil is disabled) are normalized to zero so
// semantically identical register states share one MTLDepthStencilState.
[[nodiscard]] std::uint64_t BuildDepthStencilKey(const RbDepthControl& dc,
                                                 const RbStencilRefMask& front_rm,
                                                 const RbStencilRefMask& back_rm) noexcept {
  std::uint64_t key = 0U;
  if (dc.z_enable()) {
    key |= 1ULL | (dc.z_write_enable() ? 2ULL : 0ULL) |
           (static_cast<std::uint64_t>(dc.z_func()) << 2U);
  }
  if (dc.stencil_enable()) {
    key |= 1ULL << 5U;
    // RB_DEPTHCONTROL[19:8] = front stencil func/fail/zpass/zfail.
    key |= static_cast<std::uint64_t>(dc.raw & 0x000FFF00U);
    key |= static_cast<std::uint64_t>(front_rm.stencil_mask()) << 32U;
    key |= static_cast<std::uint64_t>(front_rm.stencil_write_mask()) << 40U;
    if (dc.backface_enable()) {
      key |= 1ULL << 6U;
      // RB_DEPTHCONTROL[31:20] = back stencil func/fail/zpass/zfail.
      key |= static_cast<std::uint64_t>(dc.raw & 0xFFF00000U);
      key |= static_cast<std::uint64_t>(back_rm.stencil_mask()) << 48U;
      key |= static_cast<std::uint64_t>(back_rm.stencil_write_mask()) << 56U;
    }
  }
  return key;
}

[[nodiscard]] MTLCullMode MapCullMode(CullMode mode) noexcept {
  switch (mode) {
    case CullMode::kNone:
      return MTLCullModeNone;
    case CullMode::kFront:
      return MTLCullModeFront;
    case CullMode::kBack:
    case CullMode::kFrontAndBack:
      return MTLCullModeBack;
  }
  return MTLCullModeNone;
}

[[nodiscard]] MTLPrimitiveType MapPrimitiveType(PrimitiveType type, bool* supported) noexcept {
  *supported = true;
  switch (type) {
    case PrimitiveType::kPointList:
      return MTLPrimitiveTypePoint;
    case PrimitiveType::kLineList:
      return MTLPrimitiveTypeLine;
    case PrimitiveType::kLineStrip:
    case PrimitiveType::k2DLineStrip:
      return MTLPrimitiveTypeLineStrip;
    case PrimitiveType::kTriangleList:
    case PrimitiveType::kTriangleWithWFlags:
      return MTLPrimitiveTypeTriangle;
    case PrimitiveType::kTriangleStrip:
    case PrimitiveType::k2DTriStrip:
      return MTLPrimitiveTypeTriangleStrip;
    default:
      *supported = false;
      return MTLPrimitiveTypeTriangle;
  }
}

[[nodiscard]] std::array<float, 4U> UnpackClearColorArray(
    ColorRenderTargetFormat fmt, std::uint32_t rb_clear_color,
    std::uint32_t rb_clear_color_hi) noexcept {
  return UnpackEdramClearColor(fmt, rb_clear_color, rb_clear_color_hi);
}

struct DualSourceBlendAnalysis {
  bool dual_source_rt0 = false;
  bool mrt_conflict = false;
};

[[nodiscard]] DualSourceBlendAnalysis AnalyzeDualSourceState(const RegisterFile& regs) noexcept {
  if (regs.rb_mode_control().edram_mode() == EdramMode::kDepthOnly) {
    return {};
  }
  const RbBlendControl bc0 = regs.rb_blend_control(0U);
  const bool rt0_dual = (bc0.raw != 0U) && bc0.UsesDualSourceBlend();
  const RbColorMask cmask = regs.rb_color_mask();
  bool other_dual = false;
  bool other_rt_writes = false;
  for (std::uint32_t i = 1U; i < 4U; ++i) {
    const RbBlendControl bci = regs.rb_blend_control(i);
    if (bci.raw != 0U && bci.UsesDualSourceBlend()) {
      other_dual = true;
    }
    if (cmask.write_mask(i) != 0U) {
      other_rt_writes = true;
    }
  }
  const bool mrt_conflict = other_dual || (rt0_dual && other_rt_writes);
  return DualSourceBlendAnalysis{
      .dual_source_rt0 = rt0_dual && !mrt_conflict,
      .mrt_conflict = mrt_conflict,
  };
}

[[nodiscard]] std::uint32_t BuildTextureSlotMask(const ucode::ShaderMetadata& md) noexcept {
  std::uint32_t mask = 0U;
  for (const auto& tb : md.texture_bindings) {
    if (tb.fetch_slot < ucode::max_texture_bindings) {
      mask |= (1U << tb.fetch_slot);
    }
  }
  return mask;
}

[[nodiscard]] MTLPixelFormat MapRgbVFetchPixelFormat(const ucode::RgbVFetchBinding& binding,
                                                     std::uint32_t* out_elem_bytes) noexcept {
  // Only true packed 3-component Xenos vertex formats are eligible for Metal 4.1 read-only RGB*
  // texture_buffer views; 1-, 2-, and 4-component formats must never alias 3-component strides.
  switch (binding.format) {
    case ucode::VertexFormat::k32_32_32Float:
      *out_elem_bytes = 12U;
      return MTLPixelFormatRGB32Float;
    default:
      *out_elem_bytes = 0U;
      return MTLPixelFormatInvalid;
  }
}

[[nodiscard]] constexpr bool IsSrgbDrawablePixelFormat(MTLPixelFormat fmt) noexcept {
  return fmt == MTLPixelFormatBGRA8Unorm_sRGB || fmt == MTLPixelFormatRGBA8Unorm_sRGB;
}

[[nodiscard]] constexpr bool IsFloatLinearPresentPixelFormat(MTLPixelFormat fmt) noexcept {
  return fmt == MTLPixelFormatRGBA16Float || fmt == MTLPixelFormatBGR10_XR ||
         fmt == MTLPixelFormatBGRA10_XR;
}

[[nodiscard]] constexpr bool IsNativeBcPwlFormat(TextureFormat fmt) noexcept {
  switch (fmt) {
    case TextureFormat::k_DXT1:
    case TextureFormat::k_DXT1_AS_16_16_16_16:
    case TextureFormat::k_DXT2_3:
    case TextureFormat::k_DXT2_3_AS_16_16_16_16:
    case TextureFormat::k_DXT4_5:
    case TextureFormat::k_DXT4_5_AS_16_16_16_16:
    case TextureFormat::k_DXT5A:
    case TextureFormat::k_DXN:
      return true;
    default:
      return false;
  }
}

// Computes the 4-bit post-swizzle channel mask for native BC textures (DXT1..5, DXT5A/BC4,
// DXN/BC5) that carry SQ_TEX_0 TextureSign::kUnsignedBiased (remapping [0, 1] -> [-1, 1] after
// hardware BC unorm sampling & MTLTextureSwizzleChannels).
[[nodiscard]] constexpr std::uint32_t ComputeNativeBcPostSampleBiasMask(
    const TextureFetchConstant& tfc, const TextureFormatInfo& fmt_info) noexcept {
  if (tfc.type() != 2U || fmt_info.decode_mode != DecodeMode::kNativeBC) {
    return 0U;
  }
  const std::array<TextureSign, 4U> signs = {tfc.sign_x(), tfc.sign_y(), tfc.sign_z(),
                                             tfc.sign_w()};
  if (signs[0] != TextureSign::kUnsignedBiased && signs[1] != TextureSign::kUnsignedBiased &&
      signs[2] != TextureSign::kUnsignedBiased && signs[3] != TextureSign::kUnsignedBiased) {
    return 0U;
  }
  const std::array<SwizzleChannel, 4U> fetch_swiz = DecodeTextureSwizzle(tfc.swizzle());
  std::uint32_t mask = 0U;
  for (std::uint32_t out_c = 0U; out_c < 4U; ++out_c) {
    const auto lane = static_cast<std::uint32_t>(fetch_swiz[out_c]);
    if (lane >= 4U) {
      continue;
    }
    const auto src_idx = static_cast<std::uint32_t>(fmt_info.default_swizzle[lane]);
    if (src_idx < 4U && signs[src_idx] == TextureSign::kUnsignedBiased) {
      mask |= (1U << out_c);
    }
  }
  return mask;
}

[[nodiscard]] constexpr bool IsHdrOrFloatResolveFormat(ColorFormat fmt) noexcept {
  switch (fmt) {
    case ColorFormat::k_16_16_16_16:
    case ColorFormat::k_16_16_EXPAND:
    case ColorFormat::k_16_16_16_16_EXPAND:
    case ColorFormat::k_16_FLOAT:
    case ColorFormat::k_16_16_FLOAT:
    case ColorFormat::k_16_16_16_16_FLOAT:
    case ColorFormat::k_32_FLOAT:
    case ColorFormat::k_32_32_FLOAT:
    case ColorFormat::k_32_32_32_32_FLOAT:
    case ColorFormat::k_2_10_10_10_AS_16_16_16_16:
    case ColorFormat::k_10_11_11_AS_16_16_16_16:
    case ColorFormat::k_11_11_10_AS_16_16_16_16:
    case ColorFormat::k_2_10_10_10_FLOAT:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] constexpr bool IsFaceCullableTopology(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::kTriangleList:
    case PrimitiveType::kTriangleFan:
    case PrimitiveType::kTriangleStrip:
    case PrimitiveType::kTriangleWithWFlags:
    case PrimitiveType::k2DTriStrip:
    case PrimitiveType::kQuadList:
    case PrimitiveType::kQuadStrip:
    case PrimitiveType::kPolygon:
    case PrimitiveType::kTrianglePatch:
    case PrimitiveType::kQuadPatch:
      return true;
    default:
      return false;
  }
}

void PackFetchConstants(const RegisterFile& regs,
                        ucode::XelloFetchConstantsLayout* out_layout) noexcept {
  for (std::uint32_t i = 0U; i < ucode::max_vertex_fetch_slots; ++i) {
    const VertexFetchConstant vfc = regs.GetVertexFetchConstant(i);
    std::uint32_t phys = 0U;
    if (!CommandProcessor::NormalizePhysicalAddress(vfc.address(), &phys)) {
      phys = vfc.address() & xello::memory::physical_address_mask;
    }
    out_layout->vertex_fetch[i][0] = phys;
    out_layout->vertex_fetch[i][1] =
        (vfc.size_dwords() & 0x3FFFFFFFU) | (static_cast<std::uint32_t>(vfc.endian()) << 30U);
  }
  for (std::uint32_t i = 0U; i < ucode::max_texture_fetch_slots; ++i) {
    const TextureFetchConstant tfc = regs.GetTextureFetchConstant(i);
    std::uint32_t tex_w = tfc.width_2d();
    std::uint32_t tex_h = tfc.height_2d();
    std::uint32_t tex_d = tfc.stacked() ? tfc.depth_stack() : 1U;
    switch (tfc.dimension()) {
      case TextureDimension::k1D:
        tex_w = std::min<std::uint32_t>(tfc.width_1d(), 0xFFFFU);
        tex_h = 1U;
        tex_d = 1U;
        break;
      case TextureDimension::k3D:
        tex_w = tfc.width_3d();
        tex_h = tfc.height_3d();
        tex_d = tfc.depth_3d();
        break;
      case TextureDimension::k2D:
      case TextureDimension::kCube:
        break;
    }
    out_layout->texture_fetch[i][0] = (tex_w & 0xFFFFU) | ((tex_h & 0xFFFFU) << 16U);
    out_layout->texture_fetch[i][1] = (tex_d & 0xFFFFU) | ((tfc.mip_max_level() & 0xFFFFU) << 16U);
    const bool vol_point_z = (tfc.type() == 2U) && (tfc.dimension() == TextureDimension::k3D) &&
                             (tfc.mag_filter() != 0U || tfc.min_filter() != 0U) &&
                             (tfc.vol_mag_filter() == 0U && tfc.vol_min_filter() == 0U);
    const TextureFormatInfo& fmt_info = GetTextureFormatInfo(tfc.format());
    const bool preapplied_int_ea = TextureUsesPreappliedIntegerExpAdjust(
        fmt_info.is_block_compressed, tfc.dimension(), tfc.num_format());
    const std::int32_t shader_exp_adjust =
        (tfc.type() == 2U && !preapplied_int_ea) ? tfc.exp_adjust() : 0;
    const std::uint32_t bc_bias_mask = ComputeNativeBcPostSampleBiasMask(tfc, fmt_info);
    out_layout->texture_fetch[i][2] = static_cast<std::uint32_t>(tfc.format()) |
                                      (static_cast<std::uint32_t>(tfc.endian()) << 8U) |
                                      ucode::PackTextureFetchZBiasMask(bc_bias_mask) |
                                      (vol_point_z ? ucode::texture_fetch_z_vol_point_bit : 0U) |
                                      ucode::PackTextureFetchZExpAdjust(shader_exp_adjust);
    const bool bc_pwl_gamma =
        (tfc.type() == 2U) && IsNativeBcPwlFormat(tfc.format()) && tfc.has_gamma_sign();
    out_layout->texture_fetch[i][3] =
        ucode::PackTextureFetchMetaWord(tfc.swizzle(), tfc.lod_bias_raw(), tfc.clamp_x(),
                                        tfc.clamp_y(), tfc.clamp_z(), bc_pwl_gamma);
  }
}

struct ComputedViewportState {
  MTLViewport mtl_viewport{};
  std::array<float, 2U> ndc_xy_scale = {1.0F, 1.0F};
  std::array<float, 2U> ndc_xy_offset = {0.0F, 0.0F};
  float ndc_z_scale = 1.0F;
  float ndc_z_offset = 0.0F;
  std::array<float, 2U> applied_window_offset = {0.0F, 0.0F};
  bool invert_winding = false;
};

// D3D9-GAP-03 & D3D9-GAP-06: Computes the positive-extent Metal MTLViewport and exact clip-space
// XY/Z scale+offset folded into XelloSystemConstantsLayout so signed PA_CL_VPORT_{X,Y,Z} flips,
// PA_CL_VTE_CNTL screen-space bypass, PA_SC_WINDOW_OFFSET, PA_SU_VTX_CNTL::pix_center half-pixel
// alignment, and PA_CL_CLIP_CNTL::dx_clip_space_def compose with zero double-application.
[[nodiscard]] ComputedViewportState ComputeViewportAndClipTransform(
    const RegisterFile& regs, std::uint32_t rt_width, std::uint32_t rt_height,
    bool half_pixel_offset_enable,
    FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone) noexcept {
  ComputedViewportState out{};
  const ViewportState vp = regs.GetViewport();
  const PaClVteCntl vte = regs.pa_cl_vte_cntl();
  const PaClClipCntl clip = regs.pa_cl_clip_cntl();
  const PaSuScModeCntl su_mode = regs.pa_su_sc_mode_cntl();
  const PaSuVtxCntl vtx_cntl = regs.pa_su_vtx_cntl();
  const PaScWindowOffset win_off = regs.pa_sc_window_offset();

  const double rt_w = static_cast<double>(std::max<std::uint32_t>(rt_width, 1U));
  const double rt_h = static_cast<double>(std::max<std::uint32_t>(rt_height, 1U));
  const bool apply_win_off = su_mode.vtx_window_offset_enable();
  const double wx = apply_win_off ? static_cast<double>(win_off.window_x_offset()) : 0.0;
  const double wy = apply_win_off ? static_cast<double>(win_off.window_y_offset()) : 0.0;
  out.applied_window_offset = {static_cast<float>(wx), static_cast<float>(wy)};

  // D3D9 PIX_CENTER == 0 places pixel (0,0) center at (0.0, 0.0); Metal places it at (0.5, 0.5).
  // Shift geometry by (+0.5, +0.5) window pixels when D3D pixel center & gpu.half_pixel_offset.
  const double half_px = (vtx_cntl.is_d3d_pixel_center() && half_pixel_offset_enable) ? 0.5 : 0.0;

  const bool has_vp = (vp.x_scale != 0.0F || vp.y_scale != 0.0F);
  const bool xy_scaled = vte.vport_x_scale_ena() && vte.vport_y_scale_ena();
  const bool use_default_vp = (!has_vp && xy_scaled && !vte.vtx_xy_fmt());

  double xs = 1.0;
  double xo = 0.0;
  double ys = 1.0;
  double yo = 0.0;
  double zs = 1.0;
  double zo = 0.0;

  if (use_default_vp) {
    xs = rt_w * 0.5;
    xo = rt_w * 0.5;
    ys = -rt_h * 0.5;
    yo = rt_h * 0.5;
    zs = 1.0;
    zo = 0.0;
  } else {
    xs = vte.vport_x_scale_ena() ? static_cast<double>(vp.x_scale) : 1.0;
    xo = vte.vport_x_offset_ena() ? static_cast<double>(vp.x_offset) : 0.0;
    ys = vte.vport_y_scale_ena() ? static_cast<double>(vp.y_scale) : 1.0;
    yo = vte.vport_y_offset_ena() ? static_cast<double>(vp.y_offset) : 0.0;
    if (vte.vport_z_scale_ena() && vp.z_scale == 0.0F && vp.z_offset == 0.0F) {
      zs = 1.0;
      zo = 0.0;
    } else {
      zs = vte.vport_z_scale_ena() ? static_cast<double>(vp.z_scale) : 1.0;
      zo = vte.vport_z_offset_ena() ? static_cast<double>(vp.z_offset) : 0.0;
    }
  }

  // XY mapping: Metal computes X_mtl = originX + (width/2) * (1 + x_ndc),
  //                            Y_mtl = originY + (height/2) * (1 - y_ndc).
  if (xy_scaled && !vte.vtx_xy_fmt()) {
    const double abs_xs = std::max(0.5, std::abs(xs));
    const double abs_ys = std::max(0.5, std::abs(ys));
    out.mtl_viewport.originX = (xo + wx) - abs_xs;
    out.mtl_viewport.originY = (yo + wy) - abs_ys;
    out.mtl_viewport.width = abs_xs * 2.0;
    out.mtl_viewport.height = abs_ys * 2.0;
    out.ndc_xy_scale[0] = static_cast<float>(xs / abs_xs);
    out.ndc_xy_scale[1] = static_cast<float>(-ys / abs_ys);
    out.ndc_xy_offset[0] = static_cast<float>(half_px / abs_xs);
    out.ndc_xy_offset[1] = static_cast<float>(-half_px / abs_ys);
    // Standard D3D9 handedness is xs > 0, ys < 0 (xs * ys < 0). When sign(xs) * sign(ys) > 0
    // (Y-flipped or X-flipped viewport), invert MTLWinding so front/back culling stays intact.
    out.invert_winding = (xs * ys) > 0.0;
  } else {
    // Pre-transformed screen-space vertices (D3DRS_VIEWPORTENABLE=FALSE / VTX_XY_FMT=1) or
    // partially disabled VTE scale: bind full RT viewport and map directly to Metal NDC.
    // When remapping an Xbox 360 4x-MSAA half-pitch D3DDevice::Clear rect onto a 1x (2x X, 2x Y)
    // or 2x (2x X, 1x Y) target, scale screen coordinates around pixel (0,0) accordingly.
    const double half_w = rt_w * 0.5;
    const double half_h = rt_h * 0.5;
    const double s_mult_x = (fast_clear_remap != FastClearRemapMode::kNone) ? 2.0 : 1.0;
    const double s_mult_y = (fast_clear_remap == FastClearRemapMode::kTo1x) ? 2.0 : 1.0;
    out.mtl_viewport.originX = 0.0;
    out.mtl_viewport.originY = 0.0;
    out.mtl_viewport.width = rt_w;
    out.mtl_viewport.height = rt_h;
    out.ndc_xy_scale[0] = static_cast<float>((xs * s_mult_x) / half_w);
    out.ndc_xy_scale[1] = static_cast<float>((-ys * s_mult_y) / half_h);
    out.ndc_xy_offset[0] = static_cast<float>((((xo + wx + half_px) * s_mult_x) / half_w) - 1.0);
    out.ndc_xy_offset[1] = static_cast<float>(1.0 - (((yo + wy + half_px) * s_mult_y) / half_h));
    out.invert_winding = false;
  }

  // Z mapping: fold dx_clip_space_def ([-w,+w] vs [0,+w]) and reversed-Z (zs < 0) into
  // (ndc_z_scale, ndc_z_offset) while keeping Metal viewport znear <= zfar in [0, 1].
  if (!vte.vport_z_scale_ena() || vte.vtx_z_fmt()) {
    out.mtl_viewport.znear = 0.0;
    out.mtl_viewport.zfar = 1.0;
    out.ndc_z_scale = static_cast<float>(zs);
    out.ndc_z_offset = static_cast<float>(zo);
  } else {
    const bool dx_clip = clip.dx_clip_space_def();
    const double c_scale = dx_clip ? 1.0 : 0.5;
    const double c_offset = dx_clip ? 0.0 : 0.5;
    double z0 = zo;
    double z1 = zo + zs;
    if (!dx_clip) {
      if (use_default_vp || (std::abs(zs - 1.0) <= 1e-6 && std::abs(zo) <= 1e-6)) {
        z0 = 0.0;
        z1 = 1.0;
      } else {
        z0 = zo - zs;
        z1 = zo + zs;
      }
    }
    const double z0_c = std::clamp(z0, 0.0, 1.0);
    const double z1_c = std::clamp(z1, 0.0, 1.0);
    if (std::abs(z1 - z0) <= 1e-6) {
      out.mtl_viewport.znear = 0.0;
      out.mtl_viewport.zfar = 1.0;
      out.ndc_z_scale = 0.0F;
      out.ndc_z_offset = static_cast<float>(z0_c);
    } else if (z1 < z0) {
      // Reversed-Z viewport (e.g., MinZ=1.0, MaxZ=0.0): flip clip Z inside [0, 1] so Metal
      // preserves frustum clipping on [0, 1] and outputs exact reversed window depth.
      out.mtl_viewport.znear = z1_c;
      out.mtl_viewport.zfar = z0_c;
      out.ndc_z_scale = static_cast<float>(-c_scale);
      out.ndc_z_offset = static_cast<float>(1.0 - c_offset);
    } else {
      out.mtl_viewport.znear = z0_c;
      out.mtl_viewport.zfar = z1_c;
      out.ndc_z_scale = static_cast<float>(c_scale);
      out.ndc_z_offset = static_cast<float>(c_offset);
    }
  }
  return out;
}

// D3D9-GAP-06: Computes the intersected PA_SC_SCREEN_SCISSOR & PA_SC_WINDOW_SCISSOR (shifted by
// PA_SC_WINDOW_OFFSET unless window_offset_disable is set), strictly clamped to [0, rt_w]x[0,
// rt_h].
[[nodiscard]] MTLScissorRect ComputeScissorRect(const RegisterFile& regs, std::uint32_t rt_width,
                                                std::uint32_t rt_height,
                                                bool* out_empty = nullptr) noexcept {
  std::int64_t left = 0;
  std::int64_t top = 0;
  auto right = static_cast<std::int64_t>(rt_width);
  auto bottom = static_cast<std::int64_t>(rt_height);

  const PaScWindowOffset win_off = regs.pa_sc_window_offset();
  const ScissorRect win_sc = regs.GetWindowScissor();
  if (win_sc.right > win_sc.left && win_sc.bottom > win_sc.top) {
    const std::int64_t ox = win_sc.window_offset_disable ? 0 : win_off.window_x_offset();
    const std::int64_t oy = win_sc.window_offset_disable ? 0 : win_off.window_y_offset();
    left = std::max(left, static_cast<std::int64_t>(win_sc.left) + ox);
    top = std::max(top, static_cast<std::int64_t>(win_sc.top) + oy);
    right = std::min(right, static_cast<std::int64_t>(win_sc.right) + ox);
    bottom = std::min(bottom, static_cast<std::int64_t>(win_sc.bottom) + oy);
  }

  const ScissorRect scr_sc = regs.GetScreenScissor();
  if (scr_sc.right > scr_sc.left && scr_sc.bottom > scr_sc.top) {
    left = std::max(left, static_cast<std::int64_t>(scr_sc.left));
    top = std::max(top, static_cast<std::int64_t>(scr_sc.top));
    right = std::min(right, static_cast<std::int64_t>(scr_sc.right));
    bottom = std::min(bottom, static_cast<std::int64_t>(scr_sc.bottom));
  }

  if (right <= left || bottom <= top) {
    if (out_empty != nullptr) {
      *out_empty = true;
    }
    return MTLScissorRect{
        .x = 0U,
        .y = 0U,
        .width = 0U,
        .height = 0U,
    };
  }
  if (out_empty != nullptr) {
    *out_empty = false;
  }
  return MTLScissorRect{
      .x = static_cast<NSUInteger>(left),
      .y = static_cast<NSUInteger>(top),
      .width = static_cast<NSUInteger>(right - left),
      .height = static_cast<NSUInteger>(bottom - top),
  };
}

[[nodiscard]] PresentPixelFormat MapMtlToPresentPixelFormat(MTLPixelFormat fmt) noexcept {
  switch (fmt) {
    case MTLPixelFormatBGRA8Unorm:
      return PresentPixelFormat::kBgra8Unorm;
    case MTLPixelFormatRGBA8Unorm:
      return PresentPixelFormat::kRgba8Unorm;
    case MTLPixelFormatRGBA16Float:
      return PresentPixelFormat::kRgba16Float;
    case MTLPixelFormatBGR10_XR:
      return PresentPixelFormat::kBgr10Xr;
    case MTLPixelFormatBGRA10_XR:
      return PresentPixelFormat::kBgra10Xr;
    case MTLPixelFormatRGB10A2Unorm:
      return PresentPixelFormat::kRgb10A2Unorm;
    default:
      return PresentPixelFormat::kRgba8Unorm;
  }
}

[[nodiscard]] TextureFormat ColorFormatToTextureFormat(ColorFormat fmt) noexcept {
  return static_cast<TextureFormat>(static_cast<std::uint8_t>(fmt) & 0x3FU);
}

[[nodiscard]] TextureFetchConstant BuildSyntheticFrontbufferFetch(
    std::uint32_t phys_addr, std::uint32_t width, std::uint32_t height, TextureFormat fmt,
    Endian endian, bool tiled, std::uint32_t pitch_pixels, bool swap_rb) noexcept {
  TextureFetchConstant tfc{};
  const std::uint32_t w = std::clamp(width, 1U, 8192U);
  const std::uint32_t h = std::clamp(height, 1U, 8192U);
  const std::uint32_t pitch_tiles =
      (pitch_pixels != 0U) ? std::min<std::uint32_t>((pitch_pixels + 31U) / 32U, 0x1FFU) : 0U;
  // word 0: type=2, pitch_tiles [30:22], tiled [31]
  tfc.words[0] = 2U | ((pitch_tiles & 0x1FFU) << 22U) | (tiled ? (1U << 31U) : 0U);
  // word 1: format [5:0], endian [7:6], base_address [31:12]
  tfc.words[1] = (static_cast<std::uint32_t>(fmt) & 0x3FU) |
                 ((static_cast<std::uint32_t>(endian) & 0x3U) << 6U) | (phys_addr & 0xFFFFF000U);
  // word 2: width-1 [12:0], height-1 [25:13]
  tfc.words[2] = ((w - 1U) & 0x1FFFU) | (((h - 1U) & 0x1FFFU) << 13U);
  // word 3: swizzle packed in SQ_TEX_3 bits [12:1]
  tfc.words[3] =
      PackTextureFetchSwizzle(swap_rb ? k_swap_rb_swizzle_word : k_identity_swizzle_word);
  // word 4: mip min/max = 0
  tfc.words[4] = 0U;
  // word 5: dimension = k2D (1) at [10:9]
  tfc.words[5] = static_cast<std::uint32_t>(TextureDimension::k2D) << 9U;
  return tfc;
}

void PopulateSystemConstants(
    const RegisterFile& regs, std::int32_t base_vertex, std::uint32_t rt_width,
    std::uint32_t rt_height, bool half_pixel_offset_enable, ucode::XelloSystemConstantsLayout* out,
    FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone) noexcept {
  const ViewportState vp = regs.GetViewport();
  const bool has_vp = (vp.x_scale != 0.0F || vp.y_scale != 0.0F);
  out->viewport_scale =
      has_vp ? std::array<float, 4U>{vp.x_scale, vp.y_scale, vp.z_scale, 1.0F}
             : std::array<float, 4U>{static_cast<float>(rt_width) * 0.5F,
                                     -static_cast<float>(rt_height) * 0.5F, 1.0F, 1.0F};
  out->viewport_offset =
      has_vp ? std::array<float, 4U>{vp.x_offset, vp.y_offset, vp.z_offset, 0.0F}
             : std::array<float, 4U>{static_cast<float>(rt_width) * 0.5F,
                                     static_cast<float>(rt_height) * 0.5F, 0.0F, 0.0F};

  const ComputedViewportState cvp = ComputeViewportAndClipTransform(
      regs, rt_width, rt_height, half_pixel_offset_enable, fast_clear_remap);
  out->ndc_z_scale = cvp.ndc_z_scale;
  out->ndc_z_offset = cvp.ndc_z_offset;
  out->vfetch_base_vertex = base_vertex;
  out->alpha_test_ref = regs.rb_alpha_ref();
  const PaScWindowOffset win_off = regs.pa_sc_window_offset();
  out->pixel_pos_offset = {static_cast<float>(win_off.window_x_offset()),
                           static_cast<float>(win_off.window_y_offset())};
  const ColorRenderTargetFormat rt0_fmt = regs.rb_color_info(0U).color_format();
  if (MapXenosColorFormatToEdramBlendMode(rt0_fmt) != ucode::EdramBlendMode::kNone) {
    const RbBlendControl bc = regs.rb_blend_control(0U);
    const bool has_explicit = (bc.raw != 0U);
    const bool blend_en = has_explicit && bc.IsBlendEnabled();
    out->edram_format_flags = ucode::PackEdramBlendControl(
        blend_en,
        static_cast<std::uint8_t>(has_explicit ? bc.color_src_blend() : BlendFactor::kOne),
        static_cast<std::uint8_t>(has_explicit ? bc.color_comb_fcn() : BlendOp::kAdd),
        static_cast<std::uint8_t>(has_explicit ? bc.color_dest_blend() : BlendFactor::kZero),
        static_cast<std::uint8_t>(has_explicit ? bc.alpha_src_blend() : BlendFactor::kOne),
        static_cast<std::uint8_t>(has_explicit ? bc.alpha_comb_fcn() : BlendOp::kAdd),
        static_cast<std::uint8_t>(has_explicit ? bc.alpha_dest_blend() : BlendFactor::kZero));
    out->padding_0 = 0U;
  } else {
    out->edram_format_flags = static_cast<std::uint32_t>(rt0_fmt);
    out->padding_0 = 0U;
  }
  const BlendColor bc_col = regs.GetBlendColor();
  out->blend_constant = {bc_col.red, bc_col.green, bc_col.blue, bc_col.alpha};

  const auto bools = regs.BoolWordsRaw();
  std::memcpy(out->bool_constants.data(), bools.data(), sizeof(out->bool_constants));
  const auto loops = regs.LoopConstantsRaw();
  std::memcpy(out->loop_constants.data(), loops.data(), sizeof(out->loop_constants));

  // D3D9-GAP-03 / GAP-05 / GAP-06 extended fixed-function state (offset 224..255).
  out->d3d9_state_flags = ucode::PackD3D9StateFlags(regs, half_pixel_offset_enable);
  out->padding_1 = 0U;
  out->ndc_xy_scale = cvp.ndc_xy_scale;
  out->ndc_xy_offset = cvp.ndc_xy_offset;
  out->window_offset = cvp.applied_window_offset;

  // D3D9-GAP-10 User Clip Planes & D3D9-GAP-08 BC1-3 post-sample PWL gamma mask (offset 256..367).
  ucode::PopulateUserClipPlanes(regs, out);
  std::uint32_t pwl_mask = 0U;
  for (std::uint32_t slot = 0U; slot < ucode::max_texture_fetch_slots; ++slot) {
    const TextureFetchConstant tfc = regs.GetTextureFetchConstant(slot);
    if (tfc.type() == 2U && IsNativeBcPwlFormat(tfc.format()) && tfc.has_gamma_sign()) {
      pwl_mask |= (1U << slot);
    }
  }
  out->texture_pwl_gamma_mask = pwl_mask;
  out->rt_color_exp_bias_packed = ucode::PackRtColorExpBiases(
      regs.rb_color_info(0U).color_exp_bias(), regs.rb_color_info(1U).color_exp_bias(),
      regs.rb_color_info(2U).color_exp_bias(), regs.rb_color_info(3U).color_exp_bias());
  out->padding_2 = 0U;
}

[[nodiscard]] bool IsTessPatchPrimitive(PrimitiveType type) noexcept {
  return type == PrimitiveType::kTrianglePatch || type == PrimitiveType::kQuadPatch ||
         type == PrimitiveType::kLinePatch;
}

[[nodiscard]] bool IsRectOrQuadPrimitive(PrimitiveType type) noexcept {
  switch (type) {
    case PrimitiveType::kRectangleList:
    case PrimitiveType::k2DCopyRectListV0:
    case PrimitiveType::k2DCopyRectListV1:
    case PrimitiveType::k2DCopyRectListV2:
    case PrimitiveType::k2DCopyRectListV3:
    case PrimitiveType::k2DFillRectList:
    case PrimitiveType::kQuadList:
      return true;
    default:
      return false;
  }
}

[[nodiscard]] std::int8_t SignExtend6(std::uint32_t raw6) noexcept {
  const std::uint32_t masked = raw6 & 0x3FU;
  return static_cast<std::int8_t>(((masked & 0x20U) != 0U) ? (masked | 0xC0U) : masked);
}

[[nodiscard]] bool IsDepthStencilActive(const RegisterFile& regs) noexcept {
  const EdramMode mode = regs.rb_mode_control().edram_mode();
  if (mode == EdramMode::kNop) {
    return false;
  }
  const RbDepthControl dc = regs.rb_depth_control();
  // On ATI Xenos / D3D9, D3DRS_ZWRITEENABLE defaults to 1 even when D3DRS_ZENABLE == 0;
  // depth testing and depth writes are both completely gated by z_enable().
  return dc.z_enable() || dc.stencil_enable() || (mode == EdramMode::kDepthOnly);
}

// Bounds the effective eDRAM surface height in pixels for sub-720p surfaces (e.g., 1120x584 2x
// MSAA in Diablo III), predicated tiling strips (e.g., 1280x256 4x MSAA strips in MT Framework),
// and 4x-MSAA half-pitch clears so EdramTileTracker and Tier-A/B sync kernels never over-claim
// tiles past the active surface or wrap modulo 2,048.
[[nodiscard]] std::uint32_t ComputeEffectiveEdramHeight(
    const RegisterFile& regs, std::uint32_t rt_width, std::uint32_t rt_height, MsaaSamples msaa,
    std::uint32_t pitch_px,
    FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone) noexcept {
  std::uint32_t eff_h = std::max<std::uint32_t>(rt_height, 1U);
  bool sc_empty = false;
  const MTLScissorRect sc = ComputeScissorRect(regs, rt_width, rt_height, &sc_empty);
  if (!sc_empty) {
    const auto sc_bottom = static_cast<std::uint32_t>(sc.y + sc.height);
    if (sc_bottom >= 1U && sc_bottom < eff_h) {
      eff_h = sc_bottom;
    }
  }
  if (fast_clear_remap != FastClearRemapMode::kNone) {
    const ViewportState vp = regs.GetViewport();
    if (vp.y_offset > 0.0F && std::abs(vp.y_scale) > 0.0F) {
      const long vp_bottom = std::lround(vp.y_offset + std::abs(vp.y_scale));
      if (vp_bottom >= 1L && std::cmp_less(vp_bottom, eff_h)) {
        eff_h = static_cast<std::uint32_t>(vp_bottom);
      }
    }
  } else {
    const PaClVteCntl vte = regs.pa_cl_vte_cntl();
    if (msaa == MsaaSamples::k4X && pitch_px > 0U && (pitch_px * 2U) == rt_width &&
        (eff_h & 1U) == 0U && !vte.vport_y_scale_ena()) {
      eff_h /= 2U;
    } else {
      const ViewportState vp = regs.GetViewport();
      const bool vte_y_scaled = vte.vport_y_scale_ena() && vte.vport_y_offset_ena();
      if ((vte_y_scaled || vte.vtx_xy_fmt()) && std::isfinite(vp.y_offset) &&
          std::isfinite(vp.y_scale) && std::abs(vp.y_scale) > 0.0F) {
        const double wy = regs.pa_su_sc_mode_cntl().vtx_window_offset_enable()
                              ? static_cast<double>(regs.pa_sc_window_offset().window_y_offset())
                              : 0.0;
        const double eff_yo = static_cast<double>(vp.y_offset) + wy;
        if (eff_yo >= 0.0) {
          const long vp_bottom = std::lround(eff_yo + static_cast<double>(std::abs(vp.y_scale)));
          if (vp_bottom >= 1L && std::cmp_less(vp_bottom, eff_h)) {
            eff_h = static_cast<std::uint32_t>(vp_bottom);
          }
        }
      }
    }
  }
  return std::max<std::uint32_t>(eff_h, 1U);
}

struct VFetch0Layout {
  std::uint8_t fetch_slot = 0U;
  std::uint32_t stride_dwords = 0U;
  std::uint32_t offset_dwords = 0U;
  bool valid = false;
};

[[nodiscard]] VFetch0Layout ExtractPrimaryFloatPositionVFetch(
    const ucode::ShaderMetadata& md) noexcept {
  VFetch0Layout fallback{};
  for (const auto& vb : md.vertex_bindings) {
    if (vb.fetch_slot >= ucode::max_vertex_fetch_slots || vb.stride < 2U || vb.stride > 32U ||
        vb.offset < 0) {
      continue;
    }
    const bool is_float_xy = (vb.format == ucode::VertexFormat::k32_32Float ||
                              vb.format == ucode::VertexFormat::k32_32_32Float ||
                              vb.format == ucode::VertexFormat::k32_32_32_32Float);
    if (!is_float_xy) {
      continue;
    }
    const VFetch0Layout cand{
        .fetch_slot = static_cast<std::uint8_t>(vb.fetch_slot),
        .stride_dwords = static_cast<std::uint32_t>(vb.stride),
        .offset_dwords = static_cast<std::uint32_t>(vb.offset),
        .valid = true,
    };
    if (vb.fetch_slot == 0U) {
      return cand;
    }
    if (!fallback.valid) {
      fallback = cand;
    }
  }
  return fallback;
}

[[nodiscard]] bool SurfaceHasLiveColorTiles(const EdramTileTracker& tracker,
                                            const EdramSurfaceDesc& surface) noexcept {
  const std::uint32_t tile_count = surface.TileCount();
  if (tile_count == 0U) {
    return false;
  }
  const std::uint32_t clamped = std::min<std::uint32_t>(tile_count, edram_tile_count);
  for (std::uint32_t i = 0U; i < clamped; ++i) {
    const TileRole role = tracker.tile((surface.edram_base + i) & (edram_tile_count - 1U)).role;
    if (role == TileRole::kColor32 || role == TileRole::kColor64) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool SurfaceHasConflictingOrRovTiles(const EdramTileTracker& tracker,
                                                   const EdramSurfaceDesc& surface) noexcept {
  const std::uint32_t tile_count = surface.TileCount();
  if (tile_count == 0U) {
    return false;
  }
  const TileRole want_role = surface.ExpectedTileRole();
  const std::uint16_t want_fmt = surface.FormatId();
  const std::uint32_t want_pitch = surface.PitchTiles();
  const std::uint32_t clamped = std::min<std::uint32_t>(tile_count, edram_tile_count);
  for (std::uint32_t i = 0U; i < clamped; ++i) {
    const TileOwnership& t = tracker.tile((surface.edram_base + i) & (edram_tile_count - 1U));
    if (t.role == TileRole::kFree) {
      continue;
    }
    if (t.resident_tier == EdramTier::kTierB_BitExactROV || t.role != want_role ||
        t.format_id != want_fmt || t.msaa_samples != surface.msaa_samples ||
        t.pitch_tiles != want_pitch) {
      return true;
    }
  }
  return false;
}

struct Point2D {
  float x = 0.0F;
  float y = 0.0F;
};

[[nodiscard]] float TriangleDoubleArea2D(Point2D a, Point2D b, Point2D c) noexcept {
  return std::abs(((b.x - a.x) * (c.y - a.y)) - ((b.y - a.y) * (c.x - a.x)));
}

[[nodiscard]] bool PointInTriangle2D(Point2D a, Point2D b, Point2D c, Point2D p, float tol,
                                     float span_scale) noexcept {
  if (TriangleDoubleArea2D(a, b, c) <= 1e-4F) {
    return false;
  }
  const float d1 = ((p.x - b.x) * (a.y - b.y)) - ((a.x - b.x) * (p.y - b.y));
  const float d2 = ((p.x - c.x) * (b.y - c.y)) - ((b.x - c.x) * (p.y - c.y));
  const float d3 = ((p.x - a.x) * (c.y - a.y)) - ((c.x - a.x) * (p.y - a.y));
  const float edge_eps = tol * std::max(1.0F, span_scale);
  const bool has_neg = (d1 < -edge_eps) || (d2 < -edge_eps) || (d3 < -edge_eps);
  const bool has_pos = (d1 > edge_eps) || (d2 > edge_eps) || (d3 > edge_eps);
  return !(has_neg && has_pos);
}

[[nodiscard]] std::uint32_t ReadGuestDrawVertices2D(
    const DrawCallInfo& info, const RegisterFile& regs, const xello::memory::Memory* memory,
    std::uint32_t vfetch_slot, std::uint32_t vfetch_stride_dwords,
    std::uint32_t vfetch_offset_dwords, std::array<Point2D, 6U>* out_pts) noexcept {
  if (memory == nullptr || !memory->IsInitialized() || out_pts == nullptr ||
      info.index_count < 3U || info.index_count > 6U ||
      vfetch_slot >= ucode::max_vertex_fetch_slots) {
    return 0U;
  }
  const VertexFetchConstant vfc = regs.GetVertexFetchConstant(vfetch_slot);
  if (vfc.type() != 3U) {
    return 0U;
  }
  std::uint32_t stride_dw = 0U;
  std::uint32_t offset_dw = 0U;
  if (vfetch_stride_dwords >= 2U && vfetch_stride_dwords <= 32U) {
    stride_dw = vfetch_stride_dwords;
    offset_dw = vfetch_offset_dwords;
  } else if (info.index_source == IndexSource::kAutoIndex &&
             vfc.size_dwords() >= (info.index_count * 2U) &&
             vfc.size_dwords() <= (info.index_count * 32U) &&
             (vfc.size_dwords() % info.index_count) == 0U) {
    stride_dw = vfc.size_dwords() / info.index_count;
    offset_dw = 0U;
  } else {
    return 0U;
  }

  std::uint32_t vb_phys = 0U;
  if (!CommandProcessor::NormalizePhysicalAddress(vfc.address(), &vb_phys) ||
      vb_phys >= xello::memory::physical_ram_size) {
    return 0U;
  }
  const std::uint8_t* vb = memory->TranslatePhysical(vb_phys);
  const std::uint8_t* ram_base = memory->physical_ram_backing_rw();
  const std::uint32_t idx_phys = info.index_buffer_phys_addr & xello::memory::physical_address_mask;

  for (std::uint32_t i = 0U; i < info.index_count; ++i) {
    std::int64_t vidx = 0;
    if (info.index_source == IndexSource::kAutoIndex) {
      vidx = static_cast<std::int64_t>(info.base_vertex) + static_cast<std::int64_t>(i);
    } else if (info.index_source == IndexSource::kImmediate) {
      if (info.index_format == IndexFormat::kInt32) {
        if (i >= info.inline_indices.size()) {
          return 0U;
        }
        const std::uint32_t raw = GpuEndianSwap32(info.inline_indices[i], info.index_endian);
        vidx = static_cast<std::int64_t>(info.base_vertex) + static_cast<std::int64_t>(raw);
      } else {
        const std::uint16_t raw = FetchIndex16FromWords(info.inline_indices, i, info.index_endian);
        vidx = static_cast<std::int64_t>(info.base_vertex) + static_cast<std::int64_t>(raw);
      }
    } else {
      if (info.index_format == IndexFormat::kInt32) {
        const std::uint64_t idx_end =
            static_cast<std::uint64_t>(idx_phys) + ((static_cast<std::uint64_t>(i) + 1ULL) * 4ULL);
        if (idx_end > xello::memory::physical_ram_size) {
          return 0U;
        }
        const std::uint32_t raw = FetchGuestIndex32(ram_base, xello::memory::physical_ram_size,
                                                    idx_phys, i, info.index_endian);
        vidx = static_cast<std::int64_t>(info.base_vertex) + static_cast<std::int64_t>(raw);
      } else {
        const std::uint64_t idx_end =
            static_cast<std::uint64_t>(idx_phys) + ((static_cast<std::uint64_t>(i) + 1ULL) * 2ULL);
        if (idx_end > xello::memory::physical_ram_size) {
          return 0U;
        }
        const std::uint16_t raw = FetchGuestIndex16(ram_base, xello::memory::physical_ram_size,
                                                    idx_phys, i, info.index_endian);
        vidx = static_cast<std::int64_t>(info.base_vertex) + static_cast<std::int64_t>(raw);
      }
    }

    if (vidx < 0) {
      return 0U;
    }
    const std::uint64_t byte_off =
        ((static_cast<std::uint64_t>(vidx) * static_cast<std::uint64_t>(stride_dw)) +
         static_cast<std::uint64_t>(offset_dw)) *
        4ULL;
    if ((static_cast<std::uint64_t>(vb_phys) + byte_off + 8ULL) >
        xello::memory::physical_ram_size) {
      return 0U;
    }
    std::uint32_t raw_x = 0U;
    std::uint32_t raw_y = 0U;
    std::memcpy(&raw_x, vb + byte_off, sizeof(raw_x));
    std::memcpy(&raw_y, vb + byte_off + 4ULL, sizeof(raw_y));
    raw_x = GpuEndianSwap32(raw_x, vfc.endian());
    raw_y = GpuEndianSwap32(raw_y, vfc.endian());
    float vx = 0.0F;
    float vy = 0.0F;
    std::memcpy(&vx, &raw_x, sizeof(vx));
    std::memcpy(&vy, &raw_y, sizeof(vy));
    if (!std::isfinite(vx) || !std::isfinite(vy) || std::abs(vx) > 16384.0F ||
        std::abs(vy) > 16384.0F) {
      return 0U;
    }
    (*out_pts)[i] = Point2D{.x = vx, .y = vy};
  }
  return info.index_count;
}

[[nodiscard]] bool VerifyGuestDrawCoversRect2D(PrimitiveType prim, std::span<const Point2D> pts,
                                               float tx0, float ty0, float tx1, float ty1,
                                               float tol) noexcept {
  if (tx1 <= tx0 || ty1 <= ty0 || pts.size() < 3U) {
    return false;
  }
  const float span_scale = std::max(tx1 - tx0, ty1 - ty0);
  const std::array<Point2D, 4U> target_corners = {{
      {.x = tx0, .y = ty0},
      {.x = tx1, .y = ty0},
      {.x = tx0, .y = ty1},
      {.x = tx1, .y = ty1},
  }};

  if (prim == PrimitiveType::kRectangleList) {
    if (pts.size() != 3U) {
      return false;
    }
    float min_x = pts[0].x;
    float max_x = pts[0].x;
    float min_y = pts[0].y;
    float max_y = pts[0].y;
    for (std::size_t i = 1U; i < 3U; ++i) {
      min_x = std::min(min_x, pts[i].x);
      max_x = std::max(max_x, pts[i].x);
      min_y = std::min(min_y, pts[i].y);
      max_y = std::max(max_y, pts[i].y);
    }
    if (min_x > (tx0 + tol) || max_x < (tx1 - tol) || min_y > (ty0 + tol) || max_y < (ty1 - tol)) {
      return false;
    }
    for (std::size_t i = 0U; i < 3U; ++i) {
      const bool on_x = (std::abs(pts[i].x - min_x) <= tol) || (std::abs(pts[i].x - max_x) <= tol);
      const bool on_y = (std::abs(pts[i].y - min_y) <= tol) || (std::abs(pts[i].y - max_y) <= tol);
      if (!on_x || !on_y) {
        return false;
      }
    }
    const float box_area = (max_x - min_x) * (max_y - min_y);
    return box_area > 0.0F && TriangleDoubleArea2D(pts[0], pts[1], pts[2]) >= (0.99F * box_area);
  }

  if (prim == PrimitiveType::kTriangleList && pts.size() == 3U) {
    for (const Point2D& corner : target_corners) {
      if (!PointInTriangle2D(pts[0], pts[1], pts[2], corner, tol, span_scale)) {
        return false;
      }
    }
    return true;
  }

  std::array<Point2D, 3U> t0{};
  std::array<Point2D, 3U> t1{};
  if (prim == PrimitiveType::kTriangleStrip && pts.size() == 4U) {
    t0 = {pts[0], pts[1], pts[2]};
    t1 = {pts[1], pts[2], pts[3]};
  } else if (prim == PrimitiveType::kQuadList && pts.size() == 4U) {
    t0 = {pts[0], pts[1], pts[2]};
    t1 = {pts[0], pts[2], pts[3]};
  } else if (prim == PrimitiveType::kTriangleList && pts.size() == 6U) {
    t0 = {pts[0], pts[1], pts[2]};
    t1 = {pts[3], pts[4], pts[5]};
  } else {
    return false;
  }

  float min_x = pts[0].x;
  float max_x = pts[0].x;
  float min_y = pts[0].y;
  float max_y = pts[0].y;
  for (std::size_t i = 1U; i < pts.size(); ++i) {
    min_x = std::min(min_x, pts[i].x);
    max_x = std::max(max_x, pts[i].x);
    min_y = std::min(min_y, pts[i].y);
    max_y = std::max(max_y, pts[i].y);
  }
  if (min_x > (tx0 + tol) || max_x < (tx1 - tol) || min_y > (ty0 + tol) || max_y < (ty1 - tol)) {
    return false;
  }
  for (const Point2D& p : pts) {
    const bool on_x = (std::abs(p.x - min_x) <= tol) || (std::abs(p.x - max_x) <= tol);
    const bool on_y = (std::abs(p.y - min_y) <= tol) || (std::abs(p.y - max_y) <= tol);
    if (!on_x || !on_y) {
      return false;
    }
  }
  const float box_area = (max_x - min_x) * (max_y - min_y);
  const float combined_area = 0.5F * (TriangleDoubleArea2D(t0[0], t0[1], t0[2]) +
                                      TriangleDoubleArea2D(t1[0], t1[1], t1[2]));
  if (box_area <= 0.0F || combined_area < (0.99F * box_area)) {
    return false;
  }
  const float box_scale = std::max(max_x - min_x, max_y - min_y);
  const float mid_x = 0.5F * (min_x + max_x);
  const float mid_y = 0.5F * (min_y + max_y);
  const std::array<Point2D, 8U> probe_pts = {{
      {.x = min_x, .y = min_y},
      {.x = max_x, .y = min_y},
      {.x = min_x, .y = max_y},
      {.x = max_x, .y = max_y},
      {.x = mid_x, .y = min_y},
      {.x = mid_x, .y = max_y},
      {.x = min_x, .y = mid_y},
      {.x = max_x, .y = mid_y},
  }};
  for (const Point2D& p : probe_pts) {
    const bool in0 = PointInTriangle2D(t0[0], t0[1], t0[2], p, tol, box_scale);
    const bool in1 = PointInTriangle2D(t1[0], t1[1], t1[2], p, tol, box_scale);
    if (!in0 && !in1) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] ucode::XelloRovOmParamsLayout BuildRovOmParams(
    const RegisterFile& regs, std::uint32_t rt_width, std::uint8_t color_mask,
    float depth_bounds_min, float depth_bounds_max, MsaaSamples eff_msaa,
    std::uint32_t eff_pitch_px) noexcept {
  ucode::XelloRovOmParamsLayout rov{};
  const std::uint32_t pitch_px = (eff_pitch_px != 0U) ? eff_pitch_px : rt_width;
  const bool depth_only = (regs.rb_mode_control().edram_mode() == EdramMode::kDepthOnly);
  const std::uint32_t pitch_32 =
      std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, eff_msaa, false));
  const std::uint32_t pitch_64 =
      std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, eff_msaa, true));
  rov.SetEdramPitchTiles(pitch_32, pitch_64);
  rov.msaa_samples = static_cast<std::uint32_t>(eff_msaa);
  rov.color_rt_mask = depth_only ? 0U : ((color_mask != 0U) ? color_mask : 0x1U);

  RbDepthControl dc = regs.rb_depth_control();
  if (!dc.z_enable()) {
    dc.set_z_write_enable(false);
  }
  const RbDepthInfo di = regs.rb_depth_info();
  const bool is_d24fs8 = (di.depth_format() == DepthRenderTargetFormat::kD24FS8);
  rov.depth_control = dc.raw;
  rov.depth_edram_base = di.depth_base();
  rov.flags = ucode::rov_om_flag_depth_column_swap | ucode::rov_om_flag_raw_depth_control;
  if (is_d24fs8) {
    rov.flags |= ucode::rov_om_flag_depth_format_20e4;
  }

  rov.SetStencilRefMask(regs.rb_stencil_ref_mask().raw, regs.rb_stencil_ref_mask_bf().raw);

  if (depth_bounds_min > 0.0F || depth_bounds_max < 1.0F) {
    rov.flags |= ucode::rov_om_flag_depth_bounds_enable;
    const float lo = std::clamp(depth_bounds_min, 0.0F, 1.0F);
    const float hi = std::clamp(depth_bounds_max, lo, 1.0F);
    const std::uint32_t lo_d24 =
        is_d24fs8 ? Float32To20e4(lo) : static_cast<std::uint32_t>(std::lround(lo * 16777215.0F));
    const std::uint32_t hi_d24 =
        is_d24fs8 ? Float32To20e4(hi) : static_cast<std::uint32_t>(std::lround(hi * 16777215.0F));
    rov.SetDepthBoundsD24(lo_d24, hi_d24);
  }

  const RbColorControl cc = regs.rb_color_control();
  rov.SetAlphaTest(cc.alpha_test_enable(), static_cast<std::uint8_t>(cc.alpha_func()));

  const PaSuScModeCntl mode = regs.pa_su_sc_mode_cntl();
  const bool po_front = mode.poly_offset_front_enable();
  const bool po_back = mode.poly_offset_back_enable();
  if (po_front || po_back) {
    const bool use_back = (!po_front) || (mode.cull_mode() == CullMode::kFront && po_back);
    const float raw_scale =
        use_back ? regs.pa_su_poly_offset_back_scale() : regs.pa_su_poly_offset_front_scale();
    const float raw_offset =
        use_back ? regs.pa_su_poly_offset_back_offset() : regs.pa_su_poly_offset_front_offset();
    const float safe_scale = std::isfinite(raw_scale) ? (raw_scale * (1.0F / 16.0F)) : 0.0F;
    const float safe_offset = std::isfinite(raw_offset) ? raw_offset : 0.0F;
    rov.SetPolygonOffset(po_front, po_back, safe_scale, safe_offset);
  }

  const RbColorMask cmask = regs.rb_color_mask();
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    const RbColorInfo ci = regs.rb_color_info(i);
    const RbBlendControl bc = regs.rb_blend_control(i);
    const std::uint8_t wm = depth_only ? 0U : cmask.write_mask(i);
    rov.color_edram_base[i] = ci.color_base();
    rov.color_formats[i] = static_cast<std::uint32_t>(ci.color_format());
    // D3D9-GAP-05: Preserve explicit RB_COLOR_MASK == 0 (Z-prepass/stencil mask).
    rov.color_write_masks[i] = wm;
    if (!depth_only && bc.raw != 0U && bc.IsBlendEnabled()) {
      rov.blend_controls[i] =
          ucode::PackEdramBlendControl(true, static_cast<std::uint8_t>(bc.color_src_blend()),
                                       static_cast<std::uint8_t>(bc.color_comb_fcn()),
                                       static_cast<std::uint8_t>(bc.color_dest_blend()),
                                       static_cast<std::uint8_t>(bc.alpha_src_blend()),
                                       static_cast<std::uint8_t>(bc.alpha_comb_fcn()),
                                       static_cast<std::uint8_t>(bc.alpha_dest_blend()));
    } else {
      rov.blend_controls[i] = 0U;
    }
  }
  const BlendColor bc_col = regs.GetBlendColor();
  rov.blend_constant = {bc_col.red, bc_col.green, bc_col.blue, bc_col.alpha};
  return rov;
}

std::mutex g_readback_cvar_mutex;
std::atomic<bool> g_readback_cvar_registered{false};
std::atomic<std::uint8_t> g_cached_readback_mode{static_cast<std::uint8_t>(ReadbackMode::kAuto)};
std::mutex g_half_pixel_cvar_mutex;
std::atomic<bool> g_half_pixel_cvar_registered{false};
std::atomic<bool> g_cached_half_pixel_offset{true};
std::mutex g_res_scale_cvar_mutex;
std::atomic<bool> g_res_scale_cvar_registered{false};
std::atomic<std::uint32_t> g_cached_resolution_scale{1U};

void EnsureEdramModeCacheRegistered() { RegisterEdramModeCVar(); }

[[nodiscard]] EdramModeOverride GetFastEdramModeOverride() noexcept {
  return GetConfiguredEdramModeOverride();
}

}  // namespace

void RegisterReadbackModeCVar() {
  std::scoped_lock lock(g_readback_cvar_mutex);
  auto& reg = xello::base::CVarRegistry::Instance();
  const bool already_present = reg.Find(k_readback_mode_cvar_name).has_value();
  auto cvar = reg.Register<std::string>(
      "gpu", "readback_mode", std::string("auto"),
      "Zero-copy UMA GPU-to-CPU readback mode: auto | none | fast | full");
  g_cached_readback_mode.store(static_cast<std::uint8_t>(ParseReadbackMode(cvar.Get())),
                               std::memory_order_relaxed);
  if (!already_present || !g_readback_cvar_registered.load(std::memory_order_acquire)) {
    cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* s = std::get_if<std::string>(&snap.value)) {
        g_cached_readback_mode.store(static_cast<std::uint8_t>(ParseReadbackMode(*s)),
                                     std::memory_order_relaxed);
      }
    });
    g_readback_cvar_registered.store(true, std::memory_order_release);
  }
}

void RegisterHalfPixelOffsetCVar() {
  std::scoped_lock lock(g_half_pixel_cvar_mutex);
  auto& reg = xello::base::CVarRegistry::Instance();
  const bool already_present = reg.Find(k_half_pixel_offset_cvar_name).has_value();
  auto cvar = reg.Register<bool>(
      "gpu", "half_pixel_offset", true,
      "Apply D3D9 (0,0) -> Metal (0.5,0.5) half-pixel alignment when PA_SU_VTX_CNTL::pix_center=0");
  g_cached_half_pixel_offset.store(cvar.Get(), std::memory_order_relaxed);
  if (!already_present || !g_half_pixel_cvar_registered.load(std::memory_order_acquire)) {
    cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* b = std::get_if<bool>(&snap.value)) {
        g_cached_half_pixel_offset.store(*b, std::memory_order_relaxed);
      }
    });
    g_half_pixel_cvar_registered.store(true, std::memory_order_release);
  }
}

bool GetConfiguredHalfPixelOffset() noexcept {
  if (g_half_pixel_cvar_registered.load(std::memory_order_acquire)) {
    return g_cached_half_pixel_offset.load(std::memory_order_relaxed);
  }
  try {
    const auto val = xello::base::CVarRegistry::Instance().Get<bool>(k_half_pixel_offset_cvar_name);
    return val.value_or(true);
  } catch (...) {
    return true;
  }
}

void RegisterResolutionScaleCVar() {
  std::scoped_lock lock(g_res_scale_cvar_mutex);
  auto& reg = xello::base::CVarRegistry::Instance();
  const bool already_present = reg.Find(k_resolution_scale_cvar_name).has_value();
  auto cvar = reg.Register<std::int64_t>(
      "gpu", "resolution_scale", 1,
      "Internal render resolution scale multiplier (1 = 720p, 2 = 1440p, 3 = 2160p)");
  const auto clamped = static_cast<std::uint32_t>(
      std::clamp<std::int64_t>(cvar.Get(), k_min_resolution_scale, k_max_resolution_scale));
  g_cached_resolution_scale.store(clamped, std::memory_order_relaxed);
  if (!already_present || !g_res_scale_cvar_registered.load(std::memory_order_acquire)) {
    cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* v = std::get_if<std::int64_t>(&snap.value)) {
        g_cached_resolution_scale.store(static_cast<std::uint32_t>(std::clamp<std::int64_t>(
                                            *v, k_min_resolution_scale, k_max_resolution_scale)),
                                        std::memory_order_relaxed);
      }
    });
    g_res_scale_cvar_registered.store(true, std::memory_order_release);
  }
}

std::uint32_t GetConfiguredResolutionScale() noexcept {
  try {
    const auto val =
        xello::base::CVarRegistry::Instance().Get<std::int64_t>(k_resolution_scale_cvar_name);
    if (val.has_value()) {
      return static_cast<std::uint32_t>(
          std::clamp<std::int64_t>(*val, k_min_resolution_scale, k_max_resolution_scale));
    }
  } catch (...) {
    return g_res_scale_cvar_registered.load(std::memory_order_acquire)
               ? g_cached_resolution_scale.load(std::memory_order_relaxed)
               : 1U;
  }
  if (g_res_scale_cvar_registered.load(std::memory_order_acquire)) {
    return g_cached_resolution_scale.load(std::memory_order_relaxed);
  }
  return 1U;
}

ReadbackMode ParseReadbackMode(std::string_view value) noexcept {
  // Stack-allocated ASCII normalization to keep ParseReadbackMode strictly noexcept.
  std::array<char, 16U> buf{};
  std::size_t len = 0U;
  for (const char ch : value) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      continue;
    }
    if (len >= buf.size()) {
      return ReadbackMode::kAuto;
    }
    buf[len++] = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  const std::string_view lower(buf.data(), len);
  if (lower == "none" || lower == "off" || lower == "disabled") {
    return ReadbackMode::kNone;
  }
  if (lower == "fast" || lower == "async") {
    return ReadbackMode::kFast;
  }
  if (lower == "full" || lower == "exact" || lower == "sync") {
    return ReadbackMode::kFull;
  }
  return ReadbackMode::kAuto;
}

std::string_view ReadbackModeName(ReadbackMode mode) noexcept {
  switch (mode) {
    case ReadbackMode::kAuto:
      return "auto";
    case ReadbackMode::kNone:
      return "none";
    case ReadbackMode::kFast:
      return "fast";
    case ReadbackMode::kFull:
      return "full";
  }
  return "auto";
}

ReadbackMode GetConfiguredReadbackMode() noexcept {
  if (g_readback_cvar_registered.load(std::memory_order_acquire)) {
    return static_cast<ReadbackMode>(g_cached_readback_mode.load(std::memory_order_relaxed));
  }
  try {
    const auto val =
        xello::base::CVarRegistry::Instance().Get<std::string>(k_readback_mode_cvar_name);
    if (!val.has_value()) {
      return ReadbackMode::kAuto;
    }
    return ParseReadbackMode(*val);
  } catch (...) {
    return ReadbackMode::kAuto;
  }
}

ReadbackMode ResolveEffectiveReadbackMode(ReadbackMode configured,
                                          std::uint32_t /*title_id*/) noexcept {
  return (configured == ReadbackMode::kAuto) ? ReadbackMode::kFast : configured;
}

RgbVFetchFormatInfo InspectRgbVFetchFormat(const ucode::RgbVFetchBinding& binding) noexcept {
  std::uint32_t elem_bytes = 12U;
  const MTLPixelFormat fmt = MapRgbVFetchPixelFormat(binding, &elem_bytes);
  return RgbVFetchFormatInfo{
      .mtl_pixel_format = static_cast<std::uint32_t>(fmt),
      .element_bytes = elem_bytes,
  };
}

std::array<std::uint32_t, 4U> PackXenosGpuMemExportConstant(
    const ucode::MemExportStreamDesc& desc, std::uint32_t base_elem_index) noexcept {
  const std::uint32_t w0 = 0x4B000000U | (base_elem_index & 0x007FFFFFU);
  const std::uint32_t w1 = (1U << 30U) | ((desc.base_address_bytes >> 2U) & 0x07FFFFFFU);
  const std::uint32_t w2 =
      (static_cast<std::uint32_t>(desc.endian) & 0x3U) |
      ((static_cast<std::uint32_t>(desc.format) & 0x3FU) << 2U) |
      (desc.is_signed ? (1U << 8U) : 0U) | (desc.is_normalized ? (1U << 9U) : 0U) |
      ((static_cast<std::uint32_t>(desc.exp_adjust) & 0x3FU) << 10U) |
      (desc.swap_rb ? (1U << 16U) : 0U) |
      ((static_cast<std::uint32_t>(desc.element_stride_dwords) & 0x7FU) << 17U);
  const std::uint32_t w3 = desc.max_elements & 0x007FFFFFU;
  return {w0, w1, w2, w3};
}

std::array<std::uint32_t, 4U> DecodeXenosMemExportStreamConstant(
    const std::array<std::uint32_t, 4U>& raw_const) noexcept {
  if ((raw_const[0] & 0xFF800000U) == 0x4B000000U && (raw_const[1] >> 30U) == 1U) {
    ucode::MemExportStreamDesc desc{};
    desc.base_address_bytes = (raw_const[1] & 0x07FFFFFFU) << 2U;
    desc.max_elements = (raw_const[3] >= 0x4B000000U) ? (raw_const[3] & 0x007FFFFFU) : raw_const[3];
    desc.endian = static_cast<ucode::Endian>(raw_const[2] & 0x3U);
    desc.format = static_cast<ucode::MemExportFormat>((raw_const[2] >> 2U) & 0x3FU);
    desc.is_signed = ((raw_const[2] >> 8U) & 1U) != 0U;
    desc.is_normalized = ((raw_const[2] >> 9U) & 1U) != 0U;
    desc.exp_adjust = SignExtend6((raw_const[2] >> 10U) & 0x3FU);
    desc.swap_rb = ((raw_const[2] >> 16U) & 1U) != 0U;
    desc.element_stride_dwords = static_cast<std::uint8_t>((raw_const[2] >> 17U) & 0x7FU);
    return ucode::PackMemExportStreamConstant(desc);
  }
  // Authentic retail Xbox 360 GPU_MEMEXPORT_STREAM_CONSTANT (`xe_gpu_memexport_stream_t`):
  //   dword 0 = base_address_dwords[29:0] | (1u << 30)
  //   dword 1 = 0x4B000000u | base_index[22:0]
  //   dword 2 = endian128[2:0] | (format[5:0] << 8) | (num_format << 16) | (signed << 17) |
  //             (red_blue_swap << 19) | (0x4B0u << 20)
  //   dword 3 = 0x4B000000u | index_count[22:0]
  if ((raw_const[0] >> 30U) == 1U && (raw_const[1] & 0xFF800000U) == 0x4B000000U &&
      (raw_const[2] >> 20U) == 0x4B0U) {
    ucode::MemExportStreamDesc desc{};
    desc.base_address_bytes = (raw_const[0] & 0x07FFFFFFU) << 2U;
    desc.max_elements =
        ((raw_const[3] & 0xFF800000U) == 0x4B000000U) ? (raw_const[3] & 0x007FFFFFU) : raw_const[3];
    const std::uint32_t raw_endian = raw_const[2] & 0x7U;
    desc.endian = static_cast<ucode::Endian>((raw_endian <= 3U) ? raw_endian : 2U);
    desc.format = static_cast<ucode::MemExportFormat>((raw_const[2] >> 8U) & 0x3FU);
    const std::uint32_t num_format = (raw_const[2] >> 16U) & 0x1U;
    desc.is_signed = ((raw_const[2] >> 17U) & 0x1U) != 0U;
    desc.is_normalized = (num_format == 0U);
    desc.swap_rb = ((raw_const[2] >> 19U) & 0x1U) != 0U;
    return ucode::PackMemExportStreamConstant(desc);
  }
  if (raw_const[1] != 0U && raw_const[0] < 0x08000000U) {
    return raw_const;
  }
  return {0U, 0U, 0U, 0U};
}

struct Metal4GraphicsSystem::Impl {
  Metal4GraphicsConfig config{};
  std::atomic<std::uint32_t> active_title_id{0U};
  xello::memory::Memory* memory = nullptr;
  std::atomic<bool> initialized{false};
  bool mmio_registered = false;

  Metal4Context context;
  Metal4BarrierTracker barrier_tracker;
  PipelineCache pipeline_cache;
  EdramManager edram_manager;
  EdramRovEngine edram_rov_engine;
  MeshPipelineManager mesh_pipeline_manager;
  TextureCache texture_cache;
  MetalFxPresenter metalfx_presenter;
  NeuralOpticalFlowEstimator neural_optical_flow;
  Metal4DisplayLink display_link;
  std::unique_ptr<CommandProcessor> command_processor;

  // Phase 8 & Sprint 12 presentation state (guarded by state_mutex).
  UpscalerMode upscaler_mode = UpscalerMode::kSpatial;
  bool frame_interpolation_enabled = false;
  bool neural_optical_flow_enabled = false;
  bool hdr_edr_enabled = true;
  std::uint32_t target_fps = 120U;
  std::uint32_t resolution_scale = 1U;
  std::uint32_t base_rt_width = 1280U;
  std::uint32_t base_rt_height = 720U;
  DisplayLayerConfig active_layer_config{};
  std::atomic<bool> presentation_layer_attached{false};

  // P0-6 zero-copy UMA readback mode state (guarded by state_mutex).
  bool has_explicit_readback_mode = false;
  ReadbackMode explicit_readback_mode = ReadbackMode::kAuto;

  // Protected render-thread / backend command execution mutex (guards OnDraw/OnSwap/Resize).
  mutable std::mutex render_mutex;

  // Offscreen display swapchain dimensions (`rt_width` x `rt_height`) and high-water-mark Xenos
  // eDRAM render canvas dimensions (`edram_rt_width` x `edram_rt_height`). Off-screen Xenos
  // render targets (e.g. 1024x1024 decal/shadow/fog atlases, 768x768 shadow maps) routinely exceed
  // a 1280x720 frontbuffer's height; growing the eDRAM canvas independently avoids clipping draws,
  // scissors, and resolves at y = 720 while preserving the display swapchain size.
  std::uint32_t rt_width = 1280U;
  std::uint32_t rt_height = 720U;
  std::uint32_t edram_rt_width = 1280U;
  std::uint32_t edram_rt_height = 720U;
  id<MTLTexture> color_texture = nil;
  EdramActivePassInfo active_edram_pass{};
  std::array<std::uint32_t, 4U> active_pass_color_bases{};
  std::uint32_t active_pass_depth_base = 0U;
  bool active_pass_depth_active = false;
  bool active_pass_is_rov = false;
  MsaaSamples active_pass_msaa = MsaaSamples::k1X;
  std::uint32_t active_pass_pitch_px = 1280U;
  std::uint32_t active_pass_edram_height = 720U;
  std::uint32_t active_pass_canvas_width = 1280U;
  std::uint32_t active_pass_canvas_height = 720U;

  struct PendingColorClear {
    std::array<float, 4U> rgba = {0.0F, 0.0F, 0.0F, 0.0F};
    ColorRenderTargetFormat format = ColorRenderTargetFormat::k_8_8_8_8;
    std::uint32_t pitch_pixels = 0U;
    std::uint32_t height_pixels = 0U;
    MsaaSamples msaa_samples = MsaaSamples::k1X;
    bool already_in_rov = false;
  };
  struct PendingDepthClear {
    float depth = 1.0F;
    std::uint8_t stencil = 0U;
    std::uint32_t raw_word = 0U;
    DepthRenderTargetFormat format = DepthRenderTargetFormat::kD24S8;
    std::uint32_t pitch_pixels = 0U;
    std::uint32_t height_pixels = 0U;
    MsaaSamples msaa_samples = MsaaSamples::k1X;
    bool already_in_rov = false;
  };
  std::unordered_map<std::uint32_t, PendingColorClear> pending_color_clears;
  std::unordered_map<std::uint32_t, PendingDepthClear> pending_depth_clears;
  bool has_seen_guest_resolve = false;

  // Triple-buffered shared readback buffers (zero stall on OnSwap; coherent on ReadbackLastFrame).
  std::array<id<MTLBuffer>, Metal4Context::max_frames_in_flight> readback_buffers{};
  std::array<std::size_t, Metal4Context::max_frames_in_flight> readback_slot_bytes_per_row{};
  std::size_t readback_bytes_per_row = 0U;
  std::uint32_t readback_alloc_width = 0U;
  std::uint32_t readback_alloc_height = 0U;
  std::uint32_t last_readback_slot = 0U;
  std::uint64_t last_readback_fence = 0U;
  std::uint32_t last_readback_width = 0U;
  std::uint32_t last_readback_height = 0U;
  bool has_completed_readback = false;

  struct PresentSourceMeta {
    bool is_hdr = false;
    bool is_linear_sdr = false;
    bool is_pwl_gamma = false;
    bool has_pwl_dither_floor = false;
  };

  // D3D9-GAP-01: Reusable presentation & readback conversion textures (zero steady-state allocs).
  id<MTLTexture> readback_convert_tex = nil;
  id<MTLTexture> readback_bake_tex = nil;
  id<MTLTexture> readback_upscale_tex = nil;
  id<MTLTexture> msaa_resolve_tex = nil;
  id<MTLTexture> metalfx_upscale_tex = nil;
  id<MTLTexture> swizzle_bake_tex = nil;
  id<MTLTexture> frame_interp_tex = nil;
  id<MTLTexture> neutral_depth_tex = nil;
  id<MTLTexture> zero_motion_tex = nil;
  id<MTLTexture> last_presented_tex = nil;
  PresentSourceMeta last_presented_meta{};

  // S6-GPU-02 & S7-GPU-04: Triple-buffered permanently-resident 1x presentation snapshots +
  // triple-buffered VRR command allocators/buffers/fences/scratch textures guarded by short-hold
  // vrr_present_mutex (lock order: render_mutex -> vrr_present_mutex; HandleDisplayLinkUpdate NEVER
  // acquires render_mutex and NEVER blocks NSRunLoop.mainRunLoop!).
  static constexpr std::uint32_t k_present_snapshot_count = 3U;
  static constexpr std::uint32_t k_vrr_present_slots = 3U;
  mutable std::mutex vrr_present_mutex;
  std::array<id<MTLTexture>, k_present_snapshot_count> present_snapshot_tex{};
  std::array<PresentSourceMeta, k_present_snapshot_count> present_snapshot_meta{};
  std::array<std::uint64_t, k_present_snapshot_count> snapshot_ready_fence{};
  std::array<std::uint64_t, k_present_snapshot_count> snapshot_vrr_read_fence{};
  std::uint32_t present_snapshot_write_idx = 0U;
  std::uint32_t last_snapshot_slot = 0U;
  std::uint32_t pending_snapshot_slot = k_present_snapshot_count;
  std::uint64_t snapshot_generation = 0U;
  std::uint64_t last_presented_snapshot_gen = 0U;
  std::uint32_t stalled_vrr_ticks_on_same_gen = 0U;
  bool real_frame_pending_after_interp = false;
  bool interp_history_reset_needed = true;
  // Number of consecutive encodes since the last reset (MTL4FXFrameInterpolator with
  // requiresPrevColorTexture == NO needs 2 priming encodes: Frame 0 reset -> 1, Frame 1 prime -> 2,
  // Frame 2+ emits synthesized midpoints without duplicate-frame stutter).
  std::uint32_t interp_frames_since_reset = 0U;
  std::uint32_t last_interp_width = 0U;
  std::uint32_t last_interp_height = 0U;
  double last_vrr_guest_timestamp_s = 0.0;
  id<MTLTexture> last_snapshot_tex = nil;
  PresentSourceMeta last_snapshot_meta{};
  bool has_present_snapshot = false;
  id<MTLTexture> vrr_fallback_tex = nil;
  PresentSourceMeta vrr_fallback_meta{};
  std::array<id<MTLTexture>, k_vrr_present_slots> vrr_metalfx_upscale_tex{};
  std::array<id<MTLTexture>, k_vrr_present_slots> vrr_swizzle_bake_tex{};
  std::array<id<MTLTexture>, k_vrr_present_slots> vrr_frame_interp_tex{};
  id<MTLTexture> vrr_neutral_depth_tex = nil;
  id<MTLTexture> vrr_zero_motion_tex = nil;
  std::array<id<MTL4CommandAllocator>, k_vrr_present_slots> vrr_present_allocators{};
  std::array<id<MTL4CommandBuffer>, k_vrr_present_slots> vrr_present_cmd_bufs{};
  std::array<std::uint64_t, k_vrr_present_slots> vrr_present_fences{};
  std::uint32_t vrr_present_next_slot = 0U;
  std::atomic<std::uint64_t> vrr_ticks_skipped_busy{0U};

  // D3D9-GAP-01: Last resolved guest RAM color surfaces indexed by normalized physical base so
  // VdSwap(frontbuffer_ptr, w, h) without an explicit 6-dword SQ_TEX fetch constant still untiles
  // with the exact resolved format, tiling, pitch, endian, and RB-swap settings.
  struct ResolvedGuestSurfaceRecord {
    std::uint32_t phys_base = 0U;
    std::uint32_t width = 0U;
    std::uint32_t height = 0U;
    std::uint32_t pitch_pixels = 0U;
    ColorFormat format = ColorFormat::k_8_8_8_8;
    Endian endian = Endian::k8in32;
    bool tiled = true;
    bool swap_rb = false;
    bool src_is_pwl_gamma = false;
  };
  std::unordered_map<std::uint32_t, ResolvedGuestSurfaceRecord> last_resolved_surfaces;
  std::unordered_set<std::uint32_t> gpu_sampled_resolve_targets;
  std::uint32_t last_resolved_color_phys = 0U;

  // Pre-allocated Metal 4.1 descriptors & state objects (zero steady-state draw allocations!).
  MTLLogicalToPhysicalColorAttachmentMap* color_attachment_map = nil;
  MTLTextureDescriptor* rgb_vfetch_desc = nil;
  MTL4RenderPassDescriptor* msaa_resolve_pass_desc = nil;
  MTL4RenderPassDescriptor* attachmentless_memexport_rp_desc = nil;
  bool active_pass_is_attachmentless_memexport = false;
  NSUInteger rgb32f_buf_align = 16U;
  std::array<id<MTLBuffer>, Metal4Context::max_frames_in_flight> rgb_vfetch_overflow_buffers{};
  std::size_t rgb_vfetch_overflow_offset = 0U;
  std::unordered_map<std::uint64_t, id<MTLDepthStencilState>> depth_stencil_cache;

  // D3D9-GAP-09: Persistent shared hardware visibility buffer (512 x uint64_t = 4 KiB).
  // Slots [0..510] serve PM4_VIZ_QUERY; slot 511 serves PM4_EVENT_WRITE_ZPD / RB_SAMPLE_COUNT_CTL.
  static constexpr std::uint32_t k_visibility_slot_count = 512U;
  static constexpr std::uint32_t k_viz_query_slot_pool = 511U;
  static constexpr std::uint32_t k_zpd_visibility_slot = 511U;
  id<MTLBuffer> visibility_result_buffer = nil;
  std::uint64_t* visibility_result_cpu_ptr = nullptr;
  bool viz_query_active = false;
  std::uint32_t active_viz_query_slot = 0U;
  std::uint32_t next_viz_query_slot = 0U;
  std::uint32_t viz_slots_used_this_frame = 0U;
  bool zpd_counting_active = false;
  std::uint64_t zpd_running_sample_count = 0U;
  std::uint32_t draws_since_last_zpd = 0U;
  bool encoder_vis_mode_active = false;
  std::uint32_t encoder_vis_slot = 0U;

  // Active encoder & frame state.
  id<MTL4RenderCommandEncoder> active_render_encoder = nil;
  bool argument_tables_dirty = false;
  bool frame_cleared_color = false;
  bool frame_cleared_depth = false;
  bool frame_has_draws = false;
  bool frame_has_memexport = false;
  bool frame_has_gpu_memory_writes = false;
  std::uint64_t last_gpu_memory_write_fence = 0U;
  struct DeferredMemWriteEntry {
    std::uint32_t phys_addr = 0U;
    std::uint32_t word_offset = 0U;
    std::uint32_t word_count = 0U;
  };
  std::vector<DeferredMemWriteEntry> pending_deferred_mem_writes;
  std::vector<std::uint32_t> pending_deferred_mem_words;
  std::uint64_t last_deferred_mem_write_fence = 0U;
  bool color_dirty_for_readback = false;
  bool swapped_since_last_draw = false;
  float depth_bounds_min = 0.0F;
  float depth_bounds_max = 1.0F;
  bool depth_bounds_dirty = false;
  TierADepthBiasParams last_depth_bias{};

  // Active shader & hot-path cached pipeline/constant state (minimizes per-draw CPU cost).
  std::uint64_t active_vs_hash = 0U;
  std::uint64_t active_ps_hash = 0U;
  bool active_vs_uses_memexport = false;
  bool active_ps_uses_memexport = false;
  bool active_vs_writes_point_size = false;
  ucode::MemExportEmitInfo active_vs_memexport_info{};
  ucode::MemExportEmitInfo active_ps_memexport_info{};
  std::array<std::optional<ucode::MemExportStreamDesc>, ucode::max_memexport_streams>
      memexport_overrides{};
  std::uint8_t active_ps_color_mask = 0x1U;
  std::uint32_t active_vs_texture_mask = 0U;
  std::uint32_t active_ps_texture_mask = 0U;
  std::uint32_t active_vs_rgb_vfetch_count = 0U;
  std::array<ucode::RgbVFetchBinding, ucode::max_vertex_fetch_slots>
      active_vs_rgb_vfetch_bindings{};
  bool active_ps_uses_kill = true;
  VFetch0Layout active_vs_vfetch0_layout{};
  std::unordered_map<std::uint64_t, bool> ps_uses_kill_by_hash;
  std::unordered_map<std::uint64_t, VFetch0Layout> vs_vfetch0_layout_by_hash;

  // Reusable scratch buffers for PrimitiveProcessor (zero steady-state heap churn).
  std::vector<std::uint32_t> converted_indices_scratch;
  std::vector<RectListSynthesisRecord> rect_records_scratch;

  // Sprint #13 P0-GPU-01: Dirty-page-tracked byte-swapped DMA index buffer cache.
  // Prevents big-endian retail DMA index buffers (k8in16/k8in32) and promoted 16-bit strip
  // buffers from exhausting the per-frame constant ring. Validated via Memory::DirtyTracker
  // (DirtyConsumer::kIndexBufferCache) + hardware FEAT_CRC32 for false-sharing elimination.
  struct DmaIndexCacheKey {
    std::uint32_t phys_addr = 0U;
    std::uint32_t byte_size = 0U;
    std::uint8_t index_type = 0U;
    std::uint8_t endian = 0U;
    std::uint8_t promote_strip = 0U;
    std::uint8_t reserved = 0U;

    [[nodiscard]] bool operator==(const DmaIndexCacheKey&) const noexcept = default;
  };

  struct DmaIndexCacheKeyHash {
    [[nodiscard]] std::size_t operator()(const DmaIndexCacheKey& k) const noexcept {
      std::uint64_t h = (static_cast<std::uint64_t>(k.phys_addr) << 32ULL) |
                        static_cast<std::uint64_t>(k.byte_size);
      const std::uint64_t meta = static_cast<std::uint64_t>(k.index_type) |
                                 (static_cast<std::uint64_t>(k.endian) << 8ULL) |
                                 (static_cast<std::uint64_t>(k.promote_strip) << 16ULL);
      h ^= meta * 0x9E3779B97F4A7C15ULL;
      h ^= h >> 30U;
      h *= 0xBF58476D1CE4E5B9ULL;
      h ^= h >> 27U;
      h *= 0x94D049BB133111EBULL;
      h ^= h >> 31U;
      return static_cast<std::size_t>(h);
    }
  };

  struct DmaIndexCacheEntry {
    id<MTLBuffer> buffer = nil;
    std::uint64_t gpu_address = 0U;
    std::size_t alloc_bytes = 0U;
    std::uint32_t first_page = 0U;
    std::uint32_t last_page = 0U;
    std::uint32_t hash_start = 0U;
    std::uint32_t hash_len = 0U;
    std::uint64_t validated_epoch_sum = 0U;
    std::uint32_t content_crc32 = 0U;
    std::uint64_t last_used_fence = 0U;
    std::uint64_t lru_seq = 0U;
  };

  static constexpr std::size_t k_dma_index_cache_max_bytes = 64ULL * 1024ULL * 1024ULL;
  static constexpr std::size_t k_dma_index_cache_max_entries = 2048U;
  std::vector<std::uint32_t> index_page_epochs;
  std::unordered_map<DmaIndexCacheKey, DmaIndexCacheEntry, DmaIndexCacheKeyHash> dma_index_cache;
  std::size_t dma_index_cache_bytes = 0U;
  std::uint64_t index_cache_lru_seq = 0U;

  bool state_force_rebind = true;
  bool pipeline_dirty = true;
  std::uint64_t last_seen_spec_gen = 0U;
  RenderPipelineKey last_pipeline_key{};
  std::uint64_t last_pipeline_handle = 0U;
  id<MTLRenderPipelineState> last_bound_pso = nil;
  RenderPipelineKey last_guest_mesh_key{};
  id<MTLRenderPipelineState> last_guest_mesh_pso = nil;
  RenderPipelineKey last_guest_tess_key{};
  bool last_guest_tess_is_line = false;
  id<MTLRenderPipelineState> last_guest_tess_pso = nil;
  id<MTLDepthStencilState> last_bound_dss = nil;
  std::uint64_t last_dss_key = ~0ULL;
  std::uint32_t last_stencil_refs = ~0U;

  std::int32_t cached_base_vertex = 0;
  bool cached_half_pixel_offset = true;
  FastClearRemapMode cached_fast_clear_remap = FastClearRemapMode::kNone;
  FastClearRemapMode cached_vp_fast_clear_remap = FastClearRemapMode::kNone;
  MTLViewport last_mtl_viewport{
      .originX = 0.0,
      .originY = 0.0,
      .width = 1280.0,
      .height = 720.0,
      .znear = 0.0,
      .zfar = 1.0,
  };
  std::uint64_t cached_sys_gpu_addr = 0U;
  std::uint64_t cached_vs_const_gpu_addr = 0U;
  std::uint64_t cached_ps_const_gpu_addr = 0U;
  std::uint64_t cached_fetch_gpu_addr = 0U;
  ucode::XelloSystemConstantsLayout cached_sys_layout{};
  ucode::XelloFetchConstantsLayout cached_fetch_layout{};

  // Display mode, swap & VBlank state.
  mutable std::mutex state_mutex;
  DisplayMode display_mode{};
  SwapEventInfo last_swap_info{};
  SwapSurfaceInfo last_swap_surface_info{};
  std::atomic<std::uint64_t> swap_count{0U};
  std::atomic<std::uint64_t> vblank_count{0U};
  std::atomic<bool> vblank_int_status_pending{false};
  std::uint32_t gpu_write_back_ptr = 0U;

  mutable std::mutex callback_mutex;
  VBlankCallback interrupt_callback;
  FramePresentCallback present_callback;

  mutable std::mutex vblank_mutex;
  std::atomic<bool> vblank_stop_requested{false};
  bool vblank_running = false;
  std::thread vblank_thread;

  // Counters.
  std::atomic<std::uint64_t> draws_executed{0U};
  std::atomic<std::uint64_t> indexed_draws_zero_copy{0U};
  std::atomic<std::uint64_t> indexed_draws_staged{0U};
  std::atomic<std::uint64_t> non_indexed_draws{0U};
  std::atomic<std::uint64_t> converted_primitive_draws{0U};
  std::atomic<std::uint64_t> rgb_vfetch_views_stamped{0U};
  std::atomic<std::uint64_t> resolves_executed{0U};
  std::atomic<std::uint64_t> swaps_committed{0U};
  std::atomic<std::uint64_t> memory_writes{0U};
  std::atomic<std::uint64_t> event_writes{0U};
  std::atomic<std::uint64_t> viz_queries_resolved{0U};
  std::atomic<std::uint64_t> zpd_events_resolved{0U};
  std::atomic<std::uint64_t> zpd_zero_draw_skips{0U};
  std::atomic<std::uint64_t> front_and_back_culled_draws{0U};
  std::atomic<std::uint64_t> strip_index_promotions{0U};
  std::atomic<std::uint64_t> constant_ring_flushes{0U};
  std::atomic<std::uint64_t> constant_ring_drops{0U};
  std::atomic<std::uint64_t> index_cache_hits{0U};
  std::atomic<std::uint64_t> index_cache_misses{0U};
  std::atomic<std::uint64_t> shader_loads{0U};
  std::atomic<std::uint64_t> tier_a_passes{0U};
  std::atomic<std::uint64_t> tier_b_passes{0U};
  std::atomic<std::uint64_t> tier_escalations{0U};
  std::atomic<std::uint64_t> tier_deescalations{0U};
  std::atomic<std::uint64_t> mesh_shader_draws{0U};
  std::atomic<std::uint64_t> guest_mesh_shader_draws{0U};
  std::atomic<std::uint64_t> tess_draws{0U};
  std::atomic<std::uint64_t> frontbuffer_swaps_presented{0U};
  std::atomic<std::uint64_t> memexport_draws{0U};
  std::atomic<std::uint64_t> memexport_barriers{0U};
  std::atomic<std::uint64_t> memexport_shared_events{0U};
  std::atomic<std::uint64_t> readback_fast_resolves{0U};
  std::atomic<std::uint64_t> readback_full_resolves{0U};
  std::atomic<std::uint64_t> readback_skipped_resolves{0U};

  [[nodiscard]] ReadbackMode ConfiguredReadbackMode() const noexcept {
    std::scoped_lock lock(state_mutex);
    return has_explicit_readback_mode ? explicit_readback_mode : GetConfiguredReadbackMode();
  }

  [[nodiscard]] ReadbackMode EffectiveReadbackMode() const noexcept {
    const std::uint32_t tid = active_title_id.load(std::memory_order_acquire);
    return ResolveEffectiveReadbackMode(ConfiguredReadbackMode(),
                                        (tid != 0U) ? tid : config.title_id);
  }

  void SyncTierPolicyStatsLocked() noexcept {
    const EdramTierPolicyStats pstats = edram_rov_engine.tier_policy().Stats();
    tier_a_passes.store(pstats.tier_a_passes, std::memory_order_relaxed);
    tier_b_passes.store(pstats.tier_b_passes, std::memory_order_relaxed);
    tier_escalations.store(pstats.escalations_to_tier_b, std::memory_order_relaxed);
    tier_deescalations.store(pstats.deescalations_to_tier_a, std::memory_order_relaxed);
  }

  bool AllocateRenderTargetsLocked(std::uint32_t width, std::uint32_t height) {
    id<MTLDevice> device = context.impl()->device;
    if (device == nil) {
      return false;
    }

    const std::uint32_t w = std::clamp(width, k_min_rt_dim, k_max_rt_dim);
    const std::uint32_t h = std::clamp(height, k_min_rt_dim, k_max_rt_dim);

    @autoreleasepool {
      color_texture = nil;
      for (auto& rb : readback_buffers) {
        if (rb != nil) {
          context.impl()->RemoveResidentAllocation(rb);
          rb = nil;
        }
      }

      // Triple-buffered readback staging buffers (StorageModeShared | Untracked).
      readback_bytes_per_row =
          xello::base::AlignUp(static_cast<std::size_t>(w) * 4U, k_readback_row_alignment);
      readback_slot_bytes_per_row.fill(readback_bytes_per_row);
      readback_alloc_width = w;
      readback_alloc_height = h;
      if (config.enable_readback_capture) {
        const std::size_t total_rb_bytes = readback_bytes_per_row * static_cast<std::size_t>(h);
        const MTLResourceOptions rb_opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        for (std::uint32_t i = 0U; i < Metal4Context::max_frames_in_flight; ++i) {
          readback_buffers[i] = [device newBufferWithLength:total_rb_bytes options:rb_opts];
          if (readback_buffers[i] == nil) {
            return false;
          }
          readback_buffers[i].label = [NSString stringWithFormat:@"Xello-Readback-%u", i];
          context.impl()->AddResidentAllocation(readback_buffers[i]);
        }
      }

      rt_width = w;
      rt_height = h;
      edram_rt_width = w;
      edram_rt_height = h;
      has_completed_readback = false;
      last_readback_fence = 0U;

      // Pre-warm default EdramManager pass surfaces (Private Lossless color + depth).
      EdramRenderPassRequest warmup{};
      warmup.width = w;
      warmup.height = h;
      warmup.msaa_samples = MsaaSamples::k1X;
      warmup.transient_color = !config.enable_readback_capture;
      warmup.transient_depth = !config.enable_readback_capture;
      warmup.force_tier_a = true;
      warmup.pass_desc.color_targets[0] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = true,
          .edram_base = 0U,
          .pitch_pixels = w,
          .height_pixels = h,
          .msaa_samples = MsaaSamples::k1X,
          .color_format = ColorRenderTargetFormat::k_8_8_8_8,
      };
      warmup.pass_desc.depth_target = EdramSurfaceDesc{
          .active = true,
          .is_depth = true,
          .cleared_before_load = true,
          .edram_base = 1024U,
          .pitch_pixels = w,
          .height_pixels = h,
          .msaa_samples = MsaaSamples::k1X,
          .depth_format = DepthRenderTargetFormat::kD24S8,
      };
      if (edram_manager.IsInitialized()) {
        if (!edram_manager.PrepareRenderPass(warmup, &active_edram_pass)) {
          return false;
        }
        edram_manager.ResetTileTracker();
        edram_manager.ResetStats();
        if (edram_manager.rov_engine() != &edram_rov_engine) {
          edram_rov_engine.tier_policy().Reset();
        }
        active_pass_is_rov = false;
        active_pass_msaa = MsaaSamples::k1X;
        active_pass_pitch_px = w;
        active_pass_edram_height = h;
        frame_cleared_color = false;
        frame_cleared_depth = false;
        pending_color_clears.clear();
        pending_depth_clears.clear();
        color_texture = GetEdramActiveColorTexture(edram_manager, 0U);
      }
      return true;
    }
  }

  id<MTLDepthStencilState> GetOrCreateDepthStencilStateLocked(const RbDepthControl& dc,
                                                              const RbStencilRefMask& front_rm,
                                                              const RbStencilRefMask& back_rm) {
    const std::uint64_t key = BuildDepthStencilKey(dc, front_rm, back_rm);
    if (key == last_dss_key && last_bound_dss != nil) {
      return last_bound_dss;
    }
    if (const auto it = depth_stencil_cache.find(key); it != depth_stencil_cache.end()) {
      return it->second;
    }
    @autoreleasepool {
      MTLDepthStencilDescriptor* desc = [[MTLDepthStencilDescriptor alloc] init];
      desc.depthCompareFunction =
          dc.z_enable() ? MapCompareFunction(dc.z_func()) : MTLCompareFunctionAlways;
      desc.depthWriteEnabled = (dc.z_enable() && dc.z_write_enable()) ? YES : NO;
      // D3D9-GAP-04: Full Tier-A single-sided + two-sided (backface_enable) stencil from
      // RB_DEPTHCONTROL, RB_STENCILREFMASK and RB_STENCILREFMASK_BF. Metal's front face follows
      // setFrontFacingWinding (PA_SU_SC_MODE_CNTL::face), matching Xenos face classification.
      if (dc.stencil_enable()) {
        MTLStencilDescriptor* front = [[MTLStencilDescriptor alloc] init];
        front.stencilCompareFunction = MapCompareFunction(dc.stencil_func());
        front.stencilFailureOperation = MapStencilOp(dc.stencil_fail());
        front.depthFailureOperation = MapStencilOp(dc.stencil_zfail());
        front.depthStencilPassOperation = MapStencilOp(dc.stencil_zpass());
        front.readMask = front_rm.stencil_mask();
        front.writeMask = front_rm.stencil_write_mask();
        desc.frontFaceStencil = front;

        if (dc.backface_enable()) {
          MTLStencilDescriptor* back = [[MTLStencilDescriptor alloc] init];
          back.stencilCompareFunction = MapCompareFunction(dc.stencil_func_bf());
          back.stencilFailureOperation = MapStencilOp(dc.stencil_fail_bf());
          back.depthFailureOperation = MapStencilOp(dc.stencil_zfail_bf());
          back.depthStencilPassOperation = MapStencilOp(dc.stencil_zpass_bf());
          back.readMask = back_rm.stencil_mask();
          back.writeMask = back_rm.stencil_write_mask();
          desc.backFaceStencil = back;
        } else {
          desc.backFaceStencil = front;
        }
      }
      id<MTLDepthStencilState> dss =
          [context.impl()->device newDepthStencilStateWithDescriptor:desc];
      depth_stencil_cache.emplace(key, dss);
      return dss;
    }
  }

  void EndRenderEncoderLocked() {
    if (active_render_encoder == nil) {
      return;
    }
    if (active_vs_uses_memexport || active_ps_uses_memexport) {
      const BarrierRecord prod = barrier_tracker.PlanProducerBarrier(
          ResourceDomain::kGuestRam, GpuStage::kVertex | GpuStage::kFragment,
          GpuStage::kVertex | GpuStage::kDispatch | GpuStage::kBlit,
          BarrierVisibility::kDeviceAndAlias);
      EmitBarrierOnEncoder(active_render_encoder, prod);
      if (!prod.IsNoOp()) {
        memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
      }
    }
    [active_render_encoder endEncoding];
    active_render_encoder = nil;
    active_pass_is_rov = false;
    active_pass_is_attachmentless_memexport = false;
    argument_tables_dirty = false;
    encoder_vis_mode_active = false;
    barrier_tracker.EndEncoder();
  }

  void SyncVisibilityResultModeLocked(const RegisterFile& regs) noexcept {
    if (active_render_encoder == nil || visibility_result_buffer == nil) {
      return;
    }
    // S6-GPU-04: On Tier-B ROV passes, exact per-sample occlusion counting (respecting ROV Z/S
    // tests, 2x/4x MSAA sample counts, and zfail_op != KEEP stencil writes) is performed via atomic
    // adds to [[buffer(6)]] inside xenos_rov_edram_om_commit; disable hardware counting to prevent
    // double-counting or false counts on failed-Z stencil writes.
    if (active_pass_is_rov) {
      if (encoder_vis_mode_active) {
        [active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
        encoder_vis_mode_active = false;
      }
      return;
    }
    const bool want_viz = viz_query_active;
    const bool want_zpd =
        !want_viz && (zpd_counting_active || (regs.Read(Register::kRbSampleCountCtl) != 0U));
    const bool want_active = want_viz || want_zpd;
    const std::uint32_t want_slot = want_viz ? active_viz_query_slot : k_zpd_visibility_slot;
    if (want_active) {
      if (!encoder_vis_mode_active || encoder_vis_slot != want_slot) {
        [active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeCounting
                                                offset:static_cast<NSUInteger>(want_slot) * 8U];
        encoder_vis_mode_active = true;
        encoder_vis_slot = want_slot;
      }
    } else if (encoder_vis_mode_active) {
      [active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0];
      encoder_vis_mode_active = false;
    }
  }

  void RecordDrawForZpdLocked(const RegisterFile& regs) noexcept {
    if (!viz_query_active &&
        (zpd_counting_active || (regs.Read(Register::kRbSampleCountCtl) != 0U))) {
      ++draws_since_last_zpd;
    }
  }

  void HarvestCompletedZpdSlotLocked() noexcept {
    if (visibility_result_cpu_ptr != nullptr) {
      const std::uint64_t delta = visibility_result_cpu_ptr[k_zpd_visibility_slot];
      visibility_result_cpu_ptr[k_zpd_visibility_slot] = 0ULL;
      zpd_running_sample_count += delta;
    }
    draws_since_last_zpd = 0U;
  }

  [[nodiscard]] std::uint8_t EffectivePassColorMaskLocked(const RegisterFile& regs) const noexcept {
    if (regs.rb_mode_control().edram_mode() == EdramMode::kDepthOnly) {
      return 0U;
    }
    if (AnalyzeDualSourceState(regs).dual_source_rt0) {
      return 0x1U;
    }
    return (active_ps_color_mask != 0U) ? active_ps_color_mask : 0x1U;
  }

  EdramTierDecision BeginEdramPassTierLocked(const EdramPassDesc& pass_desc) noexcept {
    EdramTierPolicy& policy = edram_rov_engine.tier_policy();
    const EdramTierDecision decision = policy.BeginRenderPass(pass_desc);
    SyncTierPolicyStatsLocked();

    if (decision.transition == EdramTierTransition::kMaterializeTierAToTierB) {
      (void)edram_rov_engine.RecordTierTransitionBarrier(EdramTier::kTierA_NativeTBDR,
                                                         EdramTier::kTierB_BitExactROV,
                                                         GpuStage::kFragment, GpuStage::kFragment);
    } else if (decision.transition == EdramTierTransition::kUnpackTierBToTierA) {
      (void)edram_rov_engine.RecordTierTransitionBarrier(EdramTier::kTierB_BitExactROV,
                                                         EdramTier::kTierA_NativeTBDR,
                                                         GpuStage::kFragment, GpuStage::kFragment);
    }
    return decision;
  }

  void PopulateMemExportStreamsLocked(const RegisterFile& regs,
                                      ucode::XelloFetchConstantsLayout* out_layout) noexcept {
    out_layout->memexport_streams = {};
    const auto vs_raw = regs.VsConstantsRaw();
    const auto ps_raw = regs.PsConstantsRaw();

    for (std::uint32_t s = 0U; s < ucode::max_memexport_streams; ++s) {
      if (memexport_overrides[s].has_value()) {
        out_layout->memexport_streams[s] =
            ucode::PackMemExportStreamConstant(*memexport_overrides[s]);
        continue;
      }
      if (active_vs_memexport_info.active &&
          ((active_vs_memexport_info.stream_mask & (1U << s)) != 0U)) {
        const std::int16_t ci = active_vs_memexport_info.stream_const_indices[s];
        if (ci >= 0 && ci < static_cast<std::int16_t>(vs_float4_const_count)) {
          std::array<std::uint32_t, 4U> raw{};
          std::memcpy(raw.data(), vs_raw.data() + (static_cast<std::size_t>(ci) * 4U), sizeof(raw));
          out_layout->memexport_streams[s] = DecodeXenosMemExportStreamConstant(raw);
          continue;
        }
      }
      if (active_ps_memexport_info.active &&
          ((active_ps_memexport_info.stream_mask & (1U << s)) != 0U)) {
        const std::int16_t ci = active_ps_memexport_info.stream_const_indices[s];
        if (ci >= 0 && ci < static_cast<std::int16_t>(ps_float4_const_count)) {
          std::array<std::uint32_t, 4U> raw{};
          std::memcpy(raw.data(), ps_raw.data() + (static_cast<std::size_t>(ci) * 4U), sizeof(raw));
          out_layout->memexport_streams[s] = DecodeXenosMemExportStreamConstant(raw);
        }
      }
    }
  }

  void NotifyGpuMemoryWriteLocked(std::uint32_t phys_addr, std::uint32_t byte_len) noexcept {
    if (byte_len == 0U) {
      return;
    }
    if (memory != nullptr && memory->IsInitialized()) {
      memory->dirty_tracker().MarkRangeDirty(phys_addr, byte_len);
    }
    if (texture_cache.IsInitialized()) {
      texture_cache.MarkGpuWrittenRange(phys_addr, byte_len);
    }
  }

  void MarkMemExportDirtyPagesLocked() noexcept {
    for (std::uint32_t s = 0U; s < ucode::max_memexport_streams; ++s) {
      const ucode::MemExportDirtyRange range = ucode::ComputeMemExportDirtyRange(
          cached_fetch_layout.memexport_streams[s], static_cast<std::uint8_t>(s));
      if (range.size_bytes > 0U) {
        NotifyGpuMemoryWriteLocked(range.physical_base_bytes, range.size_bytes);
      }
    }
  }

  bool UploadRovOmParamsLocked(const RegisterFile& regs) {
    if (!active_pass_is_rov || !edram_rov_engine.IsInitialized()) {
      return true;
    }
    const std::uint8_t mask = EffectivePassColorMaskLocked(regs);
    ucode::XelloRovOmParamsLayout rov =
        BuildRovOmParams(regs, edram_rt_width, mask, depth_bounds_min, depth_bounds_max,
                         active_pass_msaa, active_pass_pitch_px);
    const bool want_viz = viz_query_active;
    const bool want_zpd =
        !want_viz && (zpd_counting_active || (regs.Read(Register::kRbSampleCountCtl) != 0U));
    const bool want_occ = (want_viz || want_zpd) && (visibility_result_buffer != nil);
    const std::uint32_t occ_slot = want_viz ? active_viz_query_slot : k_zpd_visibility_slot;
    if (want_occ) {
      rov.flags |= ucode::rov_om_flag_occlusion_query_enable;
    }
    const ConstantRingSlice slice =
        context.AllocateConstants(sizeof(ucode::XelloRovOmParamsLayout), 16U);
    if (!slice.valid()) {
      return false;
    }
    std::memcpy(slice.cpu_ptr, &rov, sizeof(rov));
    id<MTL4ArgumentTable> fs_tbl = context.impl()->fragment_argument_table;
    [fs_tbl setAddress:slice.gpu_address atIndex:ucode::rov_om_params_buffer_index];
    [fs_tbl setAddress:edram_rov_engine.raw_edram_buffer_gpu_address()
               atIndex:ucode::rov_edram_buffer_index];
    const std::uint64_t occ_addr =
        (visibility_result_buffer != nil)
            ? (visibility_result_buffer.gpuAddress + (static_cast<std::uint64_t>(occ_slot) * 8ULL))
            : slice.gpu_address;
    [fs_tbl setAddress:occ_addr atIndex:ucode::rov_occlusion_buffer_index];
    return true;
  }

  bool EnsureFrameActiveLocked() {
    if (context.IsFrameActive()) {
      return true;
    }
    if (!context.BeginFrame()) {
      return false;
    }
    rgb_vfetch_overflow_offset = 0U;
    barrier_tracker.BeginCommandBuffer();
    state_force_rebind = true;
    cached_sys_gpu_addr = 0U;
    cached_vs_const_gpu_addr = 0U;
    cached_ps_const_gpu_addr = 0U;
    cached_fetch_gpu_addr = 0U;
    return true;
  }

  void BindTexturesBeforeRenderPassLocked(const RegisterFile& regs,
                                          bool also_bind_compute = false) {
    const std::uint32_t combined_mask = active_vs_texture_mask | active_ps_texture_mask;
    if (combined_mask == 0U || !texture_cache.IsInitialized()) {
      return;
    }

    // CRIT-04: Guarantee frame slot is active BEFORE allocating any transient view slots so
    // BeginFrame() can never reset transient_view_slot_offset after Draw 1 binds textures!
    if (!EnsureFrameActiveLocked()) {
      return;
    }
    if (context.impl()->TransientViewSlotsRemaining() < 64U) {
      (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (!EnsureFrameActiveLocked()) {
        return;
      }
    }

    // Fast path probe: check whether any bound texture slot requires compute untiling.
    bool any_needs_compute = false;
    std::array<BoundTextureHandle, ucode::max_texture_bindings> bound{};
    std::array<bool, ucode::max_texture_bindings> slot_needs_compute{};
    const std::uint64_t next_fence = context.LastSubmittedFenceValue() + 1U;

    for (std::uint32_t slot = 0U; slot < ucode::max_texture_bindings; ++slot) {
      if ((combined_mask & (1U << slot)) == 0U) {
        continue;
      }
      const TextureFetchConstant tfc = regs.GetTextureFetchConstant(slot);
      if (tfc.type() != 2U) {
        continue;
      }
      if (!last_resolved_surfaces.empty()) {
        std::uint32_t tex_phys = 0U;
        if (!CommandProcessor::NormalizePhysicalAddress(tfc.base_address(), &tex_phys)) {
          tex_phys = tfc.base_address() & xello::memory::physical_address_mask;
        }
        const std::uint32_t aligned_tex_phys = tex_phys & 0xFFFFF000U;
        if (last_resolved_surfaces.contains(tex_phys)) {
          gpu_sampled_resolve_targets.insert(tex_phys);
        } else if (aligned_tex_phys != tex_phys &&
                   last_resolved_surfaces.contains(aligned_tex_phys)) {
          gpu_sampled_resolve_targets.insert(aligned_tex_phys);
        }
      }
      bool needs_comp = false;
      bound[slot] = ResolveTextureBindingInternal(texture_cache, tfc, nil, &barrier_tracker,
                                                  next_fence, &needs_comp);
      if (needs_comp) {
        slot_needs_compute[slot] = true;
        any_needs_compute = true;
      }
    }

    // Batched compute untile path: only breaks the active render pass on cache miss / mutation!
    if (any_needs_compute) {
      EndRenderEncoderLocked();
      if (!EnsureFrameActiveLocked()) {
        return;
      }
      id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
      id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
      if (comp_enc != nil) {
        barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
        std::array<BarrierRecord, 2U> ram_barriers{};
        const std::size_t ram_count = barrier_tracker.PlanReadBarriers(
            ResourceDomain::kGuestRam, GpuStage::kDispatch, /*aliased_read=*/false, ram_barriers);
        for (std::size_t bi = 0U; bi < ram_count; ++bi) {
          EmitBarrierOnEncoder(comp_enc, ram_barriers[bi]);
        }

        for (std::uint32_t slot = 0U; slot < ucode::max_texture_bindings; ++slot) {
          if (!slot_needs_compute[slot]) {
            continue;
          }
          const TextureFetchConstant tfc = regs.GetTextureFetchConstant(slot);
          bound[slot] = ResolveTextureBindingInternal(texture_cache, tfc, comp_enc,
                                                      &barrier_tracker, next_fence, nullptr);
        }

        [comp_enc endEncoding];
        barrier_tracker.EndEncoder();
      }
    }

    id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
    id<MTL4ArgumentTable> fs_tbl = context.impl()->fragment_argument_table;
    id<MTL4ArgumentTable> comp_tbl =
        also_bind_compute ? context.impl()->compute_argument_table : nil;
    for (std::uint32_t slot = 0U; slot < ucode::max_texture_bindings; ++slot) {
      if (!bound[slot].valid) {
        continue;
      }
      const NSUInteger smp_slot = slot & (ucode::max_sampler_bindings - 1U);
      if ((active_vs_texture_mask & (1U << slot)) != 0U) {
        [vs_tbl setTexture:bound[slot].texture_id atIndex:slot];
        [vs_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
        if (comp_tbl != nil) {
          [comp_tbl setTexture:bound[slot].texture_id atIndex:slot];
          [comp_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
        }
      }
      if ((active_ps_texture_mask & (1U << slot)) != 0U) {
        [fs_tbl setTexture:bound[slot].texture_id atIndex:slot];
        [fs_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
      }
    }
  }

  [[nodiscard]] bool NeedsDynamicRgbVFetchRebindLocked(const RegisterFile& regs) const noexcept {
    const std::span<const ucode::RgbVFetchBinding> bindings(active_vs_rgb_vfetch_bindings.data(),
                                                            active_vs_rgb_vfetch_count);
    for (const auto& binding : bindings) {
      const VertexFetchConstant vfc = regs.GetVertexFetchConstant(binding.fetch_slot);
      if (vfc.endian() != Endian::kNone) {
        return true;
      }
      std::uint32_t phys = 0U;
      if (!CommandProcessor::NormalizePhysicalAddress(vfc.address(), &phys)) {
        phys = vfc.address() & xello::memory::physical_address_mask;
      }
      if ((phys % std::max<NSUInteger>(rgb32f_buf_align, 16U)) != 0U) {
        return true;
      }
    }
    return false;
  }

  void BindRgbVFetchTextureBuffersLocked(const RegisterFile& regs,
                                         const DrawCallInfo* draw_info = nullptr,
                                         bool also_bind_compute = false) {
    if (active_vs_rgb_vfetch_count == 0U || rgb_vfetch_desc == nil) {
      return;
    }

    id<MTLDevice> device = context.impl()->device;
    id<MTLTextureViewPool> pool = context.impl()->texture_view_pool;
    id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
    id<MTL4ArgumentTable> comp_tbl =
        also_bind_compute ? context.impl()->compute_argument_table : nil;
    constexpr std::size_t k_max_const_ring_vfetch_bytes = 128U * 1024U;

    const std::span<const ucode::RgbVFetchBinding> bindings(active_vs_rgb_vfetch_bindings.data(),
                                                            active_vs_rgb_vfetch_count);
    for (const auto& binding : bindings) {
      const VertexFetchConstant vfc = regs.GetVertexFetchConstant(binding.fetch_slot);
      std::uint32_t phys = 0U;
      if (!CommandProcessor::NormalizePhysicalAddress(vfc.address(), &phys)) {
        phys = vfc.address() & xello::memory::physical_address_mask;
      }

      std::uint32_t elem_bytes = 0U;
      const MTLPixelFormat fmt = MapRgbVFetchPixelFormat(binding, &elem_bytes);
      if (fmt == MTLPixelFormatInvalid || elem_bytes == 0U) {
        continue;
      }
      const NSUInteger fmt_align = (fmt == MTLPixelFormatRGB32Float)
                                       ? rgb32f_buf_align
                                       : [device minimumTextureBufferAlignmentForPixelFormat:fmt];
      const NSUInteger align = std::max<NSUInteger>(fmt_align, 16U);

      const std::uint32_t full_size_bytes =
          std::max<std::uint32_t>(vfc.size_dwords() * 4U, elem_bytes);

      const std::uint32_t view_slot = context.impl()->AllocateTransientViewSlot();
      if (view_slot == 0U) {
        continue;
      }

      rgb_vfetch_desc.textureType = MTLTextureTypeTextureBuffer;
      rgb_vfetch_desc.pixelFormat = fmt;
      rgb_vfetch_desc.height = 1U;
      rgb_vfetch_desc.depth = 1U;
      rgb_vfetch_desc.mipmapLevelCount = 1U;
      rgb_vfetch_desc.storageMode = MTLStorageModeShared;
      rgb_vfetch_desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      // Strictly read-only: macOS 27 Metal 4.1 forbids MTLTextureUsageShaderWrite on RGB* formats.
      rgb_vfetch_desc.usage = MTLTextureUsageShaderRead;

      MTLResourceID view_id{};
      const std::uint32_t full_elem_count =
          std::max<std::uint32_t>(full_size_bytes / elem_bytes, 1U);
      const std::size_t full_raw_bytes = static_cast<std::size_t>(full_elem_count) * elem_bytes;
      const std::size_t full_aligned_bytes = xello::base::AlignUp(full_raw_bytes, align);

      if (vfc.endian() == Endian::kNone && (phys % align) == 0U && context.HasGuestRamBuffer() &&
          static_cast<std::uint64_t>(phys) + full_aligned_bytes <= context.GuestRamSizeBytes()) {
        // Zero-copy read-only RGB* texture buffer view straight over 512 MiB guestRAMBuffer!
        rgb_vfetch_desc.width = full_elem_count;
        view_id = [pool setTextureViewFromBuffer:context.impl()->guest_ram_buffer
                                      descriptor:rgb_vfetch_desc
                                          offset:phys
                                     bytesPerRow:full_aligned_bytes
                                         atIndex:view_slot];
      } else if (memory != nullptr && memory->IsInitialized()) {
        // Endian-swapped or unaligned vertex stream: bound the staged range to the active draw
        // window when non-indexed so 2+ MiB dynamic vertex rings never starve the constant ring.
        std::size_t copy_start_byte = 0U;
        std::size_t needed_bytes = full_size_bytes;
        // Only slice non-indexed staging to [base_vertex .. base_vertex + count - 1] when the
        // shader indexes vfetch directly from unmodified r0.x; SetStreamSourceFreq instancing and
        // ALU-computed indices may read arbitrary elements < base_vertex or > max_vtx.
        if (draw_info != nullptr && !draw_info->is_indexed() && !binding.uses_computed_index &&
            binding.stride_dwords > 0U) {
          const std::uint64_t stride_bytes = static_cast<std::uint64_t>(binding.stride_dwords) * 4U;
          const std::uint64_t offset_bytes =
              static_cast<std::uint64_t>(std::max<std::int32_t>(0, binding.offset_dwords)) * 4U;
          const std::int64_t min_vtx = std::max<std::int64_t>(0, draw_info->base_vertex);
          const std::int64_t last_draw_vtx =
              (draw_info->index_count > 0U)
                  ? (static_cast<std::int64_t>(draw_info->base_vertex) +
                     static_cast<std::int64_t>(draw_info->index_count) - 1)
                  : min_vtx;
          const std::int64_t max_vtx = std::max<std::int64_t>(min_vtx, last_draw_vtx);
          const std::uint64_t req_end = std::min<std::uint64_t>(
              full_size_bytes,
              (static_cast<std::uint64_t>(max_vtx) * stride_bytes) + offset_bytes + elem_bytes);
          needed_bytes = static_cast<std::size_t>(std::max<std::uint64_t>(req_end, elem_bytes));
          copy_start_byte = static_cast<std::size_t>(
              std::min<std::uint64_t>(req_end, static_cast<std::uint64_t>(min_vtx) * stride_bytes));
          copy_start_byte &= ~static_cast<std::size_t>(3U);
        }

        const std::uint32_t elem_count = std::max<std::uint32_t>(
            static_cast<std::uint32_t>((needed_bytes + elem_bytes - 1U) / elem_bytes), 1U);
        const std::size_t raw_bytes = static_cast<std::size_t>(elem_count) * elem_bytes;
        const std::size_t aligned_bytes = xello::base::AlignUp(raw_bytes, align);
        rgb_vfetch_desc.width = elem_count;

        id<MTLBuffer> staging_buf = nil;
        NSUInteger staging_offset = 0U;
        void* dst_base_ptr = nullptr;

        if (aligned_bytes <= k_max_const_ring_vfetch_bytes) {
          const ConstantRingSlice slice = context.AllocateConstants(aligned_bytes, align);
          if (slice.valid()) {
            staging_buf = context.impl()->constant_ring_buffer;
            staging_offset = slice.buffer_offset;
            dst_base_ptr = slice.cpu_ptr;
          }
        }
        if (staging_buf == nil) {
          const std::uint32_t slot = context.CurrentFrameSlot();
          const std::size_t aligned_off = xello::base::AlignUp(rgb_vfetch_overflow_offset, align);
          const std::size_t required_cap = aligned_off + aligned_bytes;
          __strong id<MTLBuffer>& overflow = rgb_vfetch_overflow_buffers[slot];
          if (overflow == nil || overflow.length < required_cap) {
            @autoreleasepool {
              if (overflow != nil) {
                context.impl()->RetireAllocation(overflow, context.NextCommitFenceValue());
                overflow = nil;
              }
              const std::size_t alloc_len =
                  xello::base::AlignUp(std::max<std::size_t>(required_cap, 256U * 1024U),
                                       static_cast<std::size_t>(4096U));
              overflow = [device newBufferWithLength:alloc_len
                                             options:(MTLResourceStorageModeShared |
                                                      MTLResourceHazardTrackingModeUntracked)];
              if (overflow != nil) {
                overflow.label = @"Xello-RgbVFetchOverflow";
                (void)context.impl()->AddResidentAllocation(overflow);
              }
            }
          }
          if (overflow == nil || overflow.contents == nullptr) {
            continue;
          }
          staging_buf = overflow;
          staging_offset = aligned_off;
          dst_base_ptr = static_cast<std::uint8_t*>(overflow.contents) + aligned_off;
          rgb_vfetch_overflow_offset = aligned_off + aligned_bytes;
        }

        const std::size_t avail_bytes =
            (phys < xello::memory::physical_ram_size)
                ? static_cast<std::size_t>(xello::memory::physical_ram_size - phys)
                : 0U;
        const std::size_t copy_end = std::min(raw_bytes, avail_bytes);
        const std::size_t copy_begin = std::min(copy_start_byte, copy_end);
        const std::size_t copy_len = copy_end - copy_begin;
        auto* dst8 = static_cast<std::uint8_t*>(dst_base_ptr);
        if (copy_begin > 0U) {
          std::memset(dst8, 0, copy_begin);
        }
        if (aligned_bytes > copy_end) {
          std::memset(dst8 + copy_end, 0, aligned_bytes - copy_end);
        }
        const std::uint8_t* src = memory->TranslatePhysical(phys) + copy_begin;
        if (vfc.endian() == Endian::kNone) {
          if (copy_len > 0U) {
            std::memcpy(dst8 + copy_begin, src, copy_len);
          }
        } else if (copy_len > 0U) {
          const std::size_t full_dwords = copy_len / 4U;
          auto* dst32 = reinterpret_cast<std::uint32_t*>(dst8 + copy_begin);
          for (std::size_t w = 0U; w < full_dwords; ++w) {
            std::uint32_t raw = 0U;
            std::memcpy(&raw, src + (w * 4U), sizeof(raw));
            dst32[w] = GpuEndianSwap32(raw, vfc.endian());
          }
          const std::size_t rem_offset = full_dwords * 4U;
          if (rem_offset < copy_len) {
            std::uint32_t tail = 0U;
            std::memcpy(&tail, src + rem_offset, copy_len - rem_offset);
            const std::uint32_t swapped = GpuEndianSwap32(tail, vfc.endian());
            std::memcpy(dst8 + copy_begin + rem_offset, &swapped, copy_len - rem_offset);
          }
        }
        view_id = [pool setTextureViewFromBuffer:staging_buf
                                      descriptor:rgb_vfetch_desc
                                          offset:staging_offset
                                     bytesPerRow:aligned_bytes
                                         atIndex:view_slot];
      } else {
        continue;
      }

      [vs_tbl setTexture:view_id atIndex:binding.texture_index];
      if (comp_tbl != nil) {
        [comp_tbl setTexture:view_id atIndex:binding.texture_index];
      }
      rgb_vfetch_views_stamped.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  static constexpr std::uint32_t k_max_auto_edram_dim = 2560U;

  void ExpandEdramCanvasLocked(std::uint32_t target_w, std::uint32_t target_h) {
    const std::uint32_t clamped_w = std::min(target_w, k_max_auto_edram_dim);
    const std::uint32_t clamped_h = std::min(target_h, k_max_auto_edram_dim);
    const std::uint32_t new_w = std::max(edram_rt_width, clamped_w);
    const std::uint32_t new_h = std::max(edram_rt_height, clamped_h);
    if (new_w == edram_rt_width && new_h == edram_rt_height) {
      return;
    }
    EndRenderEncoderLocked();
    if (edram_manager.IsInitialized() && edram_rov_engine.IsInitialized()) {
      // Preserve any live Tier-A surfaces in raw 10 MiB eDRAM across this one-time canvas growth.
      (void)edram_manager.MaterializeLiveTierAToRovForResolve();
    }
    edram_rt_width = new_w;
    edram_rt_height = new_h;
    state_force_rebind = true;
    XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
                   "Metal4GraphicsSystem: expanded eDRAM render canvas to {}x{} (display {}x{})",
                   edram_rt_width, edram_rt_height, rt_width, rt_height);
  }

  void MaybeGrowEdramCanvasForDrawLocked(const RegisterFile& regs) {
    const ScissorRect win_sc = regs.GetWindowScissor();
    const ScissorRect scr_sc = regs.GetScreenScissor();
    const PaScWindowOffset win_off = regs.pa_sc_window_offset();

    std::uint32_t sc_w = 0U;
    std::uint32_t sc_h = 0U;
    if (win_sc.right > win_sc.left && win_sc.bottom > win_sc.top) {
      const std::int64_t ox =
          win_sc.window_offset_disable ? 0 : static_cast<std::int64_t>(win_off.window_x_offset());
      const std::int64_t oy =
          win_sc.window_offset_disable ? 0 : static_cast<std::int64_t>(win_off.window_y_offset());
      const std::int64_t r = static_cast<std::int64_t>(win_sc.right) + ox;
      const std::int64_t b = static_cast<std::int64_t>(win_sc.bottom) + oy;
      if (r > 0 && std::cmp_less_equal(r, k_max_auto_edram_dim)) {
        sc_w = static_cast<std::uint32_t>(r);
      }
      if (b > 0 && std::cmp_less_equal(b, k_max_auto_edram_dim)) {
        sc_h = static_cast<std::uint32_t>(b);
      }
    }
    if (scr_sc.right > scr_sc.left && scr_sc.bottom > scr_sc.top) {
      if (scr_sc.right <= k_max_auto_edram_dim) {
        sc_w = (sc_w == 0U) ? scr_sc.right : std::min(sc_w, scr_sc.right);
      }
      if (scr_sc.bottom <= k_max_auto_edram_dim) {
        sc_h = (sc_h == 0U) ? scr_sc.bottom : std::min(sc_h, scr_sc.bottom);
      }
    }

    std::uint32_t req_w = sc_w;
    std::uint32_t req_h = sc_h;
    if (sc_w == 0U || sc_h == 0U) {
      // Unclamped clear scissor (e.g. [0,0..8192,8192]): inspect bounded viewport + eDRAM tile fit
      // so off-screen clears (e.g. 1024x1024 decal/shadow targets) grow before clearing.
      const ViewportState vp = regs.GetViewport();
      const RbSurfaceInfo si = regs.rb_surface_info();
      const std::uint32_t pitch_px = si.surface_pitch();
      const bool vtx_wo = regs.pa_su_sc_mode_cntl().vtx_window_offset_enable();
      const double wx = vtx_wo ? static_cast<double>(win_off.window_x_offset()) : 0.0;
      const double wy = vtx_wo ? static_cast<double>(win_off.window_y_offset()) : 0.0;
      const std::uint8_t cmask = EffectivePassColorMaskLocked(regs);
      const bool is_64bpp = ((cmask & 1U) != 0U) &&
                            IsColorRenderTargetFormat64Bpp(regs.rb_color_info(0U).color_format());
      if (std::isfinite(vp.x_offset) && std::isfinite(vp.x_scale) && std::isfinite(vp.y_offset) &&
          std::isfinite(vp.y_scale) && std::abs(vp.x_scale) >= 32.0F &&
          std::abs(vp.y_scale) >= 32.0F) {
        const long vp_r = std::lround(static_cast<double>(vp.x_offset) + wx +
                                      static_cast<double>(std::abs(vp.x_scale)));
        const long vp_b = std::lround(static_cast<double>(vp.y_offset) + wy +
                                      static_cast<double>(std::abs(vp.y_scale)));
        if (vp_r >= 64L && std::cmp_less_equal(vp_r, k_max_auto_edram_dim) && vp_b >= 64L &&
            std::cmp_less_equal(vp_b, k_max_auto_edram_dim)) {
          const auto vpw = static_cast<std::uint32_t>(vp_r);
          const auto vph = static_cast<std::uint32_t>(vp_b);
          const std::uint32_t eff_pitch = (pitch_px != 0U) ? pitch_px : vpw;
          const std::uint32_t pitch_tiles =
              EdramSurfacePitchTiles(eff_pitch, si.msaa_samples(), is_64bpp);
          const std::uint32_t tile_h_px = (si.msaa_samples() == MsaaSamples::k1X) ? 16U : 8U;
          const std::uint32_t height_tiles = (vph + tile_h_px - 1U) / tile_h_px;
          const std::uint32_t eff_tiles = pitch_tiles * height_tiles;
          if (eff_tiles > 0U && eff_tiles <= edram_tile_count) {
            if (sc_w == 0U && vpw > edram_rt_width) {
              req_w = vpw;
            }
            if (sc_h == 0U && vph > edram_rt_height) {
              req_h = vph;
            }
          }
        }
      }
    }

    if (req_w > edram_rt_width || req_h > edram_rt_height) {
      ExpandEdramCanvasLocked(req_w, req_h);
    }
  }

  void MaybeGrowEdramCanvasForResolveLocked(const ResolveInfo& info) {
    std::uint32_t req_w = 0U;
    std::uint32_t req_h = 0U;
    if (info.window_scissor.right > info.window_scissor.left &&
        info.window_scissor.bottom > info.window_scissor.top) {
      const std::int64_t ox = info.window_scissor.window_offset_disable
                                  ? 0
                                  : static_cast<std::int64_t>(info.window_offset.window_x_offset());
      const std::int64_t oy = info.window_scissor.window_offset_disable
                                  ? 0
                                  : static_cast<std::int64_t>(info.window_offset.window_y_offset());
      const std::int64_t r = static_cast<std::int64_t>(info.window_scissor.right) + ox;
      const std::int64_t b = static_cast<std::int64_t>(info.window_scissor.bottom) + oy;
      if (r > 0 && std::cmp_less_equal(r, k_max_auto_edram_dim)) {
        req_w = static_cast<std::uint32_t>(r);
      }
      if (b > 0 && std::cmp_less_equal(b, k_max_auto_edram_dim)) {
        req_h = static_cast<std::uint32_t>(b);
      }
    }
    const std::uint32_t dst_h = info.copy_dest_pitch.copy_dest_height();
    if (dst_h > 0U && dst_h <= k_max_auto_edram_dim) {
      req_h = (req_h == 0U) ? dst_h : std::min(req_h, dst_h);
    }
    if (req_w > edram_rt_width || req_h > edram_rt_height) {
      ExpandEdramCanvasLocked(req_w, req_h);
    }
  }

  bool RenderPassConfigMatchesActive(
      const RegisterFile& regs,
      FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone) const noexcept {
    if (active_render_encoder == nil || active_pass_is_attachmentless_memexport) {
      return false;
    }
    const RbSurfaceInfo surf_info = regs.rb_surface_info();
    const MsaaSamples eff_msaa =
        (fast_clear_remap == FastClearRemapMode::kTo1x)
            ? MsaaSamples::k1X
            : ((fast_clear_remap == FastClearRemapMode::kTo2x) ? MsaaSamples::k2X
                                                               : surf_info.msaa_samples());
    const std::uint32_t raw_pitch =
        (surf_info.surface_pitch() != 0U) ? surf_info.surface_pitch() : edram_rt_width;
    const std::uint32_t eff_pitch =
        (fast_clear_remap != FastClearRemapMode::kNone) ? (raw_pitch * 2U) : raw_pitch;
    const std::uint32_t eff_edram_h = ComputeEffectiveEdramHeight(
        regs, edram_rt_width, edram_rt_height, eff_msaa, eff_pitch, fast_clear_remap);

    const std::uint8_t req_samples = EdramManager::MsaaSampleCount(eff_msaa);
    if (req_samples != active_edram_pass.sample_count) {
      return false;
    }
    if (eff_pitch != active_pass_pitch_px) {
      return false;
    }
    // Mid-pass sub-viewports (minimaps/HUD portraits inside an already-open render pass) must NOT
    // break the active pass or shrink its eDRAM surface height; only break on fast-clear height
    // changes or when a draw expands beyond `active_pass_edram_height`.
    if (fast_clear_remap != FastClearRemapMode::kNone) {
      if (active_pass_is_rov || eff_edram_h != active_pass_edram_height) {
        return false;
      }
    } else if (eff_edram_h > active_pass_edram_height) {
      return false;
    }
    const std::uint8_t mask = EffectivePassColorMaskLocked(regs);
    if ((mask == 0U) != (active_edram_pass.color_target_mask == 0U)) {
      return false;
    }
    if ((static_cast<std::uint32_t>(mask) &
         ~static_cast<std::uint32_t>(active_edram_pass.color_target_mask)) != 0U) {
      return false;
    }
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((mask & (1U << i)) != 0U) {
        const RbColorInfo ci = regs.rb_color_info(i);
        if (pending_color_clears.contains(ci.color_base()) ||
            pending_depth_clears.contains(ci.color_base()) ||
            ci.color_format() != active_edram_pass.color_formats[i] ||
            ci.color_base() != active_pass_color_bases[i]) {
          return false;
        }
      }
    }
    const RbDepthInfo di = regs.rb_depth_info();
    const bool depth_active = IsDepthStencilActive(regs);
    if (depth_active != active_pass_depth_active ||
        (depth_active && (pending_depth_clears.contains(di.depth_base()) ||
                          pending_color_clears.contains(di.depth_base()) ||
                          di.depth_base() != active_pass_depth_base ||
                          di.depth_format() != active_edram_pass.depth_format))) {
      return false;
    }
    if (config.enable_tier_b_rov && edram_rov_engine.IsInitialized()) {
      const EdramModeOverride mode_ov = GetFastEdramModeOverride();
      if (active_pass_is_rov) {
        return mode_ov != EdramModeOverride::kTierA;
      }
      if (mode_ov == EdramModeOverride::kTierB) {
        return false;
      }
      if (mode_ov == EdramModeOverride::kTierA) {
        return true;
      }
      if (AnalyzeDualSourceState(regs).mrt_conflict) {
        return false;
      }
    }
    return true;
  }

  // Opens a lightweight attachmentless Metal 4.1 render encoder for pure vertex-only memexport
  // draws (EdramMode::kNop or RB_COLOR_MASK == 0 && !IsDepthStencilActive) so they execute without
  // touching EdramManager, poisoning EdramTileTracker, or consuming pending eDRAM clears.
  bool EnsureAttachmentlessMemexportEncoderLocked() {
    if (!EnsureFrameActiveLocked()) {
      return false;
    }
    if (active_render_encoder != nil) {
      if (active_pass_is_attachmentless_memexport) {
        return true;
      }
      EndRenderEncoderLocked();
    }
    if (attachmentless_memexport_rp_desc == nil) {
      return false;
    }
    id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
    if (cmd_buf == nil) {
      return false;
    }
    attachmentless_memexport_rp_desc.renderTargetWidth = 16U;
    attachmentless_memexport_rp_desc.renderTargetHeight = 16U;
    attachmentless_memexport_rp_desc.defaultRasterSampleCount = 1U;
    attachmentless_memexport_rp_desc.visibilityResultBuffer = nil;
    active_render_encoder =
        [cmd_buf renderCommandEncoderWithDescriptor:attachmentless_memexport_rp_desc];
    if (active_render_encoder == nil) {
      return false;
    }
    active_render_encoder.label = @"Xello-VsMemExport";
    active_pass_is_rov = false;
    active_pass_is_attachmentless_memexport = true;
    active_pass_canvas_width = 16U;
    active_pass_canvas_height = 16U;
    barrier_tracker.BeginEncoder(EncoderDomain::kRender);
    std::array<BarrierRecord, 2U> read_barriers{};
    const std::size_t rb_count = barrier_tracker.PlanReadBarriers(
        ResourceDomain::kGuestRam, GpuStage::kVertex, /*aliased_read=*/true, read_barriers);
    for (std::size_t bi = 0U; bi < rb_count; ++bi) {
      EmitBarrierOnEncoder(active_render_encoder, read_barriers[bi]);
    }
    const std::size_t tex_count = barrier_tracker.PlanReadBarriers(
        ResourceDomain::kTextureCache, GpuStage::kVertex, /*aliased_read=*/false, read_barriers);
    for (std::size_t bi = 0U; bi < tex_count; ++bi) {
      EmitBarrierOnEncoder(active_render_encoder, read_barriers[bi]);
    }
    last_bound_pso = nil;
    last_bound_dss = nil;
    last_dss_key = ~0ULL;
    last_stencil_refs = ~0U;
    state_force_rebind = true;
    argument_tables_dirty = true;
    return true;
  }

  bool EnsureRenderEncoderLocked(const RegisterFile& regs, bool force_tier_a = false,
                                 FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone,
                                 const DrawCallInfo* draw_info = nullptr) {
    if (!EnsureFrameActiveLocked()) {
      return false;
    }

    if (active_render_encoder != nil) {
      if ((!force_tier_a || !active_pass_is_rov) &&
          RenderPassConfigMatchesActive(regs, fast_clear_remap)) {
        return true;
      }
      EndRenderEncoderLocked();
    }

    const RbSurfaceInfo surf_info = regs.rb_surface_info();
    const MsaaSamples msaa =
        (fast_clear_remap == FastClearRemapMode::kTo1x)
            ? MsaaSamples::k1X
            : ((fast_clear_remap == FastClearRemapMode::kTo2x) ? MsaaSamples::k2X
                                                               : surf_info.msaa_samples());
    const std::uint32_t raw_pitch =
        (surf_info.surface_pitch() != 0U) ? surf_info.surface_pitch() : edram_rt_width;
    const std::uint32_t pitch_px =
        (fast_clear_remap != FastClearRemapMode::kNone) ? (raw_pitch * 2U) : raw_pitch;
    const std::uint32_t eff_edram_h = ComputeEffectiveEdramHeight(
        regs, edram_rt_width, edram_rt_height, msaa, pitch_px, fast_clear_remap);
    const std::uint8_t color_mask = EffectivePassColorMaskLocked(regs);
    const RbDepthInfo di = regs.rb_depth_info();
    const RbDepthControl dc = regs.rb_depth_control();
    const bool depth_active = IsDepthStencilActive(regs);

    const bool pass_force_tier_a = force_tier_a || !config.enable_tier_b_rov ||
                                   (GetFastEdramModeOverride() == EdramModeOverride::kTierA);
    const bool rov_enabled_for_pass = !pass_force_tier_a && edram_rov_engine.IsInitialized();
    bool cross_role_clear_force_tier_b = false;

    const std::uint32_t eff_depth_base = di.depth_base();
    bool do_clear_depth = false;
    bool depth_already_in_rov = false;
    float clear_depth_val = 1.0F;
    std::uint8_t clear_stencil_val = 0U;
    if (depth_active) {
      if (const auto dit = pending_depth_clears.find(eff_depth_base);
          dit != pending_depth_clears.end()) {
        do_clear_depth = true;
        depth_already_in_rov = dit->second.already_in_rov;
        clear_depth_val = dit->second.depth;
        clear_stencil_val = dit->second.stencil;
        pending_depth_clears.erase(dit);
      } else {
        // Cross-role depth pass reusing an eDRAM base that has a deferred color clear pending:
        // flush the deferred color clear into raw eDRAM (when ROV is enabled) and execute this
        // aliased depth pass in Tier-B ROV so the cleared bytes are visible and the stale pending
        // color clear cannot fire later and overwrite this pass's depth/stencil results.
        bool active_color_owns_depth_base = false;
        for (std::uint32_t ci_idx = 0U; ci_idx < 4U; ++ci_idx) {
          if ((color_mask & (1U << ci_idx)) != 0U &&
              regs.rb_color_info(ci_idx).color_base() == eff_depth_base) {
            active_color_owns_depth_base = true;
            break;
          }
        }
        if (!active_color_owns_depth_base) {
          if (const auto cit = pending_color_clears.find(eff_depth_base);
              cit != pending_color_clears.end()) {
            const PendingColorClear pcc = cit->second;
            pending_color_clears.erase(cit);
            if (rov_enabled_for_pass) {
              if (!pcc.already_in_rov) {
                const std::uint32_t clr_pitch =
                    (pcc.pitch_pixels != 0U) ? pcc.pitch_pixels : pitch_px;
                EdramRovClearRequest creq{};
                creq.rect_width = std::max(1U, std::min(edram_rt_width, clr_pitch));
                creq.rect_height = std::max(
                    1U, std::min(edram_rt_height, std::max(eff_edram_h, pcc.height_pixels)));
                creq.msaa_samples = pcc.msaa_samples;
                creq.clear_color = true;
                creq.color_edram_base = eff_depth_base;
                creq.color_format = pcc.format;
                creq.color_pitch_tiles = EdramSurfacePitchTiles(
                    clr_pitch, pcc.msaa_samples, IsColorRenderTargetFormat64Bpp(pcc.format));
                creq.color_write_mask = 0xFU;
                creq.clear_color_value = pcc.rgba;
                (void)edram_rov_engine.EncodeRovClear(creq);
              }
              cross_role_clear_force_tier_b = true;
            } else {
              do_clear_depth = true;
              const bool reversed_z = (dc.z_func() == CompareFunction::kGreater ||
                                       dc.z_func() == CompareFunction::kGreaterEqual);
              clear_depth_val = reversed_z ? 0.0F : 1.0F;
              clear_stencil_val = 0U;
            }
          }
        }
      }
      if (!do_clear_depth && !cross_role_clear_force_tier_b) {
        if (!has_seen_guest_resolve && !frame_cleared_depth) {
          do_clear_depth = true;
          const RbDepthClearValue dcv = regs.rb_depth_clear_value();
          if (dcv.raw != 0U) {
            clear_depth_val = (di.depth_format() == DepthRenderTargetFormat::kD24FS8)
                                  ? Float20e4To32(dcv.depth_clear())
                                  : (static_cast<float>(dcv.depth_clear()) / 16777215.0F);
            clear_stencil_val = dcv.stencil_clear();
          } else {
            const bool reversed_z = (dc.z_func() == CompareFunction::kGreater ||
                                     dc.z_func() == CompareFunction::kGreaterEqual);
            clear_depth_val = reversed_z ? 0.0F : 1.0F;
            clear_stencil_val = 0U;
          }
        } else {
          const bool reversed_z = (dc.z_func() == CompareFunction::kGreater ||
                                   dc.z_func() == CompareFunction::kGreaterEqual);
          clear_depth_val = reversed_z ? 0.0F : 1.0F;
          clear_stencil_val = 0U;
        }
      }
    }

    // CRIT-06: Default Tier-A eDRAM backing textures to persistent MTLStorageModePrivate so
    // mid-frame pass breaks (texture uploads, constant ring flushes, depth resolves, Tier-A <->
    // Tier-B transitions) never destroy framebuffer or Z-buffer contents. Opt into zero-RAM
    // MTLStorageModeMemoryless only when readback capture is explicitly disabled AND this is a
    // fresh untextured single-pass clear with no persistent depth surface.
    const bool allow_transient_memoryless =
        !config.enable_readback_capture && config.edram_config.prefer_memoryless_transient &&
        !has_seen_guest_resolve && !frame_cleared_color && !frame_cleared_depth &&
        ((active_vs_texture_mask | active_ps_texture_mask) == 0U) && !depth_active &&
        (color_mask != 0U);

    const std::uint32_t pass_w = std::max(rt_width, std::min(edram_rt_width, pitch_px));
    const std::uint32_t pass_h = std::max(rt_height, std::min(edram_rt_height, eff_edram_h));
    active_pass_canvas_width = pass_w;
    active_pass_canvas_height = pass_h;

    EdramRenderPassRequest pass_req{};
    pass_req.width = pass_w;
    pass_req.height = pass_h;
    pass_req.msaa_samples = msaa;
    pass_req.transient_color = allow_transient_memoryless;
    pass_req.transient_depth = allow_transient_memoryless;
    pass_req.enable_depth_stencil = true;
    pass_req.clear_depth = do_clear_depth;
    pass_req.clear_depth_already_in_rov = depth_already_in_rov;
    pass_req.clear_stencil = do_clear_depth;
    pass_req.clear_depth_value = clear_depth_val;
    pass_req.clear_stencil_value = clear_stencil_val;
    pass_req.force_tier_a = pass_force_tier_a;
    pass_req.force_tier_b = cross_role_clear_force_tier_b;
    pass_req.pass_desc.has_dual_source_mrt_conflict = AnalyzeDualSourceState(regs).mrt_conflict;

    // When a draw unconditionally overwrites 100% of every pixel in an active eDRAM surface
    // (4x-MSAA remapped clear, 1x/2x-MSAA full-surface screen-space kRectangleList clear, or a
    // verified fullscreen opaque post-FX quad/triangle replacing stale conflicting tiles), release
    // prior stale tile ownership so subsequent passes never falsely escalate to Tier-B ROV.
    std::uint32_t vfetch_slot = 0U;
    std::uint32_t vfetch_stride_dw = 0U;
    std::uint32_t vfetch_offset_dw = 0U;
    if (active_vs_vfetch0_layout.valid) {
      vfetch_slot = active_vs_vfetch0_layout.fetch_slot;
      vfetch_stride_dw = active_vs_vfetch0_layout.stride_dwords;
      vfetch_offset_dw = active_vs_vfetch0_layout.offset_dwords;
    } else {
      for (std::uint32_t bi = 0U; bi < active_vs_rgb_vfetch_count; ++bi) {
        if (active_vs_rgb_vfetch_bindings[bi].fetch_slot == 0U &&
            active_vs_rgb_vfetch_bindings[bi].stride_dwords >= 2U) {
          vfetch_slot = 0U;
          vfetch_stride_dw = active_vs_rgb_vfetch_bindings[bi].stride_dwords;
          vfetch_offset_dw = active_vs_rgb_vfetch_bindings[bi].offset_dwords;
          break;
        }
      }
    }
    const FullSurfaceOverwriteKind overwrite_kind = DetectXenosFullSurfaceOverwrite(
        draw_info, regs, edram_rt_width, edram_rt_height, msaa, pitch_px, eff_edram_h,
        fast_clear_remap, active_ps_uses_kill, memory, vfetch_slot, vfetch_stride_dw,
        vfetch_offset_dw);
    const std::uint32_t tile_h_px = (msaa == MsaaSamples::k1X) ? 16U : 8U;
    const bool height_tile_aligned = ((eff_edram_h % tile_h_px) == 0U);
    const EdramTileTracker& tracker = edram_manager.tier_policy().tile_tracker();

    const std::uint32_t reg_clear_lo = regs.rb_clear_color();
    const std::uint32_t reg_clear_hi = regs.Read(Register::kRbColorClearHi);
    std::uint32_t pass_max_edram_h = eff_edram_h;
    active_pass_color_bases.fill(0U);
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const bool active = (color_mask & (1U << i)) != 0U;
      if (!active) {
        continue;
      }
      const RbColorInfo ci = regs.rb_color_info(i);
      bool should_clear = false;
      bool color_already_in_rov = false;
      std::array<float, 4U> clear_rgba =
          UnpackClearColorArray(ci.color_format(), reg_clear_lo, reg_clear_hi);
      if (const auto cit = pending_color_clears.find(ci.color_base());
          cit != pending_color_clears.end()) {
        should_clear = true;
        color_already_in_rov = cit->second.already_in_rov;
        clear_rgba = cit->second.rgba;
        pending_color_clears.erase(cit);
      } else if (const auto dit = pending_depth_clears.find(ci.color_base());
                 dit != pending_depth_clears.end()) {
        // Cross-role color draw (e.g. Xenos color-aliased stencil dither/pattern pass writing R
        // into byte 0 of a just-cleared D24S8/D24FS8 buffer): consume the deferred depth clear so
        // it cannot fire AFTER this draw and erase the written stencil bytes, flush the exact raw
        // depth/stencil clear word into raw eDRAM, and execute bit-exact in Tier-B ROV.
        const PendingDepthClear pdc = dit->second;
        pending_depth_clears.erase(dit);
        if (rov_enabled_for_pass) {
          if (!pdc.already_in_rov) {
            const std::uint32_t clr_pitch = (pdc.pitch_pixels != 0U) ? pdc.pitch_pixels : pitch_px;
            EdramRovClearRequest dreq{};
            dreq.rect_width = std::max(1U, std::min(edram_rt_width, clr_pitch));
            dreq.rect_height =
                std::max(1U, std::min(edram_rt_height, std::max(eff_edram_h, pdc.height_pixels)));
            dreq.msaa_samples = pdc.msaa_samples;
            dreq.clear_depth = true;
            dreq.clear_stencil = true;
            dreq.depth_edram_base = ci.color_base();
            dreq.depth_format = pdc.format;
            dreq.depth_pitch_tiles = EdramSurfacePitchTiles(clr_pitch, pdc.msaa_samples, false);
            dreq.use_raw_depth_word = true;
            dreq.raw_depth_word = pdc.raw_word;
            dreq.clear_depth_value = pdc.depth;
            dreq.clear_stencil_value = pdc.stencil;
            (void)edram_rov_engine.EncodeRovClear(dreq);
          }
          pass_req.force_tier_b = true;
        } else {
          should_clear = true;
          clear_rgba = {
              static_cast<float>(pdc.raw_word & 0xFFU) / 255.0F,
              static_cast<float>((pdc.raw_word >> 8U) & 0xFFU) / 255.0F,
              static_cast<float>((pdc.raw_word >> 16U) & 0xFFU) / 255.0F,
              static_cast<float>((pdc.raw_word >> 24U) & 0xFFU) / 255.0F,
          };
        }
      } else if (!has_seen_guest_resolve && !frame_cleared_color) {
        should_clear = true;
      }
      const RbBlendControl bc = regs.rb_blend_control(i);
      const EdramSurfaceDesc color_clear_desc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = true,
          .edram_base = ci.color_base(),
          .pitch_pixels = pitch_px,
          .height_pixels = eff_edram_h,
          .msaa_samples = msaa,
          .color_format = ci.color_format(),
      };
      const bool overwrite_allowed_for_color =
          (overwrite_kind == FullSurfaceOverwriteKind::kScreenSpaceClear &&
           (height_tile_aligned || SurfaceHasConflictingOrRovTiles(tracker, color_clear_desc))) ||
          (overwrite_kind == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx &&
           SurfaceHasConflictingOrRovTiles(tracker, color_clear_desc));
      const bool fc_overwrites_color = overwrite_allowed_for_color &&
                                       (regs.rb_color_mask().write_mask(i) == 0xFU) &&
                                       (bc.raw == 0U || !bc.IsBlendEnabled());
      if (fc_overwrites_color && !should_clear) {
        edram_manager.ClearSurface(color_clear_desc);
      }
      const std::uint32_t color_h =
          (should_clear || fc_overwrites_color || fast_clear_remap != FastClearRemapMode::kNone)
              ? eff_edram_h
              : std::max(eff_edram_h, edram_manager.LiveTierASurfaceHeight(ci.color_base(), false,
                                                                           pitch_px, msaa));
      pass_max_edram_h = std::max(pass_max_edram_h, color_h);
      active_pass_color_bases[i] = ci.color_base();
      pass_req.clear_color[i] = should_clear;
      pass_req.clear_color_already_in_rov[i] = color_already_in_rov;
      pass_req.clear_color_values[i] = clear_rgba;
      pass_req.pass_desc.color_targets[i] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = should_clear || fc_overwrites_color,
          .edram_base = ci.color_base(),
          .pitch_pixels = pitch_px,
          .height_pixels = color_h,
          .msaa_samples = msaa,
          .color_format = ci.color_format(),
      };
    }

    const EdramSurfaceDesc depth_clear_desc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = true,
        .edram_base = eff_depth_base,
        .pitch_pixels = pitch_px,
        .height_pixels = eff_edram_h,
        .msaa_samples = msaa,
        .depth_format = di.depth_format(),
    };
    // CRITICAL GUARD: NEVER discard live color tiles on Z-unit color-clear aliasing (depth-only
    // D3DDevice::Clear draws whose depth_base aliases live TileRole::kColor32/kColor64 tiles);
    // keep those on bit-exact Tier-B ROV so the Z-unit write clears the aliased color eDRAM.
    const bool depth_aliases_live_color =
        (color_mask == 0U) && SurfaceHasLiveColorTiles(tracker, depth_clear_desc);
    const bool overwrite_allowed_for_depth =
        (overwrite_kind == FullSurfaceOverwriteKind::kScreenSpaceClear) &&
        !depth_aliases_live_color &&
        (height_tile_aligned || SurfaceHasConflictingOrRovTiles(tracker, depth_clear_desc));
    const bool fc_overwrites_depth =
        overwrite_allowed_for_depth && depth_active && dc.z_enable() && dc.z_write_enable() &&
        (!dc.stencil_enable() || (dc.stencil_zpass() == StencilOp::kReplace &&
                                  regs.rb_stencil_ref_mask().stencil_write_mask() == 0xFFU));
    if (fc_overwrites_depth && !do_clear_depth) {
      edram_manager.ClearSurface(depth_clear_desc);
    }

    const std::uint32_t depth_h =
        (!depth_active || do_clear_depth || fc_overwrites_depth ||
         fast_clear_remap != FastClearRemapMode::kNone)
            ? eff_edram_h
            : std::max(eff_edram_h,
                       edram_manager.LiveTierASurfaceHeight(eff_depth_base, true, pitch_px, msaa));
    if (depth_active) {
      pass_max_edram_h = std::max(pass_max_edram_h, depth_h);
    }

    active_pass_depth_base = eff_depth_base;
    active_pass_depth_active = depth_active;
    active_pass_msaa = msaa;
    active_pass_pitch_px = pitch_px;
    active_pass_edram_height = pass_max_edram_h;
    pass_req.pass_desc.depth_target = EdramSurfaceDesc{
        .active = depth_active,
        .is_depth = true,
        .cleared_before_load = do_clear_depth || fc_overwrites_depth,
        .edram_base = eff_depth_base,
        .pitch_pixels = pitch_px,
        .height_pixels = depth_h,
        .msaa_samples = msaa,
        .depth_format = di.depth_format(),
    };

    // P0-3: Unified live Two-Tier dispatch via EdramManager (evaluates EdramTierPolicy, performs
    // Tier-A <-> Tier-B 10 MiB raw eDRAM materialization/unpack with explicit
    // MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias barriers, and configures
    // either the Tier-A TBDR or attachmentless Tier-B ROV MTL4RenderPassDescriptor).
    if (!edram_manager.PrepareRenderPass(pass_req, &active_edram_pass)) {
      return false;
    }
    SyncTierPolicyStatsLocked();

    id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
    MTL4RenderPassDescriptor* rp_desc = GetEdramRenderPassDescriptor(edram_manager);
    if (visibility_result_buffer != nil) {
      rp_desc.visibilityResultBuffer = visibility_result_buffer;
      rp_desc.visibilityResultType = MTLVisibilityResultTypeAccumulate;
    }
    active_render_encoder = [cmd_buf renderCommandEncoderWithDescriptor:rp_desc];
    if (active_render_encoder == nil) {
      return false;
    }

    active_pass_is_rov = (active_edram_pass.executed_tier == EdramTier::kTierB_BitExactROV);
    if (color_mask != 0U) {
      frame_cleared_color = true;
    }
    if (depth_active) {
      frame_cleared_depth = true;
    }
    encoder_vis_mode_active = false;
    SyncVisibilityResultModeLocked(regs);

    barrier_tracker.BeginEncoder(EncoderDomain::kRender);
    if (active_pass_is_rov) {
      active_render_encoder.label = @"Xello-TierB-ROV-TranslatedPass";
      (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                      ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                      /*aliased_read=*/true);
    } else {
      color_texture = GetEdramActiveColorTexture(edram_manager, 0U);
      (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                      ResourceDomain::kRenderTarget, GpuStage::kFragment,
                                      /*aliased_read=*/true);
    }

    // Emit any pending consumer barriers if prior compute/blit wrote to guest RAM or textures.
    std::array<BarrierRecord, 2U> ram_barriers{};
    const std::size_t ram_count = barrier_tracker.PlanReadBarriers(
        ResourceDomain::kGuestRam,
        GpuStage::kVertex | GpuStage::kFragment | GpuStage::kObject | GpuStage::kMesh,
        /*aliased_read=*/false, ram_barriers);
    for (std::size_t bi = 0U; bi < ram_count; ++bi) {
      EmitBarrierOnEncoder(active_render_encoder, ram_barriers[bi]);
    }

    std::array<BarrierRecord, 2U> tex_barriers{};
    const std::size_t tex_count = barrier_tracker.PlanReadBarriers(
        ResourceDomain::kTextureCache,
        GpuStage::kVertex | GpuStage::kFragment | GpuStage::kObject | GpuStage::kMesh,
        /*aliased_read=*/false, tex_barriers);
    for (std::size_t bi = 0U; bi < tex_count; ++bi) {
      EmitBarrierOnEncoder(active_render_encoder, tex_barriers[bi]);
    }

    // Bind reusable argument tables & identity color attachment map once per render pass.
    [active_render_encoder setArgumentTable:context.impl()->vertex_argument_table
                                   atStages:MTLRenderStageVertex];
    [active_render_encoder setArgumentTable:context.impl()->fragment_argument_table
                                   atStages:MTLRenderStageFragment];
    if (!active_pass_is_rov) {
      [active_render_encoder setColorAttachmentMap:color_attachment_map];
      if (depth_bounds_min > 0.0F || depth_bounds_max < 1.0F) {
        ApplyEdramDepthBounds(edram_manager, active_render_encoder, depth_bounds_min,
                              depth_bounds_max);
      }
    }

    last_bound_pso = nil;
    last_bound_dss = nil;
    last_dss_key = ~0ULL;
    last_stencil_refs = ~0U;
    last_depth_bias = TierADepthBiasParams{};
    state_force_rebind = true;
    argument_tables_dirty = false;
    depth_bounds_dirty = false;
    return true;
  }

  // Reopens a persistent Tier-A render pass with MTLLoadActionLoad so an on-chip Tile Shader color
  // resolve can execute even if active_render_encoder was previously closed (e.g. by a depth
  // resolve, mid-frame texture upload, or constant-ring flush).
  bool ReopenTierARenderEncoderForResolveLocked(const ResolveInfo& info) {
    if (active_render_encoder != nil) {
      return true;
    }
    if (!EnsureFrameActiveLocked()) {
      return false;
    }

    const std::uint32_t rt_idx = info.copy_control.copy_src_select() & 3U;
    const MsaaSamples msaa = info.surface_info.msaa_samples();
    const std::uint32_t pitch_px = (info.surface_info.surface_pitch() != 0U)
                                       ? info.surface_info.surface_pitch()
                                       : edram_rt_width;
    const EdramColorResolveRequest creq =
        EdramManager::BuildColorResolveRequest(info, edram_rt_width, edram_rt_height);
    const std::uint32_t eff_h =
        std::max(1U, std::min(edram_rt_height, creq.rect_y + creq.rect_height));
    const std::uint32_t pass_w = std::max(
        rt_width, std::min(edram_rt_width, std::max(pitch_px, creq.rect_x + creq.rect_width)));
    const std::uint32_t pass_h = std::max(rt_height, eff_h);
    active_pass_canvas_width = pass_w;
    active_pass_canvas_height = pass_h;

    EdramRenderPassRequest pass_req{};
    pass_req.width = pass_w;
    pass_req.height = pass_h;
    pass_req.msaa_samples = msaa;
    pass_req.transient_color = false;
    pass_req.transient_depth = false;
    pass_req.enable_depth_stencil = false;
    pass_req.clear_color.fill(false);
    pass_req.clear_depth = false;
    pass_req.clear_stencil = false;
    pass_req.force_tier_a = true;

    const std::uint32_t color_base = info.source_color_info.color_base();
    bool cleared_before_load = false;
    if (const auto cit = pending_color_clears.find(color_base); cit != pending_color_clears.end()) {
      // Consume queued resolve-clear (e.g. after Tier-B ROV resolve-clear de-escalated these tiles
      // back to Tier-A) so Tier-A loads the cleared color instead of stale pre-clear RT contents.
      pass_req.clear_color[rt_idx] = true;
      pass_req.clear_color_values[rt_idx] = cit->second.rgba;
      cleared_before_load = true;
      pending_color_clears.erase(cit);
    }

    active_pass_color_bases.fill(0U);
    active_pass_color_bases[rt_idx] = color_base;
    active_pass_depth_active = false;
    active_pass_msaa = msaa;
    active_pass_pitch_px = pitch_px;
    active_pass_edram_height = eff_h;
    pass_req.pass_desc.color_targets[rt_idx] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = cleared_before_load,
        .edram_base = color_base,
        .pitch_pixels = pitch_px,
        .height_pixels = eff_h,
        .msaa_samples = msaa,
        .color_format = info.source_color_info.color_format(),
    };
    pass_req.pass_desc.depth_target.active = false;

    if (!edram_manager.PrepareRenderPass(pass_req, &active_edram_pass)) {
      return false;
    }
    SyncTierPolicyStatsLocked();

    id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
    MTL4RenderPassDescriptor* rp_desc = GetEdramRenderPassDescriptor(edram_manager);
    rp_desc.visibilityResultBuffer = nil;
    active_render_encoder = [cmd_buf renderCommandEncoderWithDescriptor:rp_desc];
    if (active_render_encoder == nil) {
      return false;
    }

    active_pass_is_rov = false;
    // BUG-10: Only refresh primary RT0 `color_texture` when resolving RT0; resolving MRT1..3 must
    // never overwrite `color_texture` with nil!
    id<MTLTexture> resolved_rt = GetEdramActiveColorTexture(edram_manager, rt_idx);
    if (rt_idx == 0U && resolved_rt != nil) {
      color_texture = resolved_rt;
    }
    barrier_tracker.BeginEncoder(EncoderDomain::kRender);
    std::array<BarrierRecord, 2U> rt_barriers{};
    const std::size_t rt_count = barrier_tracker.PlanReadBarriers(
        ResourceDomain::kRenderTarget, GpuStage::kTile | GpuStage::kFragment,
        /*aliased_read=*/true, rt_barriers);
    for (std::size_t bi = 0U; bi < rt_count; ++bi) {
      EmitBarrierOnEncoder(active_render_encoder, rt_barriers[bi]);
    }
    [active_render_encoder setColorAttachmentMap:color_attachment_map];
    last_bound_pso = nil;
    last_bound_dss = nil;
    last_dss_key = ~0ULL;
    last_stencil_refs = ~0U;
    state_force_rebind = true;
    argument_tables_dirty = true;
    return true;
  }

  void ApplyDynamicRenderStateLocked(
      const RegisterFile& regs, std::uint32_t dirty_flags,
      FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone) {
    const bool half_px_en = GetConfiguredHalfPixelOffset();
    const bool vp_or_rast_dirty =
        state_force_rebind || (fast_clear_remap != cached_vp_fast_clear_remap) ||
        (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kViewport) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kScissor) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRasterizer))) != 0U;

    ComputedViewportState cvp{};
    if (vp_or_rast_dirty) {
      cvp = ComputeViewportAndClipTransform(
          regs, active_pass_canvas_width, active_pass_canvas_height, half_px_en, fast_clear_remap);
      last_mtl_viewport = cvp.mtl_viewport;
      cached_vp_fast_clear_remap = fast_clear_remap;
      [active_render_encoder setViewport:cvp.mtl_viewport];
    }

    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kScissor)) != 0U) {
      const MTLScissorRect mtl_sc =
          ComputeScissorRect(regs, active_pass_canvas_width, active_pass_canvas_height);
      [active_render_encoder setScissorRect:mtl_sc];
    }

    if (vp_or_rast_dirty) {
      const PaSuScModeCntl mode = regs.pa_su_sc_mode_cntl();
      const PaClClipCntl clip = regs.pa_cl_clip_cntl();
      [active_render_encoder setCullMode:MapCullMode(mode.cull_mode())];
      const bool eff_cw = cvp.invert_winding ? !mode.face_cw() : mode.face_cw();
      [active_render_encoder
          setFrontFacingWinding:eff_cw ? MTLWindingClockwise : MTLWindingCounterClockwise];
      [active_render_encoder setTriangleFillMode:(mode.polymode_front_ptype() == FillMode::kLine)
                                                     ? MTLTriangleFillModeLines
                                                     : MTLTriangleFillModeFill];
      [active_render_encoder
          setDepthClipMode:clip.depth_clip_enable() ? MTLDepthClipModeClip : MTLDepthClipModeClamp];
    }

    // P0-7: Tier-A hardware depth bias parity for PA_SU_POLY_OFFSET_{FRONT,BACK}_{SCALE,OFFSET}.
    if (!active_pass_is_rov &&
        (state_force_rebind ||
         (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kRasterizer) |
                         static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets) |
                         static_cast<std::uint32_t>(RegisterDirtyFlag::kGeneral))) != 0U)) {
      const TierADepthBiasParams bias = ComputeTierADepthBias(regs);
      if (state_force_rebind || bias != last_depth_bias) {
        ApplyEdramDepthBias(edram_manager, active_render_encoder, bias);
        last_depth_bias = bias;
      }
    }

    // D3D9-GAP-04: Full Tier-A single-sided + two-sided stencil state and reference values.
    if (!active_pass_is_rov &&
        (state_force_rebind ||
         (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kDepthStencil)) != 0U)) {
      const RbDepthControl dc = regs.rb_depth_control();
      const RbStencilRefMask front_rm = regs.rb_stencil_ref_mask();
      const RbStencilRefMask back_rm = regs.rb_stencil_ref_mask_bf();
      const std::uint64_t dss_key = BuildDepthStencilKey(dc, front_rm, back_rm);
      id<MTLDepthStencilState> dss = GetOrCreateDepthStencilStateLocked(dc, front_rm, back_rm);
      if (dss != nil && (dss != last_bound_dss || dss_key != last_dss_key)) {
        [active_render_encoder setDepthStencilState:dss];
        last_bound_dss = dss;
        last_dss_key = dss_key;
      }
      const std::uint32_t front_ref = front_rm.stencil_ref();
      const std::uint32_t back_ref = dc.backface_enable() ? back_rm.stencil_ref() : front_ref;
      const std::uint32_t packed_refs = front_ref | (back_ref << 8U);
      if (state_force_rebind || packed_refs != last_stencil_refs) {
        [active_render_encoder setStencilFrontReferenceValue:front_ref backReferenceValue:back_ref];
        last_stencil_refs = packed_refs;
      }
    }

    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend)) != 0U) {
      const BlendColor bc = regs.GetBlendColor();
      [active_render_encoder setBlendColorRed:bc.red green:bc.green blue:bc.blue alpha:bc.alpha];
    }

    if (!active_pass_is_rov && depth_bounds_dirty) {
      ApplyEdramDepthBounds(edram_manager, active_render_encoder, depth_bounds_min,
                            depth_bounds_max);
      depth_bounds_dirty = false;
    }
  }

  bool UploadDirtyConstantsLocked(const RegisterFile& regs, std::uint32_t dirty_flags,
                                  std::int32_t base_vertex,
                                  FastClearRemapMode fast_clear_remap = FastClearRemapMode::kNone) {
    id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
    id<MTL4ArgumentTable> fs_tbl = context.impl()->fragment_argument_table;

    const bool half_px_en = GetConfiguredHalfPixelOffset();
    const bool sys_dirty =
        state_force_rebind || cached_sys_gpu_addr == 0U || base_vertex != cached_base_vertex ||
        half_px_en != cached_half_pixel_offset || fast_clear_remap != cached_fast_clear_remap ||
        (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kViewport) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kScissor) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRasterizer) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kShaderConfig) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kBoolConstants) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kLoopConstants) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kFetchConstants) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets))) != 0U;

    if (sys_dirty) {
      PopulateSystemConstants(regs, base_vertex, active_pass_canvas_width,
                              active_pass_canvas_height, half_px_en, &cached_sys_layout,
                              fast_clear_remap);
      const ConstantRingSlice slice =
          context.AllocateConstants(sizeof(ucode::XelloSystemConstantsLayout), 256U);
      if (!slice.valid()) {
        return false;
      }
      std::memcpy(slice.cpu_ptr, &cached_sys_layout, sizeof(ucode::XelloSystemConstantsLayout));
      cached_sys_gpu_addr = slice.gpu_address;
      cached_base_vertex = base_vertex;
      cached_half_pixel_offset = half_px_en;
      cached_fast_clear_remap = fast_clear_remap;
      [vs_tbl setAddress:cached_sys_gpu_addr atIndex:ucode::system_constants_buffer_index];
      [fs_tbl setAddress:cached_sys_gpu_addr atIndex:ucode::system_constants_buffer_index];
    }

    const bool alu_dirty =
        state_force_rebind || cached_vs_const_gpu_addr == 0U || cached_ps_const_gpu_addr == 0U ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kAluConstants)) != 0U;
    if (alu_dirty) {
      const auto vs_raw = regs.VsConstantsRaw();
      const std::size_t vs_bytes = vs_raw.size_bytes();
      const ConstantRingSlice vs_slice = context.AllocateConstants(vs_bytes, 256U);
      if (!vs_slice.valid()) {
        return false;
      }
      std::memcpy(vs_slice.cpu_ptr, vs_raw.data(), vs_bytes);
      cached_vs_const_gpu_addr = vs_slice.gpu_address;
      [vs_tbl setAddress:cached_vs_const_gpu_addr atIndex:ucode::float_constants_buffer_index];

      const auto ps_raw = regs.PsConstantsRaw();
      const std::size_t ps_bytes = ps_raw.size_bytes();
      const ConstantRingSlice ps_slice = context.AllocateConstants(ps_bytes, 256U);
      if (!ps_slice.valid()) {
        return false;
      }
      std::memcpy(ps_slice.cpu_ptr, ps_raw.data(), ps_bytes);
      cached_ps_const_gpu_addr = ps_slice.gpu_address;
      [fs_tbl setAddress:cached_ps_const_gpu_addr atIndex:ucode::float_constants_buffer_index];
    }

    const bool memexport_active =
        active_vs_memexport_info.active || active_ps_memexport_info.active;
    const bool fetch_dirty =
        state_force_rebind || cached_fetch_gpu_addr == 0U ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kFetchConstants)) != 0U ||
        (memexport_active &&
         (alu_dirty ||
          (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kAluConstants)) != 0U));
    if (fetch_dirty) {
      PackFetchConstants(regs, &cached_fetch_layout);
      if (memexport_active) {
        PopulateMemExportStreamsLocked(regs, &cached_fetch_layout);
      } else {
        cached_fetch_layout.memexport_streams = {};
      }
      const ConstantRingSlice fetch_slice =
          context.AllocateConstants(sizeof(ucode::XelloFetchConstantsLayout), 256U);
      if (!fetch_slice.valid()) {
        return false;
      }
      std::memcpy(fetch_slice.cpu_ptr, &cached_fetch_layout,
                  sizeof(ucode::XelloFetchConstantsLayout));
      cached_fetch_gpu_addr = fetch_slice.gpu_address;
      [vs_tbl setAddress:cached_fetch_gpu_addr atIndex:ucode::fetch_constants_buffer_index];
      [fs_tbl setAddress:cached_fetch_gpu_addr atIndex:ucode::fetch_constants_buffer_index];
    }

    if (active_pass_is_rov) {
      if (!UploadRovOmParamsLocked(regs)) {
        return false;
      }
    }

    return true;
  }

  // Sprint #13 P0-GPU-01: Flush the active frame slot and cleanly restore render encoder, textures,
  // PSO (re-validating rov_edram_mode / rasterization_enabled / depth_only_pass against the new
  // pass), constant banks, dynamic state, and visibility mode after constant ring exhaustion.
  bool FlushAndRestoreOnDrawStateLocked(RegisterFile& regs, const DrawCallInfo& info,
                                        bool pure_vs_memexport, bool raster_enabled,
                                        EdramMode edram_mode) {
    constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
    (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    if (!EnsureFrameActiveLocked()) {
      return false;
    }
    if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
      BindTexturesBeforeRenderPassLocked(regs);
    }
    const bool retry_encoder_ready =
        pure_vs_memexport ? EnsureAttachmentlessMemexportEncoderLocked()
                          : EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false,
                                                      FastClearRemapMode::kNone, &info);
    if (!retry_encoder_ready) {
      return false;
    }
    (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                    ResourceDomain::kGuestRam,
                                    GpuStage::kVertex | GpuStage::kFragment);
    if (argument_tables_dirty) {
      [active_render_encoder setArgumentTable:context.impl()->vertex_argument_table
                                     atStages:MTLRenderStageVertex];
      [active_render_encoder setArgumentTable:context.impl()->fragment_argument_table
                                     atStages:MTLRenderStageFragment];
      argument_tables_dirty = false;
    }

    const bool want_rov = raster_enabled && active_pass_is_rov;
    const bool depth_only = (edram_mode == EdramMode::kDepthOnly);
    if (last_pipeline_handle == 0U || last_pipeline_key.rov_edram_mode != want_rov ||
        last_pipeline_key.rasterization_enabled != raster_enabled ||
        last_pipeline_key.depth_only_pass != depth_only) {
      const RenderPipelineKey retry_key =
          BuildRenderPipelineKeyLocked(regs, raster_enabled, want_rov);
      const RenderPipelineLookupResult pso_res =
          pipeline_cache.GetOrCreateRenderPipeline(retry_key);
      if (!pso_res.ok) {
        return false;
      }
      last_pipeline_handle = pso_res.pipeline_handle;
      last_pipeline_key = retry_key;
      last_seen_spec_gen = pipeline_cache.SpecializationGeneration();
      pipeline_dirty = false;
    }

    regs.MarkAllDirty();
    const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
    if (active_vs_rgb_vfetch_count != 0U) {
      BindRgbVFetchTextureBuffersLocked(regs, &info);
    }
    if (!UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex)) {
      return false;
    }
    id<MTLRenderPipelineState> pso =
        LookupPipelineStateObject(pipeline_cache, last_pipeline_handle);
    if (pso == nil) {
      return false;
    }
    [active_render_encoder setRenderPipelineState:pso];
    last_bound_pso = pso;
    ApplyDynamicRenderStateLocked(regs, retry_dirty);
    state_force_rebind = false;
    SyncVisibilityResultModeLocked(regs);
    return true;
  }

  // Sprint #13 P0-GPU-01: Dirty-page-tracked byte-swapped DMA index buffer cache lookup/upload.
  // Returns a resident GPU address valid for the active command buffer, or 0 if uncacheable
  // (caller falls back to constant-ring staging with flush-and-retry).
  [[nodiscard]] std::uint64_t ResolveCachedDmaIndexBufferLocked(const DrawCallInfo& info,
                                                                bool is_u32,
                                                                bool promote_u16_strip_to_u32,
                                                                std::size_t out_bytes) {
    if (info.index_source != IndexSource::kDma || info.index_count == 0U || out_bytes == 0U ||
        memory == nullptr || !memory->IsInitialized() || context.impl() == nullptr ||
        context.impl()->device == nil) {
      return 0U;
    }
    const std::size_t aligned_out_bytes =
        xello::base::AlignUp(out_bytes, static_cast<std::size_t>(16U));
    if (aligned_out_bytes > k_dma_index_cache_max_bytes) {
      return 0U;
    }

    const std::uint32_t masked_phys =
        info.index_buffer_phys_addr & xello::memory::physical_address_mask;
    const std::size_t guest_elem_bytes = is_u32 ? 4U : 2U;
    const std::uint64_t guest_bytes_64 =
        static_cast<std::uint64_t>(info.index_count) * guest_elem_bytes;
    if (guest_bytes_64 == 0U ||
        static_cast<std::uint64_t>(masked_phys) >= xello::memory::physical_ram_size) {
      return 0U;
    }
    const std::uint32_t guest_bytes = static_cast<std::uint32_t>(
        std::min<std::uint64_t>(guest_bytes_64, xello::memory::physical_ram_size - masked_phys));

    // Pitfall #28: 16-bit k8in32/k16in32 swaps halfwords across 32-bit word boundaries, so dirty
    // tracking & CRC32 hashing cover the enclosing 4-byte-aligned physical byte span.
    const std::uint32_t hash_start = masked_phys & ~3U;
    const std::uint64_t hash_end_64 = std::min<std::uint64_t>(
        xello::base::AlignUp(static_cast<std::uint64_t>(masked_phys) + guest_bytes, 4ULL),
        xello::memory::physical_ram_size);
    if (hash_end_64 <= hash_start) {
      return 0U;
    }
    const auto hash_len = static_cast<std::uint32_t>(hash_end_64 - hash_start);
    const std::uint32_t first_page = hash_start >> xello::memory::DirtyTracker::page_shift;
    const std::uint32_t last_page =
        (hash_start + hash_len - 1U) >> xello::memory::DirtyTracker::page_shift;

    if (index_page_epochs.size() != xello::memory::DirtyTracker::page_count) {
      index_page_epochs.assign(xello::memory::DirtyTracker::page_count, 0U);
    }

    // Consume DirtyConsumer::kIndexBufferCache bits BEFORE reading/hashing guest RAM (acq_rel).
    (void)memory->dirty_tracker().ConsumeDirtyPagesInRange(
        hash_start, hash_len, [&](std::uint32_t page) noexcept { ++index_page_epochs[page]; },
        xello::memory::DirtyConsumer::kIndexBufferCache);

    std::uint64_t epoch_sum = 0U;
    for (std::uint32_t p = first_page; p <= last_page; ++p) {
      epoch_sum += static_cast<std::uint64_t>(index_page_epochs[p]);
    }

    const DmaIndexCacheKey key{
        .phys_addr = masked_phys,
        .byte_size = guest_bytes,
        .index_type = static_cast<std::uint8_t>(info.index_format),
        .endian = static_cast<std::uint8_t>(info.index_endian),
        .promote_strip = static_cast<std::uint8_t>(promote_u16_strip_to_u32 ? 1U : 0U),
        .reserved = 0U,
    };

    const auto fill_swapped_indices = [&](void* dst_ptr) noexcept {
      const std::uint8_t* guest_ram_base = memory->physical_ram_backing_rw();
      if (promote_u16_strip_to_u32) {
        auto* dst = static_cast<std::uint32_t*>(dst_ptr);
        for (std::uint32_t i = 0U; i < info.index_count; ++i) {
          dst[i] = static_cast<std::uint32_t>(FetchGuestIndex16(
              guest_ram_base, xello::memory::physical_ram_size, masked_phys, i, info.index_endian));
        }
      } else if (is_u32) {
        auto* dst = static_cast<std::uint32_t*>(dst_ptr);
        for (std::uint32_t i = 0U; i < info.index_count; ++i) {
          dst[i] = FetchGuestIndex32(guest_ram_base, xello::memory::physical_ram_size, masked_phys,
                                     i, info.index_endian);
        }
      } else {
        auto* dst = static_cast<std::uint16_t*>(dst_ptr);
        for (std::uint32_t i = 0U; i < info.index_count; ++i) {
          dst[i] = FetchGuestIndex16(guest_ram_base, xello::memory::physical_ram_size, masked_phys,
                                     i, info.index_endian);
        }
      }
    };

    const std::uint64_t cur_fence = context.NextCommitFenceValue();
    const auto it = dma_index_cache.find(key);
    if (it != dma_index_cache.end()) {
      DmaIndexCacheEntry& entry = it->second;
      if (entry.validated_epoch_sum == epoch_sum) {
        entry.last_used_fence = cur_fence;
        entry.lru_seq = ++index_cache_lru_seq;
        index_cache_hits.fetch_add(1U, std::memory_order_relaxed);
        return entry.gpu_address;
      }

      const std::uint32_t new_crc = xello::memory::DirtyTracker::HashBytes(
          memory->physical_ram_backing_rw() + hash_start, hash_len);
      entry.validated_epoch_sum = epoch_sum;
      if (new_crc == entry.content_crc32) {
        // False sharing on a 4 KiB physical page: exact index bytes unchanged.
        entry.last_used_fence = cur_fence;
        entry.lru_seq = ++index_cache_lru_seq;
        index_cache_hits.fetch_add(1U, std::memory_order_relaxed);
        return entry.gpu_address;
      }

      // Actual index data mutation: avoid overwriting a buffer still referenced by in-flight GPU.
      const std::uint64_t completed_fence = context.CompletedFenceValue();
      if (entry.buffer == nil || entry.alloc_bytes < aligned_out_bytes ||
          entry.last_used_fence > completed_fence) {
        if (entry.buffer != nil) {
          context.impl()->RetireAllocation(entry.buffer, entry.last_used_fence);
          dma_index_cache_bytes = (dma_index_cache_bytes >= entry.alloc_bytes)
                                      ? (dma_index_cache_bytes - entry.alloc_bytes)
                                      : 0U;
          entry.buffer = nil;
          entry.gpu_address = 0U;
          entry.alloc_bytes = 0U;
        }
        @autoreleasepool {
          const MTLResourceOptions opts =
              MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
          id<MTLBuffer> new_buf = [context.impl()->device newBufferWithLength:aligned_out_bytes
                                                                      options:opts];
          if (new_buf == nil) {
            dma_index_cache.erase(it);
            return 0U;
          }
          new_buf.label = @"Xello-DmaIndexCacheBuffer";
          (void)context.impl()->AddResidentAllocation(new_buf);
          entry.buffer = new_buf;
          entry.gpu_address = static_cast<std::uint64_t>(new_buf.gpuAddress);
          entry.alloc_bytes = aligned_out_bytes;
          dma_index_cache_bytes += aligned_out_bytes;
        }
      }
      fill_swapped_indices([entry.buffer contents]);
      entry.content_crc32 = new_crc;
      entry.last_used_fence = cur_fence;
      entry.lru_seq = ++index_cache_lru_seq;
      index_cache_misses.fetch_add(1U, std::memory_order_relaxed);
      return entry.gpu_address;
    }

    // Cache miss: enforce 64 MiB / 2048-entry LRU cap before allocating.
    const std::uint64_t completed_fence = context.CompletedFenceValue();
    while (!dma_index_cache.empty() &&
           (dma_index_cache_bytes + aligned_out_bytes > k_dma_index_cache_max_bytes ||
            dma_index_cache.size() >= k_dma_index_cache_max_entries)) {
      auto victim = dma_index_cache.end();
      auto fallback_victim = dma_index_cache.end();
      for (auto cit = dma_index_cache.begin(); cit != dma_index_cache.end(); ++cit) {
        if (fallback_victim == dma_index_cache.end() ||
            cit->second.lru_seq < fallback_victim->second.lru_seq) {
          fallback_victim = cit;
        }
        if (cit->second.last_used_fence <= completed_fence) {
          if (victim == dma_index_cache.end() || cit->second.lru_seq < victim->second.lru_seq) {
            victim = cit;
          }
        }
      }
      if (victim == dma_index_cache.end()) {
        victim = fallback_victim;
      }
      if (victim->second.buffer != nil) {
        context.impl()->RetireAllocation(victim->second.buffer, victim->second.last_used_fence);
      }
      dma_index_cache_bytes = (dma_index_cache_bytes >= victim->second.alloc_bytes)
                                  ? (dma_index_cache_bytes - victim->second.alloc_bytes)
                                  : 0U;
      dma_index_cache.erase(victim);
    }

    id<MTLBuffer> buf = nil;
    @autoreleasepool {
      const MTLResourceOptions opts =
          MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
      buf = [context.impl()->device newBufferWithLength:aligned_out_bytes options:opts];
      if (buf == nil) {
        return 0U;
      }
      buf.label = @"Xello-DmaIndexCacheBuffer";
      (void)context.impl()->AddResidentAllocation(buf);
    }

    const std::uint32_t crc = xello::memory::DirtyTracker::HashBytes(
        memory->physical_ram_backing_rw() + hash_start, hash_len);
    fill_swapped_indices([buf contents]);

    DmaIndexCacheEntry entry{};
    entry.buffer = buf;
    entry.gpu_address = static_cast<std::uint64_t>(buf.gpuAddress);
    entry.alloc_bytes = aligned_out_bytes;
    entry.first_page = first_page;
    entry.last_page = last_page;
    entry.hash_start = hash_start;
    entry.hash_len = hash_len;
    entry.validated_epoch_sum = epoch_sum;
    entry.content_crc32 = crc;
    entry.last_used_fence = cur_fence;
    entry.lru_seq = ++index_cache_lru_seq;

    const std::uint64_t gpu_addr = entry.gpu_address;
    dma_index_cache.emplace(key, std::move(entry));
    dma_index_cache_bytes += aligned_out_bytes;
    index_cache_misses.fetch_add(1U, std::memory_order_relaxed);
    return gpu_addr;
  }

  void ClearDmaIndexCacheLocked() {
    if (context.impl() != nullptr) {
      for (auto& [k, entry] : dma_index_cache) {
        if (entry.buffer != nil) {
          context.impl()->RetireAllocation(entry.buffer, entry.last_used_fence);
          entry.buffer = nil;
        }
      }
    }
    dma_index_cache.clear();
    dma_index_cache_bytes = 0U;
    index_cache_lru_seq = 0U;
    index_page_epochs.clear();
  }

  // Helper shared by OnDraw and TryDispatchMeshOrTessDrawLocked so vertex and mesh draws build
  // identical RenderPipelineKey state (alpha-to-coverage, param_gen, verbatim RB_COLOR_MASK).
  [[nodiscard]] RenderPipelineKey BuildRenderPipelineKeyLocked(
      const RegisterFile& regs, bool raster_enabled, bool rov_mode,
      bool ps_point_sprite_coord_input = false) const noexcept {
    RenderPipelineKey key{};
    const bool depth_only = (regs.rb_mode_control().edram_mode() == EdramMode::kDepthOnly);
    const DualSourceBlendAnalysis ds = AnalyzeDualSourceState(regs);
    key.vs_hash = active_vs_hash;
    key.ps_hash = raster_enabled ? active_ps_hash : 0U;
    key.dual_source_rt0 = raster_enabled && !rov_mode && !depth_only && ds.dual_source_rt0;
    key.color_target_mask =
        (raster_enabled && !depth_only)
            ? (key.dual_source_rt0 ? static_cast<std::uint8_t>(0x1U) : active_ps_color_mask)
            : static_cast<std::uint8_t>(0U);
    key.sample_count = active_pass_is_attachmentless_memexport ? static_cast<std::uint8_t>(1U)
                                                               : active_edram_pass.sample_count;
    key.rasterization_enabled = raster_enabled;
    key.rov_edram_mode = raster_enabled && rov_mode;
    key.depth_only_pass = raster_enabled && depth_only;

    const RbColorControl cc = regs.rb_color_control();
    key.alpha_test_enable = raster_enabled && cc.alpha_test_enable();
    key.alpha_to_coverage = raster_enabled && !rov_mode && !depth_only && cc.alpha_to_mask_enable();
    const SqProgramCntl prog = regs.sq_program_cntl();
    key.param_gen_enable = raster_enabled && prog.param_gen();
    key.param_gen_pos = key.param_gen_enable
                            ? static_cast<std::uint8_t>(regs.sq_context_misc().param_gen_pos())
                            : static_cast<std::uint8_t>(0U);
    key.ps_point_sprite_coord_input = raster_enabled && ps_point_sprite_coord_input;
    const PaClClipCntl clip = regs.pa_cl_clip_cntl();
    key.emit_user_clip_planes = raster_enabled && !clip.clip_disable() && (clip.ucp_ena() != 0U);
    const ucode::InterpolatorQualifierMasks interp_q =
        ucode::ComputeInterpolatorQualifierMasks(regs);
    key.interpolator_flat_mask = raster_enabled ? interp_q.flat_mask : 0U;
    key.interpolator_centroid_mask = raster_enabled ? interp_q.centroid_mask : 0U;

    const RbColorMask cmask = regs.rb_color_mask();
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const RbColorInfo ci = regs.rb_color_info(i);
      const RbBlendControl bc = regs.rb_blend_control(i);
      const std::uint8_t wm = cmask.write_mask(i);
      // Xenos reset default for RB_BLENDCONTROL is blend-disabled (src=One, dst=Zero, op=Add).
      const bool has_explicit_blend = (bc.raw != 0U);
      const bool rt_active = ((key.color_target_mask & (1U << i)) != 0U);
      key.attachments[i] = ColorAttachmentBlendKey{
          .format = ci.color_format(),
          .edram_blend_mode = rt_active ? MapXenosColorFormatToEdramBlendMode(ci.color_format())
                                        : ucode::EdramBlendMode::kNone,
          .blend_enabled = has_explicit_blend ? bc.IsBlendEnabled() : false,
          .src_rgb = has_explicit_blend ? bc.color_src_blend() : BlendFactor::kOne,
          .dst_rgb = has_explicit_blend ? bc.color_dest_blend() : BlendFactor::kZero,
          .rgb_op = has_explicit_blend ? bc.color_comb_fcn() : BlendOp::kAdd,
          .src_alpha = has_explicit_blend ? bc.alpha_src_blend() : BlendFactor::kOne,
          .dst_alpha = has_explicit_blend ? bc.alpha_dest_blend() : BlendFactor::kZero,
          .alpha_op = has_explicit_blend ? bc.alpha_comb_fcn() : BlendOp::kAdd,
          // D3D9-GAP-05: Pass cmask.write_mask(i) verbatim (allowing MTLColorWriteMaskNone!).
          .write_mask = wm,
      };
    }
    return key;
  }

  bool EnsureReadbackBufferForSlotLocked(std::uint32_t slot, std::uint32_t width,
                                         std::uint32_t height, std::size_t* out_bpr) {
    if (slot >= Metal4Context::max_frames_in_flight || context.impl()->device == nil) {
      return false;
    }
    const std::size_t bpr =
        xello::base::AlignUp(static_cast<std::size_t>(width) * 4U, k_readback_row_alignment);
    const std::size_t needed = bpr * static_cast<std::size_t>(height);
    if (readback_buffers[slot] == nil || readback_buffers[slot].length < needed) {
      @autoreleasepool {
        if (readback_buffers[slot] != nil) {
          context.impl()->RetireAllocation(readback_buffers[slot]);
          readback_buffers[slot] = nil;
        }
        const MTLResourceOptions rb_opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        id<MTLBuffer> buf = [context.impl()->device newBufferWithLength:needed options:rb_opts];
        if (buf == nil) {
          return false;
        }
        buf.label = [NSString stringWithFormat:@"Xello-Readback-%u", slot];
        context.impl()->AddResidentAllocation(buf);
        readback_buffers[slot] = buf;
      }
    }
    readback_slot_bytes_per_row[slot] = bpr;
    readback_bytes_per_row = bpr;
    if (out_bpr != nullptr) {
      *out_bpr = bpr;
    }
    return true;
  }

  id<MTLTexture> EnsurePrivate2DTextureLocked(__strong id<MTLTexture>& cache_slot,
                                              std::uint32_t width, std::uint32_t height,
                                              MTLPixelFormat format, MTLTextureUsage usage,
                                              NSString* label) {
    if (cache_slot != nil && cache_slot.width == width && cache_slot.height == height &&
        cache_slot.pixelFormat == format && (cache_slot.usage & usage) == usage) {
      return cache_slot;
    }
    if (context.impl()->device == nil) {
      return nil;
    }
    @autoreleasepool {
      if (cache_slot != nil) {
        context.impl()->RetireAllocation(cache_slot);
        cache_slot = nil;
      }
      MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                      width:width
                                                                                     height:height
                                                                                  mipmapped:NO];
      desc.storageMode = MTLStorageModePrivate;
      if ((usage & MTLTextureUsageShaderWrite) == 0U) {
        desc.compressionType = MTLTextureCompressionTypeLossless;
      }
      desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      desc.usage = usage;
      id<MTLTexture> tex = [context.impl()->device newTextureWithDescriptor:desc];
      if (tex == nil) {
        return nil;
      }
      tex.label = label;
      context.impl()->AddResidentAllocation(tex);
      cache_slot = tex;
      return tex;
    }
  }

  id<MTLTexture> ResolveMsaaTo1xLocked(id<MTLTexture> src_msaa, id<MTL4CommandBuffer> cmd_buf) {
    if (src_msaa == nil || src_msaa.sampleCount <= 1U) {
      return src_msaa;
    }
    id<MTLTexture> dst_1x = EnsurePrivate2DTextureLocked(
        msaa_resolve_tex, static_cast<std::uint32_t>(src_msaa.width),
        static_cast<std::uint32_t>(src_msaa.height), src_msaa.pixelFormat,
        MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"Xello-Present-MsaaResolve1x");
    if (dst_1x == nil) {
      return nil;
    }
    @autoreleasepool {
      if (msaa_resolve_pass_desc == nil) {
        msaa_resolve_pass_desc = [[MTL4RenderPassDescriptor alloc] init];
      }
      MTL4RenderPassDescriptor* rpd = msaa_resolve_pass_desc;
      rpd.colorAttachments[0].texture = src_msaa;
      rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
      rpd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
      rpd.colorAttachments[0].resolveTexture = dst_1x;
      id<MTL4RenderCommandEncoder> enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
      rpd.colorAttachments[0].texture = nil;
      rpd.colorAttachments[0].resolveTexture = nil;
      if (enc == nil) {
        return nil;
      }
      enc.label = @"Xello-Present-MsaaResolve";
      barrier_tracker.BeginEncoder(EncoderDomain::kRender);
      (void)EmitReadBarriersOnEncoder(enc, &barrier_tracker, ResourceDomain::kRenderTarget,
                                      GpuStage::kFragment, /*aliased_read=*/false);
      barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
      [enc endEncoding];
      barrier_tracker.EndEncoder();
    }
    return dst_1x;
  }

  bool HasGuestNonZeroFrontbufferDataLocked(std::uint32_t phys_addr, std::uint32_t width,
                                            std::uint32_t height) const noexcept {
    if (memory == nullptr || !memory->IsInitialized() || phys_addr < 0x1000U ||
        phys_addr >= xello::memory::physical_ram_size) {
      return false;
    }
    const std::uint64_t avail = xello::memory::physical_ram_size - phys_addr;
    const std::uint64_t surface_bytes =
        std::min<std::uint64_t>(static_cast<std::uint64_t>(width) * height * 4ULL, avail);
    if (surface_bytes < 4ULL) {
      return false;
    }
    const auto* base = memory->TranslatePhysical(phys_addr);
    // Sample up to 64 evenly-spaced dwords across the surface (O(1), catches single-pixel & corner
    // writes without scanning 4 MiB on CPU).
    constexpr std::uint64_t k_probes = 64ULL;
    const std::uint64_t total_dwords = surface_bytes / 4ULL;
    const std::uint64_t step = std::max<std::uint64_t>(1ULL, total_dwords / k_probes);
    for (std::uint64_t i = 0ULL; i < total_dwords; i += step) {
      std::uint32_t w = 0U;
      std::memcpy(&w, base + (i * 4ULL), sizeof(w));
      if (w != 0U) {
        return true;
      }
    }
    return false;
  }

  // D3D9-GAP-01: Resolves the guest frontbuffer surface (from SwapSurfaceInfo fetch constant,
  // last OnResolve guest surface record, or direct guest RAM surface) via TextureCache into an
  // MTLTexture, falling back cleanly to active Tier-A RT0 when no guest surface exists.
  ResolvedFrontbufferTexture ResolveSwapSourceTextureLocked(const SwapSurfaceInfo* swap_surface,
                                                            id<MTL4CommandBuffer> cmd_buf,
                                                            bool* out_used_frontbuffer) {
    if (out_used_frontbuffer != nullptr) {
      *out_used_frontbuffer = false;
    }
    ResolvedFrontbufferTexture out{};
    const std::uint64_t next_fence = context.LastSubmittedFenceValue() + 1U;
    const bool dc_lut_pwl_written =
        (command_processor != nullptr &&
         command_processor->register_file().Read(k_reg_dc_lut_pwl_data) != 0U);
    const bool explicit_pwl_ramp =
        (swap_surface != nullptr && swap_surface->pwl_gamma_ramp) || dc_lut_pwl_written;

    const auto mark_unlinearized_pwl_if_needed =
        [&](ResolvedFrontbufferTexture& resolved, std::uint32_t phys, std::uint32_t aligned_phys) {
          if (resolved.is_hdr || resolved.is_linear_sdr) {
            return;
          }
          bool surface_was_pwl = explicit_pwl_ramp;
          if (!surface_was_pwl) {
            auto it = last_resolved_surfaces.find(phys);
            if (it == last_resolved_surfaces.end()) {
              it = last_resolved_surfaces.find(aligned_phys);
            }
            if (it != last_resolved_surfaces.end()) {
              surface_was_pwl = (it->second.format == ColorFormat::k_8_8_8_8_GAMMA ||
                                 it->second.src_is_pwl_gamma);
            }
          }
          resolved.is_pwl_gamma = surface_was_pwl;
        };

    if (swap_surface != nullptr && texture_cache.IsInitialized() && context.HasGuestRamBuffer()) {
      if (swap_surface->has_fetch) {
        TextureFetchConstant tfc{};
        tfc.words = swap_surface->fetch_words;
        std::uint32_t phys = 0U;
        const std::uint32_t raw_addr =
            (tfc.base_address() != 0U) ? tfc.base_address() : swap_surface->frontbuffer_ptr;
        if (raw_addr != 0U) {
          if (!CommandProcessor::NormalizePhysicalAddress(raw_addr, &phys)) {
            phys = raw_addr & xello::memory::physical_address_mask;
          }
          const std::uint32_t aligned_phys = phys & 0xFFFFF000U;
          // Ensure type = kTexture (2), 2D dimension, and normalized physical base address.
          tfc.words[0] = (tfc.words[0] & ~0x3U) | 2U;
          tfc.words[1] = (tfc.words[1] & 0x00000FFFU) | aligned_phys;
          if (tfc.width_2d() <= 1U && swap_surface->width > 1U) {
            const std::uint32_t w = std::clamp(swap_surface->width, 1U, 8192U);
            const std::uint32_t h = std::clamp(
                (swap_surface->height != 0U) ? swap_surface->height : rt_height, 1U, 8192U);
            tfc.words[2] = ((w - 1U) & 0x1FFFU) | (((h - 1U) & 0x1FFFU) << 13U);
          }
          tfc.words[5] = (tfc.words[5] & ~(0x3U << 9U)) |
                         (static_cast<std::uint32_t>(TextureDimension::k2D) << 9U);
          if (phys < xello::memory::physical_ram_size) {
            out = ResolveFrontbufferTextureInternal(texture_cache, tfc, cmd_buf, &barrier_tracker,
                                                    next_fence);
            if (out.valid) {
              mark_unlinearized_pwl_if_needed(out, phys, aligned_phys);
              if (out_used_frontbuffer != nullptr) {
                *out_used_frontbuffer = true;
              }
              return out;
            }
          }
        }
      } else if (swap_surface->frontbuffer_ptr != 0U) {
        std::uint32_t phys = 0U;
        if (!CommandProcessor::NormalizePhysicalAddress(swap_surface->frontbuffer_ptr, &phys)) {
          phys = swap_surface->frontbuffer_ptr & xello::memory::physical_address_mask;
        }
        const std::uint32_t aligned_phys = phys & 0xFFFFF000U;
        auto it = last_resolved_surfaces.find(phys);
        if (it == last_resolved_surfaces.end()) {
          it = last_resolved_surfaces.find(aligned_phys);
        }
        if (it != last_resolved_surfaces.end()) {
          const auto& rec = it->second;
          const std::uint32_t w = (swap_surface->width != 0U) ? swap_surface->width : rec.width;
          const std::uint32_t h = (swap_surface->height != 0U) ? swap_surface->height : rec.height;
          const TextureFetchConstant tfc = BuildSyntheticFrontbufferFetch(
              rec.phys_base, w, h, ColorFormatToTextureFormat(rec.format), rec.endian, rec.tiled,
              rec.pitch_pixels, rec.swap_rb);
          out = ResolveFrontbufferTextureInternal(texture_cache, tfc, cmd_buf, &barrier_tracker,
                                                  next_fence);
          if (out.valid) {
            mark_unlinearized_pwl_if_needed(out, phys, aligned_phys);
            if (out_used_frontbuffer != nullptr) {
              *out_used_frontbuffer = true;
            }
            return out;
          }
        } else if (phys >= 0x1000U && phys < xello::memory::physical_ram_size) {
          const std::uint32_t w = (swap_surface->width != 0U) ? swap_surface->width : rt_width;
          const std::uint32_t h = (swap_surface->height != 0U) ? swap_surface->height : rt_height;
          // Only adopt an unregistered guest frontbuffer address if it contains real pixel data
          // (or no Tier-A RT0 frame is pending) so bogus pointers never black out active RT0.
          if (!color_dirty_for_readback || HasGuestNonZeroFrontbufferDataLocked(phys, w, h)) {
            const TextureFetchConstant tfc = BuildSyntheticFrontbufferFetch(
                aligned_phys, w, h, TextureFormat::k_8_8_8_8, Endian::k8in32, /*tiled=*/true, w,
                /*swap_rb=*/false);
            out = ResolveFrontbufferTextureInternal(texture_cache, tfc, cmd_buf, &barrier_tracker,
                                                    next_fence);
            if (out.valid) {
              mark_unlinearized_pwl_if_needed(out, phys, aligned_phys);
              if (out_used_frontbuffer != nullptr) {
                *out_used_frontbuffer = true;
              }
              return out;
            }
          }
        }
      } else if (!color_dirty_for_readback && last_resolved_color_phys != 0U) {
        if (const auto it = last_resolved_surfaces.find(last_resolved_color_phys);
            it != last_resolved_surfaces.end()) {
          const auto& rec = it->second;
          const TextureFetchConstant tfc = BuildSyntheticFrontbufferFetch(
              rec.phys_base, rec.width, rec.height, ColorFormatToTextureFormat(rec.format),
              rec.endian, rec.tiled, rec.pitch_pixels, rec.swap_rb);
          out = ResolveFrontbufferTextureInternal(texture_cache, tfc, cmd_buf, &barrier_tracker,
                                                  next_fence);
          if (out.valid) {
            mark_unlinearized_pwl_if_needed(out, rec.phys_base, rec.phys_base & 0xFFFFF000U);
            if (out_used_frontbuffer != nullptr) {
              *out_used_frontbuffer = true;
            }
            return out;
          }
        }
      }
    }

    // Fallback: active Tier-A color target (RT0).
    if (color_texture != nil && color_texture.storageMode != MTLStorageModeMemoryless) {
      out.texture = color_texture;
      out.width = static_cast<std::uint32_t>(color_texture.width);
      out.height = static_cast<std::uint32_t>(color_texture.height);
      out.is_hdr = (color_texture.pixelFormat == MTLPixelFormatRGBA16Float);
      if (!out.is_hdr && command_processor != nullptr &&
          command_processor->register_file().rb_color_info(0U).color_format() ==
              ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
        out.is_pwl_gamma = true;
      }
      out.valid = true;
    }
    return out;
  }

  void SyncLayerDrawableSize(std::uint32_t override_base_w = 0U,
                             std::uint32_t override_base_h = 0U) {
    std::uint32_t base_w = 0U;
    std::uint32_t base_h = 0U;
    std::uint32_t eff_scale = 1U;
    {
      std::scoped_lock slock(state_mutex);
      base_w = (override_base_w > 0U) ? override_base_w : base_rt_width;
      base_h = (override_base_h > 0U) ? override_base_h : base_rt_height;
      eff_scale = resolution_scale;
    }
    const std::uint32_t target_w = std::clamp(base_w * eff_scale, k_min_rt_dim, k_max_rt_dim);
    const std::uint32_t target_h = std::clamp(base_h * eff_scale, k_min_rt_dim, k_max_rt_dim);
    display_link.UpdateDrawableSize(target_w, target_h,
                                    /*keep_layer_backing_at_1x=*/(eff_scale <= 1U));
  }

  id<MTLTexture> EnsureClearedDepth32FloatLocked(id<MTL4CommandBuffer> cmd_buf,
                                                 __strong id<MTLTexture>& depth_slot,
                                                 std::uint32_t width, std::uint32_t height,
                                                 Metal4BarrierTracker& tracker) {
    const bool needs_clear =
        (depth_slot == nil || depth_slot.width != width || depth_slot.height != height ||
         depth_slot.pixelFormat != MTLPixelFormatDepth32Float);
    id<MTLTexture> depth_tex = EnsurePrivate2DTextureLocked(
        depth_slot, width, height, MTLPixelFormatDepth32Float,
        MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, @"Xello-MetalFX-NeutralDepth32F");
    if (depth_tex == nil) {
      return nil;
    }
    if (needs_clear && cmd_buf != nil) {
      @autoreleasepool {
        MTL4RenderPassDescriptor* rpd = [[MTL4RenderPassDescriptor alloc] init];
        rpd.depthAttachment.texture = depth_tex;
        rpd.depthAttachment.loadAction = MTLLoadActionClear;
        rpd.depthAttachment.clearDepth = 0.5;
        rpd.depthAttachment.storeAction = MTLStoreActionStore;
        id<MTL4RenderCommandEncoder> clear_enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
        if (clear_enc != nil) {
          clear_enc.label = @"Xello-MetalFX-ClearNeutralDepth";
          tracker.BeginEncoder(EncoderDomain::kRender);
          tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
          [clear_enc endEncoding];
          tracker.EndEncoder();
        }
      }
    }
    return depth_tex;
  }

  id<MTLTexture> EnsureClearedZeroMotionLocked(id<MTL4CommandBuffer> cmd_buf,
                                               __strong id<MTLTexture>& motion_slot,
                                               std::uint32_t width, std::uint32_t height,
                                               Metal4BarrierTracker& tracker) {
    const bool needs_clear =
        (motion_slot == nil || motion_slot.width != width || motion_slot.height != height ||
         motion_slot.pixelFormat != MTLPixelFormatRG16Float);
    id<MTLTexture> motion_tex = EnsurePrivate2DTextureLocked(
        motion_slot, width, height, MTLPixelFormatRG16Float,
        MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, @"Xello-MetalFX-ZeroMotionRG16F");
    if (motion_tex == nil) {
      return nil;
    }
    if (needs_clear && cmd_buf != nil) {
      @autoreleasepool {
        MTL4RenderPassDescriptor* rpd = [[MTL4RenderPassDescriptor alloc] init];
        rpd.colorAttachments[0].texture = motion_tex;
        rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
        rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        id<MTL4RenderCommandEncoder> clear_enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
        if (clear_enc != nil) {
          clear_enc.label = @"Xello-MetalFX-ClearZeroMotion";
          tracker.BeginEncoder(EncoderDomain::kRender);
          tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
          [clear_enc endEncoding];
          tracker.EndEncoder();
        }
      }
    }
    return motion_tex;
  }

  void EnsureNeuralOpticalFlowInitialized() {
    if (!context.IsInitialized() || neural_optical_flow.IsInitialized()) {
      return;
    }
    NeuralOpticalFlowConfig flow_cfg{};
    (void)neural_optical_flow.Initialize(&context, flow_cfg);
  }

  id<MTLTexture> UpscaleSourceTextureLocked(
      id<MTL4CommandBuffer> cmd_buf, id<MTLTexture> src_1x, PresentSourceMeta& eff_meta,
      std::uint32_t scale_w, std::uint32_t scale_h, bool edr_output, Metal4BarrierTracker& tracker,
      __strong id<MTLTexture>& bake_tex_slot, __strong id<MTLTexture>& upscale_tex_slot,
      UpscalerMode upscaler_mode_override = UpscalerMode::kSpatial,
      bool use_neural_temporal = false, __strong id<MTLTexture>* depth_tex_slot = nullptr,
      NeuralOpticalFlowEncodeResult* out_flow_result = nullptr) {
    if (cmd_buf == nil || src_1x == nil || !metalfx_presenter.IsInitialized()) {
      return src_1x;
    }
    const auto src_w = static_cast<std::uint32_t>(src_1x.width);
    const auto src_h = static_cast<std::uint32_t>(src_1x.height);
    if (scale_w < src_w || scale_h < src_h || (scale_w == src_w && scale_h == src_h)) {
      return src_1x;
    }

    const MTLPixelFormat upscale_fmt =
        (eff_meta.is_hdr || edr_output) ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
    const PresentSourceMeta initial_meta = eff_meta;

    // MTL4FXSpatialScaler / MTL4FXTemporalScaler expect an identity-swizzle Private color texture,
    // and perceptual SDR scaling expects perceptual sRGB input rather than raw Xenos PWL or linear
    // SDR RGBA16Float.
    id<MTLTexture> scaler_in = src_1x;
    const MTLTextureSwizzleChannels swz = src_1x.swizzle;
    const bool non_id_swz =
        (swz.red != MTLTextureSwizzleRed || swz.green != MTLTextureSwizzleGreen ||
         swz.blue != MTLTextureSwizzleBlue || swz.alpha != MTLTextureSwizzleAlpha);
    const bool need_pre_bake =
        non_id_swz || eff_meta.is_pwl_gamma ||
        (eff_meta.is_linear_sdr && upscale_fmt == MTLPixelFormatRGBA8Unorm) ||
        (eff_meta.is_hdr && src_1x.pixelFormat != MTLPixelFormatRGBA16Float);
    if (need_pre_bake) {
      const MTLPixelFormat bake_fmt =
          (eff_meta.is_hdr || edr_output) ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
      id<MTLTexture> baked = EnsurePrivate2DTextureLocked(
          bake_tex_slot, src_w, src_h, bake_fmt,
          MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"Xello-Present-SwizzleBake");
      if (baked != nil) {
        shaders::PresentBlitParams bake_params{};
        // S7-GPU-03: Preserve unclamped linear HDR (> 1.0) values during RGBA16Float pre-bake.
        bake_params.output_mode = (bake_fmt == MTLPixelFormatRGBA16Float)
                                      ? shaders::k_present_output_linear_hdr_passthrough
                                      : shaders::k_present_output_sdr_passthrough;
        bake_params.flags = shaders::k_present_flag_force_opaque_alpha;
        if (eff_meta.is_pwl_gamma) {
          bake_params.flags |= shaders::k_present_flag_src_pwl_to_linear;
        } else if (eff_meta.has_pwl_dither_floor) {
          bake_params.flags |= shaders::k_present_flag_clamp_sub_lsb_black;
        }
        if ((eff_meta.is_linear_sdr || eff_meta.is_pwl_gamma) &&
            bake_fmt == MTLPixelFormatRGBA8Unorm) {
          bake_params.flags |= shaders::k_present_flag_dst_srgb_encode;
        }
        bake_params.exposure = 1.0F;
        bake_params.src_width = src_w;
        bake_params.src_height = src_h;
        bake_params.dst_width = src_w;
        bake_params.dst_height = src_h;
        if (metalfx_presenter.EncodePresentBlit(
                (__bridge void*)cmd_buf, (__bridge void*)src_1x, (__bridge void*)baked,
                MapMtlToPresentPixelFormat(bake_fmt), bake_params, &tracker)) {
          scaler_in = baked;
          eff_meta.is_pwl_gamma = false;
          eff_meta.has_pwl_dither_floor = false;
          eff_meta.is_linear_sdr = (!eff_meta.is_hdr && bake_fmt == MTLPixelFormatRGBA16Float &&
                                    (initial_meta.is_linear_sdr || initial_meta.is_pwl_gamma));
        }
      }
    }

    id<MTLTexture> upscaled_tex = EnsurePrivate2DTextureLocked(
        upscale_tex_slot, scale_w, scale_h, upscale_fmt,
        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget,
        @"Xello-MetalFX-UpscaleOut");
    if (upscaled_tex == nil) {
      return scaler_in;
    }

    // Sprint #12: When gpu.upscaler == "temporal" AND gpu.neural_optical_flow == true on Apple10+,
    // execute NeuralOpticalFlowEstimator inline on the MTL4CommandBuffer and feed dense
    // motionTexture + reactiveMaskTexture + depthTexture directly into MTL4FXTemporalScaler.
    if (upscaler_mode_override == UpscalerMode::kTemporal && use_neural_temporal &&
        depth_tex_slot != nullptr && metalfx_presenter.Capabilities().supports_temporal_mtl4fx) {
      EnsureNeuralOpticalFlowInitialized();
      if (neural_optical_flow.IsActive()) {
        const NeuralOpticalFlowEncodeResult flow_res =
            neural_optical_flow.Encode((__bridge void*)cmd_buf, (__bridge void*)scaler_in,
                                       /*force_reset_history=*/false, &tracker);
        if (out_flow_result != nullptr) {
          *out_flow_result = flow_res;
        }
        if (flow_res.ok && !flow_res.bypassed && flow_res.motion_texture != nullptr &&
            flow_res.reactive_mask_texture != nullptr) {
          metalfx_presenter.RecordOpticalFlowPass(neural_optical_flow.Stats().last_gpu_ms);
          id<MTLTexture> depth_tex =
              EnsureClearedDepth32FloatLocked(cmd_buf, *depth_tex_slot, src_w, src_h, tracker);
          if (depth_tex != nil) {
            const float req_scale_x = static_cast<float>(scale_w) / static_cast<float>(src_w);
            const float req_scale_y = static_cast<float>(scale_h) / static_cast<float>(src_h);
            const float req_scale = std::max(req_scale_x, req_scale_y);
            TemporalScalerDesc tdesc{};
            tdesc.input_width = src_w;
            tdesc.input_height = src_h;
            tdesc.output_width = scale_w;
            tdesc.output_height = scale_h;
            tdesc.color_format = MapMtlToPresentPixelFormat(scaler_in.pixelFormat);
            tdesc.depth_format = PresentPixelFormat::kDepth32Float;
            tdesc.motion_format = PresentPixelFormat::kRg16Float;
            tdesc.output_format = MapMtlToPresentPixelFormat(upscale_fmt);
            tdesc.reactive_mask_format = PresentPixelFormat::kR8Unorm;
            tdesc.auto_exposure_enabled = true;
            tdesc.input_content_properties_enabled = true;
            tdesc.input_content_min_scale = 1.0F;
            tdesc.input_content_max_scale = std::max(req_scale, 3.0F);
            tdesc.reactive_mask_enabled = true;

            TemporalFrameParams tparams{};
            tparams.input_content_width = src_w;
            tparams.input_content_height = src_h;
            tparams.motion_vector_scale_x = 1.0F;
            tparams.motion_vector_scale_y = 1.0F;
            tparams.depth_reversed = true;
            tparams.reset = flow_res.should_reset_history;

            if (metalfx_presenter.EnsureTemporalScaler(tdesc) &&
                metalfx_presenter.EncodeTemporalUpscale(
                    (__bridge void*)cmd_buf, (__bridge void*)scaler_in, (__bridge void*)depth_tex,
                    flow_res.motion_texture, flow_res.reactive_mask_texture,
                    (__bridge void*)upscaled_tex, tparams, &tracker)) {
              eff_meta.is_pwl_gamma = false;
              eff_meta.has_pwl_dither_floor = false;
              eff_meta.is_linear_sdr =
                  (!eff_meta.is_hdr && upscale_fmt == MTLPixelFormatRGBA16Float &&
                   eff_meta.is_linear_sdr);
              return upscaled_tex;
            }
          }
        }
      }
    }

    if (metalfx_presenter.Capabilities().supports_spatial_mtl4fx) {
      SpatialScalerDesc sdesc{};
      sdesc.input_width = src_w;
      sdesc.input_height = src_h;
      sdesc.output_width = scale_w;
      sdesc.output_height = scale_h;
      sdesc.color_format = MapMtlToPresentPixelFormat(scaler_in.pixelFormat);
      sdesc.output_format = MapMtlToPresentPixelFormat(upscale_fmt);
      sdesc.color_processing_mode =
          eff_meta.is_hdr ? SpatialColorProcessingMode::kHdr
                          : (eff_meta.is_linear_sdr ? SpatialColorProcessingMode::kLinear
                                                    : SpatialColorProcessingMode::kPerceptual);
      if (metalfx_presenter.EnsureSpatialScaler(sdesc) &&
          metalfx_presenter.EncodeSpatialUpscale((__bridge void*)cmd_buf, (__bridge void*)scaler_in,
                                                 (__bridge void*)upscaled_tex, src_w, src_h,
                                                 &tracker)) {
        eff_meta.is_pwl_gamma = false;
        eff_meta.has_pwl_dither_floor = false;
        eff_meta.is_linear_sdr = (!eff_meta.is_hdr && upscale_fmt == MTLPixelFormatRGBA16Float &&
                                  eff_meta.is_linear_sdr);
        return upscaled_tex;
      }
    }

    // Fallback linear scale blit if MetalFX spatial scaler is unavailable.
    shaders::PresentBlitParams scale_params{};
    scale_params.output_mode = (upscale_fmt == MTLPixelFormatRGBA16Float)
                                   ? shaders::k_present_output_linear_hdr_passthrough
                                   : shaders::k_present_output_sdr_passthrough;
    scale_params.flags = shaders::k_present_flag_force_opaque_alpha;
    if (eff_meta.is_pwl_gamma) {
      scale_params.flags |= shaders::k_present_flag_src_pwl_to_linear;
    } else if (eff_meta.has_pwl_dither_floor) {
      scale_params.flags |= shaders::k_present_flag_clamp_sub_lsb_black;
    }
    if ((eff_meta.is_linear_sdr || eff_meta.is_pwl_gamma) &&
        upscale_fmt == MTLPixelFormatRGBA8Unorm) {
      scale_params.flags |= shaders::k_present_flag_dst_srgb_encode;
    }
    scale_params.exposure = 1.0F;
    scale_params.src_width = src_w;
    scale_params.src_height = src_h;
    scale_params.dst_width = scale_w;
    scale_params.dst_height = scale_h;
    if (metalfx_presenter.EncodePresentBlit(
            (__bridge void*)cmd_buf, (__bridge void*)scaler_in, (__bridge void*)upscaled_tex,
            MapMtlToPresentPixelFormat(upscale_fmt), scale_params, &tracker)) {
      eff_meta.is_pwl_gamma = false;
      eff_meta.has_pwl_dither_floor = false;
      eff_meta.is_linear_sdr = (!eff_meta.is_hdr && upscale_fmt == MTLPixelFormatRGBA16Float &&
                                (initial_meta.is_linear_sdr || initial_meta.is_pwl_gamma));
      return upscaled_tex;
    }
    return scaler_in;
  }

  bool EncodePresentToDrawableLocked(
      id<MTL4CommandBuffer> cmd_buf, id<MTLTexture> src_1x, PresentSourceMeta src_meta,
      id<CAMetalDrawable> drawable, Metal4BarrierTracker& tracker,
      __strong id<MTLTexture>& bake_tex_slot, __strong id<MTLTexture>& upscale_tex_slot,
      __strong id<MTLTexture>& interp_tex_slot, __strong id<MTLTexture>& depth_tex_slot,
      __strong id<MTLTexture>& zero_motion_slot, bool is_new_guest_frame = true,
      float frame_delta_time_s = 1.0F / 30.0F, bool is_paused = false) {
    if (cmd_buf == nil || src_1x == nil || drawable == nil || !metalfx_presenter.IsInitialized()) {
      return false;
    }
    id<MTLTexture> dst_tex = drawable.texture;
    if (dst_tex == nil) {
      return false;
    }
    const auto src_w = static_cast<std::uint32_t>(src_1x.width);
    const auto src_h = static_cast<std::uint32_t>(src_1x.height);
    const auto dst_w = static_cast<std::uint32_t>(dst_tex.width);
    const auto dst_h = static_cast<std::uint32_t>(dst_tex.height);
    id<MTLTexture> present_src = src_1x;
    PresentSourceMeta eff_meta = src_meta;

    UpscalerMode eff_upscaler = UpscalerMode::kNone;
    bool eff_frame_interp = false;
    bool eff_neural_flow = false;
    bool eff_hdr_edr = true;
    std::uint32_t eff_scale = 1U;
    {
      std::scoped_lock slock(state_mutex);
      eff_upscaler = upscaler_mode;
      eff_frame_interp = frame_interpolation_enabled;
      eff_neural_flow = neural_optical_flow_enabled;
      eff_hdr_edr = hdr_edr_enabled;
      eff_scale = resolution_scale;
    }
    const ResolvedDisplayLayerConfig layer_cfg = display_link.LayerConfig();
    const bool edr_output = (layer_cfg.edr_active && eff_hdr_edr);

    // S6-GPU-03, S7-GPU-02 & Sprint #12: Honor gpu.resolution_scale (2x/3x) across kSpatial,
    // kTemporal, and kNone, and upscale 1x -> drawableSize when MetalFX upscaling is enabled.
    // Fast path preserves exact behavior with 0 overhead when neural_optical_flow &
    // frame_interpolation are both false.
    NeuralOpticalFlowEncodeResult cached_flow_res{};
    bool ran_flow_this_frame = false;

    const std::uint32_t scaled_w = std::clamp(src_w * eff_scale, src_w, k_max_rt_dim);
    const std::uint32_t scaled_h = std::clamp(src_h * eff_scale, src_h, k_max_rt_dim);
    const std::uint32_t scale_w =
        (eff_scale > 1U) ? scaled_w : ((eff_upscaler != UpscalerMode::kNone) ? dst_w : src_w);
    const std::uint32_t scale_h =
        (eff_scale > 1U) ? scaled_h : ((eff_upscaler != UpscalerMode::kNone) ? dst_h : src_h);
    if (scale_w >= src_w && scale_h >= src_h && (scale_w > src_w || scale_h > src_h)) {
      const bool use_neural_temporal = (eff_upscaler == UpscalerMode::kTemporal) &&
                                       eff_neural_flow && is_new_guest_frame && !is_paused;
      present_src = UpscaleSourceTextureLocked(cmd_buf, src_1x, eff_meta, scale_w, scale_h,
                                               edr_output, tracker, bake_tex_slot, upscale_tex_slot,
                                               eff_upscaler, use_neural_temporal, &depth_tex_slot,
                                               use_neural_temporal ? &cached_flow_res : nullptr);
      ran_flow_this_frame = use_neural_temporal && cached_flow_res.ok && !cached_flow_res.bypassed;
    }

    // Sprint #12: Opt-in ProMotion VRR mid-frame insertion via MTL4FXFrameInterpolator
    // (requiresPrevColorTexture = NO, Apple10+ neural motionTexture or Apple9 zero/camera fallback,
    // clean direct-presentation fallback on pause/resize/scene-cut).
    if (eff_frame_interp && metalfx_presenter.Capabilities().supports_frame_interpolator_mtl4fx) {
      if (is_paused) {
        interp_history_reset_needed = true;
        interp_frames_since_reset = 0U;
        real_frame_pending_after_interp = false;
        neural_optical_flow.ResetHistory();
      } else if (!is_new_guest_frame) {
        if (real_frame_pending_after_interp) {
          // Second ProMotion VRR tick for this guest frame: present the real frame directly.
          real_frame_pending_after_interp = false;
        } else {
          ++stalled_vrr_ticks_on_same_gen;
          if (stalled_vrr_ticks_on_same_gen >= 2U) {
            interp_history_reset_needed = true;
            interp_frames_since_reset = 0U;
            neural_optical_flow.ResetHistory();
          }
        }
      } else {
        stalled_vrr_ticks_on_same_gen = 0U;
        const auto interp_out_w = static_cast<std::uint32_t>(present_src.width);
        const auto interp_out_h = static_cast<std::uint32_t>(present_src.height);
        const bool dim_changed = (src_w != last_interp_width || src_h != last_interp_height);
        const bool force_flow_reset =
            interp_history_reset_needed || dim_changed || (interp_frames_since_reset == 0U);

        // Reuse dense neural optical flow if already run for temporal scaling; otherwise run now
        // on Apple10+ when gpu.neural_optical_flow == true (zero-cost bypass on Apple9).
        if (!ran_flow_this_frame && eff_neural_flow) {
          EnsureNeuralOpticalFlowInitialized();
          if (neural_optical_flow.IsActive()) {
            cached_flow_res = neural_optical_flow.Encode(
                (__bridge void*)cmd_buf, (__bridge void*)src_1x, force_flow_reset, &tracker);
            if (cached_flow_res.ok && !cached_flow_res.bypassed) {
              ran_flow_this_frame = true;
              metalfx_presenter.RecordOpticalFlowPass(neural_optical_flow.Stats().last_gpu_ms);
            }
          }
        }

        id<MTLTexture> depth_tex =
            EnsureClearedDepth32FloatLocked(cmd_buf, depth_tex_slot, src_w, src_h, tracker);
        void* motion_tex_handle = nullptr;
        if (ran_flow_this_frame && cached_flow_res.motion_texture != nullptr) {
          motion_tex_handle = cached_flow_res.motion_texture;
        } else {
          id<MTLTexture> zero_mv =
              EnsureClearedZeroMotionLocked(cmd_buf, zero_motion_slot, src_w, src_h, tracker);
          motion_tex_handle = (__bridge void*)zero_mv;
        }

        // Ensure color texture format/swizzle is compatible with MTL4FXFrameInterpolator.
        id<MTLTexture> interp_color_in = present_src;
        const MTLPixelFormat interp_fmt = (present_src.pixelFormat == MTLPixelFormatRGBA16Float)
                                              ? MTLPixelFormatRGBA16Float
                                              : MTLPixelFormatRGBA8Unorm;
        const MTLTextureSwizzleChannels pswz = present_src.swizzle;
        const bool p_non_id_swz =
            (pswz.red != MTLTextureSwizzleRed || pswz.green != MTLTextureSwizzleGreen ||
             pswz.blue != MTLTextureSwizzleBlue || pswz.alpha != MTLTextureSwizzleAlpha);
        if (p_non_id_swz || present_src.pixelFormat != interp_fmt) {
          id<MTLTexture> baked =
              EnsurePrivate2DTextureLocked(bake_tex_slot, interp_out_w, interp_out_h, interp_fmt,
                                           MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead,
                                           @"Xello-FrameInterp-ColorBake");
          if (baked != nil) {
            shaders::PresentBlitParams bp{};
            bp.output_mode = (interp_fmt == MTLPixelFormatRGBA16Float)
                                 ? shaders::k_present_output_linear_hdr_passthrough
                                 : shaders::k_present_output_sdr_passthrough;
            bp.flags = shaders::k_present_flag_force_opaque_alpha;
            bp.exposure = 1.0F;
            bp.src_width = interp_out_w;
            bp.src_height = interp_out_h;
            bp.dst_width = interp_out_w;
            bp.dst_height = interp_out_h;
            if (metalfx_presenter.EncodePresentBlit(
                    (__bridge void*)cmd_buf, (__bridge void*)present_src, (__bridge void*)baked,
                    MapMtlToPresentPixelFormat(interp_fmt), bp, &tracker)) {
              interp_color_in = baked;
            }
          }
        }

        id<MTLTexture> interp_out = EnsurePrivate2DTextureLocked(
            interp_tex_slot, interp_out_w, interp_out_h, interp_fmt,
            MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget,
            @"Xello-MetalFX-FrameInterpOut");

        if (depth_tex != nil && motion_tex_handle != nullptr && interp_out != nil) {
          FrameInterpolatorDesc idesc{};
          idesc.input_width = src_w;
          idesc.input_height = src_h;
          idesc.output_width = interp_out_w;
          idesc.output_height = interp_out_h;
          idesc.color_format = MapMtlToPresentPixelFormat(interp_color_in.pixelFormat);
          idesc.output_format = MapMtlToPresentPixelFormat(interp_fmt);
          idesc.depth_format = PresentPixelFormat::kDepth32Float;
          idesc.motion_format = PresentPixelFormat::kRg16Float;
          idesc.requires_prev_color_texture = false;

          const bool scene_cut_or_reset =
              force_flow_reset || (ran_flow_this_frame && cached_flow_res.should_reset_history);

          FrameInterpolatorParams iparams{};
          iparams.content_width = src_w;
          iparams.content_height = src_h;
          iparams.motion_vector_scale_x = 1.0F;
          iparams.motion_vector_scale_y = 1.0F;
          iparams.delta_time_s = std::clamp(frame_delta_time_s, 1.0F / 120.0F, 1.0F / 15.0F);
          iparams.aspect_ratio =
              static_cast<float>(interp_out_w) / static_cast<float>(std::max(interp_out_h, 1U));
          iparams.should_reset_history = scene_cut_or_reset;
          iparams.depth_reversed = true;

          if (metalfx_presenter.EnsureFrameInterpolator(idesc) &&
              metalfx_presenter.EncodeFrameInterpolation(
                  (__bridge void*)cmd_buf, (__bridge void*)interp_color_in,
                  /*prev_color_texture_nullable=*/nullptr, (__bridge void*)depth_tex,
                  motion_tex_handle, /*src_ui_texture_nullable=*/nullptr,
                  /*src_distortion_texture_nullable=*/nullptr, (__bridge void*)interp_out, iparams,
                  &tracker)) {
            last_interp_width = src_w;
            last_interp_height = src_h;
            interp_history_reset_needed = false;
            if (scene_cut_or_reset) {
              // Frame 0 (reset/scene cut/resize/unpause): seeds F0; present real frame directly.
              interp_frames_since_reset = 1U;
              real_frame_pending_after_interp = false;
            } else if (interp_frames_since_reset < 2U) {
              // Frame 1 (2-frame warmup with requiresPrevColorTexture == NO): primes internal
              // history while outputting F1 passthrough; present real frame directly (no
              // duplicate).
              interp_frames_since_reset = 2U;
              real_frame_pending_after_interp = false;
            } else {
              // Frame 2+: true synthesized midpoint ready; present mid-frame now, real frame next.
              present_src = interp_out;
              real_frame_pending_after_interp = true;
            }
          }
        }
      }
    }

    shaders::PresentBlitParams blit_params{};
    blit_params.src_width = static_cast<std::uint32_t>(present_src.width);
    blit_params.src_height = static_cast<std::uint32_t>(present_src.height);
    blit_params.dst_width = dst_w;
    blit_params.dst_height = dst_h;
    blit_params.exposure = 1.0F;
    blit_params.edr_headroom = layer_cfg.effective_max_edr_headroom;
    if (eff_meta.is_pwl_gamma) {
      blit_params.flags |= shaders::k_present_flag_src_pwl_to_linear;
    } else if (eff_meta.has_pwl_dither_floor) {
      blit_params.flags |= shaders::k_present_flag_clamp_sub_lsb_black;
    }
    if (edr_output) {
      blit_params.output_mode = shaders::k_present_output_edr_linear;
      blit_params.flags |= shaders::k_present_flag_edr_soft_clip;
      // S6-GPU-04: Linearize gamma-encoded sRGB SDR frontbuffers and convert Rec.709 primaries
      // into Extended Linear Display P3 when presenting onto an Apple XDR / EDR layer.
      if (!eff_meta.is_hdr && !eff_meta.is_linear_sdr && !eff_meta.is_pwl_gamma) {
        blit_params.flags |= shaders::k_present_flag_src_srgb_to_linear;
      }
      if (layer_cfg.color_space == EdrColorSpace::kExtendedLinearDisplayP3) {
        blit_params.flags |= shaders::k_present_flag_src_rec709_to_p3;
      }
      if (dst_tex.pixelFormat == MTLPixelFormatBGR10_XR ||
          dst_tex.pixelFormat == MTLPixelFormatBGRA10_XR) {
        blit_params.flags |= shaders::k_present_flag_bgr10_xr_range;
      }
    } else if (eff_meta.is_hdr) {
      blit_params.output_mode = shaders::k_present_output_sdr_aces;
      if (!IsSrgbDrawablePixelFormat(dst_tex.pixelFormat) &&
          !IsFloatLinearPresentPixelFormat(dst_tex.pixelFormat)) {
        blit_params.flags |= shaders::k_present_flag_dst_srgb_encode;
      }
    } else {
      blit_params.output_mode = shaders::k_present_output_sdr_passthrough;
      if ((eff_meta.is_linear_sdr || eff_meta.is_pwl_gamma) &&
          !IsSrgbDrawablePixelFormat(dst_tex.pixelFormat) &&
          !IsFloatLinearPresentPixelFormat(dst_tex.pixelFormat)) {
        blit_params.flags |= shaders::k_present_flag_dst_srgb_encode;
      }
    }
    // Xbox 360 display scanout (X8R8G8B8 / A8R8G8B8) is always opaque on TV/display output.
    blit_params.flags |= shaders::k_present_flag_force_opaque_alpha;

    return metalfx_presenter.EncodePresentBlit(
        (__bridge void*)cmd_buf, (__bridge void*)present_src, (__bridge void*)dst_tex,
        MapMtlToPresentPixelFormat(dst_tex.pixelFormat), blit_params, &tracker);
  }

  void SnapshotFrontbufferForVrrLocked(id<MTL4CommandBuffer> cmd_buf, id<MTLTexture> src_1x,
                                       PresentSourceMeta src_meta, bool used_frontbuffer) {
    if (cmd_buf == nil || src_1x == nil) {
      return;
    }
    const auto w = static_cast<std::uint32_t>(src_1x.width);
    const auto h = static_cast<std::uint32_t>(src_1x.height);
    // S6-GPU-02 & S7-GPU-04: Select a triple-buffered snapshot slot not currently read by an
    // in-flight VRR command buffer (reading VRR reader fences under short vrr_present_mutex and
    // releasing it before any WaitForFence so main-thread DisplayLink never stalls on us).
    const std::uint64_t completed = context.CompletedFenceValue();
    std::uint32_t idx = present_snapshot_write_idx % k_present_snapshot_count;
    std::uint64_t wait_fence = 0U;
    {
      std::scoped_lock vlock(vrr_present_mutex);
      bool found_free = false;
      for (std::uint32_t probe = 0U; probe < k_present_snapshot_count; ++probe) {
        const std::uint32_t cand = (idx + probe) % k_present_snapshot_count;
        if (has_present_snapshot && cand == last_snapshot_slot) {
          continue;
        }
        if (snapshot_vrr_read_fence[cand] <= completed) {
          idx = cand;
          found_free = true;
          break;
        }
      }
      if (!found_free) {
        if (has_present_snapshot && idx == last_snapshot_slot) {
          idx = (idx + 1U) % k_present_snapshot_count;
        }
        if (snapshot_vrr_read_fence[idx] > completed) {
          wait_fence = snapshot_vrr_read_fence[idx];
        }
      }
    }
    if (wait_fence > completed) {
      (void)context.WaitForFence(wait_fence, 5000U);
    }

    // S7-GPU-03: Preserve 10-bit RGB10A2Unorm precision alongside RGBA16Float in VRR snapshots.
    const MTLPixelFormat snap_fmt =
        (src_1x.pixelFormat == MTLPixelFormatRGBA16Float)
            ? MTLPixelFormatRGBA16Float
            : ((src_1x.pixelFormat == MTLPixelFormatRGB10A2Unorm) ? MTLPixelFormatRGB10A2Unorm
                                                                  : MTLPixelFormatRGBA8Unorm);
    NSString* snap_label =
        (idx == 0U) ? @"Xello-PresentSnapshot-0"
                    : (idx == 1U ? @"Xello-PresentSnapshot-1" : @"Xello-PresentSnapshot-2");
    id<MTLTexture> snap_tex = EnsurePrivate2DTextureLocked(
        present_snapshot_tex[idx], w, h, snap_fmt,
        MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, snap_label);
    if (snap_tex == nil) {
      return;
    }

    const MTLTextureSwizzleChannels swz = src_1x.swizzle;
    const bool non_id_swz =
        (swz.red != MTLTextureSwizzleRed || swz.green != MTLTextureSwizzleGreen ||
         swz.blue != MTLTextureSwizzleBlue || swz.alpha != MTLTextureSwizzleAlpha);
    bool copied = false;
    if (!non_id_swz && src_1x.pixelFormat == snap_fmt) {
      id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
      if (comp_enc != nil) {
        comp_enc.label = @"Xello-PresentSnapshot-Copy";
        barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
        const ResourceDomain src_domain =
            used_frontbuffer ? ResourceDomain::kTextureCache : ResourceDomain::kRenderTarget;
        (void)EmitReadBarriersOnEncoder(comp_enc, &barrier_tracker, src_domain, GpuStage::kBlit);
        [comp_enc copyFromTexture:src_1x
                      sourceSlice:0
                      sourceLevel:0
                     sourceOrigin:MTLOriginMake(0, 0, 0)
                       sourceSize:MTLSizeMake(w, h, 1)
                        toTexture:snap_tex
                 destinationSlice:0
                 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
        barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
        [comp_enc endEncoding];
        barrier_tracker.EndEncoder();
        copied = true;
      }
    } else if (metalfx_presenter.IsInitialized()) {
      shaders::PresentBlitParams snap_params{};
      // S7-GPU-03: Preserve unclamped linear HDR (> 1.0) values across RGBA16Float VRR snapshots.
      snap_params.output_mode = (snap_fmt == MTLPixelFormatRGBA16Float)
                                    ? shaders::k_present_output_linear_hdr_passthrough
                                    : shaders::k_present_output_sdr_passthrough;
      snap_params.flags = shaders::k_present_flag_force_opaque_alpha;
      snap_params.exposure = 1.0F;
      snap_params.src_width = w;
      snap_params.src_height = h;
      snap_params.dst_width = w;
      snap_params.dst_height = h;
      copied = metalfx_presenter.EncodePresentBlit(
          (__bridge void*)cmd_buf, (__bridge void*)src_1x, (__bridge void*)snap_tex,
          MapMtlToPresentPixelFormat(snap_fmt), snap_params, &barrier_tracker);
    }

    if (copied) {
      present_snapshot_meta[idx] = src_meta;
      pending_snapshot_slot = idx;
      present_snapshot_write_idx = (idx + 1U) % k_present_snapshot_count;
    }
  }

  void HandleDisplayLinkUpdate(const DisplayLinkUpdate& update) {
    if (update.drawable_handle == nullptr || !initialized.load(std::memory_order_acquire) ||
        !presentation_layer_attached.load(std::memory_order_acquire)) {
      return;
    }
    // S7-GPU-04: NEVER acquire render_mutex or call WaitForFence on NSRunLoop.mainRunLoop!
    // Acquire only short-hold vrr_present_mutex, pick a free triple-buffered VRR slot, and skip
    // cleanly if all 3 VRR command buffers are still in flight on the GPU.
    std::scoped_lock vlock(vrr_present_mutex);
    if (!context.IsInitialized() || !presentation_layer_attached.load(std::memory_order_acquire)) {
      return;
    }
    const bool using_snapshot = has_present_snapshot && (last_snapshot_tex != nil);
    const std::uint32_t snap_slot = last_snapshot_slot;
    id<MTLTexture> src_tex = using_snapshot ? last_snapshot_tex : vrr_fallback_tex;
    PresentSourceMeta meta = using_snapshot ? last_snapshot_meta : vrr_fallback_meta;
    if (src_tex == nil || src_tex.sampleCount > 1U) {
      return;
    }
    const std::uint64_t completed = context.CompletedFenceValue();
    std::uint32_t vrr_slot = k_vrr_present_slots;
    for (std::uint32_t probe = 0U; probe < k_vrr_present_slots; ++probe) {
      const std::uint32_t cand = (vrr_present_next_slot + probe) % k_vrr_present_slots;
      if (vrr_present_allocators[cand] != nil && vrr_present_cmd_bufs[cand] != nil &&
          vrr_present_fences[cand] <= completed) {
        vrr_slot = cand;
        break;
      }
    }
    if (vrr_slot >= k_vrr_present_slots) {
      vrr_ticks_skipped_busy.fetch_add(1U, std::memory_order_relaxed);
      return;
    }
    vrr_present_next_slot = (vrr_slot + 1U) % k_vrr_present_slots;

    id<MTL4CommandAllocator> alloc = vrr_present_allocators[vrr_slot];
    id<MTL4CommandBuffer> vrr_cb = vrr_present_cmd_bufs[vrr_slot];
    [alloc reset];
    [vrr_cb beginCommandBufferWithAllocator:alloc];
    Metal4BarrierTracker vrr_tracker;
    vrr_tracker.BeginCommandBuffer();
    // S6-GPU-02: Seed cross-command-buffer producer state so the first MetalFX/PresentBlit pass
    // emits an explicit device cache-invalidation barrier before sampling the snapshot texture.
    vrr_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment | GpuStage::kBlit);
    auto drawable = (__bridge id<CAMetalDrawable>)update.drawable_handle;
    const bool is_new_guest_frame =
        !using_snapshot || (snapshot_generation != last_presented_snapshot_gen);
    float guest_dt_s = 1.0F / 30.0F;
    if (is_new_guest_frame && update.target_timestamp_s > 0.0) {
      if (last_vrr_guest_timestamp_s > 0.0 &&
          update.target_timestamp_s > last_vrr_guest_timestamp_s) {
        guest_dt_s = static_cast<float>(update.target_timestamp_s - last_vrr_guest_timestamp_s);
      }
      last_vrr_guest_timestamp_s = update.target_timestamp_s;
    }
    const bool encoded = EncodePresentToDrawableLocked(
        vrr_cb, src_tex, meta, drawable, vrr_tracker, vrr_swizzle_bake_tex[vrr_slot],
        vrr_metalfx_upscale_tex[vrr_slot], vrr_frame_interp_tex[vrr_slot], vrr_neutral_depth_tex,
        vrr_zero_motion_tex, is_new_guest_frame, guest_dt_s, display_link.IsPaused());
    if (encoded && using_snapshot) {
      last_presented_snapshot_gen = snapshot_generation;
    }
    vrr_tracker.EndCommandBuffer();
    [vrr_cb endCommandBuffer];
    if (encoded) {
      if (using_snapshot && snap_slot < k_present_snapshot_count) {
        const std::uint64_t ready_fence = snapshot_ready_fence[snap_slot];
        if (ready_fence > completed && context.impl() != nullptr) {
          context.impl()->WaitForFenceOnQueue(ready_fence);
        }
      }
      const PresentResult pres = display_link.PresentFrame(
          (__bridge void*)vrr_cb, update.drawable_handle, update.target_presentation_timestamp_s);
      if (pres.ok) {
        const std::uint64_t submitted =
            (pres.submitted_fence > 0U) ? pres.submitted_fence : context.LastSubmittedFenceValue();
        vrr_present_fences[vrr_slot] = submitted;
        if (using_snapshot && snap_slot < k_present_snapshot_count) {
          snapshot_vrr_read_fence[snap_slot] =
              std::max(snapshot_vrr_read_fence[snap_slot], submitted);
        }
      }
    }
  }

  bool EncodeDeferredMemoryWritesLocked(id<MTL4CommandBuffer> cmd_buf) {
    if (pending_deferred_mem_writes.empty()) {
      return true;
    }
    if (cmd_buf == nil || !context.HasGuestRamBuffer()) {
      return false;
    }
    id<MTLBuffer> const_ring_buf = context.impl()->constant_ring_buffer;
    id<MTLBuffer> guest_ram_buf = context.impl()->guest_ram_buffer;
    if (const_ring_buf == nil || guest_ram_buf == nil) {
      return false;
    }

    const std::size_t total_bytes = pending_deferred_mem_words.size() * sizeof(std::uint32_t);
    if (total_bytes == 0U) {
      pending_deferred_mem_writes.clear();
      return true;
    }

    const ConstantRingSlice slice = context.AllocateConstants(total_bytes, 16U);
    if (!slice.valid()) {
      return false;
    }
    std::memcpy(slice.cpu_ptr, pending_deferred_mem_words.data(), total_bytes);

    EndRenderEncoderLocked();
    id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
    if (comp_enc == nil) {
      return false;
    }
    comp_enc.label = @"Xello-DeferredMemWrite-Blit";
    barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
    [comp_enc barrierAfterQueueStages:MTLStageAll
                         beforeStages:MTLStageBlit
                    visibilityOptions:MTL4VisibilityOptionDevice];

    for (std::size_t i = 0U; i < pending_deferred_mem_writes.size(); ++i) {
      const DeferredMemWriteEntry& entry = pending_deferred_mem_writes[i];
      const std::uint64_t copy_bytes =
          static_cast<std::uint64_t>(entry.word_count) * sizeof(std::uint32_t);
      if (copy_bytes == 0U ||
          static_cast<std::uint64_t>(entry.phys_addr) + copy_bytes > context.GuestRamSizeBytes()) {
        continue;
      }
      const std::uint64_t dst_begin = entry.phys_addr;
      const std::uint64_t dst_end = dst_begin + copy_bytes;
      bool overlaps_prior = false;
      for (std::size_t j = 0U; j < i; ++j) {
        const DeferredMemWriteEntry& prev = pending_deferred_mem_writes[j];
        const std::uint64_t prev_begin = prev.phys_addr;
        const std::uint64_t prev_end =
            prev_begin + (static_cast<std::uint64_t>(prev.word_count) * sizeof(std::uint32_t));
        if (dst_begin < prev_end && prev_begin < dst_end) {
          overlaps_prior = true;
          break;
        }
      }
      if (overlaps_prior) {
        [comp_enc barrierAfterEncoderStages:MTLStageBlit
                        beforeEncoderStages:MTLStageBlit
                          visibilityOptions:MTL4VisibilityOptionDevice];
      }

      const NSUInteger src_off = slice.buffer_offset + (static_cast<NSUInteger>(entry.word_offset) *
                                                        sizeof(std::uint32_t));
      [comp_enc copyFromBuffer:const_ring_buf
                  sourceOffset:src_off
                      toBuffer:guest_ram_buf
             destinationOffset:static_cast<NSUInteger>(entry.phys_addr)
                          size:static_cast<NSUInteger>(copy_bytes)];
      NotifyGpuMemoryWriteLocked(entry.phys_addr, static_cast<std::uint32_t>(copy_bytes));
    }

    barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kBlit);
    [comp_enc endEncoding];
    barrier_tracker.EndEncoder();

    pending_deferred_mem_writes.clear();
    pending_deferred_mem_words.clear();
    return true;
  }

  std::uint64_t FlushAndPresentLocked(const SwapSurfaceInfo* swap_surface, bool perform_readback,
                                      bool wait_for_gpu) {
    EndRenderEncoderLocked();

    const bool wants_swap_present = (swap_surface != nullptr);
    const bool has_explicit_fb =
        wants_swap_present && (swap_surface->has_fetch || swap_surface->frontbuffer_ptr != 0U);
    const bool has_layer = wants_swap_present && display_link.HasAttachedLayer();
    const bool may_need_work =
        context.IsFrameActive() || !pending_deferred_mem_writes.empty() || has_explicit_fb ||
        has_layer ||
        (perform_readback && config.enable_readback_capture &&
         (color_dirty_for_readback || (wants_swap_present && last_resolved_color_phys != 0U)));

    if (!may_need_work) {
      // BUG-10: When wait_for_gpu is requested (e.g. OnFlushPendingWork / OnMemoryWrite before
      // PM4_WAIT_REG_MEM / COND_EXEC), ALWAYS await the last already-submitted GPU fence even if
      // no new frame is currently open so async GPU resolves/memexports are CPU-coherent!
      const std::uint64_t last_fence = context.LastSubmittedFenceValue();
      if (wait_for_gpu && last_fence > 0U) {
        (void)context.WaitForFence(last_fence, 5000U);
        HarvestCompletedZpdSlotLocked();
      }
      return last_fence;
    }

    if (!context.IsFrameActive()) {
      if (!context.BeginFrame()) {
        return 0U;
      }
      rgb_vfetch_overflow_offset = 0U;
      barrier_tracker.BeginCommandBuffer();
    }

    const std::uint32_t slot = context.CurrentFrameSlot();
    id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();

    bool used_frontbuffer = false;
    ResolvedFrontbufferTexture src{};
    if (wants_swap_present ||
        (perform_readback && config.enable_readback_capture && color_dirty_for_readback)) {
      src = ResolveSwapSourceTextureLocked(swap_surface, cmd_buf, &used_frontbuffer);
    }

    id<MTLTexture> src_1x = src.valid ? ResolveMsaaTo1xLocked(src.texture, cmd_buf) : nil;
    const PresentSourceMeta src_meta{
        .is_hdr = src.is_hdr,
        .is_linear_sdr = src.is_linear_sdr,
        .is_pwl_gamma = src.is_pwl_gamma,
        .has_pwl_dither_floor = src.has_pwl_dither_floor,
    };
    if (src_1x != nil) {
      last_presented_tex = src_1x;
      last_presented_meta = src_meta;
      {
        std::scoped_lock vlock(vrr_present_mutex);
        vrr_fallback_tex = src_1x;
        vrr_fallback_meta = src_meta;
      }
      if (has_layer) {
        SnapshotFrontbufferForVrrLocked(cmd_buf, src_1x, src_meta, used_frontbuffer);
      }
    }
    const std::uint32_t src_w =
        (src_1x != nil) ? static_cast<std::uint32_t>(src_1x.width) : rt_width;
    const std::uint32_t src_h =
        (src_1x != nil) ? static_cast<std::uint32_t>(src_1x.height) : rt_height;

    // 1. Optional live CAMetalLayer presentation (direct when no CAMetalDisplayLink owns
    //    drawable vending; when CAMetalDisplayLink is active, HandleDisplayLinkUpdate presents
    //    triple-buffered `last_snapshot_tex` on each VRR tick with targetPresentationTimestamp).
    id<CAMetalDrawable> drawable = nil;
    double target_present_ts = 0.0;
    if (has_layer && src_1x != nil && metalfx_presenter.IsInitialized()) {
      drawable = AcquireNextDrawableInternal(display_link, &target_present_ts);
      if (drawable != nil &&
          !EncodePresentToDrawableLocked(
              cmd_buf, src_1x, src_meta, drawable, barrier_tracker, swizzle_bake_tex,
              metalfx_upscale_tex, frame_interp_tex, neutral_depth_tex, zero_motion_tex,
              /*is_new_guest_frame=*/true, 1.0F / 30.0F, display_link.IsPaused())) {
        drawable = nil;
      }
    }

    // 2. Universal RGBA8 readback capture (supports RGBA8Unorm, BGRA8Unorm, RGB10A2Unorm,
    //    RGBA16Float, 7e3 HDR with ACES+sRGB tone-map, Xenos PWL gamma, 2x/3x resolution_scale
    //    via MetalFX, and MSAA cleanly with ZERO black-frame fallback!).
    const bool need_readback = perform_readback && config.enable_readback_capture &&
                               src_1x != nil && (used_frontbuffer || color_dirty_for_readback);
    bool encoded_readback = false;
    std::uint32_t rb_w = src_w;
    std::uint32_t rb_h = src_h;
    if (need_readback) {
      std::uint32_t eff_scale = 1U;
      {
        std::scoped_lock slock(state_mutex);
        eff_scale = resolution_scale;
      }
      if (eff_scale > 1U) {
        rb_w = std::clamp(src_w * eff_scale, src_w, k_max_rt_dim);
        rb_h = std::clamp(src_h * eff_scale, src_h, k_max_rt_dim);
      }

      id<MTLTexture> rb_src = src_1x;
      PresentSourceMeta rb_meta = src_meta;
      // S7-GPU-02: Apply gpu.resolution_scale (2x/3x) via MetalFX / bilinear upscale on Step 2
      // PNG readbacks so headless playtest captures match live presentation scale.
      if (eff_scale > 1U && metalfx_presenter.IsInitialized() && (rb_w > src_w || rb_h > src_h)) {
        rb_src = UpscaleSourceTextureLocked(cmd_buf, src_1x, rb_meta, rb_w, rb_h,
                                            /*edr_output=*/false, barrier_tracker,
                                            readback_bake_tex, readback_upscale_tex);
      }

      const MTLTextureSwizzleChannels rb_swz = rb_src.swizzle;
      const bool rb_non_identity_swizzle =
          (rb_swz.red != MTLTextureSwizzleRed || rb_swz.green != MTLTextureSwizzleGreen ||
           rb_swz.blue != MTLTextureSwizzleBlue || rb_swz.alpha != MTLTextureSwizzleAlpha);
      const bool rb_dim_mismatch = (static_cast<std::uint32_t>(rb_src.width) != rb_w) ||
                                   (static_cast<std::uint32_t>(rb_src.height) != rb_h);
      // copyFromTexture:toBuffer: is a raw bit copy and ignores MTLTextureSwizzleChannels,
      // Xenos PWL/sRGB transfer functions, and HDR tone-mapping! Route non-RGBA8,
      // non-identity-swizzled, PWL-encoded, linear SDR, HDR, or size-mismatched surfaces through
      // the sampling present blit into an RGBA8Unorm texture before readback.
      if ((rb_src.pixelFormat != MTLPixelFormatRGBA8Unorm || rb_non_identity_swizzle ||
           rb_meta.is_pwl_gamma || rb_meta.is_hdr || rb_meta.is_linear_sdr || rb_dim_mismatch) &&
          metalfx_presenter.IsInitialized()) {
        id<MTLTexture> conv_tex =
            EnsurePrivate2DTextureLocked(readback_convert_tex, rb_w, rb_h, MTLPixelFormatRGBA8Unorm,
                                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead,
                                         @"Xello-Readback-Rgba8Convert");
        if (conv_tex != nil) {
          shaders::PresentBlitParams rb_params{};
          rb_params.flags = shaders::k_present_flag_force_opaque_alpha;
          if (rb_meta.is_hdr) {
            // S7-GPU-03: Tone-map linear HDR (7e3 / FP16) readbacks with ACES Filmic + sRGB
            // encoding (matching SDR presentation instead of clipping linear > 1.0).
            rb_params.output_mode = shaders::k_present_output_sdr_aces;
            rb_params.flags |= shaders::k_present_flag_dst_srgb_encode;
          } else {
            rb_params.output_mode = shaders::k_present_output_sdr_passthrough;
            if (rb_meta.is_pwl_gamma) {
              rb_params.flags |= shaders::k_present_flag_src_pwl_to_linear |
                                 shaders::k_present_flag_dst_srgb_encode;
            } else if (rb_meta.is_linear_sdr) {
              rb_params.flags |= shaders::k_present_flag_dst_srgb_encode;
              if (rb_meta.has_pwl_dither_floor) {
                rb_params.flags |= shaders::k_present_flag_clamp_sub_lsb_black;
              }
            }
          }
          rb_params.exposure = 1.0F;
          rb_params.src_width = static_cast<std::uint32_t>(rb_src.width);
          rb_params.src_height = static_cast<std::uint32_t>(rb_src.height);
          rb_params.dst_width = rb_w;
          rb_params.dst_height = rb_h;
          if (metalfx_presenter.EncodePresentBlit(
                  (__bridge void*)cmd_buf, (__bridge void*)rb_src, (__bridge void*)conv_tex,
                  PresentPixelFormat::kRgba8Unorm, rb_params, &barrier_tracker)) {
            rb_src = conv_tex;
          }
        }
      }

      const auto final_rb_w = static_cast<std::uint32_t>(rb_src.width);
      const auto final_rb_h = static_cast<std::uint32_t>(rb_src.height);
      std::size_t slot_bpr = 0U;
      if (rb_src != nil && rb_src.pixelFormat == MTLPixelFormatRGBA8Unorm &&
          EnsureReadbackBufferForSlotLocked(slot, final_rb_w, final_rb_h, &slot_bpr) &&
          readback_buffers[slot] != nil) {
        id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
        if (comp_enc != nil) {
          comp_enc.label = @"Xello-Readback-Copy";
          barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
          const ResourceDomain src_domain = (used_frontbuffer && rb_src == src_1x)
                                                ? ResourceDomain::kTextureCache
                                                : ResourceDomain::kRenderTarget;
          (void)EmitReadBarriersOnEncoder(comp_enc, &barrier_tracker, src_domain, GpuStage::kBlit);

          [comp_enc copyFromTexture:rb_src
                           sourceSlice:0
                           sourceLevel:0
                          sourceOrigin:MTLOriginMake(0, 0, 0)
                            sourceSize:MTLSizeMake(final_rb_w, final_rb_h, 1)
                              toBuffer:readback_buffers[slot]
                     destinationOffset:0
                destinationBytesPerRow:slot_bpr
              destinationBytesPerImage:0];
          barrier_tracker.RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
          const BarrierRecord war_barrier = barrier_tracker.PlanProducerBarrier(
              src_domain, GpuStage::kBlit, GpuStage::kFragment, BarrierVisibility::kNone);
          EmitBarrierOnEncoder(comp_enc, war_barrier);
          [comp_enc endEncoding];
          barrier_tracker.EndEncoder();
          rb_w = final_rb_w;
          rb_h = final_rb_h;
          encoded_readback = true;
        }
      }
    }

    // 2.5. Coalesce and encode GPU-timeline deferred memory writes right before commit so fence
    //      dwords land in zero-copy guestRAMBuffer strictly after all prior GPU work in this batch.
    std::vector<DeferredMemWriteEntry> cpu_fallback_writes;
    std::vector<std::uint32_t> cpu_fallback_words;
    bool had_deferred_mem_writes = false;
    if (!pending_deferred_mem_writes.empty()) {
      if (EncodeDeferredMemoryWritesLocked(cmd_buf)) {
        had_deferred_mem_writes = true;
      } else {
        cpu_fallback_writes = std::move(pending_deferred_mem_writes);
        cpu_fallback_words = std::move(pending_deferred_mem_words);
        pending_deferred_mem_writes.clear();
        pending_deferred_mem_words.clear();
      }
    }

    // 3. Commit command buffer (either via Metal4DisplayLink::PresentFrame or headless commit).
    barrier_tracker.EndCommandBuffer();
    std::uint64_t fence = 0U;
    if (drawable != nil) {
      [cmd_buf endCommandBuffer];
      const PresentResult pres = display_link.PresentFrame(
          (__bridge void*)cmd_buf, (__bridge void*)drawable, target_present_ts);
      if (pres.ok) {
        fence =
            (pres.submitted_fence > 0U) ? pres.submitted_fence : context.LastSubmittedFenceValue();
      } else {
        // Fallback commit if drawable presentation failed cleanly.
        fence = context.EndAndCommitFrame();
      }
    } else {
      fence = context.EndAndCommitFrame();
    }

    if (pending_snapshot_slot < k_present_snapshot_count) {
      if (fence > 0U && present_snapshot_tex[pending_snapshot_slot] != nil) {
        std::scoped_lock vlock(vrr_present_mutex);
        snapshot_ready_fence[pending_snapshot_slot] = fence;
        last_snapshot_slot = pending_snapshot_slot;
        last_snapshot_tex = present_snapshot_tex[pending_snapshot_slot];
        last_snapshot_meta = present_snapshot_meta[pending_snapshot_slot];
        has_present_snapshot = true;
        ++snapshot_generation;
      }
      pending_snapshot_slot = k_present_snapshot_count;
    }

    frame_has_draws = false;
    viz_slots_used_this_frame = 0U;
    if ((frame_has_gpu_memory_writes || frame_has_memexport || had_deferred_mem_writes) &&
        fence > 0U) {
      last_gpu_memory_write_fence = fence;
      frame_has_gpu_memory_writes = false;
    }
    if (had_deferred_mem_writes && fence > 0U) {
      last_deferred_mem_write_fence = fence;
    }
    if (frame_has_memexport && fence > 0U) {
      memexport_shared_events.fetch_add(1U, std::memory_order_relaxed);
      frame_has_memexport = false;
    }
    if (used_frontbuffer && fence > 0U) {
      frontbuffer_swaps_presented.fetch_add(1U, std::memory_order_relaxed);
    }

    if (encoded_readback && fence > 0U) {
      last_readback_slot = slot;
      last_readback_fence = fence;
      last_readback_width = rb_w;
      last_readback_height = rb_h;
      has_completed_readback = true;
      color_dirty_for_readback = false;
    }

    if (!cpu_fallback_writes.empty()) {
      if (fence > 0U) {
        (void)context.WaitForFence(fence, 5000U);
        HarvestCompletedZpdSlotLocked();
      }
      if (memory != nullptr && memory->IsInitialized()) {
        for (const DeferredMemWriteEntry& entry : cpu_fallback_writes) {
          const std::size_t byte_len =
              static_cast<std::size_t>(entry.word_count) * sizeof(std::uint32_t);
          if (static_cast<std::uint64_t>(entry.phys_addr) + byte_len <=
              xello::memory::physical_ram_size) {
            std::uint8_t* dst = memory->TranslatePhysical(entry.phys_addr);
            const std::uint32_t* src = cpu_fallback_words.data() + entry.word_offset;
            if ((entry.phys_addr & 3U) == 0U) {
              auto* aligned_dst = reinterpret_cast<std::uint32_t*>(dst);
              for (std::uint32_t wi = 0U; wi < entry.word_count; ++wi) {
                std::atomic_ref<std::uint32_t>(aligned_dst[wi])
                    .store(src[wi], std::memory_order_release);
              }
            } else {
              std::memcpy(dst, src, byte_len);
            }
            NotifyGpuMemoryWriteLocked(entry.phys_addr, static_cast<std::uint32_t>(byte_len));
          }
        }
      }
    } else if (wait_for_gpu && fence > 0U) {
      (void)context.WaitForFence(fence, 5000U);
      HarvestCompletedZpdSlotLocked();
    }
    return fence;
  }

  std::uint64_t FlushFrameLocked(bool perform_readback, bool wait_for_gpu) {
    return FlushAndPresentLocked(/*swap_surface=*/nullptr, perform_readback, wait_for_gpu);
  }

  // D3D9-GAP-07: Executes the guest's translated VS (`xenos_vs_mesh_main`) and guest's translated
  // PS (`active_ps_hash`) on an MTL4MeshRenderPipelineDescriptor for kRectangleList, kQuadList,
  // and sized kPointList draws (preserving all 16 interpolators, arbitrary vfetch strides,
  // textures, alpha test, stencil, blend state, IndexSource::kImmediate, and Tier-B ROV!).
  bool TryDispatchGuestMeshDrawLocked(const DrawCallInfo& info, RegisterFile& regs, bool is_quad,
                                      bool is_point, const std::array<float, 2U>& pt_size,
                                      bool reset_enabled, std::uint32_t reset_index) {
    if (active_vs_hash == 0U || active_ps_hash == 0U || active_vs_uses_memexport ||
        active_ps_uses_memexport) {
      return false;
    }

    const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
    if (edram_mode == EdramMode::kNop) {
      return false;
    }

    if (is_quad && regs.pa_su_sc_mode_cntl().cull_mode() == CullMode::kFrontAndBack) {
      front_and_back_culled_draws.fetch_add(1U, std::memory_order_relaxed);
      return true;
    }

    // Pure no-op draw (all color write masks zero, depth/stencil inactive, no memexport/queries):
    // skip opening a render pass so D3D9 init / inter-pass dummy draws never poison eDRAM tiles.
    if (regs.rb_color_mask().raw == 0U && !IsDepthStencilActive(regs) && !viz_query_active &&
        !zpd_counting_active) {
      return true;
    }

    const std::uint32_t verts_per_prim = is_point ? 1U : (is_quad ? 4U : 3U);
    const std::uint32_t prim_count = info.index_count / verts_per_prim;
    if (prim_count == 0U) {
      return true;
    }

    // Xbox 360 D3DDevice::Clear writes a 1x (80x16 px/tile) or 2x (80x8 px/tile) render target
    // using a half-pitch 4x-MSAA (40x8 px/tile) kRectangleList draw. In auto/tier_a modes, remap
    // onto the underlying 1x (2x X, 2x Y) or 2x (2x X, 1x Y) target so Tier-A clears stay coherent
    // with subsequent draws without triggering spurious MSAA-mismatch ROV escalations; in forced
    // tier_b mode, execute raw 4x bit-exact eDRAM tiling directly.
    std::uint32_t vfetch0_stride_dwords = 0U;
    std::uint32_t vfetch0_offset_dwords = 0U;
    if (active_vs_vfetch0_layout.valid && active_vs_vfetch0_layout.fetch_slot == 0U) {
      vfetch0_stride_dwords = active_vs_vfetch0_layout.stride_dwords;
      vfetch0_offset_dwords = active_vs_vfetch0_layout.offset_dwords;
    } else {
      for (std::uint32_t bi = 0U; bi < active_vs_rgb_vfetch_count; ++bi) {
        if (active_vs_rgb_vfetch_bindings[bi].fetch_slot == 0U &&
            active_vs_rgb_vfetch_bindings[bi].stride_dwords >= 2U) {
          vfetch0_stride_dwords = active_vs_rgb_vfetch_bindings[bi].stride_dwords;
          vfetch0_offset_dwords = active_vs_rgb_vfetch_bindings[bi].offset_dwords;
          break;
        }
      }
    }
    const EdramTileTracker* tile_tracker = &edram_manager.tier_policy().tile_tracker();
    const FastClearRemapMode fast_clear_remap =
        (!is_quad && !is_point && (GetFastEdramModeOverride() != EdramModeOverride::kTierB))
            ? DetectXenos4xMsaaFastClear(info, regs, edram_rt_width, edram_rt_height, memory,
                                         tile_tracker, vfetch0_stride_dwords, vfetch0_offset_dwords)
            : FastClearRemapMode::kNone;

    // Bind VS & PS textures BEFORE opening/continuing render pass (critical for fullscreen
    // post-FX).
    if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
      BindTexturesBeforeRenderPassLocked(regs);
    }
    if (active_vs_rgb_vfetch_count != 0U &&
        context.impl()->TransientViewSlotsRemaining() < active_vs_rgb_vfetch_count + 64U) {
      (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (!EnsureFrameActiveLocked()) {
        return false;
      }
      if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
        BindTexturesBeforeRenderPassLocked(regs);
      }
    }

    if (active_render_encoder != nil &&
        barrier_tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kGuestRam,
                                                       GpuStage::kMesh | GpuStage::kFragment,
                                                       /*aliased_read=*/false)) {
      EndRenderEncoderLocked();
    }

    if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false, fast_clear_remap, &info)) {
      return false;
    }

    RenderPipelineKey key =
        BuildRenderPipelineKeyLocked(regs, /*raster_enabled=*/true, /*rov_mode=*/active_pass_is_rov,
                                     /*ps_point_sprite_coord_input=*/is_point);
    id<MTLRenderPipelineState> pso = nil;
    if (last_guest_mesh_pso != nil && key == last_guest_mesh_key) {
      pso = last_guest_mesh_pso;
    } else {
      const RenderPipelineLookupResult pso_res = pipeline_cache.GetOrCreateGuestMeshPipeline(key);
      if (!pso_res.ok) {
        return false;
      }
      pso = LookupPipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
      if (pso == nil) {
        return false;
      }
      last_guest_mesh_key = key;
      last_guest_mesh_pso = pso;
    }

    const std::uint32_t dirty_flags = regs.ConsumeDirtyFlags();

    if (active_vs_rgb_vfetch_count != 0U) {
      BindRgbVFetchTextureBuffersLocked(regs, &info);
    }

    const auto flush_and_restore_mesh_state = [&]() -> bool {
      constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
      (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (!EnsureFrameActiveLocked()) {
        return false;
      }
      if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
        BindTexturesBeforeRenderPassLocked(regs);
      }
      if (active_render_encoder != nil &&
          barrier_tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kGuestRam,
                                                         GpuStage::kMesh | GpuStage::kFragment,
                                                         /*aliased_read=*/false)) {
        EndRenderEncoderLocked();
      }
      if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false, fast_clear_remap, &info)) {
        return false;
      }
      if (key.rov_edram_mode != active_pass_is_rov) {
        key = BuildRenderPipelineKeyLocked(regs, /*raster_enabled=*/true,
                                           /*rov_mode=*/active_pass_is_rov,
                                           /*ps_point_sprite_coord_input=*/is_point);
        const RenderPipelineLookupResult pso_res = pipeline_cache.GetOrCreateGuestMeshPipeline(key);
        if (!pso_res.ok) {
          return false;
        }
        pso = LookupPipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
        if (pso == nil) {
          return false;
        }
        last_guest_mesh_key = key;
        last_guest_mesh_pso = pso;
      }
      regs.MarkAllDirty();
      const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
      if (active_vs_rgb_vfetch_count != 0U) {
        BindRgbVFetchTextureBuffersLocked(regs, &info);
      }
      if (!UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex, fast_clear_remap)) {
        return false;
      }
      ApplyDynamicRenderStateLocked(regs, retry_dirty, fast_clear_remap);
      return true;
    };

    if (!UploadDirtyConstantsLocked(regs, dirty_flags, info.base_vertex, fast_clear_remap)) {
      if (!flush_and_restore_mesh_state()) {
        constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
        XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                       "TryDispatchGuestMeshDrawLocked: constant ring exhausted after flush");
        return false;
      }
    } else {
      ApplyDynamicRenderStateLocked(regs, dirty_flags, fast_clear_remap);
    }

    const bool is_immediate = (info.index_source == IndexSource::kImmediate);
    const std::array<float, 2U> pt_minmax =
        DecodeXenosPointMinMaxRegister(regs.Read(Register::kPaSuPointMinMax));
    ucode::XelloMeshDrawParamsLayout mparams{};
    mparams.primitive_kind =
        is_point ? ucode::mesh_kind_point_list
                 : (is_quad ? ucode::mesh_kind_quad_list : ucode::mesh_kind_rectangle_list);
    mparams.flags =
        (info.is_indexed() ? ucode::mesh_flag_indexed : 0U) |
        ((info.index_format == IndexFormat::kInt32) ? ucode::mesh_flag_index32 : 0U) |
        (reset_enabled ? ucode::mesh_flag_reset_enabled : 0U) |
        (is_immediate ? ucode::mesh_flag_immediate_indices : 0U) |
        (regs.pa_su_sc_mode_cntl().provoking_vtx_last() ? ucode::mesh_flag_provoking_vtx_last : 0U);
    mparams.index_base_bytes =
        is_immediate ? 0U : (info.index_buffer_phys_addr & xello::memory::physical_address_mask);
    mparams.index_endian = is_immediate ? static_cast<std::uint32_t>(Endian::kNone)
                                        : static_cast<std::uint32_t>(info.index_endian);
    mparams.index_count = info.index_count;
    mparams.primitive_count = prim_count;
    mparams.reset_index = reset_index;
    mparams.point_size_px = {(pt_size[0] > 0.0F) ? pt_size[0] : 1.0F,
                             (pt_size[1] > 0.0F) ? pt_size[1] : 1.0F};
    mparams.point_minmax_px = {
        (pt_minmax[0] > 0.0F) ? pt_minmax[0] : 0.0F,
        (pt_minmax[1] >= mparams.point_minmax_px[0]) ? pt_minmax[1] : 4096.0F};
    mparams.viewport_size_px = {
        static_cast<float>(std::max(1.0, last_mtl_viewport.width)),
        static_cast<float>(std::max(1.0, last_mtl_viewport.height)),
    };

    std::uint64_t imm_indices_gpu_addr = (context.GuestRamGpuAddress() != 0U)
                                             ? context.GuestRamGpuAddress()
                                             : context.impl()->constant_ring_gpu_base;
    ConstantRingSlice mp_slice{};
    for (int attempt = 0; attempt < 2; ++attempt) {
      ConstantRingSlice imm_slice{};
      bool ok = true;
      if (is_immediate) {
        const bool is_u32 = (info.index_format == IndexFormat::kInt32);
        const std::size_t raw_bytes =
            static_cast<std::size_t>(info.index_count) * (is_u32 ? 4U : 2U);
        const std::size_t staged_bytes = xello::base::AlignUp(std::max<std::size_t>(raw_bytes, 4U),
                                                              static_cast<std::size_t>(4U));
        imm_slice = context.AllocateConstants(staged_bytes, 16U);
        if (!imm_slice.valid()) {
          ok = false;
        }
      }
      if (ok) {
        mp_slice = context.AllocateConstants(sizeof(ucode::XelloMeshDrawParamsLayout), 256U);
        if (!mp_slice.valid()) {
          ok = false;
        }
      }
      if (ok) {
        if (is_immediate) {
          const bool is_u32 = (info.index_format == IndexFormat::kInt32);
          std::memset(imm_slice.cpu_ptr, 0, imm_slice.size_bytes);
          if (is_u32) {
            auto* dst = static_cast<std::uint32_t*>(imm_slice.cpu_ptr);
            for (std::uint32_t i = 0U; i < info.index_count; ++i) {
              const std::uint32_t raw =
                  (i < info.inline_indices.size()) ? info.inline_indices[i] : 0U;
              dst[i] = GpuEndianSwap32(raw, info.index_endian);
            }
          } else {
            auto* dst = static_cast<std::uint16_t*>(imm_slice.cpu_ptr);
            for (std::uint32_t i = 0U; i < info.index_count; ++i) {
              dst[i] = FetchIndex16FromWords(info.inline_indices, i, info.index_endian);
            }
          }
          imm_indices_gpu_addr = imm_slice.gpu_address;
          indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
        }
        std::memcpy(mp_slice.cpu_ptr, &mparams, sizeof(mparams));
        break;
      }
      if (attempt == 0 && flush_and_restore_mesh_state()) {
        continue;
      }
      constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "TryDispatchGuestMeshDrawLocked: constant ring exhausted for mesh params");
      return false;
    }

    (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                    ResourceDomain::kGuestRam, GpuStage::kMesh);

    id<MTL4ArgumentTable> mesh_tbl = context.impl()->vertex_argument_table;
    [mesh_tbl setAddress:mp_slice.gpu_address atIndex:ucode::mesh_draw_params_buffer_index];
    [mesh_tbl setAddress:imm_indices_gpu_addr atIndex:ucode::mesh_immediate_indices_buffer_index];

    SyncVisibilityResultModeLocked(regs);

    [active_render_encoder setRenderPipelineState:pso];
    if (is_point || !is_quad) {
      // Xbox 360 hardware ignores face culling for D3DPT_RECTLIST / 2D rects & point sprites.
      [active_render_encoder setCullMode:MTLCullModeNone];
    }
    [active_render_encoder setArgumentTable:mesh_tbl atStages:MTLRenderStageMesh];
    [active_render_encoder setArgumentTable:context.impl()->fragment_argument_table
                                   atStages:MTLRenderStageFragment];

    [active_render_encoder
               drawMeshThreadgroups:MTLSizeMake(prim_count, 1, 1)
        threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(ucode::mesh_threads_per_threadgroup, 1, 1)];

    argument_tables_dirty = true;
    last_bound_pso = nil;
    pipeline_dirty = true;
    state_force_rebind = (is_point || !is_quad);
    if (active_pass_is_rov) {
      barrier_tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                  /*resource_aliased=*/true);
    } else {
      barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
      color_dirty_for_readback = true;
    }
    mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
    guest_mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
    if (!is_point) {
      converted_primitive_draws.fetch_add(1U, std::memory_order_relaxed);
    }
    draws_executed.fetch_add(1U, std::memory_order_relaxed);
    frame_has_draws = true;
    RecordDrawForZpdLocked(regs);
    swapped_since_last_draw = false;
    return true;
  }

  // Sprint #11: Helper populating XelloTessDrawParamsLayout + optional staged immediate buffer for
  // guest domain-shader tessellation (graphics MTL4MeshRenderPipelineDescriptor & compute
  // memexport).
  bool BuildGuestTessDrawParamsLocked(const DrawCallInfo& info, TessellationMode tess_mode,
                                      float eff_min, float eff_max, std::uint32_t patch_count,
                                      ucode::XelloTessDrawParamsLayout* out_params,
                                      std::uint64_t* out_imm_gpu_addr) {
    const std::uint32_t patch_topo =
        (info.primitive_type == PrimitiveType::kQuadPatch)
            ? ucode::tess_topo_quad
            : ((info.primitive_type == PrimitiveType::kLinePatch) ? ucode::tess_topo_line
                                                                  : ucode::tess_topo_triangle);
    const bool is_immediate = (info.index_source == IndexSource::kImmediate);
    const bool adaptive_guest_factors = (tess_mode == TessellationMode::kAdaptive) &&
                                        info.is_indexed() &&
                                        (info.index_format == IndexFormat::kInt32);
    // Authentic ATI Xenos R500 patch-indexing classification:
    //   - Adaptive + 32-bit IB: IB carries per-patch float tessellation factors (not indices);
    //     patch_index = patch_id + base_vertex.
    //   - Explicit (major_mode == kExplicit): each patch consumes cp_per_patch control-point
    //     indices (from IB when indexed, or sequential patch_id*cp+k when auto-indexed) in r[1].
    //   - Implicit (major_mode == kImplicit): 1 patch per entry (index_count patches); when
    //     indexed, IB[patch_id] supplies the patch index; QuadPatch passes (QUADID, patch_index).
    const bool cp_indexed_patches =
        !adaptive_guest_factors && (info.major_mode == MajorMode::kExplicit);
    const bool indexed_patch_ids =
        !adaptive_guest_factors && !cp_indexed_patches && info.is_indexed();

    std::uint64_t imm_gpu_addr = (context.GuestRamGpuAddress() != 0U)
                                     ? context.GuestRamGpuAddress()
                                     : context.impl()->constant_ring_gpu_base;
    if (is_immediate && info.index_count > 0U) {
      const bool is_u32 = (info.index_format == IndexFormat::kInt32);
      const std::size_t raw_bytes = static_cast<std::size_t>(info.index_count) * (is_u32 ? 4U : 2U);
      const std::size_t staged_bytes =
          xello::base::AlignUp(std::max<std::size_t>(raw_bytes, 4U), static_cast<std::size_t>(4U));
      const ConstantRingSlice imm_slice = context.AllocateConstants(staged_bytes, 16U);
      if (!imm_slice.valid()) {
        return false;
      }
      std::memset(imm_slice.cpu_ptr, 0, staged_bytes);
      if (is_u32) {
        auto* dst = static_cast<std::uint32_t*>(imm_slice.cpu_ptr);
        for (std::uint32_t i = 0U; i < info.index_count; ++i) {
          const std::uint32_t raw = (i < info.inline_indices.size()) ? info.inline_indices[i] : 0U;
          dst[i] = GpuEndianSwap32(raw, info.index_endian);
        }
      } else {
        auto* dst = static_cast<std::uint16_t*>(imm_slice.cpu_ptr);
        for (std::uint32_t i = 0U; i < info.index_count; ++i) {
          dst[i] = FetchIndex16FromWords(info.inline_indices, i, info.index_endian);
        }
      }
      imm_gpu_addr = imm_slice.gpu_address;
    }

    std::uint32_t adaptive_stride_floats = 6U;
    if (adaptive_guest_factors) {
      if (info.primitive_type == PrimitiveType::kLinePatch) {
        adaptive_stride_floats = (info.index_count >= patch_count * 2U) ? 2U : 1U;
      } else if (info.primitive_type == PrimitiveType::kQuadPatch) {
        adaptive_stride_floats = (info.index_count >= patch_count * 6U) ? 6U : 4U;
      } else {
        adaptive_stride_floats = (info.index_count >= patch_count * 6U) ? 6U : 3U;
      }
    }

    ucode::XelloTessDrawParamsLayout tp{};
    tp.patch_topology = patch_topo;
    tp.tess_mode = static_cast<std::uint32_t>(tess_mode);
    tp.patch_count = patch_count;
    tp.flags = (info.is_indexed() ? ucode::tess_flag_indexed : 0U) |
               ((info.index_format == IndexFormat::kInt32) ? ucode::tess_flag_index32 : 0U) |
               (adaptive_guest_factors ? ucode::tess_flag_adaptive_guest_factors : 0U) |
               (is_immediate ? ucode::tess_flag_immediate_data : 0U) |
               (indexed_patch_ids ? ucode::tess_flag_patch_index_from_ib : 0U) |
               (cp_indexed_patches ? ucode::tess_flag_cp_indexed_patches : 0U);
    tp.index_base_bytes =
        is_immediate ? 0U : (info.index_buffer_phys_addr & xello::memory::physical_address_mask);
    tp.index_endian = is_immediate ? static_cast<std::uint32_t>(Endian::kNone)
                                   : static_cast<std::uint32_t>(info.index_endian);
    tp.index_count = info.index_count;
    tp.base_vertex = info.base_vertex;
    tp.min_tess_level = eff_min;
    tp.max_tess_level = eff_max;
    tp.uniform_tess_level = eff_max;
    tp.adaptive_factors_stride_floats = adaptive_stride_floats;
    tp.edge_factors = {eff_max, eff_max, eff_max, eff_max};
    tp.inside_factor_u = eff_max;
    tp.inside_factor_v = eff_max;
    tp.adaptive_factors_base_bytes = tp.index_base_bytes;
    tp.adaptive_factors_endian = tp.index_endian;

    *out_params = tp;
    *out_imm_gpu_addr = imm_gpu_addr;
    return true;
  }

  // Sprint #11: Executes the guest's translated domain VS (`xenos_domain_eval` via
  // `xenos_tess_object_main` + `xenos_tess_{tri,line}_mesh_main`) and guest's translated PS
  // (all 16 StageInOut interpolators, Tier-A and Tier-B ROV) on MTL4MeshRenderPipelineDescriptor.
  bool TryDispatchGuestTessMeshDrawLocked(const DrawCallInfo& info, RegisterFile& regs,
                                          TessellationMode tess_mode, float eff_min, float eff_max,
                                          std::uint32_t patch_count) {
    const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
    if (active_vs_hash == 0U || edram_mode == EdramMode::kNop) {
      return false;
    }
    if (active_ps_hash == 0U && edram_mode != EdramMode::kDepthOnly) {
      return false;
    }
    if (regs.rb_color_mask().raw == 0U && !IsDepthStencilActive(regs) &&
        !active_vs_uses_memexport && !active_ps_uses_memexport && !viz_query_active &&
        !zpd_counting_active) {
      return true;
    }

    if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
      BindTexturesBeforeRenderPassLocked(regs);
    }
    if (active_vs_rgb_vfetch_count != 0U &&
        context.impl()->TransientViewSlotsRemaining() < active_vs_rgb_vfetch_count + 64U) {
      (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (!EnsureFrameActiveLocked()) {
        return false;
      }
      if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
        BindTexturesBeforeRenderPassLocked(regs);
      }
    }

    if (active_render_encoder != nil &&
        barrier_tracker.NeedsRenderEncoderSplitForRead(
            ResourceDomain::kGuestRam, GpuStage::kObject | GpuStage::kMesh | GpuStage::kFragment,
            /*aliased_read=*/false)) {
      EndRenderEncoderLocked();
    }

    if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false, FastClearRemapMode::kNone,
                                   &info)) {
      return false;
    }

    const bool is_line_patch = (info.primitive_type == PrimitiveType::kLinePatch);
    RenderPipelineKey key = BuildRenderPipelineKeyLocked(regs, /*raster_enabled=*/true,
                                                         /*rov_mode=*/active_pass_is_rov);
    id<MTLRenderPipelineState> pso = nil;
    if (last_guest_tess_pso != nil && last_guest_tess_is_line == is_line_patch &&
        key == last_guest_tess_key) {
      pso = last_guest_tess_pso;
    } else {
      const RenderPipelineLookupResult pso_res =
          pipeline_cache.GetOrCreateGuestTessPipeline(key, is_line_patch);
      if (!pso_res.ok) {
        return false;
      }
      pso = LookupPipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
      if (pso == nil) {
        return false;
      }
      last_guest_tess_key = key;
      last_guest_tess_is_line = is_line_patch;
      last_guest_tess_pso = pso;
    }

    const std::uint32_t dirty_flags = regs.ConsumeDirtyFlags();

    if (active_vs_rgb_vfetch_count != 0U) {
      BindRgbVFetchTextureBuffersLocked(regs, /*draw_info=*/nullptr);
    }

    const auto flush_and_restore_tess_mesh_state = [&]() -> bool {
      constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
      (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (!EnsureFrameActiveLocked()) {
        return false;
      }
      if ((active_vs_texture_mask | active_ps_texture_mask) != 0U) {
        BindTexturesBeforeRenderPassLocked(regs);
      }
      if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false, FastClearRemapMode::kNone,
                                     &info)) {
        return false;
      }
      if (key.rov_edram_mode != active_pass_is_rov) {
        key = BuildRenderPipelineKeyLocked(regs, /*raster_enabled=*/true,
                                           /*rov_mode=*/active_pass_is_rov);
        const RenderPipelineLookupResult pso_res =
            pipeline_cache.GetOrCreateGuestTessPipeline(key, is_line_patch);
        if (!pso_res.ok) {
          return false;
        }
        pso = LookupPipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
        if (pso == nil) {
          return false;
        }
        last_guest_tess_key = key;
        last_guest_tess_is_line = is_line_patch;
        last_guest_tess_pso = pso;
      }
      regs.MarkAllDirty();
      const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
      if (active_vs_rgb_vfetch_count != 0U) {
        BindRgbVFetchTextureBuffersLocked(regs, /*draw_info=*/nullptr);
      }
      if (!UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex)) {
        return false;
      }
      ApplyDynamicRenderStateLocked(regs, retry_dirty);
      return true;
    };

    if (!UploadDirtyConstantsLocked(regs, dirty_flags, info.base_vertex)) {
      if (!flush_and_restore_tess_mesh_state()) {
        constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
        XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                       "TryDispatchGuestTessMeshDrawLocked: constant ring exhausted after flush");
        return false;
      }
    } else {
      ApplyDynamicRenderStateLocked(regs, dirty_flags);
    }

    ucode::XelloTessDrawParamsLayout tp{};
    std::uint64_t imm_gpu_addr = 0U;
    ConstantRingSlice tp_slice{};
    for (int attempt = 0; attempt < 2; ++attempt) {
      const bool built = BuildGuestTessDrawParamsLocked(info, tess_mode, eff_min, eff_max,
                                                        patch_count, &tp, &imm_gpu_addr);
      if (built) {
        tp_slice = context.AllocateConstants(sizeof(ucode::XelloTessDrawParamsLayout), 256U);
      }
      if (built && tp_slice.valid()) {
        if (info.index_source == IndexSource::kImmediate && info.index_count > 0U) {
          indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
        }
        std::memcpy(tp_slice.cpu_ptr, &tp, sizeof(tp));
        break;
      }
      if (attempt == 0 && flush_and_restore_tess_mesh_state()) {
        continue;
      }
      constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "TryDispatchGuestTessMeshDrawLocked: constant ring exhausted for tess params");
      return false;
    }

    (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                    ResourceDomain::kGuestRam, GpuStage::kObject | GpuStage::kMesh);

    id<MTL4ArgumentTable> mesh_tbl = context.impl()->vertex_argument_table;
    [mesh_tbl setAddress:tp_slice.gpu_address atIndex:ucode::tess_draw_params_buffer_index];
    [mesh_tbl setAddress:imm_gpu_addr atIndex:ucode::tess_immediate_buffer_index];

    SyncVisibilityResultModeLocked(regs);

    [active_render_encoder setRenderPipelineState:pso];
    [active_render_encoder setArgumentTable:mesh_tbl
                                   atStages:(MTLRenderStageObject | MTLRenderStageMesh)];
    [active_render_encoder setArgumentTable:context.impl()->fragment_argument_table
                                   atStages:MTLRenderStageFragment];

    [active_render_encoder
               drawMeshThreadgroups:MTLSizeMake(patch_count, 1, 1)
        threadsPerObjectThreadgroup:MTLSizeMake(ucode::tess_object_threads_per_threadgroup, 1, 1)
          threadsPerMeshThreadgroup:MTLSizeMake(ucode::tess_mesh_threads_per_threadgroup, 1, 1)];

    if (active_vs_uses_memexport || active_ps_uses_memexport) {
      const GpuStage writer_stage =
          active_ps_uses_memexport ? (GpuStage::kMesh | GpuStage::kFragment) : GpuStage::kMesh;
      barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, writer_stage,
                                  /*resource_aliased=*/true);
      const BarrierRecord prod_bar = barrier_tracker.PlanProducerBarrier(
          ResourceDomain::kGuestRam, writer_stage,
          GpuStage::kVertex | GpuStage::kObject | GpuStage::kMesh | GpuStage::kFragment |
              GpuStage::kDispatch | GpuStage::kBlit,
          BarrierVisibility::kDeviceAndAlias);
      EmitBarrierOnEncoder(active_render_encoder, prod_bar);
      MarkMemExportDirtyPagesLocked();
      memexport_draws.fetch_add(1U, std::memory_order_relaxed);
      memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
      frame_has_memexport = true;
      frame_has_gpu_memory_writes = true;
    }

    argument_tables_dirty = true;
    last_bound_pso = nil;
    pipeline_dirty = true;
    if (active_pass_is_rov) {
      barrier_tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                  /*resource_aliased=*/true);
    } else {
      barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
      color_dirty_for_readback = true;
    }
    tess_draws.fetch_add(1U, std::memory_order_relaxed);
    mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
    guest_mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
    draws_executed.fetch_add(1U, std::memory_order_relaxed);
    frame_has_draws = true;
    RecordDrawForZpdLocked(regs);
    swapped_since_last_draw = false;
    return true;
  }

  // Sprint #11: Executes the guest's translated domain VS (`xenos_domain_eval`) inside a 2D
  // MTL4ComputeCommandEncoder kernel (`xenos_tess_memexport_main`) for EdramMode::kNop
  // tessellation + memexport draws (supporting Discrete, Continuous, and Adaptive guest factors).
  bool TryDispatchGuestTessComputeDrawLocked(const DrawCallInfo& info, RegisterFile& regs,
                                             TessellationMode tess_mode, float eff_min,
                                             float eff_max, std::uint32_t patch_count) {
    if (active_vs_hash == 0U || !active_vs_uses_memexport || !context.HasGuestRamBuffer()) {
      return false;
    }

    const ComputePipelineLookupResult pso_res =
        pipeline_cache.GetOrCreateGuestTessComputePipeline(active_vs_hash);
    if (!pso_res.ok) {
      return false;
    }
    id<MTLComputePipelineState> comp_pso =
        LookupComputePipelineStateObject(pipeline_cache, pso_res.pipeline_handle);
    if (comp_pso == nil) {
      return false;
    }

    EndRenderEncoderLocked();
    if (!EnsureFrameActiveLocked()) {
      return false;
    }

    if (active_vs_texture_mask != 0U) {
      BindTexturesBeforeRenderPassLocked(regs, /*also_bind_compute=*/true);
    }
    if (active_vs_rgb_vfetch_count != 0U) {
      BindRgbVFetchTextureBuffersLocked(regs, /*draw_info=*/nullptr, /*also_bind_compute=*/true);
    }

    PopulateSystemConstants(regs, info.base_vertex, edram_rt_width, edram_rt_height,
                            GetConfiguredHalfPixelOffset(), &cached_sys_layout);
    const auto vs_raw = regs.VsConstantsRaw();
    PackFetchConstants(regs, &cached_fetch_layout);
    PopulateMemExportStreamsLocked(regs, &cached_fetch_layout);

    ConstantRingSlice sys_slice{};
    ConstantRingSlice vs_slice{};
    ConstantRingSlice fetch_slice{};
    ConstantRingSlice tp_slice{};
    ucode::XelloTessDrawParamsLayout tp{};
    std::uint64_t imm_gpu_addr = 0U;
    for (int attempt = 0; attempt < 2; ++attempt) {
      sys_slice = context.AllocateConstants(sizeof(ucode::XelloSystemConstantsLayout), 256U);
      vs_slice = context.AllocateConstants(vs_raw.size_bytes(), 256U);
      fetch_slice = context.AllocateConstants(sizeof(ucode::XelloFetchConstantsLayout), 256U);
      bool built = false;
      if (sys_slice.valid() && vs_slice.valid() && fetch_slice.valid()) {
        built = BuildGuestTessDrawParamsLocked(info, tess_mode, eff_min, eff_max, patch_count, &tp,
                                               &imm_gpu_addr);
        if (built) {
          tp_slice = context.AllocateConstants(sizeof(ucode::XelloTessDrawParamsLayout), 256U);
        }
      }
      if (sys_slice.valid() && vs_slice.valid() && fetch_slice.valid() && built &&
          tp_slice.valid()) {
        if (info.index_source == IndexSource::kImmediate && info.index_count > 0U) {
          indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
        }
        std::memcpy(sys_slice.cpu_ptr, &cached_sys_layout, sizeof(cached_sys_layout));
        std::memcpy(vs_slice.cpu_ptr, vs_raw.data(), vs_raw.size_bytes());
        std::memcpy(fetch_slice.cpu_ptr, &cached_fetch_layout, sizeof(cached_fetch_layout));
        std::memcpy(tp_slice.cpu_ptr, &tp, sizeof(tp));
        break;
      }
      if (attempt == 0) {
        constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
        (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
        if (EnsureFrameActiveLocked()) {
          if (active_vs_texture_mask != 0U) {
            BindTexturesBeforeRenderPassLocked(regs, /*also_bind_compute=*/true);
          }
          if (active_vs_rgb_vfetch_count != 0U) {
            BindRgbVFetchTextureBuffersLocked(regs, /*draw_info=*/nullptr,
                                              /*also_bind_compute=*/true);
          }
          continue;
        }
      }
      constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "TryDispatchGuestTessComputeDrawLocked: constant ring exhausted after flush");
      return false;
    }

    const std::uint32_t max_segs = ComputeTessFactor(eff_max, tess_mode, eff_min, eff_max).segments;
    std::uint32_t max_verts_per_patch = max_segs + 1U;
    if (info.primitive_type == PrimitiveType::kTrianglePatch) {
      max_verts_per_patch = ((max_segs + 1U) * (max_segs + 2U)) / 2U;
    } else if (info.primitive_type == PrimitiveType::kQuadPatch) {
      max_verts_per_patch = (max_segs + 1U) * (max_segs + 1U);
    }
    if (max_verts_per_patch == 0U || patch_count == 0U) {
      return true;
    }

    id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
    id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
    if (comp_enc == nil) {
      return false;
    }
    comp_enc.label = @"Xello-GuestTessComputeMemExport";

    barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
    (void)EmitReadBarriersOnEncoder(comp_enc, &barrier_tracker, ResourceDomain::kGuestRam,
                                    GpuStage::kDispatch, /*aliased_read=*/true);

    id<MTL4ArgumentTable> comp_tbl = context.impl()->compute_argument_table;
    [comp_tbl setAddress:sys_slice.gpu_address atIndex:ucode::system_constants_buffer_index];
    [comp_tbl setAddress:vs_slice.gpu_address atIndex:ucode::float_constants_buffer_index];
    [comp_tbl setAddress:fetch_slice.gpu_address atIndex:ucode::fetch_constants_buffer_index];
    [comp_tbl setAddress:context.GuestRamGpuAddress() atIndex:ucode::guest_ram_buffer_index];
    [comp_tbl setAddress:tp_slice.gpu_address atIndex:ucode::tess_draw_params_buffer_index];
    [comp_tbl setAddress:imm_gpu_addr atIndex:ucode::tess_immediate_buffer_index];

    [comp_enc setArgumentTable:comp_tbl];
    [comp_enc setComputePipelineState:comp_pso];
    const auto tg_x = std::min<NSUInteger>({static_cast<NSUInteger>(max_verts_per_patch), 64U,
                                            comp_pso.maxTotalThreadsPerThreadgroup});
    [comp_enc dispatchThreads:MTLSizeMake(max_verts_per_patch, patch_count, 1)
        threadsPerThreadgroup:MTLSizeMake(std::max<NSUInteger>(1U, tg_x), 1, 1)];

    barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                                /*resource_aliased=*/true);
    const BarrierRecord prod_bar = barrier_tracker.PlanProducerBarrier(
        ResourceDomain::kGuestRam, GpuStage::kDispatch,
        GpuStage::kVertex | GpuStage::kObject | GpuStage::kMesh | GpuStage::kFragment |
            GpuStage::kDispatch | GpuStage::kBlit,
        BarrierVisibility::kDeviceAndAlias);
    EmitBarrierOnEncoder(comp_enc, prod_bar);
    [comp_enc endEncoding];
    barrier_tracker.EndEncoder();

    MarkMemExportDirtyPagesLocked();
    tess_draws.fetch_add(1U, std::memory_order_relaxed);
    memexport_draws.fetch_add(1U, std::memory_order_relaxed);
    memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
    draws_executed.fetch_add(1U, std::memory_order_relaxed);
    frame_has_draws = true;
    frame_has_memexport = true;
    frame_has_gpu_memory_writes = true;
    swapped_since_last_draw = false;
    return true;
  }

  bool TryDispatchMeshOrTessDrawLocked(const DrawCallInfo& info, RegisterFile& regs) {
    if (!config.enable_mesh_pipelines || !mesh_pipeline_manager.IsInitialized()) {
      return false;
    }

    const bool is_tess = IsTessPatchPrimitive(info.primitive_type);
    const bool is_rect_quad = IsRectOrQuadPrimitive(info.primitive_type);
    const bool is_point = (info.primitive_type == PrimitiveType::kPointList);

    if (!is_tess && !is_rect_quad && !is_point) {
      return false;
    }

    const VertexFetchConstant vfc0 = regs.GetVertexFetchConstant(0U);
    std::uint32_t vb_phys = 0U;
    if (!CommandProcessor::NormalizePhysicalAddress(vfc0.address(), &vb_phys)) {
      vb_phys = vfc0.address() & xello::memory::physical_address_mask;
    }

    const bool reset_enabled = (regs.pa_su_sc_mode_cntl().raw & (1U << 21U)) != 0U;
    const std::uint32_t reset_index = regs.Read(Register::kVgtMultiPrimIbResetIndx);

    if (is_tess) {
      if (IsFaceCullableTopology(info.primitive_type) &&
          regs.pa_su_sc_mode_cntl().cull_mode() == CullMode::kFrontAndBack &&
          !active_vs_uses_memexport) {
        front_and_back_culled_draws.fetch_add(1U, std::memory_order_relaxed);
        return true;
      }
      const std::uint32_t hos_cntl = regs.Read(Register::kVgtHosCntl);
      const TessellationMode tess_mode = DecodeVgtHosTessMode(hos_cntl);
      const auto min_lvl = std::bit_cast<float>(regs.Read(Register::kVgtHosMinTessLevel));
      const auto max_lvl = std::bit_cast<float>(regs.Read(Register::kVgtHosMaxTessLevel));
      const float eff_min = (std::isfinite(min_lvl) && min_lvl >= 1.0F) ? min_lvl : 1.0F;
      const float eff_max = (std::isfinite(max_lvl) && max_lvl >= eff_min) ? max_lvl : 16.0F;

      const std::uint32_t cp_per_patch =
          (info.primitive_type == PrimitiveType::kQuadPatch)
              ? 4U
              : ((info.primitive_type == PrimitiveType::kLinePatch) ? 2U : 3U);
      const bool adaptive_guest_factors = (tess_mode == TessellationMode::kAdaptive) &&
                                          info.is_indexed() &&
                                          (info.index_format == IndexFormat::kInt32);
      const bool implicit_patch_count =
          (info.major_mode == MajorMode::kImplicit) && !adaptive_guest_factors;
      const std::uint32_t patch_count =
          implicit_patch_count ? std::max<std::uint32_t>(1U, info.index_count)
                               : std::max<std::uint32_t>(1U, info.index_count / cp_per_patch);

      const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
      if (edram_mode == EdramMode::kNop) {
        // Sprint #11: Prefer executing the guest's translated domain VS (`xenos_domain_eval`) on
        // MTL4ComputeCommandEncoder whenever a guest memexport VS is active; fall back cleanly to
        // MeshPipelineManager (`kLinear`) only when no guest memexport VS is bound.
        if (active_vs_hash != 0U && active_vs_uses_memexport &&
            TryDispatchGuestTessComputeDrawLocked(info, regs, tess_mode, eff_min, eff_max,
                                                  patch_count)) {
          return true;
        }
      } else if (active_vs_hash != 0U &&
                 (active_ps_hash != 0U || edram_mode == EdramMode::kDepthOnly)) {
        // Sprint #11: Prefer executing the guest's translated domain VS (`xenos_domain_eval`) +
        // guest's translated PS (all 16 StageInOut interpolators, Tier-A and Tier-B ROV) on
        // MTL4MeshRenderPipelineDescriptor; fall back to kLinear only when no guest VS is active.
        if (TryDispatchGuestTessMeshDrawLocked(info, regs, tess_mode, eff_min, eff_max,
                                               patch_count)) {
          return true;
        }
      }

      TessPatchMeshDrawRequest treq{};
      treq.patch_type = info.primitive_type;
      treq.tess_mode = tess_mode;
      treq.eval_mode = TessellationEvalMode::kLinear;
      treq.vertex_base_bytes = vb_phys;
      treq.vertex_stride_bytes = 32U;
      treq.vertex_endian = vfc0.endian();
      treq.indexed = info.is_indexed();
      treq.index_format = info.index_format;
      treq.index_base_bytes = info.index_buffer_phys_addr & xello::memory::physical_address_mask;
      treq.index_endian = info.index_endian;
      treq.patch_count = patch_count;
      treq.control_points_per_patch = cp_per_patch;
      treq.base_vertex = info.base_vertex;
      treq.min_tess_level = eff_min;
      treq.max_tess_level = eff_max;
      treq.uniform_tess_level = eff_max;
      treq.edge_factors = {eff_max, eff_max, eff_max, eff_max};
      treq.inside_factors = {eff_max, eff_max};
      if (tess_mode == TessellationMode::kAdaptive && info.index_source == IndexSource::kDma &&
          info.index_format == IndexFormat::kInt32) {
        treq.adaptive_factors_from_guest = true;
        treq.adaptive_factors_base_bytes = treq.index_base_bytes;
        treq.adaptive_factors_endian = info.index_endian;
        treq.indexed = false;
      }

      if (edram_mode == EdramMode::kNop) {
        // Rasterization-disabled tessellation -> unified MTL4ComputeCommandEncoder memexport!
        EndRenderEncoderLocked();
        if (!EnsureFrameActiveLocked()) {
          return true;
        }
        PopulateMemExportStreamsLocked(regs, &cached_fetch_layout);
        const auto sc0 = cached_fetch_layout.memexport_streams[0];
        TessMemexportComputeRequest mreq{};
        mreq.patch = treq;
        mreq.memexport_base_bytes = (sc0[0] & 0x07FFFFFFU) << 2U;
        const std::uint32_t exp_stride = (sc0[2] >> 16U) & 0xFFU;
        mreq.memexport_stride_bytes = (exp_stride != 0U) ? (exp_stride * 4U) : 32U;
        mreq.memexport_endian = static_cast<Endian>((sc0[2] >> 6U) & 0x3U);
        mreq.memexport_max_vertices = sc0[1];
        if (mesh_pipeline_manager.EncodeTessMemexportCompute(mreq, &barrier_tracker)) {
          MarkMemExportDirtyPagesLocked();
          tess_draws.fetch_add(1U, std::memory_order_relaxed);
          memexport_draws.fetch_add(1U, std::memory_order_relaxed);
          memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
          draws_executed.fetch_add(1U, std::memory_order_relaxed);
          frame_has_draws = true;
          frame_has_memexport = true;
          frame_has_gpu_memory_writes = true;
        }
        return true;
      }

      // Bind guest PS textures before render pass if a guest PS is active on tessellation.
      if (active_ps_hash != 0U && active_ps_texture_mask != 0U) {
        BindTexturesBeforeRenderPassLocked(regs);
      }

      if (active_render_encoder != nil &&
          barrier_tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kGuestRam,
                                                         GpuStage::kObject | GpuStage::kMesh,
                                                         /*aliased_read=*/false)) {
        EndRenderEncoderLocked();
      }

      if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
        return true;
      }
      const std::uint32_t dirty = regs.ConsumeDirtyFlags();
      ApplyDynamicRenderStateLocked(regs, dirty);
      treq.target.color_format = active_edram_pass.color_formats[0];
      treq.target.sample_count = active_edram_pass.sample_count;
      treq.target.write_mask = regs.rb_color_mask().write_mask(0U);
      treq.target.alpha_to_coverage = regs.rb_color_control().alpha_to_mask_enable();

      // D3D9-GAP-07: Bind guest's translated PS as fragmentFunctionDescriptor on tessellation
      // when active and compatible with tess_patch_mesh's interp0..3 outputs.
      ResolvedGuestFragmentFunction guest_ps{};
      if (active_ps_hash != 0U) {
        const SqProgramCntl prog = regs.sq_program_cntl();
        const ucode::InterpolatorQualifierMasks interp_q =
            ucode::ComputeInterpolatorQualifierMasks(regs);
        guest_ps = LookupGuestFragmentFunctionInternal(
            pipeline_cache, active_ps_hash, prog.param_gen(),
            static_cast<std::uint8_t>(regs.sq_context_misc().param_gen_pos()), interp_q.flat_mask,
            interp_q.centroid_mask);
        if (guest_ps.valid && (guest_ps.interpolator_mask & ~0x000FU) == 0U) {
          bool constants_ok = UploadDirtyConstantsLocked(regs, dirty, info.base_vertex);
          if (!constants_ok) {
            constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
            (void)FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
            if (EnsureFrameActiveLocked()) {
              if (active_ps_texture_mask != 0U) {
                BindTexturesBeforeRenderPassLocked(regs);
              }
              if (EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
                regs.MarkAllDirty();
                const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
                ApplyDynamicRenderStateLocked(regs, retry_dirty);
                constants_ok = UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex);
              }
            }
            if (!constants_ok) {
              constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
              XELLO_LOG_WARN(
                  xello::base::LogCategory::kGpu,
                  "TryDispatchMeshOrTessDrawLocked: constant ring exhausted for fallback guest PS");
              return true;
            }
          }
          treq.target.guest_ps_hash = active_ps_hash;
          treq.target.guest_ps_library = (__bridge void*)guest_ps.library;
          treq.target.guest_ps_entry_name = guest_ps.entry_point_name.data();
        }
      }

      if (mesh_pipeline_manager.EncodeTessPatchMeshDraw((__bridge void*)active_render_encoder, treq,
                                                        &barrier_tracker)) {
        argument_tables_dirty = true;
        last_bound_pso = nil;
        state_force_rebind = true;
        barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
        tess_draws.fetch_add(1U, std::memory_order_relaxed);
        mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
        if (treq.target.guest_ps_hash != 0U) {
          guest_mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
        }
        draws_executed.fetch_add(1U, std::memory_order_relaxed);
        frame_has_draws = true;
        RecordDrawForZpdLocked(regs);
        color_dirty_for_readback = true;
        swapped_since_last_draw = false;
      }
      return true;
    }

    // Check sized kPointList eligibility first (1px point lists go through regular vertex path).
    const std::array<float, 2U> pt_size =
        DecodeXenosPointSizeRegister(regs.Read(Register::kPaSuPointSize));
    if (is_point) {
      const bool is_sized_point =
          (pt_size[0] > 1.0F || pt_size[1] > 1.0F || active_vs_writes_point_size);
      if (!is_sized_point) {
        return false;
      }
    }

    // D3D9-GAP-07: Prefer executing the guest's actual translated VS & PS on
    // MTL4MeshRenderPipelineDescriptor whenever guest shaders are loaded (works for arbitrary
    // vfetch slots/strides, textures, alpha test, stencil, and all 16 interpolators!).
    if (active_vs_hash != 0U && active_ps_hash != 0U) {
      const bool is_quad = (info.primitive_type == PrimitiveType::kQuadList);
      if (TryDispatchGuestMeshDrawLocked(info, regs, is_quad, is_point, pt_size, reset_enabled,
                                         reset_index)) {
        return true;
      }
    }

    // Synthetic unit-test fallback (when no guest shaders are loaded): requires vfc0 32B layout.
    if (active_pass_is_rov || !active_vs_rgb_vfetch_bindings.empty() ||
        info.index_source == IndexSource::kImmediate || active_vs_uses_memexport ||
        active_ps_uses_memexport || vfc0.size_dwords() == 0U) {
      return false;
    }

    if (is_rect_quad) {
      if (active_render_encoder != nil &&
          barrier_tracker.NeedsRenderEncoderSplitForRead(ResourceDomain::kGuestRam,
                                                         GpuStage::kObject | GpuStage::kMesh,
                                                         /*aliased_read=*/false)) {
        EndRenderEncoderLocked();
      }

      if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
        return false;
      }
      const std::uint32_t dirty = regs.ConsumeDirtyFlags();
      ApplyDynamicRenderStateLocked(regs, dirty);

      RectQuadMeshDrawRequest rreq{};
      rreq.primitive_type = info.primitive_type;
      rreq.vertex_base_bytes = vb_phys;
      rreq.vertex_stride_bytes = 32U;
      rreq.vertex_endian = vfc0.endian();
      rreq.indexed = info.is_indexed();
      rreq.index_format = info.index_format;
      rreq.index_base_bytes = info.index_buffer_phys_addr & xello::memory::physical_address_mask;
      rreq.index_endian = info.index_endian;
      rreq.index_count = info.index_count;
      rreq.base_vertex = info.base_vertex;
      rreq.reset_enabled = reset_enabled;
      rreq.reset_index = reset_index;
      rreq.provoking_vtx_last = regs.pa_su_sc_mode_cntl().provoking_vtx_last();
      rreq.viewport_width = static_cast<float>(active_pass_canvas_width);
      rreq.viewport_height = static_cast<float>(active_pass_canvas_height);
      rreq.target.color_format = active_edram_pass.color_formats[0];
      rreq.target.sample_count = active_edram_pass.sample_count;
      rreq.target.write_mask = regs.rb_color_mask().write_mask(0U);

      if (mesh_pipeline_manager.EncodeRectQuadMeshDraw((__bridge void*)active_render_encoder, rreq,
                                                       &barrier_tracker)) {
        argument_tables_dirty = true;
        last_bound_pso = nil;
        state_force_rebind = true;
        barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
        mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
        converted_primitive_draws.fetch_add(1U, std::memory_order_relaxed);
        draws_executed.fetch_add(1U, std::memory_order_relaxed);
        frame_has_draws = true;
        RecordDrawForZpdLocked(regs);
        color_dirty_for_readback = true;
        swapped_since_last_draw = false;
        return true;
      }
      return false;
    }

    if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
      return false;
    }
    const std::uint32_t dirty = regs.ConsumeDirtyFlags();
    ApplyDynamicRenderStateLocked(regs, dirty);

    const std::array<float, 2U> pt_minmax =
        DecodeXenosPointMinMaxRegister(regs.Read(Register::kPaSuPointMinMax));
    PointSpriteMeshDrawRequest preq{};
    preq.vertex_base_bytes = vb_phys;
    preq.vertex_stride_bytes = 32U;
    preq.vertex_endian = vfc0.endian();
    preq.indexed = info.is_indexed();
    preq.index_format = info.index_format;
    preq.index_base_bytes = info.index_buffer_phys_addr & xello::memory::physical_address_mask;
    preq.index_endian = info.index_endian;
    preq.point_count = info.index_count;
    preq.base_vertex = info.base_vertex;
    preq.reset_enabled = reset_enabled;
    preq.reset_index = reset_index;
    preq.point_width_px = (pt_size[0] > 0.0F) ? pt_size[0] : 1.0F;
    preq.point_height_px = (pt_size[1] > 0.0F) ? pt_size[1] : 1.0F;
    preq.min_size_px = (pt_minmax[0] > 0.0F) ? pt_minmax[0] : 1.0F;
    preq.max_size_px = (pt_minmax[1] >= preq.min_size_px) ? pt_minmax[1] : 256.0F;
    preq.viewport_width = static_cast<float>(active_pass_canvas_width);
    preq.viewport_height = static_cast<float>(active_pass_canvas_height);
    preq.target.color_format = active_edram_pass.color_formats[0];
    preq.target.sample_count = active_edram_pass.sample_count;
    preq.target.write_mask = regs.rb_color_mask().write_mask(0U);

    if (mesh_pipeline_manager.EncodePointSpriteMeshDraw((__bridge void*)active_render_encoder, preq,
                                                        &barrier_tracker)) {
      argument_tables_dirty = true;
      last_bound_pso = nil;
      state_force_rebind = true;
      barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
      mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
      draws_executed.fetch_add(1U, std::memory_order_relaxed);
      frame_has_draws = true;
      RecordDrawForZpdLocked(regs);
      color_dirty_for_readback = true;
      swapped_since_last_draw = false;
      return true;
    }
    return false;
  }

  void StartVBlankThread() {
    std::scoped_lock lock(vblank_mutex);
    if (vblank_running) {
      return;
    }
    vblank_stop_requested.store(false, std::memory_order_release);
    vblank_running = true;
    // Use interactive GPU QoS (QOS_CLASS_USER_INTERACTIVE) rather than kBackgroundIo
    // (QOS_CLASS_UTILITY, relative_priority -4) so macOS 27 XNU timer coalescing never stretches
    // 16.67 ms VBlank wakeups into ~150 ms periodic hitch windows.
    vblank_thread =
        xello::base::SpawnThread(xello::base::ThreadRole::kGpuCommand, "xello-metal4-vblank",
                                 [this]() { VBlankThreadMain(); });
  }

  void StopVBlankThread() noexcept {
    std::thread to_join;
    {
      std::scoped_lock lock(vblank_mutex);
      if (!vblank_running && !vblank_thread.joinable()) {
        return;
      }
      vblank_stop_requested.store(true, std::memory_order_release);
      to_join = std::move(vblank_thread);
      vblank_running = false;
    }
    if (to_join.joinable()) {
      try {
        to_join.join();
      } catch (const std::system_error& err) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "Metal4GraphicsSystem: failed to join VBlank thread: {}", err.what());
      }
    }
  }

  void VBlankThreadMain() {
    mach_timebase_info_data_t tb{};
    (void)::mach_timebase_info(&tb);
    if (tb.numer == 0U || tb.denom == 0U) {
      tb.numer = 1U;
      tb.denom = 1U;
    }
    const auto ns_to_mach = [tb](std::uint64_t ns) noexcept -> std::uint64_t {
      return static_cast<std::uint64_t>((static_cast<__uint128_t>(ns) * tb.denom) / tb.numer);
    };

    const std::uint32_t interval_us = std::max(config.vblank_interval_us, k_min_vblank_interval_us);
    const std::uint64_t interval_ns = (interval_us == default_vblank_interval_us)
                                          ? 16'666'667ULL
                                          : (static_cast<std::uint64_t>(interval_us) * 1000ULL);
    const std::uint64_t interval_mach = std::max<std::uint64_t>(1ULL, ns_to_mach(interval_ns));
    // Sleep in <= 2 ms mach_wait_until slices so StopVBlankThread() joins cleanly within 2 ms
    // while keeping zero XNU condvar timer coalescing and exact 60.0 Hz phase lock.
    constexpr std::uint64_t k_max_slice_ns = 2'000'000ULL;
    const std::uint64_t max_slice_mach = std::max<std::uint64_t>(1ULL, ns_to_mach(k_max_slice_ns));

    std::uint64_t next_tick_mach = ::mach_absolute_time() + interval_mach;

    for (;;) {
      if (vblank_stop_requested.load(std::memory_order_acquire)) {
        return;
      }

      const std::uint64_t now_mach = ::mach_absolute_time();
      if (next_tick_mach > now_mach) {
        const std::uint64_t remaining = next_tick_mach - now_mach;
        const std::uint64_t wake_mach =
            (remaining > max_slice_mach) ? (now_mach + max_slice_mach) : next_tick_mach;
        (void)::mach_wait_until(wake_mach);
        continue;
      }

      vblank_count.fetch_add(1U, std::memory_order_acq_rel);
      vblank_int_status_pending.store(true, std::memory_order_release);
      VBlankCallback cb;
      {
        std::scoped_lock lock(callback_mutex);
        cb = interrupt_callback;
      }
      if (cb) {
        cb(vblank_interrupt_source, 0U);
      }

      const std::uint64_t after_tick = ::mach_absolute_time();
      next_tick_mach += interval_mach;
      if (after_tick > next_tick_mach + (interval_mach * 2ULL)) {
        next_tick_mach = after_tick + interval_mach;
      }
    }
  }
};

FastClearRemapMode DetectXenos4xMsaaFastClear(const DrawCallInfo& info, const RegisterFile& regs,
                                              std::uint32_t rt_width, std::uint32_t rt_height,
                                              const xello::memory::Memory* memory,
                                              const EdramTileTracker* tile_tracker,
                                              std::uint32_t vfetch0_stride_dwords,
                                              std::uint32_t vfetch0_offset_dwords) noexcept {
  if (info.primitive_type != PrimitiveType::kRectangleList || info.index_count < 3U) {
    return FastClearRemapMode::kNone;
  }
  const RbSurfaceInfo si = regs.rb_surface_info();
  if (si.msaa_samples() != MsaaSamples::k4X) {
    return FastClearRemapMode::kNone;
  }
  const PaClVteCntl vte = regs.pa_cl_vte_cntl();
  if (!vte.vtx_xy_fmt() || vte.vport_x_scale_ena() || vte.vport_y_scale_ena()) {
    return FastClearRemapMode::kNone;
  }
  const ViewportState vp = regs.GetViewport();
  const float vp_w_f = std::abs(vp.x_scale) * 2.0F;
  const float vp_h_f = std::abs(vp.y_scale) * 2.0F;
  if (!std::isfinite(vp_w_f) || !std::isfinite(vp_h_f) || vp_w_f < 64.0F || vp_h_f < 64.0F) {
    return FastClearRemapMode::kNone;
  }
  const auto vp_w = static_cast<std::uint32_t>(std::lround(vp_w_f));
  const auto vp_h = static_cast<std::uint32_t>(std::lround(vp_h_f));
  if (vp_w == 0U || vp_h == 0U || (vp_h & 1U) != 0U) {
    return FastClearRemapMode::kNone;
  }

  // Authentic Xenos 4x-MSAA fast-clear binds surface_pitch = AlignUp(W, 80) / 2 (half the 1x/2x
  // 80-pixel tile width) while keeping PA_CL_VPORT at the full target W x H.
  const std::uint32_t pitch_px = si.surface_pitch();
  const std::uint32_t aligned_vp_w = xello::base::AlignUp(vp_w, 80U);
  if (pitch_px == 0U || ((pitch_px * 2U) != aligned_vp_w && (pitch_px * 2U) != rt_width)) {
    return FastClearRemapMode::kNone;
  }

  bool sc_empty = false;
  const MTLScissorRect sc = ComputeScissorRect(regs, rt_width, rt_height, &sc_empty);
  const std::uint32_t req_sc_w = std::min(rt_width, vp_w);
  const std::uint32_t req_sc_h = std::min(rt_height, vp_h);
  if (sc_empty || sc.width < req_sc_w || sc.height < req_sc_h) {
    return FastClearRemapMode::kNone;
  }

  // Distinguish 2x-MSAA fast-clear ((W/2) x H, 80x8 -> 40x8 px/tile) from 1x-MSAA fast-clear
  // ((W/2) x (H/2), 80x16 -> 40x8 px/tile) by inspecting the 3-vertex screen-space clear rect in
  // guest RAM VF[0] first, then falling back to live EdramTileTracker residency.
  if (memory != nullptr && memory->IsInitialized() &&
      info.index_source == IndexSource::kAutoIndex && info.index_count == 3U) {
    const VertexFetchConstant vfc0 = regs.GetVertexFetchConstant(0U);
    if (vfc0.type() == 3U) {
      std::uint32_t stride_dw = 0U;
      std::uint32_t offset_dw = 0U;
      if (vfetch0_stride_dwords >= 2U && vfetch0_stride_dwords <= 32U) {
        stride_dw = vfetch0_stride_dwords;
        offset_dw = vfetch0_offset_dwords;
      } else if (vfc0.size_dwords() >= 6U && vfc0.size_dwords() <= 96U &&
                 (vfc0.size_dwords() % 3U) == 0U) {
        stride_dw = vfc0.size_dwords() / 3U;
      }

      std::uint32_t vb_phys = 0U;
      if (stride_dw >= 2U && CommandProcessor::NormalizePhysicalAddress(vfc0.address(), &vb_phys) &&
          vb_phys < xello::memory::physical_ram_size) {
        const std::uint64_t base_v =
            static_cast<std::uint64_t>(std::max<std::int32_t>(0, info.base_vertex));
        const std::uint64_t end_bytes = static_cast<std::uint64_t>(vb_phys) +
                                        (((base_v + 2ULL) * static_cast<std::uint64_t>(stride_dw) +
                                          static_cast<std::uint64_t>(offset_dw) + 2ULL) *
                                         4ULL);
        if (end_bytes <= xello::memory::physical_ram_size) {
          const std::uint8_t* vb = memory->TranslatePhysical(vb_phys);
          float min_x = 0.0F;
          float max_x = 0.0F;
          float min_y = 0.0F;
          float max_y = 0.0F;
          bool all_finite = true;
          for (std::uint64_t vi = 0ULL; vi < 3ULL; ++vi) {
            const std::uint64_t byte_off = ((base_v + vi) * static_cast<std::uint64_t>(stride_dw) +
                                            static_cast<std::uint64_t>(offset_dw)) *
                                           4ULL;
            std::uint32_t raw_x = 0U;
            std::uint32_t raw_y = 0U;
            std::memcpy(&raw_x, vb + byte_off, sizeof(raw_x));
            std::memcpy(&raw_y, vb + byte_off + 4ULL, sizeof(raw_y));
            raw_x = GpuEndianSwap32(raw_x, vfc0.endian());
            raw_y = GpuEndianSwap32(raw_y, vfc0.endian());
            float vx = 0.0F;
            float vy = 0.0F;
            std::memcpy(&vx, &raw_x, sizeof(vx));
            std::memcpy(&vy, &raw_y, sizeof(vy));
            if (!std::isfinite(vx) || !std::isfinite(vy) || std::abs(vx) > 16384.0F ||
                std::abs(vy) > 16384.0F) {
              all_finite = false;
              break;
            }
            if (vi == 0ULL) {
              min_x = max_x = vx;
              min_y = max_y = vy;
            } else {
              min_x = std::min(min_x, vx);
              max_x = std::max(max_x, vx);
              min_y = std::min(min_y, vy);
              max_y = std::max(max_y, vy);
            }
          }
          if (all_finite) {
            const float dx = max_x - min_x;
            const float dy = max_y - min_y;
            if (dx >= vp_w_f * 0.40F && dx <= vp_w_f * 0.65F) {
              if (dy > vp_h_f * 0.75F) {
                return FastClearRemapMode::kTo2x;
              }
              if (dy >= vp_h_f * 0.40F && dy <= vp_h_f * 0.65F) {
                return FastClearRemapMode::kTo1x;
              }
            }
          }
        }
      }
    }
  }

  if (tile_tracker != nullptr) {
    const std::uint32_t full_pitch_px = pitch_px * 2U;
    const EdramMode mode = regs.rb_mode_control().edram_mode();
    if (mode != EdramMode::kDepthOnly && mode != EdramMode::kNop &&
        regs.rb_color_mask().write_mask(0U) != 0U) {
      const RbColorInfo c0 = regs.rb_color_info(0U);
      const std::uint32_t c_base = c0.color_base() & (edram_tile_count - 1U);
      const bool c_64bpp = IsColorRenderTargetFormat64Bpp(c0.color_format());
      const std::uint32_t c_tiles_2x =
          EdramSurfacePitchTiles(full_pitch_px, MsaaSamples::k2X, c_64bpp) *
          EdramSurfaceHeightTiles(vp_h, MsaaSamples::k2X, c_64bpp);
      const auto& c_tile = tile_tracker->tile(c_base);
      const bool c_role_match =
          (c_tile.role == TileRole::kColor32 || c_tile.role == TileRole::kColor64);
      if (c_role_match && c_tile.msaa_samples == MsaaSamples::k2X && c_tiles_2x > 0U &&
          (c_base + c_tiles_2x) <= edram_tile_count) {
        return FastClearRemapMode::kTo2x;
      }
    }
    if (IsDepthStencilActive(regs)) {
      const std::uint32_t d_base = regs.rb_depth_info().depth_base() & (edram_tile_count - 1U);
      const std::uint32_t d_tiles_2x =
          EdramSurfacePitchTiles(full_pitch_px, MsaaSamples::k2X, false) *
          EdramSurfaceHeightTiles(vp_h, MsaaSamples::k2X, false);
      const auto& d_tile = tile_tracker->tile(d_base);
      if (d_tile.role == TileRole::kDepthStencil && d_tile.msaa_samples == MsaaSamples::k2X &&
          d_tiles_2x > 0U && (d_base + d_tiles_2x) <= edram_tile_count) {
        return FastClearRemapMode::kTo2x;
      }
    }
  }

  return FastClearRemapMode::kTo1x;
}

FullSurfaceOverwriteKind DetectXenosFullSurfaceOverwrite(
    const DrawCallInfo* info, const RegisterFile& regs, std::uint32_t rt_width,
    std::uint32_t rt_height, MsaaSamples eff_msaa, std::uint32_t eff_pitch_px,
    std::uint32_t eff_edram_h, FastClearRemapMode fast_clear_remap, bool ps_uses_kill,
    const xello::memory::Memory* memory, std::uint32_t vfetch_slot,
    std::uint32_t vfetch_stride_dwords, std::uint32_t vfetch_offset_dwords) noexcept {
  if (eff_pitch_px == 0U || eff_edram_h == 0U || rt_width == 0U || rt_height == 0U) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
  if (edram_mode == EdramMode::kNop) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const RbColorControl cc = regs.rb_color_control();
  const PaSuScModeCntl su_mode = regs.pa_su_sc_mode_cntl();
  if (cc.alpha_test_enable() || cc.alpha_to_mask_enable() ||
      su_mode.cull_mode() == CullMode::kFrontAndBack) {
    return FullSurfaceOverwriteKind::kNone;
  }

  bool sc_empty = false;
  const MTLScissorRect sc = ComputeScissorRect(regs, rt_width, rt_height, &sc_empty);
  if (sc_empty || sc.x != 0U || sc.y != 0U) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const ViewportState vp = regs.GetViewport();
  const float vp_w_f = std::abs(vp.x_scale) * 2.0F;
  const float vp_h_f = std::abs(vp.y_scale) * 2.0F;
  if (!std::isfinite(vp_w_f) || !std::isfinite(vp_h_f) || !std::isfinite(vp.x_offset) ||
      !std::isfinite(vp.y_offset) || vp_w_f < 16.0F || vp_h_f < 16.0F) {
    return FullSurfaceOverwriteKind::kNone;
  }
  const auto vp_w = static_cast<std::uint32_t>(std::lround(vp_w_f));
  const auto vp_h = static_cast<std::uint32_t>(std::lround(vp_h_f));
  const double wx = su_mode.vtx_window_offset_enable()
                        ? static_cast<double>(regs.pa_sc_window_offset().window_x_offset())
                        : 0.0;
  const double wy = su_mode.vtx_window_offset_enable()
                        ? static_cast<double>(regs.pa_sc_window_offset().window_y_offset())
                        : 0.0;
  const double vp_left =
      (static_cast<double>(vp.x_offset) + wx) - static_cast<double>(std::abs(vp.x_scale));
  const double vp_top =
      (static_cast<double>(vp.y_offset) + wy) - static_cast<double>(std::abs(vp.y_scale));
  if (vp_left > 0.5 || vp_top > 0.5) {
    return FullSurfaceOverwriteKind::kNone;
  }

  // Xenos pads surface_pitch up to tile-width multiples (80 px @ 1x/2x, 40 px @ 4x), so logical
  // targets like 768x768 (pitch=800) or 1024x1024 (pitch=1040) align cleanly via AlignUp(vp_w).
  const std::uint32_t tile_w_px = (eff_msaa == MsaaSamples::k4X) ? 40U : 80U;
  if (xello::base::AlignUp(vp_w, tile_w_px) < eff_pitch_px || vp_h < eff_edram_h) {
    return FullSurfaceOverwriteKind::kNone;
  }
  const std::uint32_t req_w = std::min(rt_width, vp_w);
  const std::uint32_t req_h = std::min(rt_height, eff_edram_h);
  if (sc.width < req_w || sc.height < req_h) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const PaClVteCntl vte = regs.pa_cl_vte_cntl();
  const RbDepthControl dc = regs.rb_depth_control();
  const bool depth_active = IsDepthStencilActive(regs);
  const RbBlendControl bc0 = regs.rb_blend_control(0U);
  const bool rt0_opaque_full_write = (edram_mode != EdramMode::kDepthOnly) &&
                                     (regs.rb_color_mask().write_mask(0U) == 0xFU) &&
                                     (bc0.raw == 0U || !bc0.IsBlendEnabled());
  const bool depth_full_write =
      depth_active && dc.z_enable() && dc.z_write_enable() &&
      (!dc.stencil_enable() || (dc.stencil_zpass() == StencilOp::kReplace &&
                                regs.rb_stencil_ref_mask().stencil_write_mask() == 0xFFU));
  const float half_px =
      (regs.pa_su_vtx_cntl().is_d3d_pixel_center() && GetConfiguredHalfPixelOffset()) ? 0.5F : 0.0F;

  // Case 1 & 2: Authentic Xenos 4x-MSAA remapped fast-clear OR 1x/2x-MSAA full-surface
  // screen-space kRectangleList clear.
  const bool is_1x2x_screen_rect_clear =
      (fast_clear_remap == FastClearRemapMode::kNone) && (info != nullptr) &&
      (info->primitive_type == PrimitiveType::kRectangleList) && (info->index_count == 3U) &&
      vte.vtx_xy_fmt() && !vte.vport_x_scale_ena() && !vte.vport_y_scale_ena();
  if (fast_clear_remap != FastClearRemapMode::kNone || is_1x2x_screen_rect_clear) {
    if ((is_1x2x_screen_rect_clear && ps_uses_kill) ||
        (!rt0_opaque_full_write && !depth_full_write)) {
      return FullSurfaceOverwriteKind::kNone;
    }
    const bool z_always_pass = !dc.z_enable() || (dc.z_func() == CompareFunction::kAlways);
    const bool st_always_pass =
        !dc.stencil_enable() || (dc.stencil_func() == CompareFunction::kAlways);
    if (!z_always_pass || !st_always_pass) {
      return FullSurfaceOverwriteKind::kNone;
    }

    const float s_mult_x = (fast_clear_remap != FastClearRemapMode::kNone) ? 2.0F : 1.0F;
    const float s_mult_y = (fast_clear_remap == FastClearRemapMode::kTo1x) ? 2.0F : 1.0F;
    if (info != nullptr && memory != nullptr && memory->IsInitialized()) {
      std::array<Point2D, 6U> pts{};
      const std::uint32_t n = ReadGuestDrawVertices2D(
          *info, regs, memory, vfetch_slot, vfetch_stride_dwords, vfetch_offset_dwords, &pts);
      if (n == 3U) {
        for (std::uint32_t i = 0U; i < 3U; ++i) {
          pts[i].x = (pts[i].x + static_cast<float>(wx) + half_px) * s_mult_x;
          pts[i].y = (pts[i].y + static_cast<float>(wy) + half_px) * s_mult_y;
        }
        if (!VerifyGuestDrawCoversRect2D(
                PrimitiveType::kRectangleList, std::span<const Point2D>(pts.data(), 3U), 0.0F, 0.0F,
                static_cast<float>(req_w), static_cast<float>(req_h), 0.6F)) {
          return FullSurfaceOverwriteKind::kNone;
        }
      } else if (is_1x2x_screen_rect_clear) {
        return FullSurfaceOverwriteKind::kNone;
      }
    } else if (is_1x2x_screen_rect_clear) {
      return FullSurfaceOverwriteKind::kNone;
    }
    return FullSurfaceOverwriteKind::kScreenSpaceClear;
  }

  // Case 3: Fullscreen opaque post-FX quad/triangle overwrite (no depth/stencil, no blend,
  // write_mask == 0xF, no PS kill/discard, verified 100% NDC or screen-space vertex coverage).
  if (info == nullptr || memory == nullptr || !memory->IsInitialized() || depth_active ||
      ps_uses_kill || !rt0_opaque_full_write) {
    return FullSurfaceOverwriteKind::kNone;
  }
  const bool eligible_postfx_prim =
      (info->primitive_type == PrimitiveType::kTriangleStrip && info->index_count == 4U) ||
      (info->primitive_type == PrimitiveType::kQuadList && info->index_count == 4U) ||
      (info->primitive_type == PrimitiveType::kTriangleList &&
       (info->index_count == 3U || info->index_count == 6U));
  if (!eligible_postfx_prim) {
    return FullSurfaceOverwriteKind::kNone;
  }

  std::array<Point2D, 6U> pts{};
  const std::uint32_t n = ReadGuestDrawVertices2D(*info, regs, memory, vfetch_slot,
                                                  vfetch_stride_dwords, vfetch_offset_dwords, &pts);
  if (n != info->index_count) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const bool ndc_pipeline = vte.vport_x_scale_ena() && vte.vport_y_scale_ena() && !vte.vtx_xy_fmt();
  if (ndc_pipeline) {
    if (!VerifyGuestDrawCoversRect2D(info->primitive_type, std::span<const Point2D>(pts.data(), n),
                                     -1.0F, -1.0F, 1.0F, 1.0F, 0.01F)) {
      return FullSurfaceOverwriteKind::kNone;
    }
  } else {
    for (std::uint32_t i = 0U; i < n; ++i) {
      pts[i].x = pts[i].x + static_cast<float>(wx) + half_px;
      pts[i].y = pts[i].y + static_cast<float>(wy) + half_px;
    }
    if (!VerifyGuestDrawCoversRect2D(info->primitive_type, std::span<const Point2D>(pts.data(), n),
                                     0.0F, 0.0F, static_cast<float>(req_w),
                                     static_cast<float>(req_h), 0.6F)) {
      return FullSurfaceOverwriteKind::kNone;
    }
  }
  return FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx;
}

Metal4GraphicsSystem::Metal4GraphicsSystem(Metal4GraphicsConfig config)
    : impl_(std::make_unique<Impl>()) {
  EnsureEdramModeCacheRegistered();
  RegisterReadbackModeCVar();
  RegisterHalfPixelOffsetCVar();
  RegisterResolutionScaleCVar();
  RegisterShaderCacheCVars();
  RegisterTextureCacheCVars();
  RegisterMetalFxCVars();
  impl_->config = std::move(config);
  if (impl_->config.readback_mode != ReadbackMode::kAuto) {
    impl_->has_explicit_readback_mode = true;
    impl_->explicit_readback_mode = impl_->config.readback_mode;
  }
  impl_->edram_manager.AttachRovEngine(&impl_->edram_rov_engine, &impl_->barrier_tracker);

  const MetalFxCVarSettings cvar_fx = GetMetalFxCVarSettings();
  impl_->upscaler_mode = ParseUpscalerMode(cvar_fx.upscaler);
  impl_->frame_interpolation_enabled = cvar_fx.frame_interpolation;
  impl_->neural_optical_flow_enabled =
      cvar_fx.neural_optical_flow || impl_->config.metalfx_config.enable_neural_optical_flow;
  impl_->hdr_edr_enabled = cvar_fx.hdr_edr;
  impl_->target_fps =
      (cvar_fx.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(cvar_fx.target_fps);
  impl_->resolution_scale = GetConfiguredResolutionScale();
  impl_->active_layer_config = impl_->config.display_layer_config;
  impl_->active_layer_config.request_hdr_edr = impl_->hdr_edr_enabled;

  // S6-GPU-03: Keep internal eDRAM render targets at native 1x; apply gpu.resolution_scale
  // cleanly in MetalFxPresenter during presentation so viewport/scissor/VPOS/resolves stay 1:1.
  impl_->base_rt_width = std::clamp(impl_->config.default_width, k_min_rt_dim, k_max_rt_dim);
  impl_->base_rt_height = std::clamp(impl_->config.default_height, k_min_rt_dim, k_max_rt_dim);
  impl_->rt_width = impl_->base_rt_width;
  impl_->rt_height = impl_->base_rt_height;
  impl_->edram_rt_width = impl_->base_rt_width;
  impl_->edram_rt_height = impl_->base_rt_height;
  impl_->display_mode.width = impl_->base_rt_width;
  impl_->display_mode.height = impl_->base_rt_height;
}

Metal4GraphicsSystem::~Metal4GraphicsSystem() {
  try {
    Shutdown();
  } catch (...) {
    if (impl_ != nullptr) {
      impl_->initialized.store(false, std::memory_order_release);
    }
  }
}

bool Metal4GraphicsSystem::Initialize(xello::memory::Memory* memory) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_graphics_initialize");

  EnsureEdramModeCacheRegistered();
  RegisterReadbackModeCVar();
  RegisterHalfPixelOffsetCVar();
  RegisterResolutionScaleCVar();
  RegisterShaderCacheCVars();
  RegisterTextureCacheCVars();
  RegisterMetalFxCVars();

  if (impl_->initialized.load(std::memory_order_acquire)) {
    Shutdown();
  }

  Metal4ContextConfig ctx_cfg{};
  ctx_cfg.capture_frame = impl_->config.capture_frame;
  ctx_cfg.capture_output_path = impl_->config.capture_output_path;
  if (impl_->config.constant_ring_bytes > 0U) {
    ctx_cfg.constant_ring_bytes = impl_->config.constant_ring_bytes;
  }
  if (!impl_->context.Initialize(memory, ctx_cfg)) {
    return false;
  }

  PipelineCacheConfig cache_cfg{};
  // macOS 27 MTLCaptureManager does not support capturing render pipeline specialization; when
  // GPU trace capture is active, keep unspecialized/direct PSOs so .gputrace capture succeeds.
  const char* capture_env = std::getenv("METAL_CAPTURE_ENABLED");
  const bool gpu_capture_enabled =
      impl_->config.capture_frame.has_value() || (capture_env != nullptr && capture_env[0] == '1');
  cache_cfg.enable_async_specialization =
      impl_->config.enable_async_specialization && !gpu_capture_enabled;
  cache_cfg.enable_rgb_vfetch_texture_buffers = impl_->config.enable_rgb_vfetch_texture_buffers;
  cache_cfg.title_id = impl_->config.title_id;
  cache_cfg.shader_cache_dir = impl_->config.shader_cache_dir;
  if (!impl_->pipeline_cache.Initialize(&impl_->context, cache_cfg)) {
    impl_->context.Shutdown();
    return false;
  }

  MetalFxPresenterConfig fx_cfg = impl_->config.metalfx_config;
  {
    std::scoped_lock lock(impl_->state_mutex);
    fx_cfg.upscaler_mode = impl_->upscaler_mode;
    fx_cfg.enable_frame_interpolation = impl_->frame_interpolation_enabled;
    fx_cfg.enable_neural_optical_flow = impl_->neural_optical_flow_enabled;
    fx_cfg.enable_hdr_edr = impl_->hdr_edr_enabled;
  }
  if (!impl_->metalfx_presenter.Initialize(&impl_->context, fx_cfg)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "Metal4GraphicsSystem: MetalFxPresenter init failed; continuing without "
                   "MetalFX acceleration");
  }
  if (fx_cfg.enable_neural_optical_flow) {
    impl_->EnsureNeuralOpticalFlowInitialized();
  }

  if (!impl_->edram_manager.Initialize(&impl_->context, memory, impl_->config.edram_config)) {
    impl_->metalfx_presenter.Shutdown();
    impl_->pipeline_cache.Shutdown();
    impl_->context.Shutdown();
    return false;
  }

  if (impl_->config.enable_tier_b_rov) {
    if (!impl_->edram_rov_engine.Initialize(impl_->context, impl_->barrier_tracker,
                                            impl_->config.edram_rov_config, memory)) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "Metal4GraphicsSystem: Tier-B EdramRovEngine init failed; continuing with "
                     "Tier-A Native TBDR only");
    } else {
      impl_->edram_manager.AttachRovEngine(&impl_->edram_rov_engine, &impl_->barrier_tracker);
    }
  }

  if (impl_->config.enable_mesh_pipelines) {
    if (!impl_->mesh_pipeline_manager.Initialize(&impl_->context,
                                                 impl_->config.mesh_pipeline_config)) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "Metal4GraphicsSystem: MeshPipelineManager init failed ({}); falling back to "
                     "PrimitiveProcessor",
                     impl_->mesh_pipeline_manager.LastError());
    }
  }

  if (!impl_->texture_cache.Initialize(&impl_->context, memory,
                                       impl_->config.texture_cache_config)) {
    impl_->mesh_pipeline_manager.Shutdown();
    impl_->edram_rov_engine.Shutdown();
    impl_->edram_manager.Shutdown();
    impl_->metalfx_presenter.Shutdown();
    impl_->pipeline_cache.Shutdown();
    impl_->context.Shutdown();
    return false;
  }
  impl_->edram_manager.AttachTextureCache(&impl_->texture_cache);
  impl_->edram_rov_engine.AttachTextureCache(&impl_->texture_cache);

  @autoreleasepool {
    impl_->color_attachment_map = [[MTLLogicalToPhysicalColorAttachmentMap alloc] init];
    for (NSUInteger i = 0U; i < 4U; ++i) {
      [impl_->color_attachment_map setPhysicalIndex:i forLogicalIndex:i];
    }

    impl_->rgb_vfetch_desc = [[MTLTextureDescriptor alloc] init];
    impl_->msaa_resolve_pass_desc = [[MTL4RenderPassDescriptor alloc] init];
    impl_->attachmentless_memexport_rp_desc = [[MTL4RenderPassDescriptor alloc] init];
    impl_->attachmentless_memexport_rp_desc.renderTargetWidth = 16U;
    impl_->attachmentless_memexport_rp_desc.renderTargetHeight = 16U;
    impl_->attachmentless_memexport_rp_desc.defaultRasterSampleCount = 1U;
    impl_->attachmentless_memexport_rp_desc.supportColorAttachmentMapping = NO;
    for (std::uint32_t s = 0U; s < Impl::k_vrr_present_slots; ++s) {
      impl_->vrr_present_allocators[s] = [impl_->context.impl()->device newCommandAllocator];
      impl_->vrr_present_cmd_bufs[s] = [impl_->context.impl()->device newCommandBuffer];
      impl_->vrr_present_fences[s] = 0U;
    }
    impl_->vrr_present_next_slot = 0U;
    impl_->vrr_ticks_skipped_busy.store(0U, std::memory_order_relaxed);
    impl_->has_present_snapshot = false;
    impl_->present_snapshot_write_idx = 0U;
    impl_->last_snapshot_slot = 0U;
    impl_->pending_snapshot_slot = Impl::k_present_snapshot_count;
    impl_->snapshot_ready_fence.fill(0U);
    impl_->snapshot_vrr_read_fence.fill(0U);
    impl_->last_snapshot_tex = nil;
    impl_->last_snapshot_meta = Impl::PresentSourceMeta{};
    impl_->vrr_fallback_tex = nil;
    impl_->vrr_fallback_meta = Impl::PresentSourceMeta{};
    {
      std::scoped_lock slock(impl_->state_mutex);
      impl_->resolution_scale = GetConfiguredResolutionScale();
      impl_->rt_width = impl_->base_rt_width;
      impl_->rt_height = impl_->base_rt_height;
      impl_->edram_rt_width = impl_->base_rt_width;
      impl_->edram_rt_height = impl_->base_rt_height;
    }
    impl_->pending_color_clears.reserve(16U);
    impl_->pending_depth_clears.reserve(16U);
    impl_->last_resolved_surfaces.reserve(16U);
    impl_->gpu_sampled_resolve_targets.clear();
    impl_->gpu_sampled_resolve_targets.reserve(64U);
    impl_->pending_deferred_mem_writes.clear();
    impl_->pending_deferred_mem_writes.reserve(64U);
    impl_->pending_deferred_mem_words.clear();
    impl_->pending_deferred_mem_words.reserve(256U);
    impl_->last_gpu_memory_write_fence = 0U;
    impl_->last_deferred_mem_write_fence = 0U;
    impl_->depth_stencil_cache.reserve(64U);
    impl_->converted_indices_scratch.reserve(4096U);
    impl_->rect_records_scratch.reserve(64U);
    impl_->rgb32f_buf_align = std::max<NSUInteger>(
        [impl_->context.impl()->device
            minimumTextureBufferAlignmentForPixelFormat:MTLPixelFormatRGB32Float],
        16U);

    // D3D9-GAP-09: Persistent shared 4 KiB hardware visibility buffer for occlusion queries.
    const std::size_t vis_bytes =
        static_cast<std::size_t>(Impl::k_visibility_slot_count) * sizeof(std::uint64_t);
    const MTLResourceOptions vis_opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    impl_->visibility_result_buffer = [impl_->context.impl()->device newBufferWithLength:vis_bytes
                                                                                 options:vis_opts];
    if (impl_->visibility_result_buffer != nil) {
      impl_->visibility_result_buffer.label = @"Xello-VisibilityResultBuffer";
      impl_->visibility_result_cpu_ptr =
          static_cast<std::uint64_t*>([impl_->visibility_result_buffer contents]);
      std::memset(impl_->visibility_result_cpu_ptr, 0, vis_bytes);
      impl_->context.impl()->AddResidentAllocation(impl_->visibility_result_buffer);
    }
    impl_->viz_query_active = false;
    impl_->active_viz_query_slot = 0U;
    impl_->next_viz_query_slot = 0U;
    impl_->viz_slots_used_this_frame = 0U;
    impl_->zpd_counting_active = false;
    impl_->zpd_running_sample_count = 0U;
    impl_->draws_since_last_zpd = 0U;
    impl_->active_ps_uses_kill = true;
    impl_->active_vs_vfetch0_layout = VFetch0Layout{};
    impl_->ps_uses_kill_by_hash.clear();
    impl_->vs_vfetch0_layout_by_hash.clear();
    impl_->encoder_vis_mode_active = false;
    impl_->encoder_vis_slot = 0U;

    if (!impl_->AllocateRenderTargetsLocked(impl_->rt_width, impl_->rt_height)) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "Metal4GraphicsSystem: failed to allocate offscreen render targets");
      Shutdown();
      return false;
    }

    // Pre-warm default disabled depth-stencil state to guarantee zero first-draw allocation.
    (void)impl_->GetOrCreateDepthStencilStateLocked(RbDepthControl{}, RbStencilRefMask{},
                                                    RbStencilRefMask{});
  }

  impl_->memory = memory;
  impl_->vblank_int_status_pending.store(false, std::memory_order_release);
  impl_->barrier_tracker.Reset();
  impl_->command_processor = std::make_unique<CommandProcessor>(memory, this);

  // Hook Xenos GPU MMIO register window (0x7FC80000, 128 KiB) so guest PPC stores to CP_RB_WPTR
  // (0x7FC80714) wake the PM4 CommandProcessor natively.
  if (impl_->config.enable_mmio_hooks && memory != nullptr && memory->IsInitialized()) {
    auto* self = this;
    const bool ok = memory->mmio_registry().RegisterRange(
        xello::memory::xenos_gpu_mmio_base, xello::memory::xenos_gpu_mmio_size,
        [self](std::uint32_t guest_addr) -> std::uint32_t {
          const std::uint32_t reg_idx = (guest_addr - xello::memory::xenos_gpu_mmio_base) >> 2U;
          CommandProcessor* cp = self->impl_->command_processor.get();
          if (cp == nullptr) {
            return 0U;
          }
          if (reg_idx == RegIndex(Register::kCpRbRptr)) {
            return cp->read_pointer();
          }
          if (reg_idx == RegIndex(Register::kCpRbWptr)) {
            return cp->write_pointer();
          }
          if (reg_idx == k_reg_d1mode_int_status) {
            std::uint32_t val = cp->register_file().Read(reg_idx) & ~k_d1mode_vblank_status_bit;
            if (self->impl_->vblank_int_status_pending.load(std::memory_order_acquire)) {
              val |= k_d1mode_vblank_status_bit;
            }
            return val;
          }
          return cp->register_file().Read(reg_idx);
        },
        [self](std::uint32_t guest_addr, std::uint32_t value) {
          const std::uint32_t reg_idx = (guest_addr - xello::memory::xenos_gpu_mmio_base) >> 2U;
          CommandProcessor* cp = self->impl_->command_processor.get();
          if (cp == nullptr) {
            return;
          }
          if (reg_idx == k_reg_d1mode_int_status) {
            self->impl_->vblank_int_status_pending.store(false, std::memory_order_release);
            cp->WriteRegister(reg_idx, value & ~k_d1mode_vblank_status_bit);
            return;
          }
          cp->WriteRegister(reg_idx, value);
          if (reg_idx == RegIndex(Register::kCpRbWptr)) {
            cp->UpdateWritePointer(value);
          }
        },
        "xenos-gpu-mmio");
    impl_->mmio_registered = ok;
  }

  if (impl_->config.start_command_processor_thread) {
    impl_->command_processor->StartWorkerThread();
  }
  if (impl_->config.enable_vblank_thread) {
    impl_->StartVBlankThread();
  }

  impl_->initialized.store(true, std::memory_order_release);
  return true;
}

void Metal4GraphicsSystem::Shutdown() {
  if (!impl_) {
    return;
  }

  impl_->StopVBlankThread();
  impl_->vblank_int_status_pending.store(false, std::memory_order_release);
  // Stop CAMetalDisplayLink run-loop callbacks BEFORE acquiring render_mutex so an in-flight
  // Main Thread display-link tick cannot deadlock during Shutdown, then detach residency under
  // render_mutex below.
  impl_->presentation_layer_attached.store(false, std::memory_order_release);
  impl_->display_link.SetCallback(nullptr);
  StopDisplayLinkRunLoopInternal(impl_->display_link);

  if (impl_->mmio_registered && impl_->memory != nullptr && impl_->memory->IsInitialized()) {
    (void)impl_->memory->mmio_registry().UnregisterRange(xello::memory::xenos_gpu_mmio_base);
    impl_->mmio_registered = false;
  }

  if (impl_->command_processor != nullptr) {
    impl_->command_processor->StopWorkerThread();
  }

  {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->context.IsInitialized()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      impl_->context.WaitForIdle(5000U);
      const std::uint64_t mtl_alloc_mib =
          (impl_->context.impl() != nullptr && impl_->context.impl()->device != nil)
              ? (static_cast<std::uint64_t>(impl_->context.impl()->device.currentAllocatedSize) /
                 (1024ULL * 1024ULL))
              : 0ULL;
      const TextureCacheStats tc_stats = impl_->texture_cache.Stats();
      const EdramStats ed_stats = impl_->edram_manager.Stats();
      XELLO_LOG_INFO(
          xello::base::LogCategory::kGpu,
          "Metal4GraphicsSystem::Shutdown UMA summary: mtlDeviceAlloc={} MiB, "
          "texCacheResident={} MiB (count={}, evictions={}, staging={} KiB), "
          "edramPrivate={} MiB (surfaces={}, evictions={}), "
          "dmaIndexCache={} KiB (entries={}, hits={}, misses={}), "
          "constRing(flushes={}, drops={}), residencyCount={}",
          mtl_alloc_mib, tc_stats.resident_bytes / (1024ULL * 1024ULL),
          tc_stats.cached_texture_count, tc_stats.lru_evictions,
          tc_stats.staging_buffer_bytes / 1024ULL,
          ed_stats.private_resident_bytes / (1024ULL * 1024ULL),
          ed_stats.private_color_allocations + ed_stats.private_depth_allocations,
          ed_stats.surface_evictions, impl_->dma_index_cache_bytes / 1024ULL,
          impl_->dma_index_cache.size(), impl_->index_cache_hits.load(std::memory_order_relaxed),
          impl_->index_cache_misses.load(std::memory_order_relaxed),
          impl_->constant_ring_flushes.load(std::memory_order_relaxed),
          impl_->constant_ring_drops.load(std::memory_order_relaxed),
          impl_->context.impl() != nullptr
              ? impl_->context.impl()->stat_resident_allocations.load(std::memory_order_relaxed)
              : 0ULL);
    }

    @autoreleasepool {
      impl_->ClearDmaIndexCacheLocked();
      impl_->depth_stencil_cache.clear();
      impl_->last_bound_pso = nil;
      impl_->last_guest_mesh_pso = nil;
      impl_->last_guest_mesh_key = RenderPipelineKey{};
      impl_->last_guest_tess_pso = nil;
      impl_->last_guest_tess_is_line = false;
      impl_->last_guest_tess_key = RenderPipelineKey{};
      impl_->last_bound_dss = nil;
      impl_->active_render_encoder = nil;
      impl_->rgb_vfetch_desc = nil;
      impl_->msaa_resolve_pass_desc = nil;
      impl_->attachmentless_memexport_rp_desc = nil;
      impl_->active_pass_is_attachmentless_memexport = false;
      impl_->color_attachment_map = nil;
      impl_->color_texture = nil;
      if (impl_->visibility_result_buffer != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->visibility_result_buffer);
        impl_->visibility_result_buffer = nil;
      }
      impl_->visibility_result_cpu_ptr = nullptr;
      impl_->viz_query_active = false;
      impl_->zpd_counting_active = false;
      impl_->draws_since_last_zpd = 0U;
      impl_->active_ps_uses_kill = true;
      impl_->active_vs_vfetch0_layout = VFetch0Layout{};
      impl_->ps_uses_kill_by_hash.clear();
      impl_->vs_vfetch0_layout_by_hash.clear();
      impl_->encoder_vis_mode_active = false;
      if (impl_->readback_convert_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->readback_convert_tex);
        impl_->readback_convert_tex = nil;
      }
      if (impl_->readback_bake_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->readback_bake_tex);
        impl_->readback_bake_tex = nil;
      }
      if (impl_->readback_upscale_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->readback_upscale_tex);
        impl_->readback_upscale_tex = nil;
      }
      if (impl_->msaa_resolve_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->msaa_resolve_tex);
        impl_->msaa_resolve_tex = nil;
      }
      if (impl_->metalfx_upscale_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->metalfx_upscale_tex);
        impl_->metalfx_upscale_tex = nil;
      }
      if (impl_->swizzle_bake_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->swizzle_bake_tex);
        impl_->swizzle_bake_tex = nil;
      }
      if (impl_->frame_interp_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->frame_interp_tex);
        impl_->frame_interp_tex = nil;
      }
      if (impl_->neutral_depth_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->neutral_depth_tex);
        impl_->neutral_depth_tex = nil;
      }
      if (impl_->zero_motion_tex != nil) {
        impl_->context.impl()->RemoveResidentAllocation(impl_->zero_motion_tex);
        impl_->zero_motion_tex = nil;
      }
      {
        std::scoped_lock vlock(impl_->vrr_present_mutex);
        for (auto& tex : impl_->vrr_metalfx_upscale_tex) {
          if (tex != nil) {
            impl_->context.impl()->RemoveResidentAllocation(tex);
            tex = nil;
          }
        }
        for (auto& tex : impl_->vrr_swizzle_bake_tex) {
          if (tex != nil) {
            impl_->context.impl()->RemoveResidentAllocation(tex);
            tex = nil;
          }
        }
        for (auto& tex : impl_->vrr_frame_interp_tex) {
          if (tex != nil) {
            impl_->context.impl()->RemoveResidentAllocation(tex);
            tex = nil;
          }
        }
        if (impl_->vrr_neutral_depth_tex != nil) {
          impl_->context.impl()->RemoveResidentAllocation(impl_->vrr_neutral_depth_tex);
          impl_->vrr_neutral_depth_tex = nil;
        }
        if (impl_->vrr_zero_motion_tex != nil) {
          impl_->context.impl()->RemoveResidentAllocation(impl_->vrr_zero_motion_tex);
          impl_->vrr_zero_motion_tex = nil;
        }
        impl_->snapshot_generation = 0U;
        impl_->last_presented_snapshot_gen = 0U;
        impl_->stalled_vrr_ticks_on_same_gen = 0U;
        impl_->real_frame_pending_after_interp = false;
        impl_->interp_history_reset_needed = true;
        impl_->interp_frames_since_reset = 0U;
        impl_->last_interp_width = 0U;
        impl_->last_interp_height = 0U;
        impl_->last_vrr_guest_timestamp_s = 0.0;
        for (auto& snap : impl_->present_snapshot_tex) {
          if (snap != nil) {
            impl_->context.impl()->RemoveResidentAllocation(snap);
            snap = nil;
          }
        }
        impl_->snapshot_ready_fence.fill(0U);
        impl_->snapshot_vrr_read_fence.fill(0U);
        impl_->last_snapshot_slot = 0U;
        impl_->pending_snapshot_slot = Impl::k_present_snapshot_count;
        impl_->last_snapshot_tex = nil;
        impl_->last_snapshot_meta = Impl::PresentSourceMeta{};
        impl_->has_present_snapshot = false;
        impl_->present_snapshot_write_idx = 0U;
        impl_->vrr_fallback_tex = nil;
        impl_->vrr_fallback_meta = Impl::PresentSourceMeta{};
        impl_->vrr_present_cmd_bufs.fill(nil);
        impl_->vrr_present_allocators.fill(nil);
        impl_->vrr_present_fences.fill(0U);
        impl_->vrr_present_next_slot = 0U;
      }
      impl_->last_presented_tex = nil;
      impl_->last_presented_meta = Impl::PresentSourceMeta{};
      impl_->display_link.Detach();
      impl_->last_resolved_surfaces.clear();
      impl_->gpu_sampled_resolve_targets.clear();
      impl_->pending_deferred_mem_writes.clear();
      impl_->pending_deferred_mem_words.clear();
      impl_->last_gpu_memory_write_fence = 0U;
      impl_->last_deferred_mem_write_fence = 0U;
      impl_->last_resolved_color_phys = 0U;
      for (auto& ov : impl_->rgb_vfetch_overflow_buffers) {
        if (ov != nil) {
          impl_->context.impl()->RemoveResidentAllocation(ov);
          ov = nil;
        }
      }
      impl_->rgb_vfetch_overflow_offset = 0U;
      for (auto& rb : impl_->readback_buffers) {
        if (rb != nil) {
          impl_->context.impl()->RemoveResidentAllocation(rb);
          rb = nil;
        }
      }
      impl_->readback_slot_bytes_per_row.fill(0U);
    }
  }

  impl_->command_processor.reset();
  impl_->neural_optical_flow.Shutdown();
  impl_->metalfx_presenter.Shutdown();
  impl_->mesh_pipeline_manager.Shutdown();
  impl_->edram_rov_engine.Shutdown();
  impl_->texture_cache.Shutdown();
  impl_->edram_manager.Shutdown();
  impl_->pipeline_cache.Shutdown();
  impl_->context.Shutdown();

  {
    std::scoped_lock cb_lock(impl_->callback_mutex);
    impl_->interrupt_callback = {};
    impl_->present_callback = {};
  }

  impl_->memory = nullptr;
  impl_->initialized.store(false, std::memory_order_release);
}

bool Metal4GraphicsSystem::InitializeEngines(std::uint32_t gpu_write_back_ptr,
                                             std::uint32_t rb_base, std::uint32_t rb_log2_size) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->gpu_write_back_ptr = gpu_write_back_ptr;
  }
  return InitializeRingBuffer(rb_base, rb_log2_size);
}

bool Metal4GraphicsSystem::InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) {
  if (impl_->command_processor == nullptr) {
    return false;
  }
  return impl_->command_processor->InitializeRingBuffer(rb_base, rb_log2_size);
}

void Metal4GraphicsSystem::EnableReadPointerWriteBack(std::uint32_t ptr,
                                                      std::uint32_t block_size_log2) {
  if (impl_->command_processor != nullptr) {
    impl_->command_processor->EnableReadPointerWriteBack(ptr, block_size_log2);
  }
}

void Metal4GraphicsSystem::UpdateWritePointer(std::uint32_t wptr) {
  if (impl_->command_processor != nullptr) {
    impl_->command_processor->UpdateWritePointer(wptr);
  }
}

std::uint32_t Metal4GraphicsSystem::GetReadPointer() const noexcept {
  return (impl_->command_processor != nullptr) ? impl_->command_processor->read_pointer() : 0U;
}

SwapEventInfo Metal4GraphicsSystem::Swap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                                         std::uint32_t height) {
  return SwapSurface(SwapSurfaceInfo{
      .frontbuffer_ptr = frontbuffer_ptr,
      .width = width,
      .height = height,
      .has_fetch = false,
  });
}

SwapEventInfo Metal4GraphicsSystem::SwapSurface(const SwapSurfaceInfo& surface) {
  const std::uint64_t commits_before_drain = impl_->swaps_committed.load(std::memory_order_acquire);

  // Drain any pending ring-buffer commands submitted prior to VdSwap (only when guest RAM is
  // bound).
  if (impl_->command_processor != nullptr && impl_->memory != nullptr) {
    if (impl_->command_processor->IsWorkerRunning()) {
      (void)impl_->command_processor->WaitUntilIdle(5000U);
    } else {
      (void)impl_->command_processor->ProcessRingBufferOnce();
    }
  }

  // If PM4_XE_SWAP inside the ring buffer already executed OnSwapSurface during drain and this
  // call carries no explicit frontbuffer override, return the recorded SwapEventInfo without
  // overwriting readback or double-counting the swap.
  const std::uint64_t commits_after_drain = impl_->swaps_committed.load(std::memory_order_acquire);
  if (commits_after_drain > commits_before_drain && !surface.has_fetch &&
      surface.frontbuffer_ptr == 0U) {
    return LastSwapInfo();
  }

  std::uint32_t eff_w = surface.width;
  std::uint32_t eff_h = surface.height;
  bool did_present = false;
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    const bool explicit_fb = (surface.has_fetch || surface.frontbuffer_ptr != 0U);
    const bool needs_flush = explicit_fb || impl_->context.IsFrameActive() ||
                             !impl_->pending_deferred_mem_writes.empty() ||
                             impl_->color_dirty_for_readback || !impl_->swapped_since_last_draw ||
                             impl_->display_link.HasAttachedLayer();
    if (needs_flush) {
      (void)impl_->FlushAndPresentLocked(&surface, /*perform_readback=*/true,
                                         /*wait_for_gpu=*/false);
      // Xbox 360 VdSwap never clears eDRAM; only reset frame-start clear flags for synthetic
      // no-frontbuffer Swap(0, w, h) harnesses that never execute guest resolves.
      if (!explicit_fb && !impl_->has_seen_guest_resolve) {
        impl_->frame_cleared_color = false;
        impl_->frame_cleared_depth = false;
      }
      impl_->swapped_since_last_draw = true;
      impl_->swaps_committed.fetch_add(1U, std::memory_order_relaxed);
      did_present = true;
    }
    if (eff_w == 0U) {
      eff_w = (impl_->has_completed_readback && impl_->last_readback_width > 0U)
                  ? impl_->last_readback_width
                  : impl_->rt_width;
    }
    if (eff_h == 0U) {
      eff_h = (impl_->has_completed_readback && impl_->last_readback_height > 0U)
                  ? impl_->last_readback_height
                  : impl_->rt_height;
    }
  }

  if (!did_present && impl_->swap_count.load(std::memory_order_acquire) > 0U &&
      !surface.has_fetch && surface.frontbuffer_ptr == 0U) {
    // Legacy pattern: caller invoked OnSwap(0, w, h) immediately followed by Swap(0, w, h).
    return LastSwapInfo();
  }

  const std::uint64_t next_count = impl_->swap_count.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  const SwapEventInfo info{
      .frontbuffer_ptr = surface.frontbuffer_ptr,
      .frontbuffer_width = eff_w,
      .frontbuffer_height = eff_h,
      .swap_count = next_count,
      .timestamp_ns = xello::base::QueryHostUptimeNs(),
  };

  SwapSurfaceInfo recorded_surface = surface;
  recorded_surface.width = eff_w;
  recorded_surface.height = eff_h;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->last_swap_info = info;
    impl_->last_swap_surface_info = recorded_surface;
  }

  FramePresentCallback present_cb;
  {
    std::scoped_lock lock(impl_->callback_mutex);
    present_cb = impl_->present_callback;
  }
  if (present_cb) {
    present_cb(eff_w, eff_h, next_count);
  }
  return info;
}

SwapEventInfo Metal4GraphicsSystem::LastSwapInfo() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->last_swap_info;
}

SwapSurfaceInfo Metal4GraphicsSystem::LastSwapSurfaceInfo() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->last_swap_surface_info;
}

DisplayMode Metal4GraphicsSystem::GetCurrentDisplayMode() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->display_mode;
}

void Metal4GraphicsSystem::SetDisplayMode(const DisplayMode& mode) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->display_mode = mode;
    if (mode.width > 0U && mode.height > 0U) {
      impl_->base_rt_width = std::clamp(mode.width, k_min_rt_dim, k_max_rt_dim);
      impl_->base_rt_height = std::clamp(mode.height, k_min_rt_dim, k_max_rt_dim);
    }
  }
  if (mode.width > 0U && mode.height > 0U) {
    // S6-GPU-03: Keep internal eDRAM render targets at native 1x; resolution_scale applies in
    // MetalFxPresenter during presentation without shrinking guest viewports/scissors/resolves.
    (void)ResizeRenderTarget(std::clamp(mode.width, k_min_rt_dim, k_max_rt_dim),
                             std::clamp(mode.height, k_min_rt_dim, k_max_rt_dim));
    impl_->SyncLayerDrawableSize();
  }
}

void Metal4GraphicsSystem::SetInterruptCallback(VBlankCallback cb) {
  std::scoped_lock lock(impl_->callback_mutex);
  impl_->interrupt_callback = std::move(cb);
}

std::uint64_t Metal4GraphicsSystem::swap_count() const noexcept {
  return impl_->swap_count.load(std::memory_order_acquire);
}

std::uint64_t Metal4GraphicsSystem::vblank_count() const noexcept {
  return impl_->vblank_count.load(std::memory_order_acquire);
}

std::string_view Metal4GraphicsSystem::BackendName() const noexcept { return "metal4"; }

void Metal4GraphicsSystem::SetActiveTitleId(std::uint32_t title_id) noexcept {
  impl_->active_title_id.store(title_id, std::memory_order_release);
  std::scoped_lock lock(impl_->state_mutex);
  impl_->config.title_id = title_id;
}

std::uint32_t Metal4GraphicsSystem::ActiveTitleId() const noexcept {
  const std::uint32_t tid = impl_->active_title_id.load(std::memory_order_acquire);
  if (tid != 0U) {
    return tid;
  }
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->config.title_id;
}

bool Metal4GraphicsSystem::FlushShaderArchiveSync() { return FlushTitleShaderArchiveSync(nullptr); }

void Metal4GraphicsSystem::FlushAndWaitForIdle() { (void)WaitUntilIdle(5000U); }

void Metal4GraphicsSystem::SetResolutionScale(std::uint32_t scale) noexcept {
  const std::uint32_t clamped =
      std::clamp<std::uint32_t>(scale, k_min_resolution_scale, k_max_resolution_scale);
  std::uint32_t base_w = 0U;
  std::uint32_t base_h = 0U;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->resolution_scale = clamped;
    base_w = impl_->base_rt_width;
    base_h = impl_->base_rt_height;
  }
  g_cached_resolution_scale.store(clamped, std::memory_order_relaxed);
  try {
    RegisterResolutionScaleCVar();
    (void)xello::base::CVarRegistry::Instance().Set<std::int64_t>(
        k_resolution_scale_cvar_name, static_cast<std::int64_t>(clamped),
        xello::base::CVarSource::kRuntimeOverride);
    // S6-GPU-03 & S7-GPU-02: Preserve native 1x internal eDRAM dimensions; MetalFxPresenter
    // handles 2x/3x and CAMetalLayer.drawableSize tracks the scaled output on the main thread.
    if (impl_->initialized.load(std::memory_order_acquire)) {
      if (impl_->rt_width != base_w || impl_->rt_height != base_h) {
        (void)ResizeRenderTarget(base_w, base_h);
      }
    } else {
      std::scoped_lock rlock(impl_->render_mutex);
      impl_->rt_width = base_w;
      impl_->rt_height = base_h;
      impl_->edram_rt_width = base_w;
      impl_->edram_rt_height = base_h;
    }
    impl_->SyncLayerDrawableSize();
  } catch (...) {
    g_cached_resolution_scale.store(clamped, std::memory_order_relaxed);
    return;
  }
}

std::uint32_t Metal4GraphicsSystem::GetResolutionScale() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->resolution_scale;
}

void Metal4GraphicsSystem::OnShaderLoad(ShaderType type, std::uint32_t /*guest_addr*/,
                                        std::span<const std::uint32_t> ucode_words) {
  if (!impl_->initialized.load(std::memory_order_acquire) || ucode_words.empty()) {
    return;
  }

  impl_->shader_loads.fetch_add(1U, std::memory_order_relaxed);
  CachedShaderFastInfo warm{};
  if (TryLookupWarmShaderInternal(impl_->pipeline_cache, ucode_words, type, &warm)) {
    std::scoped_lock lock(impl_->render_mutex);
    if (type == ShaderType::kVertex) {
      if (impl_->active_vs_hash != warm.ucode_hash) {
        impl_->active_vs_hash = warm.ucode_hash;
        impl_->active_vs_uses_memexport = warm.uses_memexport;
        impl_->active_vs_memexport_info = warm.memexport_info;
        impl_->active_vs_writes_point_size = warm.writes_point_size;
        impl_->active_vs_texture_mask = warm.texture_slot_mask;
        impl_->active_vs_rgb_vfetch_count = warm.rgb_vfetch_count;
        for (std::uint32_t i = 0U; i < warm.rgb_vfetch_count; ++i) {
          impl_->active_vs_rgb_vfetch_bindings[i] = warm.rgb_vfetch_bindings[i];
        }
        auto vfit = impl_->vs_vfetch0_layout_by_hash.find(warm.ucode_hash);
        if (vfit == impl_->vs_vfetch0_layout_by_hash.end()) {
          VFetch0Layout layout{};
          if (const auto md = impl_->pipeline_cache.FindShaderMetadata(warm.ucode_hash);
              md.has_value()) {
            layout = ExtractPrimaryFloatPositionVFetch(*md);
          }
          vfit = impl_->vs_vfetch0_layout_by_hash.emplace(warm.ucode_hash, layout).first;
        }
        impl_->active_vs_vfetch0_layout = vfit->second;
        impl_->pipeline_dirty = true;
        impl_->state_force_rebind = true;
      }
    } else {
      if (impl_->active_ps_hash != warm.ucode_hash) {
        impl_->active_ps_hash = warm.ucode_hash;
        impl_->active_ps_uses_memexport = warm.uses_memexport;
        impl_->active_ps_memexport_info = warm.memexport_info;
        impl_->active_ps_texture_mask = warm.texture_slot_mask;
        impl_->active_ps_color_mask = warm.color_target_mask;
        auto kit = impl_->ps_uses_kill_by_hash.find(warm.ucode_hash);
        if (kit == impl_->ps_uses_kill_by_hash.end()) {
          bool uses_kill = true;
          if (const auto md = impl_->pipeline_cache.FindShaderMetadata(warm.ucode_hash);
              md.has_value()) {
            uses_kill = md->uses_kill;
          }
          kit = impl_->ps_uses_kill_by_hash.emplace(warm.ucode_hash, uses_kill).first;
        }
        impl_->active_ps_uses_kill = kit->second;
        impl_->pipeline_dirty = true;
        impl_->state_force_rebind = true;
      }
    }
    return;
  }

  @autoreleasepool {
    ucode::EmitOptions emit_opts{};
    if (type == ShaderType::kVertex) {
      emit_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    }
    const ShaderCompileResult compiled =
        impl_->pipeline_cache.GetOrCompileShader(ucode_words, type, emit_opts);
    if (!compiled.ok) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "Metal4GraphicsSystem::OnShaderLoad failed for {} shader: {}",
                     type == ShaderType::kVertex ? "vertex" : "pixel", compiled.error_message);
      return;
    }

    std::scoped_lock lock(impl_->render_mutex);
    if (type == ShaderType::kVertex) {
      const VFetch0Layout vf0 = ExtractPrimaryFloatPositionVFetch(compiled.metadata);
      impl_->vs_vfetch0_layout_by_hash[compiled.ucode_hash] = vf0;
      if (impl_->active_vs_hash != compiled.ucode_hash) {
        impl_->active_vs_hash = compiled.ucode_hash;
        impl_->active_vs_uses_memexport =
            compiled.metadata.uses_memexport || compiled.memexport_info.active;
        impl_->active_vs_memexport_info = compiled.memexport_info;
        impl_->active_vs_writes_point_size = compiled.metadata.writes_point_size;
        impl_->active_vs_texture_mask = BuildTextureSlotMask(compiled.metadata);
        const auto vfetch_n = static_cast<std::uint32_t>(std::min<std::size_t>(
            compiled.rgb_vfetch_bindings.size(), impl_->active_vs_rgb_vfetch_bindings.size()));
        impl_->active_vs_rgb_vfetch_count = vfetch_n;
        for (std::uint32_t i = 0U; i < vfetch_n; ++i) {
          impl_->active_vs_rgb_vfetch_bindings[i] = compiled.rgb_vfetch_bindings[i];
        }
        impl_->active_vs_vfetch0_layout = vf0;
        impl_->pipeline_dirty = true;
        impl_->state_force_rebind = true;
      }
    } else {
      impl_->ps_uses_kill_by_hash[compiled.ucode_hash] = compiled.metadata.uses_kill;
      if (impl_->active_ps_hash != compiled.ucode_hash) {
        impl_->active_ps_hash = compiled.ucode_hash;
        impl_->active_ps_uses_memexport =
            compiled.metadata.uses_memexport || compiled.memexport_info.active;
        impl_->active_ps_memexport_info = compiled.memexport_info;
        impl_->active_ps_texture_mask = BuildTextureSlotMask(compiled.metadata);
        impl_->active_ps_color_mask = (compiled.metadata.color_target_mask != 0U)
                                          ? compiled.metadata.color_target_mask
                                          : 0x1U;
        impl_->active_ps_uses_kill = compiled.metadata.uses_kill;
        impl_->pipeline_dirty = true;
        impl_->state_force_rebind = true;
      }
    }
  }
}

void Metal4GraphicsSystem::OnDraw(const DrawCallInfo& info) {
  if (!impl_->initialized.load(std::memory_order_acquire) || info.index_count == 0U ||
      impl_->command_processor == nullptr) {
    return;
  }

  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    // CRIT-04: Guarantee frame slot is active before any texture/mesh/constant transient view
    // allocation so BeginFrame() can never reset transient_view_slot_offset after Draw 1 binds!
    if (!impl_->EnsureFrameActiveLocked()) {
      return;
    }
    RegisterFile& regs = impl_->command_processor->register_file();
    impl_->MaybeGrowEdramCanvasForDrawLocked(regs);

    // Route kRectangleList, kQuadList, sized kPointList, and kTrianglePatch/kQuadPatch/kLinePatch
    // through Metal 4.1 Object+Mesh (MTL4MeshRenderPipelineDescriptor) / compute tess+memexport!
    if (impl_->TryDispatchMeshOrTessDrawLocked(info, regs)) {
      return;
    }

    const bool needs_prim_conv = PrimitiveNeedsConversion(info.primitive_type);
    const PrimitiveType target_prim_type =
        needs_prim_conv ? ConvertedPrimitiveType(info.primitive_type) : info.primitive_type;
    bool prim_supported = false;
    MTLPrimitiveType mtl_prim = MapPrimitiveType(target_prim_type, &prim_supported);
    if (!prim_supported) {
      return;
    }

    if (impl_->active_vs_hash == 0U) {
      return;
    }

    // D3D9-GAP-12: CullMode::kFrontAndBack culls all faces on face-cullable topologies (skipping
    // rasterization while preserving vertex memexport side effects).
    const PaSuScModeCntl su_mode = regs.pa_su_sc_mode_cntl();
    const bool cull_all_faces = (su_mode.cull_mode() == CullMode::kFrontAndBack) &&
                                IsFaceCullableTopology(info.primitive_type);
    if (cull_all_faces && !impl_->active_vs_uses_memexport) {
      impl_->front_and_back_culled_draws.fetch_add(1U, std::memory_order_relaxed);
      return;
    }

    // D3D9-GAP-12: Explicit dual-mode FillMode::kPoint (D3DFILL_POINT) renders polygon vertices as
    // points when PA_SU_SC_MODE_CNTL::poly_mode != 0.
    const bool point_fill_override =
        (su_mode.poly_mode() != 0U) && (su_mode.polymode_front_ptype() == FillMode::kPoint) &&
        (mtl_prim == MTLPrimitiveTypeTriangle || mtl_prim == MTLPrimitiveTypeTriangleStrip);
    if (point_fill_override) {
      mtl_prim = MTLPrimitiveTypePoint;
    }

    const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
    const bool depth_active_now = IsDepthStencilActive(regs);
    const bool pure_vs_memexport =
        impl_->active_vs_uses_memexport && !impl_->active_ps_uses_memexport &&
        !impl_->viz_query_active && !impl_->zpd_counting_active &&
        ((edram_mode == EdramMode::kNop) || (regs.rb_color_mask().raw == 0U && !depth_active_now));
    const bool raster_enabled = !cull_all_faces && !pure_vs_memexport &&
                                (edram_mode != EdramMode::kNop) && (impl_->active_ps_hash != 0U);
    if (raster_enabled && impl_->active_ps_hash == 0U) {
      return;
    }

    // Skip pure no-op draws (D3D9 device init / inter-pass dummy draws with RB_COLOR_MASK == 0,
    // depth/stencil inactive, no memexport, no occlusion queries) so they never open spurious
    // render passes or poison EdramTileTracker with stale format/MSAA state.
    if (edram_mode != EdramMode::kNop && regs.rb_color_mask().raw == 0U && !depth_active_now &&
        !impl_->active_vs_uses_memexport && !impl_->active_ps_uses_memexport &&
        !impl_->viz_query_active && !impl_->zpd_counting_active) {
      return;
    }

    // Resolve and GPU-untile any dirty texture cache bindings BEFORE opening/continuing render
    // pass.
    if ((impl_->active_vs_texture_mask | impl_->active_ps_texture_mask) != 0U) {
      impl_->BindTexturesBeforeRenderPassLocked(regs);
    }
    if (impl_->active_vs_rgb_vfetch_count != 0U &&
        impl_->context.impl()->TransientViewSlotsRemaining() <
            impl_->active_vs_rgb_vfetch_count + 64U) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (!impl_->EnsureFrameActiveLocked()) {
        return;
      }
      if ((impl_->active_vs_texture_mask | impl_->active_ps_texture_mask) != 0U) {
        impl_->BindTexturesBeforeRenderPassLocked(regs);
      }
    }

    if (impl_->active_render_encoder != nil &&
        impl_->barrier_tracker.NeedsRenderEncoderSplitForRead(
            ResourceDomain::kGuestRam, GpuStage::kVertex | GpuStage::kFragment,
            /*aliased_read=*/false)) {
      impl_->EndRenderEncoderLocked();
    }

    const bool encoder_ready =
        pure_vs_memexport ? impl_->EnsureAttachmentlessMemexportEncoderLocked()
                          : impl_->EnsureRenderEncoderLocked(regs, /*force_tier_a=*/false,
                                                             FastClearRemapMode::kNone, &info);
    if (!encoder_ready) {
      return;
    }
    (void)EmitReadBarriersOnEncoder(impl_->active_render_encoder, &impl_->barrier_tracker,
                                    ResourceDomain::kGuestRam,
                                    GpuStage::kVertex | GpuStage::kFragment);

    if (impl_->argument_tables_dirty) {
      [impl_->active_render_encoder setArgumentTable:impl_->context.impl()->vertex_argument_table
                                            atStages:MTLRenderStageVertex];
      [impl_->active_render_encoder setArgumentTable:impl_->context.impl()->fragment_argument_table
                                            atStages:MTLRenderStageFragment];
      impl_->argument_tables_dirty = false;
    }

    const std::uint32_t dirty_flags = regs.ConsumeDirtyFlags();

    // Check if pipeline lookup is needed (skipped entirely on steady-state draw hot path!).
    const std::uint64_t spec_gen = impl_->pipeline_cache.SpecializationGeneration();
    const bool blend_or_rt_dirty =
        (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kShaderConfig) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRasterizer))) != 0U;

    if (impl_->pipeline_dirty || impl_->last_bound_pso == nil || blend_or_rt_dirty ||
        spec_gen != impl_->last_seen_spec_gen ||
        impl_->last_pipeline_key.rov_edram_mode != impl_->active_pass_is_rov ||
        impl_->last_pipeline_key.rasterization_enabled != raster_enabled ||
        impl_->last_pipeline_key.depth_only_pass != (edram_mode == EdramMode::kDepthOnly)) {
      const RenderPipelineKey key =
          impl_->BuildRenderPipelineKeyLocked(regs, raster_enabled, impl_->active_pass_is_rov);

      if (impl_->pipeline_dirty || impl_->last_bound_pso == nil ||
          spec_gen != impl_->last_seen_spec_gen || key != impl_->last_pipeline_key) {
        const RenderPipelineLookupResult pso_res =
            impl_->pipeline_cache.GetOrCreateRenderPipeline(key);
        if (!pso_res.ok) {
          return;
        }

        if (pso_res.pipeline_handle != impl_->last_pipeline_handle ||
            impl_->last_bound_pso == nil) {
          id<MTLRenderPipelineState> pso =
              LookupPipelineStateObject(impl_->pipeline_cache, pso_res.pipeline_handle);
          if (pso == nil) {
            return;
          }
          [impl_->active_render_encoder setRenderPipelineState:pso];
          impl_->last_bound_pso = pso;
          impl_->last_pipeline_handle = pso_res.pipeline_handle;
        }

        impl_->last_pipeline_key = key;
        impl_->last_seen_spec_gen = spec_gen;
        impl_->pipeline_dirty = false;
      }
    }

    // Stamp read-only Metal 4.1 RGB* texture buffers for eligible 3-component vfetch streams.
    if (impl_->active_vs_rgb_vfetch_count != 0U &&
        (impl_->state_force_rebind ||
         (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kFetchConstants)) != 0U ||
         impl_->NeedsDynamicRgbVFetchRebindLocked(regs))) {
      impl_->BindRgbVFetchTextureBuffersLocked(regs, &info);
    }

    // Upload dirty constant banks into the shared ring buffer (zero Obj-C allocations).
    if (!impl_->UploadDirtyConstantsLocked(regs, dirty_flags, info.base_vertex)) {
      // Ring slice exhausted mid-frame: flush and retry in the next frame slot cleanly.
      if (!impl_->FlushAndRestoreOnDrawStateLocked(regs, info, pure_vs_memexport, raster_enabled,
                                                   edram_mode)) {
        impl_->constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
        XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                       "OnDraw: constant ring exhausted after flush during constant upload");
        return;
      }
    } else {
      if (impl_->state_force_rebind || dirty_flags != 0U || impl_->depth_bounds_dirty ||
          impl_->cached_vp_fast_clear_remap != FastClearRemapMode::kNone) {
        impl_->ApplyDynamicRenderStateLocked(regs, dirty_flags);
      }
      impl_->state_force_rebind = false;
      impl_->SyncVisibilityResultModeLocked(regs);
    }

    // Check whether PrimitiveProcessor index rewriting is required (non-Metal topologies or custom
    // primitive restart index).
    const bool reset_enabled = (regs.pa_su_sc_mode_cntl().raw & (1U << 21U)) != 0U;
    const std::uint32_t reset_index = regs.Read(Register::kVgtMultiPrimIbResetIndx);
    const bool needs_custom_reset_rewrite =
        reset_enabled && info.is_indexed() &&
        ((info.index_format == IndexFormat::kInt16 && (reset_index & 0xFFFFU) != 0xFFFFU) ||
         (info.index_format == IndexFormat::kInt32 &&
          reset_index != metal_primitive_restart_index_32));

    if (needs_prim_conv || needs_custom_reset_rewrite) {
      PrimitiveType converted_dst = target_prim_type;
      PrimitiveConversionResult conv{};
      if (info.is_indexed()) {
        const std::size_t elem_bytes = (info.index_format == IndexFormat::kInt32) ? 4U : 2U;
        const std::size_t raw_bytes = static_cast<std::size_t>(info.index_count) * elem_bytes;
        std::span<const std::uint8_t> raw_span{};
        std::uint32_t base_byte_offset = 0U;
        if (info.index_source == IndexSource::kImmediate) {
          const std::size_t needed_bytes =
              xello::base::AlignUp(raw_bytes, static_cast<std::size_t>(4U));
          raw_span = std::span<const std::uint8_t>(
              reinterpret_cast<const std::uint8_t*>(info.inline_indices.data()),
              std::min(needed_bytes, info.inline_indices.size_bytes()));
        } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
          const std::uint32_t masked_phys =
              info.index_buffer_phys_addr & xello::memory::physical_address_mask;
          const std::uint32_t aligned_phys = masked_phys & ~3U;
          base_byte_offset = masked_phys & 3U;
          const std::size_t needed_bytes = xello::base::AlignUp(
              static_cast<std::size_t>(base_byte_offset) + raw_bytes, static_cast<std::size_t>(4U));
          const std::uint64_t avail =
              xello::memory::physical_ram_size - static_cast<std::uint64_t>(aligned_phys);
          raw_span = std::span<const std::uint8_t>(
              impl_->memory->physical_ram_backing_rw() + aligned_phys,
              static_cast<std::size_t>(std::min<std::uint64_t>(needed_bytes, avail)));
        }
        conv = ConvertPrimitiveIndices(info.primitive_type, info.index_format, info.index_endian,
                                       raw_span, info.index_count, reset_enabled, reset_index,
                                       impl_->converted_indices_scratch, &converted_dst,
                                       &impl_->rect_records_scratch, base_byte_offset);
      } else {
        // D3D9-GAP-02: Emit 0-based vertex indices because sys.vfetch_base_vertex applies
        // info.base_vertex exactly once in the translated VS prologue (supporting negative values).
        conv = ConvertPrimitiveIndices(info.primitive_type, info.index_count,
                                       impl_->converted_indices_scratch, &converted_dst,
                                       /*base_index=*/0U, &impl_->rect_records_scratch);
      }

      if (conv.output_index_count == 0U || impl_->converted_indices_scratch.empty()) {
        return;
      }

      bool conv_supported = false;
      MTLPrimitiveType conv_mtl_prim = MapPrimitiveType(converted_dst, &conv_supported);
      if (!conv_supported) {
        return;
      }
      if (point_fill_override && (conv_mtl_prim == MTLPrimitiveTypeTriangle ||
                                  conv_mtl_prim == MTLPrimitiveTypeTriangleStrip)) {
        conv_mtl_prim = MTLPrimitiveTypePoint;
      }

      const std::size_t out_bytes = impl_->converted_indices_scratch.size() * sizeof(std::uint32_t);
      ConstantRingSlice idx_slice = impl_->context.AllocateConstants(out_bytes, 16U);
      if (!idx_slice.valid()) {
        if (impl_->FlushAndRestoreOnDrawStateLocked(regs, info, pure_vs_memexport, raster_enabled,
                                                    edram_mode)) {
          idx_slice = impl_->context.AllocateConstants(out_bytes, 16U);
        }
        if (!idx_slice.valid()) {
          impl_->constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
          XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                         "OnDraw: constant ring exhausted for converted index buffer ({} bytes)",
                         out_bytes);
          return;
        }
      }
      std::memcpy(idx_slice.cpu_ptr, impl_->converted_indices_scratch.data(), out_bytes);

      // D3D9-GAP-02: Pass baseVertex:0 so Metal does not double-add VGT_INDX_OFFSET on top of
      // sys.vfetch_base_vertex in the VS prologue.
      [impl_->active_render_encoder
          drawIndexedPrimitives:conv_mtl_prim
                     indexCount:static_cast<NSUInteger>(conv.output_index_count)
                      indexType:MTLIndexTypeUInt32
                    indexBuffer:idx_slice.gpu_address
              indexBufferLength:static_cast<NSUInteger>(out_bytes)
                  instanceCount:1
                     baseVertex:0
                   baseInstance:0];
      impl_->converted_primitive_draws.fetch_add(1U, std::memory_order_relaxed);
      impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
    } else if (info.is_indexed()) {
      const bool is_u32 = (info.index_format == IndexFormat::kInt32);
      // D3D9-GAP-12: Metal always treats 0xFFFF in 16-bit strip index buffers as a primitive
      // restart cut. When Xenos multi_prim_ib_ena == 0, promote 16-bit strips containing 0xFFFF to
      // MTLIndexTypeUInt32 so vertex 65535 draws without spuriously cutting the strip.
      bool promote_u16_strip_to_u32 = false;
      if (!is_u32 && !reset_enabled &&
          (mtl_prim == MTLPrimitiveTypeTriangleStrip || mtl_prim == MTLPrimitiveTypeLineStrip)) {
        if (info.index_source == IndexSource::kImmediate) {
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            if (FetchIndex16FromWords(info.inline_indices, i, info.index_endian) == 0xFFFFU) {
              promote_u16_strip_to_u32 = true;
              break;
            }
          }
        } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
          const std::uint32_t masked_phys =
              info.index_buffer_phys_addr & xello::memory::physical_address_mask;
          const std::uint8_t* guest_ram_base = impl_->memory->physical_ram_backing_rw();
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            if (FetchGuestIndex16(guest_ram_base, xello::memory::physical_ram_size, masked_phys, i,
                                  info.index_endian) == 0xFFFFU) {
              promote_u16_strip_to_u32 = true;
              break;
            }
          }
        }
      }

      const MTLIndexType mtl_idx_type =
          (is_u32 || promote_u16_strip_to_u32) ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
      const std::size_t elem_bytes = (is_u32 || promote_u16_strip_to_u32) ? 4U : 2U;
      const std::size_t total_idx_bytes = static_cast<std::size_t>(info.index_count) * elem_bytes;

      MTLGPUAddress index_gpu_addr = 0U;
      auto index_buf_len = static_cast<NSUInteger>(total_idx_bytes);

      if (!promote_u16_strip_to_u32 && info.index_source == IndexSource::kDma &&
          info.index_endian == Endian::kNone && impl_->context.HasGuestRamBuffer() &&
          static_cast<std::uint64_t>(info.index_buffer_phys_addr) + total_idx_bytes <=
              impl_->context.GuestRamSizeBytes()) {
        // Zero-copy direct GPU address inside 512 MiB UMA guestRAMBuffer!
        index_gpu_addr = impl_->context.GuestRamGpuAddress() + info.index_buffer_phys_addr;
        impl_->indexed_draws_zero_copy.fetch_add(1U, std::memory_order_relaxed);
      } else {
        // Sprint #13 P0-GPU-01: Serve big-endian DMA index buffers (k8in16/k8in32) and promoted
        // 16-bit DMA strips from the dirty-page-tracked DMA index buffer cache (zero constant-ring
        // pressure!). Fall back to flush-and-retry constant-ring staging for immediate inline
        // indices or uncacheable buffers.
        if (info.index_source == IndexSource::kDma) {
          index_gpu_addr = impl_->ResolveCachedDmaIndexBufferLocked(
              info, is_u32, promote_u16_strip_to_u32, total_idx_bytes);
        }
        if (index_gpu_addr != 0U) {
          if (promote_u16_strip_to_u32) {
            impl_->strip_index_promotions.fetch_add(1U, std::memory_order_relaxed);
          }
          impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
        } else {
          ConstantRingSlice idx_slice = impl_->context.AllocateConstants(total_idx_bytes, 16U);
          if (!idx_slice.valid()) {
            if (impl_->FlushAndRestoreOnDrawStateLocked(regs, info, pure_vs_memexport,
                                                        raster_enabled, edram_mode)) {
              idx_slice = impl_->context.AllocateConstants(total_idx_bytes, 16U);
            }
            if (!idx_slice.valid()) {
              impl_->constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
              XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                             "OnDraw: constant ring exhausted for staged index buffer ({} bytes)",
                             total_idx_bytes);
              return;
            }
          }
          if (promote_u16_strip_to_u32) {
            auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
            if (info.index_source == IndexSource::kImmediate) {
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = static_cast<std::uint32_t>(
                    FetchIndex16FromWords(info.inline_indices, i, info.index_endian));
              }
            } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
              const std::uint32_t masked_phys =
                  info.index_buffer_phys_addr & xello::memory::physical_address_mask;
              const std::uint8_t* guest_ram_base = impl_->memory->physical_ram_backing_rw();
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = static_cast<std::uint32_t>(
                    FetchGuestIndex16(guest_ram_base, xello::memory::physical_ram_size, masked_phys,
                                      i, info.index_endian));
              }
            }
            impl_->strip_index_promotions.fetch_add(1U, std::memory_order_relaxed);
          } else if (info.index_source == IndexSource::kImmediate) {
            if (is_u32) {
              auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                const std::uint32_t raw =
                    (i < info.inline_indices.size()) ? info.inline_indices[i] : 0U;
                dst[i] = GpuEndianSwap32(raw, info.index_endian);
              }
            } else {
              auto* dst = static_cast<std::uint16_t*>(idx_slice.cpu_ptr);
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = FetchIndex16FromWords(info.inline_indices, i, info.index_endian);
              }
            }
          } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
            const std::uint32_t masked_phys =
                info.index_buffer_phys_addr & xello::memory::physical_address_mask;
            const std::uint8_t* guest_ram_base = impl_->memory->physical_ram_backing_rw();
            if (is_u32) {
              auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = FetchGuestIndex32(guest_ram_base, xello::memory::physical_ram_size,
                                           masked_phys, i, info.index_endian);
              }
            } else {
              auto* dst = static_cast<std::uint16_t*>(idx_slice.cpu_ptr);
              for (std::uint32_t i = 0U; i < info.index_count; ++i) {
                dst[i] = FetchGuestIndex16(guest_ram_base, xello::memory::physical_ram_size,
                                           masked_phys, i, info.index_endian);
              }
            }
          }
          index_gpu_addr = idx_slice.gpu_address;
          impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
        }
      }

      // D3D9-GAP-02: Pass baseVertex:0 / vertexStart:0 because sys.vfetch_base_vertex applies
      // VGT_INDX_OFFSET (info.base_vertex, incl. negative offsets) exactly once in the VS prologue.
      [impl_->active_render_encoder drawIndexedPrimitives:mtl_prim
                                               indexCount:info.index_count
                                                indexType:mtl_idx_type
                                              indexBuffer:index_gpu_addr
                                        indexBufferLength:index_buf_len
                                            instanceCount:1
                                               baseVertex:0
                                             baseInstance:0];
    } else {
      [impl_->active_render_encoder drawPrimitives:mtl_prim
                                       vertexStart:0
                                       vertexCount:info.index_count];
      impl_->non_indexed_draws.fetch_add(1U, std::memory_order_relaxed);
    }

    if (impl_->active_pass_is_rov) {
      impl_->barrier_tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                         /*resource_aliased=*/true);
    } else {
      impl_->barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
    }
    const bool memexport_active =
        impl_->active_vs_uses_memexport || impl_->active_ps_uses_memexport;
    if (memexport_active) {
      const GpuStage prod_stages =
          (impl_->active_vs_uses_memexport ? GpuStage::kVertex : GpuStage::kNone) |
          (impl_->active_ps_uses_memexport ? GpuStage::kFragment : GpuStage::kNone);
      impl_->barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, prod_stages,
                                         /*resource_aliased=*/true);
      // CRIT-03 / Metal 4.1 TBDR rule: On MTL4RenderCommandEncoder, intra-encoder
      // `barrierAfterEncoderStages:` only accepts geometry stages (Vertex | Object | Mesh) in
      // `afterEncoderStages`. For vertex memexport, synchronize intra-pass; for fragment memexport,
      // emit the queue-level producer barrier and end the render encoder so subsequent consumers
      // start a fresh MTLLoadActionLoad pass with queue-level coherence.
      if (impl_->active_vs_uses_memexport) {
        [impl_->active_render_encoder
            barrierAfterEncoderStages:MTLStageVertex
                  beforeEncoderStages:(MTLStageVertex | MTLStageFragment | MTLStageObject |
                                       MTLStageMesh)
                    visibilityOptions:(MTL4VisibilityOptionDevice |
                                       MTL4VisibilityOptionResourceAlias)];
      }
      if (impl_->active_vs_memexport_info.requires_device_alias_barrier ||
          impl_->active_ps_memexport_info.requires_device_alias_barrier) {
        const BarrierRecord prod = impl_->barrier_tracker.PlanProducerBarrier(
            ResourceDomain::kGuestRam, prod_stages,
            GpuStage::kVertex | GpuStage::kFragment | GpuStage::kDispatch | GpuStage::kBlit |
                GpuStage::kObject | GpuStage::kMesh,
            BarrierVisibility::kDeviceAndAlias);
        EmitBarrierOnEncoder(impl_->active_render_encoder, prod);
        if (!prod.IsNoOp()) {
          impl_->memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
        }
      }
      if (impl_->active_ps_uses_memexport) {
        impl_->EndRenderEncoderLocked();
      }
      impl_->MarkMemExportDirtyPagesLocked();
      impl_->frame_has_memexport = true;
      impl_->frame_has_gpu_memory_writes = true;
      impl_->memexport_draws.fetch_add(1U, std::memory_order_relaxed);
    }
    impl_->frame_has_draws = true;
    impl_->RecordDrawForZpdLocked(regs);
    impl_->color_dirty_for_readback = !impl_->active_pass_is_rov;
    impl_->swapped_since_last_draw = false;
    impl_->draws_executed.fetch_add(1U, std::memory_order_relaxed);
  }
}

void Metal4GraphicsSystem::OnResolve(const ResolveInfo& info) {
  impl_->resolves_executed.fetch_add(1U, std::memory_order_relaxed);
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (!impl_->initialized.load(std::memory_order_acquire) ||
        !impl_->edram_manager.IsInitialized()) {
      return;
    }

    impl_->has_seen_guest_resolve = true;
    impl_->MaybeGrowEdramCanvasForResolveLocked(info);
    const bool has_copy = (info.copy_control.copy_command() != CopyCommand::kNull);
    const bool do_color_clear = info.copy_control.color_clear_enable();
    const bool do_depth_clear = info.copy_control.depth_clear_enable();

    const std::uint32_t resolve_rt_idx = info.copy_control.copy_src_select() & 3U;
    const std::uint32_t src_base = info.is_depth_source() ? info.source_depth_info.depth_base()
                                                          : info.source_color_info.color_base();
    const bool active_enc_owns_src =
        (impl_->active_render_encoder != nil) && !impl_->active_pass_is_attachmentless_memexport &&
        (info.is_depth_source()
             ? (impl_->active_pass_depth_active && impl_->active_pass_depth_base == src_base)
             : (((impl_->active_edram_pass.color_target_mask & (1U << resolve_rt_idx)) != 0U) &&
                (impl_->active_pass_color_bases[resolve_rt_idx] == src_base)));
    const MsaaSamples src_msaa = info.surface_info.msaa_samples();
    bool was_rov = active_enc_owns_src && impl_->active_pass_is_rov;
    bool cross_role_alias = false;
    if (impl_->edram_rov_engine.IsInitialized()) {
      const auto& tile = impl_->edram_rov_engine.tier_policy().tile_tracker().tile(
          src_base & (edram_tile_count - 1U));
      cross_role_alias = (!info.is_depth_source() && tile.role == TileRole::kDepthStencil) ||
                         (info.is_depth_source() && tile.role != TileRole::kFree &&
                          tile.role != TileRole::kDepthStencil);
      const bool msaa_alias = !info.is_depth_source() && tile.role != TileRole::kFree &&
                              (tile.msaa_samples != src_msaa) &&
                              (GetFastEdramModeOverride() != EdramModeOverride::kTierA);
      if (!active_enc_owns_src && tile.role != TileRole::kFree &&
          tile.resident_tier == EdramTier::kTierB_BitExactROV) {
        was_rov = true;
      } else if (!was_rov && (cross_role_alias || msaa_alias) &&
                 tile.resident_tier == EdramTier::kTierA_NativeTBDR) {
        // Cross-role Tier-A resolve (e.g. 20e4 depth resolved as color with column swap) or MSAA
        // aliasing resolve (e.g. 1x eDRAM resolved as 4x MSAA for hardware 2x2 box downsampling):
        // materialize Tier-A attachments into raw eDRAM first for bit-exact ROV resolve.
        impl_->EndRenderEncoderLocked();
        if (impl_->edram_manager.MaterializeLiveTierAToRovForResolve()) {
          was_rov = true;
        }
      }
    }
    const ReadbackMode eff_mode = impl_->EffectiveReadbackMode();
    const std::uint32_t src_pitch = (info.surface_info.surface_pitch() != 0U)
                                        ? info.surface_info.surface_pitch()
                                        : impl_->edram_rt_width;

    auto decode_depth_clear = [&]() noexcept -> float {
      return (info.source_depth_info.depth_format() == DepthRenderTargetFormat::kD24FS8)
                 ? Float20e4To32(info.depth_clear_value.depth_clear())
                 : (static_cast<float>(info.depth_clear_value.depth_clear()) / 16777215.0F);
    };

    auto make_color_surf = [&](std::uint32_t eff_h) noexcept -> EdramSurfaceDesc {
      EdramSurfaceDesc surf{};
      surf.active = true;
      surf.is_depth = false;
      surf.edram_base = info.source_color_info.color_base();
      surf.pitch_pixels = src_pitch;
      surf.height_pixels = std::max(1U, std::min(impl_->edram_rt_height, eff_h));
      surf.msaa_samples = src_msaa;
      surf.color_format = info.source_color_info.color_format();
      return surf;
    };

    auto make_depth_surf = [&](std::uint32_t eff_h) noexcept -> EdramSurfaceDesc {
      EdramSurfaceDesc surf{};
      surf.active = true;
      surf.is_depth = true;
      surf.edram_base = info.source_depth_info.depth_base();
      surf.pitch_pixels = src_pitch;
      surf.height_pixels = std::max(1U, std::min(impl_->edram_rt_height, eff_h));
      surf.msaa_samples = src_msaa;
      surf.depth_format = info.source_depth_info.depth_format();
      return surf;
    };

    auto notify_clear_surface = [&](const EdramSurfaceDesc& surf) noexcept {
      impl_->edram_manager.ClearSurface(surf);
      if (impl_->edram_manager.rov_engine() != &impl_->edram_rov_engine) {
        impl_->edram_rov_engine.tier_policy().NotifyResolveClear(surf);
      }
    };

    auto queue_color_clear = [&](bool already_in_rov, std::uint32_t eff_h) {
      impl_->pending_color_clears[info.source_color_info.color_base()] = Impl::PendingColorClear{
          .rgba = UnpackClearColorArray(info.source_color_info.color_format(), info.clear_color,
                                        info.clear_color_hi),
          .format = info.source_color_info.color_format(),
          .pitch_pixels = src_pitch,
          .height_pixels = std::max(1U, std::min(impl_->edram_rt_height, eff_h)),
          .msaa_samples = src_msaa,
          .already_in_rov = already_in_rov,
      };
    };

    auto is_full_depth_rect = [&](std::uint32_t rx, std::uint32_t ry, std::uint32_t rw,
                                  std::uint32_t rh) noexcept -> bool {
      if (rx != 0U || ry != 0U) {
        return false;
      }
      const std::uint32_t depth_base = info.source_depth_info.depth_base();
      const std::uint32_t live_h = impl_->edram_manager.LiveTierASurfaceHeight(
          depth_base, /*is_depth=*/true, src_pitch, src_msaa);
      const std::uint32_t target_w = std::min(src_pitch, impl_->edram_rt_width);
      const std::uint32_t target_h =
          (live_h != 0U) ? live_h : std::min(impl_->rt_height, impl_->edram_rt_height);
      return (rw >= target_w) && (rh >= target_h);
    };

    auto queue_depth_clear = [&](bool already_in_rov, std::uint32_t eff_h) {
      impl_->pending_depth_clears[info.source_depth_info.depth_base()] = Impl::PendingDepthClear{
          .depth = decode_depth_clear(),
          .stencil = info.depth_clear_value.stencil_clear(),
          .raw_word = info.depth_clear_value.raw,
          .format = info.source_depth_info.depth_format(),
          .pitch_pixels = src_pitch,
          .height_pixels = std::max(1U, std::min(impl_->edram_rt_height, eff_h)),
          .msaa_samples = src_msaa,
          .already_in_rov = already_in_rov,
      };
    };

    auto encode_rov_clear_rect = [&](bool clear_c, bool clear_d, std::uint32_t rx, std::uint32_t ry,
                                     std::uint32_t rw, std::uint32_t rh) {
      if ((!clear_c && !clear_d) || !impl_->edram_rov_engine.IsInitialized() ||
          !impl_->EnsureFrameActiveLocked()) {
        return;
      }
      EdramRovClearRequest clr{};
      clr.rect_x = rx;
      clr.rect_y = ry;
      clr.rect_width = std::max(1U, rw);
      clr.rect_height = std::max(1U, rh);
      clr.msaa_samples = src_msaa;
      if (clear_c) {
        clr.clear_color = true;
        clr.color_edram_base = info.source_color_info.color_base();
        clr.color_format = info.source_color_info.color_format();
        clr.color_pitch_tiles = EdramSurfacePitchTiles(
            src_pitch, src_msaa, IsColorRenderTargetFormat64Bpp(clr.color_format));
        clr.clear_color_value =
            UnpackClearColorArray(clr.color_format, info.clear_color, info.clear_color_hi);
        clr.use_raw_color_words = true;
        clr.raw_color_lo = info.clear_color;
        clr.raw_color_hi = info.clear_color_hi;
      }
      if (clear_d) {
        clr.clear_depth = true;
        clr.clear_stencil = true;
        clr.depth_edram_base = info.source_depth_info.depth_base();
        clr.depth_format = info.source_depth_info.depth_format();
        clr.depth_pitch_tiles = EdramSurfacePitchTiles(src_pitch, src_msaa, false);
        clr.use_raw_depth_word = true;
        clr.raw_depth_word = info.depth_clear_value.raw;
        clr.clear_depth_value = decode_depth_clear();
        clr.clear_stencil_value = info.depth_clear_value.stencil_clear();
      }
      (void)impl_->edram_rov_engine.EncodeRovClear(clr);
    };

    // P0-6 mode `none`: skip CPU-visible guest RAM resolve copy while honoring requested eDRAM
    // clears.
    if (has_copy && eff_mode == ReadbackMode::kNone) {
      impl_->readback_skipped_resolves.fetch_add(1U, std::memory_order_relaxed);
      const EdramColorResolveRequest creq = EdramManager::BuildColorResolveRequest(
          info, impl_->edram_rt_width, impl_->edram_rt_height);
      const std::uint32_t eff_h =
          std::max(1U, std::min(impl_->edram_rt_height, creq.rect_y + creq.rect_height));
      if (was_rov && impl_->edram_rov_engine.IsInitialized()) {
        impl_->EndRenderEncoderLocked();
        encode_rov_clear_rect(do_color_clear, do_depth_clear, creq.rect_x, creq.rect_y,
                              creq.rect_width, creq.rect_height);
      } else if (do_color_clear || do_depth_clear) {
        impl_->EndRenderEncoderLocked();
      }

      if (do_color_clear) {
        notify_clear_surface(make_color_surf(eff_h));
        queue_color_clear(/*already_in_rov=*/was_rov && impl_->edram_rov_engine.IsInitialized(),
                          eff_h);
      }
      if (do_depth_clear) {
        if (is_full_depth_rect(creq.rect_x, creq.rect_y, creq.rect_width, creq.rect_height)) {
          notify_clear_surface(make_depth_surf(eff_h));
          queue_depth_clear(/*already_in_rov=*/was_rov && impl_->edram_rov_engine.IsInitialized(),
                            eff_h);
        } else if (!was_rov && impl_->EnsureFrameActiveLocked()) {
          (void)impl_->edram_manager.ClearDepthRect(
              info.source_depth_info.depth_base(), src_msaa, creq.rect_x, creq.rect_y,
              creq.rect_width, creq.rect_height, decode_depth_clear(),
              info.depth_clear_value.stencil_clear(), &impl_->barrier_tracker);
        }
      }
      return;
    }

    // Hardware-behavioral UMA readback policy (100% title-agnostic, zero TitleID branching):
    //   - `none`: skips guest RAM copy resolves (`has_copy == false` above).
    //   - `fast`: strictly zero-stall async resolve (retires on SwapSurface or PM4_MEM_WRITE
    //   fence).
    //   - `full`: commits & awaits MTLSharedEvent immediately on every copy resolve.
    //   - `auto`: commits & awaits MTLSharedEvent immediately on small non-depth color resolves
    //     (<= 512x320 px, e.g. thumbnails, auto-exposure histograms, HUD/reflection probes) for
    //     microsecond UMA CPU visibility, while keeping large shadow/post/depth resolves zero-stall
    //     async (`fast`) until swap or explicit PM4_MEM_WRITE fence retirement.
    const ReadbackMode configured_mode = impl_->ConfiguredReadbackMode();
    auto finalize_readback_sync = [&](bool dispatched_resolve, std::uint32_t res_w,
                                      std::uint32_t res_h, std::uint32_t dest_base_bytes,
                                      ColorFormat dest_format) {
      if (!has_copy || !dispatched_resolve) {
        return;
      }
      impl_->frame_has_gpu_memory_writes = true;
      const bool explicit_full = (configured_mode == ReadbackMode::kFull);
      const std::uint64_t res_pixels =
          static_cast<std::uint64_t>(res_w) * static_cast<std::uint64_t>(res_h);
      // Preserve open Tier-A MTLStorageModeMemoryless passes (e.g. multi-sample 2x/4x MSAA tile
      // resolves issued before a clearing resolve), since flushing ends the encoder and discards
      // on-chip Memoryless tile contents.
      const bool open_memoryless_pass =
          (impl_->active_render_encoder != nil) && impl_->active_edram_pass.color_is_memoryless;
      const bool is_gpu_consumed_rt =
          (dest_base_bytes != 0U &&
           (impl_->gpu_sampled_resolve_targets.contains(dest_base_bytes) ||
            impl_->gpu_sampled_resolve_targets.contains(dest_base_bytes & 0xFFFFF000U))) ||
          IsHdrOrFloatResolveFormat(dest_format);
      const bool auto_small_color_readback = (configured_mode == ReadbackMode::kAuto) &&
                                             !open_memoryless_pass && !info.is_depth_source() &&
                                             !is_gpu_consumed_rt && (res_pixels > 0ULL) &&
                                             (res_pixels <= 512ULL * 320ULL);
      if (explicit_full || auto_small_color_readback) {
        (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
        impl_->readback_full_resolves.fetch_add(1U, std::memory_order_relaxed);
      } else {
        impl_->readback_fast_resolves.fetch_add(1U, std::memory_order_relaxed);
      }
    };

    if (was_rov && impl_->edram_rov_engine.IsInitialized()) {
      impl_->EndRenderEncoderLocked();
      bool dispatched = false;
      std::uint32_t rov_res_w = 0U;
      std::uint32_t rov_res_h = 0U;
      std::uint32_t rov_dest_base = 0U;
      ColorFormat rov_dest_format = info.copy_dest_info.copy_dest_format();
      if (impl_->context.HasGuestRamBuffer() && has_copy && impl_->EnsureFrameActiveLocked()) {
        if (info.is_depth_source()) {
          const EdramDepthTransferRequest dreq = EdramManager::BuildDepthResolveRequest(
              info, impl_->edram_rt_width, impl_->edram_rt_height);
          rov_res_w = dreq.rect_width;
          rov_res_h = dreq.rect_height;
          rov_dest_base = dreq.guest_base_bytes;
          const std::uint32_t eff_h =
              std::max(1U, std::min(impl_->edram_rt_height, dreq.rect_y + dreq.rect_height));
          EdramRovDepthTransferRequest rreq{};
          rreq.edram_base = dreq.edram_base;
          rreq.edram_pitch_tiles = EdramSurfacePitchTiles(src_pitch, dreq.msaa_samples, false);
          rreq.msaa_samples = dreq.msaa_samples;
          rreq.depth_format = dreq.depth_format;
          rreq.guest_base_bytes = dreq.guest_base_bytes;
          rreq.guest_pitch_pixels = dreq.guest_pitch_pixels;
          rreq.rect_x = dreq.rect_x;
          rreq.rect_y = dreq.rect_y;
          rreq.rect_width = dreq.rect_width;
          rreq.rect_height = dreq.rect_height;
          rreq.guest_offset_x = dreq.guest_offset_x;
          rreq.guest_offset_y = dreq.guest_offset_y;
          rreq.endian = dreq.endian;
          rreq.sample_select = dreq.sample_select;
          rreq.guest_tiled = dreq.guest_tiled;
          rreq.include_stencil = dreq.include_stencil;
          rreq.clear_after_resolve = dreq.clear_after_resolve;
          rreq.clear_depth_word = info.depth_clear_value.raw;
          dispatched = impl_->edram_rov_engine.EncodeRovResolveDepthToGuest(rreq);
          if (dreq.clear_after_resolve) {
            if (is_full_depth_rect(dreq.rect_x, dreq.rect_y, dreq.rect_width, dreq.rect_height)) {
              notify_clear_surface(make_depth_surf(eff_h));
              queue_depth_clear(/*already_in_rov=*/dispatched, eff_h);
            }
          }
          if (do_color_clear) {
            encode_rov_clear_rect(/*clear_c=*/true, /*clear_d=*/false, dreq.rect_x, dreq.rect_y,
                                  dreq.rect_width, dreq.rect_height);
            notify_clear_surface(make_color_surf(eff_h));
            if (dreq.rect_x == 0U && dreq.rect_y == 0U) {
              queue_color_clear(/*already_in_rov=*/true, eff_h);
            }
          }
        } else {
          const EdramColorResolveRequest creq = EdramManager::BuildColorResolveRequest(
              info, impl_->edram_rt_width, impl_->edram_rt_height);
          rov_res_w = creq.rect_width;
          rov_res_h = creq.rect_height;
          rov_dest_base = creq.dest_base_bytes;
          rov_dest_format = creq.dest_format;
          const std::uint32_t eff_h =
              std::max(1U, std::min(impl_->edram_rt_height, creq.rect_y + creq.rect_height));
          EdramRovColorResolveRequest rreq{};
          rreq.edram_base = info.source_color_info.color_base();
          rreq.src_rt_format = creq.src_rt_format;
          rreq.msaa_samples = src_msaa;
          rreq.edram_pitch_tiles = EdramSurfacePitchTiles(
              src_pitch, rreq.msaa_samples, IsColorRenderTargetFormat64Bpp(rreq.src_rt_format));
          rreq.dest_base_bytes = creq.dest_base_bytes;
          rreq.dest_pitch_pixels = creq.dest_pitch_pixels;
          rreq.rect_x = creq.rect_x;
          rreq.rect_y = creq.rect_y;
          rreq.rect_width = creq.rect_width;
          rreq.rect_height = creq.rect_height;
          rreq.dest_offset_x = creq.dest_offset_x;
          rreq.dest_offset_y = creq.dest_offset_y;
          rreq.dest_format = creq.dest_format;
          rreq.endian = creq.endian;
          rreq.sample_select = creq.sample_select;
          rreq.exp_bias = creq.exp_bias;
          rreq.dest_tiled = creq.dest_tiled;
          rreq.dest_swap_rb = creq.dest_swap_rb;
          rreq.src_pwl_gamma = creq.src_pwl_gamma;
          rreq.dst_pwl_gamma = creq.dst_pwl_gamma;
          rreq.signed_dest = creq.signed_dest;
          rreq.edram_expand_32 = creq.edram_expand_32;
          rreq.integer_dest = creq.integer_dest;
          rreq.raw_copy = cross_role_alias && creq.dest_format == ColorFormat::k_8_8_8_8 &&
                          creq.src_rt_format == ColorRenderTargetFormat::k_8_8_8_8 &&
                          !creq.dest_swap_rb && creq.exp_bias == 0;
          rreq.clear_edram_after_resolve = creq.clear_edram_after_resolve;
          rreq.clear_write_mask = creq.clear_write_mask;
          rreq.clear_color = creq.clear_color;
          dispatched = impl_->edram_rov_engine.EncodeRovResolveColorToGuest(rreq);
          if (dispatched && creq.dest_base_bytes != 0U) {
            const std::uint32_t declared_h = info.copy_dest_pitch.copy_dest_height();
            const std::uint32_t safe_declared_h =
                (declared_h > 0U && declared_h <= 8192U) ? declared_h : 0U;
            const std::uint32_t rec_w = std::max(1U, creq.rect_width + creq.dest_offset_x);
            const std::uint32_t rec_h =
                std::max({1U, creq.rect_height + creq.dest_offset_y, safe_declared_h});
            auto& rec = impl_->last_resolved_surfaces[creq.dest_base_bytes];
            const bool is_subtile = (creq.dest_offset_x != 0U || creq.dest_offset_y != 0U);
            rec.phys_base = creq.dest_base_bytes;
            rec.width = (is_subtile && rec.width > 0U) ? std::max(rec.width, rec_w) : rec_w;
            rec.height = (is_subtile && rec.height > 0U) ? std::max(rec.height, rec_h) : rec_h;
            rec.pitch_pixels = (creq.dest_pitch_pixels != 0U) ? creq.dest_pitch_pixels : rec.width;
            rec.format = creq.dest_format;
            rec.endian = creq.endian;
            rec.tiled = creq.dest_tiled;
            rec.swap_rb = creq.dest_swap_rb;
            rec.src_is_pwl_gamma =
                (info.source_color_info.color_format() == ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
            impl_->last_resolved_color_phys = creq.dest_base_bytes;
          }
          if (creq.clear_edram_after_resolve) {
            notify_clear_surface(make_color_surf(eff_h));
            if (creq.rect_x == 0U && creq.rect_y == 0U && (creq.clear_write_mask & 0xFU) == 0xFU) {
              queue_color_clear(/*already_in_rov=*/dispatched, eff_h);
            }
          }
          if (do_depth_clear) {
            encode_rov_clear_rect(/*clear_c=*/false, /*clear_d=*/true, creq.rect_x, creq.rect_y,
                                  creq.rect_width, creq.rect_height);
            if (is_full_depth_rect(creq.rect_x, creq.rect_y, creq.rect_width, creq.rect_height)) {
              notify_clear_surface(make_depth_surf(eff_h));
              queue_depth_clear(/*already_in_rov=*/true, eff_h);
            }
          }
        }
      } else if (do_color_clear || do_depth_clear) {
        const EdramColorResolveRequest creq = EdramManager::BuildColorResolveRequest(
            info, impl_->edram_rt_width, impl_->edram_rt_height);
        const std::uint32_t eff_h =
            std::max(1U, std::min(impl_->edram_rt_height, creq.rect_y + creq.rect_height));
        encode_rov_clear_rect(do_color_clear, do_depth_clear, creq.rect_x, creq.rect_y,
                              creq.rect_width, creq.rect_height);
        if (do_color_clear) {
          notify_clear_surface(make_color_surf(eff_h));
          if (creq.rect_x == 0U && creq.rect_y == 0U && (creq.clear_write_mask & 0xFU) == 0xFU) {
            queue_color_clear(/*already_in_rov=*/true, eff_h);
          }
        }
        if (do_depth_clear) {
          if (is_full_depth_rect(creq.rect_x, creq.rect_y, creq.rect_width, creq.rect_height)) {
            notify_clear_surface(make_depth_surf(eff_h));
            queue_depth_clear(/*already_in_rov=*/true, eff_h);
          }
        }
      }
      finalize_readback_sync(dispatched, rov_res_w, rov_res_h, rov_dest_base, rov_dest_format);
      return;
    }

    if (info.is_depth_source()) {
      // Compute depth resolve (Depth32Float_Stencil8 -> D24FS8 20e4 / D24S8 in guestRAMBuffer).
      impl_->EndRenderEncoderLocked();
      const EdramDepthTransferRequest dreq = EdramManager::BuildDepthResolveRequest(
          info, impl_->edram_rt_width, impl_->edram_rt_height);
      const std::uint32_t eff_h =
          std::max(1U, std::min(impl_->edram_rt_height, dreq.rect_y + dreq.rect_height));
      bool dispatched = false;
      if (impl_->context.HasGuestRamBuffer() && has_copy && impl_->EnsureFrameActiveLocked()) {
        // Consume any queued depth clear (e.g. after a Tier-B ROV depth resolve-clear de-escalated
        // these tiles back to Tier-A) before reading the Tier-A depth attachment into guest RAM.
        const std::uint32_t depth_base = info.source_depth_info.depth_base();
        if (const auto dit = impl_->pending_depth_clears.find(depth_base);
            dit != impl_->pending_depth_clears.end()) {
          EdramRenderPassRequest clr_req{};
          clr_req.width = std::max(impl_->rt_width,
                                   std::min(impl_->edram_rt_width, dreq.rect_x + dreq.rect_width));
          clr_req.height = std::max(impl_->rt_height, eff_h);
          clr_req.msaa_samples = src_msaa;
          clr_req.transient_color = false;
          clr_req.transient_depth = false;
          clr_req.enable_depth_stencil = true;
          clr_req.clear_color.fill(false);
          clr_req.clear_depth = true;
          clr_req.clear_stencil = true;
          clr_req.clear_depth_value = dit->second.depth;
          clr_req.clear_stencil_value = dit->second.stencil;
          clr_req.force_tier_a = true;
          clr_req.pass_desc.depth_target = EdramSurfaceDesc{
              .active = true,
              .is_depth = true,
              .cleared_before_load = true,
              .edram_base = depth_base,
              .pitch_pixels = src_pitch,
              .height_pixels = eff_h,
              .msaa_samples = src_msaa,
              .depth_format = info.source_depth_info.depth_format(),
          };
          EdramActivePassInfo dummy_pass{};
          if (impl_->edram_manager.PrepareRenderPass(clr_req, &dummy_pass)) {
            id<MTL4CommandBuffer> cmd_buf = impl_->context.impl()->ActiveCommandBuffer();
            MTL4RenderPassDescriptor* rp_desc = GetEdramRenderPassDescriptor(impl_->edram_manager);
            rp_desc.visibilityResultBuffer = nil;
            id<MTL4RenderCommandEncoder> clr_enc =
                [cmd_buf renderCommandEncoderWithDescriptor:rp_desc];
            if (clr_enc != nil) {
              clr_enc.label = @"Xello-TierA-PendingDepthClear";
              [clr_enc endEncoding];
              impl_->barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget,
                                                 GpuStage::kFragment);
            }
          }
          impl_->pending_depth_clears.erase(dit);
        }
        dispatched = impl_->edram_manager.ResolveDepthToGuestRam(dreq, &impl_->barrier_tracker);
      }
      if (do_depth_clear) {
        if (is_full_depth_rect(dreq.rect_x, dreq.rect_y, dreq.rect_width, dreq.rect_height)) {
          notify_clear_surface(make_depth_surf(eff_h));
          queue_depth_clear(/*already_in_rov=*/false, eff_h);
        } else if (!dispatched && impl_->EnsureFrameActiveLocked()) {
          // Sub-rect depth clear without a dispatched ResolveDepthToGuestRam: clear ONLY the
          // bounded rect in GPU depth_tex, preserving surrounding depth/stencil pixels!
          (void)impl_->edram_manager.ClearDepthRect(
              info.source_depth_info.depth_base(), src_msaa, dreq.rect_x, dreq.rect_y,
              dreq.rect_width, dreq.rect_height, dreq.clear_depth_value, dreq.clear_stencil_value,
              &impl_->barrier_tracker);
        }
      }
      if (do_color_clear) {
        notify_clear_surface(make_color_surf(eff_h));
        queue_color_clear(/*already_in_rov=*/false, eff_h);
      }
      finalize_readback_sync(dispatched, dreq.rect_width, dreq.rect_height, dreq.guest_base_bytes,
                             info.copy_dest_info.copy_dest_format());
      return;
    }

    // CRIT-06: On-chip Tile Shader color resolve straight from Apple Silicon Tile Memory into
    // guestRAMBuffer. If active_render_encoder was previously closed (e.g., by a preceding depth
    // resolve or mid-frame texture upload), reopen a persistent MTLLoadActionLoad Tier-A render
    // pass instead of silently dropping the color resolve!
    const EdramColorResolveRequest creq =
        EdramManager::BuildColorResolveRequest(info, impl_->edram_rt_width, impl_->edram_rt_height);
    const std::uint32_t eff_h =
        std::max(1U, std::min(impl_->edram_rt_height, creq.rect_y + creq.rect_height));
    bool resolved_in_tile = false;
    if (impl_->context.HasGuestRamBuffer() && has_copy) {
      const bool active_enc_has_rt =
          (impl_->active_render_encoder != nil) &&
          !impl_->active_pass_is_attachmentless_memexport &&
          ((impl_->active_edram_pass.color_target_mask & (1U << resolve_rt_idx)) != 0U) &&
          (impl_->active_pass_color_bases[resolve_rt_idx] == info.source_color_info.color_base());
      const bool reopened_for_resolve = !active_enc_has_rt;
      if (reopened_for_resolve) {
        impl_->EndRenderEncoderLocked();
        (void)impl_->ReopenTierARenderEncoderForResolveLocked(info);
      }
      if (impl_->active_render_encoder != nil) {
        if (DispatchEdramTileColorResolve(impl_->edram_manager, impl_->active_render_encoder, creq,
                                          &impl_->barrier_tracker)) {
          resolved_in_tile = true;
          if (creq.dest_base_bytes != 0U) {
            const std::uint32_t declared_h = info.copy_dest_pitch.copy_dest_height();
            const std::uint32_t safe_declared_h =
                (declared_h > 0U && declared_h <= 8192U) ? declared_h : 0U;
            const std::uint32_t rec_w = std::max(1U, creq.rect_width + creq.dest_offset_x);
            const std::uint32_t rec_h =
                std::max({1U, creq.rect_height + creq.dest_offset_y, safe_declared_h});
            auto& rec = impl_->last_resolved_surfaces[creq.dest_base_bytes];
            const bool is_subtile = (creq.dest_offset_x != 0U || creq.dest_offset_y != 0U);
            rec.phys_base = creq.dest_base_bytes;
            rec.width = (is_subtile && rec.width > 0U) ? std::max(rec.width, rec_w) : rec_w;
            rec.height = (is_subtile && rec.height > 0U) ? std::max(rec.height, rec_h) : rec_h;
            rec.pitch_pixels = (creq.dest_pitch_pixels != 0U) ? creq.dest_pitch_pixels : rec.width;
            rec.format = creq.dest_format;
            rec.endian = creq.endian;
            rec.tiled = creq.dest_tiled;
            rec.swap_rb = creq.dest_swap_rb;
            rec.src_is_pwl_gamma =
                (info.source_color_info.color_format() == ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
            impl_->last_resolved_color_phys = creq.dest_base_bytes;
          }
          // Tile shader replaced the bound render pipeline on the active encoder.
          impl_->last_bound_pso = nil;
          impl_->argument_tables_dirty = true;
        }
        if (reopened_for_resolve) {
          impl_->EndRenderEncoderLocked();
        }
      }
    }

    if (do_color_clear) {
      // End any open Tier-A encoder so the next draw opens a fresh pass through PrepareRenderPass,
      // keeping EdramTileTracker, live_tier_a_surfaces, and Tier-B ROV clears coherent.
      impl_->EndRenderEncoderLocked();
      notify_clear_surface(make_color_surf(eff_h));
      if (!resolved_in_tile ||
          (creq.rect_x == 0U && creq.rect_y == 0U && (creq.clear_write_mask & 0xFU) == 0xFU)) {
        queue_color_clear(/*already_in_rov=*/false, eff_h);
      }
    }
    if (do_depth_clear) {
      impl_->EndRenderEncoderLocked();
      if (is_full_depth_rect(creq.rect_x, creq.rect_y, creq.rect_width, creq.rect_height)) {
        notify_clear_surface(make_depth_surf(eff_h));
        queue_depth_clear(/*already_in_rov=*/false, eff_h);
      } else if (impl_->EnsureFrameActiveLocked()) {
        // Sub-rect depth clear: preserve surrounding depth/stencil pixels via rect-bounded clear!
        (void)impl_->edram_manager.ClearDepthRect(
            info.source_depth_info.depth_base(), src_msaa, creq.rect_x, creq.rect_y,
            creq.rect_width, creq.rect_height, decode_depth_clear(),
            info.depth_clear_value.stencil_clear(), &impl_->barrier_tracker);
      }
    }
    finalize_readback_sync(resolved_in_tile, creq.rect_width, creq.rect_height,
                           creq.dest_base_bytes, creq.dest_format);
  }
}

void Metal4GraphicsSystem::OnMemoryWrite(std::uint32_t /*physical_addr*/, std::uint64_t /*value*/,
                                         bool /*is_64bit*/, Endian /*endian*/) {
  impl_->memory_writes.fetch_add(1U, std::memory_order_relaxed);
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    // Ensure GPU draws/resolves/memexports encoded in the current frame retire before committing a
    // PM4_MEM_WRITE / PM4_EVENT_WRITE_SHD / PM4_EVENT_WRITE_EXT fence dword, because titles (e.g.
    // MT Framework RE5 / RE:Rev2) poll these fence writes before reusing dynamic ring-buffered
    // vertex/index/texture allocations in guest RAM.
    if (impl_->frame_has_draws || impl_->frame_has_gpu_memory_writes ||
        impl_->frame_has_memexport || !impl_->pending_deferred_mem_writes.empty()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
    } else if (impl_->last_gpu_memory_write_fence > impl_->context.CompletedFenceValue()) {
      (void)impl_->context.WaitForFence(impl_->last_gpu_memory_write_fence, 5000U);
    }
  }
}

bool Metal4GraphicsSystem::OnDeferredMemoryWrite(std::uint32_t physical_addr,
                                                 std::span<const std::uint32_t> raw_words,
                                                 Endian endian) {
  if (raw_words.empty() || !impl_->initialized.load(std::memory_order_acquire)) {
    return false;
  }
  const std::uint64_t byte_len =
      static_cast<std::uint64_t>(raw_words.size()) * sizeof(std::uint32_t);
  if (byte_len > xello::memory::physical_ram_size ||
      static_cast<std::uint64_t>(physical_addr) + byte_len > xello::memory::physical_ram_size) {
    return false;
  }

  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->context.HasGuestRamBuffer() ||
      static_cast<std::uint64_t>(physical_addr) + byte_len > impl_->context.GuestRamSizeBytes()) {
    return false;
  }

  const bool has_pending_gpu_work =
      impl_->frame_has_draws || impl_->frame_has_gpu_memory_writes || impl_->frame_has_memexport ||
      !impl_->pending_deferred_mem_writes.empty() ||
      (impl_->last_gpu_memory_write_fence > impl_->context.CompletedFenceValue());
  if (!has_pending_gpu_work) {
    return false;
  }

  impl_->memory_writes.fetch_add(1U, std::memory_order_relaxed);
  const auto word_offset = static_cast<std::uint32_t>(impl_->pending_deferred_mem_words.size());
  for (const std::uint32_t w : raw_words) {
    impl_->pending_deferred_mem_words.push_back(GpuEndianSwap32(w, endian));
  }
  impl_->pending_deferred_mem_writes.push_back(Impl::DeferredMemWriteEntry{
      .phys_addr = physical_addr,
      .word_offset = word_offset,
      .word_count = static_cast<std::uint32_t>(raw_words.size()),
  });
  impl_->frame_has_gpu_memory_writes = true;
  return true;
}

void Metal4GraphicsSystem::OnRingIdle() {
  if (!impl_->initialized.load(std::memory_order_acquire)) {
    return;
  }
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (!impl_->pending_deferred_mem_writes.empty()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    }
  }
}

void Metal4GraphicsSystem::OnEventWrite(std::uint32_t /*event_type*/) {
  impl_->event_writes.fetch_add(1U, std::memory_order_relaxed);
}

void Metal4GraphicsSystem::OnVizQuery(const VizQueryInfo& info) {
  if (!impl_->initialized.load(std::memory_order_acquire)) {
    return;
  }
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->visibility_result_buffer == nil || impl_->visibility_result_cpu_ptr == nullptr) {
      return;
    }

    if (!info.is_end) {
      if (impl_->viz_slots_used_this_frame >= Impl::k_viz_query_slot_pool) {
        (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      }
      const std::uint32_t slot = impl_->next_viz_query_slot;
      impl_->next_viz_query_slot = (slot + 1U) % Impl::k_viz_query_slot_pool;
      ++impl_->viz_slots_used_this_frame;
      impl_->visibility_result_cpu_ptr[slot] = 0ULL;
      impl_->active_viz_query_slot = slot;
      impl_->viz_query_active = true;
      if (impl_->active_render_encoder != nil && impl_->command_processor != nullptr) {
        impl_->SyncVisibilityResultModeLocked(impl_->command_processor->register_file());
      }
      return;
    }

    // End visibility query: disable counting, flush & await GPU completion, and write exact count.
    const std::uint32_t slot = impl_->active_viz_query_slot;
    if (impl_->active_render_encoder != nil && impl_->encoder_vis_mode_active) {
      [impl_->active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled
                                                     offset:0];
      impl_->encoder_vis_mode_active = false;
    }
    impl_->viz_query_active = false;
    (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);

    const std::uint64_t sample_count = impl_->visibility_result_cpu_ptr[slot];
    impl_->visibility_result_cpu_ptr[slot] = 0ULL;

    std::uint32_t phys_addr = 0U;
    if (impl_->memory != nullptr && impl_->memory->IsInitialized() && info.guest_addr != 0U &&
        CommandProcessor::NormalizePhysicalAddress(info.guest_addr, &phys_addr) &&
        phys_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U)) {
      const auto clamped =
          static_cast<std::uint32_t>(std::min<std::uint64_t>(sample_count, 0x7FFFFFFFULL));
      const std::uint32_t word = pm4_viz_query_done_bit | clamped;
      const std::uint32_t encoded = GpuEndianSwap32(word, info.endian);
      std::memcpy(impl_->memory->TranslatePhysical(phys_addr), &encoded, sizeof(encoded));
      impl_->NotifyGpuMemoryWriteLocked(phys_addr, sizeof(encoded));
      impl_->viz_queries_resolved.fetch_add(1U, std::memory_order_relaxed);
    }
  }
}

bool Metal4GraphicsSystem::HandlesEventWriteZpd() const noexcept {
  return impl_ != nullptr && impl_->initialized.load(std::memory_order_acquire) &&
         impl_->visibility_result_buffer != nil && impl_->visibility_result_cpu_ptr != nullptr &&
         impl_->memory != nullptr && impl_->memory->IsInitialized();
}

void Metal4GraphicsSystem::OnEventWriteZpd(std::uint32_t /*event_type*/, std::uint32_t guest_addr) {
  impl_->event_writes.fetch_add(1U, std::memory_order_relaxed);
  if (!impl_->initialized.load(std::memory_order_acquire)) {
    return;
  }
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->visibility_result_buffer == nil || impl_->visibility_result_cpu_ptr == nullptr) {
      return;
    }

    if (impl_->draws_since_last_zpd > 0U) {
      if (impl_->active_render_encoder != nil && impl_->encoder_vis_mode_active &&
          !impl_->viz_query_active) {
        [impl_->active_render_encoder setVisibilityResultMode:MTLVisibilityResultModeDisabled
                                                       offset:0];
        impl_->encoder_vis_mode_active = false;
      }
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      impl_->HarvestCompletedZpdSlotLocked();
    } else {
      // Zero ZPD-counted draws were encoded since the last completed GPU drain, so the shared
      // visibility slot has no pending GPU writes; skip the redundant synchronous GPU stall while
      // enabling counting for subsequent draws and writing the exact LE 8-dword report.
      impl_->zpd_zero_draw_skips.fetch_add(1U, std::memory_order_relaxed);
    }
    // Enable hardware counting on subsequent draws so Begin/End ZPD pairs measure exact sample
    // deltas.
    impl_->zpd_counting_active = true;
    if (impl_->active_render_encoder != nil && impl_->command_processor != nullptr) {
      impl_->SyncVisibilityResultModeLocked(impl_->command_processor->register_file());
    }

    std::uint32_t phys_addr = 0U;
    if (impl_->memory == nullptr || !impl_->memory->IsInitialized() || guest_addr == 0U ||
        !CommandProcessor::NormalizePhysicalAddress(guest_addr, &phys_addr) ||
        phys_addr > (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 4U)) {
      return;
    }

    const bool has_full_block =
        phys_addr <= (static_cast<std::uint32_t>(xello::memory::physical_ram_size) - 32U);
    std::uint8_t* dst_base = impl_->memory->TranslatePhysical(phys_addr);

    // Authentic Xenos PM4_EVENT_WRITE_ZPD writes an 8-dword (32-byte) depth sample count report
    // unconditionally in LITTLE-ENDIAN (`Endian::kNone`):
    //   dwords[0..3] (+0x00..+0x0F): 0 (ZFail / Total / StencilFail; never 0x80000000|count!)
    //   dwords[4]    (+0x10):        ZPass_A 32-bit running sample count (LE)
    //   dwords[5]    (+0x14):        ZPass_B 32-bit running sample count = 0 (LE)
    //   dwords[6..7] (+0x18..+0x1F): 0 (LE)
    // Retail Xbox 360 D3D9 (`D3DQuery_Occlusion`) pre-fills END `+0x10`/`+0x14` with BIG-ENDIAN
    // `0xFFFFFEED`, polls via BE `lwz` until `!(r10 == 0xFFFFFEED && r9 == 0xFFFFFEED)`, then
    // byte-swaps `+0x10`/`+0x14` from LE and loads START `+0x30`/`+0x34` via LE `lwbrx`.
    const auto zpass_u32 = static_cast<std::uint32_t>(impl_->zpd_running_sample_count);
    const std::uint32_t zpass_le = GpuEndianSwap32(zpass_u32, Endian::kNone);
    if (has_full_block) {
      const std::array<std::uint32_t, 8U> report = {0U, 0U, 0U, 0U, zpass_le, 0U, 0U, 0U};
      std::memcpy(dst_base, report.data(), sizeof(report));
      impl_->NotifyGpuMemoryWriteLocked(phys_addr, sizeof(report));
    } else {
      std::memcpy(dst_base, &zpass_le, sizeof(zpass_le));
      impl_->NotifyGpuMemoryWriteLocked(phys_addr, sizeof(zpass_le));
    }
    impl_->zpd_events_resolved.fetch_add(1U, std::memory_order_relaxed);
  }
}

void Metal4GraphicsSystem::OnSwap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                                  std::uint32_t height) {
  OnSwapSurface(SwapSurfaceInfo{
      .frontbuffer_ptr = frontbuffer_ptr,
      .width = width,
      .height = height,
      .has_fetch = false,
  });
}

void Metal4GraphicsSystem::OnSwapSurface(const SwapSurfaceInfo& surface) {
  std::uint32_t eff_w = surface.width;
  std::uint32_t eff_h = surface.height;
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    (void)impl_->FlushAndPresentLocked(&surface, /*perform_readback=*/true,
                                       /*wait_for_gpu=*/false);
    // Xbox 360 VdSwap never clears eDRAM; only reset frame-start clear flags for synthetic
    // no-frontbuffer Swap(0, w, h) harnesses that never execute guest resolves.
    if (!surface.has_fetch && surface.frontbuffer_ptr == 0U && !impl_->has_seen_guest_resolve) {
      impl_->frame_cleared_color = false;
      impl_->frame_cleared_depth = false;
    }
    impl_->swapped_since_last_draw = true;
    impl_->swaps_committed.fetch_add(1U, std::memory_order_relaxed);
    if (eff_w == 0U) {
      eff_w = (impl_->has_completed_readback && impl_->last_readback_width > 0U)
                  ? impl_->last_readback_width
                  : impl_->rt_width;
    }
    if (eff_h == 0U) {
      eff_h = (impl_->has_completed_readback && impl_->last_readback_height > 0U)
                  ? impl_->last_readback_height
                  : impl_->rt_height;
    }
  }

  const std::uint64_t next_count = impl_->swap_count.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  const SwapEventInfo info{
      .frontbuffer_ptr = surface.frontbuffer_ptr,
      .frontbuffer_width = eff_w,
      .frontbuffer_height = eff_h,
      .swap_count = next_count,
      .timestamp_ns = xello::base::QueryHostUptimeNs(),
  };

  SwapSurfaceInfo recorded_surface = surface;
  recorded_surface.width = eff_w;
  recorded_surface.height = eff_h;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->last_swap_info = info;
    impl_->last_swap_surface_info = recorded_surface;
  }

  FramePresentCallback present_cb;
  {
    std::scoped_lock lock(impl_->callback_mutex);
    present_cb = impl_->present_callback;
  }
  if (present_cb) {
    present_cb(eff_w, eff_h, next_count);
  }
}

void Metal4GraphicsSystem::OnFlushPendingWork() {
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
  }
}

bool Metal4GraphicsSystem::WaitForFence(std::uint64_t fence_value, std::uint64_t timeout_ns) {
  const std::uint64_t timeout_ms =
      (timeout_ns == 0U) ? 5000U : std::max<std::uint64_t>(1U, timeout_ns / 1000000ULL);
  return impl_->context.WaitForFence(fence_value, timeout_ms);
}

void Metal4GraphicsSystem::OnInterrupt(std::uint32_t cpu_mask) {
  // CRITICAL DEADLOCK GUARD (e.g., D3DDevice::InsertCallback):
  // Titles emit MEMWR -> PM4_INTERRUPT -> PM4_WAIT_REG_MEM(slot == 0). Ensure any deferred GPU
  // memory writes have committed and retired into zero-copy guest RAM BEFORE invoking the guest
  // interrupt handler, releasing render_mutex prior to cb(...) to avoid any lock inversion.
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->initialized.load(std::memory_order_acquire) &&
        (!impl_->pending_deferred_mem_writes.empty() ||
         impl_->last_deferred_mem_write_fence > impl_->context.CompletedFenceValue())) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
    }
  }
  VBlankCallback cb;
  {
    std::scoped_lock lock(impl_->callback_mutex);
    cb = impl_->interrupt_callback;
  }
  if (cb) {
    cb(swap_interrupt_source, cpu_mask);
  }
}

void Metal4GraphicsSystem::OnInvalidateState(std::uint32_t /*state_mask*/) {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->state_force_rebind = true;
  impl_->pipeline_dirty = true;
}

bool Metal4GraphicsSystem::IsInitialized() const noexcept {
  return impl_->initialized.load(std::memory_order_acquire);
}

CommandProcessor* Metal4GraphicsSystem::command_processor() noexcept {
  return impl_->command_processor.get();
}

const CommandProcessor* Metal4GraphicsSystem::command_processor() const noexcept {
  return impl_->command_processor.get();
}

Metal4Context* Metal4GraphicsSystem::context() noexcept { return &impl_->context; }

const Metal4Context* Metal4GraphicsSystem::context() const noexcept { return &impl_->context; }

Metal4BarrierTracker* Metal4GraphicsSystem::barrier_tracker() noexcept {
  return &impl_->barrier_tracker;
}

const Metal4BarrierTracker* Metal4GraphicsSystem::barrier_tracker() const noexcept {
  return &impl_->barrier_tracker;
}

PipelineCache* Metal4GraphicsSystem::pipeline_cache() noexcept { return &impl_->pipeline_cache; }

const PipelineCache* Metal4GraphicsSystem::pipeline_cache() const noexcept {
  return &impl_->pipeline_cache;
}

EdramManager* Metal4GraphicsSystem::edram_manager() noexcept { return &impl_->edram_manager; }

const EdramManager* Metal4GraphicsSystem::edram_manager() const noexcept {
  return &impl_->edram_manager;
}

EdramRovEngine* Metal4GraphicsSystem::edram_rov_engine() noexcept {
  return &impl_->edram_rov_engine;
}

const EdramRovEngine* Metal4GraphicsSystem::edram_rov_engine() const noexcept {
  return &impl_->edram_rov_engine;
}

EdramTierPolicy* Metal4GraphicsSystem::edram_tier_policy() noexcept {
  return &impl_->edram_rov_engine.tier_policy();
}

const EdramTierPolicy* Metal4GraphicsSystem::edram_tier_policy() const noexcept {
  return &impl_->edram_rov_engine.tier_policy();
}

MeshPipelineManager* Metal4GraphicsSystem::mesh_pipeline_manager() noexcept {
  return &impl_->mesh_pipeline_manager;
}

const MeshPipelineManager* Metal4GraphicsSystem::mesh_pipeline_manager() const noexcept {
  return &impl_->mesh_pipeline_manager;
}

TextureCache* Metal4GraphicsSystem::texture_cache() noexcept { return &impl_->texture_cache; }

const TextureCache* Metal4GraphicsSystem::texture_cache() const noexcept {
  return &impl_->texture_cache;
}

MetalFxPresenter* Metal4GraphicsSystem::metalfx_presenter() noexcept {
  return &impl_->metalfx_presenter;
}

const MetalFxPresenter* Metal4GraphicsSystem::metalfx_presenter() const noexcept {
  return &impl_->metalfx_presenter;
}

NeuralOpticalFlowEstimator* Metal4GraphicsSystem::neural_optical_flow() noexcept {
  return &impl_->neural_optical_flow;
}

const NeuralOpticalFlowEstimator* Metal4GraphicsSystem::neural_optical_flow() const noexcept {
  return &impl_->neural_optical_flow;
}

Metal4DisplayLink* Metal4GraphicsSystem::display_link() noexcept { return &impl_->display_link; }

const Metal4DisplayLink* Metal4GraphicsSystem::display_link() const noexcept {
  return &impl_->display_link;
}

bool Metal4GraphicsSystem::OpenTitleShaderArchive(std::uint32_t title_id,
                                                  const std::filesystem::path& cache_dir) {
  SetActiveTitleId(title_id);
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->pipeline_cache.IsInitialized()) {
    return false;
  }
  std::scoped_lock lock(impl_->render_mutex);
  impl_->EndRenderEncoderLocked();
  const bool ok = impl_->pipeline_cache.OpenTitleArchive(title_id, cache_dir);
  // BUG-10: Reset all cached PSO handles/pointers whenever PipelineCache reloads/reopens a title
  // archive so subsequent draws never bind a stale retired MTLRenderPipelineState.
  impl_->last_bound_pso = nil;
  impl_->last_pipeline_handle = 0U;
  impl_->last_pipeline_key = RenderPipelineKey{};
  impl_->last_guest_mesh_pso = nil;
  impl_->last_guest_mesh_key = RenderPipelineKey{};
  impl_->last_guest_tess_pso = nil;
  impl_->last_guest_tess_is_line = false;
  impl_->last_guest_tess_key = RenderPipelineKey{};
  impl_->pipeline_dirty = true;
  impl_->state_force_rebind = true;
  impl_->argument_tables_dirty = true;
  return ok;
}

bool Metal4GraphicsSystem::FlushTitleShaderArchiveAsync() {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->pipeline_cache.IsInitialized()) {
    return false;
  }
  return impl_->pipeline_cache.FlushTitleArchiveAsync();
}

bool Metal4GraphicsSystem::FlushTitleShaderArchiveSync(std::string* error_out) {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->pipeline_cache.IsInitialized()) {
    if (error_out != nullptr) {
      *error_out = "Metal4GraphicsSystem is not initialized";
    }
    return false;
  }
  return impl_->pipeline_cache.FlushTitleArchiveSync(error_out);
}

bool Metal4GraphicsSystem::AttachPresentationLayer(void* ca_metal_layer) {
  DisplayLinkConfig link_cfg{};
  DisplayLayerConfig layer_cfg{};
  {
    std::scoped_lock lock(impl_->state_mutex);
    link_cfg = impl_->config.display_link_config;
    link_cfg.frame_rate_range = FrameRateRangeConfig::ForFrameInterpolation(
        impl_->target_fps, impl_->frame_interpolation_enabled);
    layer_cfg = impl_->active_layer_config;
    layer_cfg.request_hdr_edr = impl_->hdr_edr_enabled;
    layer_cfg.display_max_edr_headroom = QuerySystemMaxEdrHeadroom();
    impl_->active_layer_config = layer_cfg;
  }
  Metal4Context* ctx = impl_->context.IsInitialized() ? &impl_->context : nullptr;
  impl_->SyncLayerDrawableSize();
  const bool ok = impl_->display_link.AttachToMetalLayer(ca_metal_layer, ctx, link_cfg, layer_cfg);
  if (ok && ca_metal_layer != nullptr) {
    impl_->SyncLayerDrawableSize();
    impl_->presentation_layer_attached.store(true, std::memory_order_release);
    Impl* raw_impl = impl_.get();
    impl_->display_link.SetCallback(
        [raw_impl](const DisplayLinkUpdate& upd) { raw_impl->HandleDisplayLinkUpdate(upd); });
  } else {
    impl_->presentation_layer_attached.store(false, std::memory_order_release);
    impl_->display_link.SetCallback(nullptr);
  }
  return ok;
}

void Metal4GraphicsSystem::DetachPresentationLayer() {
  impl_->presentation_layer_attached.store(false, std::memory_order_release);
  impl_->display_link.SetCallback(nullptr);
  StopDisplayLinkRunLoopInternal(impl_->display_link);
  std::array<std::uint64_t, Impl::k_vrr_present_slots> pending_fences{};
  {
    std::scoped_lock vlock(impl_->vrr_present_mutex);
    pending_fences = impl_->vrr_present_fences;
  }
  if (impl_->context.IsInitialized()) {
    for (const std::uint64_t fence : pending_fences) {
      if (fence > 0U) {
        (void)impl_->context.WaitForFence(fence, 5000U);
      }
    }
  }
  std::scoped_lock lock(impl_->render_mutex);
  {
    std::scoped_lock vlock(impl_->vrr_present_mutex);
    impl_->vrr_present_fences.fill(0U);
    impl_->snapshot_vrr_read_fence.fill(0U);
    impl_->has_present_snapshot = false;
    impl_->last_snapshot_tex = nil;
    impl_->last_snapshot_meta = Impl::PresentSourceMeta{};
    impl_->vrr_fallback_tex = nil;
    impl_->vrr_fallback_meta = Impl::PresentSourceMeta{};
    impl_->interp_history_reset_needed = true;
    impl_->interp_frames_since_reset = 0U;
    impl_->real_frame_pending_after_interp = false;
    impl_->stalled_vrr_ticks_on_same_gen = 0U;
  }
  impl_->neural_optical_flow.ResetHistory();
  impl_->display_link.Detach();
}

bool Metal4GraphicsSystem::HasAttachedPresentationLayer() const noexcept {
  return impl_->display_link.HasAttachedLayer();
}

void Metal4GraphicsSystem::SetUpscalerMode(UpscalerMode mode) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->upscaler_mode = mode;
  }
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.upscaler_mode = mode;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
}

UpscalerMode Metal4GraphicsSystem::GetUpscalerMode() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->upscaler_mode;
}

void Metal4GraphicsSystem::SetFrameInterpolationEnabled(bool enabled) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->frame_interpolation_enabled = enabled;
  }
  {
    std::scoped_lock vlock(impl_->vrr_present_mutex);
    impl_->interp_history_reset_needed = true;
    impl_->interp_frames_since_reset = 0U;
    impl_->real_frame_pending_after_interp = false;
  }
  impl_->neural_optical_flow.ResetHistory();
  impl_->display_link.SetFrameInterpolationPacing(enabled);
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.enable_frame_interpolation = enabled;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
}

bool Metal4GraphicsSystem::IsFrameInterpolationEnabled() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->frame_interpolation_enabled;
}

void Metal4GraphicsSystem::SetNeuralOpticalFlowEnabled(bool enabled) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->neural_optical_flow_enabled = enabled;
  }
  if (enabled) {
    impl_->EnsureNeuralOpticalFlowInitialized();
  }
  impl_->neural_optical_flow.ResetHistory();
  {
    std::scoped_lock vlock(impl_->vrr_present_mutex);
    impl_->interp_history_reset_needed = true;
    impl_->interp_frames_since_reset = 0U;
    impl_->real_frame_pending_after_interp = false;
  }
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.enable_neural_optical_flow = enabled;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
}

bool Metal4GraphicsSystem::IsNeuralOpticalFlowEnabled() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->neural_optical_flow_enabled;
}

bool Metal4GraphicsSystem::IsNeuralOpticalFlowActive() const noexcept {
  bool enabled = false;
  {
    std::scoped_lock lock(impl_->state_mutex);
    enabled = impl_->neural_optical_flow_enabled;
  }
  return enabled && impl_->neural_optical_flow.IsActive();
}

void Metal4GraphicsSystem::SetHdrEdrEnabled(bool enabled) {
  DisplayLayerConfig layer_cfg{};
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->hdr_edr_enabled = enabled;
    impl_->active_layer_config.request_hdr_edr = enabled;
    impl_->active_layer_config.display_max_edr_headroom = QuerySystemMaxEdrHeadroom();
    layer_cfg = impl_->active_layer_config;
  }
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.enable_hdr_edr = enabled;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
  if (impl_->display_link.HasAttachedLayer()) {
    (void)impl_->display_link.ReconfigureLayer(layer_cfg);
  }
}

bool Metal4GraphicsSystem::IsHdrEdrEnabled() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->hdr_edr_enabled;
}

void Metal4GraphicsSystem::SetTargetFps(std::uint32_t target_fps) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->target_fps = target_fps;
  }
  impl_->display_link.SetTargetFps(target_fps);
}

std::uint32_t Metal4GraphicsSystem::GetTargetFps() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->target_fps;
}

void Metal4GraphicsSystem::SetReadbackMode(ReadbackMode mode) noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  impl_->has_explicit_readback_mode = true;
  impl_->explicit_readback_mode = mode;
}

ReadbackMode Metal4GraphicsSystem::GetReadbackMode() const noexcept {
  return impl_->ConfiguredReadbackMode();
}

ReadbackMode Metal4GraphicsSystem::GetEffectiveReadbackMode() const noexcept {
  return impl_->EffectiveReadbackMode();
}

EdramTierDecision Metal4GraphicsSystem::BeginEdramPassTier(
    const EdramPassDesc& pass_desc) noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  return impl_->BeginEdramPassTierLocked(pass_desc);
}

void Metal4GraphicsSystem::NotifyEdramResolveClear(const EdramSurfaceDesc& surface) noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->edram_manager.ClearSurface(surface);
  if (impl_->edram_manager.rov_engine() != &impl_->edram_rov_engine) {
    impl_->edram_rov_engine.tier_policy().NotifyResolveClear(surface);
  }
}

void Metal4GraphicsSystem::NotifyEdramFullClear() noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->edram_manager.ClearTiles(0U, edram_tile_count);
  if (impl_->edram_manager.rov_engine() != &impl_->edram_rov_engine) {
    impl_->edram_rov_engine.tier_policy().NotifyFullClear();
  }
  impl_->pending_color_clears.clear();
  impl_->pending_depth_clears.clear();
  impl_->has_seen_guest_resolve = false;
  impl_->frame_cleared_color = false;
  impl_->frame_cleared_depth = false;
}

void Metal4GraphicsSystem::SetMemExportStreamOverride(
    std::uint32_t stream_index, const ucode::MemExportStreamDesc& desc) noexcept {
  if (stream_index >= ucode::max_memexport_streams) {
    return;
  }
  std::scoped_lock lock(impl_->render_mutex);
  impl_->memexport_overrides[stream_index] = desc;
  impl_->state_force_rebind = true;
}

void Metal4GraphicsSystem::ClearMemExportStreamOverrides() noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  for (auto& ov : impl_->memexport_overrides) {
    ov.reset();
  }
  impl_->state_force_rebind = true;
}

bool Metal4GraphicsSystem::DispatchComputeMemExport(std::uint64_t vs_hash,
                                                    std::uint32_t thread_count,
                                                    bool wait_for_cpu_read) {
  if (!impl_->initialized.load(std::memory_order_acquire) || thread_count == 0U ||
      impl_->command_processor == nullptr || !impl_->context.HasGuestRamBuffer()) {
    return false;
  }

  const ComputePipelineLookupResult pso_res =
      impl_->pipeline_cache.GetOrCreateComputeMemExportPipeline(vs_hash);
  if (!pso_res.ok) {
    return false;
  }
  id<MTLComputePipelineState> comp_pso =
      LookupComputePipelineStateObject(impl_->pipeline_cache, pso_res.pipeline_handle);
  if (comp_pso == nil) {
    return false;
  }

  std::scoped_lock lock(impl_->render_mutex);
  impl_->EndRenderEncoderLocked();
  if (!impl_->EnsureFrameActiveLocked()) {
    return false;
  }

  RegisterFile& regs = impl_->command_processor->register_file();
  impl_->active_vs_memexport_info = pso_res.memexport_info;
  impl_->active_vs_uses_memexport = pso_res.memexport_info.active;

  // Upload system constants, VS float constants, and 1344-byte fetch+memexport constants.
  PopulateSystemConstants(regs, /*base_vertex=*/0, impl_->edram_rt_width, impl_->edram_rt_height,
                          GetConfiguredHalfPixelOffset(), &impl_->cached_sys_layout);
  const auto vs_raw = regs.VsConstantsRaw();
  PackFetchConstants(regs, &impl_->cached_fetch_layout);
  impl_->PopulateMemExportStreamsLocked(regs, &impl_->cached_fetch_layout);
  ConstantRingSlice sys_slice{};
  ConstantRingSlice vs_slice{};
  ConstantRingSlice fetch_slice{};
  for (int attempt = 0; attempt < 2; ++attempt) {
    sys_slice = impl_->context.AllocateConstants(sizeof(ucode::XelloSystemConstantsLayout), 256U);
    vs_slice = impl_->context.AllocateConstants(vs_raw.size_bytes(), 256U);
    fetch_slice = impl_->context.AllocateConstants(sizeof(ucode::XelloFetchConstantsLayout), 256U);
    if (sys_slice.valid() && vs_slice.valid() && fetch_slice.valid()) {
      std::memcpy(sys_slice.cpu_ptr, &impl_->cached_sys_layout, sizeof(impl_->cached_sys_layout));
      std::memcpy(vs_slice.cpu_ptr, vs_raw.data(), vs_raw.size_bytes());
      std::memcpy(fetch_slice.cpu_ptr, &impl_->cached_fetch_layout,
                  sizeof(impl_->cached_fetch_layout));
      break;
    }
    if (attempt == 0) {
      impl_->constant_ring_flushes.fetch_add(1U, std::memory_order_relaxed);
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
      if (impl_->EnsureFrameActiveLocked()) {
        continue;
      }
    }
    impl_->constant_ring_drops.fetch_add(1U, std::memory_order_relaxed);
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "DispatchComputeMemExport: constant ring exhausted after flush");
    return false;
  }

  id<MTL4CommandBuffer> cmd_buf = impl_->context.impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  comp_enc.label = @"Xello-ComputeMemExport";

  impl_->barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
  (void)EmitReadBarriersOnEncoder(comp_enc, &impl_->barrier_tracker, ResourceDomain::kGuestRam,
                                  GpuStage::kDispatch, /*aliased_read=*/true);

  id<MTL4ArgumentTable> comp_tbl = impl_->context.impl()->compute_argument_table;
  [comp_tbl setAddress:sys_slice.gpu_address atIndex:ucode::system_constants_buffer_index];
  [comp_tbl setAddress:vs_slice.gpu_address atIndex:ucode::float_constants_buffer_index];
  [comp_tbl setAddress:fetch_slice.gpu_address atIndex:ucode::fetch_constants_buffer_index];
  [comp_tbl setAddress:impl_->context.GuestRamGpuAddress() atIndex:ucode::guest_ram_buffer_index];

  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:comp_pso];
  const NSUInteger tg_w = std::min<NSUInteger>(64U, comp_pso.maxTotalThreadsPerThreadgroup);
  [comp_enc dispatchThreads:MTLSizeMake(thread_count, 1, 1)
      threadsPerThreadgroup:MTLSizeMake(std::max<NSUInteger>(1U, tg_w), 1, 1)];

  impl_->barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                                     /*resource_aliased=*/true);
  const BarrierRecord prod_bar = impl_->barrier_tracker.PlanProducerBarrier(
      ResourceDomain::kGuestRam, GpuStage::kDispatch,
      GpuStage::kVertex | GpuStage::kFragment | GpuStage::kDispatch | GpuStage::kBlit,
      BarrierVisibility::kDeviceAndAlias);
  EmitBarrierOnEncoder(comp_enc, prod_bar);
  if (!prod_bar.IsNoOp()) {
    impl_->memexport_barriers.fetch_add(1U, std::memory_order_relaxed);
  }
  [comp_enc endEncoding];
  impl_->barrier_tracker.EndEncoder();

  impl_->MarkMemExportDirtyPagesLocked();
  impl_->memexport_draws.fetch_add(1U, std::memory_order_relaxed);
  impl_->frame_has_memexport = true;
  impl_->frame_has_gpu_memory_writes = true;
  impl_->frame_has_draws = true;

  if (wait_for_cpu_read) {
    const std::uint64_t fence =
        impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
    return fence > 0U;
  }
  return true;
}

std::uint64_t Metal4GraphicsSystem::FlushMemExportForCpuRead(bool wait_for_gpu) {
  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->context.IsInitialized()) {
    return 0U;
  }
  if (impl_->context.IsFrameActive() || impl_->frame_has_draws || impl_->frame_has_memexport ||
      !impl_->pending_deferred_mem_writes.empty()) {
    return impl_->FlushFrameLocked(/*perform_readback=*/false, wait_for_gpu);
  }
  const std::uint64_t fence = impl_->context.SignalFence();
  if (fence > 0U) {
    impl_->memexport_shared_events.fetch_add(1U, std::memory_order_relaxed);
    if (wait_for_gpu) {
      (void)impl_->context.WaitForFence(fence, 5000U);
    }
  }
  return fence;
}

void Metal4GraphicsSystem::SetDepthBounds(float min_bound, float max_bound) noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->depth_bounds_min = std::clamp(min_bound, 0.0F, 1.0F);
  impl_->depth_bounds_max = std::clamp(std::max(impl_->depth_bounds_min, max_bound), 0.0F, 1.0F);
  impl_->depth_bounds_dirty = true;
}

bool Metal4GraphicsSystem::ResizeRenderTarget(std::uint32_t width, std::uint32_t height) {
  bool ok = false;
  {
    std::scoped_lock lock(impl_->render_mutex);
    if (!impl_->context.IsInitialized()) {
      return false;
    }
    if (width == impl_->rt_width && height == impl_->rt_height) {
      ok = true;
    } else {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      impl_->pending_color_clears.clear();
      impl_->pending_depth_clears.clear();
      impl_->frame_cleared_color = false;
      impl_->frame_cleared_depth = false;
      impl_->color_dirty_for_readback = false;
      ok = impl_->AllocateRenderTargetsLocked(width, height);
    }
  }
  if (ok) {
    {
      std::scoped_lock slock(impl_->state_mutex);
      impl_->base_rt_width = width;
      impl_->base_rt_height = height;
    }
    impl_->SyncLayerDrawableSize(width, height);
    {
      std::scoped_lock vlock(impl_->vrr_present_mutex);
      impl_->interp_history_reset_needed = true;
      impl_->interp_frames_since_reset = 0U;
      impl_->real_frame_pending_after_interp = false;
    }
    impl_->neural_optical_flow.ResetHistory();
  }
  return ok;
}

std::uint32_t Metal4GraphicsSystem::RenderTargetWidth() const noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  return impl_->rt_width;
}

std::uint32_t Metal4GraphicsSystem::RenderTargetHeight() const noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  return impl_->rt_height;
}

bool Metal4GraphicsSystem::ReadbackLastFrameRGBA8(std::vector<std::uint8_t>* out_rgba,
                                                  std::uint32_t* out_width,
                                                  std::uint32_t* out_height) const {
  if (out_rgba == nullptr) {
    return false;
  }

  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->has_completed_readback) {
    return false;
  }

  if (!impl_->context.WaitForFence(impl_->last_readback_fence, 5000U)) {
    return false;
  }

  id<MTLBuffer> rb = impl_->readback_buffers[impl_->last_readback_slot];
  if (rb == nil) {
    return false;
  }

  const std::uint32_t w = impl_->last_readback_width;
  const std::uint32_t h = impl_->last_readback_height;
  const std::size_t row_bytes = static_cast<std::size_t>(w) * 4U;
  const std::size_t src_bpr = (impl_->readback_slot_bytes_per_row[impl_->last_readback_slot] != 0U)
                                  ? impl_->readback_slot_bytes_per_row[impl_->last_readback_slot]
                                  : impl_->readback_bytes_per_row;
  out_rgba->resize(row_bytes * static_cast<std::size_t>(h));

  const auto* src = static_cast<const std::uint8_t*>([rb contents]);
  for (std::uint32_t y = 0U; y < h; ++y) {
    std::uint8_t* dst_row = out_rgba->data() + (static_cast<std::size_t>(y) * row_bytes);
    std::memcpy(dst_row, src + (static_cast<std::size_t>(y) * src_bpr), row_bytes);
    // Xbox 360 display scanout (X8R8G8B8 / A8R8G8B8) is always opaque on TV/display output.
    for (std::uint32_t x = 0U; x < w; ++x) {
      dst_row[(static_cast<std::size_t>(x) * 4U) + 3U] = 0xFFU;
    }
  }

  if (out_width != nullptr) {
    *out_width = w;
  }
  if (out_height != nullptr) {
    *out_height = h;
  }
  return true;
}

void Metal4GraphicsSystem::SetFramePresentCallback(FramePresentCallback callback) {
  std::scoped_lock lock(impl_->callback_mutex);
  impl_->present_callback = std::move(callback);
}

void Metal4GraphicsSystem::ConfigureFrameCapture(std::optional<std::uint64_t> frame_index,
                                                 const std::filesystem::path& output_path) {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->config.capture_frame = frame_index;
  impl_->config.capture_output_path = output_path;
  impl_->context.ConfigureFrameCapture(frame_index, output_path);
}

bool Metal4GraphicsSystem::WaitUntilIdle(std::uint64_t timeout_ms) {
  bool cp_idle = true;
  if (impl_->command_processor != nullptr) {
    if (impl_->command_processor->IsWorkerRunning()) {
      cp_idle = impl_->command_processor->WaitUntilIdle(timeout_ms);
    } else {
      (void)impl_->command_processor->ProcessRingBufferOnce();
    }
  }
  {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->context.IsFrameActive() || !impl_->pending_deferred_mem_writes.empty()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
    } else {
      impl_->context.WaitForIdle(timeout_ms);
    }
  }
  return cp_idle;
}

Metal4GraphicsStats Metal4GraphicsSystem::Stats() const noexcept {
  Metal4GraphicsStats stats{};
  {
    std::scoped_lock render_lock(impl_->render_mutex);
    stats.draws_executed = impl_->draws_executed.load(std::memory_order_relaxed);
    stats.indexed_draws_zero_copy = impl_->indexed_draws_zero_copy.load(std::memory_order_relaxed);
    stats.indexed_draws_staged = impl_->indexed_draws_staged.load(std::memory_order_relaxed);
    stats.non_indexed_draws = impl_->non_indexed_draws.load(std::memory_order_relaxed);
    stats.converted_primitive_draws =
        impl_->converted_primitive_draws.load(std::memory_order_relaxed);
    stats.rgb_vfetch_views_stamped =
        impl_->rgb_vfetch_views_stamped.load(std::memory_order_relaxed);
    stats.resolves_executed = impl_->resolves_executed.load(std::memory_order_relaxed);
    stats.swaps_committed = impl_->swaps_committed.load(std::memory_order_relaxed);
    stats.memory_writes = impl_->memory_writes.load(std::memory_order_relaxed);
    stats.event_writes = impl_->event_writes.load(std::memory_order_relaxed);
    stats.viz_queries_resolved = impl_->viz_queries_resolved.load(std::memory_order_relaxed);
    stats.zpd_events_resolved = impl_->zpd_events_resolved.load(std::memory_order_relaxed);
    stats.zpd_zero_draw_skips = impl_->zpd_zero_draw_skips.load(std::memory_order_relaxed);
    stats.front_and_back_culled_draws =
        impl_->front_and_back_culled_draws.load(std::memory_order_relaxed);
    stats.strip_index_promotions = impl_->strip_index_promotions.load(std::memory_order_relaxed);
    stats.constant_ring_flushes = impl_->constant_ring_flushes.load(std::memory_order_relaxed);
    stats.constant_ring_drops = impl_->constant_ring_drops.load(std::memory_order_relaxed);
    stats.index_cache_hits = impl_->index_cache_hits.load(std::memory_order_relaxed);
    stats.index_cache_misses = impl_->index_cache_misses.load(std::memory_order_relaxed);
    stats.shader_loads = impl_->shader_loads.load(std::memory_order_relaxed);
    stats.tier_a_passes = impl_->tier_a_passes.load(std::memory_order_relaxed);
    stats.tier_b_passes = impl_->tier_b_passes.load(std::memory_order_relaxed);
    stats.tier_escalations = impl_->tier_escalations.load(std::memory_order_relaxed);
    stats.tier_deescalations = impl_->tier_deescalations.load(std::memory_order_relaxed);
    stats.mesh_shader_draws = impl_->mesh_shader_draws.load(std::memory_order_relaxed);
    stats.guest_mesh_shader_draws = impl_->guest_mesh_shader_draws.load(std::memory_order_relaxed);
    stats.tess_draws = impl_->tess_draws.load(std::memory_order_relaxed);
    stats.frontbuffer_swaps_presented =
        impl_->frontbuffer_swaps_presented.load(std::memory_order_relaxed);
    stats.memexport_draws = impl_->memexport_draws.load(std::memory_order_relaxed);
    stats.memexport_barriers = impl_->memexport_barriers.load(std::memory_order_relaxed);
    stats.memexport_shared_events = impl_->memexport_shared_events.load(std::memory_order_relaxed);
    stats.context = impl_->context.Stats();
    stats.barriers = impl_->barrier_tracker.Stats();
    stats.pipelines = impl_->pipeline_cache.Stats();
    stats.edram = impl_->edram_manager.Stats();
    stats.edram_rov = impl_->edram_rov_engine.Stats();
    stats.edram_tier_policy = impl_->edram_manager.tier_policy().Stats();
    stats.tier_a_passes = stats.edram_tier_policy.tier_a_passes;
    stats.tier_b_passes = stats.edram_tier_policy.tier_b_passes;
    stats.tier_escalations = stats.edram_tier_policy.escalations_to_tier_b;
    stats.tier_deescalations = stats.edram_tier_policy.deescalations_to_tier_a;
    stats.readback_fast_resolves = impl_->readback_fast_resolves.load(std::memory_order_relaxed);
    stats.readback_full_resolves = impl_->readback_full_resolves.load(std::memory_order_relaxed);
    stats.readback_skipped_resolves =
        impl_->readback_skipped_resolves.load(std::memory_order_relaxed);
    stats.effective_readback_mode = impl_->EffectiveReadbackMode();
    stats.mesh_pipeline = impl_->mesh_pipeline_manager.Stats();
    stats.textures = impl_->texture_cache.Stats();
    stats.metalfx = impl_->metalfx_presenter.Stats();
    stats.display_link = impl_->display_link.Stats();
  }
  const ResolvedDisplayLayerConfig resolved_layer = impl_->display_link.LayerConfig();
  {
    std::scoped_lock lock(impl_->state_mutex);
    stats.upscaler_mode = impl_->upscaler_mode;
    stats.frame_interpolation_enabled = impl_->frame_interpolation_enabled;
    stats.neural_optical_flow_enabled = impl_->neural_optical_flow_enabled;
    stats.hdr_edr_enabled = impl_->hdr_edr_enabled;
    stats.target_fps = impl_->target_fps;
  }
  const NeuralOpticalFlowStats nof_stats = impl_->neural_optical_flow.Stats();
  stats.neural_optical_flow_active =
      stats.neural_optical_flow_enabled && impl_->neural_optical_flow.IsActive();
  stats.metalfx_optical_flow_passes =
      std::max(stats.metalfx.optical_flow_passes_encoded, nof_stats.passes_encoded);
  stats.metalfx_last_optical_flow_gpu_ms = (nof_stats.last_gpu_ms > 0.0)
                                               ? nof_stats.last_gpu_ms
                                               : stats.metalfx.last_optical_flow_gpu_ms;
  stats.hdr_edr_active = resolved_layer.edr_active;
  stats.max_edr_headroom = resolved_layer.effective_max_edr_headroom;
  stats.supports_neural_accelerators = impl_->metalfx_presenter.supports_neural_accelerators();
  stats.layer_attached = impl_->display_link.HasAttachedLayer();
  return stats;
}

std::string_view ModuleName() noexcept {
  (void)xello::memory::ModuleName();
  (void)xello::gpu::ucode::ModuleName();
  return "xello-gpu-metal4";
}

}  // namespace xello::gpu::metal4
