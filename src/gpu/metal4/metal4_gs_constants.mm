// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "metal4_gs_internal.h"

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/gpu/common/texture_tiling.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace xello::gpu::metal4 {

namespace {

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

// Endian-specialized copy helper for 32-bit-dword vertex fetch buffers (switches on endian
// outside the loop and uses Apple Silicon NEON vrev32q_u8 / vrev16q_u8 / vrev32q_u16 on 16-byte
// chunks for 4x-8x faster cold cache fills and dynamic ring staging).
void ByteSwapCopyDwords(std::uint8_t* dst, const std::uint8_t* src, std::size_t byte_len,
                        Endian endian) noexcept {
  if (byte_len == 0U) {
    return;
  }
  if (endian == Endian::kNone) {
    std::memcpy(dst, src, byte_len);
    return;
  }

  std::size_t offset = 0U;
#if defined(__aarch64__)
  switch (endian) {
    case Endian::k8in32:
      for (; offset + 16U <= byte_len; offset += 16U) {
        const uint8x16_t v = vld1q_u8(src + offset);
        vst1q_u8(dst + offset, vrev32q_u8(v));
      }
      break;
    case Endian::k8in16:
      for (; offset + 16U <= byte_len; offset += 16U) {
        const uint8x16_t v = vld1q_u8(src + offset);
        vst1q_u8(dst + offset, vrev16q_u8(v));
      }
      break;
    case Endian::k16in32:
      for (; offset + 16U <= byte_len; offset += 16U) {
        const uint16x8_t v = vreinterpretq_u16_u8(vld1q_u8(src + offset));
        vst1q_u8(dst + offset, vreinterpretq_u8_u16(vrev32q_u16(v)));
      }
      break;
    case Endian::kNone:
      break;
  }
#endif

  for (; offset + 4U <= byte_len; offset += 4U) {
    std::uint32_t raw = 0U;
    std::memcpy(&raw, src + offset, sizeof(raw));
    const std::uint32_t swapped = GpuEndianSwap32(raw, endian);
    std::memcpy(dst + offset, &swapped, sizeof(swapped));
  }
  if (offset < byte_len) {
    std::uint32_t tail = 0U;
    const std::size_t rem = byte_len - offset;
    std::memcpy(&tail, src + offset, rem);
    const std::uint32_t swapped = GpuEndianSwap32(tail, endian);
    std::memcpy(dst + offset, &swapped, rem);
  }
}

template <typename T>
[[nodiscard]] bool LayoutBytesEqual(const T& a, const T& b) noexcept {
  static_assert(std::is_trivially_copyable_v<T>);
  return std::bit_cast<std::array<std::uint8_t, sizeof(T)>>(a) ==
         std::bit_cast<std::array<std::uint8_t, sizeof(T)>>(b);
}

[[nodiscard]] bool EqualMtlViewport(const MTLViewport& a, const MTLViewport& b) noexcept {
  return a.originX == b.originX && a.originY == b.originY && a.width == b.width &&
         a.height == b.height && a.znear == b.znear && a.zfar == b.zfar;
}

[[nodiscard]] bool EqualMtlScissor(const MTLScissorRect& a, const MTLScissorRect& b) noexcept {
  return a.x == b.x && a.y == b.y && a.width == b.width && a.height == b.height;
}

// O(1) bounded head-probe LRU victim selector for rgbVFetchCache (mirrors Sprint #15's
// SelectDmaIndexLruVictim: inspects at most 32 oldest entries, preferring GPU-retired entries
// and never evicting entries still referenced by the current uncommitted command buffer).
template <typename MapT, typename ListT>
[[nodiscard]] typename MapT::iterator SelectRgbVFetchLruVictim(MapT& cache, const ListT& lru,
                                                               bool require_buffer_bytes,
                                                               std::uint64_t cur_fence,
                                                               std::uint64_t completed_fence) {
  auto best_retired = cache.end();
  auto best_in_flight = cache.end();
  constexpr std::size_t k_max_probe = 32U;
  std::size_t probed = 0U;
  for (auto lru_it = lru.begin(); lru_it != lru.end() && probed < k_max_probe; ++lru_it, ++probed) {
    auto it = cache.find(*lru_it);
    if (it == cache.end()) {
      continue;
    }
    if (it->second.last_used_fence >= cur_fence) {
      continue;
    }
    if (require_buffer_bytes && it->second.alloc_bytes == 0U) {
      continue;
    }
    if (it->second.last_used_fence <= completed_fence) {
      best_retired = it;
      break;
    }
    if (best_in_flight == cache.end()) {
      best_in_flight = it;
    }
  }
  return (best_retired != cache.end()) ? best_retired : best_in_flight;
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

[[nodiscard]] std::int8_t SignExtend6(std::uint32_t raw6) noexcept {
  const std::uint32_t masked = raw6 & 0x3FU;
  return static_cast<std::int8_t>(((masked & 0x20U) != 0U) ? (masked | 0xC0U) : masked);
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
  // On ATI Xenos hardware, EdramMode::kDepthOnly bypasses the color ROP and fixed-function
  // alpha test (e.g. XDK D3DDevice::Clear(Z|S) leaves stale RB_COLORCONTROL::alpha_test_enable=1
  // with a zero-alpha passthrough PS). Alpha-tested depth pre-passes use kColorDepth + cmask=0.
  rov.SetAlphaTest(!depth_only && cc.alpha_test_enable(),
                   static_cast<std::uint8_t>(cc.alpha_func()));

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

}  // namespace

DualSourceBlendAnalysis AnalyzeDualSourceState(const RegisterFile& regs) noexcept {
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

// D3D9-GAP-06: Computes the intersected PA_SC_SCREEN_SCISSOR & PA_SC_WINDOW_SCISSOR (shifted by
// PA_SC_WINDOW_OFFSET unless window_offset_disable is set), strictly clamped to [0, rt_w]x[0,
// rt_h].
MTLScissorRect ComputeScissorRect(const RegisterFile& regs, std::uint32_t rt_width,
                                  std::uint32_t rt_height, bool* out_empty) noexcept {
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

void PopulateSystemConstants(const RegisterFile& regs, std::int32_t base_vertex,
                             std::uint32_t rt_width, std::uint32_t rt_height,
                             bool half_pixel_offset_enable, ucode::XelloSystemConstantsLayout* out,
                             FastClearRemapMode fast_clear_remap) noexcept {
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
  out->reserved_0 = 0U;
  out->padding_0 = 0U;
  const bool depth_only = (regs.rb_mode_control().edram_mode() == EdramMode::kDepthOnly);
  for (std::uint32_t i = 0U; i < ucode::max_color_targets; ++i) {
    const ColorRenderTargetFormat rt_fmt = regs.rb_color_info(i).color_format();
    if (!depth_only &&
        MapXenosColorFormatToEdramBlendMode(rt_fmt) != ucode::EdramBlendMode::kNone) {
      const RbBlendControl bc = regs.rb_blend_control(i);
      const bool has_explicit = (bc.raw != 0U);
      const bool blend_en = has_explicit && bc.IsBlendEnabled();
      out->edram_blend_control[i] = ucode::PackEdramBlendControl(
          blend_en,
          static_cast<std::uint8_t>(has_explicit ? bc.color_src_blend() : BlendFactor::kOne),
          static_cast<std::uint8_t>(has_explicit ? bc.color_comb_fcn() : BlendOp::kAdd),
          static_cast<std::uint8_t>(has_explicit ? bc.color_dest_blend() : BlendFactor::kZero),
          static_cast<std::uint8_t>(has_explicit ? bc.alpha_src_blend() : BlendFactor::kOne),
          static_cast<std::uint8_t>(has_explicit ? bc.alpha_comb_fcn() : BlendOp::kAdd),
          static_cast<std::uint8_t>(has_explicit ? bc.alpha_dest_blend() : BlendFactor::kZero));
    } else {
      out->edram_blend_control[i] = 0U;
    }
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

std::uint8_t Metal4GraphicsSystem::Impl::EffectivePassColorMaskLocked(
    const RegisterFile& regs) const noexcept {
  if (regs.rb_mode_control().edram_mode() == EdramMode::kDepthOnly) {
    return 0U;
  }
  if (AnalyzeDualSourceState(regs).dual_source_rt0) {
    return 0x1U;
  }
  return (active_ps_color_mask != 0U) ? active_ps_color_mask : 0x1U;
}

void Metal4GraphicsSystem::Impl::PopulateMemExportStreamsLocked(
    const RegisterFile& regs, ucode::XelloFetchConstantsLayout* out_layout) noexcept {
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

Metal4GraphicsSystem::Impl::~Impl() {
  ClearRgbVFetchCacheLocked(/*retire_resources=*/context.IsInitialized());
}

void Metal4GraphicsSystem::Impl::ClearRgbVFetchCacheLocked(bool retire_resources) {
  if (retire_resources && context.IsInitialized() && context.impl() != nullptr) {
    for (auto& [key, entry] : rgb_vfetch_cache) {
      (void)key;
      if (entry.buffer != nil) {
        context.impl()->RetireAllocation(entry.buffer, entry.last_used_fence);
        entry.buffer = nil;
      }
      if (entry.view_slot != 0U) {
        context.impl()->RetirePersistentViewSlot(entry.view_slot, entry.last_used_fence);
        entry.view_slot = 0U;
      }
    }
  } else {
    for (auto& [key, entry] : rgb_vfetch_cache) {
      (void)key;
      entry.buffer = nil;
      entry.view_slot = 0U;
    }
  }
  rgb_vfetch_cache.clear();
  rgb_vfetch_lru.clear();
  rgb_vfetch_page_epochs.clear();
  rgb_vfetch_global_dirty_epoch = 0U;
  rgb_vfetch_cache_bytes = 0U;
  rgb_vfetch_cache_pool_tag = nullptr;
  rgb_vfetch_cache_memory_tag = nullptr;
  bound_vs_rgb_vfetch_ids.fill(0ULL);
  bound_rgb_vfetch_frame_fence = 0U;
  bound_rgb_vfetch_tbl_tag = nullptr;
}

bool Metal4GraphicsSystem::Impl::UploadRovOmParamsLocked(const RegisterFile& regs) {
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

  id<MTL4ArgumentTable> fs_tbl = context.impl()->fragment_argument_table;
  const std::uint64_t cur_fence = context.NextCommitFenceValue();
  const void* const cur_tbl_tag = (__bridge const void*)fs_tbl;
  const bool frame_changed = (cached_rov_om_gpu_addr == 0U) ||
                             (cached_rov_om_frame_fence != cur_fence) ||
                             (cached_rov_om_tbl_tag != cur_tbl_tag);
  const bool params_changed = frame_changed || !LayoutBytesEqual(rov, cached_rov_om_layout);
  const bool force_tbl = state_force_rebind || !cached_rov_om_bound || frame_changed;

  if (params_changed) {
    const ConstantRingSlice slice =
        context.AllocateConstants(sizeof(ucode::XelloRovOmParamsLayout), 16U);
    if (!slice.valid()) {
      return false;
    }
    std::memcpy(slice.cpu_ptr, &rov, sizeof(rov));
    cached_rov_om_layout = rov;
    cached_rov_om_gpu_addr = slice.gpu_address;
    cached_rov_om_frame_fence = cur_fence;
    cached_rov_om_tbl_tag = cur_tbl_tag;
    [fs_tbl setAddress:cached_rov_om_gpu_addr atIndex:ucode::rov_om_params_buffer_index];
  } else if (force_tbl) {
    [fs_tbl setAddress:cached_rov_om_gpu_addr atIndex:ucode::rov_om_params_buffer_index];
  }

  const std::uint64_t edram_addr = edram_rov_engine.raw_edram_buffer_gpu_address();
  if (force_tbl || edram_addr != cached_rov_om_edram_addr) {
    [fs_tbl setAddress:edram_addr atIndex:ucode::rov_edram_buffer_index];
    cached_rov_om_edram_addr = edram_addr;
  }

  const std::uint64_t occ_addr =
      (visibility_result_buffer != nil)
          ? (visibility_result_buffer.gpuAddress + (static_cast<std::uint64_t>(occ_slot) * 8ULL))
          : cached_rov_om_gpu_addr;
  if (force_tbl || occ_addr != cached_rov_om_occ_addr) {
    [fs_tbl setAddress:occ_addr atIndex:ucode::rov_occlusion_buffer_index];
    cached_rov_om_occ_addr = occ_addr;
  }

  cached_rov_om_bound = true;
  return true;
}

void Metal4GraphicsSystem::Impl::BindTexturesBeforeRenderPassLocked(const RegisterFile& regs,
                                                                    bool also_bind_compute) {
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
  std::uint32_t compute_mask = 0U;
  std::array<BoundTextureHandle, ucode::max_texture_bindings> bound{};
  const std::uint64_t next_fence = context.NextCommitFenceValue();
  // Once every key present in last_resolved_surfaces has already been recorded in
  // gpu_sampled_resolve_targets, scanning last_resolved_surfaces per active texture is a no-op.
  bool check_resolve_targets = !last_resolved_surfaces.empty() &&
                               (gpu_sampled_resolve_targets.size() < last_resolved_surfaces.size());

  for (std::uint32_t mask = combined_mask; mask != 0U; mask &= (mask - 1U)) {
    const auto slot = static_cast<std::uint32_t>(std::countr_zero(mask));
    const TextureFetchConstant tfc = regs.GetTextureFetchConstant(slot);
    if (tfc.type() != 2U) {
      continue;
    }
    if (check_resolve_targets) {
      auto mark_resolved_phys = [&](std::uint32_t phys) {
        if (phys == 0U) {
          return;
        }
        const std::uint32_t aligned = phys & 0xFFFFF000U;
        if (last_resolved_surfaces.contains(phys)) {
          gpu_sampled_resolve_targets.insert(phys);
        } else if (aligned != phys && last_resolved_surfaces.contains(aligned)) {
          gpu_sampled_resolve_targets.insert(aligned);
        }
      };

      std::uint32_t tex_phys = 0U;
      if (!CommandProcessor::NormalizePhysicalAddress(tfc.base_address(), &tex_phys)) {
        tex_phys = tfc.base_address() & xello::memory::physical_address_mask;
      }
      mark_resolved_phys(tex_phys);

      // Also track mip-chain base (`SQ_TEX_4::mip_address`) and cubemap / 2D-array slice ranges so
      // small mip-level / cubemap-face resolves (<= 512x320) are recognized as GPU-consumed render
      // targets rather than triggering synchronous CPU GPU-wait readbacks every frame!
      std::uint32_t mip_phys = 0U;
      if (tfc.mip_max_level() > 0U && tfc.mip_address() != 0U) {
        if (!CommandProcessor::NormalizePhysicalAddress(tfc.mip_address(), &mip_phys)) {
          mip_phys = tfc.mip_address() & xello::memory::physical_address_mask;
        }
        mark_resolved_phys(mip_phys);
      }

      const TextureDimension dim = tfc.dimension();
      const bool is_multi_slice =
          (dim == TextureDimension::kCube) || tfc.stacked() || (dim == TextureDimension::k3D);
      if ((is_multi_slice || (tfc.mip_max_level() > 0U)) &&
          gpu_sampled_resolve_targets.size() < last_resolved_surfaces.size()) {
        const std::uint32_t w = (dim == TextureDimension::k3D)
                                    ? tfc.width_3d()
                                    : (tfc.stacked() ? tfc.width_stack() : tfc.width_2d());
        const std::uint32_t h = (dim == TextureDimension::k3D)
                                    ? tfc.height_3d()
                                    : (tfc.stacked() ? tfc.height_stack() : tfc.height_2d());
        const std::uint32_t slices =
            (dim == TextureDimension::kCube)
                ? 6U
                : ((dim == TextureDimension::k3D) ? tfc.depth_3d()
                                                  : (tfc.stacked() ? tfc.depth_stack() : 1U));
        const std::uint32_t bpp_est = std::max<std::uint32_t>(
            1U, static_cast<std::uint32_t>(GetTextureFormatInfo(tfc.format()).bytes_per_block));
        const std::uint64_t slice_est = static_cast<std::uint64_t>(xello::base::AlignUp(w, 32U)) *
                                        static_cast<std::uint64_t>(xello::base::AlignUp(h, 32U)) *
                                        bpp_est;
        const std::uint64_t base_span =
            std::min<std::uint64_t>(slice_est * slices, 32ULL * 1024ULL * 1024ULL);
        const std::uint64_t mip_span =
            (mip_phys != 0U) ? std::min<std::uint64_t>(base_span, 16ULL * 1024ULL * 1024ULL) : 0ULL;
        for (const auto& [res_phys, rec] : last_resolved_surfaces) {
          (void)rec;
          const bool in_base = (tex_phys != 0U) && (res_phys >= tex_phys) &&
                               (static_cast<std::uint64_t>(res_phys - tex_phys) < base_span);
          const bool in_mip = (mip_phys != 0U) && (res_phys >= mip_phys) &&
                              (static_cast<std::uint64_t>(res_phys - mip_phys) < mip_span);
          if (in_base || in_mip) {
            gpu_sampled_resolve_targets.insert(res_phys);
          }
        }
      }
      check_resolve_targets = gpu_sampled_resolve_targets.size() < last_resolved_surfaces.size();
    }
    bool needs_comp = false;
    bound[slot] = ResolveTextureBindingInternal(texture_cache, tfc, nil, &barrier_tracker,
                                                next_fence, &needs_comp);
    if (needs_comp) {
      compute_mask |= (1U << slot);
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

      const std::uint64_t comp_fence = context.NextCommitFenceValue();
      for (std::uint32_t mask = compute_mask; mask != 0U; mask &= (mask - 1U)) {
        const auto slot = static_cast<std::uint32_t>(std::countr_zero(mask));
        const TextureFetchConstant tfc = regs.GetTextureFetchConstant(slot);
        bound[slot] = ResolveTextureBindingInternal(texture_cache, tfc, comp_enc, &barrier_tracker,
                                                    comp_fence, nullptr);
      }

      [comp_enc endEncoding];
      barrier_tracker.EndEncoder();
    }
  }

  id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
  id<MTL4ArgumentTable> fs_tbl = context.impl()->fragment_argument_table;
  id<MTL4ArgumentTable> comp_tbl = also_bind_compute ? context.impl()->compute_argument_table : nil;
  const std::uint64_t bind_fence = context.NextCommitFenceValue();
  const void* const cur_tbl_tag = (__bridge const void*)vs_tbl;
  const bool force_bind = state_force_rebind || any_needs_compute ||
                          (bound_tex_frame_fence != bind_fence) ||
                          (bound_tex_tbl_tag != cur_tbl_tag);
  if (force_bind) {
    bound_vs_tex_ids.fill(0ULL);
    bound_vs_smp_ids.fill(0ULL);
    bound_fs_tex_ids.fill(0ULL);
    bound_fs_smp_ids.fill(0ULL);
    bound_tex_frame_fence = bind_fence;
    bound_tex_tbl_tag = cur_tbl_tag;
  }

  for (std::uint32_t mask = combined_mask; mask != 0U; mask &= (mask - 1U)) {
    const auto slot = static_cast<std::uint32_t>(std::countr_zero(mask));
    if (!bound[slot].valid) {
      continue;
    }
    const std::uint32_t smp_slot = slot & (ucode::max_sampler_bindings - 1U);
    const std::uint64_t tex_raw = bound[slot].texture_id._impl;
    const std::uint64_t smp_raw = bound[slot].sampler_id._impl;
    if ((active_vs_texture_mask & (1U << slot)) != 0U) {
      if (force_bind || tex_raw == 0ULL || bound_vs_tex_ids[slot] != tex_raw) {
        [vs_tbl setTexture:bound[slot].texture_id atIndex:slot];
        bound_vs_tex_ids[slot] = tex_raw;
      }
      if (force_bind || smp_raw == 0ULL || bound_vs_smp_ids[smp_slot] != smp_raw) {
        [vs_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
        bound_vs_smp_ids[smp_slot] = smp_raw;
      }
      if (comp_tbl != nil) {
        [comp_tbl setTexture:bound[slot].texture_id atIndex:slot];
        [comp_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
      }
    }
    if ((active_ps_texture_mask & (1U << slot)) != 0U) {
      if (force_bind || tex_raw == 0ULL || bound_fs_tex_ids[slot] != tex_raw) {
        [fs_tbl setTexture:bound[slot].texture_id atIndex:slot];
        bound_fs_tex_ids[slot] = tex_raw;
      }
      if (force_bind || smp_raw == 0ULL || bound_fs_smp_ids[smp_slot] != smp_raw) {
        [fs_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
        bound_fs_smp_ids[smp_slot] = smp_raw;
      }
    }
  }
}

bool Metal4GraphicsSystem::Impl::NeedsDynamicRgbVFetchRebindLocked(
    const RegisterFile& regs) const noexcept {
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

void Metal4GraphicsSystem::Impl::BindRgbVFetchTextureBuffersLocked(const RegisterFile& regs,
                                                                   const DrawCallInfo* draw_info,
                                                                   bool also_bind_compute) {
  if (active_vs_rgb_vfetch_count == 0U || rgb_vfetch_desc == nil) {
    return;
  }

  id<MTLDevice> device = context.impl()->device;
  id<MTLTextureViewPool> pool = context.impl()->texture_view_pool;
  id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
  id<MTL4ArgumentTable> comp_tbl = also_bind_compute ? context.impl()->compute_argument_table : nil;
  constexpr std::size_t k_max_const_ring_vfetch_bytes = 128U * 1024U;
  constexpr std::size_t k_large_vfetch_threshold_bytes = 256U * 1024U;
  constexpr std::size_t k_small_window_defer_bytes = 16U * 1024U;

  // Discard stale cache entries cleanly if Shutdown() + Initialize() recreated the view pool or
  // attached a different Memory instance.
  const void* const cur_pool_tag = (__bridge const void*)pool;
  if (rgb_vfetch_cache_pool_tag != cur_pool_tag || rgb_vfetch_cache_memory_tag != memory) {
    ClearRgbVFetchCacheLocked(/*retire_resources=*/false);
    rgb_vfetch_cache_pool_tag = cur_pool_tag;
    rgb_vfetch_cache_memory_tag = memory;
  }

  const std::uint64_t cur_fence = context.NextCommitFenceValue();
  const void* const cur_tbl_tag = (__bridge const void*)vs_tbl;
  const bool force_bind_vs = state_force_rebind || (bound_rgb_vfetch_frame_fence != cur_fence) ||
                             (bound_rgb_vfetch_tbl_tag != cur_tbl_tag);
  if (force_bind_vs) {
    bound_vs_rgb_vfetch_ids.fill(0ULL);
    bound_rgb_vfetch_frame_fence = cur_fence;
    bound_rgb_vfetch_tbl_tag = cur_tbl_tag;
  }

  const std::uint32_t persist_cap = context.impl()->PersistentViewSlotCapacity();
  const std::size_t max_cache_entries =
      std::min<std::size_t>(k_rgb_vfetch_cache_max_entries,
                            std::max<std::size_t>(16U, static_cast<std::size_t>(persist_cap / 4U)));
  const std::uint32_t view_headroom = (persist_cap > (k_rgb_vfetch_persistent_view_headroom * 2U))
                                          ? k_rgb_vfetch_persistent_view_headroom
                                          : (persist_cap / 4U);

  auto configure_vfetch_desc = [&](MTLPixelFormat fmt, std::uint32_t elem_count) noexcept {
    rgb_vfetch_desc.textureType = MTLTextureTypeTextureBuffer;
    rgb_vfetch_desc.pixelFormat = fmt;
    rgb_vfetch_desc.width = elem_count;
    rgb_vfetch_desc.height = 1U;
    rgb_vfetch_desc.depth = 1U;
    rgb_vfetch_desc.mipmapLevelCount = 1U;
    rgb_vfetch_desc.storageMode = MTLStorageModeShared;
    rgb_vfetch_desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    // Strictly read-only: macOS 27 Metal 4.1 forbids MTLTextureUsageShaderWrite on RGB* formats.
    rgb_vfetch_desc.usage = MTLTextureUsageShaderRead;
  };

  auto retire_entry_resources = [&](RgbVFetchCacheEntry& entry) {
    if (entry.buffer != nil) {
      context.impl()->RetireAllocation(entry.buffer, entry.last_used_fence);
      entry.buffer = nil;
    }
    if (entry.alloc_bytes > 0U) {
      rgb_vfetch_cache_bytes = (rgb_vfetch_cache_bytes >= entry.alloc_bytes)
                                   ? (rgb_vfetch_cache_bytes - entry.alloc_bytes)
                                   : 0U;
      entry.alloc_bytes = 0U;
    }
    if (entry.view_slot != 0U) {
      context.impl()->RetirePersistentViewSlot(entry.view_slot, entry.last_used_fence);
      entry.view_slot = 0U;
      entry.view_id = {};
    }
  };

  auto evict_for_budget = [&](std::size_t need_bytes, bool need_slot) {
    const std::uint64_t completed_fence = context.CompletedFenceValue();
    while (
        (need_bytes > 0U && (rgb_vfetch_cache_bytes + need_bytes > k_rgb_vfetch_cache_max_bytes)) ||
        (need_slot && (rgb_vfetch_cache.size() >= max_cache_entries ||
                       context.impl()->FreePersistentViewSlotCount() <= view_headroom))) {
      const bool need_buf_bytes =
          need_bytes > 0U && (rgb_vfetch_cache_bytes + need_bytes > k_rgb_vfetch_cache_max_bytes);
      auto victim = SelectRgbVFetchLruVictim(rgb_vfetch_cache, rgb_vfetch_lru, need_buf_bytes,
                                             cur_fence, completed_fence);
      if (victim == rgb_vfetch_cache.end() && need_buf_bytes) {
        victim =
            SelectRgbVFetchLruVictim(rgb_vfetch_cache, rgb_vfetch_lru,
                                     /*require_buffer_bytes=*/false, cur_fence, completed_fence);
      }
      if (victim == rgb_vfetch_cache.end()) {
        break;
      }
      retire_entry_resources(victim->second);
      rgb_vfetch_lru.erase(victim->second.lru_it);
      rgb_vfetch_cache.erase(victim);
      ++rgb_vfetch_cache_evictions;
    }
    if (need_slot && context.impl()->FreePersistentViewSlotCount() <= view_headroom) {
      (void)context.DrainCompletedRetirements();
    }
  };

  auto touch_lru = [&](RgbVFetchCacheEntry& entry) {
    rgb_vfetch_lru.splice(rgb_vfetch_lru.end(), rgb_vfetch_lru, entry.lru_it);
    entry.last_used_fence = cur_fence;
  };

  auto sum_page_epochs = [&](std::uint32_t first_page, std::uint32_t last_page) noexcept {
    std::uint64_t sum = 0U;
    for (std::uint32_t p = first_page; p <= last_page; ++p) {
      sum += rgb_vfetch_page_epochs[p];
    }
    return sum;
  };

  auto allocate_cached_buffer_and_view =
      [&](const std::uint8_t* src_full, std::size_t copy_len, std::size_t aligned_bytes,
          std::uint32_t elem_count, MTLPixelFormat fmt, Endian endian, id<MTLBuffer>* out_buf,
          std::uint32_t* out_slot, MTLResourceID* out_view_id,
          std::size_t* out_alloc_bytes) -> bool {
    if (context.impl()->FreePersistentViewSlotCount() <= view_headroom) {
      return false;
    }
    const std::uint32_t pslot = context.impl()->AllocatePersistentViewSlot();
    if (pslot == 0U) {
      return false;
    }
    const std::size_t alloc_len = xello::base::AlignUp(std::max<std::size_t>(aligned_bytes, 256U),
                                                       static_cast<std::size_t>(256U));
    id<MTLBuffer> buf = nil;
    @autoreleasepool {
      buf = [device newBufferWithLength:alloc_len
                                options:(MTLResourceStorageModeShared |
                                         MTLResourceHazardTrackingModeUntracked)];
      if (buf != nil) {
        buf.label = @"Xello-RgbVFetchCache";
        (void)context.impl()->AddResidentAllocation(buf);
      }
    }
    if (buf == nil || buf.contents == nullptr) {
      if (buf != nil) {
        context.impl()->RetireAllocation(buf, 0U);
      }
      context.impl()->RetirePersistentViewSlot(pslot, 0U);
      return false;
    }
    auto* dst8 = static_cast<std::uint8_t*>(buf.contents);
    ByteSwapCopyDwords(dst8, src_full, copy_len, endian);
    if (aligned_bytes > copy_len) {
      std::memset(dst8 + copy_len, 0, aligned_bytes - copy_len);
    }
    configure_vfetch_desc(fmt, elem_count);
    const MTLResourceID vid = [pool setTextureViewFromBuffer:buf
                                                  descriptor:rgb_vfetch_desc
                                                      offset:0U
                                                 bytesPerRow:aligned_bytes
                                                     atIndex:pslot];
    *out_buf = buf;
    *out_slot = pslot;
    *out_view_id = vid;
    *out_alloc_bytes = alloc_len;
    return true;
  };

  auto stage_transient_view = [&](std::uint32_t phys, std::uint32_t elem_bytes, MTLPixelFormat fmt,
                                  NSUInteger align, Endian endian, std::size_t copy_start_byte,
                                  std::size_t needed_bytes, MTLResourceID* out_view_id) -> bool {
    const std::uint32_t view_slot = context.impl()->AllocateTransientViewSlot();
    if (view_slot == 0U) {
      return false;
    }
    const std::uint32_t elem_count = std::max<std::uint32_t>(
        static_cast<std::uint32_t>((needed_bytes + elem_bytes - 1U) / elem_bytes), 1U);
    const std::size_t raw_bytes = static_cast<std::size_t>(elem_count) * elem_bytes;
    const std::size_t aligned_bytes = xello::base::AlignUp(raw_bytes, align);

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
      const std::uint32_t frame_slot = context.CurrentFrameSlot();
      const std::size_t aligned_off = xello::base::AlignUp(rgb_vfetch_overflow_offset, align);
      const std::size_t required_cap = aligned_off + aligned_bytes;
      __strong id<MTLBuffer>& overflow = rgb_vfetch_overflow_buffers[frame_slot];
      if (overflow == nil || overflow.length < required_cap) {
        @autoreleasepool {
          const std::size_t prev_len = (overflow != nil) ? overflow.length : 0U;
          if (overflow != nil) {
            context.impl()->RetireAllocation(overflow, cur_fence);
            overflow = nil;
          }
          const std::size_t grown_cap =
              (prev_len > 0U && prev_len < (std::numeric_limits<std::size_t>::max() / 2U))
                  ? std::max<std::size_t>(required_cap, prev_len * 2U)
                  : required_cap;
          const std::size_t alloc_len = xello::base::AlignUp(
              std::max<std::size_t>(grown_cap, 256U * 1024U), static_cast<std::size_t>(4096U));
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
        return false;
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
    ByteSwapCopyDwords(dst8 + copy_begin, src, copy_len, endian);

    configure_vfetch_desc(fmt, elem_count);
    *out_view_id = [pool setTextureViewFromBuffer:staging_buf
                                       descriptor:rgb_vfetch_desc
                                           offset:staging_offset
                                      bytesPerRow:aligned_bytes
                                          atIndex:view_slot];
    return true;
  };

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

    MTLResourceID view_id{};
    bool bound_ok = false;

    const std::uint32_t zero_copy_elem_count =
        std::max<std::uint32_t>(full_size_bytes / elem_bytes, 1U);
    const std::size_t zero_copy_raw_bytes =
        static_cast<std::size_t>(zero_copy_elem_count) * elem_bytes;
    const std::size_t zero_copy_aligned_bytes = xello::base::AlignUp(zero_copy_raw_bytes, align);
    const bool is_zero_copy =
        (vfc.endian() == Endian::kNone) && ((phys % align) == 0U) && context.HasGuestRamBuffer() &&
        (static_cast<std::uint64_t>(phys) + zero_copy_aligned_bytes <= context.GuestRamSizeBytes());

    if (is_zero_copy) {
      // Zero-copy read-only RGB* texture buffer view directly over 512 MiB guestRAMBuffer,
      // cached in a persistent MTLTextureViewPool slot so steady-state draws burn 0 transient
      // view slots and 0 Obj-C view descriptor stamps.
      const RgbVFetchCacheKey key{
          .phys_addr = phys,
          .full_size_bytes = full_size_bytes,
          .pixel_format = static_cast<std::uint16_t>(fmt),
          .endian = static_cast<std::uint8_t>(Endian::kNone),
          .zero_copy = 1U,
      };
      if (const auto it = rgb_vfetch_cache.find(key);
          it != rgb_vfetch_cache.end() && it->second.view_slot != 0U) {
        touch_lru(it->second);
        view_id = it->second.view_id;
        bound_ok = true;
        ++rgb_vfetch_cache_hits;
      } else {
        evict_for_budget(/*need_bytes=*/0U, /*need_slot=*/true);
        std::uint32_t pslot = 0U;
        if (rgb_vfetch_cache.size() < max_cache_entries &&
            context.impl()->FreePersistentViewSlotCount() > view_headroom) {
          pslot = context.impl()->AllocatePersistentViewSlot();
        }
        if (pslot != 0U) {
          configure_vfetch_desc(fmt, zero_copy_elem_count);
          view_id = [pool setTextureViewFromBuffer:context.impl()->guest_ram_buffer
                                        descriptor:rgb_vfetch_desc
                                            offset:phys
                                       bytesPerRow:zero_copy_aligned_bytes
                                           atIndex:pslot];
          rgb_vfetch_lru.push_back(key);
          auto lru_it = std::prev(rgb_vfetch_lru.end());
          rgb_vfetch_cache.emplace(key, RgbVFetchCacheEntry{
                                            .buffer = nil,
                                            .view_id = view_id,
                                            .view_slot = pslot,
                                            .alloc_bytes = 0U,
                                            .last_used_fence = cur_fence,
                                            .lru_it = lru_it,
                                        });
          bound_ok = true;
          ++rgb_vfetch_cache_misses;
        } else {
          const std::uint32_t tslot = context.impl()->AllocateTransientViewSlot();
          if (tslot != 0U) {
            configure_vfetch_desc(fmt, zero_copy_elem_count);
            view_id = [pool setTextureViewFromBuffer:context.impl()->guest_ram_buffer
                                          descriptor:rgb_vfetch_desc
                                              offset:phys
                                         bytesPerRow:zero_copy_aligned_bytes
                                             atIndex:tslot];
            bound_ok = true;
            ++rgb_vfetch_cache_bypass_draws;
          }
        }
      }
    } else if (memory != nullptr && memory->IsInitialized()) {
      // Compute tight non-indexed draw window (used when bypassing cache for dynamic rings or
      // uncacheable oversized streams).
      std::size_t window_copy_start = 0U;
      std::size_t window_needed_bytes = full_size_bytes;
      bool is_window_sliced = false;
      if (draw_info != nullptr && !draw_info->is_indexed() && !binding.uses_computed_index &&
          binding.stride_dwords > 0U) {
        const std::uint64_t stride_bytes = static_cast<std::uint64_t>(binding.stride_dwords) * 4U;
        const std::uint64_t offset_bytes =
            static_cast<std::uint64_t>(std::max<std::int32_t>(0, binding.offset_dwords)) * 4U;
        const std::int64_t min_vtx = std::max<std::int64_t>(0, draw_info->base_vertex);
        const std::int64_t last_draw_vtx =
            (draw_info->index_count > 0U) ? (static_cast<std::int64_t>(draw_info->base_vertex) +
                                             static_cast<std::int64_t>(draw_info->index_count) - 1)
                                          : min_vtx;
        const std::int64_t max_vtx = std::max<std::int64_t>(min_vtx, last_draw_vtx);
        const std::uint64_t req_end = std::min<std::uint64_t>(
            full_size_bytes,
            (static_cast<std::uint64_t>(max_vtx) * stride_bytes) + offset_bytes + elem_bytes);
        window_needed_bytes =
            static_cast<std::size_t>(std::max<std::uint64_t>(req_end, elem_bytes));
        window_copy_start = static_cast<std::size_t>(
            std::min<std::uint64_t>(req_end, static_cast<std::uint64_t>(min_vtx) * stride_bytes));
        window_copy_start &= ~static_cast<std::size_t>(3U);
        is_window_sliced = (window_needed_bytes < full_size_bytes);
      }

      const std::uint32_t cached_elem_count = std::max<std::uint32_t>(
          static_cast<std::uint32_t>((full_size_bytes + elem_bytes - 1U) / elem_bytes), 1U);
      const std::size_t cached_raw_bytes = static_cast<std::size_t>(cached_elem_count) * elem_bytes;
      const std::size_t cached_aligned_bytes = xello::base::AlignUp(cached_raw_bytes, align);
      const std::size_t avail_bytes =
          (phys < xello::memory::physical_ram_size)
              ? static_cast<std::size_t>(xello::memory::physical_ram_size - phys)
              : 0U;
      const std::size_t full_copy_len = std::min(cached_raw_bytes, avail_bytes);
      const std::size_t window_aligned_bytes = xello::base::AlignUp(
          static_cast<std::size_t>(std::max<std::uint32_t>(
              static_cast<std::uint32_t>((window_needed_bytes + elem_bytes - 1U) / elem_bytes),
              1U)) *
              elem_bytes,
          align);

      if (cached_aligned_bytes > k_rgb_vfetch_cache_max_entry_bytes || full_copy_len == 0U) {
        bound_ok = stage_transient_view(phys, elem_bytes, fmt, align, vfc.endian(),
                                        window_copy_start, window_needed_bytes, &view_id);
        ++rgb_vfetch_cache_bypass_draws;
      } else {
        if (rgb_vfetch_page_epochs.size() != xello::memory::DirtyTracker::page_count) {
          rgb_vfetch_page_epochs.assign(xello::memory::DirtyTracker::page_count, 0U);
        }
        const auto start = static_cast<std::uint64_t>(phys & xello::memory::physical_address_mask);
        const std::uint64_t end =
            std::min<std::uint64_t>(start + full_copy_len, xello::memory::physical_ram_size);
        const auto first_page =
            static_cast<std::uint32_t>(start >> xello::memory::DirtyTracker::page_shift);
        const auto last_page =
            static_cast<std::uint32_t>((end - 1ULL) >> xello::memory::DirtyTracker::page_shift);

        const std::uint32_t consumed = memory->dirty_tracker().ConsumeDirtyPagesInRange(
            phys, static_cast<std::uint32_t>(full_copy_len),
            [&](std::uint32_t dirty_page) noexcept { ++rgb_vfetch_page_epochs[dirty_page]; },
            xello::memory::DirtyConsumer::kVertexBufferCache);
        if (consumed > 0U) {
          ++rgb_vfetch_global_dirty_epoch;
        }

        const std::uint8_t* src_full = memory->TranslatePhysical(phys);
        const RgbVFetchCacheKey key{
            .phys_addr = phys,
            .full_size_bytes = full_size_bytes,
            .pixel_format = static_cast<std::uint16_t>(fmt),
            .endian = static_cast<std::uint8_t>(vfc.endian()),
            .zero_copy = 0U,
        };

        auto it = rgb_vfetch_cache.find(key);
        if (it != rgb_vfetch_cache.end()) {
          RgbVFetchCacheEntry& entry = it->second;
          const bool possibly_dirty =
              (consumed > 0U) || (entry.validated_global_epoch != rgb_vfetch_global_dirty_epoch);

          if (entry.bypass_cache) {
            bool dirty_in_range = false;
            std::uint64_t cur_epoch_sum = entry.validated_epoch_sum;
            if (possibly_dirty) {
              cur_epoch_sum = sum_page_epochs(first_page, last_page);
              dirty_in_range = (cur_epoch_sum != entry.validated_epoch_sum);
            }
            entry.validated_epoch_sum = cur_epoch_sum;
            entry.validated_global_epoch = rgb_vfetch_global_dirty_epoch;
            if (dirty_in_range) {
              entry.clean_draws_while_bypassed = 0U;
            } else {
              ++entry.clean_draws_while_bypassed;
            }

            const std::uint32_t promote_thresh = (entry.consecutive_mutations == 0U)
                                                     ? k_rgb_vfetch_window_promote_clean_draws
                                                     : k_rgb_vfetch_dynamic_promote_clean_draws;
            const bool promote_now =
                (!is_window_sliced && entry.consecutive_mutations == 0U) ||
                (!dirty_in_range && entry.clean_draws_while_bypassed >= promote_thresh);

            if (promote_now) {
              evict_for_budget(cached_aligned_bytes, /*need_slot=*/true);
              id<MTLBuffer> new_buf = nil;
              std::uint32_t new_slot = 0U;
              MTLResourceID new_vid{};
              std::size_t new_alloc_bytes = 0U;
              if ((rgb_vfetch_cache_bytes + cached_aligned_bytes <= k_rgb_vfetch_cache_max_bytes) &&
                  allocate_cached_buffer_and_view(src_full, full_copy_len, cached_aligned_bytes,
                                                  cached_elem_count, fmt, vfc.endian(), &new_buf,
                                                  &new_slot, &new_vid, &new_alloc_bytes)) {
                entry.buffer = new_buf;
                entry.view_slot = new_slot;
                entry.view_id = new_vid;
                entry.alloc_bytes = new_alloc_bytes;
                entry.content_crc32 =
                    xello::memory::DirtyTracker::HashBytes(src_full, full_copy_len);
                entry.consecutive_mutations = 0U;
                entry.clean_draws_while_bypassed = 0U;
                entry.bypass_cache = false;
                rgb_vfetch_cache_bytes += new_alloc_bytes;
                touch_lru(entry);
                view_id = new_vid;
                bound_ok = true;
                ++rgb_vfetch_cache_misses;
              }
            }
            if (!bound_ok) {
              touch_lru(entry);
              bound_ok = stage_transient_view(phys, elem_bytes, fmt, align, vfc.endian(),
                                              window_copy_start, window_needed_bytes, &view_id);
              ++rgb_vfetch_cache_bypass_draws;
            }
          } else {
            bool content_mutated = false;
            std::uint32_t new_crc = entry.content_crc32;
            std::uint64_t cur_epoch_sum = entry.validated_epoch_sum;
            if (possibly_dirty) {
              cur_epoch_sum = sum_page_epochs(first_page, last_page);
              if (cur_epoch_sum != entry.validated_epoch_sum) {
                new_crc = xello::memory::DirtyTracker::HashBytes(src_full, full_copy_len);
                content_mutated = (new_crc != entry.content_crc32);
              }
            }

            if (!content_mutated) {
              entry.validated_epoch_sum = cur_epoch_sum;
              entry.validated_global_epoch = rgb_vfetch_global_dirty_epoch;
              entry.consecutive_mutations = 0U;
              touch_lru(entry);
              view_id = entry.view_id;
              bound_ok = true;
              ++rgb_vfetch_cache_hits;
            } else {
              ++entry.consecutive_mutations;
              const std::uint32_t demote_thresh =
                  (cached_aligned_bytes > k_large_vfetch_threshold_bytes)
                      ? k_rgb_vfetch_dynamic_large_demote_mutations
                      : k_rgb_vfetch_dynamic_demote_mutations;
              entry.validated_epoch_sum = cur_epoch_sum;
              entry.validated_global_epoch = rgb_vfetch_global_dirty_epoch;
              entry.content_crc32 = new_crc;

              if (entry.consecutive_mutations >= demote_thresh) {
                retire_entry_resources(entry);
                entry.bypass_cache = true;
                entry.clean_draws_while_bypassed = 0U;
                touch_lru(entry);
                bound_ok = stage_transient_view(phys, elem_bytes, fmt, align, vfc.endian(),
                                                window_copy_start, window_needed_bytes, &view_id);
                ++rgb_vfetch_cache_bypass_draws;
              } else {
                const std::uint64_t completed_fence = context.CompletedFenceValue();
                if (entry.buffer != nil && entry.view_slot != 0U &&
                    entry.last_used_fence <= completed_fence &&
                    entry.buffer.length >= cached_aligned_bytes &&
                    entry.buffer.contents != nullptr) {
                  auto* dst8 = static_cast<std::uint8_t*>(entry.buffer.contents);
                  ByteSwapCopyDwords(dst8, src_full, full_copy_len, vfc.endian());
                  if (cached_aligned_bytes > full_copy_len) {
                    std::memset(dst8 + full_copy_len, 0, cached_aligned_bytes - full_copy_len);
                  }
                  touch_lru(entry);
                  view_id = entry.view_id;
                  bound_ok = true;
                  ++rgb_vfetch_cache_misses;
                } else {
                  retire_entry_resources(entry);
                  evict_for_budget(cached_aligned_bytes, /*need_slot=*/true);
                  id<MTLBuffer> new_buf = nil;
                  std::uint32_t new_slot = 0U;
                  MTLResourceID new_vid{};
                  std::size_t new_alloc_bytes = 0U;
                  if ((rgb_vfetch_cache_bytes + cached_aligned_bytes <=
                       k_rgb_vfetch_cache_max_bytes) &&
                      allocate_cached_buffer_and_view(
                          src_full, full_copy_len, cached_aligned_bytes, cached_elem_count, fmt,
                          vfc.endian(), &new_buf, &new_slot, &new_vid, &new_alloc_bytes)) {
                    entry.buffer = new_buf;
                    entry.view_slot = new_slot;
                    entry.view_id = new_vid;
                    entry.alloc_bytes = new_alloc_bytes;
                    rgb_vfetch_cache_bytes += new_alloc_bytes;
                    touch_lru(entry);
                    view_id = new_vid;
                    bound_ok = true;
                    ++rgb_vfetch_cache_misses;
                  } else {
                    rgb_vfetch_lru.erase(entry.lru_it);
                    rgb_vfetch_cache.erase(it);
                    bound_ok =
                        stage_transient_view(phys, elem_bytes, fmt, align, vfc.endian(),
                                             window_copy_start, window_needed_bytes, &view_id);
                    ++rgb_vfetch_cache_bypass_draws;
                  }
                }
              }
            }
          }
        } else {
          // Cache miss: defer allocating huge >256 KiB buffers for tiny <=16 KiB non-indexed
          // windows (e.g. dynamic ring VBs) until observed clean for 4 draws.
          const std::uint64_t cur_epoch_sum = sum_page_epochs(first_page, last_page);
          const bool defer_large_window = is_window_sliced &&
                                          (cached_aligned_bytes > k_large_vfetch_threshold_bytes) &&
                                          (window_aligned_bytes <= k_small_window_defer_bytes);
          if (defer_large_window) {
            bound_ok = stage_transient_view(phys, elem_bytes, fmt, align, vfc.endian(),
                                            window_copy_start, window_needed_bytes, &view_id);
            if (rgb_vfetch_cache.size() < max_cache_entries) {
              rgb_vfetch_lru.push_back(key);
              auto lru_it = std::prev(rgb_vfetch_lru.end());
              rgb_vfetch_cache.emplace(key,
                                       RgbVFetchCacheEntry{
                                           .buffer = nil,
                                           .view_id = {},
                                           .view_slot = 0U,
                                           .alloc_bytes = 0U,
                                           .first_page = first_page,
                                           .last_page = last_page,
                                           .hash_len = static_cast<std::uint32_t>(full_copy_len),
                                           .validated_epoch_sum = cur_epoch_sum,
                                           .validated_global_epoch = rgb_vfetch_global_dirty_epoch,
                                           .content_crc32 = 0U,
                                           .last_used_fence = cur_fence,
                                           .consecutive_mutations = 0U,
                                           .clean_draws_while_bypassed = 1U,
                                           .bypass_cache = true,
                                           .lru_it = lru_it,
                                       });
            }
            ++rgb_vfetch_cache_bypass_draws;
          } else {
            evict_for_budget(cached_aligned_bytes, /*need_slot=*/true);
            id<MTLBuffer> new_buf = nil;
            std::uint32_t new_slot = 0U;
            MTLResourceID new_vid{};
            std::size_t new_alloc_bytes = 0U;
            if ((rgb_vfetch_cache_bytes + cached_aligned_bytes <= k_rgb_vfetch_cache_max_bytes) &&
                (rgb_vfetch_cache.size() < max_cache_entries) &&
                allocate_cached_buffer_and_view(src_full, full_copy_len, cached_aligned_bytes,
                                                cached_elem_count, fmt, vfc.endian(), &new_buf,
                                                &new_slot, &new_vid, &new_alloc_bytes)) {
              const std::uint32_t crc =
                  xello::memory::DirtyTracker::HashBytes(src_full, full_copy_len);
              rgb_vfetch_lru.push_back(key);
              auto lru_it = std::prev(rgb_vfetch_lru.end());
              rgb_vfetch_cache.emplace(key,
                                       RgbVFetchCacheEntry{
                                           .buffer = new_buf,
                                           .view_id = new_vid,
                                           .view_slot = new_slot,
                                           .alloc_bytes = new_alloc_bytes,
                                           .first_page = first_page,
                                           .last_page = last_page,
                                           .hash_len = static_cast<std::uint32_t>(full_copy_len),
                                           .validated_epoch_sum = cur_epoch_sum,
                                           .validated_global_epoch = rgb_vfetch_global_dirty_epoch,
                                           .content_crc32 = crc,
                                           .last_used_fence = cur_fence,
                                           .consecutive_mutations = 0U,
                                           .clean_draws_while_bypassed = 0U,
                                           .bypass_cache = false,
                                           .lru_it = lru_it,
                                       });
              rgb_vfetch_cache_bytes += new_alloc_bytes;
              view_id = new_vid;
              bound_ok = true;
              ++rgb_vfetch_cache_misses;
            } else {
              bound_ok = stage_transient_view(phys, elem_bytes, fmt, align, vfc.endian(),
                                              window_copy_start, window_needed_bytes, &view_id);
              ++rgb_vfetch_cache_bypass_draws;
            }
          }
        }
      }
    }

    if (!bound_ok) {
      continue;
    }

    const std::uint32_t vfetch_slot_idx =
        (binding.texture_index >= ucode::vfetch_texture_buffer_base)
            ? (binding.texture_index - ucode::vfetch_texture_buffer_base)
            : ucode::max_vertex_fetch_slots;
    if (force_bind_vs || vfetch_slot_idx >= ucode::max_vertex_fetch_slots ||
        view_id._impl == 0ULL || bound_vs_rgb_vfetch_ids[vfetch_slot_idx] != view_id._impl) {
      [vs_tbl setTexture:view_id atIndex:binding.texture_index];
      if (vfetch_slot_idx < ucode::max_vertex_fetch_slots) {
        bound_vs_rgb_vfetch_ids[vfetch_slot_idx] = view_id._impl;
      }
    }
    if (comp_tbl != nil) {
      [comp_tbl setTexture:view_id atIndex:binding.texture_index];
    }
    rgb_vfetch_views_stamped.fetch_add(1U, std::memory_order_relaxed);
  }
}

void Metal4GraphicsSystem::Impl::ApplyDynamicRenderStateLocked(
    const RegisterFile& regs, std::uint32_t dirty_flags, FastClearRemapMode fast_clear_remap) {
  const bool force = state_force_rebind || !dynamic_render_state_cached;
  const bool half_px_en = GetConfiguredHalfPixelOffset();
  const bool vp_or_rast_dirty =
      force || (fast_clear_remap != cached_vp_fast_clear_remap) ||
      (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kViewport) |
                      static_cast<std::uint32_t>(RegisterDirtyFlag::kScissor) |
                      static_cast<std::uint32_t>(RegisterDirtyFlag::kRasterizer))) != 0U;

  ComputedViewportState cvp{};
  if (vp_or_rast_dirty) {
    cvp = ComputeViewportAndClipTransform(regs, active_pass_canvas_width, active_pass_canvas_height,
                                          half_px_en, fast_clear_remap);
    cached_vp_fast_clear_remap = fast_clear_remap;
    if (force || !EqualMtlViewport(cvp.mtl_viewport, last_mtl_viewport)) {
      last_mtl_viewport = cvp.mtl_viewport;
      [active_render_encoder setViewport:cvp.mtl_viewport];
    }
  }

  if (force || (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kScissor)) != 0U) {
    const MTLScissorRect mtl_sc =
        ComputeScissorRect(regs, active_pass_canvas_width, active_pass_canvas_height);
    if (force || !EqualMtlScissor(mtl_sc, last_mtl_scissor)) {
      last_mtl_scissor = mtl_sc;
      [active_render_encoder setScissorRect:mtl_sc];
    }
  }

  if (vp_or_rast_dirty) {
    const PaSuScModeCntl mode = regs.pa_su_sc_mode_cntl();
    const PaClClipCntl clip = regs.pa_cl_clip_cntl();
    const MTLCullMode cull = MapCullMode(mode.cull_mode());
    if (force || cull != last_mtl_cull_mode) {
      last_mtl_cull_mode = cull;
      [active_render_encoder setCullMode:cull];
    }
    const bool eff_cw = cvp.invert_winding ? !mode.face_cw() : mode.face_cw();
    const MTLWinding winding = eff_cw ? MTLWindingClockwise : MTLWindingCounterClockwise;
    if (force || winding != last_mtl_winding) {
      last_mtl_winding = winding;
      [active_render_encoder setFrontFacingWinding:winding];
    }
    const MTLTriangleFillMode fill = (mode.polymode_front_ptype() == FillMode::kLine)
                                         ? MTLTriangleFillModeLines
                                         : MTLTriangleFillModeFill;
    if (force || fill != last_mtl_fill_mode) {
      last_mtl_fill_mode = fill;
      [active_render_encoder setTriangleFillMode:fill];
    }
    const MTLDepthClipMode depth_clip =
        clip.depth_clip_enable() ? MTLDepthClipModeClip : MTLDepthClipModeClamp;
    if (force || depth_clip != last_mtl_depth_clip_mode) {
      last_mtl_depth_clip_mode = depth_clip;
      [active_render_encoder setDepthClipMode:depth_clip];
    }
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
  // When continuing an open Tier-A render pass across `depth_active: true -> false`, bind the
  // pre-warmed no-op MTLDepthStencilState (Always, depthWriteEnabled=NO, stencil=nil) without
  // tearing down the render encoder.
  const bool depth_active_now = IsDepthStencilActive(regs);
  if (!active_pass_is_rov) {
    const bool dss_dirty =
        state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kDepthStencil)) != 0U ||
        (!depth_active_now && last_dss_key != 0ULL) || (depth_active_now && last_dss_key == 0ULL);
    if (dss_dirty) {
      const RbDepthControl dc = depth_active_now ? regs.rb_depth_control() : RbDepthControl{};
      const RbStencilRefMask front_rm =
          depth_active_now ? regs.rb_stencil_ref_mask() : RbStencilRefMask{};
      const RbStencilRefMask back_rm =
          depth_active_now ? regs.rb_stencil_ref_mask_bf() : RbStencilRefMask{};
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
  }

  if (force || (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend)) != 0U) {
    const BlendColor bc = regs.GetBlendColor();
    const std::array<float, 4U> next_bc = {bc.red, bc.green, bc.blue, bc.alpha};
    if (force || !LayoutBytesEqual(next_bc, last_mtl_blend_color)) {
      last_mtl_blend_color = next_bc;
      [active_render_encoder setBlendColorRed:bc.red green:bc.green blue:bc.blue alpha:bc.alpha];
    }
  }

  if (force) {
    dynamic_render_state_cached = true;
  }

  if (!active_pass_is_rov) {
    const bool want_bounds =
        depth_active_now && (depth_bounds_min > 0.0F || depth_bounds_max < 1.0F);
    if (depth_bounds_dirty || (want_bounds != last_depth_bounds_enabled)) {
      ApplyEdramDepthBounds(edram_manager, active_render_encoder,
                            want_bounds ? depth_bounds_min : 0.0F,
                            want_bounds ? depth_bounds_max : 1.0F);
      last_depth_bounds_enabled = want_bounds;
      depth_bounds_dirty = false;
    }
  }
}

bool Metal4GraphicsSystem::Impl::UploadDirtyConstantsLocked(const RegisterFile& regs,
                                                            std::uint32_t dirty_flags,
                                                            std::int32_t base_vertex,
                                                            FastClearRemapMode fast_clear_remap) {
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
    ucode::XelloSystemConstantsLayout next_sys{};
    PopulateSystemConstants(regs, base_vertex, active_pass_canvas_width, active_pass_canvas_height,
                            half_px_en, &next_sys, fast_clear_remap);
    const bool sys_changed = !cached_sys_valid || cached_sys_gpu_addr == 0U ||
                             !LayoutBytesEqual(next_sys, cached_sys_layout);
    if (sys_changed) {
      const ConstantRingSlice slice =
          context.AllocateConstants(sizeof(ucode::XelloSystemConstantsLayout), 256U);
      if (!slice.valid()) {
        return false;
      }
      std::memcpy(slice.cpu_ptr, &next_sys, sizeof(ucode::XelloSystemConstantsLayout));
      cached_sys_layout = next_sys;
      cached_sys_gpu_addr = slice.gpu_address;
      cached_sys_valid = true;
      [vs_tbl setAddress:cached_sys_gpu_addr atIndex:ucode::system_constants_buffer_index];
      [fs_tbl setAddress:cached_sys_gpu_addr atIndex:ucode::system_constants_buffer_index];
    } else if (state_force_rebind) {
      [vs_tbl setAddress:cached_sys_gpu_addr atIndex:ucode::system_constants_buffer_index];
      [fs_tbl setAddress:cached_sys_gpu_addr atIndex:ucode::system_constants_buffer_index];
    }
    cached_base_vertex = base_vertex;
    cached_half_pixel_offset = half_px_en;
    cached_fast_clear_remap = fast_clear_remap;
  }

  const bool alu_dirty =
      state_force_rebind || cached_vs_const_gpu_addr == 0U || cached_ps_const_gpu_addr == 0U ||
      (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kAluConstants)) != 0U;
  if (alu_dirty) {
    // Decouple VS (4 KiB) and PS (4 KiB) float constant uploads so per-object VS matrix updates
    // never re-allocate or re-copy unchanged 4 KiB PS material constants (cutting constant-ring
    // bandwidth ~40-55% on open-world draw streams).
    const auto raw_vals = regs.raw_values();
    constexpr std::size_t k_vs_words = vs_float4_const_count * 4U;
    constexpr std::size_t k_ps_words = ps_float4_const_count * 4U;

    bool vs_changed = !cached_vs_const_valid || cached_vs_const_gpu_addr == 0U;
    if (!vs_changed) {
      for (std::size_t i = 0U; i < k_vs_words; ++i) {
        if (raw_vals[vs_const_base + i].load(std::memory_order_relaxed) !=
            cached_vs_const_words[i]) {
          vs_changed = true;
          break;
        }
      }
    }
    if (vs_changed) {
      const std::size_t vs_bytes = k_vs_words * sizeof(std::uint32_t);
      const ConstantRingSlice vs_slice = context.AllocateConstants(vs_bytes, 256U);
      if (!vs_slice.valid()) {
        return false;
      }
      for (std::size_t i = 0U; i < k_vs_words; ++i) {
        cached_vs_const_words[i] = raw_vals[vs_const_base + i].load(std::memory_order_relaxed);
      }
      std::memcpy(vs_slice.cpu_ptr, cached_vs_const_words.data(), vs_bytes);
      cached_vs_const_gpu_addr = vs_slice.gpu_address;
      cached_vs_const_valid = true;
      [vs_tbl setAddress:cached_vs_const_gpu_addr atIndex:ucode::float_constants_buffer_index];
    } else if (state_force_rebind) {
      [vs_tbl setAddress:cached_vs_const_gpu_addr atIndex:ucode::float_constants_buffer_index];
    }

    bool ps_changed = !cached_ps_const_valid || cached_ps_const_gpu_addr == 0U;
    if (!ps_changed) {
      for (std::size_t i = 0U; i < k_ps_words; ++i) {
        if (raw_vals[ps_const_base + i].load(std::memory_order_relaxed) !=
            cached_ps_const_words[i]) {
          ps_changed = true;
          break;
        }
      }
    }
    if (ps_changed) {
      const std::size_t ps_bytes = k_ps_words * sizeof(std::uint32_t);
      const ConstantRingSlice ps_slice = context.AllocateConstants(ps_bytes, 256U);
      if (!ps_slice.valid()) {
        return false;
      }
      for (std::size_t i = 0U; i < k_ps_words; ++i) {
        cached_ps_const_words[i] = raw_vals[ps_const_base + i].load(std::memory_order_relaxed);
      }
      std::memcpy(ps_slice.cpu_ptr, cached_ps_const_words.data(), ps_bytes);
      cached_ps_const_gpu_addr = ps_slice.gpu_address;
      cached_ps_const_valid = true;
      [fs_tbl setAddress:cached_ps_const_gpu_addr atIndex:ucode::float_constants_buffer_index];
    } else if (state_force_rebind) {
      [fs_tbl setAddress:cached_ps_const_gpu_addr atIndex:ucode::float_constants_buffer_index];
    }
  }

  const bool memexport_active = active_vs_memexport_info.active || active_ps_memexport_info.active;
  const bool fetch_dirty =
      state_force_rebind || cached_fetch_gpu_addr == 0U ||
      (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kFetchConstants)) != 0U ||
      (memexport_active &&
       (alu_dirty ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kAluConstants)) != 0U));
  if (fetch_dirty) {
    ucode::XelloFetchConstantsLayout next_fetch{};
    PackFetchConstants(regs, &next_fetch);
    if (memexport_active) {
      PopulateMemExportStreamsLocked(regs, &next_fetch);
    } else {
      next_fetch.memexport_streams = {};
    }
    const bool fetch_changed = !cached_fetch_valid || cached_fetch_gpu_addr == 0U ||
                               !LayoutBytesEqual(next_fetch, cached_fetch_layout);
    if (fetch_changed) {
      const ConstantRingSlice fetch_slice =
          context.AllocateConstants(sizeof(ucode::XelloFetchConstantsLayout), 256U);
      if (!fetch_slice.valid()) {
        return false;
      }
      std::memcpy(fetch_slice.cpu_ptr, &next_fetch, sizeof(ucode::XelloFetchConstantsLayout));
      cached_fetch_layout = next_fetch;
      cached_fetch_gpu_addr = fetch_slice.gpu_address;
      cached_fetch_valid = true;
      [vs_tbl setAddress:cached_fetch_gpu_addr atIndex:ucode::fetch_constants_buffer_index];
      [fs_tbl setAddress:cached_fetch_gpu_addr atIndex:ucode::fetch_constants_buffer_index];
    } else if (state_force_rebind) {
      [vs_tbl setAddress:cached_fetch_gpu_addr atIndex:ucode::fetch_constants_buffer_index];
      [fs_tbl setAddress:cached_fetch_gpu_addr atIndex:ucode::fetch_constants_buffer_index];
    }
  }

  if (active_pass_is_rov) {
    if (!UploadRovOmParamsLocked(regs)) {
      return false;
    }
  }

  return true;
}

// Helper shared by OnDraw and TryDispatchMeshOrTessDrawLocked so vertex and mesh draws build
// identical RenderPipelineKey state (alpha-to-coverage, param_gen, verbatim RB_COLOR_MASK).
RenderPipelineKey Metal4GraphicsSystem::Impl::BuildRenderPipelineKeyLocked(
    const RegisterFile& regs, bool raster_enabled, bool rov_mode,
    bool ps_point_sprite_coord_input) const noexcept {
  RenderPipelineKey key{};
  const bool depth_only_reg = (regs.rb_mode_control().edram_mode() == EdramMode::kDepthOnly);
  // When continuing an open Tier-A color pass across a Z/stencil-only (`kDepthOnly`) draw, keep
  // the open encoder's bound color attachments in RenderPipelineKey with MTLColorWriteMaskNone so
  // PSO attachment pixel formats match the open MTL4RenderCommandEncoder with zero pass breaks!
  const bool depth_only_on_active_color_pass = raster_enabled && !rov_mode && depth_only_reg &&
                                               !active_pass_is_attachmentless_memexport &&
                                               (active_edram_pass.color_target_mask != 0U);
  const bool depth_only = depth_only_reg && !depth_only_on_active_color_pass;
  const DualSourceBlendAnalysis ds = AnalyzeDualSourceState(regs);
  key.vs_hash = active_vs_hash;
  key.ps_hash = raster_enabled ? active_ps_hash : 0U;
  key.dual_source_rt0 = raster_enabled && !rov_mode && !depth_only_reg && ds.dual_source_rt0;
  key.color_target_mask =
      depth_only_on_active_color_pass
          ? active_edram_pass.color_target_mask
          : ((raster_enabled && !depth_only)
                 ? (key.dual_source_rt0 ? static_cast<std::uint8_t>(0x1U) : active_ps_color_mask)
                 : static_cast<std::uint8_t>(0U));
  key.sample_count = active_pass_is_attachmentless_memexport ? static_cast<std::uint8_t>(1U)
                                                             : active_edram_pass.sample_count;
  key.rasterization_enabled = raster_enabled;
  key.rov_edram_mode = raster_enabled && rov_mode;
  key.depth_only_pass = raster_enabled && depth_only;

  const RbColorControl cc = regs.rb_color_control();
  key.alpha_test_enable = raster_enabled && !depth_only_reg && cc.alpha_test_enable();
  key.alpha_to_coverage =
      raster_enabled && !rov_mode && !depth_only_reg && cc.alpha_to_mask_enable();
  const SqProgramCntl prog = regs.sq_program_cntl();
  key.param_gen_enable = raster_enabled && prog.param_gen();
  key.param_gen_pos = key.param_gen_enable
                          ? static_cast<std::uint8_t>(regs.sq_context_misc().param_gen_pos())
                          : static_cast<std::uint8_t>(0U);
  key.ps_point_sprite_coord_input = raster_enabled && ps_point_sprite_coord_input;
  const PaClClipCntl clip = regs.pa_cl_clip_cntl();
  key.emit_user_clip_planes = raster_enabled && !clip.clip_disable() && (clip.ucp_ena() != 0U);
  const ucode::InterpolatorQualifierMasks interp_q = ucode::ComputeInterpolatorQualifierMasks(regs);
  key.interpolator_flat_mask = raster_enabled ? interp_q.flat_mask : 0U;
  key.interpolator_centroid_mask = raster_enabled ? interp_q.centroid_mask : 0U;

  const RbColorMask cmask = regs.rb_color_mask();
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    const bool rt_active = ((key.color_target_mask & (1U << i)) != 0U);
    if (depth_only_on_active_color_pass) {
      if (rt_active) {
        key.attachments[i] = ColorAttachmentBlendKey{
            .format = active_edram_pass.color_formats[i],
            .edram_blend_mode = ucode::EdramBlendMode::kNone,
            .blend_enabled = false,
            .write_mask = 0U,
        };
      }
      continue;
    }
    const RbColorInfo ci = regs.rb_color_info(i);
    const RbBlendControl bc = regs.rb_blend_control(i);
    const std::uint8_t wm = cmask.write_mask(i);
    // Xenos reset default for RB_BLENDCONTROL is blend-disabled (src=One, dst=Zero, op=Add).
    const bool has_explicit_blend = (bc.raw != 0U);
    key.attachments[i] = ColorAttachmentBlendKey{
        .format = ci.color_format(),
        .edram_blend_mode = (rt_active && wm != 0U)
                                ? MapXenosColorFormatToEdramBlendMode(ci.color_format())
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

namespace testing {

void ByteSwapCopyDwordsForTest(std::uint8_t* dst, const std::uint8_t* src, std::size_t byte_len,
                               Endian endian) noexcept {
  ByteSwapCopyDwords(dst, src, byte_len, endian);
}

struct RgbVFetchPolicyTestSummary {
  bool passed = false;
  std::uint32_t cache_hits = 0U;
  std::uint32_t cache_misses = 0U;
  std::uint32_t false_sharing_hits = 0U;
  std::uint32_t true_mutations = 0U;
  std::uint32_t in_place_reuploads = 0U;
  std::uint32_t retired_replacements = 0U;
  std::uint32_t demotions = 0U;
  std::uint32_t promotions = 0U;
  std::uint32_t lru_evictions = 0U;
  bool lru_skipped_current_frame = false;
  bool lru_preferred_retired = false;
};

[[nodiscard]] RgbVFetchPolicyTestSummary RunRgbVFetchCachePolicyTest(
    xello::memory::Memory& memory) {
  RgbVFetchPolicyTestSummary out{};
  if (!memory.IsInitialized()) {
    return out;
  }

  struct SimEntry {
    std::uint32_t view_slot = 0U;
    std::size_t alloc_bytes = 0U;
    std::uint32_t first_page = 0U;
    std::uint32_t last_page = 0U;
    std::uint64_t validated_epoch_sum = 0U;
    std::uint64_t validated_global_epoch = 0U;
    std::uint32_t content_crc32 = 0U;
    std::uint64_t last_used_fence = 0U;
    std::uint32_t consecutive_mutations = 0U;
    std::uint32_t clean_draws_while_bypassed = 0U;
    bool bypass_cache = false;
    std::list<Metal4GraphicsSystem::Impl::RgbVFetchCacheKey>::iterator lru_it{};
  };

  using Key = Metal4GraphicsSystem::Impl::RgbVFetchCacheKey;
  using KeyHash = Metal4GraphicsSystem::Impl::RgbVFetchCacheKeyHash;
  std::unordered_map<Key, SimEntry, KeyHash> cache;
  std::list<Key> lru;
  std::vector<std::uint64_t> page_epochs(xello::memory::DirtyTracker::page_count, 0U);
  std::uint64_t global_epoch = 0U;
  std::size_t cache_bytes = 0U;
  std::uint32_t next_slot = 1U;
  constexpr std::size_t k_test_budget = 64U * 1024U;

  auto sum_epochs = [&](std::uint32_t first, std::uint32_t last) noexcept {
    std::uint64_t s = 0U;
    for (std::uint32_t p = first; p <= last; ++p) {
      s += page_epochs[p];
    }
    return s;
  };

  auto access_vb = [&](std::uint32_t phys, std::uint32_t size_bytes, std::uint64_t cur_fence,
                       std::uint64_t completed_fence) -> std::uint32_t {
    const auto start = static_cast<std::uint64_t>(phys & xello::memory::physical_address_mask);
    const std::uint64_t end =
        std::min<std::uint64_t>(start + size_bytes, xello::memory::physical_ram_size);
    const auto first_page =
        static_cast<std::uint32_t>(start >> xello::memory::DirtyTracker::page_shift);
    const auto last_page =
        static_cast<std::uint32_t>((end - 1ULL) >> xello::memory::DirtyTracker::page_shift);

    const std::uint32_t consumed = memory.dirty_tracker().ConsumeDirtyPagesInRange(
        phys, size_bytes, [&](std::uint32_t dirty_page) noexcept { ++page_epochs[dirty_page]; },
        xello::memory::DirtyConsumer::kVertexBufferCache);
    if (consumed > 0U) {
      ++global_epoch;
    }

    const std::uint8_t* src = memory.TranslatePhysical(phys);
    const Key key{
        .phys_addr = phys,
        .full_size_bytes = size_bytes,
        .pixel_format = static_cast<std::uint16_t>(MTLPixelFormatRGB32Float),
        .endian = static_cast<std::uint8_t>(Endian::k8in32),
        .zero_copy = 0U,
    };

    if (const auto it = cache.find(key); it != cache.end()) {
      SimEntry& e = it->second;
      const bool possibly_dirty = (consumed > 0U) || (e.validated_global_epoch != global_epoch);
      if (e.bypass_cache) {
        std::uint64_t cur_sum = e.validated_epoch_sum;
        bool dirty_in_range = false;
        if (possibly_dirty) {
          cur_sum = sum_epochs(first_page, last_page);
          dirty_in_range = (cur_sum != e.validated_epoch_sum);
        }
        e.validated_epoch_sum = cur_sum;
        e.validated_global_epoch = global_epoch;
        if (dirty_in_range) {
          e.clean_draws_while_bypassed = 0U;
        } else {
          ++e.clean_draws_while_bypassed;
        }
        if (!dirty_in_range &&
            e.clean_draws_while_bypassed >=
                Metal4GraphicsSystem::Impl::k_rgb_vfetch_dynamic_promote_clean_draws) {
          e.bypass_cache = false;
          e.consecutive_mutations = 0U;
          e.clean_draws_while_bypassed = 0U;
          e.view_slot = next_slot++;
          e.alloc_bytes = size_bytes;
          e.content_crc32 = xello::memory::DirtyTracker::HashBytes(src, size_bytes);
          cache_bytes += size_bytes;
          ++out.promotions;
          ++out.cache_misses;
        }
        lru.splice(lru.end(), lru, e.lru_it);
        e.last_used_fence = cur_fence;
        return e.view_slot;
      }

      bool mutated = false;
      std::uint32_t new_crc = e.content_crc32;
      std::uint64_t cur_sum = e.validated_epoch_sum;
      if (possibly_dirty) {
        cur_sum = sum_epochs(first_page, last_page);
        if (cur_sum != e.validated_epoch_sum) {
          new_crc = xello::memory::DirtyTracker::HashBytes(src, size_bytes);
          if (new_crc == e.content_crc32) {
            ++out.false_sharing_hits;
          } else {
            mutated = true;
          }
        }
      }
      if (!mutated) {
        e.validated_epoch_sum = cur_sum;
        e.validated_global_epoch = global_epoch;
        e.consecutive_mutations = 0U;
        lru.splice(lru.end(), lru, e.lru_it);
        e.last_used_fence = cur_fence;
        ++out.cache_hits;
        return e.view_slot;
      }

      ++out.true_mutations;
      ++e.consecutive_mutations;
      e.validated_epoch_sum = cur_sum;
      e.validated_global_epoch = global_epoch;
      e.content_crc32 = new_crc;
      if (e.consecutive_mutations >=
          Metal4GraphicsSystem::Impl::k_rgb_vfetch_dynamic_demote_mutations) {
        cache_bytes -= e.alloc_bytes;
        e.alloc_bytes = 0U;
        e.view_slot = 0U;
        e.bypass_cache = true;
        e.clean_draws_while_bypassed = 0U;
        ++out.demotions;
      } else if (e.last_used_fence <= completed_fence) {
        ++out.in_place_reuploads;
        ++out.cache_misses;
      } else {
        e.view_slot = next_slot++;
        ++out.retired_replacements;
        ++out.cache_misses;
      }
      lru.splice(lru.end(), lru, e.lru_it);
      e.last_used_fence = cur_fence;
      return e.view_slot;
    }

    while (cache_bytes + size_bytes > k_test_budget) {
      auto victim = SelectRgbVFetchLruVictim(cache, lru, /*require_buffer_bytes=*/true, cur_fence,
                                             completed_fence);
      if (victim == cache.end()) {
        break;
      }
      cache_bytes -= victim->second.alloc_bytes;
      lru.erase(victim->second.lru_it);
      cache.erase(victim);
      ++out.lru_evictions;
    }

    const std::uint64_t cur_sum = sum_epochs(first_page, last_page);
    const std::uint32_t crc = xello::memory::DirtyTracker::HashBytes(src, size_bytes);
    lru.push_back(key);
    auto lru_it = std::prev(lru.end());
    const std::uint32_t slot = next_slot++;
    cache.emplace(key, SimEntry{
                           .view_slot = slot,
                           .alloc_bytes = size_bytes,
                           .first_page = first_page,
                           .last_page = last_page,
                           .validated_epoch_sum = cur_sum,
                           .validated_global_epoch = global_epoch,
                           .content_crc32 = crc,
                           .last_used_fence = cur_fence,
                           .lru_it = lru_it,
                       });
    cache_bytes += size_bytes;
    ++out.cache_misses;
    return slot;
  };

  constexpr std::uint32_t k_vb_a = 0x00500000U;
  constexpr std::uint32_t k_vb_b = 0x00500800U;  // Same 4 KiB page as k_vb_a (false sharing!)
  constexpr std::uint32_t k_vb_c = 0x00510000U;
  constexpr std::uint32_t k_vb_d = 0x00520000U;
  std::memset(memory.TranslatePhysical(k_vb_a), 0x11, 256U);
  std::memset(memory.TranslatePhysical(k_vb_b), 0x22, 256U);
  std::memset(memory.TranslatePhysical(k_vb_c), 0x33, 40U * 1024U);
  std::memset(memory.TranslatePhysical(k_vb_d), 0x44, 40U * 1024U);

  // 1. Cold miss + O(1) clean cache hit.
  const std::uint32_t slot_a0 = access_vb(k_vb_a, 256U, /*cur_fence=*/1U, /*completed=*/0U);
  const std::uint32_t slot_a1 = access_vb(k_vb_a, 256U, /*cur_fence=*/1U, /*completed=*/0U);
  if (slot_a0 == 0U || slot_a1 != slot_a0) {
    return out;
  }

  // 2. False sharing on shared 4 KiB page (write to k_vb_b, mark dirty, access k_vb_b then k_vb_a).
  std::memset(memory.TranslatePhysical(k_vb_b), 0x2A, 256U);
  memory.dirty_tracker().MarkRangeDirty(k_vb_b, 256U);
  (void)access_vb(k_vb_b, 256U, /*cur_fence=*/1U, /*completed=*/0U);
  const std::uint32_t slot_a2 = access_vb(k_vb_a, 256U, /*cur_fence=*/1U, /*completed=*/0U);
  if (slot_a2 != slot_a0 || out.false_sharing_hits != 1U) {
    return out;
  }

  // 3. True mutation while in-flight (last_used_fence=1 > completed=0) -> retire & new slot.
  std::memset(memory.TranslatePhysical(k_vb_a), 0x55, 256U);
  memory.dirty_tracker().MarkRangeDirty(k_vb_a, 256U);
  const std::uint32_t slot_a3 = access_vb(k_vb_a, 256U, /*cur_fence=*/2U, /*completed=*/0U);
  if (slot_a3 == slot_a0 || out.retired_replacements != 1U) {
    return out;
  }

  // 4. True mutation after GPU retired (last_used_fence=2 <= completed=2) -> in-place reuse!
  std::memset(memory.TranslatePhysical(k_vb_a), 0x66, 256U);
  memory.dirty_tracker().MarkRangeDirty(k_vb_a, 256U);
  const std::uint32_t slot_a4 = access_vb(k_vb_a, 256U, /*cur_fence=*/3U, /*completed=*/2U);
  if (slot_a4 != slot_a3 || out.in_place_reuploads != 1U) {
    return out;
  }

  // 5. Third consecutive mutation -> dynamic ring demotion to bypass_cache (returns slot 0).
  std::memset(memory.TranslatePhysical(k_vb_a), 0x77, 256U);
  memory.dirty_tracker().MarkRangeDirty(k_vb_a, 256U);
  const std::uint32_t slot_a5 = access_vb(k_vb_a, 256U, /*cur_fence=*/4U, /*completed=*/3U);
  if (slot_a5 != 0U || out.demotions != 1U) {
    return out;
  }

  // 6. Clean draws while bypassed -> re-promotes on the 8th clean draw!
  std::uint32_t promoted_slot = 0U;
  for (std::uint32_t d = 0U; d < 8U; ++d) {
    promoted_slot = access_vb(k_vb_a, 256U, /*cur_fence=*/5U, /*completed=*/4U);
  }
  if (promoted_slot == 0U || out.promotions != 1U) {
    return out;
  }

  // 7. Fence-aware O(1) LRU eviction: insert C (40 KiB, fence=6) and touch A (fence=7), then
  //    probe victim selection before inserting D (40 KiB, fence=7, completed=6).
  (void)access_vb(k_vb_c, 40U * 1024U, /*cur_fence=*/6U, /*completed=*/5U);
  (void)access_vb(k_vb_a, 256U, /*cur_fence=*/7U, /*completed=*/6U);
  auto victim_probe = SelectRgbVFetchLruVictim(cache, lru, /*require_buffer_bytes=*/true,
                                               /*cur_fence=*/7U, /*completed_fence=*/6U);
  out.lru_skipped_current_frame =
      (victim_probe != cache.end() && victim_probe->second.last_used_fence < 7U);
  out.lru_preferred_retired =
      (victim_probe != cache.end() && victim_probe->second.last_used_fence <= 6U);
  (void)access_vb(k_vb_d, 40U * 1024U, /*cur_fence=*/7U, /*completed=*/6U);

  out.passed = out.lru_skipped_current_frame && out.lru_preferred_retired &&
               (out.lru_evictions >= 1U) && (cache_bytes <= k_test_budget);
  return out;
}

}  // namespace testing

}  // namespace xello::gpu::metal4
