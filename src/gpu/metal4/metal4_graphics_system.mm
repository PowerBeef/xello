// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/metal4_graphics_system.h"

#include "metal4_internal.h"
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
#include "xello/memory/memory.h"
#include "xello/memory/mmio.h"
#include "xello/memory/module_info.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_map>

namespace xello::gpu::metal4 {

namespace {

constexpr std::uint32_t k_min_vblank_interval_us = 100U;
constexpr std::uint32_t k_min_rt_dim = 1U;
constexpr std::uint32_t k_max_rt_dim = 4096U;
constexpr std::size_t k_readback_row_alignment = 256U;
constexpr std::string_view k_readback_mode_cvar_name = "gpu.readback_mode";

// Known retail TitleIDs whose GPU-to-CPU resolved guest RAM readbacks require immediate
// synchronous CPU visibility when gpu.readback_mode == "auto":
//   - 0x4D530910: Forza Motorsport 4 (car thumbnails / dynamic road reflections)
//   - 0x434307D4: Resident Evil 5 (Ch. 4-1/4-2 lighting / fog readback)
//   - 0x4D530919: Halo 4 (auto-exposure readback)
constexpr std::uint32_t k_title_id_forza4 = 0x4D530910U;
constexpr std::uint32_t k_title_id_re5 = 0x434307D4U;
constexpr std::uint32_t k_title_id_halo4 = 0x4D530919U;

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

[[nodiscard]] std::array<float, 4U> UnpackClearColorArray(std::uint32_t rb_clear_color) noexcept {
  return {
      static_cast<float>((rb_clear_color >> 0U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 8U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 16U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 24U) & 0xFFU) / 255.0F,
  };
}

[[nodiscard]] std::uint32_t PackBlendColorRgba8(const BlendColor& bc) noexcept {
  const auto to_u8 = [](float v) noexcept -> std::uint32_t {
    const float clamped = std::clamp(v, 0.0F, 1.0F);
    return static_cast<std::uint32_t>(std::lround(clamped * 255.0F)) & 0xFFU;
  };
  return to_u8(bc.red) | (to_u8(bc.green) << 8U) | (to_u8(bc.blue) << 16U) |
         (to_u8(bc.alpha) << 24U);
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
  switch (binding.format) {
    case ucode::VertexFormat::k32_32_32Float:
    default:
      *out_elem_bytes = 12U;
      return MTLPixelFormatRGB32Float;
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
    out_layout->texture_fetch[i][0] =
        (tfc.width_2d() & 0xFFFFU) | ((tfc.height_2d() & 0xFFFFU) << 16U);
    out_layout->texture_fetch[i][1] =
        (tfc.depth_3d() & 0xFFFFU) | ((tfc.mip_max_level() & 0xFFFFU) << 16U);
    out_layout->texture_fetch[i][2] =
        static_cast<std::uint32_t>(tfc.format()) | (static_cast<std::uint32_t>(tfc.endian()) << 8U);
    out_layout->texture_fetch[i][3] = tfc.swizzle();
  }
}

void PopulateSystemConstants(const RegisterFile& regs, std::int32_t base_vertex,
                             std::uint32_t rt_width, std::uint32_t rt_height,
                             ucode::XelloSystemConstantsLayout* out) noexcept {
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
  // Xenos D3D9 clip Z maps directly to Metal [0, 1] NDC by default.
  out->ndc_z_scale = 1.0F;
  out->ndc_z_offset = 0.0F;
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
    out->padding_0 = PackBlendColorRgba8(regs.GetBlendColor());
  } else {
    out->edram_format_flags = static_cast<std::uint32_t>(rt0_fmt);
    out->padding_0 = 0U;
  }

  const auto bools = regs.BoolWordsRaw();
  std::memcpy(out->bool_constants.data(), bools.data(), sizeof(out->bool_constants));
  const auto loops = regs.LoopConstantsRaw();
  std::memcpy(out->loop_constants.data(), loops.data(), sizeof(out->loop_constants));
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
  return dc.z_enable() || dc.z_write_enable() || dc.stencil_enable() ||
         (mode == EdramMode::kDepthOnly);
}

[[nodiscard]] ucode::XelloRovOmParamsLayout BuildRovOmParams(const RegisterFile& regs,
                                                             std::uint32_t rt_width,
                                                             std::uint8_t color_mask,
                                                             float depth_bounds_min,
                                                             float depth_bounds_max) noexcept {
  ucode::XelloRovOmParamsLayout rov{};
  const RbSurfaceInfo si = regs.rb_surface_info();
  const MsaaSamples msaa = si.msaa_samples();
  const std::uint32_t pitch_px = (si.surface_pitch() != 0U) ? si.surface_pitch() : rt_width;
  rov.edram_pitch_tiles =
      std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(pitch_px, msaa, false));
  rov.msaa_samples = static_cast<std::uint32_t>(msaa);
  rov.color_rt_mask = (color_mask != 0U) ? color_mask : 0x1U;

  const RbDepthControl dc = regs.rb_depth_control();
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
    const std::uint8_t wm = cmask.write_mask(i);
    rov.color_edram_base[i] = ci.color_base();
    rov.color_formats[i] = static_cast<std::uint32_t>(ci.color_format());
    rov.color_write_masks[i] = (wm != 0U) ? wm : 0xFU;
    if (bc.raw != 0U && bc.IsBlendEnabled()) {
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
  rov.blend_constant_rgba8 = PackBlendColorRgba8(regs.GetBlendColor());
  return rov;
}

std::mutex g_readback_cvar_mutex;
std::atomic<bool> g_readback_cvar_registered{false};
std::atomic<std::uint8_t> g_cached_readback_mode{static_cast<std::uint8_t>(ReadbackMode::kAuto)};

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
                                          std::uint32_t title_id) noexcept {
  if (configured != ReadbackMode::kAuto) {
    return configured;
  }
  if (title_id == k_title_id_forza4 || title_id == k_title_id_re5 || title_id == k_title_id_halo4) {
    return ReadbackMode::kFull;
  }
  return ReadbackMode::kFast;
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
  if (raw_const[1] != 0U && raw_const[0] < 0x08000000U) {
    return raw_const;
  }
  return {0U, 0U, 0U, 0U};
}

struct Metal4GraphicsSystem::Impl {
  Metal4GraphicsConfig config{};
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
  Metal4DisplayLink display_link;
  std::unique_ptr<CommandProcessor> command_processor;

  // Phase 8 presentation state (guarded by state_mutex).
  UpscalerMode upscaler_mode = UpscalerMode::kSpatial;
  bool frame_interpolation_enabled = false;
  bool hdr_edr_enabled = true;
  std::uint32_t target_fps = 120U;
  DisplayLayerConfig active_layer_config{};

  // P0-6 zero-copy UMA readback mode state (guarded by state_mutex).
  bool has_explicit_readback_mode = false;
  ReadbackMode explicit_readback_mode = ReadbackMode::kAuto;

  // Protected render-thread / backend command execution mutex (guards OnDraw/OnSwap/Resize).
  mutable std::mutex render_mutex;

  // Offscreen render target dimensions & active EdramManager pass metadata.
  std::uint32_t rt_width = 1280U;
  std::uint32_t rt_height = 720U;
  id<MTLTexture> color_texture = nil;
  EdramActivePassInfo active_edram_pass{};
  std::array<std::uint32_t, 4U> active_pass_color_bases{};
  std::uint32_t active_pass_depth_base = 0U;
  bool active_pass_depth_active = false;
  bool active_pass_is_rov = false;

  // Triple-buffered shared readback buffers (zero stall on OnSwap; coherent on ReadbackLastFrame).
  std::array<id<MTLBuffer>, Metal4Context::max_frames_in_flight> readback_buffers{};
  std::size_t readback_bytes_per_row = 0U;
  std::uint32_t last_readback_slot = 0U;
  std::uint64_t last_readback_fence = 0U;
  std::uint32_t last_readback_width = 0U;
  std::uint32_t last_readback_height = 0U;
  bool has_completed_readback = false;

  // Pre-allocated Metal 4.1 descriptors & state objects (zero steady-state draw allocations!).
  MTLLogicalToPhysicalColorAttachmentMap* color_attachment_map = nil;
  MTLTextureDescriptor* rgb_vfetch_desc = nil;
  NSUInteger rgb32f_buf_align = 16U;
  std::unordered_map<std::uint32_t, id<MTLDepthStencilState>> depth_stencil_cache;

  // Active encoder & frame state.
  id<MTL4RenderCommandEncoder> active_render_encoder = nil;
  bool argument_tables_dirty = false;
  bool frame_cleared_color = false;
  bool frame_cleared_depth = false;
  bool frame_has_draws = false;
  bool frame_has_memexport = false;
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
  std::vector<ucode::RgbVFetchBinding> active_vs_rgb_vfetch_bindings;

  // Reusable scratch buffers for PrimitiveProcessor (zero steady-state heap churn).
  std::vector<std::uint32_t> converted_indices_scratch;
  std::vector<RectListSynthesisRecord> rect_records_scratch;

  bool state_force_rebind = true;
  bool pipeline_dirty = true;
  std::uint64_t last_seen_spec_gen = 0U;
  RenderPipelineKey last_pipeline_key{};
  std::uint64_t last_pipeline_handle = 0U;
  id<MTLRenderPipelineState> last_bound_pso = nil;
  id<MTLDepthStencilState> last_bound_dss = nil;
  std::uint32_t last_dss_key = 0xFFFFFFFFU;

  std::int32_t cached_base_vertex = 0;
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
  std::atomic<std::uint64_t> swap_count{0U};
  std::atomic<std::uint64_t> vblank_count{0U};
  std::uint32_t gpu_write_back_ptr = 0U;

  mutable std::mutex callback_mutex;
  VBlankCallback interrupt_callback;
  FramePresentCallback present_callback;

  mutable std::mutex vblank_mutex;
  std::condition_variable vblank_cv;
  bool vblank_stop_requested = false;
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
  std::atomic<std::uint64_t> shader_loads{0U};
  std::atomic<std::uint64_t> tier_a_passes{0U};
  std::atomic<std::uint64_t> tier_b_passes{0U};
  std::atomic<std::uint64_t> tier_escalations{0U};
  std::atomic<std::uint64_t> tier_deescalations{0U};
  std::atomic<std::uint64_t> mesh_shader_draws{0U};
  std::atomic<std::uint64_t> tess_draws{0U};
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
    return ResolveEffectiveReadbackMode(ConfiguredReadbackMode(), config.title_id);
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
        frame_cleared_color = false;
        frame_cleared_depth = false;
        color_texture = GetEdramActiveColorTexture(edram_manager, 0U);
      }
      return true;
    }
  }

  id<MTLDepthStencilState> GetOrCreateDepthStencilStateLocked(const RbDepthControl& dc) {
    const std::uint32_t key = (dc.z_enable() ? 1U : 0U) | (dc.z_write_enable() ? 2U : 0U) |
                              (static_cast<std::uint32_t>(dc.z_func()) << 2U);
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
    argument_tables_dirty = false;
    barrier_tracker.EndEncoder();
  }

  EdramPassDesc BuildEdramPassDescLocked(const RegisterFile& regs, std::uint8_t color_mask,
                                         bool /*transient_color*/,
                                         bool clear_depth) const noexcept {
    const RbSurfaceInfo surf_info = regs.rb_surface_info();
    const MsaaSamples msaa = surf_info.msaa_samples();
    const std::uint32_t pitch_px =
        (surf_info.surface_pitch() != 0U) ? surf_info.surface_pitch() : rt_width;

    EdramPassDesc desc{};
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((color_mask & (1U << i)) == 0U) {
        continue;
      }
      const RbColorInfo ci = regs.rb_color_info(i);
      const bool should_clear = !frame_cleared_color;
      desc.color_targets[i] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = should_clear,
          .edram_base = ci.color_base(),
          .pitch_pixels = pitch_px,
          .height_pixels = rt_height,
          .msaa_samples = msaa,
          .color_format = ci.color_format(),
      };
    }

    const RbDepthInfo di = regs.rb_depth_info();
    const bool depth_active = IsDepthStencilActive(regs);
    desc.depth_target = EdramSurfaceDesc{
        .active = depth_active,
        .is_depth = true,
        .cleared_before_load = clear_depth,
        .edram_base = di.depth_base(),
        .pitch_pixels = pitch_px,
        .height_pixels = rt_height,
        .msaa_samples = msaa,
        .depth_format = di.depth_format(),
    };
    return desc;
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

  void MarkMemExportDirtyPagesLocked() noexcept {
    for (std::uint32_t s = 0U; s < ucode::max_memexport_streams; ++s) {
      const ucode::MemExportDirtyRange range = ucode::ComputeMemExportDirtyRange(
          cached_fetch_layout.memexport_streams[s], static_cast<std::uint8_t>(s));
      if (range.size_bytes > 0U) {
        if (memory != nullptr && memory->IsInitialized()) {
          memory->dirty_tracker().MarkRangeDirty(range.physical_base_bytes, range.size_bytes);
        }
        if (texture_cache.IsInitialized()) {
          texture_cache.MarkGpuWrittenRange(range.physical_base_bytes, range.size_bytes);
        }
      }
    }
  }

  bool UploadRovOmParamsLocked(const RegisterFile& regs) {
    if (!active_pass_is_rov || !edram_rov_engine.IsInitialized()) {
      return true;
    }
    const std::uint8_t mask = (active_ps_color_mask != 0U) ? active_ps_color_mask : 0x1U;
    const ucode::XelloRovOmParamsLayout rov =
        BuildRovOmParams(regs, rt_width, mask, depth_bounds_min, depth_bounds_max);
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
    return true;
  }

  bool EnsureFrameActiveLocked() {
    if (context.IsFrameActive()) {
      return true;
    }
    if (!context.BeginFrame()) {
      return false;
    }
    barrier_tracker.BeginCommandBuffer();
    state_force_rebind = true;
    cached_sys_gpu_addr = 0U;
    cached_vs_const_gpu_addr = 0U;
    cached_ps_const_gpu_addr = 0U;
    cached_fetch_gpu_addr = 0U;
    return true;
  }

  void BindTexturesBeforeRenderPassLocked(const RegisterFile& regs) {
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
    for (std::uint32_t slot = 0U; slot < ucode::max_texture_bindings; ++slot) {
      if (!bound[slot].valid) {
        continue;
      }
      const NSUInteger smp_slot = slot & (ucode::max_sampler_bindings - 1U);
      if ((active_vs_texture_mask & (1U << slot)) != 0U) {
        [vs_tbl setTexture:bound[slot].texture_id atIndex:slot];
        [vs_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
      }
      if ((active_ps_texture_mask & (1U << slot)) != 0U) {
        [fs_tbl setTexture:bound[slot].texture_id atIndex:slot];
        [fs_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
      }
    }
  }

  void BindRgbVFetchTextureBuffersLocked(const RegisterFile& regs) {
    if (active_vs_rgb_vfetch_bindings.empty() || rgb_vfetch_desc == nil) {
      return;
    }

    id<MTLTextureViewPool> pool = context.impl()->texture_view_pool;
    id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
    const NSUInteger align = std::max<NSUInteger>(rgb32f_buf_align, 16U);

    for (const auto& binding : active_vs_rgb_vfetch_bindings) {
      const VertexFetchConstant vfc = regs.GetVertexFetchConstant(binding.fetch_slot);
      std::uint32_t phys = 0U;
      if (!CommandProcessor::NormalizePhysicalAddress(vfc.address(), &phys)) {
        phys = vfc.address() & xello::memory::physical_address_mask;
      }

      std::uint32_t elem_bytes = 12U;
      const MTLPixelFormat fmt = MapRgbVFetchPixelFormat(binding, &elem_bytes);
      const std::uint32_t size_dwords = std::max<std::uint32_t>(vfc.size_dwords(), 3U);
      const std::uint32_t elem_count = std::max<std::uint32_t>(size_dwords / 3U, 1U);
      const std::size_t raw_bytes = static_cast<std::size_t>(elem_count) * elem_bytes;
      const std::size_t aligned_bytes = xello::base::AlignUp(raw_bytes, align);

      const std::uint32_t view_slot = context.impl()->AllocateTransientViewSlot();
      if (view_slot == 0U) {
        continue;
      }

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

      MTLResourceID view_id{};
      if (vfc.endian() == Endian::kNone && (phys % align) == 0U && context.HasGuestRamBuffer() &&
          static_cast<std::uint64_t>(phys) + aligned_bytes <= context.GuestRamSizeBytes()) {
        // Zero-copy read-only RGB* texture buffer view straight over 512 MiB guestRAMBuffer!
        view_id = [pool setTextureViewFromBuffer:context.impl()->guest_ram_buffer
                                      descriptor:rgb_vfetch_desc
                                          offset:phys
                                     bytesPerRow:aligned_bytes
                                         atIndex:view_slot];
      } else if (memory != nullptr && memory->IsInitialized()) {
        // Endian-swapped (k8in32) or unaligned vertex stream: stage aligned slice in constant ring.
        const ConstantRingSlice slice = context.AllocateConstants(aligned_bytes, align);
        if (!slice.valid()) {
          continue;
        }
        const std::uint32_t dwords_to_copy = elem_count * 3U;
        const std::uint8_t* src = memory->TranslatePhysical(phys);
        auto* dst = static_cast<std::uint32_t*>(slice.cpu_ptr);
        for (std::uint32_t w = 0U; w < dwords_to_copy; ++w) {
          std::uint32_t raw = 0U;
          std::memcpy(&raw, src + (static_cast<std::size_t>(w) * 4U), sizeof(raw));
          dst[w] = GpuEndianSwap32(raw, vfc.endian());
        }
        view_id = [pool setTextureViewFromBuffer:context.impl()->constant_ring_buffer
                                      descriptor:rgb_vfetch_desc
                                          offset:slice.buffer_offset
                                     bytesPerRow:aligned_bytes
                                         atIndex:view_slot];
      } else {
        continue;
      }

      [vs_tbl setTexture:view_id atIndex:binding.texture_index];
      rgb_vfetch_views_stamped.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  bool RenderPassConfigMatchesActive(const RegisterFile& regs) const noexcept {
    if (active_render_encoder == nil) {
      return false;
    }
    const std::uint8_t req_samples =
        EdramManager::MsaaSampleCount(regs.rb_surface_info().msaa_samples());
    if (req_samples != active_edram_pass.sample_count) {
      return false;
    }
    const std::uint8_t mask = (active_ps_color_mask != 0U) ? active_ps_color_mask : 0x1U;
    if ((static_cast<std::uint32_t>(mask) &
         ~static_cast<std::uint32_t>(active_edram_pass.color_target_mask)) != 0U) {
      return false;
    }
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((mask & (1U << i)) != 0U) {
        const RbColorInfo ci = regs.rb_color_info(i);
        if (ci.color_format() != active_edram_pass.color_formats[i] ||
            ci.color_base() != active_pass_color_bases[i]) {
          return false;
        }
      }
    }
    const RbDepthInfo di = regs.rb_depth_info();
    const bool depth_active = IsDepthStencilActive(regs);
    if (depth_active != active_pass_depth_active ||
        (depth_active && (di.depth_base() != active_pass_depth_base ||
                          di.depth_format() != active_edram_pass.depth_format))) {
      return false;
    }
    if (config.enable_tier_b_rov && edram_rov_engine.IsInitialized()) {
      const EdramPassDesc cand_desc = BuildEdramPassDescLocked(
          regs, mask, /*transient_color=*/false, /*clear_depth=*/!frame_cleared_depth);
      const EdramTierDecision eval =
          edram_manager.tier_policy().EvaluateRenderPass(cand_desc, GetFastEdramModeOverride());
      const bool wants_rov = (eval.selected_tier == EdramTier::kTierB_BitExactROV);
      if (wants_rov != active_pass_is_rov) {
        return false;
      }
    }
    return true;
  }

  bool EnsureRenderEncoderLocked(const RegisterFile& regs, bool force_tier_a = false) {
    if (!EnsureFrameActiveLocked()) {
      return false;
    }

    if (active_render_encoder != nil) {
      if ((!force_tier_a || !active_pass_is_rov) && RenderPassConfigMatchesActive(regs)) {
        return true;
      }
      EndRenderEncoderLocked();
    }

    const RbSurfaceInfo surf_info = regs.rb_surface_info();
    const MsaaSamples msaa = surf_info.msaa_samples();
    const std::uint32_t pitch_px =
        (surf_info.surface_pitch() != 0U) ? surf_info.surface_pitch() : rt_width;
    const std::uint8_t color_mask = (active_ps_color_mask != 0U) ? active_ps_color_mask : 0x1U;
    const RbDepthInfo di = regs.rb_depth_info();
    const RbDepthControl dc = regs.rb_depth_control();
    const bool depth_active = IsDepthStencilActive(regs);

    // CRIT-06: Default Tier-A eDRAM backing textures to persistent MTLStorageModePrivate so
    // mid-frame pass breaks (texture uploads, constant ring flushes, depth resolves, Tier-A <->
    // Tier-B transitions) never destroy framebuffer or Z-buffer contents. Opt into zero-RAM
    // MTLStorageModeMemoryless only when readback capture is explicitly disabled AND this is a
    // fresh untextured single-pass clear with no persistent depth surface.
    const bool allow_transient_memoryless = !config.enable_readback_capture &&
                                            config.edram_config.prefer_memoryless_transient &&
                                            !frame_cleared_color && !frame_cleared_depth &&
                                            ((active_vs_texture_mask | active_ps_texture_mask) == 0U) &&
                                            !depth_active;

    EdramRenderPassRequest pass_req{};
    pass_req.width = rt_width;
    pass_req.height = rt_height;
    pass_req.msaa_samples = msaa;
    pass_req.transient_color = allow_transient_memoryless;
    pass_req.transient_depth = allow_transient_memoryless;
    pass_req.enable_depth_stencil = true;
    pass_req.clear_depth = !frame_cleared_depth;
    pass_req.clear_stencil = !frame_cleared_depth;
    pass_req.force_tier_a = force_tier_a || !config.enable_tier_b_rov;

    const RbDepthClearValue dcv = regs.rb_depth_clear_value();
    if (dcv.raw != 0U) {
      pass_req.clear_depth_value = (di.depth_format() == DepthRenderTargetFormat::kD24FS8)
                                       ? Float20e4To32(dcv.depth_clear())
                                       : (static_cast<float>(dcv.depth_clear()) / 16777215.0F);
      pass_req.clear_stencil_value = dcv.stencil_clear();
    } else {
      const bool reversed_z = (dc.z_func() == CompareFunction::kGreater ||
                               dc.z_func() == CompareFunction::kGreaterEqual);
      pass_req.clear_depth_value = reversed_z ? 0.0F : 1.0F;
      pass_req.clear_stencil_value = 0U;
    }

    const auto clear_rgba = UnpackClearColorArray(regs.rb_clear_color());
    active_pass_color_bases.fill(0U);
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const bool active = (color_mask & (1U << i)) != 0U;
      if (!active) {
        continue;
      }
      const RbColorInfo ci = regs.rb_color_info(i);
      const bool should_clear = !frame_cleared_color;
      active_pass_color_bases[i] = ci.color_base();
      pass_req.clear_color[i] = should_clear;
      pass_req.clear_color_values[i] = clear_rgba;
      pass_req.pass_desc.color_targets[i] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = should_clear,
          .edram_base = ci.color_base(),
          .pitch_pixels = pitch_px,
          .height_pixels = rt_height,
          .msaa_samples = msaa,
          .color_format = ci.color_format(),
      };
    }

    const std::uint32_t eff_depth_base = di.depth_base();
    active_pass_depth_base = eff_depth_base;
    active_pass_depth_active = depth_active;
    pass_req.pass_desc.depth_target = EdramSurfaceDesc{
        .active = depth_active,
        .is_depth = true,
        .cleared_before_load = pass_req.clear_depth,
        .edram_base = eff_depth_base,
        .pitch_pixels = pitch_px,
        .height_pixels = rt_height,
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
    active_render_encoder = [cmd_buf renderCommandEncoderWithDescriptor:rp_desc];
    if (active_render_encoder == nil) {
      return false;
    }

    active_pass_is_rov = (active_edram_pass.executed_tier == EdramTier::kTierB_BitExactROV);
    frame_cleared_color = true;
    frame_cleared_depth = true;

    barrier_tracker.BeginEncoder(EncoderDomain::kRender);
    if (active_pass_is_rov) {
      active_render_encoder.label = @"Xello-TierB-ROV-TranslatedPass";
      const BarrierRecord edram_barrier = barrier_tracker.PlanReadBarrier(
          ResourceDomain::kEdramBuffer, GpuStage::kFragment, /*aliased_read=*/true);
      EmitBarrierOnEncoder(active_render_encoder, edram_barrier);
    } else {
      color_texture = GetEdramActiveColorTexture(edram_manager, 0U);
      const BarrierRecord rt_barrier = barrier_tracker.PlanReadBarrier(
          ResourceDomain::kRenderTarget, GpuStage::kFragment, /*aliased_read=*/true);
      EmitBarrierOnEncoder(active_render_encoder, rt_barrier);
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
    last_dss_key = 0xFFFFFFFFU;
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
    const std::uint32_t pitch_px =
        (info.surface_info.surface_pitch() != 0U) ? info.surface_info.surface_pitch() : rt_width;

    EdramRenderPassRequest pass_req{};
    pass_req.width = rt_width;
    pass_req.height = rt_height;
    pass_req.msaa_samples = msaa;
    pass_req.transient_color = false;
    pass_req.transient_depth = false;
    pass_req.enable_depth_stencil = false;
    pass_req.clear_color.fill(false);
    pass_req.clear_depth = false;
    pass_req.clear_stencil = false;
    pass_req.force_tier_a = true;

    active_pass_color_bases.fill(0U);
    active_pass_color_bases[rt_idx] = info.source_color_info.color_base();
    pass_req.pass_desc.color_targets[rt_idx] = EdramSurfaceDesc{
        .active = true,
        .is_depth = false,
        .cleared_before_load = false,
        .edram_base = info.source_color_info.color_base(),
        .pitch_pixels = pitch_px,
        .height_pixels = rt_height,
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
    active_render_encoder = [cmd_buf renderCommandEncoderWithDescriptor:rp_desc];
    if (active_render_encoder == nil) {
      return false;
    }

    active_pass_is_rov = false;
    color_texture = GetEdramActiveColorTexture(edram_manager, 0U);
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
    last_dss_key = 0xFFFFFFFFU;
    state_force_rebind = true;
    argument_tables_dirty = true;
    return true;
  }

  void ApplyDynamicRenderStateLocked(const RegisterFile& regs, std::uint32_t dirty_flags) {
    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kViewport)) != 0U) {
      const ViewportState vp = regs.GetViewport();
      MTLViewport mtl_vp{};
      if (vp.x_scale != 0.0F || vp.y_scale != 0.0F) {
        const double abs_xs = std::abs(static_cast<double>(vp.x_scale));
        const double abs_ys = std::abs(static_cast<double>(vp.y_scale));
        mtl_vp.originX = static_cast<double>(vp.x_offset) - abs_xs;
        mtl_vp.originY = static_cast<double>(vp.y_offset) - abs_ys;
        mtl_vp.width = std::max(1.0, abs_xs * 2.0);
        mtl_vp.height = std::max(1.0, abs_ys * 2.0);
        const double z0 = std::clamp(static_cast<double>(vp.z_offset), 0.0, 1.0);
        const double z1 = std::clamp(static_cast<double>(vp.z_offset + vp.z_scale), 0.0, 1.0);
        mtl_vp.znear = std::min(z0, z1);
        mtl_vp.zfar = (std::abs(z1 - z0) > 1e-6) ? std::max(z0, z1) : 1.0;
      } else {
        mtl_vp.originX = 0.0;
        mtl_vp.originY = 0.0;
        mtl_vp.width = static_cast<double>(rt_width);
        mtl_vp.height = static_cast<double>(rt_height);
        mtl_vp.znear = 0.0;
        mtl_vp.zfar = 1.0;
      }
      [active_render_encoder setViewport:mtl_vp];
    }

    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kScissor)) != 0U) {
      const ScissorRect sc = regs.GetWindowScissor();
      MTLScissorRect mtl_sc{};
      if (sc.right > sc.left && sc.bottom > sc.top) {
        const std::uint32_t x = std::min(sc.left, rt_width - 1U);
        const std::uint32_t y = std::min(sc.top, rt_height - 1U);
        const std::uint32_t r = std::clamp(sc.right, x + 1U, rt_width);
        const std::uint32_t b = std::clamp(sc.bottom, y + 1U, rt_height);
        mtl_sc.x = x;
        mtl_sc.y = y;
        mtl_sc.width = r - x;
        mtl_sc.height = b - y;
      } else {
        mtl_sc.x = 0U;
        mtl_sc.y = 0U;
        mtl_sc.width = rt_width;
        mtl_sc.height = rt_height;
      }
      [active_render_encoder setScissorRect:mtl_sc];
    }

    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kRasterizer)) != 0U) {
      const PaSuScModeCntl mode = regs.pa_su_sc_mode_cntl();
      [active_render_encoder setCullMode:MapCullMode(mode.cull_mode())];
      [active_render_encoder
          setFrontFacingWinding:mode.face_cw() ? MTLWindingClockwise : MTLWindingCounterClockwise];
      [active_render_encoder setTriangleFillMode:(mode.polymode_front_ptype() == FillMode::kLine)
                                                     ? MTLTriangleFillModeLines
                                                     : MTLTriangleFillModeFill];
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

    if (!active_pass_is_rov &&
        (state_force_rebind ||
         (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kDepthStencil)) != 0U)) {
      const RbDepthControl dc = regs.rb_depth_control();
      id<MTLDepthStencilState> dss = GetOrCreateDepthStencilStateLocked(dc);
      if (dss != nil && dss != last_bound_dss) {
        [active_render_encoder setDepthStencilState:dss];
        last_bound_dss = dss;
        last_dss_key = (dc.z_enable() ? 1U : 0U) | (dc.z_write_enable() ? 2U : 0U) |
                       (static_cast<std::uint32_t>(dc.z_func()) << 2U);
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
                                  std::int32_t base_vertex) {
    id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
    id<MTL4ArgumentTable> fs_tbl = context.impl()->fragment_argument_table;

    const bool sys_dirty =
        state_force_rebind || cached_sys_gpu_addr == 0U || base_vertex != cached_base_vertex ||
        (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kViewport) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kBoolConstants) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kLoopConstants) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets))) != 0U;

    if (sys_dirty) {
      PopulateSystemConstants(regs, base_vertex, rt_width, rt_height, &cached_sys_layout);
      const ConstantRingSlice slice =
          context.AllocateConstants(sizeof(ucode::XelloSystemConstantsLayout), 256U);
      if (!slice.valid()) {
        return false;
      }
      std::memcpy(slice.cpu_ptr, &cached_sys_layout, sizeof(ucode::XelloSystemConstantsLayout));
      cached_sys_gpu_addr = slice.gpu_address;
      cached_base_vertex = base_vertex;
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

  std::uint64_t FlushFrameLocked(bool perform_readback, bool wait_for_gpu) {
    EndRenderEncoderLocked();

    const bool can_readback_color =
        (color_texture != nil && color_texture.storageMode != MTLStorageModeMemoryless &&
         color_texture.sampleCount == 1U && color_texture.pixelFormat == MTLPixelFormatRGBA8Unorm);
    const bool need_readback = perform_readback && config.enable_readback_capture &&
                               can_readback_color && color_dirty_for_readback;

    if (!context.IsFrameActive() && !need_readback) {
      return context.LastSubmittedFenceValue();
    }

    if (!context.IsFrameActive() && need_readback) {
      if (!context.BeginFrame()) {
        return 0U;
      }
      barrier_tracker.BeginCommandBuffer();
    }

    const std::uint32_t slot = context.CurrentFrameSlot();
    if (need_readback && readback_buffers[slot] != nil) {
      id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
      id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
      if (comp_enc != nil) {
        barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
        const BarrierRecord rb_barrier =
            barrier_tracker.PlanReadBarrier(ResourceDomain::kRenderTarget, GpuStage::kBlit);
        EmitBarrierOnEncoder(comp_enc, rb_barrier);

        [comp_enc copyFromTexture:color_texture
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(rt_width, rt_height, 1)
                            toBuffer:readback_buffers[slot]
                   destinationOffset:0
              destinationBytesPerRow:readback_bytes_per_row
            destinationBytesPerImage:0];
        barrier_tracker.RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
        // Prevent write-after-read overlap if the next triple-buffered frame clears/renders into
        // color_texture before this readback blit retires on the GPU timeline.
        const BarrierRecord war_barrier =
            barrier_tracker.PlanProducerBarrier(ResourceDomain::kRenderTarget, GpuStage::kBlit,
                                                GpuStage::kFragment, BarrierVisibility::kNone);
        EmitBarrierOnEncoder(comp_enc, war_barrier);
        [comp_enc endEncoding];
        barrier_tracker.EndEncoder();
      }
    }

    barrier_tracker.EndCommandBuffer();
    const std::uint64_t fence = context.EndAndCommitFrame();
    frame_has_draws = false;
    if (frame_has_memexport && fence > 0U) {
      memexport_shared_events.fetch_add(1U, std::memory_order_relaxed);
      frame_has_memexport = false;
    }

    if (need_readback && fence > 0U) {
      last_readback_slot = slot;
      last_readback_fence = fence;
      last_readback_width = rt_width;
      last_readback_height = rt_height;
      has_completed_readback = true;
      color_dirty_for_readback = false;
    }

    if (wait_for_gpu && fence > 0U) {
      (void)context.WaitForFence(fence, 5000U);
    }
    return fence;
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
      const std::uint32_t hos_cntl = regs.Read(Register::kVgtHosCntl);
      const auto min_lvl = std::bit_cast<float>(regs.Read(Register::kVgtHosMinTessLevel));
      const auto max_lvl = std::bit_cast<float>(regs.Read(Register::kVgtHosMaxTessLevel));
      const float eff_min = (std::isfinite(min_lvl) && min_lvl >= 1.0F) ? min_lvl : 1.0F;
      const float eff_max = (std::isfinite(max_lvl) && max_lvl >= eff_min) ? max_lvl : 16.0F;

      const std::uint32_t cp_per_patch =
          (info.primitive_type == PrimitiveType::kQuadPatch)
              ? 4U
              : ((info.primitive_type == PrimitiveType::kLinePatch) ? 2U : 3U);
      const std::uint32_t patch_count =
          std::max<std::uint32_t>(1U, info.index_count / cp_per_patch);

      TessPatchMeshDrawRequest treq{};
      treq.patch_type = info.primitive_type;
      treq.tess_mode = DecodeVgtHosTessMode(hos_cntl);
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

      const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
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
        }
        return true;
      }

      if (!EnsureRenderEncoderLocked(regs, /*force_tier_a=*/true)) {
        return true;
      }
      const std::uint32_t dirty = regs.ConsumeDirtyFlags();
      ApplyDynamicRenderStateLocked(regs, dirty);
      treq.target.color_format = active_edram_pass.color_formats[0];
      treq.target.sample_count = active_edram_pass.sample_count;
      if (mesh_pipeline_manager.EncodeTessPatchMeshDraw((__bridge void*)active_render_encoder, treq,
                                                        &barrier_tracker)) {
        argument_tables_dirty = true;
        last_bound_pso = nil;
        state_force_rebind = true;
        barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
        tess_draws.fetch_add(1U, std::memory_order_relaxed);
        mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
        draws_executed.fetch_add(1U, std::memory_order_relaxed);
        frame_has_draws = true;
        color_dirty_for_readback = true;
        swapped_since_last_draw = false;
      }
      return true;
    }

    // Do not intercept custom RGB32Float texture-buffer vfetch shaders, immediate inline index
    // streams, ROV passes, or memexport shaders on rect/quad/point paths.
    if (active_pass_is_rov || !active_vs_rgb_vfetch_bindings.empty() ||
        info.index_source == IndexSource::kImmediate || active_vs_uses_memexport ||
        active_ps_uses_memexport || vfc0.size_dwords() == 0U) {
      return false;
    }

    if (is_rect_quad) {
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
      rreq.viewport_width = static_cast<float>(rt_width);
      rreq.viewport_height = static_cast<float>(rt_height);
      rreq.target.color_format = active_edram_pass.color_formats[0];
      rreq.target.sample_count = active_edram_pass.sample_count;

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
        color_dirty_for_readback = true;
        swapped_since_last_draw = false;
        return true;
      }
      return false;
    }

    // Sized kPointList point sprites (when PA_SU_POINT_SIZE > 1px or VS writes point size).
    const std::array<float, 2U> pt_size =
        DecodeXenosPointSizeRegister(regs.Read(Register::kPaSuPointSize));
    const bool is_sized_point =
        (pt_size[0] > 1.0F || pt_size[1] > 1.0F || active_vs_writes_point_size);
    if (!is_sized_point) {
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
    preq.viewport_width = static_cast<float>(rt_width);
    preq.viewport_height = static_cast<float>(rt_height);
    preq.target.color_format = active_edram_pass.color_formats[0];
    preq.target.sample_count = active_edram_pass.sample_count;

    if (mesh_pipeline_manager.EncodePointSpriteMeshDraw((__bridge void*)active_render_encoder, preq,
                                                        &barrier_tracker)) {
      argument_tables_dirty = true;
      last_bound_pso = nil;
      state_force_rebind = true;
      barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
      mesh_shader_draws.fetch_add(1U, std::memory_order_relaxed);
      draws_executed.fetch_add(1U, std::memory_order_relaxed);
      frame_has_draws = true;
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
    vblank_stop_requested = false;
    vblank_running = true;
    vblank_thread =
        xello::base::SpawnThread(xello::base::ThreadRole::kBackgroundIo, "xello-metal4-vblank",
                                 [this]() { VBlankThreadMain(); });
  }

  void StopVBlankThread() noexcept {
    std::thread to_join;
    {
      std::scoped_lock lock(vblank_mutex);
      if (!vblank_running && !vblank_thread.joinable()) {
        return;
      }
      vblank_stop_requested = true;
      to_join = std::move(vblank_thread);
      vblank_running = false;
    }
    vblank_cv.notify_all();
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
    const std::uint32_t interval_us = std::max(config.vblank_interval_us, k_min_vblank_interval_us);
    const auto interval = std::chrono::microseconds(interval_us);
    auto next_tick = std::chrono::steady_clock::now() + interval;

    for (;;) {
      {
        std::unique_lock lock(vblank_mutex);
        if (vblank_cv.wait_until(lock, next_tick, [this]() { return vblank_stop_requested; })) {
          return;
        }
      }

      vblank_count.fetch_add(1U, std::memory_order_acq_rel);
      VBlankCallback cb;
      {
        std::scoped_lock lock(callback_mutex);
        cb = interrupt_callback;
      }
      if (cb) {
        cb(vblank_interrupt_source, 0U);
      }

      const auto now = std::chrono::steady_clock::now();
      next_tick += interval;
      if (next_tick < now) {
        next_tick = now + interval;
      }
    }
  }
};

Metal4GraphicsSystem::Metal4GraphicsSystem(Metal4GraphicsConfig config)
    : impl_(std::make_unique<Impl>()) {
  EnsureEdramModeCacheRegistered();
  RegisterReadbackModeCVar();
  RegisterShaderCacheCVars();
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
  impl_->hdr_edr_enabled = cvar_fx.hdr_edr;
  impl_->target_fps =
      (cvar_fx.target_fps <= 0) ? 0U : static_cast<std::uint32_t>(cvar_fx.target_fps);
  impl_->active_layer_config = impl_->config.display_layer_config;
  impl_->active_layer_config.request_hdr_edr = impl_->hdr_edr_enabled;

  impl_->rt_width = std::clamp(impl_->config.default_width, k_min_rt_dim, k_max_rt_dim);
  impl_->rt_height = std::clamp(impl_->config.default_height, k_min_rt_dim, k_max_rt_dim);
  impl_->display_mode.width = impl_->rt_width;
  impl_->display_mode.height = impl_->rt_height;
}

Metal4GraphicsSystem::~Metal4GraphicsSystem() { Shutdown(); }

bool Metal4GraphicsSystem::Initialize(xello::memory::Memory* memory) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_graphics_initialize");

  EnsureEdramModeCacheRegistered();
  RegisterReadbackModeCVar();
  RegisterShaderCacheCVars();
  RegisterMetalFxCVars();

  if (impl_->initialized.load(std::memory_order_acquire)) {
    Shutdown();
  }

  Metal4ContextConfig ctx_cfg{};
  ctx_cfg.capture_frame = impl_->config.capture_frame;
  ctx_cfg.capture_output_path = impl_->config.capture_output_path;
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
    fx_cfg.enable_hdr_edr = impl_->hdr_edr_enabled;
  }
  if (!impl_->metalfx_presenter.Initialize(&impl_->context, fx_cfg)) {
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "Metal4GraphicsSystem: MetalFxPresenter init failed; continuing without "
                   "MetalFX acceleration");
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
    impl_->rgb32f_buf_align = std::max<NSUInteger>(
        [impl_->context.impl()->device
            minimumTextureBufferAlignmentForPixelFormat:MTLPixelFormatRGB32Float],
        16U);

    if (!impl_->AllocateRenderTargetsLocked(impl_->rt_width, impl_->rt_height)) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "Metal4GraphicsSystem: failed to allocate offscreen render targets");
      Shutdown();
      return false;
    }

    // Pre-warm default disabled depth-stencil state to guarantee zero first-draw allocation.
    (void)impl_->GetOrCreateDepthStencilStateLocked(RbDepthControl{});
  }

  impl_->memory = memory;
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
          return cp->register_file().Read(reg_idx);
        },
        [self](std::uint32_t guest_addr, std::uint32_t value) {
          const std::uint32_t reg_idx = (guest_addr - xello::memory::xenos_gpu_mmio_base) >> 2U;
          CommandProcessor* cp = self->impl_->command_processor.get();
          if (cp == nullptr) {
            return;
          }
          cp->register_file().Write(reg_idx, value);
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
    }

    @autoreleasepool {
      impl_->depth_stencil_cache.clear();
      impl_->last_bound_pso = nil;
      impl_->last_bound_dss = nil;
      impl_->active_render_encoder = nil;
      impl_->rgb_vfetch_desc = nil;
      impl_->color_attachment_map = nil;
      impl_->color_texture = nil;
      for (auto& rb : impl_->readback_buffers) {
        if (rb != nil) {
          impl_->context.impl()->RemoveResidentAllocation(rb);
          rb = nil;
        }
      }
    }
  }

  impl_->display_link.Detach();
  impl_->command_processor.reset();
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
  // Drain any pending ring-buffer commands submitted prior to VdSwap (only when guest RAM is
  // bound).
  if (impl_->command_processor != nullptr && impl_->memory != nullptr) {
    if (impl_->command_processor->IsWorkerRunning()) {
      (void)impl_->command_processor->WaitUntilIdle(5000U);
    } else {
      (void)impl_->command_processor->ProcessRingBufferOnce();
    }
  }

  // If PM4_XE_SWAP did not already flush the pending draws, flush them now.
  std::uint32_t eff_w = width;
  std::uint32_t eff_h = height;
  {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->context.IsFrameActive() || impl_->color_dirty_for_readback ||
        !impl_->swapped_since_last_draw) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/true, /*wait_for_gpu=*/false);
      impl_->frame_cleared_color = false;
      impl_->frame_cleared_depth = false;
      impl_->swapped_since_last_draw = true;
    }
    if (eff_w == 0U) {
      eff_w = impl_->rt_width;
    }
    if (eff_h == 0U) {
      eff_h = impl_->rt_height;
    }
  }

  const std::uint64_t next_count = impl_->swap_count.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  const SwapEventInfo info{
      .frontbuffer_ptr = frontbuffer_ptr,
      .frontbuffer_width = eff_w,
      .frontbuffer_height = eff_h,
      .swap_count = next_count,
      .timestamp_ns = xello::base::QueryHostUptimeNs(),
  };

  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->last_swap_info = info;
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

DisplayMode Metal4GraphicsSystem::GetCurrentDisplayMode() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->display_mode;
}

void Metal4GraphicsSystem::SetDisplayMode(const DisplayMode& mode) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->display_mode = mode;
  }
  if (mode.width > 0U && mode.height > 0U) {
    (void)ResizeRenderTarget(mode.width, mode.height);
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

void Metal4GraphicsSystem::OnShaderLoad(ShaderType type, std::uint32_t /*guest_addr*/,
                                        std::span<const std::uint32_t> ucode_words) {
  if (!impl_->initialized.load(std::memory_order_acquire) || ucode_words.empty()) {
    return;
  }

  impl_->shader_loads.fetch_add(1U, std::memory_order_relaxed);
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
    if (impl_->active_vs_hash != compiled.ucode_hash) {
      impl_->active_vs_hash = compiled.ucode_hash;
      impl_->active_vs_uses_memexport =
          compiled.metadata.uses_memexport || compiled.memexport_info.active;
      impl_->active_vs_memexport_info = compiled.memexport_info;
      impl_->active_vs_writes_point_size = compiled.metadata.writes_point_size;
      impl_->active_vs_texture_mask = BuildTextureSlotMask(compiled.metadata);
      impl_->active_vs_rgb_vfetch_bindings = compiled.rgb_vfetch_bindings;
      impl_->pipeline_dirty = true;
      impl_->state_force_rebind = true;
    }
  } else {
    if (impl_->active_ps_hash != compiled.ucode_hash) {
      impl_->active_ps_hash = compiled.ucode_hash;
      impl_->active_ps_uses_memexport =
          compiled.metadata.uses_memexport || compiled.memexport_info.active;
      impl_->active_ps_memexport_info = compiled.memexport_info;
      impl_->active_ps_texture_mask = BuildTextureSlotMask(compiled.metadata);
      impl_->active_ps_color_mask =
          (compiled.metadata.color_target_mask != 0U) ? compiled.metadata.color_target_mask : 0x1U;
      impl_->pipeline_dirty = true;
      impl_->state_force_rebind = true;
    }
  }
}

void Metal4GraphicsSystem::OnDraw(const DrawCallInfo& info) {
  if (!impl_->initialized.load(std::memory_order_acquire) || info.index_count == 0U ||
      impl_->command_processor == nullptr) {
    return;
  }

  std::scoped_lock lock(impl_->render_mutex);
  // CRIT-04: Guarantee frame slot is active before any texture/mesh/constant transient view
  // allocation so BeginFrame() can never reset transient_view_slot_offset after Draw 1 binds!
  if (!impl_->EnsureFrameActiveLocked()) {
    return;
  }
  RegisterFile& regs = impl_->command_processor->register_file();

  // Route kRectangleList, kQuadList, sized kPointList, and kTrianglePatch/kQuadPatch/kLinePatch
  // through Metal 4.1 Object+Mesh (MTL4MeshRenderPipelineDescriptor) / compute tess+memexport!
  if (impl_->TryDispatchMeshOrTessDrawLocked(info, regs)) {
    return;
  }

  const bool needs_prim_conv = PrimitiveNeedsConversion(info.primitive_type);
  const PrimitiveType target_prim_type =
      needs_prim_conv ? ConvertedPrimitiveType(info.primitive_type) : info.primitive_type;
  bool prim_supported = false;
  const MTLPrimitiveType mtl_prim = MapPrimitiveType(target_prim_type, &prim_supported);
  if (!prim_supported) {
    return;
  }

  if (impl_->active_vs_hash == 0U) {
    return;
  }

  const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
  const bool raster_enabled = (edram_mode != EdramMode::kNop) && (impl_->active_ps_hash != 0U);
  if (raster_enabled && impl_->active_ps_hash == 0U) {
    return;
  }

  // Resolve and GPU-untile any dirty texture cache bindings BEFORE opening/continuing render pass.
  if ((impl_->active_vs_texture_mask | impl_->active_ps_texture_mask) != 0U) {
    impl_->BindTexturesBeforeRenderPassLocked(regs);
  }

  if (!impl_->EnsureRenderEncoderLocked(regs)) {
    return;
  }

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
                      static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets))) != 0U;

  if (impl_->pipeline_dirty || impl_->last_bound_pso == nil || blend_or_rt_dirty ||
      spec_gen != impl_->last_seen_spec_gen ||
      impl_->last_pipeline_key.rov_edram_mode != impl_->active_pass_is_rov) {
    RenderPipelineKey key{};
    key.vs_hash = impl_->active_vs_hash;
    key.ps_hash = raster_enabled ? impl_->active_ps_hash : 0U;
    key.color_target_mask = raster_enabled ? impl_->active_ps_color_mask : 0U;
    key.sample_count = impl_->active_edram_pass.sample_count;
    key.rasterization_enabled = raster_enabled;
    key.rov_edram_mode = raster_enabled && impl_->active_pass_is_rov;

    const RbColorMask cmask = regs.rb_color_mask();
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const RbColorInfo ci = regs.rb_color_info(i);
      const RbBlendControl bc = regs.rb_blend_control(i);
      const std::uint8_t wm = cmask.write_mask(i);
      // Xenos reset default for RB_BLENDCONTROL is blend-disabled (src=One, dst=Zero, op=Add).
      // RegisterFile zeroes registers on reset (raw == 0), which decodes as Zero/Zero unless
      // treated as default disabled blend.
      const bool has_explicit_blend = (bc.raw != 0U);
      key.attachments[i] = ColorAttachmentBlendKey{
          .format = ci.color_format(),
          .edram_blend_mode = MapXenosColorFormatToEdramBlendMode(ci.color_format()),
          .blend_enabled = has_explicit_blend ? bc.IsBlendEnabled() : false,
          .src_rgb = has_explicit_blend ? bc.color_src_blend() : BlendFactor::kOne,
          .dst_rgb = has_explicit_blend ? bc.color_dest_blend() : BlendFactor::kZero,
          .rgb_op = has_explicit_blend ? bc.color_comb_fcn() : BlendOp::kAdd,
          .src_alpha = has_explicit_blend ? bc.alpha_src_blend() : BlendFactor::kOne,
          .dst_alpha = has_explicit_blend ? bc.alpha_dest_blend() : BlendFactor::kZero,
          .alpha_op = has_explicit_blend ? bc.alpha_comb_fcn() : BlendOp::kAdd,
          .write_mask = (wm != 0U) ? wm : static_cast<std::uint8_t>(0xFU),
      };
    }

    const RenderPipelineLookupResult pso_res = impl_->pipeline_cache.GetOrCreateRenderPipeline(key);
    if (!pso_res.ok) {
      return;
    }

    if (pso_res.pipeline_handle != impl_->last_pipeline_handle || impl_->last_bound_pso == nil) {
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

  // Stamp read-only Metal 4.1 RGB* texture buffers for eligible 3-component vfetch streams.
  if (!impl_->active_vs_rgb_vfetch_bindings.empty() &&
      (impl_->state_force_rebind ||
       (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kFetchConstants)) != 0U)) {
    impl_->BindRgbVFetchTextureBuffersLocked(regs);
  }

  // Upload dirty constant banks into the shared ring buffer (zero Obj-C allocations).
  if (!impl_->UploadDirtyConstantsLocked(regs, dirty_flags, info.base_vertex)) {
    // Ring slice exhausted mid-frame: flush and retry in the next frame slot cleanly.
    (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    if (!impl_->EnsureFrameActiveLocked()) {
      return;
    }
    if ((impl_->active_vs_texture_mask | impl_->active_ps_texture_mask) != 0U) {
      impl_->BindTexturesBeforeRenderPassLocked(regs);
    }
    if (!impl_->EnsureRenderEncoderLocked(regs)) {
      return;
    }
    regs.MarkAllDirty();
    const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
    if (!impl_->active_vs_rgb_vfetch_bindings.empty()) {
      impl_->BindRgbVFetchTextureBuffersLocked(regs);
    }
    if (!impl_->UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex)) {
      return;
    }
    id<MTLRenderPipelineState> pso =
        LookupPipelineStateObject(impl_->pipeline_cache, impl_->last_pipeline_handle);
    if (pso == nil) {
      return;
    }
    [impl_->active_render_encoder setRenderPipelineState:pso];
    impl_->last_bound_pso = pso;
    impl_->ApplyDynamicRenderStateLocked(regs, retry_dirty);
  } else if (impl_->state_force_rebind || dirty_flags != 0U || impl_->depth_bounds_dirty) {
    impl_->ApplyDynamicRenderStateLocked(regs, dirty_flags);
  }
  impl_->state_force_rebind = false;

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
      if (info.index_source == IndexSource::kImmediate) {
        raw_span = std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(info.inline_indices.data()),
            std::min(raw_bytes, info.inline_indices.size_bytes()));
      } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
        const std::uint64_t avail =
            xello::memory::physical_ram_size -
            static_cast<std::uint64_t>(info.index_buffer_phys_addr &
                                       xello::memory::physical_address_mask);
        raw_span = std::span<const std::uint8_t>(
            impl_->memory->TranslatePhysical(info.index_buffer_phys_addr),
            static_cast<std::size_t>(std::min<std::uint64_t>(raw_bytes, avail)));
      }
      conv = ConvertPrimitiveIndices(info.primitive_type, info.index_format, info.index_endian,
                                     raw_span, info.index_count, reset_enabled, reset_index,
                                     impl_->converted_indices_scratch, &converted_dst,
                                     &impl_->rect_records_scratch);
    } else {
      conv = ConvertPrimitiveIndices(
          info.primitive_type, info.index_count, impl_->converted_indices_scratch, &converted_dst,
          static_cast<std::uint32_t>(std::max<std::int32_t>(0, info.base_vertex)),
          &impl_->rect_records_scratch);
    }

    if (conv.output_index_count == 0U || impl_->converted_indices_scratch.empty()) {
      return;
    }

    bool conv_supported = false;
    const MTLPrimitiveType conv_mtl_prim = MapPrimitiveType(converted_dst, &conv_supported);
    if (!conv_supported) {
      return;
    }

    const std::size_t out_bytes = impl_->converted_indices_scratch.size() * sizeof(std::uint32_t);
    const ConstantRingSlice idx_slice = impl_->context.AllocateConstants(out_bytes, 16U);
    if (!idx_slice.valid()) {
      return;
    }
    std::memcpy(idx_slice.cpu_ptr, impl_->converted_indices_scratch.data(), out_bytes);

    [impl_->active_render_encoder
        drawIndexedPrimitives:conv_mtl_prim
                   indexCount:static_cast<NSUInteger>(conv.output_index_count)
                    indexType:MTLIndexTypeUInt32
                  indexBuffer:idx_slice.gpu_address
            indexBufferLength:static_cast<NSUInteger>(out_bytes)
                instanceCount:1
                   baseVertex:info.is_indexed() ? info.base_vertex : 0
                 baseInstance:0];
    impl_->converted_primitive_draws.fetch_add(1U, std::memory_order_relaxed);
    impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
  } else if (info.is_indexed()) {
    const bool is_u32 = (info.index_format == IndexFormat::kInt32);
    const MTLIndexType mtl_idx_type = is_u32 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
    const std::size_t elem_bytes = is_u32 ? 4U : 2U;
    const std::size_t total_idx_bytes = static_cast<std::size_t>(info.index_count) * elem_bytes;

    MTLGPUAddress index_gpu_addr = 0U;
    auto index_buf_len = static_cast<NSUInteger>(total_idx_bytes);

    if (info.index_source == IndexSource::kDma && info.index_endian == Endian::kNone &&
        impl_->context.HasGuestRamBuffer() &&
        static_cast<std::uint64_t>(info.index_buffer_phys_addr) + total_idx_bytes <=
            impl_->context.GuestRamSizeBytes()) {
      // Zero-copy direct GPU address inside 512 MiB UMA guestRAMBuffer!
      index_gpu_addr = impl_->context.GuestRamGpuAddress() + info.index_buffer_phys_addr;
      impl_->indexed_draws_zero_copy.fetch_add(1U, std::memory_order_relaxed);
    } else {
      // Endian-swapped DMA indices or inline immediate indices: stage in constant ring (0 allocs).
      const ConstantRingSlice idx_slice = impl_->context.AllocateConstants(total_idx_bytes, 16U);
      if (!idx_slice.valid()) {
        return;
      }
      if (info.index_source == IndexSource::kImmediate) {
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
            const std::uint32_t word_idx = i / 2U;
            const std::uint32_t raw_word =
                (word_idx < info.inline_indices.size()) ? info.inline_indices[word_idx] : 0U;
            const auto raw16 = static_cast<std::uint16_t>((i & 1U) == 0U ? (raw_word & 0xFFFFU)
                                                                         : (raw_word >> 16U));
            dst[i] = GpuEndianSwap16(raw16, info.index_endian);
          }
        }
      } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
        const std::uint8_t* src = impl_->memory->TranslatePhysical(info.index_buffer_phys_addr);
        if (is_u32) {
          auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            std::uint32_t raw = 0U;
            std::memcpy(&raw, src + (static_cast<std::size_t>(i) * 4U), sizeof(raw));
            dst[i] = GpuEndianSwap32(raw, info.index_endian);
          }
        } else {
          auto* dst = static_cast<std::uint16_t*>(idx_slice.cpu_ptr);
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            std::uint16_t raw = 0U;
            std::memcpy(&raw, src + (static_cast<std::size_t>(i) * 2U), sizeof(raw));
            dst[i] = GpuEndianSwap16(raw, info.index_endian);
          }
        }
      }
      index_gpu_addr = idx_slice.gpu_address;
      impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
    }

    [impl_->active_render_encoder drawIndexedPrimitives:mtl_prim
                                             indexCount:info.index_count
                                              indexType:mtl_idx_type
                                            indexBuffer:index_gpu_addr
                                      indexBufferLength:index_buf_len
                                          instanceCount:1
                                             baseVertex:info.base_vertex
                                           baseInstance:0];
  } else {
    [impl_->active_render_encoder
        drawPrimitives:mtl_prim
           vertexStart:static_cast<NSUInteger>(std::max<std::int32_t>(0, info.base_vertex))
           vertexCount:info.index_count];
    impl_->non_indexed_draws.fetch_add(1U, std::memory_order_relaxed);
  }

  if (impl_->active_pass_is_rov) {
    impl_->barrier_tracker.RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                       /*resource_aliased=*/true);
  } else {
    impl_->barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
  }
  const bool memexport_active = impl_->active_vs_uses_memexport || impl_->active_ps_uses_memexport;
  if (memexport_active) {
    const GpuStage prod_stages =
        (impl_->active_vs_uses_memexport ? GpuStage::kVertex : GpuStage::kNone) |
        (impl_->active_ps_uses_memexport ? GpuStage::kFragment : GpuStage::kNone);
    impl_->barrier_tracker.RecordWrite(ResourceDomain::kGuestRam, prod_stages,
                                       /*resource_aliased=*/true);
    // CRIT-03: Emit an intra-encoder barrier so subsequent draws inside the SAME render pass see
    // MEMEXPORT writes to guestRAMBuffer, plus a queue-level producer barrier for subsequent
    // render/compute/blit encoders.
    [impl_->active_render_encoder
        barrierAfterEncoderStages:ToMtlStages(prod_stages)
              beforeEncoderStages:(MTLStageVertex | MTLStageFragment | MTLStageObject |
                                   MTLStageMesh)
                visibilityOptions:(MTL4VisibilityOptionDevice |
                                   MTL4VisibilityOptionResourceAlias)];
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
    impl_->MarkMemExportDirtyPagesLocked();
    impl_->frame_has_memexport = true;
    impl_->memexport_draws.fetch_add(1U, std::memory_order_relaxed);
  }
  impl_->frame_has_draws = true;
  impl_->color_dirty_for_readback = !impl_->active_pass_is_rov;
  impl_->swapped_since_last_draw = false;
  impl_->draws_executed.fetch_add(1U, std::memory_order_relaxed);
}

void Metal4GraphicsSystem::OnResolve(const ResolveInfo& info) {
  impl_->resolves_executed.fetch_add(1U, std::memory_order_relaxed);
  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->edram_manager.IsInitialized()) {
    return;
  }

  const bool has_copy = (info.copy_control.copy_command() != CopyCommand::kNull);
  const bool was_rov = impl_->active_pass_is_rov;
  const ReadbackMode eff_mode = impl_->EffectiveReadbackMode();

  auto notify_clear_surface = [&](const EdramSurfaceDesc& surf) noexcept {
    impl_->edram_manager.ClearSurface(surf);
    if (impl_->edram_manager.rov_engine() != &impl_->edram_rov_engine) {
      impl_->edram_rov_engine.tier_policy().NotifyResolveClear(surf);
    }
  };

  // P0-6 mode `none`: skip CPU-visible guest RAM resolve copy while honoring requested eDRAM
  // clears.
  if (has_copy && eff_mode == ReadbackMode::kNone) {
    impl_->readback_skipped_resolves.fetch_add(1U, std::memory_order_relaxed);

    const bool do_color_clear = info.copy_control.color_clear_enable();
    const bool do_depth_clear = info.copy_control.depth_clear_enable();
    if (was_rov && impl_->edram_rov_engine.IsInitialized()) {
      impl_->EndRenderEncoderLocked();
      if ((do_color_clear || do_depth_clear) && impl_->EnsureFrameActiveLocked()) {
        EdramRovClearRequest clr{};
        clr.rect_x = 0U;
        clr.rect_y = 0U;
        clr.rect_width = impl_->rt_width;
        clr.rect_height = impl_->rt_height;
        clr.msaa_samples = info.surface_info.msaa_samples();
        if (do_color_clear) {
          clr.clear_color = true;
          clr.color_edram_base = info.source_color_info.color_base();
          clr.color_format = info.source_color_info.color_format();
          clr.clear_color_value = UnpackClearColorArray(info.clear_color);
        }
        if (do_depth_clear) {
          clr.clear_depth = true;
          clr.clear_stencil = true;
          clr.depth_edram_base = info.source_depth_info.depth_base();
          clr.depth_format = info.source_depth_info.depth_format();
          clr.clear_depth_value =
              (clr.depth_format == DepthRenderTargetFormat::kD24FS8)
                  ? Float20e4To32(info.depth_clear_value.depth_clear())
                  : (static_cast<float>(info.depth_clear_value.depth_clear()) / 16777215.0F);
          clr.clear_stencil_value = info.depth_clear_value.stencil_clear();
        }
        (void)impl_->edram_rov_engine.EncodeRovClear(clr);
      }
    } else if (do_color_clear || do_depth_clear) {
      impl_->EndRenderEncoderLocked();
    }

    if (do_color_clear) {
      EdramSurfaceDesc surf{};
      surf.active = true;
      surf.is_depth = false;
      surf.edram_base = info.source_color_info.color_base();
      surf.pitch_pixels = impl_->rt_width;
      surf.height_pixels = impl_->rt_height;
      surf.msaa_samples = info.surface_info.msaa_samples();
      surf.color_format = info.source_color_info.color_format();
      notify_clear_surface(surf);
      impl_->frame_cleared_color = false;
    }
    if (do_depth_clear) {
      EdramSurfaceDesc surf{};
      surf.active = true;
      surf.is_depth = true;
      surf.edram_base = info.source_depth_info.depth_base();
      surf.pitch_pixels = impl_->rt_width;
      surf.height_pixels = impl_->rt_height;
      surf.msaa_samples = info.surface_info.msaa_samples();
      surf.depth_format = info.source_depth_info.depth_format();
      notify_clear_surface(surf);
      impl_->frame_cleared_depth = false;
    }
    return;
  }

  // P0-6 modes `fast` (zero CPU stall; async MTLSharedEvent on frame commit) and `full` (commit
  // and await MTLSharedEvent immediately so guest CPU reads coherent bytes with microsecond
  // latency).
  auto finalize_readback_sync = [&](bool dispatched_resolve) {
    if (!has_copy || !dispatched_resolve) {
      return;
    }
    if (eff_mode == ReadbackMode::kFull) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      if (info.copy_control.color_clear_enable()) {
        impl_->frame_cleared_color = false;
      }
      if (info.copy_control.depth_clear_enable()) {
        impl_->frame_cleared_depth = false;
      }
      impl_->readback_full_resolves.fetch_add(1U, std::memory_order_relaxed);
    } else {
      impl_->readback_fast_resolves.fetch_add(1U, std::memory_order_relaxed);
    }
  };

  if (was_rov && impl_->edram_rov_engine.IsInitialized()) {
    impl_->EndRenderEncoderLocked();
    bool dispatched = false;
    if (impl_->context.HasGuestRamBuffer() && has_copy && impl_->EnsureFrameActiveLocked()) {
      if (info.is_depth_source()) {
        const EdramDepthTransferRequest dreq =
            EdramManager::BuildDepthResolveRequest(info, impl_->rt_width, impl_->rt_height);
        EdramRovDepthTransferRequest rreq{};
        rreq.edram_base = dreq.edram_base;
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
        dispatched = impl_->edram_rov_engine.EncodeRovResolveDepthToGuest(rreq);
        if (dreq.clear_after_resolve) {
          EdramSurfaceDesc surf{};
          surf.active = true;
          surf.is_depth = true;
          surf.edram_base = dreq.edram_base;
          surf.pitch_pixels = impl_->rt_width;
          surf.height_pixels = impl_->rt_height;
          surf.msaa_samples = dreq.msaa_samples;
          surf.depth_format = dreq.depth_format;
          notify_clear_surface(surf);
          impl_->frame_cleared_depth = false;
        }
      } else {
        const EdramColorResolveRequest creq =
            EdramManager::BuildColorResolveRequest(info, impl_->rt_width, impl_->rt_height);
        EdramRovColorResolveRequest rreq{};
        rreq.edram_base = info.source_color_info.color_base();
        rreq.src_rt_format = creq.src_rt_format;
        rreq.msaa_samples = info.surface_info.msaa_samples();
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
        rreq.clear_edram_after_resolve = creq.clear_edram_after_resolve;
        rreq.clear_write_mask = creq.clear_write_mask;
        rreq.clear_color = creq.clear_color;
        dispatched = impl_->edram_rov_engine.EncodeRovResolveColorToGuest(rreq);
        if (creq.clear_edram_after_resolve) {
          EdramSurfaceDesc surf{};
          surf.active = true;
          surf.is_depth = false;
          surf.edram_base = rreq.edram_base;
          surf.pitch_pixels = impl_->rt_width;
          surf.height_pixels = impl_->rt_height;
          surf.msaa_samples = rreq.msaa_samples;
          surf.color_format = rreq.src_rt_format;
          notify_clear_surface(surf);
          impl_->frame_cleared_color = false;
        }
      }
    }
    finalize_readback_sync(dispatched);
    return;
  }

  if (info.is_depth_source()) {
    // Compute depth resolve (Depth32Float_Stencil8 -> D24FS8 20e4 / D24S8 in guestRAMBuffer).
    impl_->EndRenderEncoderLocked();
    bool dispatched = false;
    if (impl_->context.HasGuestRamBuffer() && has_copy && impl_->EnsureFrameActiveLocked()) {
      const EdramDepthTransferRequest dreq =
          EdramManager::BuildDepthResolveRequest(info, impl_->rt_width, impl_->rt_height);
      dispatched = impl_->edram_manager.ResolveDepthToGuestRam(dreq, &impl_->barrier_tracker);
      if (dreq.clear_after_resolve) {
        EdramSurfaceDesc surf{};
        surf.active = true;
        surf.is_depth = true;
        surf.edram_base = dreq.edram_base;
        surf.pitch_pixels = impl_->rt_width;
        surf.height_pixels = impl_->rt_height;
        surf.msaa_samples = dreq.msaa_samples;
        surf.depth_format = dreq.depth_format;
        notify_clear_surface(surf);
        impl_->frame_cleared_depth = false;
      }
    }
    if (info.copy_control.color_clear_enable()) {
      EdramSurfaceDesc surf{};
      surf.active = true;
      surf.is_depth = false;
      surf.edram_base = info.source_color_info.color_base();
      surf.pitch_pixels = impl_->rt_width;
      surf.height_pixels = impl_->rt_height;
      surf.msaa_samples = info.surface_info.msaa_samples();
      surf.color_format = info.source_color_info.color_format();
      notify_clear_surface(surf);
      impl_->frame_cleared_color = false;
    }
    finalize_readback_sync(dispatched);
    return;
  }

  // CRIT-06: On-chip Tile Shader color resolve straight from Apple Silicon Tile Memory into
  // guestRAMBuffer. If active_render_encoder was previously closed (e.g., by a preceding depth
  // resolve or mid-frame texture upload), reopen a persistent MTLLoadActionLoad Tier-A render pass
  // instead of silently dropping the color resolve!
  bool resolved_in_tile = false;
  if (impl_->context.HasGuestRamBuffer() && has_copy) {
    const bool reopened_for_resolve = (impl_->active_render_encoder == nil);
    if (reopened_for_resolve) {
      (void)impl_->ReopenTierARenderEncoderForResolveLocked(info);
    }
    if (impl_->active_render_encoder != nil) {
      const EdramColorResolveRequest creq =
          EdramManager::BuildColorResolveRequest(info, impl_->rt_width, impl_->rt_height);
      if (DispatchEdramTileColorResolve(impl_->edram_manager, impl_->active_render_encoder, creq,
                                        &impl_->barrier_tracker)) {
        resolved_in_tile = true;
        // Tile shader replaced the bound render pipeline on the active encoder.
        impl_->last_bound_pso = nil;
        impl_->argument_tables_dirty = true;
      }
      if (reopened_for_resolve) {
        impl_->EndRenderEncoderLocked();
      }
    }
  }

  if (info.copy_control.color_clear_enable()) {
    EdramSurfaceDesc surf{};
    surf.active = true;
    surf.is_depth = false;
    surf.edram_base = info.source_color_info.color_base();
    surf.pitch_pixels = impl_->rt_width;
    surf.height_pixels = impl_->rt_height;
    surf.msaa_samples = info.surface_info.msaa_samples();
    surf.color_format = info.source_color_info.color_format();
    notify_clear_surface(surf);
    if (!resolved_in_tile) {
      impl_->EndRenderEncoderLocked();
      impl_->frame_cleared_color = false;
    }
  }
  if (info.copy_control.depth_clear_enable()) {
    EdramSurfaceDesc surf{};
    surf.active = true;
    surf.is_depth = true;
    surf.edram_base = info.source_depth_info.depth_base();
    surf.pitch_pixels = impl_->rt_width;
    surf.height_pixels = impl_->rt_height;
    surf.msaa_samples = info.surface_info.msaa_samples();
    surf.depth_format = info.source_depth_info.depth_format();
    notify_clear_surface(surf);
    impl_->frame_cleared_depth = false;
  }
  finalize_readback_sync(resolved_in_tile);
}

void Metal4GraphicsSystem::OnMemoryWrite(std::uint32_t /*physical_addr*/, std::uint64_t /*value*/,
                                         bool /*is_64bit*/, Endian /*endian*/) {
  impl_->memory_writes.fetch_add(1U, std::memory_order_relaxed);
  std::scoped_lock lock(impl_->render_mutex);
  // Ensure GPU draws encoded before a PM4_MEM_WRITE / PM4_EVENT_WRITE_EXT fence retire on the GPU
  // before CommandProcessor commits the fence dword into guest physical RAM.
  if (impl_->frame_has_draws || impl_->context.IsFrameActive()) {
    (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
  }
}

void Metal4GraphicsSystem::OnEventWrite(std::uint32_t /*event_type*/) {
  impl_->event_writes.fetch_add(1U, std::memory_order_relaxed);
  std::scoped_lock lock(impl_->render_mutex);
  if (impl_->context.IsInitialized() && !impl_->context.IsFrameActive()) {
    (void)impl_->context.SignalFence();
  }
}

void Metal4GraphicsSystem::OnSwap(std::uint32_t /*frontbuffer_ptr*/, std::uint32_t /*width*/,
                                  std::uint32_t /*height*/) {
  std::scoped_lock lock(impl_->render_mutex);
  (void)impl_->FlushFrameLocked(/*perform_readback=*/true, /*wait_for_gpu=*/false);
  impl_->frame_cleared_color = false;
  impl_->frame_cleared_depth = false;
  impl_->swapped_since_last_draw = true;
  impl_->swaps_committed.fetch_add(1U, std::memory_order_relaxed);
}

void Metal4GraphicsSystem::OnFlushPendingWork() {
  std::scoped_lock lock(impl_->render_mutex);
  (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
}

bool Metal4GraphicsSystem::WaitForFence(std::uint64_t fence_value, std::uint64_t timeout_ns) {
  const std::uint64_t timeout_ms =
      (timeout_ns == 0U) ? 5000U : std::max<std::uint64_t>(1U, timeout_ns / 1000000ULL);
  return impl_->context.WaitForFence(fence_value, timeout_ms);
}

void Metal4GraphicsSystem::OnInterrupt(std::uint32_t cpu_mask) {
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

Metal4DisplayLink* Metal4GraphicsSystem::display_link() noexcept { return &impl_->display_link; }

const Metal4DisplayLink* Metal4GraphicsSystem::display_link() const noexcept {
  return &impl_->display_link;
}

bool Metal4GraphicsSystem::OpenTitleShaderArchive(std::uint32_t title_id,
                                                  const std::filesystem::path& cache_dir) {
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->pipeline_cache.IsInitialized()) {
    return false;
  }
  return impl_->pipeline_cache.OpenTitleArchive(title_id, cache_dir);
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
    link_cfg.frame_rate_range = FrameRateRangeConfig::ClampedForTargetFps(impl_->target_fps);
    layer_cfg = impl_->active_layer_config;
    layer_cfg.request_hdr_edr = impl_->hdr_edr_enabled;
    layer_cfg.display_max_edr_headroom = QuerySystemMaxEdrHeadroom();
    impl_->active_layer_config = layer_cfg;
  }
  Metal4Context* ctx = impl_->context.IsInitialized() ? &impl_->context : nullptr;
  return impl_->display_link.AttachToMetalLayer(ca_metal_layer, ctx, link_cfg, layer_cfg);
}

void Metal4GraphicsSystem::DetachPresentationLayer() { impl_->display_link.Detach(); }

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
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.enable_frame_interpolation = enabled;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
}

bool Metal4GraphicsSystem::IsFrameInterpolationEnabled() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->frame_interpolation_enabled;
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
  PopulateSystemConstants(regs, /*base_vertex=*/0, impl_->rt_width, impl_->rt_height,
                          &impl_->cached_sys_layout);
  const ConstantRingSlice sys_slice =
      impl_->context.AllocateConstants(sizeof(ucode::XelloSystemConstantsLayout), 256U);
  const auto vs_raw = regs.VsConstantsRaw();
  const ConstantRingSlice vs_slice = impl_->context.AllocateConstants(vs_raw.size_bytes(), 256U);
  PackFetchConstants(regs, &impl_->cached_fetch_layout);
  impl_->PopulateMemExportStreamsLocked(regs, &impl_->cached_fetch_layout);
  const ConstantRingSlice fetch_slice =
      impl_->context.AllocateConstants(sizeof(ucode::XelloFetchConstantsLayout), 256U);
  if (!sys_slice.valid() || !vs_slice.valid() || !fetch_slice.valid()) {
    return false;
  }
  std::memcpy(sys_slice.cpu_ptr, &impl_->cached_sys_layout, sizeof(impl_->cached_sys_layout));
  std::memcpy(vs_slice.cpu_ptr, vs_raw.data(), vs_raw.size_bytes());
  std::memcpy(fetch_slice.cpu_ptr, &impl_->cached_fetch_layout, sizeof(impl_->cached_fetch_layout));

  id<MTL4CommandBuffer> cmd_buf = impl_->context.impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  comp_enc.label = @"Xello-ComputeMemExport";

  impl_->barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
  const BarrierRecord read_bar = impl_->barrier_tracker.PlanReadBarrier(
      ResourceDomain::kGuestRam, GpuStage::kDispatch, /*aliased_read=*/true);
  EmitBarrierOnEncoder(comp_enc, read_bar);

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
  if (impl_->context.IsFrameActive() || impl_->frame_has_draws || impl_->frame_has_memexport) {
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
  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->context.IsInitialized()) {
    return false;
  }
  if (width == impl_->rt_width && height == impl_->rt_height) {
    return true;
  }
  (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
  impl_->frame_cleared_color = false;
  impl_->frame_cleared_depth = false;
  impl_->color_dirty_for_readback = false;
  return impl_->AllocateRenderTargetsLocked(width, height);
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
  out_rgba->resize(row_bytes * static_cast<std::size_t>(h));

  const auto* src = static_cast<const std::uint8_t*>([rb contents]);
  for (std::uint32_t y = 0U; y < h; ++y) {
    std::memcpy(out_rgba->data() + (static_cast<std::size_t>(y) * row_bytes),
                src + (static_cast<std::size_t>(y) * impl_->readback_bytes_per_row), row_bytes);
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
    if (impl_->context.IsFrameActive()) {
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
    stats.shader_loads = impl_->shader_loads.load(std::memory_order_relaxed);
    stats.tier_a_passes = impl_->tier_a_passes.load(std::memory_order_relaxed);
    stats.tier_b_passes = impl_->tier_b_passes.load(std::memory_order_relaxed);
    stats.tier_escalations = impl_->tier_escalations.load(std::memory_order_relaxed);
    stats.tier_deescalations = impl_->tier_deescalations.load(std::memory_order_relaxed);
    stats.mesh_shader_draws = impl_->mesh_shader_draws.load(std::memory_order_relaxed);
    stats.tess_draws = impl_->tess_draws.load(std::memory_order_relaxed);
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
    stats.hdr_edr_enabled = impl_->hdr_edr_enabled;
    stats.target_fps = impl_->target_fps;
  }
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
