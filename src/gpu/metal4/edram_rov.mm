// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/edram_rov.h"

#include "edram/edram_rov_types.h"
#include "metal4_internal.h"
#include "xello/base/bit_ops.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/texture_cache.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <system_error>
#include <unordered_map>

namespace xello::gpu::metal4 {

static_assert(EdramRovImageblockSpecKey::k_attachment_inactive ==
                  shaders::k_edram_rov_fc_attachment_inactive,
              "EdramRovImageblockSpecKey inactive sentinel mismatch");
static_assert(EdramRovImageblockSpecKey::k_feat_depth_bounds ==
                  shaders::k_edram_rov_spec_feat_depth_bounds,
              "EdramRovImageblockSpecKey depth_bounds bit mismatch");
static_assert(EdramRovImageblockSpecKey::k_feat_round_20e4_ne ==
                  shaders::k_edram_rov_spec_feat_round_20e4_ne,
              "EdramRovImageblockSpecKey round_20e4_ne bit mismatch");
static_assert(EdramRovImageblockSpecKey::k_feat_scissor == shaders::k_edram_rov_spec_feat_scissor,
              "EdramRovImageblockSpecKey scissor bit mismatch");
static_assert(EdramRovImageblockSpecKey::k_feat_window_offset ==
                  shaders::k_edram_rov_spec_feat_window_offset,
              "EdramRovImageblockSpecKey window_offset bit mismatch");
static_assert(EdramRovImageblockSpecKey::k_feat_rt0_exp_bias ==
                  shaders::k_edram_rov_spec_feat_rt0_exp_bias,
              "EdramRovImageblockSpecKey rt0_exp_bias bit mismatch");
static_assert(EdramRovImageblockSpecKey::k_feat_use_dither_a2c ==
                  shaders::k_edram_rov_spec_feat_use_dither_a2c,
              "EdramRovImageblockSpecKey use_dither_a2c bit mismatch");
static_assert(shaders::k_edram_rov_fc_count == 8U,
              "Expected 8 Imageblock ROV specialization function constants");

namespace {

constexpr std::uint32_t k_min_rov_dim = 1U;
constexpr std::uint32_t k_max_rov_dim = 4096U;
constexpr std::string_view k_edram_mode_cvar_name = "gpu.edram_mode";
constexpr std::string_view k_rov_shader_rel_path = "edram/edram_rov_om.metal";

[[nodiscard]] constexpr std::size_t MsaaSlotIndex(MsaaSamples msaa) noexcept {
  switch (msaa) {
    case MsaaSamples::k1X:
      return 0U;
    case MsaaSamples::k2X:
      return 1U;
    case MsaaSamples::k4X:
      return 2U;
  }
  return 0U;
}

[[nodiscard]] constexpr std::uint8_t MsaaSampleCountU8(MsaaSamples msaa) noexcept {
  switch (msaa) {
    case MsaaSamples::k1X:
      return 1U;
    case MsaaSamples::k2X:
      return 2U;
    case MsaaSamples::k4X:
      return 4U;
  }
  return 1U;
}

[[nodiscard]] MTLCullMode ToMtlCullMode(CullMode mode) noexcept {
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

[[nodiscard]] std::uint32_t ColorFormatBytesPerPixel(ColorFormat fmt) noexcept {
  switch (fmt) {
    case ColorFormat::k_8:
    case ColorFormat::k_8_A:
    case ColorFormat::k_8_B:
      return 1U;
    case ColorFormat::k_1_5_5_5:
    case ColorFormat::k_5_6_5:
    case ColorFormat::k_6_5_5:
    case ColorFormat::k_8_8:
    case ColorFormat::k_4_4_4_4:
    case ColorFormat::k_16:
    case ColorFormat::k_16_EXPAND:
    case ColorFormat::k_16_FLOAT:
      return 2U;
    case ColorFormat::k_16_16_16_16:
    case ColorFormat::k_16_16_16_16_EXPAND:
    case ColorFormat::k_16_16_16_16_FLOAT:
    case ColorFormat::k_32_32_FLOAT:
      return 8U;
    case ColorFormat::k_32_32_32_32_FLOAT:
      return 16U;
    default:
      return 4U;
  }
}

[[nodiscard]] std::uint32_t EffectivePitchTiles(std::uint32_t explicit_pitch_tiles,
                                                std::uint32_t extent_pixels, MsaaSamples msaa,
                                                bool is_64bpp) noexcept {
  if (explicit_pitch_tiles != 0U) {
    return explicit_pitch_tiles;
  }
  return std::max<std::uint32_t>(1U, EdramSurfacePitchTiles(extent_pixels, msaa, is_64bpp));
}

template <typename Callback>
void ForEachSurfaceTile(const EdramSurfaceDesc& surface, Callback&& callback) noexcept {
  if (!surface.active) {
    return;
  }
  const std::uint32_t total = surface.TileCount();
  if (total == 0U) {
    return;
  }
  const std::uint32_t clamped = std::min(total, edram_tile_count);
  for (std::uint32_t i = 0U; i < clamped; ++i) {
    callback((surface.edram_base + i) & (edram_tile_count - 1U));
  }
}

[[nodiscard]] bool HasSamePassColorDepthOverlap(const EdramPassDesc& pass) noexcept {
  if (!pass.depth_target.active || pass.depth_target.TileCount() == 0U) {
    return false;
  }
  std::array<std::uint64_t, edram_tile_count / 64U> depth_bits{};
  ForEachSurfaceTile(pass.depth_target, [&](std::uint32_t idx) noexcept {
    depth_bits[idx >> 6U] |= (1ULL << (idx & 63U));
  });
  bool overlap = false;
  for (const auto& ct : pass.color_targets) {
    ForEachSurfaceTile(ct, [&](std::uint32_t idx) noexcept {
      if ((depth_bits[idx >> 6U] & (1ULL << (idx & 63U))) != 0ULL) {
        overlap = true;
      }
    });
    if (overlap) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] std::filesystem::path LocateRovShaderPath() {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path rel(k_rov_shader_rel_path);

  fs::path direct = fs::path("shaders") / rel;
  if (fs::is_regular_file(direct, ec)) {
    return direct;
  }

#if defined(XELLO_SHADERS_DIR)
  fs::path build_dir = fs::path(XELLO_SHADERS_DIR) / rel;
  if (fs::is_regular_file(build_dir, ec)) {
    return build_dir;
  }
#endif

  fs::path cursor = fs::current_path(ec);
  for (int depth = 0; !ec && depth < 6 && !cursor.empty(); ++depth) {
    const fs::path candidate = cursor / "shaders" / rel;
    if (fs::is_regular_file(candidate, ec)) {
      return candidate;
    }
    const fs::path parent = cursor.parent_path();
    if (parent == cursor) {
      break;
    }
    cursor = parent;
  }
  return {};
}

[[nodiscard]] shaders::EdramRovDrawParams BuildDrawParams(const EdramRovDrawRequest& req) noexcept {
  const std::uint32_t w = std::clamp(req.surface_width, k_min_rov_dim, k_max_rov_dim);
  const std::uint32_t h = std::clamp(req.surface_height, k_min_rov_dim, k_max_rov_dim);

  shaders::EdramRovDrawParams params{};
  params.msaa_samples = static_cast<std::uint32_t>(req.msaa_samples);
  params.surface_width = w;
  params.surface_height = h;
  params.color_control = req.color_control.raw;
  params.alpha_ref = req.alpha_ref;
  params.alpha_to_mask_offsets = req.alpha_to_mask_offsets;
  params.blend_constant = req.blend_constant;
  params.window_offset_x = req.window_offset_x;
  params.window_offset_y = req.window_offset_y;
  params.scissor_left = req.scissor_left;
  params.scissor_top = req.scissor_top;
  params.scissor_right = req.scissor_right;
  params.scissor_bottom = req.scissor_bottom;

  std::uint32_t draw_flags = 0U;
  if (req.depth.active) {
    draw_flags |= shaders::k_edram_rov_draw_flag_depth_active;
  }
  if (req.scissor_enable) {
    draw_flags |= shaders::k_edram_rov_draw_flag_scissor_enable;
  }
  if (req.fullscreen_triangle) {
    draw_flags |= shaders::k_edram_rov_draw_flag_fullscreen_tri;
  }
  if (req.use_dither_a2c) {
    draw_flags |= shaders::k_edram_rov_draw_flag_use_dither_a2c;
  }
  if (req.skip_tile_load) {
    draw_flags |= shaders::k_edram_rov_draw_flag_skip_tile_load;
  }
  params.draw_flags = draw_flags;

  std::uint32_t rt_mask = 0U;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    const EdramRovRenderTargetState& src = req.rt[i];
    if (!src.active) {
      continue;
    }
    rt_mask |= (1U << i);
    const bool is_64bpp = IsColorRenderTargetFormat64Bpp(src.color_format);
    shaders::EdramRovRenderTargetParams& dst = params.rt[i];
    dst.edram_base = src.edram_base & (edram_tile_count - 1U);
    dst.pitch_tiles =
        EffectivePitchTiles(src.pitch_tiles, w + src.subtile_offset_x, req.msaa_samples, is_64bpp);
    dst.color_format = static_cast<std::uint32_t>(src.color_format);
    dst.write_mask = src.write_mask & 0xFU;
    dst.blend_control =
        PackRovBlendControl(src.blend_enabled, src.dual_source_enable, src.src_rgb, src.rgb_op,
                            src.dst_rgb, src.src_alpha, src.alpha_op, src.dst_alpha);
    dst.exp_bias = src.exp_bias;
    dst.subtile_offset_x = src.subtile_offset_x;
    dst.subtile_offset_y = src.subtile_offset_y;
  }
  params.rt_active_mask = rt_mask;

  if (req.depth.active) {
    params.depth.edram_base = req.depth.edram_base & (edram_tile_count - 1U);
    params.depth.pitch_tiles = EffectivePitchTiles(
        req.depth.pitch_tiles, w + req.depth.subtile_offset_x, req.msaa_samples, false);
    params.depth.depth_format = static_cast<std::uint32_t>(req.depth.depth_format);
    params.depth.depth_control = req.depth.depth_control.raw;
    params.depth.stencil_ref_mask = req.depth.stencil_ref_mask.raw;
    params.depth.stencil_ref_mask_bf = req.depth.stencil_ref_mask_bf.raw;
    params.depth.subtile_offset_x = req.depth.subtile_offset_x;
    params.depth.subtile_offset_y = req.depth.subtile_offset_y;
    params.depth.depth_bounds_min = req.depth.depth_bounds_min;
    params.depth.depth_bounds_max = req.depth.depth_bounds_max;
    std::uint32_t dflags = 0U;
    if (req.depth.depth_bounds_enable) {
      dflags |= shaders::k_edram_rov_depth_flag_bounds_enable;
    }
    if (req.depth.round_20e4_nearest_even) {
      dflags |= shaders::k_edram_rov_depth_flag_round_nearest_even;
    }
    if (req.depth.ps_export_z) {
      dflags |= shaders::k_edram_rov_depth_flag_ps_export_z;
    }
    const EdramRovNormalizedPolyOffset po = NormalizeRovPolyOffset(req.depth);
    dflags |= po.depth_flags;
    params.depth.flags = dflags;
    params.depth.poly_offset_back_packed = po.back_packed_half2;
    params.poly_offset_scale = po.scale;
    params.poly_offset_offset = po.offset;
  }

  return params;
}

struct ImageblockSpecKeyHash {
  [[nodiscard]] std::size_t operator()(const EdramRovImageblockSpecKey& key) const noexcept {
    std::uint64_t h = 0xCBF29CE484222325ULL;
    const auto mix = [&](std::uint32_t v) noexcept {
      h ^= static_cast<std::uint64_t>(v);
      h *= 0x100000001B3ULL;
    };
    mix(key.sample_count);
    for (const std::uint32_t v : key.FunctionConstantValues()) {
      mix(v);
    }
    return static_cast<std::size_t>(h);
  }
};

}  // namespace

EdramRovNormalizedPolyOffset NormalizeRovPolyOffset(const EdramRovDepthState& depth) noexcept {
  // Xenos R500 PA_SU measures depth slope on its 1/16-pixel subpixel grid; divide by 16 so
  // shaders/edram/edram_rov_om.metal `max(abs(dfdx(z)), abs(dfdy(z))) * scale + offset` matches
  // Tier-A ComputeTierADepthBias and authentic Xenos hardware (fixes 16x ROV slope over-bias).
  constexpr float k_xenos_poly_offset_slope_scale = 1.0F / 16.0F;

  EdramRovNormalizedPolyOffset out{};
  if (!depth.poly_offset_front_enable && !depth.poly_offset_back_enable) {
    return out;
  }

  if (depth.poly_offset_front_enable) {
    out.depth_flags |= shaders::k_edram_rov_depth_flag_poly_offset_front_enable;
  }
  if (depth.poly_offset_back_enable) {
    out.depth_flags |= shaders::k_edram_rov_depth_flag_poly_offset_back_enable;
  }

  const float front_scale = std::isfinite(depth.poly_offset_front_scale)
                                ? (depth.poly_offset_front_scale * k_xenos_poly_offset_slope_scale)
                                : 0.0F;
  const float front_offset =
      std::isfinite(depth.poly_offset_front_offset) ? depth.poly_offset_front_offset : 0.0F;
  const float back_scale = std::isfinite(depth.poly_offset_back_scale)
                               ? (depth.poly_offset_back_scale * k_xenos_poly_offset_slope_scale)
                               : 0.0F;
  const float back_offset =
      std::isfinite(depth.poly_offset_back_offset) ? depth.poly_offset_back_offset : 0.0F;

  if (depth.poly_offset_front_enable && depth.poly_offset_back_enable &&
      depth.poly_offset_separate_back) {
    out.depth_flags |= shaders::k_edram_rov_depth_flag_poly_offset_separate_back;
    out.scale = front_scale;
    out.offset = front_offset;
    const auto lo_h = std::bit_cast<std::uint16_t>(static_cast<_Float16>(back_scale));
    const auto hi_h = std::bit_cast<std::uint16_t>(static_cast<_Float16>(back_offset));
    out.back_packed_half2 =
        static_cast<std::uint32_t>(lo_h) | (static_cast<std::uint32_t>(hi_h) << 16U);
  } else if (!depth.poly_offset_front_enable && depth.poly_offset_back_enable) {
    out.scale = back_scale;
    out.offset = back_offset;
  } else {
    out.scale = front_scale;
    out.offset = front_offset;
  }
  return out;
}

EdramRovImageblockSpecKey BuildImageblockSpecKey(const EdramRovDrawRequest& request) noexcept {
  EdramRovImageblockSpecKey key{};
  key.sample_count = MsaaSampleCountU8(request.msaa_samples);

  if (request.rt[0].active) {
    key.rt0_format = static_cast<std::uint32_t>(request.rt[0].color_format);
    key.rt0_write_mask = request.rt[0].write_mask & 0xFU;
    if (request.rt[0].blend_enabled) {
      key.rt0_blend_control =
          PackRovBlendControl(true, request.rt[0].dual_source_enable, request.rt[0].src_rgb,
                              request.rt[0].rgb_op, request.rt[0].dst_rgb, request.rt[0].src_alpha,
                              request.rt[0].alpha_op, request.rt[0].dst_alpha);
    } else {
      key.rt0_blend_control = 0U;
    }
  } else {
    key.rt0_format = EdramRovImageblockSpecKey::k_attachment_inactive;
    key.rt0_blend_control = 0U;
    key.rt0_write_mask = 0U;
  }

  key.rt1_format = request.rt[1].active ? static_cast<std::uint32_t>(request.rt[1].color_format)
                                        : EdramRovImageblockSpecKey::k_attachment_inactive;

  std::uint32_t canonical_dc = 0U;
  if (request.depth.active) {
    key.depth_format = static_cast<std::uint32_t>(request.depth.depth_format);
    const std::uint32_t raw_dc = request.depth.depth_control.raw;
    if ((raw_dc & 1U) != 0U) {
      // Stencil enabled: keep stencil_enable + backface_enable + front/back stencil ops/funcs.
      canonical_dc |= 1U | (raw_dc & 0xFFFFFF80U);
    }
    if ((raw_dc & 2U) != 0U) {
      // Z enabled: keep z_enable, z_write_enable, and z_func.
      canonical_dc |= (raw_dc & 0x76U);
    }
    key.depth_control = canonical_dc;
  } else {
    key.depth_format = EdramRovImageblockSpecKey::k_attachment_inactive;
    key.depth_control = 0U;
  }

  // Canonicalize RB_COLORCONTROL to only the bits read by the specialized fragment OM:
  // bit 3 = alpha_test_enable (+ bits [2:0] = alpha_func when enabled), bit 4 = alpha_to_mask.
  std::uint32_t canonical_cc = 0U;
  if ((request.color_control.raw & (1U << 3U)) != 0U) {
    canonical_cc |= (request.color_control.raw & 0xFU);
  }
  if ((request.color_control.raw & (1U << 4U)) != 0U) {
    canonical_cc |= (1U << 4U);
  }
  key.color_control = canonical_cc;

  std::uint32_t feats = 0U;
  if (request.depth.active && request.depth.depth_bounds_enable) {
    feats |= EdramRovImageblockSpecKey::k_feat_depth_bounds;
  }
  if (request.depth.active && ((canonical_dc & 2U) != 0U) &&
      request.depth.depth_format == DepthRenderTargetFormat::kD24FS8 &&
      request.depth.round_20e4_nearest_even) {
    feats |= EdramRovImageblockSpecKey::k_feat_round_20e4_ne;
  }
  if (request.scissor_enable) {
    feats |= EdramRovImageblockSpecKey::k_feat_scissor;
  }
  if (request.window_offset_x != 0 || request.window_offset_y != 0) {
    feats |= EdramRovImageblockSpecKey::k_feat_window_offset;
  }
  if (request.rt[0].active && request.rt[0].exp_bias != 0) {
    feats |= EdramRovImageblockSpecKey::k_feat_rt0_exp_bias;
  }
  if (((canonical_cc & (1U << 4U)) != 0U) && request.use_dither_a2c) {
    feats |= EdramRovImageblockSpecKey::k_feat_use_dither_a2c;
  }
  key.feature_flags = feats;
  return key;
}

// =============================================================================
// CVar `gpu.edram_mode` & EdramTierPolicy Pure C++23 Implementation
// =============================================================================

namespace {

std::mutex g_edram_mode_cvar_mutex;
std::atomic<bool> g_edram_mode_cvar_registered{false};
std::atomic<std::uint8_t> g_cached_edram_mode{static_cast<std::uint8_t>(EdramModeOverride::kAuto)};

}  // namespace

void RegisterEdramModeCVar() {
  std::scoped_lock lock(g_edram_mode_cvar_mutex);
  auto& reg = xello::base::CVarRegistry::Instance();
  const bool already_present = reg.Find(k_edram_mode_cvar_name).has_value();
  auto cvar =
      reg.Register<std::string>("gpu", "edram_mode", std::string("auto"),
                                "Two-Tier 10 MiB eDRAM execution mode: auto | tier_a | tier_b");
  g_cached_edram_mode.store(static_cast<std::uint8_t>(ParseEdramModeOverride(cvar.Get())),
                            std::memory_order_relaxed);
  if (!already_present || !g_edram_mode_cvar_registered.load(std::memory_order_acquire)) {
    cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* s = std::get_if<std::string>(&snap.value)) {
        g_cached_edram_mode.store(static_cast<std::uint8_t>(ParseEdramModeOverride(*s)),
                                  std::memory_order_relaxed);
      }
    });
    g_edram_mode_cvar_registered.store(true, std::memory_order_release);
  }
}

EdramModeOverride ParseEdramModeOverride(std::string_view value) noexcept {
  std::array<char, 16U> buf{};
  std::size_t len = 0U;
  for (const char ch : value) {
    if (ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') {
      continue;
    }
    if (len >= buf.size()) {
      return EdramModeOverride::kAuto;
    }
    buf[len++] = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  const std::string_view lower(buf.data(), len);
  if (lower == "tier_a" || lower == "tiera" || lower == "tbdr") {
    return EdramModeOverride::kTierA;
  }
  if (lower == "tier_b" || lower == "tierb" || lower == "rov") {
    return EdramModeOverride::kTierB;
  }
  return EdramModeOverride::kAuto;
}

std::string_view EdramModeOverrideName(EdramModeOverride mode) noexcept {
  switch (mode) {
    case EdramModeOverride::kAuto:
      return "auto";
    case EdramModeOverride::kTierA:
      return "tier_a";
    case EdramModeOverride::kTierB:
      return "tier_b";
  }
  return "auto";
}

EdramModeOverride GetConfiguredEdramModeOverride() noexcept {
  if (g_edram_mode_cvar_registered.load(std::memory_order_acquire)) {
    return static_cast<EdramModeOverride>(g_cached_edram_mode.load(std::memory_order_relaxed));
  }
  try {
    const auto val = xello::base::CVarRegistry::Instance().Get<std::string>(k_edram_mode_cvar_name);
    if (!val.has_value()) {
      return EdramModeOverride::kAuto;
    }
    return ParseEdramModeOverride(*val);
  } catch (...) {
    return EdramModeOverride::kAuto;
  }
}

RovInPassSurfaceSpan MakeRovInPassSurfaceSpan(const EdramSurfaceDesc& surface) noexcept {
  RovInPassSurfaceSpan span{};
  if (!surface.active) {
    return span;
  }
  const bool is_64bpp = !surface.is_depth && IsColorRenderTargetFormat64Bpp(surface.color_format);
  span.edram_base = surface.edram_base & (edram_tile_count - 1U);
  span.tile_count = std::min(surface.TileCount(), edram_tile_count);
  span.pitch_tiles = std::max<std::uint32_t>(
      1U, EdramSurfacePitchTiles(surface.pitch_pixels, surface.msaa_samples, is_64bpp));
  span.is_depth = surface.is_depth;
  span.is_64bpp = is_64bpp;
  return span;
}

namespace {

[[nodiscard]] constexpr bool LinearIntervalsOverlap(std::uint32_t a0, std::uint32_t a1,
                                                    std::uint32_t b0, std::uint32_t b1) noexcept {
  return (a0 < b1) && (b0 < a1);
}

[[nodiscard]] constexpr bool WrappedTileSpansOverlap(std::uint32_t a_base, std::uint32_t a_count,
                                                     std::uint32_t b_base,
                                                     std::uint32_t b_count) noexcept {
  if (a_count == 0U || b_count == 0U) {
    return false;
  }
  const std::uint32_t a0 = a_base & (edram_tile_count - 1U);
  const std::uint32_t b0 = b_base & (edram_tile_count - 1U);
  const std::uint32_t a_n = std::min(a_count, edram_tile_count);
  const std::uint32_t b_n = std::min(b_count, edram_tile_count);
  if (a_n >= edram_tile_count || b_n >= edram_tile_count) {
    return true;
  }
  const std::uint32_t a_end = a0 + a_n;
  const std::uint32_t b_end = b0 + b_n;
  if (a_end <= edram_tile_count && b_end <= edram_tile_count) {
    return LinearIntervalsOverlap(a0, a_end, b0, b_end);
  }
  // Split each potentially-wrapping interval into at most 2 linear sub-intervals in [0, 2048).
  const std::array<std::pair<std::uint32_t, std::uint32_t>, 2U> seg_a = {{
      {a0, std::min(a_end, edram_tile_count)},
      {0U, (a_end > edram_tile_count) ? (a_end - edram_tile_count) : 0U},
  }};
  const std::array<std::pair<std::uint32_t, std::uint32_t>, 2U> seg_b = {{
      {b0, std::min(b_end, edram_tile_count)},
      {0U, (b_end > edram_tile_count) ? (b_end - edram_tile_count) : 0U},
  }};
  for (const auto& [sa0, sa1] : seg_a) {
    if (sa0 >= sa1) {
      continue;
    }
    for (const auto& [sb0, sb1] : seg_b) {
      if (sb0 < sb1 && LinearIntervalsOverlap(sa0, sa1, sb0, sb1)) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace

bool RovSpansAliasWithDifferentMapping(std::span<const RovInPassSurfaceSpan> written_spans,
                                       const RovInPassSurfaceSpan& incoming) noexcept {
  if (incoming.tile_count == 0U || written_spans.empty()) {
    return false;
  }
  // If this exact pixel->eDRAM surface mapping is already live in the open ROV encoder,
  // repeating it is coherent via [[raster_order_group(0)]] (never false-alias against a
  // sibling RT/depth target bound in the same pass whose conservative tile span overlaps).
  for (const RovInPassSurfaceSpan& prev : written_spans) {
    if (prev.SamePixelMapping(incoming)) {
      return false;
    }
  }
  for (const RovInPassSurfaceSpan& prev : written_spans) {
    if (prev.tile_count == 0U) {
      continue;
    }
    if (!WrappedTileSpansOverlap(prev.edram_base, prev.tile_count, incoming.edram_base,
                                 incoming.tile_count)) {
      continue;
    }
    if (!prev.SamePixelMapping(incoming)) {
      return true;
    }
  }
  return false;
}

void EdramTierPolicy::Reset() noexcept {
  tracker_.Reset();
  stats_ = EdramTierPolicyStats{};
  last_executed_tier_ = EdramTier::kTierA_NativeTBDR;
  has_executed_pass_ = false;
}

EdramTierDecision EdramTierPolicy::EvaluateRenderPass(
    const EdramPassDesc& pass, EdramModeOverride mode_override,
    bool retain_tier_b_if_resident) const noexcept {
  EdramEscalationReason natural_reason = EdramEscalationReason::kNone;
  const EdramTier natural_tier = tracker_.SelectRenderPassEdramTier(pass, &natural_reason);

  EdramTierDecision decision{};
  decision.natural_tier = natural_tier;
  decision.mode_override = mode_override;
  decision.escalation_reason = natural_reason;
  decision.has_intrapass_aliasing =
      HasEscalationReason(natural_reason, EdramEscalationReason::kOverlappingMrtTiles) ||
      HasEscalationReason(natural_reason, EdramEscalationReason::kMidTileAlias) ||
      HasSamePassColorDepthOverlap(pass);

  switch (mode_override) {
    case EdramModeOverride::kAuto:
      decision.selected_tier =
          retain_tier_b_if_resident ? EdramTier::kTierB_BitExactROV : natural_tier;
      break;
    case EdramModeOverride::kTierA:
      decision.selected_tier = EdramTier::kTierA_NativeTBDR;
      break;
    case EdramModeOverride::kTierB:
      decision.selected_tier = EdramTier::kTierB_BitExactROV;
      decision.escalation_reason |= EdramEscalationReason::kForcedByProfile;
      break;
  }

  // Inspect live non-cleared tiles touched by this pass to determine whether cross-tier
  // materialization (Tier-A -> Tier-B) or unpack (Tier-B -> Tier-A) is required.
  std::array<std::uint64_t, edram_tile_count / 64U> counted_bits{};
  std::uint32_t min_tile = edram_tile_count;
  std::uint32_t max_tile = 0U;
  std::uint32_t sync_count = 0U;

  const auto inspect_surface = [&](const EdramSurfaceDesc& surf) noexcept {
    if (!surf.active || surf.cleared_before_load) {
      return;
    }
    ForEachSurfaceTile(surf, [&](std::uint32_t tile_idx) noexcept {
      const std::uint64_t bit = 1ULL << (tile_idx & 63U);
      if ((counted_bits[tile_idx >> 6U] & bit) != 0ULL) {
        return;
      }
      const TileOwnership& cur = tracker_.tile(tile_idx);
      if (cur.role == TileRole::kFree) {
        return;
      }
      if (cur.resident_tier != decision.selected_tier) {
        counted_bits[tile_idx >> 6U] |= bit;
        ++sync_count;
        min_tile = std::min(min_tile, tile_idx);
        max_tile = std::max(max_tile, tile_idx);
      }
    });
  };

  for (const auto& ct : pass.color_targets) {
    inspect_surface(ct);
  }
  inspect_surface(pass.depth_target);

  if (sync_count > 0U) {
    decision.sync_tile_count = sync_count;
    decision.sync_tile_begin = min_tile;
    decision.sync_tile_end = max_tile + 1U;
    decision.transition = (decision.selected_tier == EdramTier::kTierB_BitExactROV)
                              ? EdramTierTransition::kMaterializeTierAToTierB
                              : EdramTierTransition::kUnpackTierBToTierA;
  }

  return decision;
}

EdramTierDecision EdramTierPolicy::EvaluateRenderPass(const EdramPassDesc& pass) const noexcept {
  return EvaluateRenderPass(pass, GetConfiguredEdramModeOverride(), false);
}

EdramTierDecision EdramTierPolicy::BeginRenderPass(const EdramPassDesc& pass,
                                                   EdramModeOverride mode_override,
                                                   bool retain_tier_b_if_resident) noexcept {
  const EdramTierDecision decision =
      EvaluateRenderPass(pass, mode_override, retain_tier_b_if_resident);
  tracker_.CommitRenderPass(pass, decision.selected_tier);

  if (decision.selected_tier == EdramTier::kTierA_NativeTBDR) {
    ++stats_.tier_a_passes;
    if (has_executed_pass_ && last_executed_tier_ == EdramTier::kTierB_BitExactROV) {
      ++stats_.deescalations_to_tier_a;
    }
  } else {
    ++stats_.tier_b_passes;
    if (!has_executed_pass_ || last_executed_tier_ == EdramTier::kTierA_NativeTBDR) {
      ++stats_.escalations_to_tier_b;
    }
  }

  if (decision.transition == EdramTierTransition::kMaterializeTierAToTierB) {
    ++stats_.tier_a_to_b_transitions;
  } else if (decision.transition == EdramTierTransition::kUnpackTierBToTierA) {
    ++stats_.tier_b_to_a_transitions;
  }

  if (mode_override == EdramModeOverride::kTierB) {
    ++stats_.tier_b_forced_by_cvar_passes;
  } else if (mode_override == EdramModeOverride::kTierA) {
    ++stats_.tier_a_forced_by_cvar_passes;
  }

  const auto reason_bits = static_cast<std::uint32_t>(decision.escalation_reason);
  if (decision.selected_tier == EdramTier::kTierB_BitExactROV && reason_bits != 0U) {
    for (std::uint32_t bit = 0U; bit < edram_escalation_reason_bit_count; ++bit) {
      if ((reason_bits & (1U << bit)) != 0U) {
        ++stats_.escalation_reason_counts[bit];
      }
    }
  }
  stats_.seen_escalation_reasons_mask |= reason_bits;
  stats_.last_escalation_reason_mask = reason_bits;
  stats_.tracker = tracker_.stats();

  last_executed_tier_ = decision.selected_tier;
  has_executed_pass_ = true;
  return decision;
}

EdramTierDecision EdramTierPolicy::BeginRenderPass(const EdramPassDesc& pass) noexcept {
  return BeginRenderPass(pass, GetConfiguredEdramModeOverride(), false);
}

void EdramTierPolicy::RecordInPassRovSurfaceUsage(const EdramPassDesc& pass) noexcept {
  tracker_.CommitRenderPass(pass, EdramTier::kTierB_BitExactROV);
  stats_.tracker = tracker_.stats();
  last_executed_tier_ = EdramTier::kTierB_BitExactROV;
  has_executed_pass_ = true;
}

void EdramTierPolicy::NotifyClearTiles(std::uint32_t tile_begin,
                                       std::uint32_t tile_count) noexcept {
  if (tile_count == 0U) {
    return;
  }
  tracker_.ClearTiles(tile_begin, tile_count);
  ++stats_.clear_deescalation_events;
  stats_.tracker = tracker_.stats();
}

void EdramTierPolicy::NotifyClearSurface(const EdramSurfaceDesc& surface) noexcept {
  if (!surface.active || surface.TileCount() == 0U) {
    return;
  }
  tracker_.ClearSurface(surface);
  ++stats_.clear_deescalation_events;
  stats_.tracker = tracker_.stats();
}

void EdramTierPolicy::NotifyResolveClear(const EdramSurfaceDesc& surface) noexcept {
  NotifyClearSurface(surface);
}

void EdramTierPolicy::NotifyFullClear() noexcept {
  tracker_.ClearTiles(0U, edram_tile_count);
  ++stats_.clear_deescalation_events;
  stats_.tracker = tracker_.stats();
}

EdramTierPolicyStats EdramTierPolicy::Stats() const noexcept {
  EdramTierPolicyStats out = stats_;
  out.tracker = tracker_.stats();
  return out;
}

// =============================================================================
// MSL 4.1 Source Accessor
// =============================================================================

std::string_view EdramRovMslSource() noexcept {
  static std::once_flag once;
  static std::string cached_source;
  std::call_once(once, []() {
    const std::filesystem::path path = LocateRovShaderPath();
    if (path.empty()) {
      return;
    }
    std::ifstream in(path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
      return;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    cached_source = ss.str();
  });
  return cached_source;
}

// =============================================================================
// EdramRovEngine Metal 4.1 Implementation
// =============================================================================

struct EdramRovEngine::Impl {
  bool initialized = false;
  EdramRovConfig config{};
  Metal4Context* context = nullptr;
  Metal4BarrierTracker* barrier_tracker = nullptr;
  xello::memory::Memory* memory = nullptr;
  TextureCache* texture_cache = nullptr;

  EdramTierPolicy tier_policy{};
  EdramRovStats stats{};

  // Single 10 MiB (2,048 x 5,120 B = 10,485,760 B) raw Xenos eDRAM MTLBuffer.
  id<MTLBuffer> edram_buffer = nil;
  std::uint64_t edram_gpu_address = 0U;
  std::uint32_t* edram_cpu_ptr = nullptr;

  id<MTL4Compiler> compiler = nil;
  id<MTLLibrary> rov_library = nil;

  // Per-MSAA-mode (0 = 1x, 1 = 2x, 2 = 4x) lazily compiled PSOs.
  std::array<id<MTLRenderPipelineState>, 3U> direct_rov_psos{};
  std::array<id<MTLRenderPipelineState>, 3U> imageblock_rov_psos{};
  std::array<id<MTLRenderPipelineState>, 3U> tile_load_psos{};
  std::array<id<MTLRenderPipelineState>, 3U> tile_store_psos{};
  std::unordered_map<EdramRovImageblockSpecKey, id<MTLRenderPipelineState>, ImageblockSpecKeyHash>
      specialized_imageblock_psos{};

  // Unified compute PSOs.
  id<MTLComputePipelineState> clear_pso = nil;
  id<MTLComputePipelineState> resolve_color_pso = nil;
  id<MTLComputePipelineState> resolve_depth_pso = nil;
  id<MTLComputePipelineState> upload_color_pso = nil;
  id<MTLComputePipelineState> upload_depth_pso = nil;

  // Pre-allocated per-MSAA-count render pass descriptors (0=1x, 1=2x, 2=4x) & active ROV pass.
  std::array<MTL4RenderPassDescriptor*, 3U> render_pass_descs{};
  MTL4RenderPassDescriptor* render_pass_desc = nil;
  id<MTL4RenderCommandEncoder> active_render_enc = nil;
  id<MTLRenderPipelineState> active_bound_pso = nil;
  id<MTLRenderPipelineState> active_pass_tile_store_pso = nil;
  bool active_pass_open = false;
  bool active_pass_use_imageblock = false;
  std::uint32_t active_pass_width = 0U;
  std::uint32_t active_pass_height = 0U;
  MsaaSamples active_pass_msaa = MsaaSamples::k1X;
  std::uint64_t active_pass_params_gpu_addr = 0U;

  id<MTLComputePipelineState> BuildComputePso(NSString* fn_name, NSString* label) {
    if (rov_library == nil || compiler == nil) {
      return nil;
    }
    MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = rov_library;
    fn_desc.name = fn_name;

    MTL4ComputePipelineDescriptor* desc = [[MTL4ComputePipelineDescriptor alloc] init];
    desc.computeFunctionDescriptor = fn_desc;
    desc.label = label;

    NSError* err = nil;
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
    if (pso == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu, "EdramRovEngine: compute PSO '{}' failed: {}",
                      [fn_name UTF8String],
                      (err != nil&& err.localizedDescription != nil)
                          ? [err.localizedDescription UTF8String]
                          : "unknown");
      return nil;
    }
    ++stats.pso_compilations;
    return pso;
  }

  id<MTLRenderPipelineState> GetOrCreateDirectRovPso(MsaaSamples msaa) {
    const std::size_t slot = MsaaSlotIndex(msaa);
    if (direct_rov_psos[slot] != nil) {
      return direct_rov_psos[slot];
    }
    if (rov_library == nil || compiler == nil) {
      return nil;
    }
    @autoreleasepool {
      const std::uint8_t sc = MsaaSampleCountU8(msaa);
      MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      vs_fn.library = rov_library;
      vs_fn.name = @"edram_rov_passthrough_vs";

      MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      fs_fn.library = rov_library;
      fs_fn.name = @"edram_rov_om_fragment";

      MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
      desc.vertexFunctionDescriptor = vs_fn;
      desc.fragmentFunctionDescriptor = fs_fn;
      desc.rasterizationEnabled = YES;
      desc.rasterSampleCount = sc;
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
      desc.label = [NSString stringWithFormat:@"Xello-EdramRovDirect-%ux", sc];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(
            xello::base::LogCategory::kGpu, "EdramRovEngine: direct ROV PSO ({}x) failed: {}", sc,
            (err != nil && err.localizedDescription != nil) ? [err.localizedDescription UTF8String]
                                                            : "unknown");
        return nil;
      }
      direct_rov_psos[slot] = pso;
      ++stats.pso_compilations;
      return pso;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateImageblockRovPso(MsaaSamples msaa) {
    const std::size_t slot = MsaaSlotIndex(msaa);
    if (imageblock_rov_psos[slot] != nil) {
      return imageblock_rov_psos[slot];
    }
    if (rov_library == nil || compiler == nil) {
      return nil;
    }
    @autoreleasepool {
      const std::uint8_t sc = MsaaSampleCountU8(msaa);
      MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      vs_fn.library = rov_library;
      vs_fn.name = @"edram_rov_passthrough_vs";

      MTL4LibraryFunctionDescriptor* fs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      fs_fn.library = rov_library;
      fs_fn.name = (sc == 1U) ? @"edram_rov_om_imageblock_1x_fragment"
                              : @"edram_rov_om_imageblock_msaa_fragment";

      MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
      desc.vertexFunctionDescriptor = vs_fn;
      desc.fragmentFunctionDescriptor = fs_fn;
      desc.rasterizationEnabled = YES;
      desc.rasterSampleCount = sc;
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
      desc.label = [NSString stringWithFormat:@"Xello-EdramRovImageblock-%ux", sc];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "EdramRovEngine: imageblock ROV PSO ({}x) failed: {}", sc,
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "unknown");
        return nil;
      }
      imageblock_rov_psos[slot] = pso;
      ++stats.pso_compilations;
      return pso;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateSpecializedImageblockPso(
      const EdramRovImageblockSpecKey& key) {
    if (const auto it = specialized_imageblock_psos.find(key);
        it != specialized_imageblock_psos.end()) {
      return it->second;
    }
    if (rov_library == nil || compiler == nil) {
      return nil;
    }
    @autoreleasepool {
      MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      vs_fn.library = rov_library;
      vs_fn.name = @"edram_rov_passthrough_vs";

      MTL4LibraryFunctionDescriptor* base_fs = [[MTL4LibraryFunctionDescriptor alloc] init];
      base_fs.library = rov_library;
      base_fs.name = (key.sample_count == 1U) ? @"edram_rov_om_imageblock_1x_spec_fragment"
                                              : @"edram_rov_om_imageblock_msaa_spec_fragment";

      const auto fc_values = key.FunctionConstantValues();
      MTLFunctionConstantValues* constants = [[MTLFunctionConstantValues alloc] init];
      [constants setConstantValues:fc_values.data()
                              type:MTLDataTypeUInt
                         withRange:NSMakeRange(0U, shaders::k_edram_rov_fc_count)];

      MTL4SpecializedFunctionDescriptor* spec_fs = [[MTL4SpecializedFunctionDescriptor alloc] init];
      spec_fs.functionDescriptor = base_fs;
      spec_fs.constantValues = constants;

      MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];
      desc.vertexFunctionDescriptor = vs_fn;
      desc.fragmentFunctionDescriptor = spec_fs;
      desc.rasterizationEnabled = YES;
      desc.rasterSampleCount = key.sample_count;
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
      desc.label = [NSString stringWithFormat:@"Xello-EdramRovImgSpec-%ux-rt0_%u-d_%u-b_%x",
                                              key.sample_count, key.rt0_format, key.depth_format,
                                              key.rt0_blend_control];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(
            xello::base::LogCategory::kGpu,
            "EdramRovEngine: specialized imageblock ROV PSO ({}x, rt0={}, d={}) failed: {}",
            key.sample_count, key.rt0_format, key.depth_format,
            (err != nil && err.localizedDescription != nil) ? [err.localizedDescription UTF8String]
                                                            : "unknown");
        return nil;
      }
      specialized_imageblock_psos.emplace(key, pso);
      ++stats.pso_compilations;
      ++stats.specialized_imageblock_pso_compilations;
      return pso;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateTilePso(MsaaSamples msaa, bool is_store) {
    const std::size_t slot = MsaaSlotIndex(msaa);
    auto& cache = is_store ? tile_store_psos : tile_load_psos;
    if (cache[slot] != nil) {
      return cache[slot];
    }
    if (rov_library == nil || compiler == nil) {
      return nil;
    }
    @autoreleasepool {
      const std::uint8_t sc = MsaaSampleCountU8(msaa);
      MTL4LibraryFunctionDescriptor* tile_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      tile_fn.library = rov_library;
      if (sc == 1U) {
        tile_fn.name = is_store ? @"edram_rov_tile_store_1x" : @"edram_rov_tile_load_1x";
      } else {
        tile_fn.name = is_store ? @"edram_rov_tile_store" : @"edram_rov_tile_load";
      }

      MTL4TileRenderPipelineDescriptor* desc = [[MTL4TileRenderPipelineDescriptor alloc] init];
      desc.tileFunctionDescriptor = tile_fn;
      desc.rasterSampleCount = sc;
      desc.threadgroupSizeMatchesTileSize = YES;
      desc.label =
          [NSString stringWithFormat:@"Xello-EdramRovTile%s-%ux", is_store ? "Store" : "Load", sc];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XELLO_LOG_ERROR(
            xello::base::LogCategory::kGpu, "EdramRovEngine: tile {} PSO ({}x) failed: {}",
            is_store ? "store" : "load", sc,
            (err != nil && err.localizedDescription != nil) ? [err.localizedDescription UTF8String]
                                                            : "unknown");
        return nil;
      }
      cache[slot] = pso;
      ++stats.pso_compilations;
      return pso;
    }
  }
};

EdramRovEngine::EdramRovEngine() : impl_(std::make_unique<Impl>()) {}

EdramRovEngine::~EdramRovEngine() {
  try {
    Shutdown();
  } catch (const std::exception& err) {
    (void)std::fputs("EdramRovEngine::~EdramRovEngine suppressed exception: ", stderr);
    (void)std::fputs(err.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("EdramRovEngine::~EdramRovEngine suppressed unknown exception\n", stderr);
  }
}

bool EdramRovEngine::Initialize(Metal4Context& context, Metal4BarrierTracker& barrier_tracker,
                                const EdramRovConfig& config, xello::memory::Memory* memory) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_edram_rov_init");

  if (impl_->initialized) {
    Shutdown();
  }

  if (config.register_edram_mode_cvar) {
    RegisterEdramModeCVar();
  }

  if (!context.IsInitialized() || context.impl() == nullptr || context.impl()->device == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "EdramRovEngine: valid initialized Metal4Context required");
    return false;
  }

  @autoreleasepool {
    id<MTLDevice> device = context.impl()->device;
    if (!device.areRasterOrderGroupsSupported) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramRovEngine: device '{}' does not support Raster Order Groups",
                      context.Capabilities().device_name);
      return false;
    }

    impl_->context = &context;
    impl_->barrier_tracker = &barrier_tracker;
    impl_->memory = memory;
    impl_->config = config;
    impl_->tier_policy.Reset();
    impl_->stats = EdramRovStats{};

    // 1. Allocate single 10 MiB (2,048 x 5,120 B = 10,485,760 B) raw eDRAM MTLBuffer.
    const MTLResourceOptions buf_opts =
        (config.enable_cpu_readback ? MTLResourceStorageModeShared
                                    : MTLResourceStorageModePrivate) |
        MTLResourceHazardTrackingModeUntracked;
    impl_->edram_buffer = [device newBufferWithLength:k_raw_edram_size_bytes options:buf_opts];
    if (impl_->edram_buffer == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramRovEngine: failed to allocate 10 MiB raw eDRAM buffer");
      Shutdown();
      return false;
    }
    impl_->edram_buffer.label = @"Xello-RawEdram-10MiB";
    impl_->edram_gpu_address = static_cast<std::uint64_t>(impl_->edram_buffer.gpuAddress);
    if (config.enable_cpu_readback) {
      impl_->edram_cpu_ptr = static_cast<std::uint32_t*>(impl_->edram_buffer.contents);
      if (impl_->edram_cpu_ptr != nullptr) {
        std::memset(impl_->edram_cpu_ptr, 0, k_raw_edram_size_bytes);
      }
    } else {
      impl_->edram_cpu_ptr = nullptr;
    }
    if (!context.impl()->AddResidentAllocation(impl_->edram_buffer)) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramRovEngine: failed to add 10 MiB raw eDRAM buffer to MTLResidencySet");
      Shutdown();
      return false;
    }

    // 2. Create MTL4Compiler & load edram_rov_om.metal (XelloShaders.metallib -> live fallback).
    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"Xello-EdramRovCompiler";
    NSError* comp_err = nil;
    impl_->compiler = [device newCompilerWithDescriptor:comp_desc error:&comp_err];
    if (impl_->compiler == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "EdramRovEngine: newCompilerWithDescriptor failed: {}",
                      (comp_err != nil && comp_err.localizedDescription != nil)
                          ? [comp_err.localizedDescription UTF8String]
                          : "unknown");
      Shutdown();
      return false;
    }

    NSArray<NSString*>* required_fns = @[
      @"edram_rov_passthrough_vs",
      @"edram_rov_om_fragment",
      @"edram_rov_tile_load_1x",
      @"edram_rov_tile_load",
      @"edram_rov_om_imageblock_1x_spec_fragment",
      @"edram_rov_om_imageblock_msaa_spec_fragment",
      @"edram_rov_om_imageblock_1x_fragment",
      @"edram_rov_om_imageblock_msaa_fragment",
      @"edram_rov_tile_store_1x",
      @"edram_rov_tile_store",
      @"edram_rov_clear_compute",
      @"edram_rov_resolve_color_compute",
      @"edram_rov_resolve_depth_compute",
      @"edram_rov_upload_color_compute",
      @"edram_rov_upload_depth_compute",
    ];
    std::string load_err;
    impl_->rov_library = LoadBuiltinMetalLibrary(device, impl_->compiler, k_rov_shader_rel_path,
                                                 required_fns, &load_err);
    if (impl_->rov_library == nil) {
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu, "EdramRovEngine: failed to load {}: {}",
                      k_rov_shader_rel_path, load_err);
      Shutdown();
      return false;
    }

    // 3. Compile unified compute PSOs eagerly.
    impl_->clear_pso = impl_->BuildComputePso(@"edram_rov_clear_compute", @"Xello-EdramRovClear");
    impl_->resolve_color_pso =
        impl_->BuildComputePso(@"edram_rov_resolve_color_compute", @"Xello-EdramRovResolveColor");
    impl_->resolve_depth_pso =
        impl_->BuildComputePso(@"edram_rov_resolve_depth_compute", @"Xello-EdramRovResolveDepth");
    impl_->upload_color_pso =
        impl_->BuildComputePso(@"edram_rov_upload_color_compute", @"Xello-EdramRovUploadColor");
    impl_->upload_depth_pso =
        impl_->BuildComputePso(@"edram_rov_upload_depth_compute", @"Xello-EdramRovUploadDepth");
    if (impl_->clear_pso == nil || impl_->resolve_color_pso == nil ||
        impl_->resolve_depth_pso == nil || impl_->upload_color_pso == nil ||
        impl_->upload_depth_pso == nil) {
      Shutdown();
      return false;
    }

    for (std::size_t si = 0U; si < impl_->render_pass_descs.size(); ++si) {
      MTL4RenderPassDescriptor* rp_slot = [[MTL4RenderPassDescriptor alloc] init];
      rp_slot.supportColorAttachmentMapping = NO;
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        MTLRenderPassColorAttachmentDescriptor* att = rp_slot.colorAttachments[i];
        att.texture = nil;
        att.resolveTexture = nil;
        att.loadAction = MTLLoadActionDontCare;
        att.storeAction = MTLStoreActionDontCare;
      }
      rp_slot.depthAttachment.texture = nil;
      rp_slot.depthAttachment.loadAction = MTLLoadActionDontCare;
      rp_slot.depthAttachment.storeAction = MTLStoreActionDontCare;
      rp_slot.stencilAttachment.texture = nil;
      rp_slot.stencilAttachment.loadAction = MTLLoadActionDontCare;
      rp_slot.stencilAttachment.storeAction = MTLStoreActionDontCare;
      const std::uint8_t sc = (si == 2U) ? 4U : ((si == 1U) ? 2U : 1U);
      rp_slot.defaultRasterSampleCount = sc;
      if (sc >= 2U && device.areProgrammableSamplePositionsSupported) {
        const MsaaSamples ms = (sc == 4U) ? MsaaSamples::k4X : MsaaSamples::k2X;
        const auto positions = GetXenosMsaaSamplePositions(ms);
        if (positions.size() == sc && positions.size() <= 4U) {
          std::array<MTLSamplePosition, 4U> mtl_positions{};
          for (std::size_t pi = 0U; pi < positions.size(); ++pi) {
            mtl_positions[pi] = MTLSamplePositionMake(positions[pi].x, positions[pi].y);
          }
          [rp_slot setSamplePositions:mtl_positions.data() count:positions.size()];
        }
      }
      impl_->render_pass_descs[si] = rp_slot;
    }
    impl_->render_pass_desc = impl_->render_pass_descs[0];
    impl_->initialized = true;
    return true;
  }
}

void EdramRovEngine::Shutdown() {
  if (!impl_) {
    return;
  }
  @autoreleasepool {
    if (impl_->active_pass_open) {
      EndRovRenderPass();
    }
    if (impl_->context != nullptr && impl_->context->IsInitialized()) {
      impl_->context->WaitForIdle(5000U);
      if (impl_->edram_buffer != nil) {
        impl_->context->impl()->RemoveResidentAllocation(impl_->edram_buffer);
      }
    }
    impl_->direct_rov_psos.fill(nil);
    impl_->imageblock_rov_psos.fill(nil);
    impl_->tile_load_psos.fill(nil);
    impl_->tile_store_psos.fill(nil);
    impl_->specialized_imageblock_psos.clear();
    impl_->clear_pso = nil;
    impl_->resolve_color_pso = nil;
    impl_->resolve_depth_pso = nil;
    impl_->upload_color_pso = nil;
    impl_->upload_depth_pso = nil;
    impl_->render_pass_desc = nil;
    impl_->render_pass_descs.fill(nil);
    impl_->active_render_enc = nil;
    impl_->active_bound_pso = nil;
    impl_->active_pass_tile_store_pso = nil;
    impl_->rov_library = nil;
    impl_->compiler = nil;
    impl_->edram_buffer = nil;
    impl_->edram_gpu_address = 0U;
    impl_->edram_cpu_ptr = nullptr;
    impl_->context = nullptr;
    impl_->barrier_tracker = nullptr;
    impl_->memory = nullptr;
    impl_->texture_cache = nullptr;
    impl_->initialized = false;
  }
}

bool EdramRovEngine::IsInitialized() const noexcept { return impl_->initialized; }

void EdramRovEngine::AttachTextureCache(TextureCache* texture_cache) noexcept {
  impl_->texture_cache = texture_cache;
}

std::uint64_t EdramRovEngine::raw_edram_buffer_gpu_address() const noexcept {
  return impl_->edram_gpu_address;
}

std::size_t EdramRovEngine::raw_edram_size_bytes() const noexcept {
  return impl_->initialized ? k_raw_edram_size_bytes : 0U;
}

const std::uint32_t* EdramRovEngine::raw_edram_cpu_ptr() const noexcept {
  return impl_->edram_cpu_ptr;
}

std::uint32_t EdramRovEngine::ReadRawEdramWord(std::uint32_t byte_offset) const noexcept {
  if (impl_->edram_cpu_ptr == nullptr || (byte_offset + 4U) > k_raw_edram_size_bytes) {
    return 0U;
  }
  return impl_->edram_cpu_ptr[byte_offset >> 2U];
}

bool EdramRovEngine::ReadRawEdramWords(std::uint32_t byte_offset,
                                       std::span<std::uint32_t> dst) const noexcept {
  if (impl_->edram_cpu_ptr == nullptr || (byte_offset & 3U) != 0U) {
    return false;
  }
  const std::size_t byte_len = dst.size() * sizeof(std::uint32_t);
  if (static_cast<std::size_t>(byte_offset) + byte_len > k_raw_edram_size_bytes) {
    return false;
  }
  if (!dst.empty()) {
    std::memcpy(dst.data(), impl_->edram_cpu_ptr + (byte_offset >> 2U), byte_len);
  }
  return true;
}

bool EdramRovEngine::WriteRawEdramWords(std::uint32_t byte_offset,
                                        std::span<const std::uint32_t> src) noexcept {
  if (impl_->edram_cpu_ptr == nullptr || (byte_offset & 3U) != 0U) {
    return false;
  }
  const std::size_t byte_len = src.size() * sizeof(std::uint32_t);
  if (static_cast<std::size_t>(byte_offset) + byte_len > k_raw_edram_size_bytes) {
    return false;
  }
  if (!src.empty()) {
    std::memcpy(impl_->edram_cpu_ptr + (byte_offset >> 2U), src.data(), byte_len);
  }
  return true;
}

bool EdramRovEngine::CanUseImageblockCache(const EdramRovDrawRequest& request) noexcept {
  if (request.execution_mode == EdramRovExecutionMode::kDirectRov) {
    return false;
  }
  // 16 B/sample explicit imageblock caches Depth/Stencil + RT0 (32/64bpp) + RT1 (32bpp).
  if (request.rt[2].active || request.rt[3].active) {
    return false;
  }
  if (request.rt[1].active && IsColorRenderTargetFormat64Bpp(request.rt[1].color_format)) {
    return false;
  }

  // Sub-tile unaligned offsets, non-zero window offsets (which translate tile coordinates relative
  // to screen coordinates in edram_rov_tile_load/store), or intra-pass tile overlap require
  // Direct 10 MiB ROV.
  if (request.window_offset_x != 0 || request.window_offset_y != 0) {
    return false;
  }
  if (request.depth.active &&
      (request.depth.subtile_offset_x != 0U || request.depth.subtile_offset_y != 0U)) {
    return false;
  }
  for (std::uint32_t i = 0U; i < 2U; ++i) {
    if (request.rt[i].active &&
        (request.rt[i].subtile_offset_x != 0U || request.rt[i].subtile_offset_y != 0U)) {
      return false;
    }
  }

  const std::uint32_t w = std::clamp(request.surface_width, k_min_rov_dim, k_max_rov_dim);
  const std::uint32_t h = std::clamp(request.surface_height, k_min_rov_dim, k_max_rov_dim);

  struct TileInterval {
    std::uint32_t base = 0U;
    std::uint32_t total = 0U;
  };
  std::array<TileInterval, 3U> intervals{};
  std::uint32_t interval_count = 0U;
  bool any_wrap = false;
  const auto collect_interval = [&](std::uint32_t base, std::uint32_t explicit_pitch,
                                    bool is_64bpp) noexcept {
    const std::uint32_t pt = EffectivePitchTiles(explicit_pitch, w, request.msaa_samples, is_64bpp);
    const std::uint32_t ht =
        std::max<std::uint32_t>(1U, EdramSurfaceHeightTiles(h, request.msaa_samples, is_64bpp));
    const std::uint32_t total = std::min(pt * ht, edram_tile_count);
    const std::uint32_t masked_base = base & (edram_tile_count - 1U);
    if ((masked_base + total) > edram_tile_count) {
      any_wrap = true;
    }
    intervals[interval_count++] = TileInterval{.base = masked_base, .total = total};
  };

  if (request.depth.active) {
    collect_interval(request.depth.edram_base, request.depth.pitch_tiles, false);
  }
  for (std::uint32_t i = 0U; i < 2U; ++i) {
    if (request.rt[i].active) {
      collect_interval(request.rt[i].edram_base, request.rt[i].pitch_tiles,
                       IsColorRenderTargetFormat64Bpp(request.rt[i].color_format));
    }
  }
  if (interval_count <= 1U) {
    return true;
  }
  if (!any_wrap) {
    for (std::uint32_t i = 0U; i < interval_count; ++i) {
      const std::uint32_t a0 = intervals[i].base;
      const std::uint32_t a1 = a0 + intervals[i].total;
      for (std::uint32_t j = i + 1U; j < interval_count; ++j) {
        const std::uint32_t b0 = intervals[j].base;
        const std::uint32_t b1 = b0 + intervals[j].total;
        if (a0 < b1 && b0 < a1) {
          return false;  // Intra-pass tile overlap detected!
        }
      }
    }
    return true;
  }

  std::array<std::uint64_t, edram_tile_count / 64U> occupied{};
  for (std::uint32_t k = 0U; k < interval_count; ++k) {
    for (std::uint32_t i = 0U; i < intervals[k].total; ++i) {
      const std::uint32_t idx = (intervals[k].base + i) & (edram_tile_count - 1U);
      const std::uint64_t bit = 1ULL << (idx & 63U);
      if ((occupied[idx >> 6U] & bit) != 0ULL) {
        return false;  // Intra-pass tile overlap detected!
      }
      occupied[idx >> 6U] |= bit;
    }
  }
  return true;
}

bool EdramRovEngine::BeginRovRenderPass(const EdramRovDrawRequest& pass_setup) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      impl_->render_pass_desc == nil) {
    return false;
  }

  if (impl_->active_pass_open) {
    EndRovRenderPass();
  }

  const std::uint32_t w = std::clamp(pass_setup.surface_width, k_min_rov_dim, k_max_rov_dim);
  const std::uint32_t h = std::clamp(pass_setup.surface_height, k_min_rov_dim, k_max_rov_dim);
  const std::uint8_t sc = MsaaSampleCountU8(pass_setup.msaa_samples);

  bool use_imageblock = false;
  if (pass_setup.execution_mode == EdramRovExecutionMode::kImageblockCached) {
    use_imageblock = CanUseImageblockCache(pass_setup);
  } else if (pass_setup.execution_mode == EdramRovExecutionMode::kAuto) {
    use_imageblock = impl_->config.prefer_imageblock_cache && CanUseImageblockCache(pass_setup);
  }

  id<MTLRenderPipelineState> img_pso = nil;
  id<MTLRenderPipelineState> tile_load_pso = nil;
  id<MTLRenderPipelineState> tile_store_pso = nil;
  if (use_imageblock) {
    const EdramRovImageblockSpecKey pass_spec_key = BuildImageblockSpecKey(pass_setup);
    img_pso = impl_->GetOrCreateSpecializedImageblockPso(pass_spec_key);
    if (img_pso == nil) {
      img_pso = impl_->GetOrCreateImageblockRovPso(pass_setup.msaa_samples);
    }
    tile_load_pso = impl_->GetOrCreateTilePso(pass_setup.msaa_samples, /*is_store=*/false);
    tile_store_pso = impl_->GetOrCreateTilePso(pass_setup.msaa_samples, /*is_store=*/true);
    if (img_pso == nil || tile_load_pso == nil || tile_store_pso == nil) {
      use_imageblock = false;
    }
  }
  if (!use_imageblock) {
    if (impl_->GetOrCreateDirectRovPso(pass_setup.msaa_samples) == nil) {
      return false;
    }
  }

  const std::size_t msaa_slot = (sc == 4U) ? 2U : ((sc == 2U) ? 1U : 0U);
  MTL4RenderPassDescriptor* rp = impl_->render_pass_descs[msaa_slot];
  impl_->render_pass_desc = rp;
  rp.renderTargetWidth = w;
  rp.renderTargetHeight = h;
  rp.defaultRasterSampleCount = sc;
  if (use_imageblock) {
    // 1x MSAA uses Apple Silicon native 32x32 TBDR tiles (32*32*1*16 = 16 KiB <= 32 KiB SRAM)
    // whenever tile load/store support 1024 threads/threadgroup; 2x/4x MSAA uses 16x16 tiles.
    std::uint32_t tile_dim = shaders::k_edram_rov_imageblock_tile_dim_msaa;
    if (sc == 1U && tile_load_pso.maxTotalThreadsPerThreadgroup >= 1024U &&
        tile_store_pso.maxTotalThreadsPerThreadgroup >= 1024U) {
      tile_dim = shaders::k_edram_rov_imageblock_tile_dim_1x;
    }
    rp.tileWidth = tile_dim;
    rp.tileHeight = tile_dim;
    rp.imageblockSampleLength = std::max<NSUInteger>(16U, img_pso.imageblockSampleLength);
    impl_->stats.last_imageblock_tile_width = tile_dim;
    impl_->stats.last_imageblock_tile_height = tile_dim;
  } else {
    rp.tileWidth = 0U;
    rp.tileHeight = 0U;
    rp.imageblockSampleLength = 0U;
  }

  // Allocate pass-level params before opening encoder when using Imageblock Tile Load/Store.
  std::uint64_t pass_params_gpu_addr = 0U;
  if (use_imageblock) {
    const shaders::EdramRovDrawParams pass_params = BuildDrawParams(pass_setup);
    const ConstantRingSlice slice =
        impl_->context->AllocateConstants(sizeof(shaders::EdramRovDrawParams), 16U);
    if (!slice.valid()) {
      return false;
    }
    std::memcpy(slice.cpu_ptr, &pass_params, sizeof(pass_params));
    pass_params_gpu_addr = slice.gpu_address;
  }

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4RenderCommandEncoder> enc = [cmd_buf renderCommandEncoderWithDescriptor:rp];
  if (enc == nil) {
    return false;
  }
  if (impl_->context->IsCaptureActive()) {
    enc.label = use_imageblock ? @"Xello-TierB-ROV-ImageblockPass" : @"Xello-TierB-ROV-DirectPass";
  }

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->BeginEncoder(EncoderDomain::kRender);
    const GpuStage consumer =
        use_imageblock ? (GpuStage::kTile | GpuStage::kFragment) : GpuStage::kFragment;
    (void)EmitReadBarriersOnEncoder(enc, impl_->barrier_tracker, ResourceDomain::kEdramBuffer,
                                    consumer, /*aliased_read=*/true);
  }

  if (use_imageblock) {
    id<MTL4ArgumentTable> tile_tbl = impl_->context->impl()->tile_argument_table;
    [tile_tbl setAddress:pass_params_gpu_addr atIndex:0];
    [tile_tbl setAddress:impl_->edram_gpu_address atIndex:1];
    [enc setArgumentTable:tile_tbl atStages:MTLRenderStageTile];
    [enc setRenderPipelineState:tile_load_pso];
    const NSUInteger tw = std::max<NSUInteger>(1U, enc.tileWidth);
    const NSUInteger th = std::max<NSUInteger>(1U, enc.tileHeight);
    [enc dispatchThreadsPerTile:MTLSizeMake(tw, th, 1)];
  }

  impl_->active_render_enc = enc;
  impl_->active_bound_pso = nil;
  impl_->active_pass_tile_store_pso = use_imageblock ? tile_store_pso : nil;
  impl_->active_pass_open = true;
  impl_->active_pass_use_imageblock = use_imageblock;
  impl_->active_pass_width = w;
  impl_->active_pass_height = h;
  impl_->active_pass_msaa = pass_setup.msaa_samples;
  impl_->active_pass_params_gpu_addr = pass_params_gpu_addr;
  ++impl_->stats.passes_begun;
  if (use_imageblock) {
    ++impl_->stats.imageblock_cached_passes;
  } else {
    ++impl_->stats.direct_rov_passes;
  }
  return true;
}

void EdramRovEngine::EndRovRenderPass() {
  if (!impl_->active_pass_open || impl_->active_render_enc == nil) {
    impl_->active_pass_open = false;
    impl_->active_render_enc = nil;
    impl_->active_pass_tile_store_pso = nil;
    return;
  }

  id<MTL4RenderCommandEncoder> enc = impl_->active_render_enc;
  if (impl_->active_pass_use_imageblock) {
    id<MTLRenderPipelineState> store_pso =
        (impl_->active_pass_tile_store_pso != nil)
            ? impl_->active_pass_tile_store_pso
            : impl_->GetOrCreateTilePso(impl_->active_pass_msaa, /*is_store=*/true);
    if (store_pso != nil && impl_->active_pass_params_gpu_addr != 0U) {
      id<MTL4ArgumentTable> tile_tbl = impl_->context->impl()->tile_argument_table;
      [tile_tbl setAddress:impl_->active_pass_params_gpu_addr atIndex:0];
      [tile_tbl setAddress:impl_->edram_gpu_address atIndex:1];
      [enc setArgumentTable:tile_tbl atStages:MTLRenderStageTile];
      [enc setRenderPipelineState:store_pso];
      const NSUInteger tw = std::max<NSUInteger>(1U, enc.tileWidth);
      const NSUInteger th = std::max<NSUInteger>(1U, enc.tileHeight);
      [enc dispatchThreadsPerTile:MTLSizeMake(tw, th, 1)];
    }
  }

  if (impl_->barrier_tracker != nullptr) {
    const GpuStage producer =
        impl_->active_pass_use_imageblock ? GpuStage::kTile : GpuStage::kFragment;
    impl_->barrier_tracker->RecordWrite(ResourceDomain::kEdramBuffer, producer,
                                        /*resource_aliased=*/true);
  }

  [enc endEncoding];

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->EndEncoder();
  }

  impl_->active_render_enc = nil;
  impl_->active_bound_pso = nil;
  impl_->active_pass_tile_store_pso = nil;
  impl_->active_pass_open = false;
  impl_->active_pass_use_imageblock = false;
  impl_->active_pass_width = 0U;
  impl_->active_pass_height = 0U;
  impl_->active_pass_params_gpu_addr = 0U;
}

bool EdramRovEngine::IsRovRenderPassActive() const noexcept { return impl_->active_pass_open; }

bool EdramRovEngine::EncodeRovDraw(const EdramRovDrawRequest& request) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive()) {
    return false;
  }
  const std::size_t min_verts = request.fullscreen_triangle ? 1U : 3U;
  if (request.vertices.size() < min_verts) {
    return false;
  }

  bool opened_transient_pass = false;
  if (!impl_->active_pass_open) {
    if (!BeginRovRenderPass(request)) {
      return false;
    }
    opened_transient_pass = true;
  }

  const shaders::EdramRovDrawParams params = BuildDrawParams(request);
  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramRovDrawParams), 16U);
  const std::size_t vert_bytes = request.vertices.size() * sizeof(shaders::EdramRovVertex);
  const ConstantRingSlice vert_slice = impl_->context->AllocateConstants(vert_bytes, 16U);
  if (!param_slice.valid() || !vert_slice.valid()) {
    if (opened_transient_pass) {
      EndRovRenderPass();
    }
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  auto* dst_verts = static_cast<shaders::EdramRovVertex*>(vert_slice.cpu_ptr);
  for (std::size_t i = 0U; i < request.vertices.size(); ++i) {
    dst_verts[i].position = request.vertices[i].position;
    dst_verts[i].color0 = request.vertices[i].color0;
    dst_verts[i].color1 = request.vertices[i].color1;
    dst_verts[i].color2 = request.vertices[i].color2;
    dst_verts[i].color3 = request.vertices[i].color3;
  }

  id<MTLRenderPipelineState> pso = nil;
  bool used_specialized_imageblock = false;
  if (impl_->active_pass_use_imageblock) {
    EdramRovImageblockSpecKey spec_key = BuildImageblockSpecKey(request);
    spec_key.sample_count = MsaaSampleCountU8(impl_->active_pass_msaa);
    pso = impl_->GetOrCreateSpecializedImageblockPso(spec_key);
    if (pso != nil) {
      used_specialized_imageblock = true;
    } else {
      pso = impl_->GetOrCreateImageblockRovPso(impl_->active_pass_msaa);
    }
  } else {
    pso = impl_->GetOrCreateDirectRovPso(impl_->active_pass_msaa);
  }
  if (pso == nil) {
    if (opened_transient_pass) {
      EndRovRenderPass();
    }
    return false;
  }

  id<MTL4RenderCommandEncoder> enc = impl_->active_render_enc;
  const MTLViewport vp = {
      .originX = 0.0,
      .originY = 0.0,
      .width = static_cast<double>(impl_->active_pass_width),
      .height = static_cast<double>(impl_->active_pass_height),
      .znear = 0.0,
      .zfar = 1.0,
  };
  [enc setViewport:vp];

  if (request.scissor_enable) {
    const std::uint32_t sx = std::min(request.scissor_left, impl_->active_pass_width);
    const std::uint32_t sy = std::min(request.scissor_top, impl_->active_pass_height);
    const std::uint32_t ex = std::clamp(request.scissor_right, sx, impl_->active_pass_width);
    const std::uint32_t ey = std::clamp(request.scissor_bottom, sy, impl_->active_pass_height);
    [enc setScissorRect:MTLScissorRect{.x = sx, .y = sy, .width = ex - sx, .height = ey - sy}];
  } else {
    [enc setScissorRect:MTLScissorRect{
                            .x = 0U,
                            .y = 0U,
                            .width = impl_->active_pass_width,
                            .height = impl_->active_pass_height,
                        }];
  }

  [enc setCullMode:ToMtlCullMode(request.cull_mode)];
  [enc setFrontFacingWinding:request.front_face_cw ? MTLWindingClockwise
                                                   : MTLWindingCounterClockwise];
  [enc setDepthClipMode:MTLDepthClipModeClamp];
  if (impl_->active_bound_pso != pso) {
    [enc setRenderPipelineState:pso];
    impl_->active_bound_pso = pso;
  }

  id<MTL4ArgumentTable> vs_tbl = impl_->context->impl()->vertex_argument_table;
  [vs_tbl setAddress:param_slice.gpu_address atIndex:0];
  [vs_tbl setAddress:vert_slice.gpu_address atIndex:2];
  [enc setArgumentTable:vs_tbl atStages:MTLRenderStageVertex];

  id<MTL4ArgumentTable> fs_tbl = impl_->context->impl()->fragment_argument_table;
  [fs_tbl setAddress:param_slice.gpu_address atIndex:0];
  if (!impl_->active_pass_use_imageblock) {
    [fs_tbl setAddress:impl_->edram_gpu_address atIndex:1];
  }
  [enc setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];

  const NSUInteger draw_verts =
      request.fullscreen_triangle ? 3U : static_cast<NSUInteger>(request.vertices.size());
  [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:draw_verts];

  ++impl_->stats.draws_encoded;
  if (impl_->active_pass_use_imageblock) {
    ++impl_->stats.imageblock_rov_draws;
    if (used_specialized_imageblock) {
      ++impl_->stats.specialized_imageblock_draws;
    }
    impl_->stats.last_draw_used_imageblock = true;
  } else {
    ++impl_->stats.direct_rov_draws;
    impl_->stats.last_draw_used_imageblock = false;
  }

  if (opened_transient_pass) {
    EndRovRenderPass();
  }
  return true;
}

bool EdramRovEngine::EncodeRovClear(const EdramRovClearRequest& request) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      request.rect_width == 0U || request.rect_height == 0U ||
      (!request.clear_color && !request.clear_depth && !request.clear_stencil)) {
    return false;
  }
  if (impl_->active_pass_open) {
    EndRovRenderPass();
  }

  shaders::EdramRovClearParams params{};
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.msaa_samples = static_cast<std::uint32_t>(request.msaa_samples);

  std::uint32_t flags = 0U;
  if (request.clear_color) {
    flags |= shaders::k_edram_rov_clear_flag_color;
    const bool is_64bpp = IsColorRenderTargetFormat64Bpp(request.color_format);
    params.color_edram_base = request.color_edram_base & (edram_tile_count - 1U);
    params.color_pitch_tiles = EffectivePitchTiles(
        request.color_pitch_tiles, request.rect_x + request.rect_width + request.color_subtile_x,
        request.msaa_samples, is_64bpp);
    params.color_format = static_cast<std::uint32_t>(request.color_format);
    params.color_write_mask = request.color_write_mask & 0xFU;
    params.clear_color = request.clear_color_value;
    params.color_subtile_x = request.color_subtile_x;
    params.color_subtile_y = request.color_subtile_y;
    if (request.use_raw_color_words) {
      flags |= shaders::k_edram_rov_clear_flag_raw_color_words;
      params.color_raw_lo = request.raw_color_lo;
      params.color_raw_hi = request.raw_color_hi;
    }
  }

  if (request.clear_depth || request.clear_stencil) {
    if (request.clear_depth) {
      flags |= shaders::k_edram_rov_clear_flag_depth;
    }
    if (request.clear_stencil) {
      flags |= shaders::k_edram_rov_clear_flag_stencil;
    }
    params.depth_edram_base = request.depth_edram_base & (edram_tile_count - 1U);
    params.depth_pitch_tiles = EffectivePitchTiles(
        request.depth_pitch_tiles, request.rect_x + request.rect_width + request.depth_subtile_x,
        request.msaa_samples, false);
    params.depth_format = static_cast<std::uint32_t>(request.depth_format);
    params.depth_subtile_x = request.depth_subtile_x;
    params.depth_subtile_y = request.depth_subtile_y;
    if (request.use_raw_depth_word) {
      flags |= shaders::k_edram_rov_clear_flag_raw_depth_word;
      params.depth_raw_word = request.raw_depth_word;
    } else if (request.depth_format == DepthRenderTargetFormat::kD24FS8) {
      params.depth_raw_word =
          PackD24FS8(request.clear_depth_value, request.clear_stencil_value, false);
    } else {
      params.depth_raw_word = PackD24S8(request.clear_depth_value, request.clear_stencil_value);
    }
  }
  params.flags = flags;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramRovClearParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  if (impl_->context->IsCaptureActive()) {
    comp_enc.label = @"Xello-TierB-ROV-Clear";
  }

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    (void)EmitReadBarriersOnEncoder(comp_enc, impl_->barrier_tracker, ResourceDomain::kEdramBuffer,
                                    GpuStage::kDispatch, /*aliased_read=*/true);
  }

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
  [comp_tbl setAddress:impl_->edram_gpu_address atIndex:1];
  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:impl_->clear_pso];
  [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
                                        /*resource_aliased=*/true);
  }
  [comp_enc endEncoding];
  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->EndEncoder();
  }

  ++impl_->stats.clears_encoded;
  return true;
}

bool EdramRovEngine::EncodeRovResolveColorToGuest(const EdramRovColorResolveRequest& request) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }
  if (impl_->active_pass_open) {
    EndRovRenderPass();
  }

  const bool is_64bpp = IsColorRenderTargetFormat64Bpp(request.src_rt_format);
  const std::uint32_t dest_pitch =
      (request.dest_pitch_pixels != 0U) ? request.dest_pitch_pixels : request.rect_width;

  shaders::EdramRovColorResolveParams params{};
  params.edram_base = request.edram_base & (edram_tile_count - 1U);
  params.edram_pitch_tiles = EffectivePitchTiles(
      request.edram_pitch_tiles, request.rect_x + request.rect_width + request.subtile_offset_x,
      request.msaa_samples, is_64bpp);
  params.src_rt_format = static_cast<std::uint32_t>(request.src_rt_format);
  params.msaa_samples = static_cast<std::uint32_t>(request.msaa_samples);
  params.dest_base_bytes = request.dest_base_bytes & xello::memory::physical_address_mask;
  params.dest_pitch_pixels = dest_pitch;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.dest_offset_x = request.dest_offset_x;
  params.dest_offset_y = request.dest_offset_y;
  params.dest_format = static_cast<std::uint32_t>(request.dest_format);
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.exp_bias = request.exp_bias;
  params.flags =
      (request.dest_tiled ? shaders::k_edram_rov_resolve_flag_dest_tiled : 0U) |
      (request.dest_swap_rb ? shaders::k_edram_rov_resolve_flag_dest_swap_rb : 0U) |
      (request.src_pwl_gamma ? shaders::k_edram_rov_resolve_flag_src_pwl_gamma : 0U) |
      (request.dst_pwl_gamma ? shaders::k_edram_rov_resolve_flag_dst_pwl_gamma : 0U) |
      (request.clear_edram_after_resolve ? shaders::k_edram_rov_resolve_flag_clear_edram : 0U) |
      (request.signed_dest ? shaders::k_edram_rov_resolve_flag_signed_dest : 0U) |
      (request.edram_expand_32 ? shaders::k_edram_rov_resolve_flag_edram_expand_32 : 0U) |
      (request.raw_copy ? shaders::k_edram_rov_resolve_flag_raw_copy : 0U) |
      (request.integer_dest ? shaders::k_edram_rov_resolve_flag_integer_dest : 0U);
  params.clear_write_mask = request.clear_write_mask & 0xFU;
  params.subtile_offset_x = request.subtile_offset_x;
  params.subtile_offset_y = request.subtile_offset_y;
  params.clear_color = request.clear_color;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramRovColorResolveParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  if (impl_->context->IsCaptureActive()) {
    comp_enc.label = @"Xello-TierB-ROV-ResolveColor";
  }

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    (void)EmitReadBarriersOnEncoder(comp_enc, impl_->barrier_tracker, ResourceDomain::kEdramBuffer,
                                    GpuStage::kDispatch, /*aliased_read=*/true);
  }

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
  [comp_tbl setAddress:impl_->edram_gpu_address atIndex:1];
  [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:2];
  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:impl_->resolve_color_pso];
  [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                                        /*resource_aliased=*/true);
    if (request.clear_edram_after_resolve) {
      impl_->barrier_tracker->RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
                                          /*resource_aliased=*/true);
    }
  }
  [comp_enc endEncoding];
  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->EndEncoder();
  }

  const std::uint32_t bpp =
      request.raw_copy ? (is_64bpp ? 8U : 4U) : ColorFormatBytesPerPixel(request.dest_format);
  const std::uint32_t eff_p =
      request.dest_tiled ? xello::base::AlignUp(dest_pitch, 32U) : dest_pitch;
  const std::uint32_t eff_h =
      request.dest_tiled ? xello::base::AlignUp(request.dest_offset_y + request.rect_height, 32U)
                         : (request.dest_offset_y + request.rect_height);
  const std::uint32_t resolved_bytes = eff_p * eff_h * bpp;
  if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
    impl_->memory->dirty_tracker().MarkRangeDirty(params.dest_base_bytes, resolved_bytes);
  }
  if (impl_->texture_cache != nullptr) {
    impl_->texture_cache->MarkGpuWrittenRange(params.dest_base_bytes, resolved_bytes);
  }

  if (request.clear_edram_after_resolve && (request.clear_write_mask & 0xFU) == 0xFU &&
      request.rect_x == 0U && request.rect_y == 0U) {
    const std::uint32_t tile_w_px = EdramTileDimensions(request.msaa_samples, is_64bpp).width_px;
    const std::uint32_t pitch_px = params.edram_pitch_tiles * tile_w_px;
    if (xello::base::AlignUp(request.rect_width, tile_w_px) >= pitch_px) {
      const std::uint32_t ht = std::max<std::uint32_t>(
          1U, EdramSurfaceHeightTiles(request.rect_height, request.msaa_samples, is_64bpp));
      const std::uint32_t clear_tiles = params.edram_pitch_tiles * ht;
      const EdramTileTracker& tracker = impl_->tier_policy.tile_tracker();
      const TileOwnership& base_tile = tracker.tile(params.edram_base);
      std::uint32_t tracked_tiles = 0U;
      if (base_tile.role == TileRole::kColor32 || base_tile.role == TileRole::kColor64) {
        for (std::uint32_t i = 0U; i < edram_tile_count; ++i) {
          const TileOwnership& t = tracker.tile((params.edram_base + i) & (edram_tile_count - 1U));
          if (t.role != base_tile.role || t.owner_surface_hash != base_tile.owner_surface_hash) {
            break;
          }
          ++tracked_tiles;
        }
      }
      if (clear_tiles >= tracked_tiles) {
        impl_->tier_policy.NotifyClearTiles(params.edram_base, clear_tiles);
      }
    }
  }

  ++impl_->stats.color_resolves_encoded;
  return true;
}

bool EdramRovEngine::EncodeRovResolveDepthToGuest(const EdramRovDepthTransferRequest& request) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }
  if (impl_->active_pass_open) {
    EndRovRenderPass();
  }

  const std::uint32_t guest_pitch =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;

  shaders::EdramRovDepthTransferParams params{};
  params.edram_base = request.edram_base & (edram_tile_count - 1U);
  params.edram_pitch_tiles = EffectivePitchTiles(
      request.edram_pitch_tiles, request.rect_x + request.rect_width + request.subtile_offset_x,
      request.msaa_samples, false);
  params.msaa_samples = static_cast<std::uint32_t>(request.msaa_samples);
  params.depth_format = static_cast<std::uint32_t>(request.depth_format);
  params.guest_base_bytes = request.guest_base_bytes & xello::memory::physical_address_mask;
  params.guest_pitch_pixels = guest_pitch;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.flags =
      (request.guest_tiled ? shaders::k_edram_rov_depth_xfer_flag_guest_tiled : 0U) |
      (request.include_stencil ? shaders::k_edram_rov_depth_xfer_flag_include_stencil : 0U) |
      (request.clear_after_resolve ? shaders::k_edram_rov_depth_xfer_flag_clear_after_resolve : 0U);
  params.clear_depth_word = request.clear_depth_word;
  params.subtile_offset_x = request.subtile_offset_x;
  params.subtile_offset_y = request.subtile_offset_y;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramRovDepthTransferParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  if (impl_->context->IsCaptureActive()) {
    comp_enc.label = @"Xello-TierB-ROV-ResolveDepth";
  }

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    (void)EmitReadBarriersOnEncoder(comp_enc, impl_->barrier_tracker, ResourceDomain::kEdramBuffer,
                                    GpuStage::kDispatch, /*aliased_read=*/true);
  }

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
  [comp_tbl setAddress:impl_->edram_gpu_address atIndex:1];
  [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:2];
  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:impl_->resolve_depth_pso];
  [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                                        /*resource_aliased=*/true);
    if (request.clear_after_resolve) {
      impl_->barrier_tracker->RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
                                          /*resource_aliased=*/true);
    }
  }
  [comp_enc endEncoding];
  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->EndEncoder();
  }

  const std::uint32_t eff_p =
      request.guest_tiled ? xello::base::AlignUp(guest_pitch, 32U) : guest_pitch;
  const std::uint32_t eff_h =
      request.guest_tiled ? xello::base::AlignUp(request.guest_offset_y + request.rect_height, 32U)
                          : (request.guest_offset_y + request.rect_height);
  const std::uint32_t resolved_bytes = eff_p * eff_h * 4U;
  if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
    impl_->memory->dirty_tracker().MarkRangeDirty(params.guest_base_bytes, resolved_bytes);
  }
  if (impl_->texture_cache != nullptr) {
    impl_->texture_cache->MarkGpuWrittenRange(params.guest_base_bytes, resolved_bytes);
  }

  if (request.clear_after_resolve && request.rect_x == 0U && request.rect_y == 0U) {
    const std::uint32_t tile_w_px = EdramTileDimensions(request.msaa_samples, false).width_px;
    const std::uint32_t pitch_px = params.edram_pitch_tiles * tile_w_px;
    if (xello::base::AlignUp(request.rect_width, tile_w_px) >= pitch_px) {
      const std::uint32_t ht = std::max<std::uint32_t>(
          1U, EdramSurfaceHeightTiles(request.rect_height, request.msaa_samples, false));
      const std::uint32_t clear_tiles = params.edram_pitch_tiles * ht;
      const EdramTileTracker& tracker = impl_->tier_policy.tile_tracker();
      const TileOwnership& base_tile = tracker.tile(params.edram_base);
      std::uint32_t tracked_tiles = 0U;
      if (base_tile.role == TileRole::kDepthStencil) {
        for (std::uint32_t i = 0U; i < edram_tile_count; ++i) {
          const TileOwnership& t = tracker.tile((params.edram_base + i) & (edram_tile_count - 1U));
          if (t.role != TileRole::kDepthStencil ||
              t.owner_surface_hash != base_tile.owner_surface_hash) {
            break;
          }
          ++tracked_tiles;
        }
      }
      if (clear_tiles >= tracked_tiles) {
        impl_->tier_policy.NotifyClearTiles(params.edram_base, clear_tiles);
      }
    }
  }

  ++impl_->stats.depth_resolves_encoded;
  return true;
}

bool EdramRovEngine::EncodeRovUploadColorFromGuest(const EdramRovColorUploadRequest& request) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }
  if (impl_->active_pass_open) {
    EndRovRenderPass();
  }

  const bool is_64bpp = IsColorRenderTargetFormat64Bpp(request.dst_rt_format);
  const std::uint32_t guest_pitch =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;

  shaders::EdramRovColorUploadParams params{};
  params.edram_base = request.edram_base & (edram_tile_count - 1U);
  params.edram_pitch_tiles = EffectivePitchTiles(
      request.edram_pitch_tiles, request.rect_x + request.rect_width + request.subtile_offset_x,
      request.msaa_samples, is_64bpp);
  params.dst_rt_format = static_cast<std::uint32_t>(request.dst_rt_format);
  params.msaa_samples = static_cast<std::uint32_t>(request.msaa_samples);
  params.guest_base_bytes = request.guest_base_bytes & xello::memory::physical_address_mask;
  params.guest_pitch_pixels = guest_pitch;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.src_format = static_cast<std::uint32_t>(request.src_format);
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.flags =
      (request.guest_tiled ? shaders::k_edram_rov_upload_flag_guest_tiled : 0U) |
      (request.swap_rb ? shaders::k_edram_rov_upload_flag_swap_rb : 0U) |
      (request.raw_copy ? shaders::k_edram_rov_upload_flag_raw_copy : 0U) |
      (request.signed_src ? shaders::k_edram_rov_upload_flag_signed_src : 0U) |
      (request.write_all_msaa_samples ? shaders::k_edram_rov_upload_flag_all_msaa_samples : 0U);
  params.sample_index = request.sample_index;
  params.subtile_offset_x = request.subtile_offset_x;
  params.subtile_offset_y = request.subtile_offset_y;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramRovColorUploadParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  if (impl_->context->IsCaptureActive()) {
    comp_enc.label = @"Xello-TierB-ROV-UploadColor";
  }

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    (void)EmitReadBarriersOnEncoder(comp_enc, impl_->barrier_tracker, ResourceDomain::kGuestRam,
                                    GpuStage::kDispatch, /*aliased_read=*/true);
  }

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
  [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:1];
  [comp_tbl setAddress:impl_->edram_gpu_address atIndex:2];
  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:impl_->upload_color_pso];
  [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
                                        /*resource_aliased=*/true);
  }
  [comp_enc endEncoding];
  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->EndEncoder();
  }

  ++impl_->stats.color_uploads_encoded;
  return true;
}

bool EdramRovEngine::EncodeRovUploadDepthFromGuest(const EdramRovDepthTransferRequest& request) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }
  if (impl_->active_pass_open) {
    EndRovRenderPass();
  }

  const std::uint32_t guest_pitch =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;

  shaders::EdramRovDepthTransferParams params{};
  params.edram_base = request.edram_base & (edram_tile_count - 1U);
  params.edram_pitch_tiles = EffectivePitchTiles(
      request.edram_pitch_tiles, request.rect_x + request.rect_width + request.subtile_offset_x,
      request.msaa_samples, false);
  params.msaa_samples = static_cast<std::uint32_t>(request.msaa_samples);
  params.depth_format = static_cast<std::uint32_t>(request.depth_format);
  params.guest_base_bytes = request.guest_base_bytes & xello::memory::physical_address_mask;
  params.guest_pitch_pixels = guest_pitch;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.flags =
      (request.guest_tiled ? shaders::k_edram_rov_depth_xfer_flag_guest_tiled : 0U) |
      (request.include_stencil ? shaders::k_edram_rov_depth_xfer_flag_include_stencil : 0U) |
      (request.write_all_msaa_samples ? shaders::k_edram_rov_depth_xfer_flag_all_msaa_samples : 0U);
  params.subtile_offset_x = request.subtile_offset_x;
  params.subtile_offset_y = request.subtile_offset_y;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramRovDepthTransferParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }
  if (impl_->context->IsCaptureActive()) {
    comp_enc.label = @"Xello-TierB-ROV-UploadDepth";
  }

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    (void)EmitReadBarriersOnEncoder(comp_enc, impl_->barrier_tracker, ResourceDomain::kGuestRam,
                                    GpuStage::kDispatch, /*aliased_read=*/true);
  }

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
  [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:1];
  [comp_tbl setAddress:impl_->edram_gpu_address atIndex:2];
  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:impl_->upload_depth_pso];
  [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->RecordWrite(ResourceDomain::kEdramBuffer, GpuStage::kDispatch,
                                        /*resource_aliased=*/true);
  }
  [comp_enc endEncoding];
  if (impl_->barrier_tracker != nullptr) {
    impl_->barrier_tracker->EndEncoder();
  }

  ++impl_->stats.depth_uploads_encoded;
  return true;
}

BarrierRecord EdramRovEngine::RecordTierTransitionBarrier(EdramTier from_tier, EdramTier to_tier,
                                                          GpuStage producer_stage,
                                                          GpuStage consumer_stage) noexcept {
  if (producer_stage == GpuStage::kNone || consumer_stage == GpuStage::kNone) {
    return BarrierRecord{};
  }
  const ResourceDomain target_domain = (to_tier == EdramTier::kTierB_BitExactROV)
                                           ? ResourceDomain::kEdramBuffer
                                           : ResourceDomain::kRenderTarget;
  const ResourceDomain source_domain = (from_tier == EdramTier::kTierB_BitExactROV)
                                           ? ResourceDomain::kEdramBuffer
                                           : ResourceDomain::kRenderTarget;

  ++impl_->stats.tier_transition_barriers;

  if (impl_->barrier_tracker == nullptr) {
    return BarrierRecord{
        .kind = BarrierKind::kProducerQueue,
        .after_stages = producer_stage,
        .before_stages = consumer_stage,
        .visibility = BarrierVisibility::kDeviceAndAlias,
    };
  }

  // If an encoder is currently open, emit an explicit producer barrier with
  // MTL4VisibilityOptionDevice | MTL4VisibilityOptionResourceAlias directly on the encoder.
  if (impl_->active_pass_open && impl_->active_render_enc != nil) {
    impl_->barrier_tracker->RecordWrite(source_domain, producer_stage, /*resource_aliased=*/true);
    const BarrierRecord bar = impl_->barrier_tracker->PlanProducerBarrier(
        target_domain, producer_stage, consumer_stage, BarrierVisibility::kDeviceAndAlias);
    EmitBarrierOnEncoder(impl_->active_render_enc, bar);
    return bar;
  }

  // Between encoders: arm both source & target domains as aliased writes in Metal4BarrierTracker
  // so the next encoder's PlanReadBarrier emits MTL4VisibilityOptionDevice | ResourceAlias, and
  // return the exact consumer BarrierRecord for callers managing external encoders.
  impl_->barrier_tracker->RecordWrite(source_domain, producer_stage, /*resource_aliased=*/true);
  impl_->barrier_tracker->RecordWrite(target_domain, producer_stage, /*resource_aliased=*/true);
  if (impl_->barrier_tracker->active_encoder() != EncoderDomain::kNone) {
    return impl_->barrier_tracker->PlanProducerBarrier(
        target_domain, producer_stage, consumer_stage, BarrierVisibility::kDeviceAndAlias);
  }
  return BarrierRecord{
      .kind = BarrierKind::kConsumerQueue,
      .after_stages = producer_stage,
      .before_stages = consumer_stage,
      .visibility = BarrierVisibility::kDeviceAndAlias,
  };
}

EdramTierPolicy& EdramRovEngine::tier_policy() noexcept { return impl_->tier_policy; }

const EdramTierPolicy& EdramRovEngine::tier_policy() const noexcept { return impl_->tier_policy; }

EdramRovStats EdramRovEngine::Stats() const noexcept { return impl_->stats; }

void EdramRovEngine::ResetStats() noexcept { impl_->stats = EdramRovStats{}; }

}  // namespace xello::gpu::metal4
