// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "metal4_gs_internal.h"

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/common/edram_math.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace xello::gpu::metal4 {

namespace {

[[nodiscard]] std::array<float, 4U> UnpackClearColorArray(
    ColorRenderTargetFormat fmt, std::uint32_t rb_clear_color,
    std::uint32_t rb_clear_color_hi) noexcept {
  return UnpackEdramClearColor(fmt, rb_clear_color, rb_clear_color_hi);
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

[[nodiscard]] bool SurfaceHasTileConflictOnly(const EdramTileTracker& tracker,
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
    if (t.role != want_role || t.format_id != want_fmt || t.msaa_samples != surface.msaa_samples ||
        t.pitch_tiles != want_pitch) {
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
  } else if ((prim == PrimitiveType::kQuadList || prim == PrimitiveType::kTriangleFan) &&
             pts.size() == 4U) {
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

}  // namespace

bool IsDepthStencilActive(const RegisterFile& regs) noexcept {
  const EdramMode mode = regs.rb_mode_control().edram_mode();
  if (mode == EdramMode::kNop) {
    return false;
  }
  const RbDepthControl dc = regs.rb_depth_control();
  // On ATI Xenos / D3D9, D3DRS_ZWRITEENABLE defaults to 1 even when D3DRS_ZENABLE == 0;
  // depth testing and depth writes are both completely gated by z_enable().
  return dc.z_enable() || dc.stencil_enable() || (mode == EdramMode::kDepthOnly);
}

EdramTierDecision Metal4GraphicsSystem::Impl::BeginEdramPassTierLocked(
    const EdramPassDesc& pass_desc) noexcept {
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

void Metal4GraphicsSystem::Impl::ExpandEdramCanvasLocked(std::uint32_t target_w,
                                                         std::uint32_t target_h) {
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

void Metal4GraphicsSystem::Impl::MaybeGrowEdramCanvasForDrawLocked(const RegisterFile& regs) {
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

void Metal4GraphicsSystem::Impl::MaybeGrowEdramCanvasForResolveLocked(const ResolveInfo& info) {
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

bool Metal4GraphicsSystem::Impl::RenderPassConfigMatchesActive(
    const RegisterFile& regs, FastClearRemapMode fast_clear_remap) const noexcept {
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
  const std::uint8_t mask = EffectivePassColorMaskLocked(regs);
  const RbDepthInfo di = regs.rb_depth_info();
  const bool depth_active = IsDepthStencilActive(regs);

  // Never skip synthetic first-frame clear in harnesses that have not issued guest resolves.
  if (!has_seen_guest_resolve &&
      ((mask != 0U && !frame_cleared_color) || (depth_active && !frame_cleared_depth))) {
    return false;
  }

  RenderPassContinuationState active_state{};
  active_state.active_pass_is_rov = active_pass_is_rov;
  active_state.active_pass_depth_active = active_pass_depth_active;
  active_state.active_sample_count = active_edram_pass.sample_count;
  active_state.active_color_mask = active_edram_pass.color_target_mask;
  active_state.active_pitch_px = active_pass_pitch_px;
  active_state.active_edram_height = active_pass_edram_height;
  active_state.active_canvas_width = active_pass_canvas_width;
  active_state.active_canvas_height = active_pass_canvas_height;
  active_state.active_color_bases = active_pass_color_bases;
  active_state.active_color_formats = active_edram_pass.color_formats;
  active_state.active_depth_base = active_pass_depth_base;
  active_state.active_depth_format = active_edram_pass.depth_format;

  const bool rov_enabled = config.enable_tier_b_rov && edram_rov_engine.IsInitialized();

  RenderPassContinuationRequest req{};
  req.is_fast_clear_remap = (fast_clear_remap != FastClearRemapMode::kNone);
  req.has_active_ps = (active_ps_hash != 0U);
  req.depth_active = depth_active;
  req.dual_source_mrt_conflict = !active_pass_is_rov && AnalyzeDualSourceState(regs).mrt_conflict;
  req.rov_enabled = rov_enabled;
  req.req_samples = EdramManager::MsaaSampleCount(eff_msaa);
  req.color_mask = mask;
  req.eff_pitch_px = eff_pitch;
  req.eff_edram_height = eff_edram_h;
  req.req_canvas_width = std::max(rt_width, std::min(edram_rt_width, eff_pitch));
  req.req_canvas_height = std::max(rt_height, std::min(edram_rt_height, eff_edram_h));
  req.depth_base = di.depth_base();
  req.depth_format = di.depth_format();
  req.mode_override = rov_enabled ? GetFastEdramModeOverride() : EdramModeOverride::kAuto;

  EdramPassDesc incoming_desc{};
  const bool has_any_pending_clears =
      !pending_color_clears.empty() || !pending_depth_clears.empty();
  const auto surface_conflicts_pending_clear = [&](const EdramSurfaceDesc& sd) noexcept -> bool {
    if (!has_any_pending_clears || !sd.active) {
      return false;
    }
    // Match EnsureRenderEncoderLocked's exact-base clear consumption (`find(edram_base)`): breaking
    // the open encoder for a non-matching base whose conservative tile span happens to overlap
    // would leave the pending clear unconsumed and thrash encoder creation on every single draw.
    return pending_color_clears.contains(sd.edram_base) ||
           pending_depth_clears.contains(sd.edram_base);
  };

  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((mask & (1U << i)) != 0U) {
      const RbColorInfo ci = regs.rb_color_info(i);
      req.color_bases[i] = ci.color_base();
      req.color_formats[i] = ci.color_format();
      incoming_desc.color_targets[i] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = false,
          .edram_base = ci.color_base(),
          .pitch_pixels = eff_pitch,
          .height_pixels = eff_edram_h,
          .msaa_samples = eff_msaa,
          .color_format = ci.color_format(),
      };
      if (surface_conflicts_pending_clear(incoming_desc.color_targets[i])) {
        req.has_pending_clear_conflict = true;
      }
      if (active_pass_is_rov && !req.has_rov_in_pass_layout_alias) {
        const RovInPassSurfaceSpan span = MakeRovInPassSurfaceSpan(incoming_desc.color_targets[i]);
        if (RovSpansAliasWithDifferentMapping(active_rov_written_spans, span)) {
          req.has_rov_in_pass_layout_alias = true;
        }
      }
    }
  }
  if (depth_active) {
    incoming_desc.depth_target = EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = false,
        .edram_base = di.depth_base(),
        .pitch_pixels = eff_pitch,
        .height_pixels = eff_edram_h,
        .msaa_samples = eff_msaa,
        .depth_format = di.depth_format(),
    };
    if (surface_conflicts_pending_clear(incoming_desc.depth_target)) {
      req.has_pending_clear_conflict = true;
    }
    if (active_pass_is_rov && !req.has_rov_in_pass_layout_alias) {
      const RovInPassSurfaceSpan span = MakeRovInPassSurfaceSpan(incoming_desc.depth_target);
      if (RovSpansAliasWithDifferentMapping(active_rov_written_spans, span)) {
        req.has_rov_in_pass_layout_alias = true;
      }
    }
  }
  if (active_pass_is_rov && !req.has_pending_clear_conflict && !req.has_rov_in_pass_layout_alias) {
    req.has_overlapping_live_tier_a = edram_manager.HasOverlappingLiveTierASurfaces(incoming_desc);
  }
  return CanContinueActiveRenderPass(active_state, req);
}

void Metal4GraphicsSystem::Impl::UpdateContinuedRovEncoderStateLocked(
    const RegisterFile& regs, FastClearRemapMode fast_clear_remap) {
  if (!active_pass_is_rov) {
    return;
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
  const std::uint8_t mask = EffectivePassColorMaskLocked(regs);
  const RbDepthInfo di = regs.rb_depth_info();
  const bool depth_active = IsDepthStencilActive(regs);

  bool changed = (eff_pitch != active_pass_pitch_px) || (eff_edram_h > active_pass_edram_height) ||
                 (mask != active_edram_pass.color_target_mask) ||
                 (depth_active != active_pass_depth_active);
  if (!changed) {
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((mask & (1U << i)) != 0U) {
        const RbColorInfo ci = regs.rb_color_info(i);
        if (ci.color_base() != active_pass_color_bases[i] ||
            ci.color_format() != active_edram_pass.color_formats[i]) {
          changed = true;
          break;
        }
      }
    }
  }
  if (!changed && depth_active &&
      (di.depth_base() != active_pass_depth_base ||
       di.depth_format() != active_edram_pass.depth_format)) {
    changed = true;
  }
  if (!changed) {
    return;
  }

  auto record_span_unique = [&](const RovInPassSurfaceSpan& span) {
    if (span.tile_count == 0U) {
      return;
    }
    for (RovInPassSurfaceSpan& existing : active_rov_written_spans) {
      if (existing.SamePixelMapping(span)) {
        existing.tile_count = std::max(existing.tile_count, span.tile_count);
        return;
      }
    }
    active_rov_written_spans.push_back(span);
  };

  EdramPassDesc incoming_desc{};
  active_edram_pass.color_target_mask = mask;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((mask & (1U << i)) != 0U) {
      const RbColorInfo ci = regs.rb_color_info(i);
      active_pass_color_bases[i] = ci.color_base();
      active_edram_pass.color_formats[i] = ci.color_format();
      incoming_desc.color_targets[i] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = false,
          .edram_base = ci.color_base(),
          .pitch_pixels = eff_pitch,
          .height_pixels = eff_edram_h,
          .msaa_samples = eff_msaa,
          .color_format = ci.color_format(),
      };
      record_span_unique(MakeRovInPassSurfaceSpan(incoming_desc.color_targets[i]));
    }
  }
  active_pass_depth_active = depth_active;
  if (depth_active) {
    active_pass_depth_base = di.depth_base();
    active_edram_pass.depth_format = di.depth_format();
    incoming_desc.depth_target = EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = false,
        .edram_base = di.depth_base(),
        .pitch_pixels = eff_pitch,
        .height_pixels = eff_edram_h,
        .msaa_samples = eff_msaa,
        .depth_format = di.depth_format(),
    };
    record_span_unique(MakeRovInPassSurfaceSpan(incoming_desc.depth_target));
  }
  active_pass_pitch_px = eff_pitch;
  active_pass_edram_height = std::max(active_pass_edram_height, eff_edram_h);
  if (mask != 0U) {
    frame_cleared_color = true;
  }
  if (depth_active) {
    frame_cleared_depth = true;
  }

  edram_manager.RecordInPassRovSurfaceUsage(incoming_desc);
  SyncTierPolicyStatsLocked();
}

// Opens a lightweight attachmentless Metal 4.1 render encoder for pure vertex-only memexport
// draws (EdramMode::kNop or RB_COLOR_MASK == 0 && !IsDepthStencilActive) so they execute without
// touching EdramManager, poisoning EdramTileTracker, or consuming pending eDRAM clears.
bool Metal4GraphicsSystem::Impl::EnsureAttachmentlessMemexportEncoderLocked() {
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

namespace testing {
[[nodiscard]] FullSurfaceOverwriteKind DetectXenosFullSurfaceOverwriteWithMask(
    const DrawCallInfo* info, const RegisterFile& regs, std::uint32_t rt_width,
    std::uint32_t rt_height, MsaaSamples eff_msaa, std::uint32_t eff_pitch_px,
    std::uint32_t eff_edram_h, FastClearRemapMode fast_clear_remap, bool ps_uses_kill,
    const xello::memory::Memory* memory, std::uint32_t vfetch_slot,
    std::uint32_t vfetch_stride_dwords, std::uint32_t vfetch_offset_dwords,
    std::uint8_t active_color_mask) noexcept;
}  // namespace testing

bool Metal4GraphicsSystem::Impl::EnsureRenderEncoderLocked(const RegisterFile& regs,
                                                           bool force_tier_a,
                                                           FastClearRemapMode fast_clear_remap,
                                                           const DrawCallInfo* draw_info) {
  if (!EnsureFrameActiveLocked()) {
    return false;
  }

  if (active_render_encoder != nil) {
    if ((!force_tier_a || !active_pass_is_rov) &&
        RenderPassConfigMatchesActive(regs, fast_clear_remap)) {
      if (active_pass_is_rov) {
        UpdateContinuedRovEncoderStateLocked(regs, fast_clear_remap);
      }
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
              creq.rect_height =
                  std::max(1U, std::min(edram_rt_height, std::max(eff_edram_h, pcc.height_pixels)));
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
  const FullSurfaceOverwriteKind overwrite_kind = testing::DetectXenosFullSurfaceOverwriteWithMask(
      draw_info, regs, edram_rt_width, edram_rt_height, msaa, pitch_px, eff_edram_h,
      fast_clear_remap, active_ps_uses_kill, memory, vfetch_slot, vfetch_stride_dw,
      vfetch_offset_dw, color_mask);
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
  const bool full_stencil_overwrite =
      dc.stencil_enable() && (dc.stencil_func() == CompareFunction::kAlways) &&
      (dc.stencil_zpass() == StencilOp::kReplace) &&
      (regs.rb_stencil_ref_mask().stencil_write_mask() == 0xFFU) &&
      (!dc.backface_enable() || (dc.stencil_func_bf() == CompareFunction::kAlways &&
                                 dc.stencil_zpass_bf() == StencilOp::kReplace &&
                                 regs.rb_stencil_ref_mask_bf().stencil_write_mask() == 0xFFU));
  const bool depth_can_clear_via_postfx =
      (overwrite_kind == FullSurfaceOverwriteKind::kOpaqueFullscreenPostFx) &&
      ((full_stencil_overwrite && SurfaceHasConflictingOrRovTiles(tracker, depth_clear_desc)) ||
       (!dc.stencil_enable() && SurfaceHasTileConflictOnly(tracker, depth_clear_desc)));
  const bool overwrite_allowed_for_depth =
      !depth_aliases_live_color &&
      (((overwrite_kind == FullSurfaceOverwriteKind::kScreenSpaceClear) &&
        (height_tile_aligned || SurfaceHasConflictingOrRovTiles(tracker, depth_clear_desc))) ||
       depth_can_clear_via_postfx);
  const bool fc_overwrites_depth =
      overwrite_allowed_for_depth && depth_active && dc.z_enable() && dc.z_write_enable() &&
      (dc.z_func() == CompareFunction::kAlways) && (!dc.stencil_enable() || full_stencil_overwrite);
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
    if (active_rov_written_spans.capacity() < 16U) {
      active_rov_written_spans.reserve(16U);
    }
    active_rov_written_spans.clear();
    for (const auto& ct : pass_req.pass_desc.color_targets) {
      if (ct.active) {
        const RovInPassSurfaceSpan span = MakeRovInPassSurfaceSpan(ct);
        if (span.tile_count > 0U) {
          active_rov_written_spans.push_back(span);
        }
      }
    }
    if (pass_req.pass_desc.depth_target.active) {
      const RovInPassSurfaceSpan span = MakeRovInPassSurfaceSpan(pass_req.pass_desc.depth_target);
      if (span.tile_count > 0U) {
        active_rov_written_spans.push_back(span);
      }
    }
    (void)EmitReadBarriersOnEncoder(active_render_encoder, &barrier_tracker,
                                    ResourceDomain::kEdramBuffer, GpuStage::kFragment,
                                    /*aliased_read=*/true);
  } else {
    active_rov_written_spans.clear();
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
    const bool want_bounds = depth_active && (depth_bounds_min > 0.0F || depth_bounds_max < 1.0F);
    if (want_bounds) {
      ApplyEdramDepthBounds(edram_manager, active_render_encoder, depth_bounds_min,
                            depth_bounds_max);
    }
    last_depth_bounds_enabled = want_bounds;
  } else {
    last_depth_bounds_enabled = false;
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
bool Metal4GraphicsSystem::Impl::ReopenTierARenderEncoderForResolveLocked(const ResolveInfo& info) {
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

namespace {

[[nodiscard]] FullSurfaceOverwriteKind DetectXenosFullSurfaceOverwriteImpl(
    const DrawCallInfo* info, const RegisterFile& regs, std::uint32_t rt_width,
    std::uint32_t rt_height, MsaaSamples eff_msaa, std::uint32_t eff_pitch_px,
    std::uint32_t eff_edram_h, FastClearRemapMode fast_clear_remap, bool ps_uses_kill,
    const xello::memory::Memory* memory, std::uint32_t vfetch_slot,
    std::uint32_t vfetch_stride_dwords, std::uint32_t vfetch_offset_dwords,
    std::uint8_t active_color_mask) noexcept {
  if (eff_pitch_px == 0U || eff_edram_h == 0U || rt_width == 0U || rt_height == 0U) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
  if (edram_mode == EdramMode::kNop) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const RbColorControl cc = regs.rb_color_control();
  const PaSuScModeCntl su_mode = regs.pa_su_sc_mode_cntl();
  if ((edram_mode != EdramMode::kDepthOnly &&
       (cc.alpha_test_enable() || cc.alpha_to_mask_enable())) ||
      su_mode.cull_mode() == CullMode::kFrontAndBack) {
    return FullSurfaceOverwriteKind::kNone;
  }

  bool sc_empty = false;
  const MTLScissorRect sc = ComputeScissorRect(regs, rt_width, rt_height, &sc_empty);
  if (sc_empty || sc.x != 0U || sc.y != 0U) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const PaClVteCntl vte = regs.pa_cl_vte_cntl();
  const RbDepthControl dc = regs.rb_depth_control();
  const bool depth_active = IsDepthStencilActive(regs);
  const RbColorMask cm = regs.rb_color_mask();
  bool any_enabled_rt = false;
  bool any_32bpp_rt = false;
  bool any_64bpp_rt = false;
  bool all_enabled_rts_opaque_full_write = false;
  if (edram_mode != EdramMode::kDepthOnly) {
    bool all_ok = true;
    for (std::uint32_t rt = 0U; rt < 4U; ++rt) {
      if ((active_color_mask & (1U << rt)) == 0U) {
        continue;
      }
      const std::uint8_t wm = cm.write_mask(rt);
      if (wm == 0U) {
        continue;
      }
      any_enabled_rt = true;
      if (IsColorRenderTargetFormat64Bpp(regs.rb_color_info(rt).color_format())) {
        any_64bpp_rt = true;
      } else {
        any_32bpp_rt = true;
      }
      const RbBlendControl bc = regs.rb_blend_control(rt);
      if (wm != 0xFU || (bc.raw != 0U && bc.IsBlendEnabled())) {
        all_ok = false;
        break;
      }
    }
    all_enabled_rts_opaque_full_write = any_enabled_rt && all_ok;
  }

  // Xenos pads surface_pitch up to tile-width multiples (80 px @ 1x/2x 32-bpp, 40 px @ 4x 32-bpp
  // or 1x/2x 64-bpp, 20 px @ 4x 64-bpp), so logical targets like 768x768 (pitch=800),
  // 1024x1024 (pitch=1040), and 1152x640 (pitch=1200) align cleanly via AlignUp(w, tile_w_px).
  const bool pure_64bpp_surface =
      (edram_mode != EdramMode::kDepthOnly) && any_64bpp_rt && !any_32bpp_rt && !depth_active;
  const std::uint32_t tile_w_px = EdramTileDimensions(eff_msaa, pure_64bpp_surface).width_px;

  const double wx = su_mode.vtx_window_offset_enable()
                        ? static_cast<double>(regs.pa_sc_window_offset().window_x_offset())
                        : 0.0;
  const double wy = su_mode.vtx_window_offset_enable()
                        ? static_cast<double>(regs.pa_sc_window_offset().window_y_offset())
                        : 0.0;

  // Pre-transformed screen-space draws (`vtx_xy_fmt == 1 && !vport_{x,y}_scale_ena`) bypass
  // PA_CL_VPORT_{X,Y}SCALE/OFFSET in Xenos hardware, so do not reject them on stale viewport regs
  // when scissor + verified screen-space vertices cover the full target.
  const bool screen_space_bypass =
      vte.vtx_xy_fmt() && !vte.vport_x_scale_ena() && !vte.vport_y_scale_ena();
  const ViewportState vp = regs.GetViewport();
  const float vp_w_f = std::abs(vp.x_scale) * 2.0F;
  const float vp_h_f = std::abs(vp.y_scale) * 2.0F;
  const bool vp_finite = std::isfinite(vp_w_f) && std::isfinite(vp_h_f) &&
                         std::isfinite(vp.x_offset) && std::isfinite(vp.y_offset) &&
                         vp_w_f >= 16.0F && vp_h_f >= 16.0F;
  std::uint32_t req_w = 0U;
  const std::uint32_t req_h = std::min(rt_height, eff_edram_h);
  if (vp_finite) {
    const auto vp_w = static_cast<std::uint32_t>(std::lround(vp_w_f));
    const auto vp_h = static_cast<std::uint32_t>(std::lround(vp_h_f));
    const double vp_left =
        (static_cast<double>(vp.x_offset) + wx) - static_cast<double>(std::abs(vp.x_scale));
    const double vp_top =
        (static_cast<double>(vp.y_offset) + wy) - static_cast<double>(std::abs(vp.y_scale));
    const bool vp_covers_target = (vp_left <= 0.5) && (vp_top <= 0.5) &&
                                  (xello::base::AlignUp(vp_w, tile_w_px) >= eff_pitch_px) &&
                                  (vp_h >= eff_edram_h);
    if (vp_covers_target) {
      req_w = std::min(rt_width, vp_w);
    } else if (!screen_space_bypass) {
      return FullSurfaceOverwriteKind::kNone;
    }
  } else if (!screen_space_bypass) {
    return FullSurfaceOverwriteKind::kNone;
  }

  if (req_w == 0U) {
    // Screen-space viewport bypass fallback: require scissor to cover the tile-aligned surface.
    if (xello::base::AlignUp(static_cast<std::uint32_t>(sc.width), tile_w_px) < eff_pitch_px ||
        sc.height < req_h) {
      return FullSurfaceOverwriteKind::kNone;
    }
    req_w = std::min<std::uint32_t>({rt_width, static_cast<std::uint32_t>(sc.width), eff_pitch_px});
  }
  if (sc.width < req_w || sc.height < req_h) {
    return FullSurfaceOverwriteKind::kNone;
  }

  const bool z_always_pass = !dc.z_enable() || (dc.z_func() == CompareFunction::kAlways);
  const bool st_always_pass =
      !dc.stencil_enable() ||
      (dc.stencil_func() == CompareFunction::kAlways &&
       (!dc.backface_enable() || dc.stencil_func_bf() == CompareFunction::kAlways));
  const bool depth_full_write =
      depth_active && dc.z_enable() && dc.z_write_enable() && z_always_pass && st_always_pass &&
      (!dc.stencil_enable() ||
       (dc.stencil_zpass() == StencilOp::kReplace &&
        regs.rb_stencil_ref_mask().stencil_write_mask() == 0xFFU &&
        (!dc.backface_enable() || (dc.stencil_zpass_bf() == StencilOp::kReplace &&
                                   regs.rb_stencil_ref_mask_bf().stencil_write_mask() == 0xFFU))));
  const float half_px =
      (regs.pa_su_vtx_cntl().is_d3d_pixel_center() && GetConfiguredHalfPixelOffset()) ? 0.5F : 0.0F;

  // Case 1 & 2: Authentic Xenos 4x-MSAA remapped fast-clear OR 1x/2x-MSAA full-surface
  // screen-space kRectangleList clear.
  const bool is_1x2x_screen_rect_clear = (fast_clear_remap == FastClearRemapMode::kNone) &&
                                         (info != nullptr) &&
                                         (info->primitive_type == PrimitiveType::kRectangleList) &&
                                         (info->index_count == 3U) && screen_space_bypass;
  if (fast_clear_remap != FastClearRemapMode::kNone || is_1x2x_screen_rect_clear) {
    if ((is_1x2x_screen_rect_clear && ps_uses_kill) ||
        (!all_enabled_rts_opaque_full_write && !depth_full_write)) {
      return FullSurfaceOverwriteKind::kNone;
    }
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

  // Case 3: Fullscreen opaque post-FX or NDC fullscreen clear (all enabled RTs opaque full-write
  // or full depth+stencil write, unconditional z/stencil pass, no PS kill/discard, verified 100%
  // NDC or screen-space vertex coverage).
  if (info == nullptr || memory == nullptr || !memory->IsInitialized() || ps_uses_kill ||
      !z_always_pass || !st_always_pass ||
      (!all_enabled_rts_opaque_full_write && !depth_full_write)) {
    return FullSurfaceOverwriteKind::kNone;
  }
  const bool eligible_postfx_prim =
      (info->primitive_type == PrimitiveType::kTriangleStrip && info->index_count == 4U) ||
      (info->primitive_type == PrimitiveType::kQuadList && info->index_count == 4U) ||
      (info->primitive_type == PrimitiveType::kTriangleFan && info->index_count == 4U) ||
      (info->primitive_type == PrimitiveType::kRectangleList && info->index_count == 3U) ||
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

}  // namespace

FullSurfaceOverwriteKind DetectXenosFullSurfaceOverwrite(
    const DrawCallInfo* info, const RegisterFile& regs, std::uint32_t rt_width,
    std::uint32_t rt_height, MsaaSamples eff_msaa, std::uint32_t eff_pitch_px,
    std::uint32_t eff_edram_h, FastClearRemapMode fast_clear_remap, bool ps_uses_kill,
    const xello::memory::Memory* memory, std::uint32_t vfetch_slot,
    std::uint32_t vfetch_stride_dwords, std::uint32_t vfetch_offset_dwords) noexcept {
  return DetectXenosFullSurfaceOverwriteImpl(
      info, regs, rt_width, rt_height, eff_msaa, eff_pitch_px, eff_edram_h, fast_clear_remap,
      ps_uses_kill, memory, vfetch_slot, vfetch_stride_dwords, vfetch_offset_dwords, 0xFU);
}

namespace testing {

FullSurfaceOverwriteKind DetectXenosFullSurfaceOverwriteWithMask(
    const DrawCallInfo* info, const RegisterFile& regs, std::uint32_t rt_width,
    std::uint32_t rt_height, MsaaSamples eff_msaa, std::uint32_t eff_pitch_px,
    std::uint32_t eff_edram_h, FastClearRemapMode fast_clear_remap, bool ps_uses_kill,
    const xello::memory::Memory* memory, std::uint32_t vfetch_slot,
    std::uint32_t vfetch_stride_dwords, std::uint32_t vfetch_offset_dwords,
    std::uint8_t active_color_mask) noexcept {
  return DetectXenosFullSurfaceOverwriteImpl(
      info, regs, rt_width, rt_height, eff_msaa, eff_pitch_px, eff_edram_h, fast_clear_remap,
      ps_uses_kill, memory, vfetch_slot, vfetch_stride_dwords, vfetch_offset_dwords,
      active_color_mask);
}

}  // namespace testing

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
    bool active_enc_owns_src =
        (impl_->active_render_encoder != nil) && !impl_->active_pass_is_attachmentless_memexport &&
        (info.is_depth_source()
             ? (impl_->active_pass_depth_active && impl_->active_pass_depth_base == src_base)
             : (((impl_->active_edram_pass.color_target_mask & (1U << resolve_rt_idx)) != 0U) &&
                (impl_->active_pass_color_bases[resolve_rt_idx] == src_base)));
    if (!active_enc_owns_src && impl_->active_render_encoder != nil && impl_->active_pass_is_rov) {
      const std::uint32_t masked_src_base = src_base & (edram_tile_count - 1U);
      for (const RovInPassSurfaceSpan& sp : impl_->active_rov_written_spans) {
        if (sp.edram_base == masked_src_base ||
            (((masked_src_base - sp.edram_base) & (edram_tile_count - 1U)) < sp.tile_count)) {
          active_enc_owns_src = true;
          break;
        }
      }
    }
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

    auto is_full_color_rect = [&](std::uint32_t rx, std::uint32_t ry, std::uint32_t rw,
                                  std::uint32_t rh,
                                  std::uint8_t clear_write_mask) noexcept -> bool {
      if (rx != 0U || ry != 0U || rw == 0U || rh == 0U || (clear_write_mask & 0xFU) != 0xFU) {
        return false;
      }
      const std::uint32_t color_base = info.source_color_info.color_base();
      const bool is_64bpp = IsColorRenderTargetFormat64Bpp(info.source_color_info.color_format());
      const std::uint32_t tile_w_px = EdramTileDimensions(src_msaa, is_64bpp).width_px;
      const bool width_covers = (src_pitch <= impl_->edram_rt_width)
                                    ? (xello::base::AlignUp(rw, tile_w_px) >= src_pitch)
                                    : (rw >= impl_->edram_rt_width);
      if (!width_covers) {
        return false;
      }
      const std::uint32_t live_h = impl_->edram_manager.LiveTierASurfaceHeight(
          color_base, /*is_depth=*/false, src_pitch, src_msaa);
      if (live_h != 0U) {
        return rh >= live_h;
      }
      const EdramTileTracker& tracker = impl_->edram_manager.tier_policy().tile_tracker();
      const std::uint32_t base_idx = color_base & (edram_tile_count - 1U);
      const TileOwnership& base_tile = tracker.tile(base_idx);
      if (base_tile.role == TileRole::kColor32 || base_tile.role == TileRole::kColor64) {
        std::uint32_t tracked_tiles = 0U;
        for (std::uint32_t i = 0U; i < edram_tile_count; ++i) {
          const TileOwnership& t = tracker.tile((base_idx + i) & (edram_tile_count - 1U));
          if (t.role != base_tile.role || t.owner_surface_hash != base_tile.owner_surface_hash) {
            break;
          }
          ++tracked_tiles;
        }
        const std::uint32_t clear_tiles = EdramSurfacePitchTiles(src_pitch, src_msaa, is_64bpp) *
                                          EdramSurfaceHeightTiles(rh, src_msaa, is_64bpp);
        return clear_tiles >= tracked_tiles;
      }
      if (base_tile.role == TileRole::kFree) {
        return true;
      }
      const std::uint32_t target_h =
          (((impl_->active_edram_pass.color_target_mask & (1U << resolve_rt_idx)) != 0U) &&
           impl_->active_pass_color_bases[resolve_rt_idx] == color_base &&
           impl_->active_pass_edram_height != 0U)
              ? impl_->active_pass_edram_height
              : std::min(impl_->rt_height, impl_->edram_rt_height);
      return rh >= target_h;
    };

    const std::uint32_t raw_clear_mask = info.copy_control.clear_mask();
    const std::uint8_t resolve_clear_write_mask =
        (raw_clear_mask != 0U) ? static_cast<std::uint8_t>(raw_clear_mask) : 0xFU;

    auto is_full_depth_rect = [&](std::uint32_t rx, std::uint32_t ry, std::uint32_t rw,
                                  std::uint32_t rh) noexcept -> bool {
      if (rx != 0U || ry != 0U || rw == 0U || rh == 0U) {
        return false;
      }
      const std::uint32_t depth_base = info.source_depth_info.depth_base();
      // Xenos aligns surface_pitch up to tile-width multiples (80 px @ 1x/2x, 40 px @ 4x), so
      // 256/512/768/1024-wide depth targets cover their full tile width when aligned up.
      const std::uint32_t tile_w_px = (src_msaa == MsaaSamples::k4X) ? 40U : 80U;
      const bool width_covers = (src_pitch <= impl_->edram_rt_width)
                                    ? (xello::base::AlignUp(rw, tile_w_px) >= src_pitch)
                                    : (rw >= impl_->edram_rt_width);
      if (!width_covers) {
        return false;
      }
      const std::uint32_t live_h = impl_->edram_manager.LiveTierASurfaceHeight(
          depth_base, /*is_depth=*/true, src_pitch, src_msaa);
      if (live_h != 0U) {
        return rh >= live_h;
      }
      const EdramTileTracker& tracker = impl_->edram_manager.tier_policy().tile_tracker();
      const std::uint32_t base_idx = depth_base & (edram_tile_count - 1U);
      const TileOwnership& base_tile = tracker.tile(base_idx);
      if (base_tile.role == TileRole::kDepthStencil) {
        std::uint32_t tracked_tiles = 0U;
        for (std::uint32_t i = 0U; i < edram_tile_count; ++i) {
          const TileOwnership& t = tracker.tile((base_idx + i) & (edram_tile_count - 1U));
          if (t.role != TileRole::kDepthStencil ||
              t.owner_surface_hash != base_tile.owner_surface_hash) {
            break;
          }
          ++tracked_tiles;
        }
        const std::uint32_t clear_tiles = EdramSurfacePitchTiles(src_pitch, src_msaa, false) *
                                          EdramSurfaceHeightTiles(rh, src_msaa, false);
        return clear_tiles >= tracked_tiles;
      }
      if (base_tile.role == TileRole::kFree) {
        return true;
      }
      const std::uint32_t target_h =
          (impl_->active_pass_depth_active && impl_->active_pass_depth_base == depth_base &&
           impl_->active_pass_edram_height != 0U)
              ? impl_->active_pass_edram_height
              : std::min(impl_->rt_height, impl_->edram_rt_height);
      return rh >= target_h;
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
        clr.color_write_mask = resolve_clear_write_mask;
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

    auto encode_tier_a_subrect_color_clear = [&](std::uint32_t rx, std::uint32_t ry,
                                                 std::uint32_t rw, std::uint32_t rh) {
      if (impl_->edram_rov_engine.IsInitialized() && impl_->EnsureFrameActiveLocked()) {
        (void)impl_->edram_manager.MaterializeLiveTierAToRovForResolve();
        encode_rov_clear_rect(/*clear_c=*/true, /*clear_d=*/false, rx, ry, rw, rh);
        const std::uint32_t base_idx =
            info.source_color_info.color_base() & (edram_tile_count - 1U);
        if (impl_->edram_manager.tier_policy().tile_tracker().tile(base_idx).resident_tier !=
            EdramTier::kTierB_BitExactROV) {
          EdramPassDesc p{};
          p.color_targets[0] = make_color_surf(std::max(1U, ry + rh));
          impl_->edram_manager.RecordInPassRovSurfaceUsage(p);
        }
      }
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
        if (is_full_color_rect(creq.rect_x, creq.rect_y, creq.rect_width, creq.rect_height,
                               creq.clear_write_mask)) {
          notify_clear_surface(make_color_surf(eff_h));
          queue_color_clear(/*already_in_rov=*/was_rov && impl_->edram_rov_engine.IsInitialized(),
                            eff_h);
        } else if (!was_rov) {
          encode_tier_a_subrect_color_clear(creq.rect_x, creq.rect_y, creq.rect_width,
                                            creq.rect_height);
        }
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
      const std::uint32_t raw_dest_phys =
          info.copy_dest_base_phys & xello::memory::physical_address_mask;
      const bool is_gpu_consumed_rt =
          (dest_base_bytes != 0U &&
           (impl_->gpu_sampled_resolve_targets.contains(dest_base_bytes) ||
            impl_->gpu_sampled_resolve_targets.contains(dest_base_bytes & 0xFFFFF000U))) ||
          (raw_dest_phys != 0U &&
           (impl_->gpu_sampled_resolve_targets.contains(raw_dest_phys) ||
            impl_->gpu_sampled_resolve_targets.contains(raw_dest_phys & 0xFFFFF000U))) ||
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
            if (is_full_color_rect(dreq.rect_x, dreq.rect_y, dreq.rect_width, dreq.rect_height,
                                   resolve_clear_write_mask)) {
              notify_clear_surface(make_color_surf(eff_h));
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
            if (is_full_color_rect(creq.rect_x, creq.rect_y, creq.rect_width, creq.rect_height,
                                   creq.clear_write_mask)) {
              notify_clear_surface(make_color_surf(eff_h));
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
          if (is_full_color_rect(creq.rect_x, creq.rect_y, creq.rect_width, creq.rect_height,
                                 creq.clear_write_mask)) {
            notify_clear_surface(make_color_surf(eff_h));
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
        const bool full_depth_clear_pre =
            do_depth_clear &&
            is_full_depth_rect(dreq.rect_x, dreq.rect_y, dreq.rect_width, dreq.rect_height);
        EdramDepthTransferRequest resolve_dreq = dreq;
        if (full_depth_clear_pre) {
          // OnResolve queues a full-surface deferred MTLLoadActionClear right below; skip the
          // redundant GPU sub-rect depth-clear render pass inside ResolveDepthToGuestRam.
          resolve_dreq.clear_after_resolve = false;
        }
        dispatched =
            impl_->edram_manager.ResolveDepthToGuestRam(resolve_dreq, &impl_->barrier_tracker);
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
        if (is_full_color_rect(dreq.rect_x, dreq.rect_y, dreq.rect_width, dreq.rect_height,
                               resolve_clear_write_mask)) {
          notify_clear_surface(make_color_surf(eff_h));
          queue_color_clear(/*already_in_rov=*/false, eff_h);
        } else {
          encode_tier_a_subrect_color_clear(dreq.rect_x, dreq.rect_y, dreq.rect_width,
                                            dreq.rect_height);
        }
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
          !impl_->active_pass_is_attachmentless_memexport && !impl_->active_pass_is_rov &&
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
      if (is_full_color_rect(creq.rect_x, creq.rect_y, creq.rect_width, creq.rect_height,
                             creq.clear_write_mask)) {
        notify_clear_surface(make_color_surf(eff_h));
        queue_color_clear(/*already_in_rov=*/false, eff_h);
      } else if (!resolved_in_tile) {
        // Sub-rect clear-only resolve (e.g. CopyCommand::kNull): preserve surrounding pixels while
        // honoring the bounded color clear + clear_write_mask via ROV materialization.
        encode_tier_a_subrect_color_clear(creq.rect_x, creq.rect_y, creq.rect_width,
                                          creq.rect_height);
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

}  // namespace xello::gpu::metal4
