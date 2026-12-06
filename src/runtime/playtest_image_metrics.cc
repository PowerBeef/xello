// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "playtest_internal.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xello::runtime {

namespace detail {

[[nodiscard]] PlaytestIssue MakeIssue(IssueSeverity severity, IssueCategory category,
                                      std::size_t step_index, std::uint64_t frame_index,
                                      std::string diagnosis, std::string suggested_subsystem,
                                      std::string screenshot_path, std::string diff_path,
                                      double metric_value, double threshold) {
  PlaytestIssue iss{};
  iss.severity = severity;
  iss.category = category;
  iss.step_index = step_index;
  iss.frame_index = frame_index;
  iss.screenshot_path = std::move(screenshot_path);
  iss.diff_path = std::move(diff_path);
  iss.metric_value = metric_value;
  iss.threshold = threshold;
  iss.diagnosis = std::move(diagnosis);
  iss.suggested_subsystem = std::move(suggested_subsystem);
  return iss;
}

[[nodiscard]] double PixelLuma01(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
  return (0.2126 * static_cast<double>(r) + 0.7152 * static_cast<double>(g) +
          0.0722 * static_cast<double>(b)) /
         255.0;
}

[[nodiscard]] double PixelLuma255(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept {
  return 0.2126 * static_cast<double>(r) + 0.7152 * static_cast<double>(g) +
         0.0722 * static_cast<double>(b);
}

constexpr double k_black_luma_threshold = 4.0 / 255.0;

[[nodiscard]] double ComputeNonBlackRatio(const RgbaImage& image) noexcept {
  if (image.empty()) {
    return 0.0;
  }
  const std::size_t pixels = image.pixel_count();
  std::uint64_t non_black = 0U;
  for (std::size_t i = 0U; i < pixels; ++i) {
    const std::size_t off = i * 4U;
    if (PixelLuma01(image.rgba[off + 0U], image.rgba[off + 1U], image.rgba[off + 2U]) >
        k_black_luma_threshold) {
      ++non_black;
    }
  }
  return static_cast<double>(non_black) / static_cast<double>(pixels);
}

double ComputeMeanLuma(const RgbaImage& image) noexcept {
  if (image.empty()) {
    return 0.0;
  }
  const std::size_t n = image.pixel_count();
  double sum = 0.0;
  for (std::size_t i = 0U; i < n; ++i) {
    const std::size_t off = i * 4U;
    sum += PixelLuma01(image.rgba[off], image.rgba[off + 1U], image.rgba[off + 2U]);
  }
  return sum / static_cast<double>(n);
}

[[nodiscard]] double ComputeFrameDiffMad(const RgbaImage& a, const RgbaImage& b) noexcept {
  if (a.empty() || b.empty() || a.width != b.width || a.height != b.height) {
    return 1.0;
  }
  const std::size_t pixels = a.pixel_count();
  double abs_sum = 0.0;
  for (std::size_t i = 0U; i < pixels; ++i) {
    const std::size_t off = i * 4U;
    abs_sum += std::abs(static_cast<int>(a.rgba[off + 0U]) - static_cast<int>(b.rgba[off + 0U]));
    abs_sum += std::abs(static_cast<int>(a.rgba[off + 1U]) - static_cast<int>(b.rgba[off + 1U]));
    abs_sum += std::abs(static_cast<int>(a.rgba[off + 2U]) - static_cast<int>(b.rgba[off + 2U]));
  }
  return abs_sum / (static_cast<double>(pixels) * 3.0 * 255.0);
}

[[nodiscard]] RgbaImage ResizeRgbaBilinear(const RgbaImage& src, std::uint32_t dst_w,
                                           std::uint32_t dst_h) {
  RgbaImage dst{};
  if (src.empty() || dst_w == 0U || dst_h == 0U) {
    return dst;
  }
  if (src.width == dst_w && src.height == dst_h) {
    return src;
  }
  dst.width = dst_w;
  dst.height = dst_h;
  dst.rgba.resize(static_cast<std::size_t>(dst_w) * static_cast<std::size_t>(dst_h) * 4U);

  const double scale_x = static_cast<double>(src.width) / static_cast<double>(dst_w);
  const double scale_y = static_cast<double>(src.height) / static_cast<double>(dst_h);

  for (std::uint32_t y = 0U; y < dst_h; ++y) {
    const double sy = std::clamp((static_cast<double>(y) + 0.5) * scale_y - 0.5, 0.0,
                                 static_cast<double>(src.height - 1U));
    const auto y0 = static_cast<std::uint32_t>(std::floor(sy));
    const std::uint32_t y1 = std::min(y0 + 1U, src.height - 1U);
    const double fy = sy - static_cast<double>(y0);

    for (std::uint32_t x = 0U; x < dst_w; ++x) {
      const double sx = std::clamp((static_cast<double>(x) + 0.5) * scale_x - 0.5, 0.0,
                                   static_cast<double>(src.width - 1U));
      const auto x0 = static_cast<std::uint32_t>(std::floor(sx));
      const std::uint32_t x1 = std::min(x0 + 1U, src.width - 1U);
      const double fx = sx - static_cast<double>(x0);

      const std::size_t i00 = (static_cast<std::size_t>(y0) * src.width + x0) * 4U;
      const std::size_t i10 = (static_cast<std::size_t>(y0) * src.width + x1) * 4U;
      const std::size_t i01 = (static_cast<std::size_t>(y1) * src.width + x0) * 4U;
      const std::size_t i11 = (static_cast<std::size_t>(y1) * src.width + x1) * 4U;
      const std::size_t out_off = (static_cast<std::size_t>(y) * dst_w + x) * 4U;

      for (std::size_t c = 0U; c < 4U; ++c) {
        const double top = static_cast<double>(src.rgba[i00 + c]) * (1.0 - fx) +
                           static_cast<double>(src.rgba[i10 + c]) * fx;
        const double bot = static_cast<double>(src.rgba[i01 + c]) * (1.0 - fx) +
                           static_cast<double>(src.rgba[i11 + c]) * fx;
        const double val = top * (1.0 - fy) + bot * fy;
        dst.rgba[out_off + c] = static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
      }
    }
  }
  return dst;
}

}  // namespace detail

namespace {

using detail::ComputeFrameDiffMad;
using detail::ComputeNonBlackRatio;
using detail::EqualsIgnoreCaseAscii;
using detail::k_black_luma_threshold;
using detail::MakeIssue;
using detail::PixelLuma01;
using detail::PixelLuma255;
using detail::ResizeRgbaBilinear;

[[nodiscard]] int MaxRgbAbsDiff(const RgbaImage& img, std::size_t idx_a,
                                std::size_t idx_b) noexcept {
  const std::size_t oa = idx_a * 4U;
  const std::size_t ob = idx_b * 4U;
  const int dr =
      std::abs(static_cast<int>(img.rgba[oa + 0U]) - static_cast<int>(img.rgba[ob + 0U]));
  const int dg =
      std::abs(static_cast<int>(img.rgba[oa + 1U]) - static_cast<int>(img.rgba[ob + 1U]));
  const int db =
      std::abs(static_cast<int>(img.rgba[oa + 2U]) - static_cast<int>(img.rgba[ob + 2U]));
  return std::max({dr, dg, db});
}

// Measures the fraction of non-canvas (neither pure-black nor pure-white) interior scanline and
// diagonal spans in the central active viewport ([0.15..0.85, 0.15..0.85], excluding
// letterbox/pillarbox bars and uniform black/white studio backdrops) covered by long (>= 64px
// scaled to width) smooth/flat linear ramps (|second_derivative| <= 1 per RGB channel), gated on
// elevated non-canvas mid-tone coverage (>= 0.35), non-uniform global palette
// (dominant_color_ratio < 0.90), and straight oblique (non-axis-aligned, non-circular) polygon
// wedge boundaries so clean gradients, cartoon scenes on pure-white canvases, curved shading, text
// screens, and letterboxed logos have zero false positives.
[[nodiscard]] double ComputeGeometryExplosionFlatSpanRatio(const RgbaImage& image,
                                                           std::span<const double> luma,
                                                           double non_black_ratio,
                                                           double dominant_color_ratio) {
  if (image.empty() || non_black_ratio < 0.35 || dominant_color_ratio >= 0.90) {
    return 0.0;
  }
  const std::uint32_t w = image.width;
  const std::uint32_t h = image.height;
  if (w < 32U || h < 32U || luma.size() != image.pixel_count()) {
    return 0.0;
  }

  const auto is_active_midtone_pixel = [&](std::size_t idx) noexcept -> bool {
    const std::size_t off = idx * 4U;
    const std::uint8_t r = image.rgba[off + 0U];
    const std::uint8_t g = image.rgba[off + 1U];
    const std::uint8_t b = image.rgba[off + 2U];
    if (luma[idx] <= k_black_luma_threshold || (r <= 4U && g <= 4U && b <= 4U)) {
      return false;  // Uniform pure-black canvas / letterbox background.
    }
    if (r >= 252U && g >= 252U && b >= 252U) {
      return false;  // Uniform pure-white canvas / cartoon / studio backdrop.
    }
    return true;
  };

  // Require >= 35% active non-canvas (non-black, non-white) pixels globally, matching the black
  // canvas gate symmetrically so clean stylized scenes on pure-white #FFFFFF backdrops never
  // false-trigger as screen-filling 3D vertex explosions.
  const std::size_t total_pixels = image.pixel_count();
  std::uint64_t active_midtone_pixels = 0U;
  for (std::size_t idx = 0U; idx < total_pixels; ++idx) {
    if (is_active_midtone_pixel(idx)) {
      ++active_midtone_pixels;
    }
  }
  if (static_cast<double>(active_midtone_pixels) / static_cast<double>(total_pixels) < 0.35) {
    return 0.0;
  }

  const auto x0 = static_cast<std::uint32_t>(std::floor(0.15 * static_cast<double>(w)));
  const auto y0 = static_cast<std::uint32_t>(std::floor(0.15 * static_cast<double>(h)));
  const auto x1 = std::min<std::uint32_t>(
      w, static_cast<std::uint32_t>(std::ceil(0.85 * static_cast<double>(w))));
  const auto y1 = std::min<std::uint32_t>(
      h, static_cast<std::uint32_t>(std::ceil(0.85 * static_cast<double>(h))));
  if (x1 <= x0 + 20U || y1 <= y0 + 20U) {
    return 0.0;
  }
  const std::uint32_t cw = x1 - x0;
  const std::uint32_t ch = y1 - y0;
  const int cw_i = static_cast<int>(cw);
  const int ch_i = static_cast<int>(ch);

  // 1. Detect local-peak contrast edges in the central region and verify continuous, collinear
  //    oblique (non-horizontal, non-vertical, non-curved) polygon wedge boundaries.
  constexpr int k_edge_step_min = 20;
  std::vector<std::uint8_t> h_edge(static_cast<std::size_t>(cw) * ch, 0U);
  std::vector<std::uint8_t> v_edge(static_cast<std::size_t>(cw) * ch, 0U);

  const auto h_grad = [&](std::uint32_t gx, std::uint32_t gy) noexcept -> int {
    if (gx < 1U || gx + 1U >= w) {
      return 0;
    }
    const std::size_t row = static_cast<std::size_t>(gy) * w;
    return MaxRgbAbsDiff(image, row + gx - 1U, row + gx + 1U);
  };
  const auto v_grad = [&](std::uint32_t gx, std::uint32_t gy) noexcept -> int {
    if (gy < 1U || gy + 1U >= h) {
      return 0;
    }
    return MaxRgbAbsDiff(image, static_cast<std::size_t>(gy - 1U) * w + gx,
                         static_cast<std::size_t>(gy + 1U) * w + gx);
  };

  for (std::uint32_t ry = 0U; ry < ch; ++ry) {
    const std::uint32_t gy = y0 + ry;
    const std::size_t crow = static_cast<std::size_t>(ry) * cw;
    for (std::uint32_t rx = 0U; rx < cw; ++rx) {
      const std::uint32_t gx = x0 + rx;
      const int hg = h_grad(gx, gy);
      if (hg >= k_edge_step_min && hg > h_grad(gx > 0U ? gx - 1U : gx, gy) &&
          hg >= h_grad(gx + 1U < w ? gx + 1U : gx, gy)) {
        h_edge[crow + rx] = 1U;
      }
      const int vg = v_grad(gx, gy);
      if (vg >= k_edge_step_min && vg > v_grad(gx, gy > 0U ? gy - 1U : gy) &&
          vg >= v_grad(gx, gy + 1U < h ? gy + 1U : gy)) {
        v_edge[crow + rx] = 1U;
      }
    }
  }

  const int raw_ky2 = std::clamp<int>(
      static_cast<int>(std::lround(48.0 * static_cast<double>(h) / 720.0)), 8, ch_i / 3);
  const int ky2 = std::max(8, (raw_ky2 / 4) * 4);
  const int ky_q = ky2 / 4;

  const int raw_kx2 = std::clamp<int>(
      static_cast<int>(std::lround(48.0 * static_cast<double>(w) / 1280.0)), 8, cw_i / 3);
  const int kx2 = std::max(8, (raw_kx2 / 4) * 4);
  const int kx_q = kx2 / 4;

  const auto has_h_edge_near = [&](int ry, int rx_lo, int rx_hi) noexcept -> bool {
    if (ry < 0 || ry >= ch_i) {
      return false;
    }
    const int lo = std::max(0, rx_lo);
    const int hi = std::min(cw_i - 1, rx_hi);
    const std::size_t row = static_cast<std::size_t>(ry) * cw;
    for (int x = lo; x <= hi; ++x) {
      if (h_edge[row + static_cast<std::size_t>(x)] != 0U) {
        return true;
      }
    }
    return false;
  };

  const auto has_v_edge_near = [&](int rx, int ry_lo, int ry_hi) noexcept -> bool {
    if (rx < 0 || rx >= cw_i) {
      return false;
    }
    const int lo = std::max(0, ry_lo);
    const int hi = std::min(ch_i - 1, ry_hi);
    for (int y = lo; y <= hi; ++y) {
      if (v_edge[static_cast<std::size_t>(y) * cw + static_cast<std::size_t>(rx)] != 0U) {
        return true;
      }
    }
    return false;
  };

  std::uint32_t oblique_collinear_edges = 0U;
  for (int ry = ky2; ry + ky2 < ch_i; ++ry) {
    const std::size_t crow = static_cast<std::size_t>(ry) * cw;
    const std::size_t up_row = static_cast<std::size_t>(ry - ky2) * cw;
    for (int rx = 0; rx < cw_i; ++rx) {
      if (h_edge[crow + static_cast<std::size_t>(rx)] == 0U) {
        continue;
      }
      const int up_lo = std::max(0, rx - 2 * ky2);
      const int up_hi = std::min(cw_i - 1, rx + 2 * ky2);
      bool matched = false;
      for (int rx_up = up_lo; rx_up <= up_hi; ++rx_up) {
        if (h_edge[up_row + static_cast<std::size_t>(rx_up)] == 0U) {
          continue;
        }
        const int dx = rx - rx_up;
        if (std::abs(dx) < 2) {
          continue;  // Strictly vertical edge — not an oblique 3D triangle wedge.
        }
        const int rx_dn = rx + dx;
        if (!has_h_edge_near(ry + ky2, rx_dn - 1, rx_dn + 1)) {
          continue;
        }
        // Verify continuous collinear edge across intermediate steps so disconnected rows of text
        // separated by blank inter-line spacing never match as a continuous triangle edge.
        bool all_steps_ok = true;
        for (const int dy_step : {-3 * ky_q, -2 * ky_q, -ky_q, -2, 2, ky_q, 2 * ky_q, 3 * ky_q}) {
          const int pred_x = rx + static_cast<int>(std::lround(
                                      (static_cast<double>(dy_step) * static_cast<double>(dx)) /
                                      static_cast<double>(ky2)));
          if (!has_h_edge_near(ry + dy_step, pred_x - 2, pred_x + 2)) {
            all_steps_ok = false;
            break;
          }
        }
        if (all_steps_ok) {
          matched = true;
          break;
        }
      }
      if (matched) {
        ++oblique_collinear_edges;
      }
    }
  }

  for (int rx = kx2; rx + kx2 < cw_i; ++rx) {
    for (int ry = 0; ry < ch_i; ++ry) {
      if (v_edge[static_cast<std::size_t>(ry) * cw + static_cast<std::size_t>(rx)] == 0U) {
        continue;
      }
      const int left_lo = std::max(0, ry - 2 * kx2);
      const int left_hi = std::min(ch_i - 1, ry + 2 * kx2);
      bool matched = false;
      for (int ry_l = left_lo; ry_l <= left_hi; ++ry_l) {
        if (v_edge[static_cast<std::size_t>(ry_l) * cw + static_cast<std::size_t>(rx - kx2)] ==
            0U) {
          continue;
        }
        const int dy = ry - ry_l;
        if (std::abs(dy) < 2) {
          continue;  // Strictly horizontal edge — not an oblique 3D triangle wedge.
        }
        const int ry_r = ry + dy;
        if (!has_v_edge_near(rx + kx2, ry_r - 1, ry_r + 1)) {
          continue;
        }
        bool all_steps_ok = true;
        for (const int dx_step : {-3 * kx_q, -2 * kx_q, -kx_q, -2, 2, kx_q, 2 * kx_q, 3 * kx_q}) {
          const int pred_y = ry + static_cast<int>(std::lround(
                                      (static_cast<double>(dx_step) * static_cast<double>(dy)) /
                                      static_cast<double>(kx2)));
          if (!has_v_edge_near(rx + dx_step, pred_y - 2, pred_y + 2)) {
            all_steps_ok = false;
            break;
          }
        }
        if (all_steps_ok) {
          matched = true;
          break;
        }
      }
      if (matched) {
        ++oblique_collinear_edges;
      }
    }
  }

  const std::uint32_t min_oblique_edges =
      std::max<std::uint32_t>(8U, (std::min(cw, ch) * 12U) / 100U);
  if (oblique_collinear_edges < min_oblique_edges) {
    return 0.0;
  }

  // 2. Measure the fraction of non-black central scanline + diagonal visits covered by long
  //    (>= 64px scaled to width) smooth/flat linear ramps (|second_derivative| <= 1 per channel).
  const std::uint32_t min_h_span = std::max<std::uint32_t>(8U, (64U * w + 640U) / 1280U);
  const std::uint32_t min_d_span = std::max<std::uint32_t>(6U, (45U * w + 640U) / 1280U);

  std::uint64_t total_non_black_visits = 0U;
  std::uint64_t long_ramp_visits = 0U;

  const auto accumulate_line = [&](std::uint32_t sx, std::uint32_t sy, int dx, int dy,
                                   std::uint32_t len, std::uint32_t min_span) noexcept {
    if (len < min_span) {
      return;
    }
    for (std::uint32_t k = 0U; k < len; ++k) {
      const auto gx = static_cast<std::uint32_t>(static_cast<int>(sx) + static_cast<int>(k) * dx);
      const auto gy = static_cast<std::uint32_t>(static_cast<int>(sy) + static_cast<int>(k) * dy);
      if (is_active_midtone_pixel(static_cast<std::size_t>(gy) * w + gx)) {
        ++total_non_black_visits;
      }
    }

    std::uint32_t last_counted_plus_one = 0U;
    std::uint32_t run_start = 0U;
    bool in_run = false;
    const auto flush_run = [&](std::uint32_t run_end_exclusive) noexcept {
      const std::uint32_t seg_first = run_start - 1U;
      const std::uint32_t seg_last = run_end_exclusive;
      const std::uint32_t seg_len = seg_last - seg_first + 1U;
      if (seg_len >= min_span) {
        const std::uint32_t count_from = std::max(seg_first, last_counted_plus_one);
        if (seg_last >= count_from) {
          long_ramp_visits += (seg_last - count_from + 1U);
          last_counted_plus_one = seg_last + 1U;
        }
      }
    };

    for (std::uint32_t k = 1U; k + 1U < len; ++k) {
      const auto gx0 =
          static_cast<std::uint32_t>(static_cast<int>(sx) + static_cast<int>(k - 1U) * dx);
      const auto gy0 =
          static_cast<std::uint32_t>(static_cast<int>(sy) + static_cast<int>(k - 1U) * dy);
      const auto gx1 = static_cast<std::uint32_t>(static_cast<int>(sx) + static_cast<int>(k) * dx);
      const auto gy1 = static_cast<std::uint32_t>(static_cast<int>(sy) + static_cast<int>(k) * dy);
      const auto gx2 =
          static_cast<std::uint32_t>(static_cast<int>(sx) + static_cast<int>(k + 1U) * dx);
      const auto gy2 =
          static_cast<std::uint32_t>(static_cast<int>(sy) + static_cast<int>(k + 1U) * dy);

      const std::size_t i0 = static_cast<std::size_t>(gy0) * w + gx0;
      const std::size_t i1 = static_cast<std::size_t>(gy1) * w + gx1;
      const std::size_t i2 = static_cast<std::size_t>(gy2) * w + gx2;

      bool smooth = false;
      if (is_active_midtone_pixel(i0) && is_active_midtone_pixel(i1) &&
          is_active_midtone_pixel(i2) && MaxRgbAbsDiff(image, i0, i1) <= 16 &&
          MaxRgbAbsDiff(image, i1, i2) <= 16) {
        const int r0 = image.rgba[i0 * 4U + 0U];
        const int g0 = image.rgba[i0 * 4U + 1U];
        const int b0 = image.rgba[i0 * 4U + 2U];
        const int r1 = image.rgba[i1 * 4U + 0U];
        const int g1 = image.rgba[i1 * 4U + 1U];
        const int b1 = image.rgba[i1 * 4U + 2U];
        const int r2 = image.rgba[i2 * 4U + 0U];
        const int g2 = image.rgba[i2 * 4U + 1U];
        const int b2 = image.rgba[i2 * 4U + 2U];
        smooth = (std::abs(r2 - 2 * r1 + r0) <= 1) && (std::abs(g2 - 2 * g1 + g0) <= 1) &&
                 (std::abs(b2 - 2 * b1 + b0) <= 1);
      }

      if (smooth) {
        if (!in_run) {
          run_start = k;
          in_run = true;
        }
      } else if (in_run) {
        flush_run(k);
        in_run = false;
      }
    }
    if (in_run) {
      flush_run(len - 1U);
    }
  };

  for (std::uint32_t ry = 0U; ry < ch; ++ry) {
    accumulate_line(x0, y0 + ry, 1, 0, cw, min_h_span);
  }
  for (std::uint32_t rx = 0U; rx < cw; ++rx) {
    accumulate_line(x0 + rx, y0, 1, 1, std::min(cw - rx, ch), min_d_span);
    accumulate_line(x0 + rx, y0, -1, 1, std::min(rx + 1U, ch), min_d_span);
  }
  for (std::uint32_t ry = 1U; ry < ch; ++ry) {
    accumulate_line(x0, y0 + ry, 1, 1, std::min(cw, ch - ry), min_d_span);
    accumulate_line(x0 + cw - 1U, y0 + ry, -1, 1, std::min(cw, ch - ry), min_d_span);
  }

  if (total_non_black_visits == 0U) {
    return 0.0;
  }
  return std::clamp(
      static_cast<double>(long_ramp_visits) / static_cast<double>(total_non_black_visits), 0.0,
      1.0);
}

struct FlatOcclusionBandResult {
  double flat_occlusion_band_ratio = 0.0;
  double max_abrupt_edge_run_ratio = 0.0;
  std::string orientation = "none";
  std::array<double, 4U> bounds_norm = {0.0, 0.0, 0.0, 0.0};
};

// Mirrors scripts/inspect_png.py::detect_flat_occlusion_band 1-for-1.
// Detects abrupt straight horizontal/vertical step edges bordering flat/low-detail occlusion bands
// while excluding symmetric pure-black cinematic letterbox/pillarbox bars and sparse/monochrome
// logo canvases (`unique_colors_5bit < 48` or pure-white >= 0.96 backdrop).
[[nodiscard]] FlatOcclusionBandResult DetectFlatOcclusionBand(std::uint32_t rw_u32,
                                                              std::uint32_t rh_u32,
                                                              std::span<const double> luma,
                                                              std::uint32_t unique_colors_5bit,
                                                              double non_black_ratio) {
  FlatOcclusionBandResult out{};
  if (rw_u32 < 32U || rh_u32 < 32U || unique_colors_5bit < 48U || non_black_ratio < 0.35) {
    return out;
  }
  const int rw = static_cast<int>(rw_u32);
  const int rh = static_cast<int>(rh_u32);
  if (luma.size() != static_cast<std::size_t>(rw_u32) * static_cast<std::size_t>(rh_u32)) {
    return out;
  }

  const auto luma_at = [&](int rx, int ry) noexcept -> double {
    return luma[static_cast<std::size_t>(ry) * static_cast<std::size_t>(rw_u32) +
                static_cast<std::size_t>(rx)];
  };

  const auto is_pure_black_strip = [&](int sx0, int sy0, int sx1, int sy1) noexcept -> bool {
    if (sx1 <= sx0 || sy1 <= sy0) {
      return false;
    }
    const int step_y = std::max(1, (sy1 - sy0) / 16);
    const int step_x = std::max(1, (sx1 - sx0) / 32);
    double sum = 0.0;
    double sq_sum = 0.0;
    std::uint64_t sample_n = 0U;
    for (int yy = sy0; yy < sy1; yy += step_y) {
      for (int xx = sx0; xx < sx1; xx += step_x) {
        const double v = luma_at(xx, yy);
        sum += v;
        sq_sum += v * v;
        ++sample_n;
      }
    }
    const double n = static_cast<double>(std::max<std::uint64_t>(1U, sample_n));
    const double mean = sum / n;
    const double var = std::max(0.0, (sq_sum / n) - (mean * mean));
    return mean < 0.015 && std::sqrt(var) < 0.015;
  };

  double best_ratio = 0.0;
  double best_run_ratio = 0.0;
  std::string best_orient = "none";
  std::array<double, 4U> best_bounds = {0.0, 0.0, 0.0, 0.0};

  const int min_h_run = std::max(16, static_cast<int>(0.35 * static_cast<double>(rw)));
  const int min_h_band = std::max(12, static_cast<int>(0.12 * static_cast<double>(rh)));
  constexpr double k_step_thresh = 0.075;
  const double total_area = static_cast<double>(rw) * static_cast<double>(rh);

  // Horizontal edge scan (catches bottom/top hard-cut occlusion bands & scissor height cuts).
  // Require both near (±2px) and wide (±4px) steps to share sign so 1-2px UI hairline frames
  // (e.g., Safe Area white outlines) do not trigger false positives.
  for (int ry = 4; ry < rh - 4; ++ry) {
    const int y_hi = std::min(rh - 1, ry + 2);
    const int y_lo = std::max(0, ry - 2);
    const int y_wide_hi = std::min(rh - 1, ry + 4);
    const int y_wide_lo = std::max(0, ry - 4);
    for (const int sign : {-1, 1}) {
      int best_len = 0;
      int best_sx = 0;
      int cur_len = 0;
      int cur_sx = 0;
      int gap = 0;
      for (int rx = 0; rx < rw; ++rx) {
        const double d_near = luma_at(rx, y_hi) - luma_at(rx, y_lo);
        const double d_wide = luma_at(rx, y_wide_hi) - luma_at(rx, y_wide_lo);
        const bool ok = (sign < 0) ? (d_near <= -k_step_thresh && d_wide <= -k_step_thresh)
                                   : (d_near >= k_step_thresh && d_wide >= k_step_thresh);
        if (ok) {
          if (cur_len == 0) {
            cur_sx = rx;
          }
          cur_len += 1 + gap;
          gap = 0;
          if (cur_len > best_len) {
            best_len = cur_len;
            best_sx = cur_sx;
          }
        } else if (cur_len > 0 && gap < 4) {
          ++gap;
        } else {
          cur_len = 0;
          gap = 0;
        }
      }
      if (best_len < min_h_run) {
        continue;
      }
      const int bx0 = best_sx;
      const int bx1 = std::min(rw, best_sx + best_len);
      const int by0 = (sign < 0) ? std::min(rh - 1, ry + 3) : 0;
      const int by1 = (sign < 0) ? rh : std::max(1, ry - 2);
      const int bh = by1 - by0;
      if (bh < min_h_band) {
        continue;
      }
      // Exclude symmetric pure-black cinematic letterbox bars.
      if ((bx1 - bx0) >= static_cast<int>(0.85 * static_cast<double>(rw))) {
        if (sign < 0 && is_pure_black_strip(0, 0, rw, std::min(rh, bh)) &&
            is_pure_black_strip(bx0, by0, bx1, by1)) {
          continue;
        }
        if (sign > 0 && is_pure_black_strip(0, std::max(0, rh - bh), rw, rh) &&
            is_pure_black_strip(bx0, by0, bx1, by1)) {
          continue;
        }
      }
      // Measure band flatness (low local gradient & low luma variance inside band).
      const int step_x = std::max(1, (bx1 - bx0) / 64);
      const int step_y = std::max(1, bh / 32);
      double lsum = 0.0;
      double lsq = 0.0;
      std::uint64_t smooth_cnt = 0U;
      std::uint64_t sample_cnt = 0U;
      for (int yy = by0; yy < by1 - 1; yy += step_y) {
        for (int xx = bx0; xx < bx1 - 1; xx += step_x) {
          const double v = luma_at(xx, yy);
          lsum += v;
          lsq += v * v;
          const double g = std::fabs(luma_at(xx + 1, yy) - v) + std::fabs(luma_at(xx, yy + 1) - v);
          if (g < 0.025) {
            ++smooth_cnt;
          }
          ++sample_cnt;
        }
      }
      if (sample_cnt == 0U) {
        continue;
      }
      const double inv_cnt = 1.0 / static_cast<double>(sample_cnt);
      const double b_mean = lsum * inv_cnt;
      const double b_std = std::sqrt(std::max(0.0, (lsq * inv_cnt) - (b_mean * b_mean)));
      const double smooth_ratio = static_cast<double>(smooth_cnt) * inv_cnt;
      if (smooth_ratio >= 0.80 && b_std <= 0.085 && b_mean < 0.96) {
        const double area_ratio =
            (static_cast<double>(bx1 - bx0) * static_cast<double>(bh)) / total_area;
        const double run_ratio = static_cast<double>(bx1 - bx0) / static_cast<double>(rw);
        if (area_ratio <= 0.75 && area_ratio > best_ratio) {
          best_ratio = area_ratio;
          best_run_ratio = run_ratio;
          best_orient = "horizontal";
          best_bounds = {
              static_cast<double>(bx0) / static_cast<double>(rw),
              static_cast<double>(by0) / static_cast<double>(rh),
              static_cast<double>(bx1) / static_cast<double>(rw),
              static_cast<double>(by1) / static_cast<double>(rh),
          };
        }
      }
    }
  }

  // Vertical edge scan (catches left/right hard-cut occlusion bands & scissor width cuts).
  const int min_v_run = std::max(16, static_cast<int>(0.35 * static_cast<double>(rh)));
  const int min_v_band = std::max(12, static_cast<int>(0.12 * static_cast<double>(rw)));
  for (int rx = 4; rx < rw - 4; ++rx) {
    const int x_hi = std::min(rw - 1, rx + 2);
    const int x_lo = std::max(0, rx - 2);
    const int x_wide_hi = std::min(rw - 1, rx + 4);
    const int x_wide_lo = std::max(0, rx - 4);
    for (const int sign : {-1, 1}) {
      int best_len = 0;
      int best_sy = 0;
      int cur_len = 0;
      int cur_sy = 0;
      int gap = 0;
      for (int ry = 0; ry < rh; ++ry) {
        const double d_near = luma_at(x_hi, ry) - luma_at(x_lo, ry);
        const double d_wide = luma_at(x_wide_hi, ry) - luma_at(x_wide_lo, ry);
        const bool ok = (sign < 0) ? (d_near <= -k_step_thresh && d_wide <= -k_step_thresh)
                                   : (d_near >= k_step_thresh && d_wide >= k_step_thresh);
        if (ok) {
          if (cur_len == 0) {
            cur_sy = ry;
          }
          cur_len += 1 + gap;
          gap = 0;
          if (cur_len > best_len) {
            best_len = cur_len;
            best_sy = cur_sy;
          }
        } else if (cur_len > 0 && gap < 4) {
          ++gap;
        } else {
          cur_len = 0;
          gap = 0;
        }
      }
      if (best_len < min_v_run) {
        continue;
      }
      const int by0 = best_sy;
      const int by1 = std::min(rh, best_sy + best_len);
      const int bx0 = (sign < 0) ? std::min(rw - 1, rx + 3) : 0;
      const int bx1 = (sign < 0) ? rw : std::max(1, rx - 2);
      const int bw = bx1 - bx0;
      if (bw < min_v_band) {
        continue;
      }
      // Exclude symmetric pure-black 4:3 pillarbox bars.
      if ((by1 - by0) >= static_cast<int>(0.85 * static_cast<double>(rh))) {
        if (sign < 0 && is_pure_black_strip(0, 0, std::min(rw, bw), rh) &&
            is_pure_black_strip(bx0, by0, bx1, by1)) {
          continue;
        }
        if (sign > 0 && is_pure_black_strip(std::max(0, rw - bw), 0, rw, rh) &&
            is_pure_black_strip(bx0, by0, bx1, by1)) {
          continue;
        }
      }
      const int step_x = std::max(1, bw / 32);
      const int step_y = std::max(1, (by1 - by0) / 64);
      double lsum = 0.0;
      double lsq = 0.0;
      std::uint64_t smooth_cnt = 0U;
      std::uint64_t sample_cnt = 0U;
      for (int yy = by0; yy < by1 - 1; yy += step_y) {
        for (int xx = bx0; xx < bx1 - 1; xx += step_x) {
          const double v = luma_at(xx, yy);
          lsum += v;
          lsq += v * v;
          const double g = std::fabs(luma_at(xx + 1, yy) - v) + std::fabs(luma_at(xx, yy + 1) - v);
          if (g < 0.025) {
            ++smooth_cnt;
          }
          ++sample_cnt;
        }
      }
      if (sample_cnt == 0U) {
        continue;
      }
      const double inv_cnt = 1.0 / static_cast<double>(sample_cnt);
      const double b_mean = lsum * inv_cnt;
      const double b_std = std::sqrt(std::max(0.0, (lsq * inv_cnt) - (b_mean * b_mean)));
      const double smooth_ratio = static_cast<double>(smooth_cnt) * inv_cnt;
      if (smooth_ratio >= 0.80 && b_std <= 0.085 && b_mean < 0.96) {
        const double area_ratio =
            (static_cast<double>(bw) * static_cast<double>(by1 - by0)) / total_area;
        const double run_ratio = static_cast<double>(by1 - by0) / static_cast<double>(rh);
        if (area_ratio <= 0.75 && area_ratio > best_ratio) {
          best_ratio = area_ratio;
          best_run_ratio = run_ratio;
          best_orient = "vertical";
          best_bounds = {
              static_cast<double>(bx0) / static_cast<double>(rw),
              static_cast<double>(by0) / static_cast<double>(rh),
              static_cast<double>(bx1) / static_cast<double>(rw),
              static_cast<double>(by1) / static_cast<double>(rh),
          };
        }
      }
    }
  }

  out.flat_occlusion_band_ratio = best_ratio;
  out.max_abrupt_edge_run_ratio = best_run_ratio;
  out.orientation = std::move(best_orient);
  out.bounds_norm = best_bounds;
  return out;
}

[[nodiscard]] double ComputeMeanSsim(const RgbaImage& a, const RgbaImage& b) noexcept {
  if (a.empty() || b.empty() || a.width != b.width || a.height != b.height) {
    return 0.0;
  }
  const std::uint32_t w = a.width;
  const std::uint32_t h = a.height;

  constexpr double k_c1 = 6.5025;   // (0.01 * 255)^2
  constexpr double k_c2 = 58.5225;  // (0.03 * 255)^2

  const auto window_ssim = [&](std::uint32_t x0, std::uint32_t y0, std::uint32_t bw,
                               std::uint32_t bh) noexcept -> double {
    const double n = static_cast<double>(bw) * static_cast<double>(bh);
    double sum_x = 0.0;
    double sum_y = 0.0;
    double sum_xx = 0.0;
    double sum_yy = 0.0;
    double sum_xy = 0.0;
    for (std::uint32_t y = y0; y < y0 + bh; ++y) {
      const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(w);
      for (std::uint32_t x = x0; x < x0 + bw; ++x) {
        const std::size_t idx = (row + x) * 4U;
        const double lx = PixelLuma255(a.rgba[idx], a.rgba[idx + 1U], a.rgba[idx + 2U]);
        const double ly = PixelLuma255(b.rgba[idx], b.rgba[idx + 1U], b.rgba[idx + 2U]);
        sum_x += lx;
        sum_y += ly;
        sum_xx += lx * lx;
        sum_yy += ly * ly;
        sum_xy += lx * ly;
      }
    }
    const double mu_x = sum_x / n;
    const double mu_y = sum_y / n;
    const double var_x = std::max(0.0, (sum_xx / n) - (mu_x * mu_x));
    const double var_y = std::max(0.0, (sum_yy / n) - (mu_y * mu_y));
    const double cov_xy = (sum_xy / n) - (mu_x * mu_y);
    const double num = (2.0 * mu_x * mu_y + k_c1) * (2.0 * cov_xy + k_c2);
    const double den = (mu_x * mu_x + mu_y * mu_y + k_c1) * (var_x + var_y + k_c2);
    if (den <= 0.0) {
      return 1.0;
    }
    return std::clamp(num / den, 0.0, 1.0);
  };

  if (w < 8U || h < 8U) {
    return window_ssim(0U, 0U, w, h);
  }

  double ssim_sum = 0.0;
  std::uint64_t blocks = 0U;
  for (std::uint32_t y = 0U; y + 8U <= h; y += 8U) {
    for (std::uint32_t x = 0U; x + 8U <= w; x += 8U) {
      ssim_sum += window_ssim(x, y, 8U, 8U);
      ++blocks;
    }
  }
  return (blocks > 0U) ? (ssim_sum / static_cast<double>(blocks)) : 0.0;
}

[[nodiscard]] RgbaImage BoxDownsampleRgba(const RgbaImage& src, std::uint32_t target_w,
                                          std::uint32_t target_h) {
  if (src.empty() || target_w == 0U || target_h == 0U) {
    return {};
  }
  if (src.width <= target_w || src.height <= target_h) {
    return ResizeRgbaBilinear(src, target_w, target_h);
  }
  RgbaImage dst{};
  dst.width = target_w;
  dst.height = target_h;
  dst.rgba.resize(static_cast<std::size_t>(target_w) * static_cast<std::size_t>(target_h) * 4U);

  for (std::uint32_t dy = 0U; dy < target_h; ++dy) {
    const std::uint32_t y0 = (dy * src.height) / target_h;
    const std::uint32_t y1 = std::max(y0 + 1U, ((dy + 1U) * src.height) / target_h);
    for (std::uint32_t dx = 0U; dx < target_w; ++dx) {
      const std::uint32_t x0 = (dx * src.width) / target_w;
      const std::uint32_t x1 = std::max(x0 + 1U, ((dx + 1U) * src.width) / target_w);
      std::uint64_t r_sum = 0U;
      std::uint64_t g_sum = 0U;
      std::uint64_t b_sum = 0U;
      std::uint64_t a_sum = 0U;
      std::uint64_t count = 0U;
      for (std::uint32_t y = y0; y < y1 && y < src.height; ++y) {
        const std::size_t row = static_cast<std::size_t>(y) * src.width;
        for (std::uint32_t x = x0; x < x1 && x < src.width; ++x) {
          const std::size_t off = (row + x) * 4U;
          r_sum += src.rgba[off + 0U];
          g_sum += src.rgba[off + 1U];
          b_sum += src.rgba[off + 2U];
          a_sum += src.rgba[off + 3U];
          ++count;
        }
      }
      const std::size_t out_off = (static_cast<std::size_t>(dy) * target_w + dx) * 4U;
      if (count > 0U) {
        dst.rgba[out_off + 0U] = static_cast<std::uint8_t>(r_sum / count);
        dst.rgba[out_off + 1U] = static_cast<std::uint8_t>(g_sum / count);
        dst.rgba[out_off + 2U] = static_cast<std::uint8_t>(b_sum / count);
        dst.rgba[out_off + 3U] = static_cast<std::uint8_t>(a_sum / count);
      }
    }
  }
  return dst;
}

}  // namespace

// ============================================================================
// Visual Quality Analyzer & Issue Diagnosis Engine
// ============================================================================

std::string_view ToString(IssueSeverity severity) noexcept {
  switch (severity) {
    case IssueSeverity::kInfo:
      return "info";
    case IssueSeverity::kWarning:
      return "warning";
    case IssueSeverity::kError:
      return "error";
  }
  return "info";
}

std::string_view ToString(IssueCategory category) noexcept {
  switch (category) {
    case IssueCategory::kBlackScreen:
      return "black_screen";
    case IssueCategory::kFlatSolidFrame:
      return "flat_solid_frame";
    case IssueCategory::kFrozenFrame:
      return "frozen_frame";
    case IssueCategory::kFlickerSpike:
      return "flicker_spike";
    case IssueCategory::kTileSeamCorruption:
      return "tile_seam_corruption";
    case IssueCategory::kMagentaErrorFill:
      return "magenta_error_fill";
    case IssueCategory::kGoldenSsimRegression:
      return "golden_ssim_regression";
    case IssueCategory::kFrameStutter:
      return "frame_stutter";
    case IssueCategory::kLowFps:
      return "low_fps";
    case IssueCategory::kAudioUnderrun:
      return "audio_underrun";
    case IssueCategory::kHighRss:
      return "high_rss";
    case IssueCategory::kUnimplementedKernelOrdinal:
      return "unimplemented_kernel_ordinal";
    case IssueCategory::kAssertionFailed:
      return "assertion_failed";
    case IssueCategory::kDeadColorChannel:
      return "dead_color_channel";
    case IssueCategory::kGeometryExplosionSuspect:
      return "geometry_explosion_suspect";
    case IssueCategory::kFlatOcclusionBand:
      return "flat_occlusion_band";
  }
  return "assertion_failed";
}

FrameVisualMetrics FrameQualityAnalyzer::Analyze(const RgbaImage& image,
                                                 const RgbaImage* prev_image,
                                                 const FrameVisualMetrics* prev_metrics) {
  FrameVisualMetrics m{};
  if (image.empty()) {
    return m;
  }

  const std::uint32_t w = image.width;
  const std::uint32_t h = image.height;
  const std::size_t pixels = image.pixel_count();
  m.width = w;
  m.height = h;

  std::vector<double> luma(pixels, 0.0);
  std::array<std::uint32_t, 4096U> hist{};
  std::bitset<32768U> seen_5bit{};
  std::uint64_t non_black_count = 0U;
  std::uint64_t magenta_count = 0U;
  std::uint64_t r_sum = 0U;
  std::uint64_t g_sum = 0U;
  std::uint64_t b_sum = 0U;
  std::uint64_t a_sum = 0U;
  std::uint8_t r_max = 0U;
  std::uint8_t g_max = 0U;
  std::uint8_t b_max = 0U;
  std::uint8_t a_max = 0U;
  double luma_sum = 0.0;
  double luma_sq_sum = 0.0;
  double sat_sum = 0.0;
  double luma_wx = 0.0;
  double luma_wy = 0.0;
  double luma_wsum = 0.0;
  bool has_active_bbox = false;
  std::uint32_t bbox_x0 = w;
  std::uint32_t bbox_y0 = h;
  std::uint32_t bbox_x1 = 0U;
  std::uint32_t bbox_y1 = 0U;
  std::uint32_t border_top = 0U;
  std::uint32_t border_bot = 0U;
  std::uint32_t border_left = 0U;
  std::uint32_t border_right = 0U;
  const double inv_w = 1.0 / static_cast<double>(w);
  const double inv_h = 1.0 / static_cast<double>(h);

  for (std::uint32_t ry = 0U; ry < h; ++ry) {
    const double ny = (static_cast<double>(ry) + 0.5) * inv_h;
    const std::size_t row_px = static_cast<std::size_t>(ry) * w;
    for (std::uint32_t rx = 0U; rx < w; ++rx) {
      const std::size_t i = row_px + rx;
      const std::size_t off = i * 4U;
      const std::uint8_t r = image.rgba[off + 0U];
      const std::uint8_t g = image.rgba[off + 1U];
      const std::uint8_t b = image.rgba[off + 2U];
      const std::uint8_t a = image.rgba[off + 3U];

      r_sum += r;
      g_sum += g;
      b_sum += b;
      a_sum += a;
      r_max = std::max(r_max, r);
      g_max = std::max(g_max, g);
      b_max = std::max(b_max, b);
      a_max = std::max(a_max, a);

      const std::uint8_t mx = std::max({r, g, b});
      if (mx > 0U) {
        const std::uint8_t mn = std::min({r, g, b});
        sat_sum += static_cast<double>(mx - mn) / static_cast<double>(mx);
      }

      const double y = PixelLuma01(r, g, b);
      luma[i] = y;
      luma_sum += y;
      luma_sq_sum += y * y;

      const double nx = (static_cast<double>(rx) + 0.5) * inv_w;
      luma_wx += nx * y;
      luma_wy += ny * y;
      luma_wsum += y;

      if (y > 0.04) {
        if (!has_active_bbox) {
          has_active_bbox = true;
          bbox_x0 = rx;
          bbox_y0 = ry;
          bbox_x1 = rx;
          bbox_y1 = ry;
        } else {
          bbox_x0 = std::min(bbox_x0, rx);
          bbox_y0 = std::min(bbox_y0, ry);
          bbox_x1 = std::max(bbox_x1, rx);
          bbox_y1 = std::max(bbox_y1, ry);
        }
        if (ry == 0U) {
          ++border_top;
        }
        if (ry + 1U == h) {
          ++border_bot;
        }
        if (rx == 0U) {
          ++border_left;
        }
        if (rx + 1U == w) {
          ++border_right;
        }
      }

      if (y > k_black_luma_threshold) {
        ++non_black_count;
      }
      if (r >= 200U && b >= 200U && g <= 55U) {
        ++magenta_count;
      }

      const std::size_t bin = (static_cast<std::size_t>(r >> 4U) << 8U) |
                              (static_cast<std::size_t>(g >> 4U) << 4U) |
                              static_cast<std::size_t>(b >> 4U);
      ++hist[bin];
      const std::size_t bin5 = (static_cast<std::size_t>(r >> 3U) << 10U) |
                               (static_cast<std::size_t>(g >> 3U) << 5U) |
                               static_cast<std::size_t>(b >> 3U);
      seen_5bit.set(bin5);
    }
  }

  const double inv_pixels = 1.0 / static_cast<double>(pixels);
  m.non_black_ratio = static_cast<double>(non_black_count) * inv_pixels;
  m.mean_luma = luma_sum * inv_pixels;
  const double variance = std::max(0.0, (luma_sq_sum * inv_pixels) - (m.mean_luma * m.mean_luma));
  m.luma_stddev = std::sqrt(variance);
  m.magenta_missing_shader_ratio = static_cast<double>(magenta_count) * inv_pixels;
  m.r_mean = static_cast<double>(r_sum) * inv_pixels;
  m.g_mean = static_cast<double>(g_sum) * inv_pixels;
  m.b_mean = static_cast<double>(b_sum) * inv_pixels;
  m.a_mean = static_cast<double>(a_sum) * inv_pixels;
  m.r_max = r_max;
  m.g_max = g_max;
  m.b_max = b_max;
  m.a_max = a_max;
  m.unique_colors_5bit = static_cast<std::uint32_t>(seen_5bit.count());
  m.mean_saturation = sat_sum * inv_pixels;

  {
    std::array<std::pair<const char*, double>, 3U> ch_means = {{
        {"red", m.r_mean},
        {"green", m.g_mean},
        {"blue", m.b_mean},
    }};
    std::ranges::stable_sort(
        ch_means, [](const auto& a, const auto& b) noexcept { return a.second > b.second; });
    m.dominant_channel = (ch_means[0].second > std::max(4.0, ch_means[1].second * 1.15))
                             ? std::string(ch_means[0].first)
                             : std::string("neutral");
    m.channel_dominance_ratio = ch_means[0].second / std::max(1.0, ch_means[1].second);
  }

  m.luma_centroid_norm = (luma_wsum > 1e-6)
                             ? std::array<double, 2U>{luma_wx / luma_wsum, luma_wy / luma_wsum}
                             : std::array<double, 2U>{0.5, 0.5};
  if (has_active_bbox) {
    m.active_bbox_norm = {
        static_cast<double>(bbox_x0) * inv_w,
        static_cast<double>(bbox_y0) * inv_h,
        static_cast<double>(bbox_x1 + 1U) * inv_w,
        static_cast<double>(bbox_y1 + 1U) * inv_h,
    };
  }
  m.border_clip_ratios = {
      static_cast<double>(border_top) * inv_w,
      static_cast<double>(border_bot) * inv_w,
      static_cast<double>(border_left) * inv_h,
      static_cast<double>(border_right) * inv_h,
  };

  // Forward-difference edge centroid & horizontal asymmetry (1-for-1 with scripts/inspect_png.py).
  {
    double edge_wx = 0.0;
    double edge_wy = 0.0;
    double edge_wsum = 0.0;
    for (std::uint32_t ry = 0U; ry < h; ++ry) {
      const double ny = (static_cast<double>(ry) + 0.5) * inv_h;
      const std::size_t row = static_cast<std::size_t>(ry) * w;
      for (std::uint32_t rx = 0U; rx < w; ++rx) {
        const double cur = luma[row + rx];
        double local_grad = 0.0;
        if (rx + 1U < w) {
          local_grad += std::fabs(cur - luma[row + rx + 1U]);
        }
        if (ry + 1U < h) {
          local_grad += std::fabs(cur - luma[row + w + rx]);
        }
        if (local_grad > 0.0) {
          const double nx = (static_cast<double>(rx) + 0.5) * inv_w;
          edge_wx += nx * local_grad;
          edge_wy += ny * local_grad;
          edge_wsum += local_grad;
        }
      }
    }
    m.edge_centroid_norm = (edge_wsum > 1e-6)
                               ? std::array<double, 2U>{edge_wx / edge_wsum, edge_wy / edge_wsum}
                               : std::array<double, 2U>{0.5, 0.5};

    const std::uint32_t half_w = w / 2U;
    if (half_w > 0U) {
      double asym_sum = 0.0;
      for (std::uint32_t ry = 0U; ry < h; ++ry) {
        const std::size_t row = static_cast<std::size_t>(ry) * w;
        for (std::uint32_t rx = 0U; rx < half_w; ++rx) {
          asym_sum += std::fabs(luma[row + rx] - luma[row + (w - 1U - rx)]);
        }
      }
      m.horizontal_asymmetry = asym_sum / (static_cast<double>(half_w) * static_cast<double>(h));
    }
  }

  std::uint32_t max_bin = 0U;
  std::uint32_t unique_bins = 0U;
  for (const std::uint32_t c : hist) {
    if (c > 0U) {
      ++unique_bins;
      max_bin = std::max(max_bin, c);
    }
  }
  m.dominant_color_ratio = static_cast<double>(max_bin) * inv_pixels;
  m.unique_quantized_colors = unique_bins;

  // Sobel edge energy on interior pixels.
  if (w >= 3U && h >= 3U) {
    double grad_sum = 0.0;
    const std::uint64_t interior_pixels =
        static_cast<std::uint64_t>(w - 2U) * static_cast<std::uint64_t>(h - 2U);
    for (std::uint32_t y = 1U; y + 1U < h; ++y) {
      const std::size_t r0 = static_cast<std::size_t>(y - 1U) * w;
      const std::size_t r1 = static_cast<std::size_t>(y) * w;
      const std::size_t r2 = static_cast<std::size_t>(y + 1U) * w;
      for (std::uint32_t x = 1U; x + 1U < w; ++x) {
        const double tl = luma[r0 + x - 1U];
        const double tc = luma[r0 + x];
        const double tr = luma[r0 + x + 1U];
        const double ml = luma[r1 + x - 1U];
        const double mr = luma[r1 + x + 1U];
        const double bl = luma[r2 + x - 1U];
        const double bc = luma[r2 + x];
        const double br = luma[r2 + x + 1U];
        const double gx = (-tl + tr) + 2.0 * (-ml + mr) + (-bl + br);
        const double gy = (-tl - 2.0 * tc - tr) + (bl + 2.0 * bc + br);
        grad_sum += std::sqrt(gx * gx + gy * gy) * 0.25;
      }
    }
    m.edge_energy = grad_sum / static_cast<double>(interior_pixels);
  }

  // Xenos 80x16 eDRAM & 32x32 texture tile-boundary seam detector.
  double bx80_sum = 0.0;
  std::uint64_t bx80_cnt = 0U;
  double bx32_sum = 0.0;
  std::uint64_t bx32_cnt = 0U;
  double ix_sum = 0.0;
  std::uint64_t ix_cnt = 0U;

  for (std::uint32_t y = 0U; y < h; ++y) {
    const std::size_t row = static_cast<std::size_t>(y) * w;
    for (std::uint32_t x = 1U; x < w; ++x) {
      const std::size_t i0 = (row + x - 1U) * 4U;
      const std::size_t i1 = (row + x) * 4U;
      const double diff =
          (std::abs(static_cast<int>(image.rgba[i1 + 0U]) - static_cast<int>(image.rgba[i0 + 0U])) +
           std::abs(static_cast<int>(image.rgba[i1 + 1U]) - static_cast<int>(image.rgba[i0 + 1U])) +
           std::abs(static_cast<int>(image.rgba[i1 + 2U]) -
                    static_cast<int>(image.rgba[i0 + 2U]))) /
          (3.0 * 255.0);
      const bool on_80 = ((x % 80U) == 0U);
      const bool on_32 = ((x % 32U) == 0U);
      if (on_80) {
        bx80_sum += diff;
        ++bx80_cnt;
      }
      if (on_32) {
        bx32_sum += diff;
        ++bx32_cnt;
      }
      if (!on_80 && !on_32) {
        ix_sum += diff;
        ++ix_cnt;
      }
    }
  }

  double by16_sum = 0.0;
  std::uint64_t by16_cnt = 0U;
  double by32_sum = 0.0;
  std::uint64_t by32_cnt = 0U;
  double iy_sum = 0.0;
  std::uint64_t iy_cnt = 0U;

  for (std::uint32_t y = 1U; y < h; ++y) {
    const std::size_t row0 = static_cast<std::size_t>(y - 1U) * w;
    const std::size_t row1 = static_cast<std::size_t>(y) * w;
    const bool on_16 = ((y % 16U) == 0U);
    const bool on_32 = ((y % 32U) == 0U);
    for (std::uint32_t x = 0U; x < w; ++x) {
      const std::size_t i0 = (row0 + x) * 4U;
      const std::size_t i1 = (row1 + x) * 4U;
      const double diff =
          (std::abs(static_cast<int>(image.rgba[i1 + 0U]) - static_cast<int>(image.rgba[i0 + 0U])) +
           std::abs(static_cast<int>(image.rgba[i1 + 1U]) - static_cast<int>(image.rgba[i0 + 1U])) +
           std::abs(static_cast<int>(image.rgba[i1 + 2U]) -
                    static_cast<int>(image.rgba[i0 + 2U]))) /
          (3.0 * 255.0);
      if (on_16) {
        by16_sum += diff;
        ++by16_cnt;
      }
      if (on_32) {
        by32_sum += diff;
        ++by32_cnt;
      }
      if (!on_16 && !on_32) {
        iy_sum += diff;
        ++iy_cnt;
      }
    }
  }

  const auto seam_excess = [](double b_sum, std::uint64_t b_cnt, double i_sum,
                              std::uint64_t i_cnt) noexcept -> double {
    if (b_cnt == 0U || i_cnt == 0U) {
      return 0.0;
    }
    const double b_mean = b_sum / static_cast<double>(b_cnt);
    const double i_mean = i_sum / static_cast<double>(i_cnt);
    if (b_mean <= i_mean) {
      return 0.0;
    }
    const double delta = b_mean - i_mean;
    const double weight = std::min(1.0, delta / 0.03);
    return weight * (delta / std::max(i_mean, 0.025));
  };

  m.tile_seam_score = std::max({seam_excess(bx80_sum, bx80_cnt, ix_sum, ix_cnt),
                                seam_excess(bx32_sum, bx32_cnt, ix_sum, ix_cnt),
                                seam_excess(by16_sum, by16_cnt, iy_sum, iy_cnt),
                                seam_excess(by32_sum, by32_cnt, iy_sum, iy_cnt)});
  m.geometry_explosion_flat_span_ratio =
      ComputeGeometryExplosionFlatSpanRatio(image, luma, m.non_black_ratio, m.dominant_color_ratio);

  {
    FlatOcclusionBandResult band =
        DetectFlatOcclusionBand(w, h, luma, m.unique_colors_5bit, m.non_black_ratio);
    m.flat_occlusion_band_ratio = band.flat_occlusion_band_ratio;
    m.max_abrupt_edge_run_ratio = band.max_abrupt_edge_run_ratio;
    m.flat_occlusion_band_orientation = std::move(band.orientation);
    m.flat_occlusion_band_bounds_norm = band.bounds_norm;
  }

  if (prev_image != nullptr && !prev_image->empty() && prev_image->width == w &&
      prev_image->height == h) {
    m.has_prev_comparison = true;
    m.frame_diff_mad = ComputeFrameDiffMad(image, *prev_image);
    m.consecutive_ssim = ComputeMeanSsim(image, *prev_image);
    if (prev_metrics != nullptr) {
      m.luma_delta_from_prev = std::fabs(m.mean_luma - prev_metrics->mean_luma);
    } else {
      double prev_luma_sum = 0.0;
      for (std::size_t i = 0U; i < pixels; ++i) {
        const std::size_t off = i * 4U;
        prev_luma_sum += PixelLuma01(prev_image->rgba[off], prev_image->rgba[off + 1U],
                                     prev_image->rgba[off + 2U]);
      }
      m.luma_delta_from_prev = std::fabs(m.mean_luma - (prev_luma_sum * inv_pixels));
    }
  }

  return m;
}

double FrameQualityAnalyzer::ComputeColorHistogramDistance(const RgbaImage& a,
                                                           const RgbaImage& b) noexcept {
  if (a.empty() || b.empty()) {
    return 1.0;
  }

  constexpr std::size_t k_h_bins = 12U;
  constexpr std::size_t k_s_bins = 4U;
  constexpr std::size_t k_v_bins = 4U;
  constexpr std::size_t k_hsv_bins = k_h_bins * k_s_bins * k_v_bins;  // 192
  constexpr std::size_t k_rgb_bins = 16U;

  struct ColorHist {
    std::array<double, k_hsv_bins> hsv{};
    std::array<double, k_rgb_bins * 3U> rgb{};
  };

  const auto add_linear_1d = [](double* bins, std::size_t num_bins, double norm_val,
                                double weight) noexcept {
    const double pos = std::clamp(norm_val, 0.0, 1.0) * static_cast<double>(num_bins - 1U);
    const auto lo = static_cast<std::size_t>(std::floor(pos));
    const std::size_t hi = std::min(lo + 1U, num_bins - 1U);
    const double frac = pos - static_cast<double>(lo);
    bins[lo] += weight * (1.0 - frac);
    bins[hi] += weight * frac;
  };

  const auto build_hist = [&](const RgbaImage& img) noexcept -> ColorHist {
    ColorHist h{};
    const std::size_t pixels = img.pixel_count();
    if (pixels == 0U) {
      return h;
    }
    const double inv_n = 1.0 / static_cast<double>(pixels);
    const double inv_3n = inv_n / 3.0;
    for (std::size_t i = 0U; i < pixels; ++i) {
      const std::size_t off = i * 4U;
      const double r = static_cast<double>(img.rgba[off + 0U]) / 255.0;
      const double g = static_cast<double>(img.rgba[off + 1U]) / 255.0;
      const double b = static_cast<double>(img.rgba[off + 2U]) / 255.0;

      // Soft linear bin voting eliminates hard bin-edge cliffs under +/-1..3 LSB video/YCbCr
      // quantization noise on flat backgrounds while preserving full sensitivity to true shifts.
      add_linear_1d(&h.rgb[0U], k_rgb_bins, r, inv_3n);
      add_linear_1d(&h.rgb[k_rgb_bins], k_rgb_bins, g, inv_3n);
      add_linear_1d(&h.rgb[2U * k_rgb_bins], k_rgb_bins, b, inv_3n);

      const double cmax = std::max({r, g, b});
      const double cmin = std::min({r, g, b});
      const double delta = cmax - cmin;

      const double sat = (cmax > 1e-6) ? (delta / cmax) : 0.0;
      const double val = cmax;

      std::size_t h0 = 0U;
      std::size_t h1 = 0U;
      double hf = 0.0;
      if (sat >= 0.04 && delta > 1e-6) {
        double hue = 0.0;
        if (cmax == r) {
          hue = std::fmod((g - b) / delta, 6.0);
        } else if (cmax == g) {
          hue = ((b - r) / delta) + 2.0;
        } else {
          hue = ((r - g) / delta) + 4.0;
        }
        hue /= 6.0;
        if (hue < 0.0) {
          hue += 1.0;
        }
        const double h_pos = std::clamp(hue, 0.0, 1.0 - 1e-12) * static_cast<double>(k_h_bins);
        const double h_floor = std::floor(h_pos);
        h0 = static_cast<std::size_t>(h_floor) % k_h_bins;
        h1 = (h0 + 1U) % k_h_bins;
        hf = h_pos - h_floor;
      }

      const double s_pos = std::clamp(sat, 0.0, 1.0) * static_cast<double>(k_s_bins - 1U);
      const auto s0 = static_cast<std::size_t>(std::floor(s_pos));
      const std::size_t s1 = std::min(s0 + 1U, k_s_bins - 1U);
      const double sf = s_pos - static_cast<double>(s0);

      const double v_pos = std::clamp(val, 0.0, 1.0) * static_cast<double>(k_v_bins - 1U);
      const auto v0 = static_cast<std::size_t>(std::floor(v_pos));
      const std::size_t v1 = std::min(v0 + 1U, k_v_bins - 1U);
      const double vf = v_pos - static_cast<double>(v0);

      const double wh0 = (1.0 - hf) * inv_n;
      const double wh1 = hf * inv_n;
      const double ws0 = 1.0 - sf;
      const double ws1 = sf;
      const double wv0 = 1.0 - vf;
      const double wv1 = vf;

      const auto add_sv = [&](std::size_t hb, double wh) noexcept {
        const std::size_t base0 = (hb * k_s_bins + s0) * k_v_bins;
        const std::size_t base1 = (hb * k_s_bins + s1) * k_v_bins;
        h.hsv[base0 + v0] += wh * ws0 * wv0;
        h.hsv[base0 + v1] += wh * ws0 * wv1;
        h.hsv[base1 + v0] += wh * ws1 * wv0;
        h.hsv[base1 + v1] += wh * ws1 * wv1;
      };
      add_sv(h0, wh0);
      add_sv(h1, wh1);
    }
    return h;
  };

  const ColorHist ha = build_hist(a);
  const ColorHist hb = build_hist(b);

  double bc_hsv = 0.0;
  for (std::size_t i = 0U; i < k_hsv_bins; ++i) {
    bc_hsv += std::sqrt(ha.hsv[i] * hb.hsv[i]);
  }
  double bc_rgb = 0.0;
  for (std::size_t i = 0U; i < k_rgb_bins * 3U; ++i) {
    bc_rgb += std::sqrt(ha.rgb[i] * hb.rgb[i]);
  }

  const double d_hsv = std::sqrt(std::clamp(1.0 - bc_hsv, 0.0, 1.0));
  const double d_rgb = std::sqrt(std::clamp(1.0 - bc_rgb, 0.0, 1.0));
  return std::clamp(std::max(d_hsv, d_rgb), 0.0, 1.0);
}

double FrameQualityAnalyzer::ComputeStructuralLumaSsim(const RgbaImage& a, const RgbaImage& b,
                                                       std::uint32_t downsample_factor) {
  if (a.empty() || b.empty()) {
    return 0.0;
  }
  const std::uint32_t factor = std::max<std::uint32_t>(1U, downsample_factor);
  const std::uint32_t min_w = std::min(a.width, b.width);
  const std::uint32_t min_h = std::min(a.height, b.height);
  const std::uint32_t hi_w = std::min<std::uint32_t>(320U, min_w);
  const std::uint32_t hi_h = std::min<std::uint32_t>(180U, min_h);
  const std::uint32_t lo_w = std::min<std::uint32_t>(8U, hi_w);
  const std::uint32_t lo_h = std::min<std::uint32_t>(8U, hi_h);
  const std::uint32_t dst_w = std::clamp(min_w / factor, lo_w, hi_w);
  const std::uint32_t dst_h = std::clamp(min_h / factor, lo_h, hi_h);

  const RgbaImage da = BoxDownsampleRgba(a, dst_w, dst_h);
  const RgbaImage db = BoxDownsampleRgba(b, dst_w, dst_h);
  return ComputeMeanSsim(da, db);
}

GoldenCompareResult FrameQualityAnalyzer::CompareAgainstGolden(const RgbaImage& actual,
                                                               const RgbaImage& golden,
                                                               std::uint8_t pixel_tolerance,
                                                               bool allow_resize) {
  GoldenCompareResult res{};
  if (actual.empty() || golden.empty()) {
    res.error_message = "Empty image passed to CompareAgainstGolden";
    return res;
  }

  RgbaImage resized_golden;
  const RgbaImage* target_golden = &golden;
  if (actual.width != golden.width || actual.height != golden.height) {
    if (!allow_resize) {
      res.error_message = "Image dimension mismatch: actual=" + std::to_string(actual.width) + "x" +
                          std::to_string(actual.height) +
                          " golden=" + std::to_string(golden.width) + "x" +
                          std::to_string(golden.height);
      return res;
    }
    resized_golden = ResizeRgbaBilinear(golden, actual.width, actual.height);
    target_golden = &resized_golden;
  }

  const std::size_t pixels = actual.pixel_count();
  res.diff_heatmap.width = actual.width;
  res.diff_heatmap.height = actual.height;
  res.diff_heatmap.rgba.resize(pixels * 4U);

  double sq_err_sum = 0.0;
  std::uint8_t max_err = 0U;
  std::uint64_t mismatched_pixels = 0U;

  for (std::size_t i = 0U; i < pixels; ++i) {
    const std::size_t off = i * 4U;
    const int dr = std::abs(static_cast<int>(actual.rgba[off + 0U]) -
                            static_cast<int>(target_golden->rgba[off + 0U]));
    const int dg = std::abs(static_cast<int>(actual.rgba[off + 1U]) -
                            static_cast<int>(target_golden->rgba[off + 1U]));
    const int db = std::abs(static_cast<int>(actual.rgba[off + 2U]) -
                            static_cast<int>(target_golden->rgba[off + 2U]));
    sq_err_sum += static_cast<double>(dr * dr + dg * dg + db * db);

    const auto px_max = static_cast<std::uint8_t>(std::max({dr, dg, db}));
    max_err = std::max(max_err, px_max);

    if (px_max > pixel_tolerance) {
      ++mismatched_pixels;
      const int amp = std::min(255, static_cast<int>(px_max) * 4);
      res.diff_heatmap.rgba[off + 0U] = 255U;
      res.diff_heatmap.rgba[off + 1U] = static_cast<std::uint8_t>(255 - amp);
      res.diff_heatmap.rgba[off + 2U] = 0U;
      res.diff_heatmap.rgba[off + 3U] = 255U;
    } else {
      const auto bg = static_cast<std::uint8_t>(
          PixelLuma255(actual.rgba[off + 0U], actual.rgba[off + 1U], actual.rgba[off + 2U]) * 0.25);
      res.diff_heatmap.rgba[off + 0U] = bg;
      res.diff_heatmap.rgba[off + 1U] = bg;
      res.diff_heatmap.rgba[off + 2U] = bg;
      res.diff_heatmap.rgba[off + 3U] = 255U;
    }
  }

  const double mse = sq_err_sum / (static_cast<double>(pixels) * 3.0);
  res.psnr_db = (mse <= 1e-12) ? 99.99 : std::min(99.99, 10.0 * std::log10((255.0 * 255.0) / mse));
  res.ssim = ComputeMeanSsim(actual, *target_golden);
  res.color_hist_distance = ComputeColorHistogramDistance(actual, golden);
  res.structural_ssim = ComputeStructuralLumaSsim(actual, golden, 4U);
  res.max_abs_channel_error = max_err;
  res.mismatched_pixel_ratio = static_cast<double>(mismatched_pixels) / static_cast<double>(pixels);
  res.ok = true;
  return res;
}

TierDifferentialResult FrameQualityAnalyzer::CompareTierFrames(
    std::span<const std::uint8_t> tier_a_rgba, std::span<const std::uint8_t> tier_b_rgba,
    std::uint32_t width, std::uint32_t height, double min_ssim, double max_color_hist_distance,
    std::uint8_t pixel_tolerance) {
  TierDifferentialResult out{};
  const std::size_t expected_bytes =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U;
  if (width == 0U || height == 0U || tier_a_rgba.size() != expected_bytes ||
      tier_b_rgba.size() != expected_bytes) {
    out.error_message = "Invalid Tier-A / Tier-B RGBA8 buffer dimensions";
    return out;
  }

  RgbaImage img_a{
      .width = width,
      .height = height,
      .rgba = std::vector<std::uint8_t>(tier_a_rgba.begin(), tier_a_rgba.end()),
  };
  RgbaImage img_b{
      .width = width,
      .height = height,
      .rgba = std::vector<std::uint8_t>(tier_b_rgba.begin(), tier_b_rgba.end()),
  };

  const GoldenCompareResult cmp =
      CompareAgainstGolden(img_a, img_b, pixel_tolerance, /*allow_resize=*/false);
  if (!cmp.ok) {
    out.error_message = cmp.error_message;
    return out;
  }

  out.ok = true;
  out.ssim = cmp.ssim;
  out.structural_ssim = cmp.structural_ssim;
  out.psnr_db = cmp.psnr_db;
  out.color_hist_distance = cmp.color_hist_distance;
  out.max_abs_channel_error = cmp.max_abs_channel_error;
  out.mismatched_pixel_ratio = cmp.mismatched_pixel_ratio;
  out.diff_heatmap = cmp.diff_heatmap;
  out.matches = (out.ssim >= min_ssim) && (out.color_hist_distance <= max_color_hist_distance);

  if (out.matches) {
    out.diagnosis = "Tier-A Native TBDR matches Tier-B Bit-Exact ROV within tolerance";
  } else {
    out.diagnosis =
        "Tier-A TBDR diverged from Tier-B Bit-Exact ROV (inspect 7e3 FP10, 20e4 "
        "depth, PWL gamma, or eDRAM tile aliasing and escalate pass to Tier-B ROV)";
  }
  return out;
}

RgbaImage FrameQualityAnalyzer::CropNormalizedRoi(const RgbaImage& image, double x0, double y0,
                                                  double x1, double y1) {
  if (image.empty() || !std::isfinite(x0) || !std::isfinite(y0) || !std::isfinite(x1) ||
      !std::isfinite(y1)) {
    return {};
  }
  const double cx0 = std::clamp(x0, 0.0, 1.0);
  const double cy0 = std::clamp(y0, 0.0, 1.0);
  const double cx1 = std::clamp(x1, 0.0, 1.0);
  const double cy1 = std::clamp(y1, 0.0, 1.0);
  if (cx0 >= cx1 || cy0 >= cy1) {
    return {};
  }

  const auto px0 = std::min<std::uint32_t>(
      image.width - 1U,
      static_cast<std::uint32_t>(std::floor(cx0 * static_cast<double>(image.width))));
  const auto py0 = std::min<std::uint32_t>(
      image.height - 1U,
      static_cast<std::uint32_t>(std::floor(cy0 * static_cast<double>(image.height))));
  const auto px1 = std::clamp<std::uint32_t>(
      static_cast<std::uint32_t>(std::ceil(cx1 * static_cast<double>(image.width))), px0 + 1U,
      image.width);
  const auto py1 = std::clamp<std::uint32_t>(
      static_cast<std::uint32_t>(std::ceil(cy1 * static_cast<double>(image.height))), py0 + 1U,
      image.height);

  const std::uint32_t crop_w = px1 - px0;
  const std::uint32_t crop_h = py1 - py0;
  RgbaImage out{};
  out.width = crop_w;
  out.height = crop_h;
  out.rgba.resize(static_cast<std::size_t>(crop_w) * static_cast<std::size_t>(crop_h) * 4U);

  const std::size_t row_bytes = static_cast<std::size_t>(crop_w) * 4U;
  for (std::uint32_t ry = 0U; ry < crop_h; ++ry) {
    const std::size_t src_off = (static_cast<std::size_t>(py0 + ry) * image.width + px0) * 4U;
    const std::size_t dst_off = static_cast<std::size_t>(ry) * row_bytes;
    std::memcpy(out.rgba.data() + dst_off, image.rgba.data() + src_off, row_bytes);
  }
  return out;
}

std::vector<PlaytestIssue> FrameQualityAnalyzer::EvaluateRoiAssertions(
    const RgbaImage& image, std::span<const PlaytestRoiAssertion> rois, std::size_t step_index,
    std::uint64_t frame_index, std::string_view screenshot_path, std::string_view diff_path) {
  std::vector<PlaytestIssue> issues;
  if (rois.empty()) {
    return issues;
  }

  const auto fmt_num = [](double v) {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(4) << v;
    return oss.str();
  };

  for (std::size_t i = 0U; i < rois.size(); ++i) {
    const PlaytestRoiAssertion& roi = rois[i];
    const std::string roi_name = roi.name.empty() ? ("roi_" + std::to_string(i)) : roi.name;
    const RgbaImage cropped = CropNormalizedRoi(image, roi.x0, roi.y0, roi.x1, roi.y1);
    if (cropped.empty()) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kAssertionFailed,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = 0.0,
          .threshold = 1.0,
          .diagnosis = "roi '" + roi_name + "' failed: empty source image or invalid ROI bounds",
          .suggested_subsystem = "tests/playtest (roi configuration)",
      });
      continue;
    }

    const FrameVisualMetrics rm = Analyze(cropped);
    const auto fail_roi = [&](double actual, double expected, const char* cmp_op,
                              std::string_view metric_name, std::string subsys) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kAssertionFailed,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = actual,
          .threshold = expected,
          .diagnosis = "roi '" + roi_name + "' " + std::string(metric_name) + " failed: actual=" +
                       fmt_num(actual) + " " + cmp_op + " expected=" + fmt_num(expected),
          .suggested_subsystem = std::move(subsys),
      });
    };

    if (roi.min_non_black_ratio.has_value() && rm.non_black_ratio < *roi.min_non_black_ratio) {
      fail_roi(rm.non_black_ratio, *roi.min_non_black_ratio, "<", "min_non_black_ratio",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI missing draw or text/HUD visibility)");
    }
    if (roi.max_non_black_ratio.has_value() && rm.non_black_ratio > *roi.max_non_black_ratio) {
      fail_roi(rm.non_black_ratio, *roi.max_non_black_ratio, ">", "max_non_black_ratio",
               "xello-gpu-metal4 (ROI unexpected non-black bleed / margin artifact)");
    }
    if (roi.min_edge_energy.has_value() && rm.edge_energy < *roi.min_edge_energy) {
      fail_roi(rm.edge_energy, *roi.min_edge_energy, "<", "min_edge_energy",
               "xello-cpu-a64 / xello-gpu-ucode (ROI missing glyph/HUD detail)");
    }
    if (roi.max_edge_energy.has_value() && rm.edge_energy > *roi.max_edge_energy) {
      fail_roi(rm.edge_energy, *roi.max_edge_energy, ">", "max_edge_energy",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI high-frequency noise / glyph scramble)");
    }
    if (roi.max_dominant_color_ratio.has_value() &&
        rm.dominant_color_ratio > *roi.max_dominant_color_ratio) {
      fail_roi(rm.dominant_color_ratio, *roi.max_dominant_color_ratio, ">",
               "max_dominant_color_ratio",
               "xello-gpu-metal4 (ROI flat fill / missing texture detail)");
    }
    if (roi.min_unique_colors_5bit.has_value() &&
        rm.unique_colors_5bit < *roi.min_unique_colors_5bit) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kAssertionFailed,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = static_cast<double>(rm.unique_colors_5bit),
          .threshold = static_cast<double>(*roi.min_unique_colors_5bit),
          .diagnosis = "roi '" + roi_name + "' min_unique_colors_5bit failed: actual=" +
                       std::to_string(rm.unique_colors_5bit) +
                       " < expected=" + std::to_string(*roi.min_unique_colors_5bit),
          .suggested_subsystem = "xello-gpu-metal4 (ROI palette collapse / missing shading)",
      });
    }
    if (roi.min_mean_luma.has_value() && rm.mean_luma < *roi.min_mean_luma) {
      fail_roi(rm.mean_luma, *roi.min_mean_luma, "<", "min_mean_luma",
               "xello-gpu-metal4 (ROI crushed luminance / gamma)");
    }
    if (roi.max_mean_luma.has_value() && rm.mean_luma > *roi.max_mean_luma) {
      fail_roi(rm.mean_luma, *roi.max_mean_luma, ">", "max_mean_luma",
               "xello-gpu-metal4 (ROI blown-out luminance / double-gamma)");
    }
    if (roi.min_r_mean.has_value() && rm.r_mean < *roi.min_r_mean) {
      fail_roi(rm.r_mean, *roi.min_r_mean, "<", "min_r_mean",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI missing red fill / color swizzle / blend)");
    }
    if (roi.max_r_mean.has_value() && rm.r_mean > *roi.max_r_mean) {
      fail_roi(rm.r_mean, *roi.max_r_mean, ">", "max_r_mean",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI unexpected red bleed / channel swap)");
    }
    if (roi.min_g_mean.has_value() && rm.g_mean < *roi.min_g_mean) {
      fail_roi(
          rm.g_mean, *roi.min_g_mean, "<", "min_g_mean",
          "xello-gpu-metal4 / xello-gpu-ucode (ROI missing green fill / color swizzle / blend)");
    }
    if (roi.max_g_mean.has_value() && rm.g_mean > *roi.max_g_mean) {
      fail_roi(rm.g_mean, *roi.max_g_mean, ">", "max_g_mean",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI unexpected green bleed / channel swap)");
    }
    if (roi.min_b_mean.has_value() && rm.b_mean < *roi.min_b_mean) {
      fail_roi(
          rm.b_mean, *roi.min_b_mean, "<", "min_b_mean",
          "xello-gpu-metal4 / xello-gpu-ucode (ROI missing blue fill / color swizzle / blend)");
    }
    if (roi.max_b_mean.has_value() && rm.b_mean > *roi.max_b_mean) {
      fail_roi(rm.b_mean, *roi.max_b_mean, ">", "max_b_mean",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI unexpected blue bleed / channel swap)");
    }
    if (roi.min_saturation.has_value() && rm.mean_saturation < *roi.min_saturation) {
      fail_roi(rm.mean_saturation, *roi.min_saturation, "<", "min_saturation",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI desaturated / empty UI fill)");
    }
    if (roi.max_saturation.has_value() && rm.mean_saturation > *roi.max_saturation) {
      fail_roi(rm.mean_saturation, *roi.max_saturation, ">", "max_saturation",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI unexpected chroma / oversaturated UI)");
    }
    if (roi.dominant_channel.has_value() && rm.dominant_channel != *roi.dominant_channel) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kAssertionFailed,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = rm.channel_dominance_ratio,
          .threshold = roi.min_channel_dominance_ratio.value_or(1.15),
          .diagnosis = "roi '" + roi_name + "' dominant_channel failed: actual='" +
                       rm.dominant_channel + "' (ratio=" + fmt_num(rm.channel_dominance_ratio) +
                       ") != expected='" + *roi.dominant_channel + "'",
          .suggested_subsystem =
              "xello-gpu-metal4 / xello-gpu-ucode (ROI UI fill color / blend / SQ_TEX swizzle)",
      });
    }
    if (roi.min_channel_dominance_ratio.has_value() &&
        rm.channel_dominance_ratio < *roi.min_channel_dominance_ratio) {
      fail_roi(rm.channel_dominance_ratio, *roi.min_channel_dominance_ratio, "<",
               "min_channel_dominance_ratio",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI weak dominant channel / missing UI fill)");
    }
    if (roi.max_flat_occlusion_band_ratio.has_value() &&
        rm.flat_occlusion_band_ratio > *roi.max_flat_occlusion_band_ratio) {
      fail_roi(rm.flat_occlusion_band_ratio, *roi.max_flat_occlusion_band_ratio, ">",
               "max_flat_occlusion_band_ratio",
               "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / overlay "
               "draw)");
    }

    const std::array<double, 2U> centroid =
        (rm.edge_energy > 0.002) ? rm.edge_centroid_norm : rm.luma_centroid_norm;
    if (roi.min_centroid_x.has_value() && centroid[0] < *roi.min_centroid_x) {
      fail_roi(centroid[0], *roi.min_centroid_x, "<", "min_centroid_x",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI horizontal shift / viewport alignment)");
    }
    if (roi.max_centroid_x.has_value() && centroid[0] > *roi.max_centroid_x) {
      fail_roi(centroid[0], *roi.max_centroid_x, ">", "max_centroid_x",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI horizontal shift / viewport alignment)");
    }
    if (roi.min_centroid_y.has_value() && centroid[1] < *roi.min_centroid_y) {
      fail_roi(centroid[1], *roi.min_centroid_y, "<", "min_centroid_y",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI vertical shift / viewport alignment)");
    }
    if (roi.max_centroid_y.has_value() && centroid[1] > *roi.max_centroid_y) {
      fail_roi(centroid[1], *roi.max_centroid_y, ">", "max_centroid_y",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI vertical shift / viewport alignment)");
    }
    if (roi.max_border_clip_ratio.has_value()) {
      const double max_clip = std::max({rm.border_clip_ratios[0], rm.border_clip_ratios[1],
                                        rm.border_clip_ratios[2], rm.border_clip_ratios[3]});
      if (max_clip > *roi.max_border_clip_ratio) {
        fail_roi(max_clip, *roi.max_border_clip_ratio, ">", "max_border_clip_ratio",
                 "xello-gpu-metal4 / xello-gpu-ucode (ROI UI text/widget clipped against border)");
      }
    }
    if (roi.max_horizontal_asymmetry.has_value() &&
        rm.horizontal_asymmetry > *roi.max_horizontal_asymmetry) {
      fail_roi(rm.horizontal_asymmetry, *roi.max_horizontal_asymmetry, ">",
               "max_horizontal_asymmetry",
               "xello-gpu-metal4 / xello-gpu-ucode (ROI UI widget off-center / asymmetric layout)");
    }
  }
  return issues;
}

std::vector<PlaytestIssue> FrameQualityAnalyzer::DetectVisualAnomalies(
    const FrameVisualMetrics& metrics, std::size_t step_index, std::uint64_t frame_index,
    std::string_view screenshot_path, std::string_view diff_path,
    const VisualAnalyzerThresholds& thresholds, bool check_frozen) {
  std::vector<PlaytestIssue> issues;

  if (metrics.width == 0U || metrics.height == 0U) {
    return issues;
  }

  if (metrics.non_black_ratio < thresholds.black_screen_non_black_ratio) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kBlackScreen,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.non_black_ratio,
        .threshold = thresholds.black_screen_non_black_ratio,
        .diagnosis = "Captured frame is effectively black (<0.5% non-black pixels)",
        .suggested_subsystem = "xello-gpu-metal4 (eDRAM resolve / VdSwap / shader output)",
    });
  } else if (metrics.dominant_color_ratio >= thresholds.flat_solid_dominant_ratio &&
             metrics.edge_energy <= thresholds.flat_solid_max_edge_energy) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kWarning,
        .category = IssueCategory::kFlatSolidFrame,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.dominant_color_ratio,
        .threshold = thresholds.flat_solid_dominant_ratio,
        .diagnosis = "Captured frame is a flat solid color with near-zero edge energy "
                     "(clear-only pass or missing geometry)",
        .suggested_subsystem = "xello-gpu-metal4 (PM4 draws / vertex fetch / culling)",
    });
  }

  if (metrics.magenta_missing_shader_ratio >= thresholds.max_magenta_ratio) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kMagentaErrorFill,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.magenta_missing_shader_ratio,
        .threshold = thresholds.max_magenta_ratio,
        .diagnosis = "Significant hot-pink/magenta fill detected (uninitialized texture or "
                     "fallback error shader)",
        .suggested_subsystem = "xello-gpu-ucode / xello-gpu-metal4 (MSL4 shader or texture bind)",
    });
  }

  {
    const std::uint8_t peak_rgb = std::max({metrics.r_max, metrics.g_max, metrics.b_max});
    const std::uint32_t dead_rgb_channels = (metrics.r_max == 0U ? 1U : 0U) +
                                            (metrics.g_max == 0U ? 1U : 0U) +
                                            (metrics.b_max == 0U ? 1U : 0U);
    const std::uint32_t active_rgb_channels = 3U - dead_rgb_channels;
    if (metrics.non_black_ratio >= thresholds.black_screen_non_black_ratio &&
        peak_rgb >= thresholds.dead_channel_min_active_max &&
        metrics.unique_colors_5bit >= thresholds.dead_channel_min_unique_colors_5bit &&
        dead_rgb_channels >= 1U && dead_rgb_channels <= 2U &&
        (active_rgb_channels >= 2U ||
         metrics.edge_energy > thresholds.flat_solid_max_edge_energy)) {
      std::string dead_names;
      if (metrics.r_max == 0U) {
        dead_names.push_back('R');
      }
      if (metrics.g_max == 0U) {
        if (!dead_names.empty()) {
          dead_names.push_back(',');
        }
        dead_names.push_back('G');
      }
      if (metrics.b_max == 0U) {
        if (!dead_names.empty()) {
          dead_names.push_back(',');
        }
        dead_names.push_back('B');
      }
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kWarning,
          .category = IssueCategory::kDeadColorChannel,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = static_cast<double>(dead_rgb_channels),
          .threshold = 0.0,
          .diagnosis = "Non-black textured frame has dead RGB channel(s) [" + dead_names +
                       "] (r_max=" + std::to_string(metrics.r_max) + ", g_max=" +
                       std::to_string(metrics.g_max) + ", b_max=" + std::to_string(metrics.b_max) +
                       ", unique_colors_5bit=" + std::to_string(metrics.unique_colors_5bit) + ")",
          .suggested_subsystem = "xello-gpu-metal4 (SQ_TEX swizzle / channel mask)",
      });
    }
  }

  if (metrics.tile_seam_score > thresholds.max_tile_seam_score) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kTileSeamCorruption,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.tile_seam_score,
        .threshold = thresholds.max_tile_seam_score,
        .diagnosis = "Periodic discontinuity detected on Xenos 80x16 eDRAM or 32x32 texture tile "
                     "boundaries",
        .suggested_subsystem = "xello-gpu-metal4 (TextureCache untiling / eDRAM resolve stride)",
    });
  }

  if (metrics.geometry_explosion_flat_span_ratio > thresholds.max_geometry_explosion_span_ratio) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kWarning,
        .category = IssueCategory::kGeometryExplosionSuspect,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.geometry_explosion_flat_span_ratio,
        .threshold = thresholds.max_geometry_explosion_span_ratio,
        .diagnosis = "Suspected 3D geometry vertex explosion: central active viewport dominated by "
                     "long flat/Gouraud polygon wedge spans",
        .suggested_subsystem = "cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)",
    });
  }

  if (metrics.flat_occlusion_band_ratio > thresholds.max_flat_occlusion_band_ratio) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kWarning,
        .category = IssueCategory::kFlatOcclusionBand,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.flat_occlusion_band_ratio,
        .threshold = thresholds.max_flat_occlusion_band_ratio,
        .diagnosis = "Abrupt hard-cut " + metrics.flat_occlusion_band_orientation +
                     " flat occlusion band detected (possible scissor/viewport cut, eDRAM resolve "
                     "height mismatch, or fullscreen overlay artifact)",
        .suggested_subsystem =
            "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / overlay draw)",
    });
  }

  if (metrics.has_prev_comparison) {
    if (check_frozen && metrics.frame_diff_mad <= thresholds.frozen_frame_max_mad &&
        metrics.consecutive_ssim >= thresholds.frozen_frame_min_ssim) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kWarning,
          .category = IssueCategory::kFrozenFrame,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = metrics.frame_diff_mad,
          .threshold = thresholds.frozen_frame_max_mad,
          .diagnosis = "Consecutive captured frames are pixel-identical (possible frozen frame, "
                       "stuck loading screen, or unresponsive menu)",
          .suggested_subsystem = "xello-kernel / xello-hid (VBlank, sync, or input delivery)",
      });
    }
    if (metrics.luma_delta_from_prev >= thresholds.flicker_min_luma_delta &&
        metrics.consecutive_ssim <= thresholds.flicker_max_ssim) {
      issues.push_back(PlaytestIssue{
          .severity = IssueSeverity::kError,
          .category = IssueCategory::kFlickerSpike,
          .step_index = step_index,
          .frame_index = frame_index,
          .screenshot_path = std::string(screenshot_path),
          .diff_path = std::string(diff_path),
          .metric_value = metrics.luma_delta_from_prev,
          .threshold = thresholds.flicker_min_luma_delta,
          .diagnosis = "Severe frame-to-frame luminance spike detected (strobing, missing "
                       "barrier, or double-buffer race)",
          .suggested_subsystem = "xello-gpu-metal4 (MTL4VisibilityOptions barriers / eDRAM)",
      });
    }
  }

  if (metrics.has_golden_comparison && thresholds.default_min_golden_ssim > 0.0 &&
      metrics.golden_ssim < thresholds.default_min_golden_ssim) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kGoldenSsimRegression,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.golden_ssim,
        .threshold = thresholds.default_min_golden_ssim,
        .diagnosis = "Frame SSIM regressed below golden reference threshold",
        .suggested_subsystem = "xello-gpu-metal4 (inspect diff heatmap)",
    });
  }

  if (metrics.has_golden_comparison && thresholds.min_ref_structural_ssim > 0.0 &&
      metrics.ref_structural_ssim < thresholds.min_ref_structural_ssim) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kGoldenSsimRegression,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.ref_structural_ssim,
        .threshold = thresholds.min_ref_structural_ssim,
        .diagnosis = "Downsampled structural luma SSIM regressed below real-hardware reference "
                     "threshold (geometry, lighting, or layout mismatch)",
        .suggested_subsystem = "xello-gpu-metal4 (geometry / lighting / layout)",
    });
  }

  if (metrics.has_golden_comparison && thresholds.max_ref_color_hist_distance < 1.0 &&
      metrics.ref_color_hist_distance > thresholds.max_ref_color_hist_distance) {
    issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kGoldenSsimRegression,
        .step_index = step_index,
        .frame_index = frame_index,
        .screenshot_path = std::string(screenshot_path),
        .diff_path = std::string(diff_path),
        .metric_value = metrics.ref_color_hist_distance,
        .threshold = thresholds.max_ref_color_hist_distance,
        .diagnosis = "Perceptual HSV/RGB color-histogram distance exceeded real-hardware "
                     "reference threshold (gamma/PWL, 7e3 HDR, or channel-swap bug)",
        .suggested_subsystem = "xello-gpu-metal4 (PWL gamma / 7e3 / channel swizzle)",
    });
  }

  return issues;
}

}  // namespace xello::runtime
