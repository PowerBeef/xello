// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "playtest_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xello::runtime {

namespace detail {

[[nodiscard]] double PercentileSorted(const std::vector<double>& sorted, double pct) noexcept {
  if (sorted.empty()) {
    return 0.0;
  }
  if (sorted.size() == 1U) {
    return sorted.front();
  }
  const double pos = std::clamp(pct, 0.0, 1.0) * static_cast<double>(sorted.size() - 1U);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

}  // namespace detail

namespace {

using detail::EqualsIgnoreCaseAscii;
using detail::PercentileSorted;

constexpr double k_stall_min_duration_ms = 3000.0;
constexpr double k_min_input_response_mad = 0.035;
constexpr double k_min_input_response_luma_delta = 0.04;
constexpr double k_max_input_response_ssim = 0.92;
constexpr double k_min_input_response_draw_rate_delta = 0.15;

[[nodiscard]] bool ContainsIgnoreCaseAscii(std::string_view haystack,
                                           std::string_view needle) noexcept {
  if (needle.empty() || needle.size() > haystack.size()) {
    return false;
  }
  for (std::size_t i = 0U; i + needle.size() <= haystack.size(); ++i) {
    bool match = true;
    for (std::size_t j = 0U; j < needle.size(); ++j) {
      const auto hc = static_cast<unsigned char>(haystack[i + j]);
      const auto nc = static_cast<unsigned char>(needle[j]);
      const unsigned char hl = (hc >= 'A' && hc <= 'Z') ? static_cast<unsigned char>(hc + 32U) : hc;
      const unsigned char nl = (nc >= 'A' && nc <= 'Z') ? static_cast<unsigned char>(nc + 32U) : nc;
      if (hl != nl) {
        match = false;
        break;
      }
    }
    if (match) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool IsEarlyLoadingLabel(std::string_view label) noexcept {
  return ContainsIgnoreCaseAscii(label, "boot") || ContainsIgnoreCaseAscii(label, "splash") ||
         ContainsIgnoreCaseAscii(label, "load") || ContainsIgnoreCaseAscii(label, "intro") ||
         ContainsIgnoreCaseAscii(label, "fade");
}

[[nodiscard]] bool IsTransientLoadingVisualCategory(IssueCategory cat) noexcept {
  return cat == IssueCategory::kBlackScreen || cat == IssueCategory::kFlatSolidFrame ||
         cat == IssueCategory::kFrozenFrame;
}

// Returns true iff `iss` is a transient black/flat/frozen issue captured during early boot/loading
// (before warmup completion or on a loading/splash capture) AND the session later produced at
// least one settled steady-state non-black frame.
[[nodiscard]] bool IsTransientLoadingVisualIssue(const PlaytestReport& report,
                                                 const PlaytestIssue& iss) noexcept {
  if (!IsTransientLoadingVisualCategory(iss.category) || iss.frame_index == 0U) {
    return false;
  }
  const PlaytestCapturedFrame* target = nullptr;
  for (const PlaytestCapturedFrame& cf : report.frames) {
    if (cf.capture_index == iss.frame_index) {
      target = &cf;
      break;
    }
  }
  if (target == nullptr) {
    return false;
  }

  const double warmup_ms = report.perf.warmup_cutoff_ms;
  const bool target_is_early = ((warmup_ms > 0.0) && (target->timestamp_ms + 1e-9 < warmup_ms)) ||
                               IsEarlyLoadingLabel(target->label);
  if (!target_is_early) {
    return false;
  }

  for (const PlaytestCapturedFrame& later : report.frames) {
    if (later.capture_index <= target->capture_index) {
      continue;
    }
    if (later.source == "unavailable" || later.metrics.width == 0U || later.metrics.height == 0U ||
        later.metrics.non_black_ratio < 0.005) {
      continue;
    }
    if (warmup_ms <= 0.0 || later.timestamp_ms + 1e-9 >= warmup_ms) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool HasNonTransientErrors(const PlaytestReport& report) noexcept {
  if (report.issues.empty()) {
    return report.error_count > 0U;
  }
  for (const PlaytestIssue& iss : report.issues) {
    if (iss.severity == IssueSeverity::kError && !IsTransientLoadingVisualIssue(report, iss)) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool HasTimelineDrawRateShiftForStep(
    const std::vector<PlaytestSwapTimelinePoint>& timeline, std::size_t input_step_index,
    std::size_t next_input_step_index) noexcept {
  if (timeline.size() < 2U) {
    return false;
  }
  std::optional<double> pre_dps;
  std::optional<double> post_dps;

  for (std::size_t idx = 1U; idx < timeline.size(); ++idx) {
    const auto& prev = timeline[idx - 1U];
    const auto& cur = timeline[idx];
    if (cur.swaps <= prev.swaps || cur.draws < prev.draws) {
      continue;
    }
    const std::uint64_t ds = cur.swaps - prev.swaps;
    const std::uint64_t dd = cur.draws - prev.draws;
    if (ds == 0U || dd == 0U) {
      continue;
    }
    const double dps = static_cast<double>(dd) / static_cast<double>(ds);
    if (cur.step_index < input_step_index) {
      pre_dps = dps;
    } else if (cur.step_index >= input_step_index && cur.step_index < next_input_step_index) {
      post_dps = dps;
    }
  }

  if (!pre_dps.has_value() || !post_dps.has_value()) {
    return false;
  }
  const double rel_delta = std::fabs(*post_dps - *pre_dps) / std::max(1.0, *pre_dps);
  return rel_delta >= k_min_input_response_draw_rate_delta;
}

[[nodiscard]] bool CheckpointIdMatchesLabel(std::string_view checkpoint_id,
                                            std::string_view frame_label) noexcept {
  if (checkpoint_id.empty() || frame_label.empty()) {
    return false;
  }
  return frame_label == checkpoint_id || frame_label.starts_with(checkpoint_id);
}

}  // namespace

bool PlaytestHarness::DetectSwapTimelineStall(
    const std::vector<PlaytestSwapTimelinePoint>& timeline, std::string_view stop_reason,
    std::uint64_t* out_stall_swap, double* out_stall_since_ms) noexcept {
  if (out_stall_swap != nullptr) {
    *out_stall_swap = 0U;
  }
  if (out_stall_since_ms != nullptr) {
    *out_stall_since_ms = 0.0;
  }
  if (timeline.empty() || stop_reason == "title_terminated") {
    return false;
  }

  std::uint64_t best_swaps = 0U;
  std::uint64_t best_draws = 0U;
  double last_progress_ms = 0.0;

  for (const auto& pt : timeline) {
    // Reset progress epoch whenever an @0x0257 title relaunch (XamLoaderLaunchTitle) resets the
    // active graphics backend's swap/draw counters back down toward 0.
    const bool relaunched = (pt.swaps < best_swaps) || (pt.swaps == 0U && best_swaps > 0U) ||
                            (pt.draws < best_draws && pt.swaps <= best_swaps);
    if (relaunched) {
      best_swaps = pt.swaps;
      best_draws = pt.draws;
      last_progress_ms = pt.elapsed_ms;
      continue;
    }

    if (pt.swaps > best_swaps || pt.draws > best_draws) {
      best_swaps = std::max(best_swaps, pt.swaps);
      best_draws = std::max(best_draws, pt.draws);
      last_progress_ms = pt.elapsed_ms;
    }
  }

  const double final_ms = timeline.back().elapsed_ms;
  if (final_ms >= last_progress_ms && (final_ms - last_progress_ms) >= k_stall_min_duration_ms) {
    if (out_stall_swap != nullptr) {
      *out_stall_swap = best_swaps;
    }
    if (out_stall_since_ms != nullptr) {
      *out_stall_since_ms = last_progress_ms;
    }
    return true;
  }
  return false;
}

// ============================================================================
// Performance Statistics & Harness Entrypoints
// ============================================================================

double ComputeSteadyStateRssSlopeMiBPerMin(std::span<const RssSample> rss_samples,
                                           double warmup_fraction,
                                           std::uint64_t* out_steady_sample_count,
                                           double* out_warmup_cutoff_ms) noexcept {
  if (out_steady_sample_count != nullptr) {
    *out_steady_sample_count = 0U;
  }
  if (out_warmup_cutoff_ms != nullptr) {
    *out_warmup_cutoff_ms = 0.0;
  }
  if (rss_samples.size() < 2U) {
    return 0.0;
  }

  double t_min = std::numeric_limits<double>::infinity();
  double t_max = -std::numeric_limits<double>::infinity();
  std::uint64_t finite_count = 0U;
  for (const RssSample& s : rss_samples) {
    if (!std::isfinite(s.elapsed_ms) || !std::isfinite(s.rss_mib)) {
      continue;
    }
    t_min = std::min(t_min, s.elapsed_ms);
    t_max = std::max(t_max, s.elapsed_ms);
    ++finite_count;
  }
  if (finite_count < 2U || !(t_max > t_min)) {
    return 0.0;
  }

  const double wf = std::clamp(std::isfinite(warmup_fraction) ? warmup_fraction : 0.20, 0.0, 0.95);
  const double cutoff_ms = t_min + (wf * (t_max - t_min));
  if (out_warmup_cutoff_ms != nullptr) {
    *out_warmup_cutoff_ms = cutoff_ms;
  }

  double sum_t_min = 0.0;
  double sum_y = 0.0;
  double steady_t_first = std::numeric_limits<double>::infinity();
  double steady_t_last = -std::numeric_limits<double>::infinity();
  std::uint64_t steady_count = 0U;

  for (const RssSample& s : rss_samples) {
    if (!std::isfinite(s.elapsed_ms) || !std::isfinite(s.rss_mib)) {
      continue;
    }
    if (s.elapsed_ms + 1e-9 < cutoff_ms) {
      continue;
    }
    sum_t_min += s.elapsed_ms / 60000.0;
    sum_y += s.rss_mib;
    steady_t_first = std::min(steady_t_first, s.elapsed_ms);
    steady_t_last = std::max(steady_t_last, s.elapsed_ms);
    ++steady_count;
  }

  if (out_steady_sample_count != nullptr) {
    *out_steady_sample_count = steady_count;
  }
  if (steady_count < 2U || (steady_t_last - steady_t_first) < 1.0) {
    return 0.0;
  }

  const double inv_n = 1.0 / static_cast<double>(steady_count);
  const double mean_t = sum_t_min * inv_n;
  const double mean_y = sum_y * inv_n;
  double cov_ty = 0.0;
  double var_t = 0.0;

  for (const RssSample& s : rss_samples) {
    if (!std::isfinite(s.elapsed_ms) || !std::isfinite(s.rss_mib) ||
        (s.elapsed_ms + 1e-9 < cutoff_ms)) {
      continue;
    }
    const double dt = (s.elapsed_ms / 60000.0) - mean_t;
    const double dy = s.rss_mib - mean_y;
    cov_ty += dt * dy;
    var_t += dt * dt;
  }
  if (var_t <= 1e-12) {
    return 0.0;
  }
  return cov_ty / var_t;
}

PlaytestPerfSummary ComputePerfSummaryWithSoakTelemetry(
    std::span<const double> frame_times_ms, std::span<const double> frame_elapsed_ms,
    std::span<const RssSample> rss_samples, double total_elapsed_ms, double warmup_fraction,
    std::optional<double> explicit_hitch_warmup_ms, double fallback_peak_rss_mib,
    double fallback_final_rss_mib) {
  PlaytestPerfSummary summary{};
  const double wf = std::clamp(std::isfinite(warmup_fraction) ? warmup_fraction : 0.20, 0.0, 0.95);

  if (!rss_samples.empty()) {
    summary.rss_sample_count = rss_samples.size();
    summary.rss_start_mib = rss_samples.front().rss_mib;
    summary.rss_end_mib = rss_samples.back().rss_mib;
    summary.final_rss_mib = summary.rss_end_mib;
    double peak = fallback_peak_rss_mib;
    for (const RssSample& s : rss_samples) {
      if (std::isfinite(s.rss_mib)) {
        peak = std::max(peak, s.rss_mib);
      }
    }
    summary.peak_rss_mib = peak;
    summary.rss_slope_mib_per_min = ComputeSteadyStateRssSlopeMiBPerMin(
        rss_samples, wf, &summary.rss_steady_sample_count, &summary.rss_warmup_cutoff_ms);
  } else {
    summary.peak_rss_mib = fallback_peak_rss_mib;
    summary.final_rss_mib = fallback_final_rss_mib;
    summary.rss_end_mib = fallback_final_rss_mib;
  }

  if (frame_times_ms.empty()) {
    if (explicit_hitch_warmup_ms.has_value() && std::isfinite(*explicit_hitch_warmup_ms)) {
      summary.warmup_cutoff_ms = std::max(0.0, *explicit_hitch_warmup_ms);
    } else if (total_elapsed_ms > 0.0) {
      summary.warmup_cutoff_ms = wf * total_elapsed_ms;
    }
    return summary;
  }

  const bool has_timestamps = (frame_elapsed_ms.size() == frame_times_ms.size());
  double hitch_cutoff_ms = 0.0;
  if (explicit_hitch_warmup_ms.has_value() && std::isfinite(*explicit_hitch_warmup_ms)) {
    hitch_cutoff_ms = std::max(0.0, *explicit_hitch_warmup_ms);
  } else if (has_timestamps) {
    const double t_first = frame_elapsed_ms.front();
    const double t_last = std::max(total_elapsed_ms, frame_elapsed_ms.back());
    if (total_elapsed_ms > 0.0) {
      hitch_cutoff_ms = wf * t_last;
    } else {
      hitch_cutoff_ms = t_first + (wf * std::max(0.0, t_last - t_first));
    }
  }
  summary.warmup_cutoff_ms = has_timestamps ? hitch_cutoff_ms : 0.0;

  const auto warmup_index_cutoff =
      static_cast<std::size_t>(std::floor(static_cast<double>(frame_times_ms.size()) * wf));

  std::vector<double> sorted;
  sorted.reserve(frame_times_ms.size());
  std::vector<double> steady_sorted;
  steady_sorted.reserve(frame_times_ms.size());
  double sum_ms = 0.0;
  double steady_sum_ms = 0.0;

  for (std::size_t i = 0U; i < frame_times_ms.size(); ++i) {
    const double clamped = std::max(0.0, frame_times_ms[i]);
    sorted.push_back(clamped);
    sum_ms += clamped;
    if (clamped > 16.7) {
      ++summary.stutters_gt_16_7ms;
    }
    if (clamped > 33.3) {
      ++summary.stutters_gt_33_3ms;
    }
    const bool is_hitch = (clamped > 100.0);
    if (is_hitch) {
      ++summary.hitches_gt_100ms;
    }
    const bool in_warmup =
        has_timestamps ? (frame_elapsed_ms[i] + 1e-9 < hitch_cutoff_ms) : (i < warmup_index_cutoff);
    if (in_warmup) {
      ++summary.warmup_sample_count;
      if (is_hitch) {
        ++summary.cold_boot_hitches_gt_100ms;
      }
    } else {
      ++summary.steady_state_sample_count;
      steady_sorted.push_back(clamped);
      steady_sum_ms += clamped;
      if (is_hitch) {
        ++summary.steady_state_hitches_gt_100ms;
      }
    }
  }
  std::ranges::sort(sorted);

  summary.sample_count = sorted.size();
  summary.p95_ms = PercentileSorted(sorted, 0.95);
  summary.p99_ms = PercentileSorted(sorted, 0.99);
  summary.max_ms = sorted.back();

  if (!steady_sorted.empty()) {
    std::ranges::sort(steady_sorted);
    const double steady_avg_ms = steady_sum_ms / static_cast<double>(steady_sorted.size());
    summary.avg_ms = steady_avg_ms;
    summary.p50_ms = PercentileSorted(steady_sorted, 0.50);
    summary.avg_fps = (steady_avg_ms > 1e-6) ? (1000.0 / steady_avg_ms) : 0.0;
    summary.steady_state_p99_ms = PercentileSorted(steady_sorted, 0.99);
    summary.steady_state_max_ms = steady_sorted.back();
  } else {
    summary.avg_ms = sum_ms / static_cast<double>(sorted.size());
    summary.p50_ms = PercentileSorted(sorted, 0.50);
    summary.avg_fps = (summary.avg_ms > 1e-6) ? (1000.0 / summary.avg_ms) : 0.0;
  }
  return summary;
}

PlaytestPerfSummary ComputePerfSummary(std::span<const double> frame_times_ms, double peak_rss_mib,
                                       double final_rss_mib) {
  return ComputePerfSummaryWithSoakTelemetry(frame_times_ms, {}, {}, 0.0, 0.20, std::nullopt,
                                             peak_rss_mib, final_rss_mib);
}

std::string_view ToString(CompatibilityTier tier) noexcept {
  switch (tier) {
    case CompatibilityTier::kNone:
      return "none";
    case CompatibilityTier::kBooting:
      return "booting";
    case CompatibilityTier::kMenus:
      return "menus";
    case CompatibilityTier::kInGame:
      return "in_game";
  }
  return "none";
}

CompatibilityTier PlaytestHarness::ClassifyCompatibilityTier(
    const PlaytestReport& report) noexcept {
  if (!report.boot.ok || report.boot.crashed) {
    return CompatibilityTier::kNone;
  }
  if (!report.boot.unimplemented_ordinals.empty() ||
      report.diagnostics.unimplemented_ordinals_hit > 0U) {
    return CompatibilityTier::kNone;
  }

  const std::uint64_t total_swaps = std::max(report.boot.swaps, report.gpu.swaps_committed);
  if (total_swaps == 0U) {
    return CompatibilityTier::kNone;
  }

  std::size_t non_black_frames = 0U;
  for (const auto& f : report.frames) {
    if (f.source != "unavailable" && f.metrics.width > 0U && f.metrics.height > 0U &&
        f.metrics.non_black_ratio >= 0.005) {
      ++non_black_frames;
    }
  }
  if (!report.frames.empty() && non_black_frames == 0U) {
    return CompatibilityTier::kNone;
  }

  const bool has_errors = HasNonTransientErrors(report);
  const bool stalled =
      report.diagnostics.stalled ||
      DetectSwapTimelineStall(report.diagnostics.swap_timeline, report.boot.stop_reason);
  if (has_errors || stalled) {
    return CompatibilityTier::kBooting;
  }

  const auto is_input_action = [](PlaytestAction action) noexcept {
    return action == PlaytestAction::kPress || action == PlaytestAction::kHold ||
           action == PlaytestAction::kAnalog;
  };

  std::size_t input_steps_executed = 0U;
  std::size_t inputs_with_swap_progress = 0U;
  std::size_t analog_steps_with_progress = 0U;
  bool any_step_delta_observed = false;
  std::optional<std::size_t> first_input_step_index;

  for (std::size_t i = 0U; i < report.steps.size(); ++i) {
    const auto& step = report.steps[i];
    if (!is_input_action(step.action) || !step.passed) {
      continue;
    }
    ++input_steps_executed;
    if (!first_input_step_index.has_value()) {
      first_input_step_index = step.step_index;
    }

    std::size_t next_input_step_index = std::numeric_limits<std::size_t>::max();
    for (std::size_t j = i + 1U; j < report.steps.size(); ++j) {
      if (is_input_action(report.steps[j].action)) {
        next_input_step_index = report.steps[j].step_index;
        break;
      }
    }

    bool swap_progressed = (step.swaps_at_end > step.swaps_at_start) ||
                           (step.swaps_at_end < step.swaps_at_start && step.swaps_at_end > 0U);
    if (!swap_progressed) {
      for (std::size_t j = i + 1U; j < report.steps.size(); ++j) {
        if (report.steps[j].swaps_at_end > step.swaps_at_start ||
            (report.steps[j].swaps_at_end < step.swaps_at_start &&
             report.steps[j].swaps_at_end > 0U)) {
          swap_progressed = true;
          break;
        }
        if (is_input_action(report.steps[j].action)) {
          break;
        }
      }
    }

    // Require measurable pre- vs post-input frame/draw-signature delta (or ReferenceSpec ROI
    // transition) so an unresponsive animated 3D menu advancing swaps cannot falsely pass.
    bool has_measurable_delta = step.ref_roi_transition_observed;
    if (!has_measurable_delta && step.has_visual_delta_probe) {
      has_measurable_delta =
          (step.pre_post_frame_mad >= k_min_input_response_mad) ||
          (step.pre_post_luma_delta >= k_min_input_response_luma_delta) ||
          (step.pre_post_draw_rate_delta >= k_min_input_response_draw_rate_delta);
    }
    if (!has_measurable_delta) {
      has_measurable_delta = HasTimelineDrawRateShiftForStep(
          report.diagnostics.swap_timeline, step.step_index, next_input_step_index);
    }
    if (!has_measurable_delta) {
      for (const PlaytestCapturedFrame& f : report.frames) {
        if (f.step_index <= step.step_index || f.step_index >= next_input_step_index) {
          continue;
        }
        if (f.source == "unavailable" || f.metrics.width == 0U || f.metrics.height == 0U ||
            f.metrics.non_black_ratio < 0.005 || !f.metrics.has_prev_comparison) {
          continue;
        }
        if (f.metrics.frame_diff_mad >= k_min_input_response_mad ||
            std::fabs(f.metrics.luma_delta_from_prev) >= k_min_input_response_luma_delta ||
            f.metrics.consecutive_ssim <= k_max_input_response_ssim) {
          has_measurable_delta = true;
          break;
        }
      }
    }

    if (swap_progressed && has_measurable_delta) {
      ++inputs_with_swap_progress;
      any_step_delta_observed = true;
      if (step.action == PlaytestAction::kAnalog) {
        ++analog_steps_with_progress;
      }
    }
  }

  if (input_steps_executed == 0U || !first_input_step_index.has_value()) {
    return CompatibilityTier::kBooting;
  }

  const std::size_t required_progress_inputs = std::min<std::size_t>(input_steps_executed, 2U);
  if (inputs_with_swap_progress < required_progress_inputs) {
    return CompatibilityTier::kBooting;
  }

  std::size_t post_input_non_black = 0U;
  std::size_t post_input_changed = 0U;
  std::size_t rich_post_input_frames = 0U;
  for (const auto& f : report.frames) {
    if (f.step_index <= *first_input_step_index || f.source == "unavailable" ||
        f.metrics.width == 0U || f.metrics.height == 0U) {
      continue;
    }
    if (f.metrics.non_black_ratio >= 0.005) {
      ++post_input_non_black;
      if (f.metrics.has_prev_comparison &&
          (f.metrics.frame_diff_mad >= k_min_input_response_mad ||
           std::fabs(f.metrics.luma_delta_from_prev) >= k_min_input_response_luma_delta ||
           f.metrics.consecutive_ssim <= k_max_input_response_ssim)) {
        ++post_input_changed;
      }
      if (f.metrics.non_black_ratio >= 0.15 && f.metrics.unique_colors_5bit >= 32U &&
          f.metrics.edge_energy >= 0.01) {
        ++rich_post_input_frames;
      }
    }
  }

  if (post_input_non_black == 0U || (post_input_changed == 0U && !any_step_delta_observed)) {
    return CompatibilityTier::kBooting;
  }

  const bool has_3d_gpu_complexity =
      report.gpu.draws_executed >= 500U && report.gpu.resolves_executed >= 20U &&
      (report.gpu.shader_compiles >= 16U || report.gpu.pipeline_compiles >= 16U) &&
      (report.gpu.tier_a_passes + report.gpu.tier_b_passes) >= 20U;
  const bool has_gameplay_depth = inputs_with_swap_progress >= 3U &&
                                  (analog_steps_with_progress >= 1U || total_swaps >= 400U) &&
                                  rich_post_input_frames >= 1U;

  if (has_3d_gpu_complexity && has_gameplay_depth) {
    return CompatibilityTier::kInGame;
  }
  return CompatibilityTier::kMenus;
}

PlayableRubricConfig PlayableRubricConfig::FromReferenceSpec(const ReferenceSpec& spec,
                                                             double min_soak_duration_ms) {
  PlayableRubricConfig cfg{};
  if (spec.native_fps > 0.0) {
    cfg.target_fps = spec.native_fps;
  }
  if (spec.max_fps_drop_pct >= 0.0 && spec.max_fps_drop_pct < 100.0) {
    cfg.max_fps_drop_pct = spec.max_fps_drop_pct;
  }
  if (spec.min_structural_ssim > 0.0) {
    cfg.min_ref_structural_ssim = spec.min_structural_ssim;
  }
  if (spec.max_color_hist_distance > 0.0) {
    cfg.max_ref_color_hist_distance = spec.max_color_hist_distance;
  }
  if (spec.max_tile_seam_score > 0.0) {
    cfg.max_tile_seam_score = spec.max_tile_seam_score;
  }
  for (const ReferenceCheckpoint& cp : spec.checkpoints) {
    if (!cp.id.empty() && !cp.local_reference_png.empty()) {
      cfg.required_reference_checkpoint_ids.push_back(cp.id);
    }
  }
  cfg.require_reference_baselines = !cfg.required_reference_checkpoint_ids.empty();
  cfg.min_soak_duration_ms = std::max(0.0, min_soak_duration_ms);
  return cfg;
}

PlayableRubricEvaluation PlaytestHarness::EvaluatePlayableRubric(
    const PlaytestReport& report, const PlayableRubricConfig& config) {
  PlayableRubricEvaluation eval{};
  eval.criteria_total = 5U;
  eval.effective_target_fps = (config.target_fps > 0.0) ? config.target_fps : 30.0;
  const double drop_pct = std::clamp(config.max_fps_drop_pct, 0.0, 99.0);
  eval.effective_min_fps = eval.effective_target_fps * (1.0 - (drop_pct / 100.0));
  eval.effective_max_p50_ms = (config.max_p50_frame_ms > 0.0)
                                  ? config.max_p50_frame_ms
                                  : ((1000.0 / eval.effective_target_fps) * 1.15);

  const auto fmt_double = [](double v, int prec = 2) -> std::string {
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(prec) << v;
    return oss.str();
  };

  // Criterion 1: Sustained target FPS pacing (avg_fps, p50_ms, steady-state >100 ms hitches).
  {
    const bool has_samples = report.perf.sample_count > 0U;
    const bool avg_fps_ok = has_samples && (report.perf.avg_fps >= eval.effective_min_fps);
    const bool p50_ok = has_samples && (report.perf.p50_ms > 0.0) &&
                        (report.perf.p50_ms <= eval.effective_max_p50_ms);
    const bool hitches_ok =
        report.perf.steady_state_hitches_gt_100ms <= config.max_steady_hitches_100ms;
    eval.target_fps_pacing_passed = avg_fps_ok && p50_ok && hitches_ok;

    std::string detail =
        "avg_fps=" + fmt_double(report.perf.avg_fps, 1) + " (min " +
        fmt_double(eval.effective_min_fps, 1) + "), p50=" + fmt_double(report.perf.p50_ms, 2) +
        "ms (max " + fmt_double(eval.effective_max_p50_ms, 2) +
        "ms), steady_hitches=" + std::to_string(report.perf.steady_state_hitches_gt_100ms) +
        " (max " + std::to_string(config.max_steady_hitches_100ms) + ")";
    if (!has_samples) {
      detail = "no frametime samples collected (" + detail + ")";
    }
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "target_fps_pacing",
        .passed = eval.target_fps_pacing_passed,
        .measured_value = report.perf.avg_fps,
        .threshold_value = eval.effective_min_fps,
        .detail = detail,
    });
    if (!eval.target_fps_pacing_passed) {
      eval.failure_reasons.push_back("target_fps_pacing: " + detail);
    }
  }

  // Criterion 2: 0 guest crashes, 0 unimplemented ordinals, 0 softlocks/stalls (+ in_game tier).
  {
    const std::uint64_t unimpl_hits = std::max<std::uint64_t>(
        report.diagnostics.unimplemented_ordinals_hit,
        static_cast<std::uint64_t>(report.boot.unimplemented_ordinals.size()));
    const bool stalled =
        report.diagnostics.stalled ||
        DetectSwapTimelineStall(report.diagnostics.swap_timeline, report.boot.stop_reason);
    const CompatibilityTier effective_tier =
        (report.diagnostics.compatibility_tier != CompatibilityTier::kNone)
            ? report.diagnostics.compatibility_tier
            : ClassifyCompatibilityTier(report);
    const bool boot_clean = report.boot.ok && !report.boot.crashed;
    const bool ordinals_clean = unimpl_hits == 0U;
    const bool stall_clean = !config.forbid_stalls || !stalled;
    const bool tier_ok =
        !config.require_in_game_tier || (effective_tier == CompatibilityTier::kInGame);
    eval.zero_crashes_and_ordinals_passed = boot_clean && ordinals_clean && stall_clean && tier_ok;

    std::string detail = "boot_ok=" + std::string(report.boot.ok ? "true" : "false") +
                         ", crashed=" + std::string(report.boot.crashed ? "true" : "false") +
                         ", unimpl_hits=" + std::to_string(unimpl_hits) +
                         ", stalled=" + std::string(stalled ? "true" : "false") +
                         ", tier=" + std::string(ToString(effective_tier));
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "zero_crashes_and_ordinals",
        .passed = eval.zero_crashes_and_ordinals_passed,
        .measured_value = static_cast<double>(unimpl_hits + (report.boot.crashed ? 1U : 0U) +
                                              (stalled ? 1U : 0U)),
        .threshold_value = 0.0,
        .detail = detail,
    });
    if (!eval.zero_crashes_and_ordinals_passed) {
      eval.failure_reasons.push_back("zero_crashes_and_ordinals: " + detail);
    }
  }

  // Criterion 3: 0 visual / UI / flat-occlusion / seam / magenta errors (+ ref SSIM >= 0.72).
  {
    std::uint64_t visual_defects = 0U;
    std::vector<std::string> defects;

    std::uint32_t non_transient_error_issues = 0U;
    for (const PlaytestIssue& iss : report.issues) {
      if (IsTransientLoadingVisualIssue(report, iss)) {
        continue;
      }
      if (iss.severity == IssueSeverity::kError) {
        ++non_transient_error_issues;
      }
      const bool severe_visual = (iss.category == IssueCategory::kBlackScreen) ||
                                 (iss.category == IssueCategory::kFlatSolidFrame) ||
                                 (iss.category == IssueCategory::kFrozenFrame) ||
                                 (iss.category == IssueCategory::kTileSeamCorruption) ||
                                 (iss.category == IssueCategory::kMagentaErrorFill) ||
                                 (iss.category == IssueCategory::kDeadColorChannel) ||
                                 (iss.category == IssueCategory::kGeometryExplosionSuspect) ||
                                 (iss.category == IssueCategory::kFlatOcclusionBand) ||
                                 (iss.category == IssueCategory::kGoldenSsimRegression);
      if (severe_visual && iss.severity != IssueSeverity::kInfo) {
        ++visual_defects;
        if (defects.size() < 4U) {
          defects.emplace_back(ToString(iss.category));
        }
      }
    }
    if (report.issues.empty() && report.error_count > 0U) {
      non_transient_error_issues = report.error_count;
    }
    if (non_transient_error_issues > 0U) {
      visual_defects += non_transient_error_issues;
      defects.push_back("errors=" + std::to_string(non_transient_error_issues));
    }

    std::size_t non_black_frames = 0U;
    double worst_flat_band = 0.0;
    double worst_seam = 0.0;
    double worst_ref_ssim = 1.0;
    bool saw_ref_comparison = false;
    std::size_t missing_captured_ref_checkpoints = 0U;
    for (const PlaytestCapturedFrame& cf : report.frames) {
      if (cf.source == "unavailable" || cf.metrics.width == 0U || cf.metrics.height == 0U) {
        continue;
      }
      if (cf.metrics.non_black_ratio >= 0.005) {
        ++non_black_frames;
      }
      worst_flat_band = std::max(worst_flat_band, cf.metrics.flat_occlusion_band_ratio);
      worst_seam = std::max(worst_seam, cf.metrics.tile_seam_score);
      if (cf.metrics.flat_occlusion_band_ratio > config.max_flat_occlusion_band_ratio) {
        ++visual_defects;
        defects.push_back("flat_band=" + fmt_double(cf.metrics.flat_occlusion_band_ratio, 4));
      }
      if (cf.metrics.tile_seam_score > config.max_tile_seam_score) {
        ++visual_defects;
        defects.push_back("tile_seam=" + fmt_double(cf.metrics.tile_seam_score, 3));
      }
      if (cf.metrics.has_golden_comparison) {
        saw_ref_comparison = true;
        const double eff_ssim = (cf.metrics.ref_structural_ssim > 0.0)
                                    ? cf.metrics.ref_structural_ssim
                                    : cf.metrics.golden_ssim;
        worst_ref_ssim = std::min(worst_ref_ssim, eff_ssim);
        if (eff_ssim < config.min_ref_structural_ssim) {
          ++visual_defects;
          defects.push_back("ref_ssim=" + fmt_double(eff_ssim, 3));
        }
        if (cf.metrics.ref_color_hist_distance > config.max_ref_color_hist_distance) {
          ++visual_defects;
          defects.push_back("color_hist=" + fmt_double(cf.metrics.ref_color_hist_distance, 3));
        }
      } else if (!config.required_reference_checkpoint_ids.empty()) {
        for (const std::string& req_cp : config.required_reference_checkpoint_ids) {
          if (CheckpointIdMatchesLabel(req_cp, cf.label)) {
            ++missing_captured_ref_checkpoints;
            break;
          }
        }
      }
    }
    if (non_black_frames == 0U) {
      ++visual_defects;
      defects.emplace_back("no_non_black_frames");
    }

    std::size_t missing_ref_count =
        std::max(report.reference_baselines_missing, missing_captured_ref_checkpoints);
    if ((config.require_reference_baselines || report.reference_spec_active) &&
        !saw_ref_comparison && missing_ref_count == 0U) {
      missing_ref_count =
          std::max<std::size_t>({1U, config.required_reference_checkpoint_ids.size(),
                                 report.reference_checkpoints_expected});
    }
    if (missing_ref_count > 0U) {
      eval.reference_baselines_missing = true;
      eval.missing_reference_baseline_count = missing_ref_count;
      if (!config.allow_missing_reference_baselines) {
        visual_defects += missing_ref_count;
        defects.push_back("reference_baselines_missing=" + std::to_string(missing_ref_count));
      }
    }

    eval.visual_and_ui_integrity_passed = (visual_defects == 0U);
    std::string detail = "non_black_frames=" + std::to_string(non_black_frames) +
                         ", defects=" + std::to_string(visual_defects) +
                         ", max_flat_band=" + fmt_double(worst_flat_band, 4) +
                         ", max_seam=" + fmt_double(worst_seam, 3);
    if (saw_ref_comparison) {
      detail += ", min_ref_ssim=" + fmt_double(worst_ref_ssim, 3);
    }
    if (eval.reference_baselines_missing) {
      detail +=
          ", reference_baselines_missing=" + std::to_string(eval.missing_reference_baseline_count) +
          (config.allow_missing_reference_baselines ? " (allowed_smoke)" : " (required)");
    }
    if (!defects.empty()) {
      detail += " [";
      for (std::size_t i = 0U; i < defects.size(); ++i) {
        if (i > 0U) {
          detail += ", ";
        }
        detail += defects[i];
      }
      detail += ']';
    }
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "visual_and_ui_integrity",
        .passed = eval.visual_and_ui_integrity_passed,
        .measured_value = static_cast<double>(visual_defects),
        .threshold_value = 0.0,
        .detail = detail,
    });
    if (!eval.visual_and_ui_integrity_passed) {
      eval.failure_reasons.push_back("visual_and_ui_integrity: " + detail);
    }
  }

  // Criterion 4: Clean multi-voice XMA/XMA2 audio (real AUHAL validation + 0 dropouts/underruns).
  {
    const std::uint64_t underruns = report.telemetry.audio_underruns;
    const std::uint64_t audio_frames_submitted =
        std::max(report.telemetry.audio_frames, report.boot.audio_frames);
    const bool backend_ok =
        !config.require_auhal_backend || EqualsIgnoreCaseAscii(report.audio_backend_name, "auhal");
    const bool underruns_ok = underruns <= config.max_audio_underruns;
    const bool muted_ok = report.telemetry.xma_muted_contexts == 0U;
    const bool xma_active_ok =
        (report.telemetry.xma_contexts_active == 0U) || (audio_frames_submitted > 0U);
    eval.audio_zero_dropouts_passed = backend_ok && underruns_ok && muted_ok && xma_active_ok;

    const std::string backend_label =
        report.audio_backend_name.empty() ? std::string("unspecified") : report.audio_backend_name;
    std::string detail =
        "audio_backend=" + backend_label +
        (config.require_auhal_backend ? " (required auhal)" : " (synthetic override)") +
        ", audio_underruns=" + std::to_string(underruns) + " (max " +
        std::to_string(config.max_audio_underruns) +
        "), xma_muted_contexts=" + std::to_string(report.telemetry.xma_muted_contexts) +
        ", xma_contexts_active=" + std::to_string(report.telemetry.xma_contexts_active) +
        ", frames_submitted=" + std::to_string(audio_frames_submitted) +
        ", frames_rendered=" + std::to_string(report.telemetry.audio_frames_rendered);
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "audio_zero_dropouts",
        .passed = eval.audio_zero_dropouts_passed,
        .measured_value = static_cast<double>(underruns),
        .threshold_value = static_cast<double>(config.max_audio_underruns),
        .detail = detail,
    });
    if (!eval.audio_zero_dropouts_passed) {
      eval.failure_reasons.push_back("audio_zero_dropouts: " + detail);
    }
  }

  // Criterion 5: <= 3.5 GiB peak RSS (3584.0 MiB) + optional steady-state RSS slope bound.
  {
    const bool peak_ok = report.perf.peak_rss_mib <= config.max_peak_rss_mib;
    bool slope_ok = true;
    if (config.max_rss_slope_mib_per_min.has_value() && report.perf.rss_steady_sample_count >= 2U) {
      slope_ok = report.perf.rss_slope_mib_per_min <= *config.max_rss_slope_mib_per_min;
    }
    eval.memory_rss_budget_passed = peak_ok && slope_ok;

    std::string detail = "peak_rss=" + fmt_double(report.perf.peak_rss_mib, 1) + " MiB (max " +
                         fmt_double(config.max_peak_rss_mib, 1) +
                         " MiB), slope=" + fmt_double(report.perf.rss_slope_mib_per_min, 2) +
                         " MiB/min";
    if (config.max_rss_slope_mib_per_min.has_value()) {
      detail += " (max " + fmt_double(*config.max_rss_slope_mib_per_min, 2) + " MiB/min)";
    }
    eval.criteria.push_back(PlayableRubricCriterion{
        .name = "memory_rss_budget",
        .passed = eval.memory_rss_budget_passed,
        .measured_value = report.perf.peak_rss_mib,
        .threshold_value = config.max_peak_rss_mib,
        .detail = detail,
    });
    if (!eval.memory_rss_budget_passed) {
      eval.failure_reasons.push_back("memory_rss_budget: " + detail);
    }
  }

  // Optional 15-minute certification soak floor (when min_soak_duration_ms > 0.0).
  eval.soak_duration_passed =
      (config.min_soak_duration_ms <= 0.0) || (report.elapsed_ms >= config.min_soak_duration_ms);
  if (!eval.soak_duration_passed) {
    eval.failure_reasons.push_back("soak_duration: elapsed=" + fmt_double(report.elapsed_ms, 1) +
                                   "ms < required=" + fmt_double(config.min_soak_duration_ms, 1) +
                                   "ms");
  }

  eval.criteria_passed =
      static_cast<std::uint32_t>(eval.target_fps_pacing_passed ? 1U : 0U) +
      static_cast<std::uint32_t>(eval.zero_crashes_and_ordinals_passed ? 1U : 0U) +
      static_cast<std::uint32_t>(eval.visual_and_ui_integrity_passed ? 1U : 0U) +
      static_cast<std::uint32_t>(eval.audio_zero_dropouts_passed ? 1U : 0U) +
      static_cast<std::uint32_t>(eval.memory_rss_budget_passed ? 1U : 0U);
  eval.playable = (eval.criteria_passed == eval.criteria_total) && eval.soak_duration_passed;

  std::ostringstream sum;
  sum << (eval.playable ? "PLAYABLE" : "NOT_PLAYABLE") << " (" << eval.criteria_passed << "/"
      << eval.criteria_total << " criteria"
      << (eval.soak_duration_passed ? "" : ", soak_duration=FAIL") << ")";
  if (!eval.failure_reasons.empty()) {
    sum << " | failed: " << eval.failure_reasons.front();
  }
  eval.summary = sum.str();
  return eval;
}

PlayableRubricEvaluation PlaytestHarness::EvaluatePlayableRubric(
    const PlaytestReport& report, const ReferenceSpec& reference_spec,
    double min_soak_duration_ms) {
  return EvaluatePlayableRubric(
      report, PlayableRubricConfig::FromReferenceSpec(reference_spec, min_soak_duration_ms));
}

}  // namespace xello::runtime
