// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/title_profile.h"

#include "playtest_internal.h"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <ranges>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace xello::runtime {

namespace fs = std::filesystem;

namespace detail {

[[nodiscard]] std::string_view TrimAscii(std::string_view text) noexcept {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front())) != 0) {
    text.remove_prefix(1U);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back())) != 0) {
    text.remove_suffix(1U);
  }
  return text;
}

[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept {
  if (lhs.size() != rhs.size()) {
    return false;
  }
  for (std::size_t i = 0U; i < lhs.size(); ++i) {
    if (std::tolower(static_cast<unsigned char>(lhs[i])) !=
        std::tolower(static_cast<unsigned char>(rhs[i]))) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::string SanitizeFilenameToken(std::string_view text) {
  std::string out;
  out.reserve(text.size());
  for (const unsigned char ch : text) {
    if (std::isalnum(ch) != 0 || ch == '_' || ch == '-') {
      out.push_back(static_cast<char>(ch));
    } else if (ch == ' ' || ch == '.' || ch == '/') {
      out.push_back('_');
    }
  }
  if (out.empty()) {
    out = "frame";
  }
  if (out.size() > 48U) {
    out.resize(48U);
  }
  return out;
}

[[nodiscard]] std::string JsonEscape(std::string_view text) {
  std::string out;
  out.reserve(text.size() + 8U);
  for (const unsigned char ch : text) {
    switch (ch) {
      case '\"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\b':
        out += "\\b";
        break;
      case '\f':
        out += "\\f";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (ch < 0x20U) {
          char esc[8];
          std::snprintf(esc, sizeof(esc), "\\u%04x", static_cast<unsigned>(ch));
          out += esc;
        } else {
          out.push_back(static_cast<char>(ch));
        }
        break;
    }
  }
  return out;
}

[[nodiscard]] std::string FormatHex32(std::uint32_t v) {
  char buf[16];
  std::snprintf(buf, sizeof(buf), "0x%08X", v);
  return {buf};
}

}  // namespace detail

namespace {

using detail::FormatHex32;
using detail::JsonEscape;

}  // namespace

std::string_view ClassifyShaderArchiveState(const PlaytestGpuSummary& gpu) noexcept {
  if (gpu.draws_executed == 0U) {
    return "n/a";
  }
  if (!gpu.shader_archive_loaded) {
    return "cold";
  }
  if (gpu.pipeline_hitches_gt_100ms >= 5U) {
    return "cold";
  }
  const auto cold_hit_floor =
      static_cast<std::uint64_t>(static_cast<double>(gpu.pipeline_compiles) * 0.30);
  if (gpu.pipeline_compiles > 8U && gpu.shader_archive_binary_hits < cold_hit_floor) {
    return "cold";
  }
  const auto warm_hit_floor =
      static_cast<std::uint64_t>(static_cast<double>(gpu.pipeline_compiles) * 0.70);
  if (gpu.pipeline_hitches_gt_100ms <= 2U &&
      (gpu.pipeline_compiles <= 8U || gpu.shader_archive_binary_hits >= warm_hit_floor)) {
    return "warm";
  }
  return "partial";
}

std::string PlaytestHarness::SerializeReportJson(const PlaytestReport& report) {
  const std::string_view archive_state = report.gpu.archive_state.empty()
                                             ? ClassifyShaderArchiveState(report.gpu)
                                             : std::string_view(report.gpu.archive_state);
  std::ostringstream os;
  os << std::fixed << std::setprecision(4);
  os << "{\n"
     << R"(  "ok": )" << (report.ok ? "true" : "false") << ",\n"
     << R"(  "passed": )" << (report.passed ? "true" : "false") << ",\n"
     << R"(  "script_name": ")" << JsonEscape(report.script_name) << "\",\n"
     << R"(  "title_path": ")" << JsonEscape(report.title_path) << "\",\n"
     << R"(  "title_name": ")" << JsonEscape(report.title_name) << "\",\n"
     << R"(  "title_id": ")" << TitleProfile::FormatTitleId(report.title_id) << "\",\n"
     << R"(  "media_id": ")" << TitleProfile::FormatTitleId(report.media_id) << "\",\n"
     << R"(  "audio_backend_name": ")" << JsonEscape(report.audio_backend_name) << "\",\n"
     << R"(  "output_dir": ")" << JsonEscape(report.output_dir) << "\",\n"
     << R"(  "gputrace_path": ")" << JsonEscape(report.gputrace_path) << "\",\n"
     << R"(  "elapsed_ms": )" << std::setprecision(2) << report.elapsed_ms << ",\n"
     << R"(  "terminated_by_max_ms_cap": )" << (report.terminated_by_max_ms_cap ? "true" : "false")
     << ",\n"
     << R"(  "steps_total": )" << report.steps_total << ",\n"
     << R"(  "steps_skipped_by_cap": )" << report.steps_skipped_by_cap << ",\n"
     << R"(  "error_count": )" << report.error_count << ",\n"
     << R"(  "warning_count": )" << report.warning_count << ",\n"
     << R"(  "info_count": )" << report.info_count << ",\n"
     << R"(  "summary": ")" << JsonEscape(report.summary) << "\",\n"
     << "  \"boot\": {\n"
     << R"(    "ok": )" << (report.boot.ok ? "true" : "false") << ",\n"
     << R"(    "crashed": )" << (report.boot.crashed ? "true" : "false") << ",\n"
     << R"(    "package_format": ")" << JsonEscape(report.boot.package_format) << "\",\n"
     << R"(    "threads_created": )" << report.boot.threads_created << ",\n"
     << R"(    "max_concurrent_threads": )" << report.boot.max_concurrent_threads << ",\n"
     << R"(    "compiled_functions": )" << report.boot.compiled_functions << ",\n"
     << R"(    "hle_calls_total": )" << report.boot.hle_calls_total << ",\n"
     << R"(    "swaps": )" << report.boot.swaps << ",\n"
     << R"(    "vblanks": )" << report.boot.vblanks << ",\n"
     << R"(    "audio_frames": )" << report.boot.audio_frames << ",\n"
     << R"(    "stop_reason": ")" << JsonEscape(report.boot.stop_reason) << "\",\n"
     << R"(    "unimplemented_ordinals_unique": )" << report.boot.unimplemented_ordinals.size()
     << "\n"
     << "  },\n"
     << "  \"gpu\": {\n"
     << R"(    "backend": ")" << JsonEscape(report.gpu.backend_name) << "\",\n"
     << R"(    "draws_executed": )" << report.gpu.draws_executed << ",\n"
     << R"(    "resolves_executed": )" << report.gpu.resolves_executed << ",\n"
     << R"(    "swaps_committed": )" << report.gpu.swaps_committed << ",\n"
     << R"(    "tier_a_passes": )" << report.gpu.tier_a_passes << ",\n"
     << R"(    "tier_b_passes": )" << report.gpu.tier_b_passes << ",\n"
     << R"(    "tier_escalations": )" << report.gpu.tier_escalations << ",\n"
     << R"(    "memexport_draws": )" << report.gpu.memexport_draws << ",\n"
     << R"(    "pipeline_compiles": )" << report.gpu.pipeline_compiles << ",\n"
     << R"(    "shader_compiles": )" << report.gpu.shader_compiles << ",\n"
     << R"(    "texture_cache_resident_bytes": )" << report.gpu.texture_cache_resident_bytes
     << ",\n"
     << R"(    "texture_cache_resident_mib": )" << std::setprecision(2)
     << (static_cast<double>(report.gpu.texture_cache_resident_bytes) / (1024.0 * 1024.0)) << ",\n"
     << R"(    "texture_cache_entries": )" << report.gpu.texture_cache_entries << ",\n"
     << R"(    "texture_cache_hits": )" << report.gpu.texture_cache_hits << ",\n"
     << R"(    "texture_cache_misses": )" << report.gpu.texture_cache_misses << ",\n"
     << R"(    "texture_cache_lru_evictions": )" << report.gpu.texture_cache_lru_evictions << ",\n"
     << R"(    "texture_staging_bytes": )" << report.gpu.texture_staging_bytes << ",\n"
     << R"(    "texture_staging_trims": )" << report.gpu.texture_staging_trims << ",\n"
     << R"(    "edram_private_resident_bytes": )" << report.gpu.edram_private_resident_bytes
     << ",\n"
     << R"(    "edram_private_resident_mib": )"
     << (static_cast<double>(report.gpu.edram_private_resident_bytes) / (1024.0 * 1024.0)) << ",\n"
     << R"(    "edram_surface_evictions": )" << report.gpu.edram_surface_evictions << ",\n"
     << R"(    "edram_staging_bytes": )" << report.gpu.edram_staging_bytes << ",\n"
     << R"(    "edram_staging_trims": )" << report.gpu.edram_staging_trims << ",\n"
     << R"(    "shader_archive_loaded": )" << (report.gpu.shader_archive_loaded ? "true" : "false")
     << ",\n"
     << R"(    "archive_state": ")" << JsonEscape(archive_state) << "\",\n"
     << R"(    "shader_archive_binary_hits": )" << report.gpu.shader_archive_binary_hits << ",\n"
     << R"(    "pipeline_hitches_gt_100ms": )" << report.gpu.pipeline_hitches_gt_100ms << ",\n"
     << R"(    "pipeline_max_get_or_create_ms": )" << std::setprecision(3)
     << report.gpu.pipeline_max_get_or_create_ms << ",\n"
     << R"(    "async_specializations_completed": )" << report.gpu.async_specializations_completed
     << "\n"
     << "  },\n"
     << "  \"audio\": {\n"
     << R"(    "backend": ")" << JsonEscape(report.audio_backend_name) << "\",\n"
     << R"(    "latency_ms": )" << std::setprecision(3) << report.telemetry.audio_latency_ms
     << ",\n"
     << R"(    "underruns": )" << report.telemetry.audio_underruns << ",\n"
     << R"(    "overruns": )" << report.telemetry.audio_overruns << ",\n"
     << R"(    "frames_submitted": )"
     << std::max(report.telemetry.audio_frames, report.boot.audio_frames) << ",\n"
     << R"(    "frames_rendered": )" << report.telemetry.audio_frames_rendered << ",\n"
     << R"(    "xma_contexts_active": )" << report.telemetry.xma_contexts_active << ",\n"
     << R"(    "xma_muted_contexts": )" << report.telemetry.xma_muted_contexts << "\n"
     << "  },\n"
     << "  \"perf\": {\n"
     << R"(    "sample_count": )" << report.perf.sample_count << ",\n"
     << R"(    "avg_ms": )" << std::setprecision(3) << report.perf.avg_ms << ",\n"
     << R"(    "p50_ms": )" << report.perf.p50_ms << ",\n"
     << R"(    "p95_ms": )" << report.perf.p95_ms << ",\n"
     << R"(    "p99_ms": )" << report.perf.p99_ms << ",\n"
     << R"(    "max_ms": )" << report.perf.max_ms << ",\n"
     << R"(    "avg_fps": )" << std::setprecision(2) << report.perf.avg_fps << ",\n"
     << R"(    "stutters_gt_16_7ms": )" << report.perf.stutters_gt_16_7ms << ",\n"
     << R"(    "stutters_gt_33_3ms": )" << report.perf.stutters_gt_33_3ms << ",\n"
     << R"(    "hitches_gt_100ms": )" << report.perf.hitches_gt_100ms << ",\n"
     << R"(    "cold_boot_hitches_gt_100ms": )" << report.perf.cold_boot_hitches_gt_100ms << ",\n"
     << R"(    "steady_state_hitches_gt_100ms": )" << report.perf.steady_state_hitches_gt_100ms
     << ",\n"
     << R"(    "warmup_sample_count": )" << report.perf.warmup_sample_count << ",\n"
     << R"(    "steady_state_sample_count": )" << report.perf.steady_state_sample_count << ",\n"
     << R"(    "warmup_cutoff_ms": )" << std::setprecision(2) << report.perf.warmup_cutoff_ms
     << ",\n"
     << R"(    "steady_state_p99_ms": )" << std::setprecision(3) << report.perf.steady_state_p99_ms
     << ",\n"
     << R"(    "steady_state_max_ms": )" << report.perf.steady_state_max_ms << ",\n"
     << R"(    "rss_start_mib": )" << std::setprecision(2) << report.perf.rss_start_mib << ",\n"
     << R"(    "rss_end_mib": )" << report.perf.rss_end_mib << ",\n"
     << R"(    "peak_rss_mib": )" << report.perf.peak_rss_mib << ",\n"
     << R"(    "final_rss_mib": )" << report.perf.final_rss_mib << ",\n"
     << R"(    "rss_slope_mib_per_min": )" << std::setprecision(4)
     << report.perf.rss_slope_mib_per_min << ",\n"
     << R"(    "rss_warmup_cutoff_ms": )" << std::setprecision(2)
     << report.perf.rss_warmup_cutoff_ms << ",\n"
     << R"(    "rss_sample_count": )" << report.perf.rss_sample_count << ",\n"
     << R"(    "rss_steady_sample_count": )" << report.perf.rss_steady_sample_count << "\n"
     << "  },\n"
     << "  \"steps\": [\n";

  for (std::size_t i = 0U; i < report.steps.size(); ++i) {
    const auto& s = report.steps[i];
    os << "    {\n"
       << R"(      "step_index": )" << s.step_index << ",\n"
       << R"(      "action": ")" << ToString(s.action) << "\",\n"
       << R"(      "label": ")" << JsonEscape(s.label) << "\",\n"
       << R"(      "passed": )" << (s.passed ? "true" : "false") << ",\n"
       << R"(      "started_ms": )" << std::setprecision(2) << s.started_ms << ",\n"
       << R"(      "duration_ms": )" << s.duration_ms << ",\n"
       << R"(      "swaps_at_start": )" << s.swaps_at_start << ",\n"
       << R"(      "swaps_at_end": )" << s.swaps_at_end << ",\n"
       << R"(      "draws_at_start": )" << s.draws_at_start << ",\n"
       << R"(      "draws_at_end": )" << s.draws_at_end << ",\n"
       << R"(      "has_visual_delta_probe": )" << (s.has_visual_delta_probe ? "true" : "false")
       << ",\n"
       << R"(      "pre_post_frame_mad": )" << std::setprecision(5) << s.pre_post_frame_mad << ",\n"
       << R"(      "pre_post_luma_delta": )" << s.pre_post_luma_delta << ",\n"
       << R"(      "pre_post_draw_rate_delta": )" << s.pre_post_draw_rate_delta << ",\n"
       << R"(      "ref_roi_transition_observed": )"
       << (s.ref_roi_transition_observed ? "true" : "false") << ",\n"
       << R"(      "detail": ")" << JsonEscape(s.detail) << "\"\n"
       << "    }" << ((i + 1U < report.steps.size()) ? "," : "") << "\n";
  }

  os << "  ],\n"
     << "  \"frames\": [\n";
  for (std::size_t i = 0U; i < report.frames.size(); ++i) {
    const auto& f = report.frames[i];
    const auto& m = f.metrics;
    os << "    {\n"
       << R"(      "capture_index": )" << f.capture_index << ",\n"
       << R"(      "swap_count": )" << f.swap_count << ",\n"
       << R"(      "step_index": )" << f.step_index << ",\n"
       << R"(      "label": ")" << JsonEscape(f.label) << "\",\n"
       << R"(      "source": ")" << JsonEscape(f.source) << "\",\n"
       << R"(      "screenshot_path": ")" << JsonEscape(f.screenshot_path) << "\",\n"
       << R"(      "diff_path": ")" << JsonEscape(f.diff_path) << "\",\n"
       << R"(      "timestamp_ms": )" << std::setprecision(2) << f.timestamp_ms << ",\n"
       << "      \"metrics\": {\n"
       << R"(        "width": )" << m.width << ",\n"
       << R"(        "height": )" << m.height << ",\n"
       << R"(        "non_black_ratio": )" << std::setprecision(5) << m.non_black_ratio << ",\n"
       << R"(        "mean_luma": )" << m.mean_luma << ",\n"
       << R"(        "luma_stddev": )" << m.luma_stddev << ",\n"
       << R"(        "dominant_color_ratio": )" << m.dominant_color_ratio << ",\n"
       << R"(        "unique_quantized_colors": )" << m.unique_quantized_colors << ",\n"
       << R"(        "unique_colors_5bit": )" << m.unique_colors_5bit << ",\n"
       << R"(        "r_mean": )" << std::setprecision(3) << m.r_mean << ",\n"
       << R"(        "g_mean": )" << m.g_mean << ",\n"
       << R"(        "b_mean": )" << m.b_mean << ",\n"
       << R"(        "a_mean": )" << m.a_mean << ",\n"
       << R"(        "r_max": )" << static_cast<std::uint32_t>(m.r_max) << ",\n"
       << R"(        "g_max": )" << static_cast<std::uint32_t>(m.g_max) << ",\n"
       << R"(        "b_max": )" << static_cast<std::uint32_t>(m.b_max) << ",\n"
       << R"(        "a_max": )" << static_cast<std::uint32_t>(m.a_max) << ",\n"
       << R"(        "edge_energy": )" << std::setprecision(5) << m.edge_energy << ",\n"
       << R"(        "magenta_missing_shader_ratio": )" << m.magenta_missing_shader_ratio << ",\n"
       << R"(        "tile_seam_score": )" << m.tile_seam_score << ",\n"
       << R"(        "geometry_explosion_flat_span_ratio": )"
       << m.geometry_explosion_flat_span_ratio << ",\n"
       << R"(        "mean_saturation": )" << std::setprecision(5) << m.mean_saturation << ",\n"
       << R"(        "dominant_channel": ")" << JsonEscape(m.dominant_channel) << "\",\n"
       << R"(        "channel_dominance_ratio": )" << std::setprecision(4)
       << m.channel_dominance_ratio << ",\n"
       << R"(        "luma_centroid_norm": [)" << m.luma_centroid_norm[0] << ", "
       << m.luma_centroid_norm[1] << "],\n"
       << R"(        "edge_centroid_norm": [)" << m.edge_centroid_norm[0] << ", "
       << m.edge_centroid_norm[1] << "],\n"
       << R"(        "active_bbox_norm": [)" << m.active_bbox_norm[0] << ", "
       << m.active_bbox_norm[1] << ", " << m.active_bbox_norm[2] << ", " << m.active_bbox_norm[3]
       << "],\n"
       << R"(        "border_clip_ratios": [)" << m.border_clip_ratios[0] << ", "
       << m.border_clip_ratios[1] << ", " << m.border_clip_ratios[2] << ", "
       << m.border_clip_ratios[3] << "],\n"
       << R"(        "horizontal_asymmetry": )" << std::setprecision(5) << m.horizontal_asymmetry
       << ",\n"
       << R"(        "flat_occlusion_band_ratio": )" << m.flat_occlusion_band_ratio << ",\n"
       << R"(        "max_abrupt_edge_run_ratio": )" << m.max_abrupt_edge_run_ratio << ",\n"
       << R"(        "flat_occlusion_band_orientation": ")"
       << JsonEscape(m.flat_occlusion_band_orientation) << "\",\n"
       << R"(        "flat_occlusion_band_bounds_norm": [)" << std::setprecision(4)
       << m.flat_occlusion_band_bounds_norm[0] << ", " << m.flat_occlusion_band_bounds_norm[1]
       << ", " << m.flat_occlusion_band_bounds_norm[2] << ", "
       << m.flat_occlusion_band_bounds_norm[3] << "],\n"
       << std::setprecision(5) << R"(        "has_prev_comparison": )"
       << (m.has_prev_comparison ? "true" : "false") << ",\n"
       << R"(        "frame_diff_mad": )" << m.frame_diff_mad << ",\n"
       << R"(        "consecutive_ssim": )" << m.consecutive_ssim << ",\n"
       << R"(        "luma_delta_from_prev": )" << m.luma_delta_from_prev << ",\n"
       << R"(        "has_golden_comparison": )" << (m.has_golden_comparison ? "true" : "false")
       << ",\n"
       << R"(        "golden_file": ")" << JsonEscape(m.golden_file) << "\",\n"
       << R"(        "golden_ssim": )" << m.golden_ssim << ",\n"
       << R"(        "golden_psnr_db": )" << std::setprecision(2) << m.golden_psnr_db << ",\n"
       << R"(        "ref_color_hist_distance": )" << std::setprecision(5)
       << m.ref_color_hist_distance << ",\n"
       << R"(        "ref_structural_ssim": )" << m.ref_structural_ssim << ",\n"
       << R"(        "max_abs_channel_error": )"
       << static_cast<std::uint32_t>(m.max_abs_channel_error) << ",\n"
       << R"(        "mismatched_pixel_ratio": )" << std::setprecision(5)
       << m.mismatched_pixel_ratio << "\n"
       << "      }\n"
       << "    }" << ((i + 1U < report.frames.size()) ? "," : "") << "\n";
  }

  os << "  ],\n"
     << "  \"issues\": [\n";
  for (std::size_t i = 0U; i < report.issues.size(); ++i) {
    const auto& iss = report.issues[i];
    os << "    {\n"
       << R"(      "severity": ")" << ToString(iss.severity) << "\",\n"
       << R"(      "category": ")" << ToString(iss.category) << "\",\n"
       << R"(      "code": ")" << ToString(iss.category) << "\",\n"
       << R"(      "step_index": )" << iss.step_index << ",\n"
       << R"(      "frame_index": )" << iss.frame_index << ",\n"
       << R"(      "screenshot_path": ")" << JsonEscape(iss.screenshot_path) << "\",\n"
       << R"(      "diff_path": ")" << JsonEscape(iss.diff_path) << "\",\n"
       << R"(      "metric_value": )" << std::setprecision(5) << iss.metric_value << ",\n"
       << R"(      "threshold": )" << iss.threshold << ",\n"
       << R"(      "diagnosis": ")" << JsonEscape(iss.diagnosis) << "\",\n"
       << R"(      "suggested_subsystem": ")" << JsonEscape(iss.suggested_subsystem) << "\"\n"
       << "    }" << ((i + 1U < report.issues.size()) ? "," : "") << "\n";
  }
  os << "  ],\n"
     << "  \"diagnostics\": {\n"
     << R"(    "compatibility_tier": ")" << ToString(report.diagnostics.compatibility_tier)
     << "\",\n"
     << R"(    "hle_calls_total": )" << report.diagnostics.hle_calls_total << ",\n"
     << R"(    "unimplemented_ordinals_hit": )" << report.diagnostics.unimplemented_ordinals_hit
     << ",\n"
     << R"(    "disc_swap_generation": )" << report.diagnostics.disc_swap_generation << ",\n"
     << R"(    "active_thread_count": )" << report.diagnostics.active_thread_count << ",\n"
     << R"(    "stalled": )" << (report.diagnostics.stalled ? "true" : "false") << ",\n"
     << R"(    "stall_swap": )" << report.diagnostics.stall_swap << ",\n"
     << R"(    "stall_since_ms": )" << std::setprecision(2) << report.diagnostics.stall_since_ms
     << ",\n"
     << "    \"unimplemented_ordinals\": [\n";

  {
    std::vector<UnimplementedOrdinalStat> sorted_unimpl = report.boot.unimplemented_ordinals;
    std::ranges::sort(sorted_unimpl,
                      [](const UnimplementedOrdinalStat& a, const UnimplementedOrdinalStat& b) {
                        if (a.hit_count != b.hit_count) {
                          return a.hit_count > b.hit_count;
                        }
                        if (a.library != b.library) {
                          return a.library < b.library;
                        }
                        return a.ordinal < b.ordinal;
                      });
    const std::size_t shown = std::min<std::size_t>(sorted_unimpl.size(), 10U);
    for (std::size_t i = 0U; i < shown; ++i) {
      const auto& u = sorted_unimpl[i];
      os << "      {\n"
         << R"(        "library": ")" << JsonEscape(u.library) << "\",\n"
         << R"(        "ordinal": )" << u.ordinal << ",\n"
         << R"(        "name": ")" << JsonEscape(u.name) << "\",\n"
         << R"(        "calls": )" << u.hit_count << "\n"
         << "      }" << ((i + 1U < shown) ? "," : "") << "\n";
    }
  }

  os << "    ],\n"
     << "    \"active_threads\": [\n";
  for (std::size_t i = 0U; i < report.diagnostics.active_threads.size(); ++i) {
    const auto& th = report.diagnostics.active_threads[i];
    os << "      {\n"
       << R"(        "thread_id": )" << th.thread_id << ",\n"
       << R"(        "name": ")" << JsonEscape(th.name) << "\",\n"
       << R"(        "state": ")" << JsonEscape(th.state) << "\",\n"
       << R"(        "start_address": ")" << FormatHex32(th.start_address) << "\",\n"
       << R"(        "last_pc": ")" << FormatHex32(th.last_pc) << "\"\n"
       << "      }" << ((i + 1U < report.diagnostics.active_threads.size()) ? "," : "") << "\n";
  }

  os << "    ],\n"
     << "    \"swap_timeline\": [\n";
  for (std::size_t i = 0U; i < report.diagnostics.swap_timeline.size(); ++i) {
    const auto& pt = report.diagnostics.swap_timeline[i];
    os << "      {\n"
       << R"(        "step_index": )" << pt.step_index << ",\n"
       << R"(        "step_label": ")" << JsonEscape(pt.step_label) << "\",\n"
       << R"(        "elapsed_ms": )" << std::setprecision(2) << pt.elapsed_ms << ",\n"
       << R"(        "swaps": )" << pt.swaps << ",\n"
       << R"(        "draws": )" << pt.draws << ",\n"
       << R"(        "resolves": )" << pt.resolves << ",\n"
       << R"(        "tier_a": )" << pt.tier_a << ",\n"
       << R"(        "tier_b": )" << pt.tier_b << "\n"
       << "      }" << ((i + 1U < report.diagnostics.swap_timeline.size()) ? "," : "") << "\n";
  }
  os << "    ]\n"
     << "  }";

  if (report.reference_spec_active) {
    os << ",\n"
       << "  \"reference_baselines\": {\n"
       << R"(    "expected": )" << report.reference_checkpoints_expected << ",\n"
       << R"(    "found": )" << report.reference_baselines_found << ",\n"
       << R"(    "missing": )" << report.reference_baselines_missing << ",\n"
       << "    \"missing_checkpoints\": [";
    for (std::size_t i = 0U; i < report.missing_reference_checkpoints.size(); ++i) {
      if (i > 0U) {
        os << ", ";
      }
      os << "\"" << JsonEscape(report.missing_reference_checkpoints[i]) << "\"";
    }
    os << "]\n"
       << "  }";
  }

  if (report.playable_rubric.has_value()) {
    const PlayableRubricEvaluation& pr = *report.playable_rubric;
    os << ",\n"
       << "  \"playable_rubric\": {\n"
       << R"(    "playable": )" << (pr.playable ? "true" : "false") << ",\n"
       << R"(    "criteria_passed": )" << pr.criteria_passed << ",\n"
       << R"(    "criteria_total": )" << pr.criteria_total << ",\n"
       << R"(    "target_fps_pacing_passed": )" << (pr.target_fps_pacing_passed ? "true" : "false")
       << ",\n"
       << R"(    "zero_crashes_and_ordinals_passed": )"
       << (pr.zero_crashes_and_ordinals_passed ? "true" : "false") << ",\n"
       << R"(    "visual_and_ui_integrity_passed": )"
       << (pr.visual_and_ui_integrity_passed ? "true" : "false") << ",\n"
       << R"(    "audio_zero_dropouts_passed": )"
       << (pr.audio_zero_dropouts_passed ? "true" : "false") << ",\n"
       << R"(    "memory_rss_budget_passed": )" << (pr.memory_rss_budget_passed ? "true" : "false")
       << ",\n"
       << R"(    "soak_duration_passed": )" << (pr.soak_duration_passed ? "true" : "false") << ",\n"
       << R"(    "reference_baselines_missing": )"
       << (pr.reference_baselines_missing ? "true" : "false") << ",\n"
       << R"(    "missing_reference_baseline_count": )" << pr.missing_reference_baseline_count
       << ",\n"
       << R"(    "effective_target_fps": )" << std::setprecision(2) << pr.effective_target_fps
       << ",\n"
       << R"(    "effective_min_fps": )" << pr.effective_min_fps << ",\n"
       << R"(    "effective_max_p50_ms": )" << pr.effective_max_p50_ms << ",\n"
       << R"(    "summary": ")" << JsonEscape(pr.summary) << "\",\n"
       << "    \"criteria\": [\n";
    for (std::size_t i = 0U; i < pr.criteria.size(); ++i) {
      const auto& c = pr.criteria[i];
      os << "      {\n"
         << R"(        "name": ")" << JsonEscape(c.name) << "\",\n"
         << R"(        "passed": )" << (c.passed ? "true" : "false") << ",\n"
         << R"(        "measured_value": )" << std::setprecision(4) << c.measured_value << ",\n"
         << R"(        "threshold_value": )" << c.threshold_value << ",\n"
         << R"(        "detail": ")" << JsonEscape(c.detail) << "\"\n"
         << "      }" << ((i + 1U < pr.criteria.size()) ? "," : "") << "\n";
    }
    os << "    ],\n"
       << "    \"failure_reasons\": [";
    for (std::size_t i = 0U; i < pr.failure_reasons.size(); ++i) {
      if (i > 0U) {
        os << ", ";
      }
      os << "\"" << JsonEscape(pr.failure_reasons[i]) << "\"";
    }
    os << "]\n"
       << "  }";
  }

  if (report.ab_tier_comparison.has_value() && report.ab_tier_comparison->enabled) {
    const AbTierComparisonSummary& ab = *report.ab_tier_comparison;
    os << ",\n"
       << "  \"ab_tier_comparison\": {\n"
       << R"(    "enabled": true,)" << "\n"
       << R"(    "ok": )" << (ab.ok ? "true" : "false") << ",\n"
       << R"(    "all_frames_match": )" << (ab.all_frames_match ? "true" : "false") << ",\n"
       << R"(    "auto_output_dir": ")" << JsonEscape(ab.auto_output_dir) << "\",\n"
       << R"(    "tier_a_output_dir": ")" << JsonEscape(ab.tier_a_output_dir) << "\",\n"
       << R"(    "auto_report_json": ")" << JsonEscape(ab.auto_report_json_path) << "\",\n"
       << R"(    "tier_a_report_json": ")" << JsonEscape(ab.tier_a_report_json_path) << "\",\n"
       << R"(    "auto_swaps": )" << ab.auto_swaps << ",\n"
       << R"(    "tier_a_swaps": )" << ab.tier_a_swaps << ",\n"
       << R"(    "auto_tier_a_passes": )" << ab.auto_tier_a_passes << ",\n"
       << R"(    "auto_tier_b_passes": )" << ab.auto_tier_b_passes << ",\n"
       << R"(    "tier_a_mode_tier_a_passes": )" << ab.tier_a_mode_tier_a_passes << ",\n"
       << R"(    "tier_a_mode_tier_b_passes": )" << ab.tier_a_mode_tier_b_passes << ",\n"
       << R"(    "compared_frames": )" << ab.compared_frames << ",\n"
       << R"(    "divergent_frames": )" << ab.divergent_frames << ",\n"
       << R"(    "min_ssim": )" << std::setprecision(5) << ab.min_ssim << ",\n"
       << R"(    "mean_ssim": )" << ab.mean_ssim << ",\n"
       << R"(    "mean_abs_diff": )" << std::setprecision(3) << ab.mean_abs_diff << ",\n"
       << R"(    "max_abs_diff": )" << static_cast<std::uint32_t>(ab.max_abs_diff) << ",\n"
       << R"(    "white_or_black_divergence": )"
       << (ab.white_or_black_divergence ? "true" : "false") << ",\n"
       << R"(    "suspected_locus": ")" << JsonEscape(ab.suspected_locus) << "\",\n"
       << R"(    "summary_line": ")" << JsonEscape(ab.summary_line) << "\",\n"
       << "    \"frames\": [\n";
    for (std::size_t i = 0U; i < ab.frames.size(); ++i) {
      const auto& fc = ab.frames[i];
      os << "      {\n"
         << R"(        "frame_index": )" << fc.frame_index << ",\n"
         << R"(        "label": ")" << JsonEscape(fc.label) << "\",\n"
         << R"(        "ok": )" << (fc.ok ? "true" : "false") << ",\n"
         << R"(        "matches": )" << (fc.matches ? "true" : "false") << ",\n"
         << R"(        "ssim": )" << std::setprecision(5) << fc.ssim << ",\n"
         << R"(        "structural_ssim": )" << fc.structural_ssim << ",\n"
         << R"(        "psnr_db": )" << std::setprecision(2) << fc.psnr_db << ",\n"
         << R"(        "color_hist_distance": )" << std::setprecision(5) << fc.color_hist_distance
         << ",\n"
         << R"(        "mean_abs_diff": )" << std::setprecision(3) << fc.mean_abs_diff << ",\n"
         << R"(        "max_abs_diff": )" << static_cast<std::uint32_t>(fc.max_abs_diff) << ",\n"
         << R"(        "mismatched_pixel_ratio": )" << std::setprecision(5)
         << fc.mismatched_pixel_ratio << ",\n"
         << R"(        "auto_non_black_ratio": )" << fc.auto_non_black_ratio << ",\n"
         << R"(        "tier_a_non_black_ratio": )" << fc.tier_a_non_black_ratio << ",\n"
         << R"(        "auto_mean_luma": )" << fc.auto_mean_luma << ",\n"
         << R"(        "tier_a_mean_luma": )" << fc.tier_a_mean_luma << ",\n"
         << R"(        "white_or_black_divergence": )"
         << (fc.white_or_black_divergence ? "true" : "false") << ",\n"
         << R"(        "auto_screenshot_path": ")" << JsonEscape(fc.auto_screenshot_path) << "\",\n"
         << R"(        "tier_a_screenshot_path": ")" << JsonEscape(fc.tier_a_screenshot_path)
         << "\",\n"
         << R"(        "diff_heatmap_path": ")" << JsonEscape(fc.diff_heatmap_path) << "\",\n"
         << R"(        "diagnosis": ")" << JsonEscape(fc.diagnosis) << "\"\n"
         << "      }" << ((i + 1U < ab.frames.size()) ? "," : "") << "\n";
    }
    os << "    ]\n"
       << "  }";
  }

  os << "\n}\n";
  return os.str();
}

bool PlaytestHarness::WriteReportJson(const PlaytestReport& report,
                                      const std::filesystem::path& path) {
  std::error_code ec;
  if (path.has_parent_path()) {
    fs::create_directories(path.parent_path(), ec);
    if (ec) {
      return false;
    }
  }
  std::ofstream out(path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  const std::string json = SerializeReportJson(report);
  out.write(json.data(), static_cast<std::streamsize>(json.size()));
  return out.good();
}

namespace {

[[nodiscard]] std::string FormatCurrentUtcTimestampIso8601() {
  const std::time_t now = std::time(nullptr);
  std::tm utc_tm{};
  if (::gmtime_r(&now, &utc_tm) == nullptr) {
    return "1970-01-01T00:00:00Z";
  }
  char buf[32];
  if (std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc_tm) == 0U) {
    return "1970-01-01T00:00:00Z";
  }
  return {buf};
}

}  // namespace

PlaytestCertificationReceipt PlaytestHarness::BuildCertificationReceipt(
    const PlaytestReport& report, std::string_view title_name_override) {
  PlaytestCertificationReceipt receipt{};
  receipt.title_id = report.title_id;
  if (!title_name_override.empty()) {
    receipt.title_name = std::string(title_name_override);
  } else if (!report.title_name.empty()) {
    receipt.title_name = report.title_name;
  } else if (!report.title_path.empty()) {
    receipt.title_name = fs::path(report.title_path).stem().string();
  }
  receipt.media_id = report.media_id;
  receipt.timestamp_utc = FormatCurrentUtcTimestampIso8601();
  receipt.audio_backend = report.audio_backend_name;
  receipt.gpu_backend = report.gpu.backend_name;
  receipt.soak_duration_ms = report.elapsed_ms;
  receipt.steady_avg_fps = report.perf.avg_fps;
  receipt.p50_ms = report.perf.p50_ms;
  receipt.p95_ms = report.perf.p95_ms;
  receipt.p99_ms = report.perf.p99_ms;
  receipt.peak_rss_mib = report.perf.peak_rss_mib;
  receipt.audio_underruns = report.telemetry.audio_underruns;
  receipt.hitches_over_100ms = report.perf.steady_state_hitches_gt_100ms;

  double min_ref_ssim = 1.0;
  bool saw_ref = false;
  for (const PlaytestCapturedFrame& cf : report.frames) {
    if (!cf.metrics.has_golden_comparison) {
      continue;
    }
    saw_ref = true;
    const double eff_ssim = (cf.metrics.ref_structural_ssim > 0.0) ? cf.metrics.ref_structural_ssim
                                                                   : cf.metrics.golden_ssim;
    min_ref_ssim = std::min(min_ref_ssim, eff_ssim);
  }
  receipt.structural_ssim = saw_ref ? min_ref_ssim : 0.0;
  receipt.playable_rubric_passed =
      report.playable_rubric.has_value() && report.playable_rubric->playable;
  return receipt;
}

std::string PlaytestHarness::SerializeCertificationReceiptJson(
    const PlaytestCertificationReceipt& receipt) {
  std::ostringstream os;
  os << std::fixed;
  os << "{\n"
     << R"(  "title_id": ")" << TitleProfile::FormatTitleId(receipt.title_id) << "\",\n"
     << R"(  "title_name": ")" << JsonEscape(receipt.title_name) << "\",\n"
     << R"(  "media_id": ")" << TitleProfile::FormatTitleId(receipt.media_id) << "\",\n"
     << R"(  "timestamp_utc": ")" << JsonEscape(receipt.timestamp_utc) << "\",\n"
     << R"(  "audio_backend": ")" << JsonEscape(receipt.audio_backend) << "\",\n"
     << R"(  "gpu_backend": ")" << JsonEscape(receipt.gpu_backend) << "\",\n"
     << R"(  "soak_duration_ms": )" << std::setprecision(2) << receipt.soak_duration_ms << ",\n"
     << R"(  "steady_avg_fps": )" << std::setprecision(2) << receipt.steady_avg_fps << ",\n"
     << R"(  "p50_ms": )" << std::setprecision(3) << receipt.p50_ms << ",\n"
     << R"(  "p95_ms": )" << receipt.p95_ms << ",\n"
     << R"(  "p99_ms": )" << receipt.p99_ms << ",\n"
     << R"(  "peak_rss_mib": )" << std::setprecision(2) << receipt.peak_rss_mib << ",\n"
     << R"(  "audio_underruns": )" << receipt.audio_underruns << ",\n"
     << R"(  "hitches_over_100ms": )" << receipt.hitches_over_100ms << ",\n"
     << R"(  "structural_ssim": )" << std::setprecision(5) << receipt.structural_ssim << ",\n"
     << R"(  "playable_rubric_passed": )" << (receipt.playable_rubric_passed ? "true" : "false")
     << "\n}\n";
  return os.str();
}

bool PlaytestHarness::WriteCertificationReceipt(const PlaytestReport& report,
                                                const std::filesystem::path& certifications_dir,
                                                std::filesystem::path* out_receipt_path,
                                                std::string_view title_name_override) {
  if (out_receipt_path != nullptr) {
    out_receipt_path->clear();
  }
  if (certifications_dir.empty() || report.title_id == 0U || !report.playable_rubric.has_value() ||
      !report.playable_rubric->playable) {
    return false;
  }
  const PlaytestCertificationReceipt receipt =
      BuildCertificationReceipt(report, title_name_override);
  const fs::path receipt_path =
      certifications_dir / (TitleProfile::FormatTitleId(receipt.title_id) + ".playable.json");
  std::error_code ec;
  fs::create_directories(certifications_dir, ec);
  if (ec) {
    return false;
  }
  std::ofstream out(receipt_path, std::ios::out | std::ios::binary | std::ios::trunc);
  if (!out.is_open()) {
    return false;
  }
  const std::string json = SerializeCertificationReceiptJson(receipt);
  out.write(json.data(), static_cast<std::streamsize>(json.size()));
  if (!out.good()) {
    return false;
  }
  if (out_receipt_path != nullptr) {
    *out_receipt_path = receipt_path;
  }
  return true;
}

}  // namespace xello::runtime
