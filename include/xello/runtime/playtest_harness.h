// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/hid/xinput_state.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/telemetry.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::runtime {

// ============================================================================
// Clean-Room RGBA8 Image & PNG Codec (Zero External Dependencies)
// ============================================================================

struct RgbaImage {
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::vector<std::uint8_t> rgba;

  [[nodiscard]] bool empty() const noexcept {
    return width == 0U || height == 0U ||
           rgba.size() != static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U;
  }

  [[nodiscard]] std::size_t pixel_count() const noexcept {
    return static_cast<std::size_t>(width) * static_cast<std::size_t>(height);
  }
};

struct PngDecodeResult {
  bool ok = false;
  RgbaImage image{};
  std::string error_message;
};

// Encodes an RGBA8 image into a standard 8-bit RGBA PNG byte stream (signature + IHDR +
// zlib/stored-DEFLATE IDAT + IEND with IEEE CRC-32 and Adler-32 checksums).
[[nodiscard]] bool EncodePngRgba8(const RgbaImage& image, std::vector<std::uint8_t>* out_png,
                                  std::string* error_out = nullptr);

// Decodes a standard PNG byte stream (8-bit RGB/RGBA/Grayscale/GrayAlpha, stored or Huffman
// DEFLATE, PNG scanline filters 0..4) into a row-major RGBA8 RgbaImage.
[[nodiscard]] PngDecodeResult DecodePngRgba8(std::span<const std::uint8_t> png_bytes);

[[nodiscard]] bool WritePngFile(const std::filesystem::path& path, const RgbaImage& image,
                                std::string* error_out = nullptr);
[[nodiscard]] PngDecodeResult ReadPngFile(const std::filesystem::path& path);

// ============================================================================
// Declarative Playtest Script & Virtual Xbox 360 Controller Actions
// ============================================================================

enum class PlaytestAction : std::uint8_t {
  kPress = 0U,
  kHold = 1U,
  kRelease = 2U,
  kAnalog = 3U,
  kWait = 4U,
  kCapture = 5U,
  kAssertVisual = 6U,
  kAssertPerf = 7U,
  kSwapDisc = 8U,
  kWaitVisualChange = 9U,
};

[[nodiscard]] std::string_view ToString(PlaytestAction action) noexcept;
[[nodiscard]] std::optional<PlaytestAction> ParsePlaytestAction(std::string_view name) noexcept;

// Parses an Xbox 360 button name (case-insensitive): A, B, X, Y, START, BACK, GUIDE,
// DPAD_UP, DPAD_DOWN, DPAD_LEFT, DPAD_RIGHT, LB, RB, LS, RS (plus common aliases).
[[nodiscard]] std::optional<std::uint16_t> ParseXboxButtonName(std::string_view name) noexcept;
[[nodiscard]] std::string FormatXboxButtonMask(std::uint16_t mask);

// Maps normalized analog stick [-1.0, 1.0] -> int16_t and trigger [0.0, 1.0] -> uint8_t.
[[nodiscard]] std::int16_t NormalizedStickToInt16(double value) noexcept;
[[nodiscard]] std::uint8_t NormalizedTriggerToUint8(double value) noexcept;

struct PlaytestRoiAssertion {
  std::string name;
  double x0 = 0.0;
  double y0 = 0.0;
  double x1 = 1.0;
  double y1 = 1.0;

  std::optional<double> min_non_black_ratio;
  std::optional<double> max_non_black_ratio;
  std::optional<double> min_edge_energy;
  std::optional<double> max_edge_energy;
  std::optional<double> max_dominant_color_ratio;
  std::optional<std::uint32_t> min_unique_colors_5bit;
  std::optional<double> min_mean_luma;
  std::optional<double> max_mean_luma;

  // Chroma / fill UI rendering checks (engine- and title-agnostic).
  std::optional<double> min_r_mean;
  std::optional<double> max_r_mean;
  std::optional<double> min_g_mean;
  std::optional<double> max_g_mean;
  std::optional<double> min_b_mean;
  std::optional<double> max_b_mean;
  std::optional<double> min_saturation;
  std::optional<double> max_saturation;
  std::optional<std::string> dominant_channel;
  std::optional<double> min_channel_dominance_ratio;
  std::optional<double> max_flat_occlusion_band_ratio;

  // Positioning / layout / alignment / clipping checks (engine- and title-agnostic).
  std::optional<double> min_centroid_x;
  std::optional<double> max_centroid_x;
  std::optional<double> min_centroid_y;
  std::optional<double> max_centroid_y;
  std::optional<double> max_border_clip_ratio;
  std::optional<double> max_horizontal_asymmetry;
};

struct PlaytestStep {
  PlaytestAction action = PlaytestAction::kWait;
  std::string label;
  std::uint32_t user_index = 0U;

  // Button actions (press / hold / release).
  std::uint16_t button_mask = 0U;

  // Analog stick [-1.0, 1.0] & trigger [0.0, 1.0] targets.
  std::optional<double> lx;
  std::optional<double> ly;
  std::optional<double> rx;
  std::optional<double> ry;
  std::optional<double> lt;
  std::optional<double> rt;
  bool hold_analog = false;

  // Timing & synchronization.
  std::uint32_t duration_ms = 0U;
  std::uint32_t duration_frames = 0U;
  std::uint32_t release_after_ms = 0U;
  std::uint32_t ramp_ms = 0U;
  std::uint32_t wait_swaps = 0U;
  std::uint32_t max_wait_swaps = 0U;
  std::uint32_t poll_interval_swaps = 0U;
  std::uint32_t settle_non_black_swaps = 0U;
  std::optional<double> settle_min_non_black_ratio;
  std::optional<double> min_luma_delta;
  std::optional<std::uint32_t> min_hash_hamming;
  bool fail_on_timeout = false;

  // Multi-disc runtime swap target (`{DISC2}` placeholder, sibling filename, or path).
  std::string disc_path;

  // Capture & visual assertions.
  std::string golden_file;
  std::optional<bool> expect_not_black;
  std::optional<bool> expect_changed_from_prev;
  std::optional<double> min_non_black_ratio;
  std::optional<double> max_tile_seam_score;
  std::optional<double> max_magenta_ratio;
  std::optional<double> min_golden_ssim;
  std::optional<bool> forbid_geometry_explosion;
  std::optional<double> max_geometry_explosion_span_ratio;
  std::optional<bool> forbid_flat_occlusion_band;
  std::optional<double> max_flat_occlusion_band_ratio;
  std::vector<PlaytestRoiAssertion> rois;

  // Performance assertions.
  std::optional<double> min_fps;
  std::optional<double> max_p99_frame_ms;
  std::optional<std::uint64_t> max_hitches_100ms;  // Post-warmup / steady-state hitches >100ms
  std::optional<std::uint64_t> max_total_hitches_100ms;  // Total hitches >100ms (incl. cold boot)
  std::optional<std::uint64_t> max_audio_underruns;
  std::optional<double> max_rss_mib;
  std::optional<double> max_rss_slope_mib_per_min;
};

struct PlaytestScript;

struct PlaytestScriptLoadResult {
  bool ok = false;
  std::string error_message;
  std::unique_ptr<PlaytestScript> script;
};

struct PlaytestScript {
  std::string name = "default_menu_probe";
  std::string description;
  std::uint32_t default_max_ms = 8000U;
  std::uint32_t sample_interval_ms = 4U;
  std::uint32_t warmup_ms = 0U;  // 0 = auto cold-boot warmup window (20% of budget, capped at 30 s)
  std::filesystem::path source_path;
  std::vector<PlaytestStep> steps;

  [[nodiscard]] static PlaytestScriptLoadResult LoadFromString(std::string_view toml_text);
  [[nodiscard]] static PlaytestScriptLoadResult LoadFromFile(const std::filesystem::path& path);
  [[nodiscard]] static PlaytestScript CreateDefaultMenuProbe();
  [[nodiscard]] static PlaytestScript CreateSwapCheckpointProbe(
      std::span<const std::uint32_t> cumulative_swap_checkpoints);
};

// ============================================================================
// Automated Visual Quality, Glitch Detection & Golden Comparison
// ============================================================================

struct FrameVisualMetrics {
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  double non_black_ratio = 0.0;
  double mean_luma = 0.0;
  double luma_stddev = 0.0;
  double dominant_color_ratio = 0.0;
  std::uint32_t unique_quantized_colors = 0U;
  std::uint32_t unique_colors_5bit = 0U;
  double r_mean = 0.0;
  double g_mean = 0.0;
  double b_mean = 0.0;
  double a_mean = 0.0;
  std::uint8_t r_max = 0U;
  std::uint8_t g_max = 0U;
  std::uint8_t b_max = 0U;
  std::uint8_t a_max = 0U;
  double edge_energy = 0.0;
  double magenta_missing_shader_ratio = 0.0;
  double tile_seam_score = 0.0;
  double geometry_explosion_flat_span_ratio = 0.0;

  // Engine-agnostic UI rendering, chroma, layout, clipping & hard-cut occlusion band metrics.
  double mean_saturation = 0.0;
  std::string dominant_channel = "neutral";
  double channel_dominance_ratio = 1.0;
  std::array<double, 2U> luma_centroid_norm = {0.5, 0.5};
  std::array<double, 2U> edge_centroid_norm = {0.5, 0.5};
  std::array<double, 4U> active_bbox_norm = {0.0, 0.0, 0.0, 0.0};
  std::array<double, 4U> border_clip_ratios = {0.0, 0.0, 0.0, 0.0};
  double horizontal_asymmetry = 0.0;
  double flat_occlusion_band_ratio = 0.0;
  double max_abrupt_edge_run_ratio = 0.0;
  std::string flat_occlusion_band_orientation = "none";
  std::array<double, 4U> flat_occlusion_band_bounds_norm = {0.0, 0.0, 0.0, 0.0};

  bool has_prev_comparison = false;
  double frame_diff_mad = 0.0;
  double consecutive_ssim = 1.0;
  double luma_delta_from_prev = 0.0;

  bool has_golden_comparison = false;
  std::string golden_file;
  double golden_ssim = 0.0;
  double golden_psnr_db = 0.0;
  std::uint8_t max_abs_channel_error = 0U;
  double mismatched_pixel_ratio = 0.0;

  // Perceptual real-console reference metrics (resilient to H.264/VP9 compression noise,
  // sensitive to gamma/PWL/7e3/channel-swap/lighting regressions).
  double ref_color_hist_distance = 0.0;
  double ref_structural_ssim = 0.0;
};

struct GoldenCompareResult {
  bool ok = false;
  std::string error_message;
  double ssim = 0.0;
  double psnr_db = 0.0;
  double color_hist_distance = 0.0;
  double structural_ssim = 0.0;
  std::uint8_t max_abs_channel_error = 0U;
  double mismatched_pixel_ratio = 0.0;
  RgbaImage diff_heatmap{};
};

struct TierDifferentialResult {
  bool ok = false;
  bool matches = false;
  std::string error_message;
  double ssim = 0.0;
  double structural_ssim = 0.0;
  double psnr_db = 0.0;
  double color_hist_distance = 0.0;
  std::uint8_t max_abs_channel_error = 0U;
  double mismatched_pixel_ratio = 0.0;
  RgbaImage diff_heatmap{};
  std::string diagnosis;
};

// ============================================================================
// Real Xbox 360 Hardware Reference Spec (.reference.toml)
// ============================================================================

struct ReferenceCheckpoint {
  std::string id;
  std::string expected_menu_inputs;
  std::string local_reference_png;
  std::string visual_expectations;
  std::string known_emulation_glitches_to_watch;
  std::vector<PlaytestRoiAssertion> ui_rois;
};

struct ReferenceSpec {
  std::uint32_t title_id = 0U;
  std::vector<std::uint32_t> alias_title_ids;
  std::string title_name;
  std::string engine;
  std::string publisher;
  std::uint32_t release_year = 0U;

  std::uint32_t native_width = 1280U;
  std::uint32_t native_height = 720U;
  std::string aa_mode;
  double native_fps = 30.0;
  std::string vsync_behavior;
  std::string hdr_edram_notes;

  double min_structural_ssim = 0.72;
  double max_color_hist_distance = 0.22;
  double max_tile_seam_score = 1.25;
  double max_fps_drop_pct = 15.0;
  bool allow_dynamic_sky_particles = true;

  std::vector<ReferenceCheckpoint> checkpoints;
  std::filesystem::path source_path;

  [[nodiscard]] const ReferenceCheckpoint* FindCheckpoint(std::string_view id) const noexcept;
};

struct ReferenceSpecLoadResult {
  bool ok = false;
  std::string error_message;
  ReferenceSpec spec{};
};

[[nodiscard]] ReferenceSpecLoadResult LoadReferenceSpecFromString(std::string_view toml_text);
[[nodiscard]] ReferenceSpecLoadResult LoadReferenceSpecFromFile(const std::filesystem::path& path);

struct VisualAnalyzerThresholds {
  double black_screen_non_black_ratio = 0.005;
  double flat_solid_dominant_ratio = 0.995;
  double flat_solid_max_edge_energy = 0.003;
  double frozen_frame_max_mad = 0.0005;
  double frozen_frame_min_ssim = 0.9995;
  double flicker_min_luma_delta = 0.35;
  double flicker_max_ssim = 0.70;
  double max_tile_seam_score = 1.25;
  double max_magenta_ratio = 0.02;
  double max_geometry_explosion_span_ratio = 0.58;
  double max_flat_occlusion_band_ratio = 0.08;
  double default_min_golden_ssim = 0.95;
  double min_ref_structural_ssim = 0.0;
  double max_ref_color_hist_distance = 1.0;
  std::uint8_t golden_pixel_tolerance = 2U;
  std::uint8_t dead_channel_min_active_max = 96U;
  std::uint32_t dead_channel_min_unique_colors_5bit = 4U;
  double low_fps_threshold = 15.0;
  double stutter_p99_ms_threshold = 50.0;
  double high_rss_mib_threshold = 4096.0;
};

enum class IssueSeverity : std::uint8_t {
  kInfo = 0U,
  kWarning = 1U,
  kError = 2U,
};

enum class IssueCategory : std::uint8_t {
  kBlackScreen = 0U,
  kFlatSolidFrame = 1U,
  kFrozenFrame = 2U,
  kFlickerSpike = 3U,
  kTileSeamCorruption = 4U,
  kMagentaErrorFill = 5U,
  kGoldenSsimRegression = 6U,
  kFrameStutter = 7U,
  kLowFps = 8U,
  kAudioUnderrun = 9U,
  kHighRss = 10U,
  kUnimplementedKernelOrdinal = 11U,
  kAssertionFailed = 12U,
  kDeadColorChannel = 13U,
  kGeometryExplosionSuspect = 14U,
  kFlatOcclusionBand = 15U,
};

[[nodiscard]] std::string_view ToString(IssueSeverity severity) noexcept;
[[nodiscard]] std::string_view ToString(IssueCategory category) noexcept;

struct PlaytestIssue {
  IssueSeverity severity = IssueSeverity::kInfo;
  IssueCategory category = IssueCategory::kAssertionFailed;
  std::size_t step_index = 0U;
  std::uint64_t frame_index = 0U;
  std::string screenshot_path;
  std::string diff_path;
  double metric_value = 0.0;
  double threshold = 0.0;
  std::string diagnosis;
  std::string suggested_subsystem;
};

class FrameQualityAnalyzer {
 public:
  [[nodiscard]] static FrameVisualMetrics Analyze(const RgbaImage& image,
                                                  const RgbaImage* prev_image = nullptr,
                                                  const FrameVisualMetrics* prev_metrics = nullptr);

  // Perceptual HSV + RGB Bhattacharyya color-histogram distance in [0.0, 1.0].
  [[nodiscard]] static double ComputeColorHistogramDistance(const RgbaImage& a,
                                                            const RgbaImage& b) noexcept;

  // Downsampled structural luminance SSIM in [0.0, 1.0] (resilient to video codec artifacts).
  [[nodiscard]] static double ComputeStructuralLumaSsim(const RgbaImage& a, const RgbaImage& b,
                                                        std::uint32_t downsample_factor = 4U);

  [[nodiscard]] static GoldenCompareResult CompareAgainstGolden(const RgbaImage& actual,
                                                                const RgbaImage& golden,
                                                                std::uint8_t pixel_tolerance = 2U,
                                                                bool allow_resize = false);

  // Tier-A TBDR vs. Tier-B Bit-Exact ROV differential cross-check helper.
  [[nodiscard]] static TierDifferentialResult CompareTierFrames(
      std::span<const std::uint8_t> tier_a_rgba, std::span<const std::uint8_t> tier_b_rgba,
      std::uint32_t width, std::uint32_t height, double min_ssim = 0.98,
      double max_color_hist_distance = 0.05, std::uint8_t pixel_tolerance = 2U);

  [[nodiscard]] static RgbaImage CropNormalizedRoi(const RgbaImage& image, double x0, double y0,
                                                   double x1, double y1);

  [[nodiscard]] static std::vector<PlaytestIssue> EvaluateRoiAssertions(
      const RgbaImage& image, std::span<const PlaytestRoiAssertion> rois,
      std::size_t step_index = 0U, std::uint64_t frame_index = 0U,
      std::string_view screenshot_path = {}, std::string_view diff_path = {});

  [[nodiscard]] static std::vector<PlaytestIssue> DetectVisualAnomalies(
      const FrameVisualMetrics& metrics, std::size_t step_index, std::uint64_t frame_index,
      std::string_view screenshot_path, std::string_view diff_path,
      const VisualAnalyzerThresholds& thresholds = {}, bool check_frozen = true);
};

// ============================================================================
// Correlated Performance & Emulation Telemetry Report
// ============================================================================

struct RssSample {
  double elapsed_ms = 0.0;
  double rss_mib = 0.0;
};

struct PlaytestPerfSummary {
  std::uint64_t sample_count = 0U;
  double avg_ms = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double max_ms = 0.0;
  double avg_fps = 0.0;
  std::uint64_t stutters_gt_16_7ms = 0U;
  std::uint64_t stutters_gt_33_3ms = 0U;
  std::uint64_t hitches_gt_100ms = 0U;
  std::uint64_t cold_boot_hitches_gt_100ms = 0U;
  std::uint64_t steady_state_hitches_gt_100ms = 0U;
  std::uint64_t warmup_sample_count = 0U;
  std::uint64_t steady_state_sample_count = 0U;
  double warmup_cutoff_ms = 0.0;
  double steady_state_p99_ms = 0.0;
  double steady_state_max_ms = 0.0;
  double rss_start_mib = 0.0;
  double rss_end_mib = 0.0;
  double peak_rss_mib = 0.0;
  double final_rss_mib = 0.0;
  double rss_slope_mib_per_min = 0.0;
  double rss_warmup_cutoff_ms = 0.0;
  std::uint64_t rss_sample_count = 0U;
  std::uint64_t rss_steady_sample_count = 0U;
};

// Computes sustained steady-state RSS slope (MiB/min) via ordinary least squares across samples
// captured after the initial warmup fraction (default: first 20% of observed sample time span).
[[nodiscard]] double ComputeSteadyStateRssSlopeMiBPerMin(
    std::span<const RssSample> rss_samples, double warmup_fraction = 0.20,
    std::uint64_t* out_steady_sample_count = nullptr,
    double* out_warmup_cutoff_ms = nullptr) noexcept;

[[nodiscard]] PlaytestPerfSummary ComputePerfSummary(std::span<const double> frame_times_ms,
                                                     double peak_rss_mib = 0.0,
                                                     double final_rss_mib = 0.0);

[[nodiscard]] PlaytestPerfSummary ComputePerfSummaryWithSoakTelemetry(
    std::span<const double> frame_times_ms, std::span<const double> frame_elapsed_ms,
    std::span<const RssSample> rss_samples, double total_elapsed_ms = 0.0,
    double warmup_fraction = 0.20, std::optional<double> explicit_hitch_warmup_ms = std::nullopt,
    double fallback_peak_rss_mib = 0.0, double fallback_final_rss_mib = 0.0);

struct PlaytestGpuSummary {
  std::string backend_name;
  std::uint64_t draws_executed = 0U;
  std::uint64_t resolves_executed = 0U;
  std::uint64_t swaps_committed = 0U;
  std::uint64_t tier_a_passes = 0U;
  std::uint64_t tier_b_passes = 0U;
  std::uint64_t tier_escalations = 0U;
  std::uint64_t memexport_draws = 0U;
  std::uint64_t pipeline_compiles = 0U;
  std::uint64_t shader_compiles = 0U;
  // Read-only GPU/LRU residency & warm-cache stats harvested from Metal4GraphicsStats.
  std::uint64_t texture_cache_resident_bytes = 0U;
  std::uint64_t texture_cache_entries = 0U;
  std::uint64_t texture_cache_hits = 0U;
  std::uint64_t texture_cache_misses = 0U;
  std::uint64_t texture_cache_lru_evictions = 0U;
  std::uint64_t texture_staging_bytes = 0U;
  std::uint64_t texture_staging_trims = 0U;
  std::uint64_t edram_private_resident_bytes = 0U;
  std::uint64_t edram_surface_evictions = 0U;
  std::uint64_t edram_staging_bytes = 0U;
  std::uint64_t edram_staging_trims = 0U;
  bool shader_archive_loaded = false;
  std::uint64_t shader_archive_binary_hits = 0U;
  std::uint64_t pipeline_hitches_gt_100ms = 0U;
  double pipeline_max_get_or_create_ms = 0.0;
  std::uint64_t async_specializations_completed = 0U;
  std::string archive_state;
};

// Classifies Metal 4.1 shader archive warm/partial/cold/n/a state matching
// scripts/diff_playtest.py::classify_archive_state().
[[nodiscard]] std::string_view ClassifyShaderArchiveState(const PlaytestGpuSummary& gpu) noexcept;

struct PlaytestCapturedFrame {
  std::uint64_t capture_index = 0U;
  std::uint64_t swap_count = 0U;
  std::size_t step_index = 0U;
  std::string label;
  std::string source;
  std::string screenshot_path;
  std::string diff_path;
  double timestamp_ms = 0.0;
  FrameVisualMetrics metrics{};
};

struct PlaytestStepRecord {
  std::size_t step_index = 0U;
  PlaytestAction action = PlaytestAction::kWait;
  std::string label;
  bool passed = true;
  double started_ms = 0.0;
  double duration_ms = 0.0;
  std::uint64_t swaps_at_start = 0U;
  std::uint64_t swaps_at_end = 0U;
  std::uint64_t draws_at_start = 0U;
  std::uint64_t draws_at_end = 0U;
  std::uint64_t resolves_at_start = 0U;
  std::uint64_t resolves_at_end = 0U;
  bool has_visual_delta_probe = false;
  double pre_post_frame_mad = 0.0;
  double pre_post_luma_delta = 0.0;
  double pre_post_draw_rate_delta = 0.0;
  bool ref_roi_transition_observed = false;
  std::string detail;
};

// Automated objective compatibility tier aligned with IMPLEMENTATION_PLAN.md §7.1.
enum class CompatibilityTier : std::uint8_t {
  kNone = 0U,
  kBooting = 1U,
  kMenus = 2U,
  kInGame = 3U,
};

[[nodiscard]] std::string_view ToString(CompatibilityTier tier) noexcept;

// ============================================================================
// Objective `Playable` Rubric Evaluator (docs/COMPATIBILITY_MATRIX.toml)
// ============================================================================

struct PlayableRubricConfig {
  // Criterion 1: Sustained 30/60 FPS target pacing on Apple Silicon (M3-M6).
  double target_fps = 30.0;
  double max_fps_drop_pct = 15.0;
  double max_p50_frame_ms = 0.0;  // 0.0 => auto (1000.0 / target_fps * 1.15)
  std::uint64_t max_steady_hitches_100ms = 0U;

  // Criterion 2: 0 guest crashes, 0 unimplemented ordinals, 0 softlocks/stalls.
  bool require_in_game_tier = true;
  bool forbid_stalls = true;

  // Criterion 3: 0 visual / UI / flat-occlusion / ROV / clipping errors (+ ref SSIM >= 0.72).
  double min_ref_structural_ssim = 0.72;
  double max_ref_color_hist_distance = 0.22;
  double max_tile_seam_score = 1.25;
  double max_flat_occlusion_band_ratio = 0.08;
  bool require_reference_baselines = false;
  bool allow_missing_reference_baselines = false;
  std::vector<std::string> required_reference_checkpoint_ids;

  // Criterion 4: Clean multi-voice XMA/XMA2 audio (real AUHAL backend + 0 dropouts/underruns).
  std::uint64_t max_audio_underruns = 0U;
  bool require_auhal_backend = true;

  // Criterion 5: <= 3.5 GiB peak RSS (3584.0 MiB) + optional steady-state RSS slope & soak floor.
  double max_peak_rss_mib = 3584.0;
  std::optional<double> max_rss_slope_mib_per_min;
  double min_soak_duration_ms = 0.0;  // Set to 900000.0 for full 15-min certification gate.

  [[nodiscard]] static PlayableRubricConfig FromReferenceSpec(const ReferenceSpec& spec,
                                                              double min_soak_duration_ms = 0.0);
};

struct PlayableRubricCriterion {
  std::string name;
  bool passed = false;
  double measured_value = 0.0;
  double threshold_value = 0.0;
  std::string detail;
};

struct PlayableRubricEvaluation {
  bool playable = false;
  bool target_fps_pacing_passed = false;
  bool zero_crashes_and_ordinals_passed = false;
  bool visual_and_ui_integrity_passed = false;
  bool audio_zero_dropouts_passed = false;
  bool memory_rss_budget_passed = false;
  bool soak_duration_passed = true;
  bool reference_baselines_missing = false;
  std::size_t missing_reference_baseline_count = 0U;
  std::uint32_t criteria_passed = 0U;
  std::uint32_t criteria_total = 5U;
  double effective_target_fps = 30.0;
  double effective_min_fps = 25.5;
  double effective_max_p50_ms = 38.3333;
  std::vector<PlayableRubricCriterion> criteria;
  std::vector<std::string> failure_reasons;
  std::string summary;
};

// Compact GPU/swap progress checkpoint captured at each playtest step boundary to pinpoint
// exact stall timestamps and swap counts with zero runtime overhead.
struct PlaytestSwapTimelinePoint {
  std::size_t step_index = 0U;
  std::string step_label;
  double elapsed_ms = 0.0;
  std::uint64_t swaps = 0U;
  std::uint64_t draws = 0U;
  std::uint64_t resolves = 0U;
  std::uint64_t tier_a = 0U;
  std::uint64_t tier_b = 0U;
};

// Lightweight snapshot of a registered guest XThread captured immediately before shutdown.
struct PlaytestActiveThreadInfo {
  std::uint32_t thread_id = 0U;
  std::string name;
  std::string state;
  std::uint32_t start_address = 0U;
  std::uint32_t last_pc = 0U;
};

// Built-in stall & menu-progression diagnostics attached to every PlaytestReport.
struct PlaytestDiagnostics {
  CompatibilityTier compatibility_tier = CompatibilityTier::kNone;
  std::uint64_t hle_calls_total = 0U;
  std::uint64_t unimplemented_ordinals_hit = 0U;
  std::uint64_t disc_swap_generation = 0U;
  std::uint32_t active_thread_count = 0U;
  bool stalled = false;
  std::uint64_t stall_swap = 0U;
  double stall_since_ms = 0.0;
  std::vector<PlaytestActiveThreadInfo> active_threads;
  std::vector<PlaytestSwapTimelinePoint> swap_timeline;
};

struct PlaytestRunConfig {
  std::filesystem::path output_dir = std::filesystem::path(".local-baselines") / "playtest";
  std::filesystem::path golden_dir;
  std::filesystem::path disc2_path;
  std::optional<ReferenceSpec> reference_spec;
  std::uint32_t max_ms = 8000U;
  std::uint32_t cold_boot_warmup_ms = 0U;  // 0 = auto (script warmup_ms or min(20% max_ms, 30s))
  double min_soak_duration_ms = 0.0;
  bool extend_until_draw_or_deadline = false;
  bool capture_gputrace_on_error = false;
  bool require_live_metal4 = false;
  bool allow_missing_reference_baselines = false;
  bool emit_auto_issues = true;
  bool write_report_json = true;
  VisualAnalyzerThresholds thresholds{};
};

struct AbTierFrameComparison {
  std::size_t frame_index = 0U;
  std::string label;
  std::string auto_screenshot_path;
  std::string tier_a_screenshot_path;
  std::string diff_heatmap_path;
  bool ok = false;
  bool matches = false;
  double ssim = 0.0;
  double structural_ssim = 0.0;
  double psnr_db = 0.0;
  double color_hist_distance = 0.0;
  double mean_abs_diff = 0.0;
  std::uint8_t max_abs_diff = 0U;
  double mismatched_pixel_ratio = 0.0;
  double auto_non_black_ratio = 0.0;
  double tier_a_non_black_ratio = 0.0;
  double auto_mean_luma = 0.0;
  double tier_a_mean_luma = 0.0;
  bool white_or_black_divergence = false;
  std::string diagnosis;
};

struct AbTierComparisonSummary {
  bool enabled = false;
  bool ok = false;
  bool all_frames_match = false;
  std::string auto_output_dir;
  std::string tier_a_output_dir;
  std::string auto_report_json_path;
  std::string tier_a_report_json_path;
  std::uint64_t auto_swaps = 0U;
  std::uint64_t tier_a_swaps = 0U;
  std::uint64_t auto_tier_a_passes = 0U;
  std::uint64_t auto_tier_b_passes = 0U;
  std::uint64_t tier_a_mode_tier_a_passes = 0U;
  std::uint64_t tier_a_mode_tier_b_passes = 0U;
  std::size_t compared_frames = 0U;
  std::size_t divergent_frames = 0U;
  double min_ssim = 1.0;
  double mean_ssim = 1.0;
  double mean_abs_diff = 0.0;
  std::uint8_t max_abs_diff = 0U;
  bool white_or_black_divergence = false;
  std::string suspected_locus;
  std::string summary_line;
  std::vector<AbTierFrameComparison> frames;
};

struct PlaytestReport {
  bool ok = false;
  bool passed = false;
  std::string script_name;
  std::string title_path;
  std::string title_name;
  std::uint32_t title_id = 0U;
  std::uint32_t media_id = 0U;
  std::string audio_backend_name;
  std::string output_dir;
  std::string report_json_path;
  std::string gputrace_path;
  double elapsed_ms = 0.0;
  bool terminated_by_max_ms_cap = false;
  std::size_t steps_total = 0U;
  std::size_t steps_skipped_by_cap = 0U;
  bool reference_spec_active = false;
  std::size_t reference_checkpoints_expected = 0U;
  std::size_t reference_baselines_found = 0U;
  std::size_t reference_baselines_missing = 0U;
  std::vector<std::string> missing_reference_checkpoints;
  BootReport boot{};
  TelemetrySnapshot telemetry{};
  PlaytestGpuSummary gpu{};
  PlaytestPerfSummary perf{};
  std::vector<PlaytestStepRecord> steps;
  std::vector<PlaytestCapturedFrame> frames;
  std::vector<PlaytestIssue> issues;
  PlaytestDiagnostics diagnostics{};
  std::optional<PlayableRubricEvaluation> playable_rubric;
  std::optional<AbTierComparisonSummary> ab_tier_comparison;
  std::uint32_t error_count = 0U;
  std::uint32_t warning_count = 0U;
  std::uint32_t info_count = 0U;
  std::string summary;
};

struct PlaytestCertificationReceipt {
  std::uint32_t title_id = 0U;
  std::string title_name;
  std::uint32_t media_id = 0U;
  std::string timestamp_utc;
  std::string audio_backend;
  std::string gpu_backend;
  double soak_duration_ms = 0.0;
  double steady_avg_fps = 0.0;
  double p50_ms = 0.0;
  double p95_ms = 0.0;
  double p99_ms = 0.0;
  double peak_rss_mib = 0.0;
  std::uint64_t audio_underruns = 0U;
  std::uint64_t hitches_over_100ms = 0U;
  double structural_ssim = 0.0;
  bool playable_rubric_passed = false;
};

class PlaytestHarness {
 public:
  [[nodiscard]] static PlaytestReport RunTitle(const std::filesystem::path& title_path,
                                               const EmulatorConfig& emu_config,
                                               const PlaytestScript& script,
                                               const PlaytestRunConfig& run_config = {});

  [[nodiscard]] static PlaytestReport RunXexBuffer(std::string_view module_name,
                                                   std::span<const std::byte> xex_bytes,
                                                   const EmulatorConfig& emu_config,
                                                   const PlaytestScript& script,
                                                   const PlaytestRunConfig& run_config = {});

  // Automated Two-Tier eDRAM bisect: runs first with `gpu.edram_mode = "auto"` (`<out>/auto`) and
  // then with `gpu.edram_mode = "tier_a"` (`<out>/tier_a`), compares captured frames via
  // FrameQualityAnalyzer::CompareTierFrames(), and attaches `ab_tier_comparison` to the report.
  [[nodiscard]] static PlaytestReport RunTitleAbTierA(const std::filesystem::path& title_path,
                                                      const EmulatorConfig& emu_config,
                                                      const PlaytestScript& script,
                                                      const PlaytestRunConfig& run_config = {});

  [[nodiscard]] static PlaytestReport RunXexBufferAbTierA(std::string_view module_name,
                                                          std::span<const std::byte> xex_bytes,
                                                          const EmulatorConfig& emu_config,
                                                          const PlaytestScript& script,
                                                          const PlaytestRunConfig& run_config = {});

  [[nodiscard]] static AbTierComparisonSummary CompareAbTierReports(
      const PlaytestReport& auto_report, const PlaytestReport& tier_a_report,
      const std::filesystem::path& diff_output_dir = {}, std::uint8_t pixel_tolerance = 2U);

  [[nodiscard]] static CompatibilityTier ClassifyCompatibilityTier(
      const PlaytestReport& report) noexcept;

  // Evaluates the 5 objective `Playable` rubric criteria from docs/COMPATIBILITY_MATRIX.toml:
  //   1. Target FPS pacing (avg_fps, p50_ms, steady_state_hitches_gt_100ms)
  //   2. Zero guest crashes, zero unimplemented ordinals, zero softlocks/stalls (+ in_game tier)
  //   3. Zero visual/UI/flat-occlusion/seam/magenta errors (+ ref_structural_ssim >= 0.72)
  //   4. Zero AUHAL audio dropouts / underruns
  //   5. Peak UMA RSS <= 3.5 GiB (3584.0 MiB) (+ optional steady-state RSS slope & soak duration)
  [[nodiscard]] static PlayableRubricEvaluation EvaluatePlayableRubric(
      const PlaytestReport& report, const PlayableRubricConfig& config = {});

  [[nodiscard]] static PlayableRubricEvaluation EvaluatePlayableRubric(
      const PlaytestReport& report, const ReferenceSpec& reference_spec,
      double min_soak_duration_ms = 0.0);

  // Resolves a `swap_disc` step's `disc_path` (`{DISC2}` placeholder -> `disc2_path`, or relative
  // sibling filename resolved against `title_path`'s parent directory).
  [[nodiscard]] static std::filesystem::path ResolveDiscSwapPath(
      std::string_view step_disc_path, const std::filesystem::path& title_path,
      const std::filesystem::path& disc2_path);

  // Resolves a real-hardware reference PNG path for a capture checkpoint label, checking explicit
  // ReferenceSpec paths, golden_dir overrides, and the canonical
  // `.local-baselines/playtest/<TITLE_ID>/reference/<checkpoint_id>.png` location.
  [[nodiscard]] static std::filesystem::path ResolveReferenceCheckpointPngPath(
      std::string_view checkpoint_label, std::uint32_t active_title_id,
      const std::optional<ReferenceSpec>& reference_spec,
      const std::filesystem::path& golden_dir = {});

  [[nodiscard]] static bool DetectSwapTimelineStall(
      const std::vector<PlaytestSwapTimelinePoint>& timeline, std::string_view stop_reason,
      std::uint64_t* out_stall_swap = nullptr, double* out_stall_since_ms = nullptr) noexcept;

  // Resolves known multi-package / PIRS relaunch alias Title IDs (e.g. 5841144C -> 43430840) to
  // their canonical Title ID using built-in pairs plus optional docs/COMPATIBILITY_MATRIX.toml.
  [[nodiscard]] static std::uint32_t ResolveCanonicalTitleIdAlias(
      std::uint32_t title_id, const std::filesystem::path& compat_matrix_path = {});

  // Auto-discovers `tests/playtest/reference_specs/<TITLE_ID>.reference.toml` (honoring alias
  // Title IDs such as 5841144C -> 43430840).
  [[nodiscard]] static std::filesystem::path ResolveReferenceSpecPathForTitle(
      std::uint32_t title_id, const std::filesystem::path& reference_specs_dir = {});

  [[nodiscard]] static std::optional<ReferenceSpec> AutoDiscoverReferenceSpecForTitle(
      std::uint32_t title_id, const std::filesystem::path& reference_specs_dir = {});

  // Builds, serializes, and writes rotation-persistent Playable certification receipts
  // (`.local-baselines/certifications/<TITLE_ID>.playable.json`) when EvaluatePlayableRubric()
  // passes (`playable == true`) on a retail title (`title_id != 0`).
  [[nodiscard]] static PlaytestCertificationReceipt BuildCertificationReceipt(
      const PlaytestReport& report, std::string_view title_name_override = {});
  [[nodiscard]] static std::string SerializeCertificationReceiptJson(
      const PlaytestCertificationReceipt& receipt);
  [[nodiscard]] static bool WriteCertificationReceipt(
      const PlaytestReport& report, const std::filesystem::path& certifications_dir,
      std::filesystem::path* out_receipt_path = nullptr, std::string_view title_name_override = {});

  [[nodiscard]] static std::string SerializeReportJson(const PlaytestReport& report);
  [[nodiscard]] static bool WriteReportJson(const PlaytestReport& report,
                                            const std::filesystem::path& path);
};

// ============================================================================
// P2-1 / Sprint #10: 10-Suite Clean-Room Hardware Micro-Test ROM & Golden Verifier
// ============================================================================

struct HwGoldenCaseCheck {
  std::string name;
  std::uint32_t word_index = 0U;
  std::uint32_t expected_u32 = 0U;
  std::uint32_t actual_u32 = 0U;
  bool passed = false;
};

struct HwGoldenSuiteResult {
  std::string suite_id;
  std::string manifest_path;
  std::string subsystem;
  std::string description;
  bool ok = false;
  bool passed = false;
  bool tier2_aot_parity_checked = false;
  bool tier2_aot_parity_passed = true;
  bool live_gpu_parity_checked = false;
  bool live_gpu_parity_passed = true;
  std::uint32_t live_gpu_crc32 = 0U;
  std::uint32_t output_word_count = 0U;
  std::uint32_t expected_crc32 = 0U;
  std::uint32_t computed_crc32 = 0U;
  std::size_t checks_total = 0U;
  std::size_t checks_passed = 0U;
  double elapsed_ms = 0.0;
  std::string error_message;
  std::vector<HwGoldenCaseCheck> failed_checks;
};

struct HwGoldenVerifyOptions {
  std::filesystem::path fixtures_dir = std::filesystem::path("tests") / "hw_fixtures";
  std::string suite_filter;  // Empty or "all" => run all 10 canonical suites
  bool try_live_metal4 = false;
  bool require_live_metal4 = false;
};

struct HwGoldenVerifySummary {
  bool ok = false;
  bool passed = false;
  std::string fixtures_dir;
  std::size_t suites_requested = 0U;
  std::size_t suites_passed = 0U;
  std::size_t suites_failed = 0U;
  double total_elapsed_ms = 0.0;
  std::vector<HwGoldenSuiteResult> suites;
  std::string error_message;
};

class HwGoldenVerifier {
 public:
  [[nodiscard]] static std::span<const std::string_view> CanonicalSuiteIds() noexcept;
  [[nodiscard]] static HwGoldenVerifySummary Verify(const HwGoldenVerifyOptions& options = {});
  [[nodiscard]] static std::string FormatTableReport(const HwGoldenVerifySummary& summary);
  [[nodiscard]] static std::string SerializeJsonReport(const HwGoldenVerifySummary& summary);
};

}  // namespace xello::runtime
