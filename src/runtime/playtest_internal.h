// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/runtime/playtest_harness.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::runtime::detail {

// CRC-32 helpers (defined in playtest_png.cc).
[[nodiscard]] std::uint32_t UpdateCrc32(std::uint32_t crc,
                                        std::span<const std::uint8_t> data) noexcept;
[[nodiscard]] std::uint32_t ComputeCrc32(std::span<const std::uint8_t> data) noexcept;

// String, filename & JSON helpers (defined in playtest_report.cc).
[[nodiscard]] std::string_view TrimAscii(std::string_view text) noexcept;
[[nodiscard]] bool EqualsIgnoreCaseAscii(std::string_view lhs, std::string_view rhs) noexcept;
[[nodiscard]] std::string SanitizeFilenameToken(std::string_view text);
[[nodiscard]] std::string JsonEscape(std::string_view text);
[[nodiscard]] std::string FormatHex32(std::uint32_t v);

// Image & issue helpers (defined in playtest_image_metrics.cc).
[[nodiscard]] PlaytestIssue MakeIssue(IssueSeverity severity, IssueCategory category,
                                      std::size_t step_index, std::uint64_t frame_index,
                                      std::string diagnosis, std::string suggested_subsystem,
                                      std::string screenshot_path = {}, std::string diff_path = {},
                                      double metric_value = 0.0, double threshold = 0.0);
[[nodiscard]] double PixelLuma01(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept;
[[nodiscard]] double PixelLuma255(std::uint8_t r, std::uint8_t g, std::uint8_t b) noexcept;
[[nodiscard]] double ComputeNonBlackRatio(const RgbaImage& image) noexcept;
[[nodiscard]] double ComputeMeanLuma(const RgbaImage& image) noexcept;
[[nodiscard]] double ComputeFrameDiffMad(const RgbaImage& a, const RgbaImage& b) noexcept;
[[nodiscard]] RgbaImage ResizeRgbaBilinear(const RgbaImage& src, std::uint32_t dst_w,
                                           std::uint32_t dst_h);

// Spec & path helpers (defined in playtest_spec.cc).
[[nodiscard]] const ReferenceCheckpoint* FindMatchingReferenceCheckpoint(
    const ReferenceSpec& spec, std::string_view label) noexcept;
[[nodiscard]] std::filesystem::path SiblingBaseDirectory(const std::filesystem::path& path);

// Math helpers (defined in playtest_rubric.cc).
[[nodiscard]] double PercentileSorted(const std::vector<double>& sorted, double pct) noexcept;

}  // namespace xello::runtime::detail
