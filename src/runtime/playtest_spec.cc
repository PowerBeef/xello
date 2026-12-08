// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/title_profile.h"

#include "playtest_internal.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mach-o/dyld.h>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <toml++/toml.hpp>
#include <utility>
#include <vector>

namespace xello::runtime {

namespace fs = std::filesystem;

namespace detail {

[[nodiscard]] const ReferenceCheckpoint* FindMatchingReferenceCheckpoint(
    const ReferenceSpec& spec, std::string_view label) noexcept {
  if (label.empty()) {
    return nullptr;
  }
  if (const ReferenceCheckpoint* exact = spec.FindCheckpoint(label); exact != nullptr) {
    return exact;
  }
  const ReferenceCheckpoint* best_prefix = nullptr;
  for (const auto& cp : spec.checkpoints) {
    if (!cp.id.empty() && label.starts_with(cp.id)) {
      if (best_prefix == nullptr || cp.id.size() > best_prefix->id.size()) {
        best_prefix = &cp;
      }
    }
  }
  return best_prefix;
}

[[nodiscard]] fs::path SiblingBaseDirectory(const fs::path& path) {
  if (path.empty()) {
    return {};
  }
  if (path.filename().empty()) {
    return path.parent_path().parent_path();
  }
  return path.parent_path();
}

}  // namespace detail

namespace {

using detail::EqualsIgnoreCaseAscii;
using detail::SanitizeFilenameToken;
using detail::SiblingBaseDirectory;
using detail::TrimAscii;

[[nodiscard]] bool ReadTomlDouble(const toml::node* node, double* out) noexcept {
  if (node == nullptr) {
    return false;
  }
  if (const auto* fval = node->as_floating_point()) {
    *out = fval->get();
    return true;
  }
  if (const auto* ival = node->as_integer()) {
    *out = static_cast<double>(ival->get());
    return true;
  }
  return false;
}

[[nodiscard]] bool ReadTomlUint32(const toml::node* node, std::uint32_t* out) noexcept {
  if (node == nullptr) {
    return false;
  }
  const auto* ival = node->as_integer();
  if (ival == nullptr) {
    return false;
  }
  const std::int64_t raw = ival->get();
  if (raw < 0 || std::cmp_greater(raw, std::numeric_limits<std::uint32_t>::max())) {
    return false;
  }
  *out = static_cast<std::uint32_t>(raw);
  return true;
}

[[nodiscard]] bool ReadTomlUint64(const toml::node* node, std::uint64_t* out) noexcept {
  if (node == nullptr) {
    return false;
  }
  const auto* ival = node->as_integer();
  if (ival == nullptr || ival->get() < 0) {
    return false;
  }
  *out = static_cast<std::uint64_t>(ival->get());
  return true;
}

[[nodiscard]] bool ParseRoiAssertionTable(const toml::table& r_tbl, std::size_t r_idx,
                                          std::string_view context_prefix,
                                          PlaytestRoiAssertion* out_roi, std::string* out_error) {
  PlaytestRoiAssertion roi{};
  if (const auto* rn = r_tbl.get("name")) {
    const auto* s = rn->as_string();
    if (s == nullptr) {
      *out_error = std::string(context_prefix) + " roi #" + std::to_string(r_idx) +
                   " 'name' must be a string";
      return false;
    }
    roi.name = s->get();
  }
  if (roi.name.empty()) {
    roi.name = "roi_" + std::to_string(r_idx);
  }
  const std::string roi_prefix = std::string(context_prefix) + " roi '" + roi.name + "'";

  const auto parse_roi_coord = [&](const char* key, double* dst) -> bool {
    if (const auto* node = r_tbl.get(key)) {
      double v = 0.0;
      if (!ReadTomlDouble(node, &v) || !std::isfinite(v)) {
        *out_error = roi_prefix + " '" + std::string(key) + "' must be a finite number";
        return false;
      }
      *dst = v;
    }
    return true;
  };
  if (!parse_roi_coord("x0", &roi.x0) || !parse_roi_coord("y0", &roi.y0) ||
      !parse_roi_coord("x1", &roi.x1) || !parse_roi_coord("y1", &roi.y1)) {
    return false;
  }
  if (roi.x0 < 0.0 || roi.x0 >= roi.x1 || roi.x1 > 1.0 || roi.y0 < 0.0 || roi.y0 >= roi.y1 ||
      roi.y1 > 1.0) {
    *out_error = roi_prefix + " requires 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0";
    return false;
  }

  const auto parse_roi_range = [&](const char* key, double lo, double hi,
                                   std::optional<double>* dst) -> bool {
    if (const auto* node = r_tbl.get(key)) {
      double v = 0.0;
      if (!ReadTomlDouble(node, &v) || !std::isfinite(v) || v < lo || v > hi) {
        std::ostringstream oss;
        oss << roi_prefix << " '" << key << "' must be in [" << lo << ", " << hi << "]";
        *out_error = oss.str();
        return false;
      }
      *dst = v;
    }
    return true;
  };
  const auto parse_roi_nonneg = [&](const char* key, std::optional<double>* dst) -> bool {
    if (const auto* node = r_tbl.get(key)) {
      double v = 0.0;
      if (!ReadTomlDouble(node, &v) || !std::isfinite(v) || v < 0.0) {
        *out_error = roi_prefix + " '" + std::string(key) + "' must be a non-negative number";
        return false;
      }
      *dst = v;
    }
    return true;
  };

  if (!parse_roi_range("min_non_black_ratio", 0.0, 1.0, &roi.min_non_black_ratio) ||
      !parse_roi_range("max_non_black_ratio", 0.0, 1.0, &roi.max_non_black_ratio) ||
      !parse_roi_nonneg("min_edge_energy", &roi.min_edge_energy) ||
      !parse_roi_nonneg("max_edge_energy", &roi.max_edge_energy) ||
      !parse_roi_range("max_dominant_color_ratio", 0.0, 1.0, &roi.max_dominant_color_ratio) ||
      !parse_roi_range("min_mean_luma", 0.0, 1.0, &roi.min_mean_luma) ||
      !parse_roi_range("max_mean_luma", 0.0, 1.0, &roi.max_mean_luma) ||
      !parse_roi_range("min_r_mean", 0.0, 255.0, &roi.min_r_mean) ||
      !parse_roi_range("max_r_mean", 0.0, 255.0, &roi.max_r_mean) ||
      !parse_roi_range("min_g_mean", 0.0, 255.0, &roi.min_g_mean) ||
      !parse_roi_range("max_g_mean", 0.0, 255.0, &roi.max_g_mean) ||
      !parse_roi_range("min_b_mean", 0.0, 255.0, &roi.min_b_mean) ||
      !parse_roi_range("max_b_mean", 0.0, 255.0, &roi.max_b_mean) ||
      !parse_roi_range("min_saturation", 0.0, 1.0, &roi.min_saturation) ||
      !parse_roi_range("max_saturation", 0.0, 1.0, &roi.max_saturation) ||
      !parse_roi_nonneg("min_channel_dominance_ratio", &roi.min_channel_dominance_ratio) ||
      !parse_roi_range("max_flat_occlusion_band_ratio", 0.0, 1.0,
                       &roi.max_flat_occlusion_band_ratio) ||
      !parse_roi_range("min_centroid_x", 0.0, 1.0, &roi.min_centroid_x) ||
      !parse_roi_range("max_centroid_x", 0.0, 1.0, &roi.max_centroid_x) ||
      !parse_roi_range("min_centroid_y", 0.0, 1.0, &roi.min_centroid_y) ||
      !parse_roi_range("max_centroid_y", 0.0, 1.0, &roi.max_centroid_y) ||
      !parse_roi_range("max_border_clip_ratio", 0.0, 1.0, &roi.max_border_clip_ratio) ||
      !parse_roi_range("max_horizontal_asymmetry", 0.0, 1.0, &roi.max_horizontal_asymmetry)) {
    return false;
  }

  if (const auto* dc = r_tbl.get("dominant_channel")) {
    const auto* s = dc->as_string();
    if (s == nullptr) {
      *out_error = roi_prefix + " 'dominant_channel' must be a string";
      return false;
    }
    const std::string_view raw = TrimAscii(s->get());
    if (EqualsIgnoreCaseAscii(raw, "red")) {
      roi.dominant_channel = "red";
    } else if (EqualsIgnoreCaseAscii(raw, "green")) {
      roi.dominant_channel = "green";
    } else if (EqualsIgnoreCaseAscii(raw, "blue")) {
      roi.dominant_channel = "blue";
    } else if (EqualsIgnoreCaseAscii(raw, "neutral")) {
      roi.dominant_channel = "neutral";
    } else {
      *out_error = roi_prefix + " 'dominant_channel' must be one of red|green|blue|neutral";
      return false;
    }
  }

  if (const auto* uc = r_tbl.get("min_unique_colors_5bit")) {
    std::uint32_t v = 0U;
    if (!ReadTomlUint32(uc, &v)) {
      *out_error = roi_prefix + " 'min_unique_colors_5bit' must be a non-negative integer";
      return false;
    }
    roi.min_unique_colors_5bit = v;
  }

  const auto check_min_le_max = [&](const std::optional<double>& lo,
                                    const std::optional<double>& hi, const char* lo_name,
                                    const char* hi_name) -> bool {
    if (lo.has_value() && hi.has_value() && *lo > *hi) {
      *out_error = roi_prefix + " " + lo_name + " exceeds " + hi_name;
      return false;
    }
    return true;
  };
  if (!check_min_le_max(roi.min_non_black_ratio, roi.max_non_black_ratio, "min_non_black_ratio",
                        "max_non_black_ratio") ||
      !check_min_le_max(roi.min_edge_energy, roi.max_edge_energy, "min_edge_energy",
                        "max_edge_energy") ||
      !check_min_le_max(roi.min_mean_luma, roi.max_mean_luma, "min_mean_luma", "max_mean_luma") ||
      !check_min_le_max(roi.min_r_mean, roi.max_r_mean, "min_r_mean", "max_r_mean") ||
      !check_min_le_max(roi.min_g_mean, roi.max_g_mean, "min_g_mean", "max_g_mean") ||
      !check_min_le_max(roi.min_b_mean, roi.max_b_mean, "min_b_mean", "max_b_mean") ||
      !check_min_le_max(roi.min_saturation, roi.max_saturation, "min_saturation",
                        "max_saturation") ||
      !check_min_le_max(roi.min_centroid_x, roi.max_centroid_x, "min_centroid_x",
                        "max_centroid_x") ||
      !check_min_le_max(roi.min_centroid_y, roi.max_centroid_y, "min_centroid_y",
                        "max_centroid_y")) {
    return false;
  }

  *out_roi = std::move(roi);
  return true;
}

}  // namespace

// ============================================================================
// Playtest Script Parsing & Button / Axis Mapping
// ============================================================================

std::string_view ToString(PlaytestAction action) noexcept {
  switch (action) {
    case PlaytestAction::kPress:
      return "press";
    case PlaytestAction::kHold:
      return "hold";
    case PlaytestAction::kRelease:
      return "release";
    case PlaytestAction::kAnalog:
      return "analog";
    case PlaytestAction::kWait:
      return "wait";
    case PlaytestAction::kCapture:
      return "capture";
    case PlaytestAction::kAssertVisual:
      return "assert_visual";
    case PlaytestAction::kAssertPerf:
      return "assert_perf";
    case PlaytestAction::kSwapDisc:
      return "swap_disc";
    case PlaytestAction::kWaitVisualChange:
      return "wait_visual_change";
  }
  return "unknown";
}

std::optional<PlaytestAction> ParsePlaytestAction(std::string_view name) noexcept {
  if (EqualsIgnoreCaseAscii(name, "press")) {
    return PlaytestAction::kPress;
  }
  if (EqualsIgnoreCaseAscii(name, "hold")) {
    return PlaytestAction::kHold;
  }
  if (EqualsIgnoreCaseAscii(name, "release")) {
    return PlaytestAction::kRelease;
  }
  if (EqualsIgnoreCaseAscii(name, "analog")) {
    return PlaytestAction::kAnalog;
  }
  if (EqualsIgnoreCaseAscii(name, "wait")) {
    return PlaytestAction::kWait;
  }
  if (EqualsIgnoreCaseAscii(name, "capture")) {
    return PlaytestAction::kCapture;
  }
  if (EqualsIgnoreCaseAscii(name, "assert_visual")) {
    return PlaytestAction::kAssertVisual;
  }
  if (EqualsIgnoreCaseAscii(name, "assert_perf")) {
    return PlaytestAction::kAssertPerf;
  }
  if (EqualsIgnoreCaseAscii(name, "swap_disc")) {
    return PlaytestAction::kSwapDisc;
  }
  if (EqualsIgnoreCaseAscii(name, "wait_visual_change")) {
    return PlaytestAction::kWaitVisualChange;
  }
  return std::nullopt;
}

std::optional<std::uint16_t> ParseXboxButtonName(std::string_view name) noexcept {
  if (EqualsIgnoreCaseAscii(name, "A")) {
    return hid::xinput_button_a;
  }
  if (EqualsIgnoreCaseAscii(name, "B")) {
    return hid::xinput_button_b;
  }
  if (EqualsIgnoreCaseAscii(name, "X")) {
    return hid::xinput_button_x;
  }
  if (EqualsIgnoreCaseAscii(name, "Y")) {
    return hid::xinput_button_y;
  }
  if (EqualsIgnoreCaseAscii(name, "START")) {
    return hid::xinput_button_start;
  }
  if (EqualsIgnoreCaseAscii(name, "BACK") || EqualsIgnoreCaseAscii(name, "SELECT")) {
    return hid::xinput_button_back;
  }
  if (EqualsIgnoreCaseAscii(name, "GUIDE") || EqualsIgnoreCaseAscii(name, "HOME")) {
    return hid::xinput_button_guide;
  }
  if (EqualsIgnoreCaseAscii(name, "DPAD_UP") || EqualsIgnoreCaseAscii(name, "UP")) {
    return hid::xinput_button_dpad_up;
  }
  if (EqualsIgnoreCaseAscii(name, "DPAD_DOWN") || EqualsIgnoreCaseAscii(name, "DOWN")) {
    return hid::xinput_button_dpad_down;
  }
  if (EqualsIgnoreCaseAscii(name, "DPAD_LEFT") || EqualsIgnoreCaseAscii(name, "LEFT")) {
    return hid::xinput_button_dpad_left;
  }
  if (EqualsIgnoreCaseAscii(name, "DPAD_RIGHT") || EqualsIgnoreCaseAscii(name, "RIGHT")) {
    return hid::xinput_button_dpad_right;
  }
  if (EqualsIgnoreCaseAscii(name, "LB") || EqualsIgnoreCaseAscii(name, "L_BUMPER") ||
      EqualsIgnoreCaseAscii(name, "LEFT_SHOULDER")) {
    return hid::xinput_button_left_shoulder;
  }
  if (EqualsIgnoreCaseAscii(name, "RB") || EqualsIgnoreCaseAscii(name, "R_BUMPER") ||
      EqualsIgnoreCaseAscii(name, "RIGHT_SHOULDER")) {
    return hid::xinput_button_right_shoulder;
  }
  if (EqualsIgnoreCaseAscii(name, "LS") || EqualsIgnoreCaseAscii(name, "L3") ||
      EqualsIgnoreCaseAscii(name, "LEFT_THUMB")) {
    return hid::xinput_button_left_thumb;
  }
  if (EqualsIgnoreCaseAscii(name, "RS") || EqualsIgnoreCaseAscii(name, "R3") ||
      EqualsIgnoreCaseAscii(name, "RIGHT_THUMB")) {
    return hid::xinput_button_right_thumb;
  }
  return std::nullopt;
}

std::string FormatXboxButtonMask(std::uint16_t mask) {
  static constexpr std::array<std::pair<std::uint16_t, std::string_view>, 15U> k_buttons = {{
      {hid::xinput_button_a, "A"},
      {hid::xinput_button_b, "B"},
      {hid::xinput_button_x, "X"},
      {hid::xinput_button_y, "Y"},
      {hid::xinput_button_start, "START"},
      {hid::xinput_button_back, "BACK"},
      {hid::xinput_button_guide, "GUIDE"},
      {hid::xinput_button_dpad_up, "DPAD_UP"},
      {hid::xinput_button_dpad_down, "DPAD_DOWN"},
      {hid::xinput_button_dpad_left, "DPAD_LEFT"},
      {hid::xinput_button_dpad_right, "DPAD_RIGHT"},
      {hid::xinput_button_left_shoulder, "LB"},
      {hid::xinput_button_right_shoulder, "RB"},
      {hid::xinput_button_left_thumb, "LS"},
      {hid::xinput_button_right_thumb, "RS"},
  }};
  std::string out;
  for (const auto& [bit, name] : k_buttons) {
    if ((mask & bit) != 0U) {
      if (!out.empty()) {
        out.push_back('+');
      }
      out.append(name);
    }
  }
  return out.empty() ? "NONE" : out;
}

std::int16_t NormalizedStickToInt16(double value) noexcept {
  const double clamped = std::clamp(value, -1.0, 1.0);
  if (clamped >= 1.0) {
    return std::numeric_limits<std::int16_t>::max();
  }
  if (clamped <= -1.0) {
    return -32767;
  }
  return static_cast<std::int16_t>(std::lround(clamped * 32767.0));
}

std::uint8_t NormalizedTriggerToUint8(double value) noexcept {
  const double clamped = std::clamp(value, 0.0, 1.0);
  return static_cast<std::uint8_t>(std::lround(clamped * 255.0));
}

PlaytestScriptLoadResult PlaytestScript::LoadFromString(std::string_view toml_text) {
  PlaytestScriptLoadResult result{};
  toml::table root;
  try {
    root = toml::parse(toml_text);
  } catch (const toml::parse_error& err) {
    result.error_message = "TOML parse error: " + std::string(err.description());
    return result;
  }

  auto script = std::make_unique<PlaytestScript>();
  if (const auto* n = root.get("name")) {
    const auto* s = n->as_string();
    if (s == nullptr) {
      result.error_message = "Field 'name' must be a string";
      return result;
    }
    script->name = s->get();
  }
  if (const auto* d = root.get("description")) {
    const auto* s = d->as_string();
    if (s == nullptr) {
      result.error_message = "Field 'description' must be a string";
      return result;
    }
    script->description = s->get();
  }
  if (const auto* m =
          root.get("default_max_ms") ? root.get("default_max_ms") : root.get("max_ms")) {
    if (!ReadTomlUint32(m, &script->default_max_ms) || script->default_max_ms == 0U) {
      result.error_message = "Field 'default_max_ms' / 'max_ms' must be a positive integer";
      return result;
    }
  }
  if (const auto* si = root.get("sample_interval_ms")) {
    if (!ReadTomlUint32(si, &script->sample_interval_ms) || script->sample_interval_ms == 0U) {
      result.error_message = "Field 'sample_interval_ms' must be a positive integer";
      return result;
    }
  }
  if (const auto* wm = root.get("warmup_ms")) {
    if (!ReadTomlUint32(wm, &script->warmup_ms)) {
      result.error_message = "Field 'warmup_ms' must be a non-negative integer";
      return result;
    }
  }

  const auto* steps_node = root.get("steps");
  const auto* steps_arr = (steps_node != nullptr) ? steps_node->as_array() : nullptr;
  if (steps_arr == nullptr || steps_arr->empty()) {
    result.error_message = "Playtest script must define a non-empty [[steps]] array";
    return result;
  }

  script->steps.reserve(steps_arr->size());
  for (std::size_t idx = 0U; idx < steps_arr->size(); ++idx) {
    const auto* tbl = (*steps_arr)[idx].as_table();
    if (tbl == nullptr) {
      result.error_message = "Step #" + std::to_string(idx) + " must be a TOML table";
      return result;
    }

    const auto* act_node = tbl->get("action");
    const auto* act_str = (act_node != nullptr) ? act_node->as_string() : nullptr;
    if (act_str == nullptr) {
      result.error_message = "Step #" + std::to_string(idx) + " missing string 'action'";
      return result;
    }
    const auto parsed_action = ParsePlaytestAction(act_str->get());
    if (!parsed_action.has_value()) {
      result.error_message =
          "Step #" + std::to_string(idx) + " has unknown action '" + act_str->get() + "'";
      return result;
    }

    PlaytestStep step{};
    step.action = *parsed_action;

    if (const auto* lbl = tbl->get("label")) {
      const auto* s = lbl->as_string();
      if (s == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'label' must be a string";
        return result;
      }
      step.label = s->get();
    }

    if (const auto* u = tbl->get("user_index")) {
      if (!ReadTomlUint32(u, &step.user_index) || step.user_index >= hid::max_input_users) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'user_index' must be in range 0..3";
        return result;
      }
    }

    if (const auto* btn = tbl->get("button")) {
      const auto* s = btn->as_string();
      if (s == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'button' must be a string";
        return result;
      }
      const auto mask = ParseXboxButtonName(s->get());
      if (!mask.has_value()) {
        result.error_message =
            "Step #" + std::to_string(idx) + " unknown Xbox 360 button '" + s->get() + "'";
        return result;
      }
      step.button_mask |= *mask;
    }

    if (const auto* btns = tbl->get("buttons")) {
      const auto* arr = btns->as_array();
      if (arr == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'buttons' must be an array";
        return result;
      }
      for (const auto& elem : *arr) {
        const auto* s = elem.as_string();
        if (s == nullptr) {
          result.error_message =
              "Step #" + std::to_string(idx) + " 'buttons' elements must be strings";
          return result;
        }
        const auto mask = ParseXboxButtonName(s->get());
        if (!mask.has_value()) {
          result.error_message =
              "Step #" + std::to_string(idx) + " unknown Xbox 360 button '" + s->get() + "'";
          return result;
        }
        step.button_mask |= *mask;
      }
    }

    if ((step.action == PlaytestAction::kPress || step.action == PlaytestAction::kHold) &&
        step.button_mask == 0U) {
      result.error_message = "Step #" + std::to_string(idx) + " action '" +
                             std::string(ToString(step.action)) +
                             "' requires 'button' or 'buttons'";
      return result;
    }

    const auto parse_stick = [&](const char* key, std::optional<double>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        double v = 0.0;
        if (!ReadTomlDouble(node, &v) || v < -1.0 || v > 1.0) {
          result.error_message = "Step #" + std::to_string(idx) + " '" + std::string(key) +
                                 "' must be a number in [-1.0, 1.0]";
          return false;
        }
        *dst = v;
      }
      return true;
    };
    const auto parse_trigger = [&](const char* key, std::optional<double>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        double v = 0.0;
        if (!ReadTomlDouble(node, &v) || v < 0.0 || v > 1.0) {
          result.error_message = "Step #" + std::to_string(idx) + " '" + std::string(key) +
                                 "' must be a number in [0.0, 1.0]";
          return false;
        }
        *dst = v;
      }
      return true;
    };

    if (!parse_stick("lx", &step.lx) || !parse_stick("ly", &step.ly) ||
        !parse_stick("rx", &step.rx) || !parse_stick("ry", &step.ry) ||
        !parse_trigger("lt", &step.lt) || !parse_trigger("rt", &step.rt)) {
      return result;
    }

    if (const auto* ha = tbl->get("hold_analog") ? tbl->get("hold_analog") : tbl->get("hold")) {
      const auto* b = ha->as_boolean();
      if (b == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'hold' must be a boolean";
        return result;
      }
      step.hold_analog = b->get();
    }

    if (const auto* dm = tbl->get("duration_ms")) {
      if (!ReadTomlUint32(dm, &step.duration_ms)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'duration_ms' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* df = tbl->get("duration_frames")) {
      if (!ReadTomlUint32(df, &step.duration_frames)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'duration_frames' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* ra = tbl->get("release_after_ms")) {
      if (!ReadTomlUint32(ra, &step.release_after_ms)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'release_after_ms' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* rm = tbl->get("ramp_ms")) {
      if (!ReadTomlUint32(rm, &step.ramp_ms)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'ramp_ms' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* ws = tbl->get("wait_swaps")) {
      if (!ReadTomlUint32(ws, &step.wait_swaps)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'wait_swaps' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* mws = tbl->get("max_wait_swaps")) {
      if (!ReadTomlUint32(mws, &step.max_wait_swaps)) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'max_wait_swaps' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* pis = tbl->get("poll_interval_swaps")) {
      if (!ReadTomlUint32(pis, &step.poll_interval_swaps)) {
        result.error_message = "Step #" + std::to_string(idx) +
                               " 'poll_interval_swaps' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* sns = tbl->get("settle_non_black_swaps")) {
      if (!ReadTomlUint32(sns, &step.settle_non_black_swaps)) {
        result.error_message = "Step #" + std::to_string(idx) +
                               " 'settle_non_black_swaps' must be a non-negative integer";
        return result;
      }
    }
    if (const auto* smr = tbl->get("settle_min_non_black_ratio")) {
      double v = 0.0;
      if (!ReadTomlDouble(smr, &v) || !std::isfinite(v) || v < 0.0 || v > 1.0) {
        result.error_message = "Step #" + std::to_string(idx) +
                               " 'settle_min_non_black_ratio' must be a number in [0.0, 1.0]";
        return result;
      }
      step.settle_min_non_black_ratio = v;
    }
    if (const auto* mld = tbl->get("min_luma_delta")) {
      double v = 0.0;
      if (!ReadTomlDouble(mld, &v) || !std::isfinite(v) || v < 0.0 || v > 1.0) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'min_luma_delta' must be a number in [0.0, 1.0]";
        return result;
      }
      step.min_luma_delta = v;
    }
    if (const auto* mhh = tbl->get("min_hash_hamming")) {
      std::uint32_t v = 0U;
      if (!ReadTomlUint32(mhh, &v) || v == 0U || v > 64U) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'min_hash_hamming' must be an integer in 1..64";
        return result;
      }
      step.min_hash_hamming = v;
    }
    if (const auto* fot = tbl->get("fail_on_timeout")) {
      const auto* b = fot->as_boolean();
      if (b == nullptr) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'fail_on_timeout' must be a boolean";
        return result;
      }
      step.fail_on_timeout = b->get();
    }

    if (const auto* dp = tbl->get("disc_path")) {
      const auto* s = dp->as_string();
      if (s == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'disc_path' must be a string";
        return result;
      }
      step.disc_path = std::string(TrimAscii(s->get()));
    }
    if (step.action == PlaytestAction::kSwapDisc && step.disc_path.empty()) {
      result.error_message =
          "Step #" + std::to_string(idx) + " action 'swap_disc' requires non-empty 'disc_path'";
      return result;
    }

    if (const auto* gf = tbl->get("golden_file")) {
      const auto* s = gf->as_string();
      if (s == nullptr) {
        result.error_message = "Step #" + std::to_string(idx) + " 'golden_file' must be a string";
        return result;
      }
      step.golden_file = s->get();
    }

    const auto parse_opt_bool = [&](const char* key, std::optional<bool>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        const auto* b = node->as_boolean();
        if (b == nullptr) {
          result.error_message =
              "Step #" + std::to_string(idx) + " '" + std::string(key) + "' must be a boolean";
          return false;
        }
        *dst = b->get();
      }
      return true;
    };
    const auto parse_opt_nonneg_double = [&](const char* key, std::optional<double>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        double v = 0.0;
        if (!ReadTomlDouble(node, &v) || v < 0.0) {
          result.error_message = "Step #" + std::to_string(idx) + " '" + std::string(key) +
                                 "' must be a non-negative number";
          return false;
        }
        *dst = v;
      }
      return true;
    };
    const auto parse_opt_u64 = [&](const char* key, std::optional<std::uint64_t>* dst) -> bool {
      if (const auto* node = tbl->get(key)) {
        std::uint64_t v = 0U;
        if (!ReadTomlUint64(node, &v)) {
          result.error_message = "Step #" + std::to_string(idx) + " '" + std::string(key) +
                                 "' must be a non-negative integer";
          return false;
        }
        *dst = v;
      }
      return true;
    };

    if (!parse_opt_bool("expect_not_black", &step.expect_not_black) ||
        !parse_opt_bool("expect_changed_from_prev", &step.expect_changed_from_prev) ||
        !parse_opt_bool("detect_geometry_explosion", &step.forbid_geometry_explosion) ||
        !parse_opt_bool("forbid_geometry_explosion", &step.forbid_geometry_explosion) ||
        !parse_opt_bool("forbid_flat_occlusion_band", &step.forbid_flat_occlusion_band) ||
        !parse_opt_nonneg_double("min_non_black_ratio", &step.min_non_black_ratio) ||
        !parse_opt_nonneg_double("max_tile_seam_score", &step.max_tile_seam_score) ||
        !parse_opt_nonneg_double("max_magenta_ratio", &step.max_magenta_ratio) ||
        !parse_opt_nonneg_double("min_golden_ssim", &step.min_golden_ssim) ||
        !parse_opt_nonneg_double("max_geometry_explosion_span_ratio",
                                 &step.max_geometry_explosion_span_ratio) ||
        !parse_opt_nonneg_double("max_flat_occlusion_band_ratio",
                                 &step.max_flat_occlusion_band_ratio) ||
        !parse_opt_nonneg_double("min_fps", &step.min_fps) ||
        !parse_opt_nonneg_double("max_p99_frame_ms", &step.max_p99_frame_ms) ||
        !parse_opt_u64("max_hitches_100ms", &step.max_hitches_100ms) ||
        !parse_opt_u64("max_total_hitches_100ms", &step.max_total_hitches_100ms) ||
        !parse_opt_u64("max_audio_underruns", &step.max_audio_underruns) ||
        !parse_opt_nonneg_double("max_rss_mib", &step.max_rss_mib) ||
        !parse_opt_nonneg_double("max_rss_slope_mib_per_min", &step.max_rss_slope_mib_per_min)) {
      return result;
    }
    if (step.max_rss_slope_mib_per_min.has_value() &&
        !std::isfinite(*step.max_rss_slope_mib_per_min)) {
      result.error_message =
          "Step #" + std::to_string(idx) + " 'max_rss_slope_mib_per_min' must be a finite number";
      return result;
    }
    if (step.max_geometry_explosion_span_ratio.has_value() &&
        (*step.max_geometry_explosion_span_ratio > 1.0 ||
         !std::isfinite(*step.max_geometry_explosion_span_ratio))) {
      result.error_message = "Step #" + std::to_string(idx) +
                             " 'max_geometry_explosion_span_ratio' must be in [0.0, 1.0]";
      return result;
    }
    if (step.max_flat_occlusion_band_ratio.has_value() &&
        (*step.max_flat_occlusion_band_ratio > 1.0 ||
         !std::isfinite(*step.max_flat_occlusion_band_ratio))) {
      result.error_message =
          "Step #" + std::to_string(idx) + " 'max_flat_occlusion_band_ratio' must be in [0.0, 1.0]";
      return result;
    }

    if (const auto* roi_node = tbl->get("roi")) {
      if (step.action != PlaytestAction::kCapture && step.action != PlaytestAction::kAssertVisual) {
        result.error_message = "Step #" + std::to_string(idx) +
                               " '[[steps.roi]]' is only supported on 'capture' and "
                               "'assert_visual' steps";
        return result;
      }
      const auto* roi_arr = roi_node->as_array();
      if (roi_arr == nullptr) {
        result.error_message =
            "Step #" + std::to_string(idx) + " 'roi' must be an array of tables ([[steps.roi]])";
        return result;
      }
      step.rois.reserve(roi_arr->size());
      const std::string step_ctx = "Step #" + std::to_string(idx);
      for (std::size_t r_idx = 0U; r_idx < roi_arr->size(); ++r_idx) {
        const auto* r_tbl = (*roi_arr)[r_idx].as_table();
        if (r_tbl == nullptr) {
          result.error_message =
              step_ctx + " roi #" + std::to_string(r_idx) + " must be a TOML table";
          return result;
        }
        PlaytestRoiAssertion roi{};
        if (!ParseRoiAssertionTable(*r_tbl, r_idx, step_ctx, &roi, &result.error_message)) {
          return result;
        }
        step.rois.push_back(std::move(roi));
      }
    }

    script->steps.push_back(std::move(step));
  }

  result.ok = true;
  result.script = std::move(script);
  return result;
}

PlaytestScriptLoadResult PlaytestScript::LoadFromFile(const std::filesystem::path& path) {
  PlaytestScriptLoadResult result{};
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    result.error_message = "Failed to open playtest script: " + path.string();
    return result;
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  result = LoadFromString(buf.str());
  if (result.ok && result.script) {
    result.script->source_path = path;
  }
  return result;
}

PlaytestScript PlaytestScript::CreateDefaultMenuProbe() {
  PlaytestScript script{};
  script.name = "default_menu_probe";
  script.description =
      "Built-in deterministic boot & menu-navigation probe (boot -> START -> DPAD_DOWN -> A).";
  script.default_max_ms = 6000U;
  script.sample_interval_ms = 4U;

  {
    PlaytestStep s{};
    s.action = PlaytestAction::kWait;
    s.label = "boot_settle";
    s.duration_ms = 800U;
    s.wait_swaps = 2U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kCapture;
    s.label = "title_boot";
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kPress;
    s.label = "press_start";
    s.button_mask = hid::xinput_button_start;
    s.duration_ms = 120U;
    s.release_after_ms = 250U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kCapture;
    s.label = "after_start";
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kPress;
    s.label = "menu_down";
    s.button_mask = hid::xinput_button_dpad_down;
    s.duration_ms = 100U;
    s.release_after_ms = 150U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kPress;
    s.label = "menu_select";
    s.button_mask = hid::xinput_button_a;
    s.duration_ms = 120U;
    s.release_after_ms = 250U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kCapture;
    s.label = "after_select";
    script.steps.push_back(std::move(s));
  }
  return script;
}

PlaytestScript PlaytestScript::CreateSwapCheckpointProbe(
    std::span<const std::uint32_t> cumulative_swap_checkpoints) {
  if (cumulative_swap_checkpoints.empty()) {
    return CreateDefaultMenuProbe();
  }

  std::vector<std::uint32_t> sorted(cumulative_swap_checkpoints.begin(),
                                    cumulative_swap_checkpoints.end());
  std::ranges::sort(sorted);
  const auto uniq = std::ranges::unique(sorted);
  sorted.erase(uniq.begin(), uniq.end());
  std::erase(sorted, 0U);
  if (sorted.empty()) {
    return CreateDefaultMenuProbe();
  }

  PlaytestScript script{};
  script.name = "swap_checkpoint_progression";
  script.description =
      "Dynamic swap-checkpoint menu progression probe with START/A pulses and visual assertions.";
  script.sample_interval_ms = 4U;

  std::uint32_t prev_swap = 0U;
  std::uint64_t total_wait_ms = 2000ULL;
  for (std::size_t i = 0U; i < sorted.size(); ++i) {
    const std::uint32_t target_swap = sorted[i];
    const std::uint32_t delta_swaps = target_swap - prev_swap;
    prev_swap = target_swap;

    const std::uint32_t stage_wait_ms = (i == 0U)
                                            ? std::max<std::uint32_t>(10000U, delta_swaps * 180U)
                                            : std::max<std::uint32_t>(6000U, delta_swaps * 120U);
    total_wait_ms += stage_wait_ms + 500ULL;

    {
      PlaytestStep wait_step{};
      wait_step.action = PlaytestAction::kWait;
      wait_step.label = "wait_to_swap_" + std::to_string(target_swap);
      wait_step.duration_ms = stage_wait_ms;
      wait_step.wait_swaps = delta_swaps;
      script.steps.push_back(std::move(wait_step));
    }
    {
      PlaytestStep cap_step{};
      cap_step.action = PlaytestAction::kCapture;
      cap_step.label = "swap_" + std::to_string(target_swap);
      script.steps.push_back(std::move(cap_step));
    }
    {
      PlaytestStep vis_step{};
      vis_step.action = PlaytestAction::kAssertVisual;
      vis_step.label = "verify_swap_" + std::to_string(target_swap) + "_clean";
      vis_step.max_tile_seam_score = 1.25;
      vis_step.max_magenta_ratio = 0.02;
      script.steps.push_back(std::move(vis_step));
    }
    if (i + 1U < sorted.size()) {
      PlaytestStep press_step{};
      press_step.action = PlaytestAction::kPress;
      const bool use_start = (i % 2U) == 0U;
      press_step.label = (use_start ? "press_start_after_swap_" : "press_a_after_swap_") +
                         std::to_string(target_swap);
      press_step.button_mask = use_start ? hid::xinput_button_start : hid::xinput_button_a;
      press_step.user_index = 0U;
      press_step.duration_ms = 140U;
      press_step.release_after_ms = 300U;
      script.steps.push_back(std::move(press_step));
    }
  }

  {
    PlaytestStep perf_step{};
    perf_step.action = PlaytestAction::kAssertPerf;
    perf_step.label = "verify_checkpoint_perf";
    perf_step.max_audio_underruns = 0U;
    perf_step.max_rss_mib = 4096.0;
    script.steps.push_back(std::move(perf_step));
  }

  script.default_max_ms =
      static_cast<std::uint32_t>(std::min<std::uint64_t>(total_wait_ms, 120000ULL));
  return script;
}

const ReferenceCheckpoint* ReferenceSpec::FindCheckpoint(std::string_view id) const noexcept {
  for (const auto& cp : checkpoints) {
    if (cp.id == id) {
      return &cp;
    }
  }
  return nullptr;
}

ReferenceSpecLoadResult LoadReferenceSpecFromString(std::string_view toml_text) {
  ReferenceSpecLoadResult res{};
  toml::table root;
  try {
    root = toml::parse(toml_text);
  } catch (const toml::parse_error& err) {
    res.error_message = "Reference spec TOML parse error: " + std::string(err.description());
    return res;
  }

  ReferenceSpec spec{};
  if (const auto* title_tbl = root["title"].as_table()) {
    if (const auto* id_node = title_tbl->get("title_id")) {
      if (const auto* s = id_node->as_string()) {
        if (const auto parsed = TitleProfile::ParseTitleId(s->get()); parsed.has_value()) {
          spec.title_id = *parsed;
        } else {
          res.error_message = "Invalid hex [title].title_id: " + s->get();
          return res;
        }
      } else if (std::uint32_t iv = 0U; ReadTomlUint32(id_node, &iv)) {
        spec.title_id = iv;
      }
    }
    if (const auto* alias_node = title_tbl->get("alias_title_ids")) {
      if (const auto* arr = alias_node->as_array()) {
        for (const toml::node& elem : *arr) {
          if (const auto* s = elem.as_string()) {
            if (const auto parsed = TitleProfile::ParseTitleId(s->get()); parsed.has_value()) {
              spec.alias_title_ids.push_back(*parsed);
            } else {
              res.error_message = "Invalid hex [title].alias_title_ids entry: " + s->get();
              return res;
            }
          } else if (std::uint32_t iv = 0U; ReadTomlUint32(&elem, &iv)) {
            spec.alias_title_ids.push_back(iv);
          }
        }
      }
    }
    if (const auto* s = title_tbl->get_as<std::string>("name")) {
      spec.title_name = s->get();
    }
    if (const auto* s = title_tbl->get_as<std::string>("engine")) {
      spec.engine = s->get();
    }
    if (const auto* s = title_tbl->get_as<std::string>("publisher")) {
      spec.publisher = s->get();
    }
    (void)ReadTomlUint32(title_tbl->get("release_year"), &spec.release_year);
  }

  if (const auto* hw_tbl = root["hardware_spec"].as_table()) {
    (void)ReadTomlUint32(hw_tbl->get("native_width"), &spec.native_width);
    (void)ReadTomlUint32(hw_tbl->get("native_height"), &spec.native_height);
    if (const auto* s = hw_tbl->get_as<std::string>("aa_mode")) {
      spec.aa_mode = s->get();
    }
    if (const auto* fps_node =
            hw_tbl->get("target_fps") ? hw_tbl->get("target_fps") : hw_tbl->get("native_fps")) {
      (void)ReadTomlDouble(fps_node, &spec.native_fps);
    }
    if (const auto* s = hw_tbl->get_as<std::string>("vsync_behavior")) {
      spec.vsync_behavior = s->get();
    }
    if (const auto* s = hw_tbl->get_as<std::string>("hdr_edram_notes")) {
      spec.hdr_edram_notes = s->get();
    }
  }

  if (const auto* thr_tbl = root["perceptual_thresholds"].as_table()) {
    (void)ReadTomlDouble(thr_tbl->get("min_structural_ssim"), &spec.min_structural_ssim);
    (void)ReadTomlDouble(thr_tbl->get("max_color_hist_distance"), &spec.max_color_hist_distance);
    (void)ReadTomlDouble(thr_tbl->get("max_tile_seam_score"), &spec.max_tile_seam_score);
    (void)ReadTomlDouble(thr_tbl->get("max_fps_drop_pct"), &spec.max_fps_drop_pct);
    if (const auto* b = thr_tbl->get_as<bool>("allow_dynamic_sky_particles")) {
      spec.allow_dynamic_sky_particles = b->get();
    }
  }

  if (const auto* cps = root["checkpoints"].as_array()) {
    for (std::size_t cp_idx = 0U; cp_idx < cps->size(); ++cp_idx) {
      const auto* tbl = (*cps)[cp_idx].as_table();
      if (tbl == nullptr) {
        continue;
      }
      ReferenceCheckpoint cp{};
      if (const auto* s = tbl->get_as<std::string>("id")) {
        cp.id = s->get();
      }
      if (const auto* s = tbl->get_as<std::string>("expected_menu_inputs")) {
        cp.expected_menu_inputs = s->get();
      }
      if (const auto* s = tbl->get_as<std::string>("local_reference_png")) {
        cp.local_reference_png = s->get();
      }
      if (const auto* s = tbl->get_as<std::string>("visual_expectations")) {
        cp.visual_expectations = s->get();
      }
      if (const auto* s = tbl->get_as<std::string>("known_emulation_glitches_to_watch")) {
        cp.known_emulation_glitches_to_watch = s->get();
      }
      if (const auto* ui_rois_node = tbl->get("ui_rois")) {
        const auto* ui_rois_arr = ui_rois_node->as_array();
        if (ui_rois_arr == nullptr) {
          res.error_message = "Checkpoint '" + (cp.id.empty() ? std::to_string(cp_idx) : cp.id) +
                              "' 'ui_rois' must be an array of tables ([[checkpoints.ui_rois]])";
          return res;
        }
        cp.ui_rois.reserve(ui_rois_arr->size());
        const std::string cp_ctx =
            "Checkpoint '" + (cp.id.empty() ? std::to_string(cp_idx) : cp.id) + "'";
        for (std::size_t r_idx = 0U; r_idx < ui_rois_arr->size(); ++r_idx) {
          const auto* r_tbl = (*ui_rois_arr)[r_idx].as_table();
          if (r_tbl == nullptr) {
            res.error_message =
                cp_ctx + " ui_roi #" + std::to_string(r_idx) + " must be a TOML table";
            return res;
          }
          PlaytestRoiAssertion roi{};
          if (!ParseRoiAssertionTable(*r_tbl, r_idx, cp_ctx, &roi, &res.error_message)) {
            return res;
          }
          cp.ui_rois.push_back(std::move(roi));
        }
      }
      if (!cp.id.empty()) {
        spec.checkpoints.push_back(std::move(cp));
      }
    }
  }

  if (spec.title_name.empty() && spec.title_id == 0U && spec.checkpoints.empty()) {
    res.error_message = "Reference spec missing [title] and [[checkpoints]] metadata";
    return res;
  }

  res.ok = true;
  res.spec = std::move(spec);
  return res;
}

ReferenceSpecLoadResult LoadReferenceSpecFromFile(const std::filesystem::path& path) {
  ReferenceSpecLoadResult res{};
  std::ifstream in(path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    res.error_message = "Failed to open reference spec: " + path.string();
    return res;
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  res = LoadReferenceSpecFromString(buf.str());
  if (res.ok) {
    res.spec.source_path = path;
  }
  return res;
}

std::filesystem::path PlaytestHarness::ResolveDiscSwapPath(
    std::string_view step_disc_path, const std::filesystem::path& title_path,
    const std::filesystem::path& disc2_path) {
  const std::string_view trimmed = TrimAscii(step_disc_path);
  if (trimmed.empty()) {
    return {};
  }
  constexpr std::string_view k_placeholder = "{DISC2}";
  if (EqualsIgnoreCaseAscii(trimmed, k_placeholder)) {
    return disc2_path;
  }
  for (std::size_t pos = 0U; pos + k_placeholder.size() <= trimmed.size(); ++pos) {
    if (EqualsIgnoreCaseAscii(trimmed.substr(pos, k_placeholder.size()), k_placeholder)) {
      if (disc2_path.empty()) {
        return {};
      }
      std::string expanded;
      expanded.reserve(trimmed.size() - k_placeholder.size() + disc2_path.string().size());
      expanded.append(trimmed.substr(0U, pos));
      expanded.append(disc2_path.string());
      expanded.append(trimmed.substr(pos + k_placeholder.size()));
      return {expanded};
    }
  }

  fs::path candidate(trimmed);
  if (candidate.is_absolute()) {
    return candidate;
  }

  const fs::path parent = SiblingBaseDirectory(title_path);
  if (!parent.empty()) {
    fs::path sibling = parent / candidate;
    std::error_code ec;
    if (fs::exists(sibling, ec) || !fs::exists(candidate, ec)) {
      return sibling;
    }
  }
  return candidate;
}

std::filesystem::path PlaytestHarness::ResolveReferenceCheckpointPngPath(
    std::string_view checkpoint_label, std::uint32_t active_title_id,
    const std::optional<ReferenceSpec>& reference_spec, const std::filesystem::path& golden_dir) {
  if (checkpoint_label.empty()) {
    return {};
  }
  const auto try_file = [](const fs::path& cand) -> fs::path {
    if (cand.empty()) {
      return {};
    }
    std::error_code ec;
    if (fs::is_regular_file(cand, ec)) {
      return cand;
    }
    return {};
  };

  const ReferenceCheckpoint* cp =
      reference_spec.has_value()
          ? detail::FindMatchingReferenceCheckpoint(*reference_spec, checkpoint_label)
          : nullptr;
  if (cp != nullptr && !cp->local_reference_png.empty()) {
    const fs::path rel(cp->local_reference_png);
    if (!golden_dir.empty()) {
      if (fs::path hit = try_file(golden_dir / rel); !hit.empty()) {
        return hit;
      }
      if (!rel.filename().empty()) {
        if (fs::path hit = try_file(golden_dir / rel.filename()); !hit.empty()) {
          return hit;
        }
      }
    }
    if (fs::path hit = try_file(rel); !hit.empty()) {
      return hit;
    }
    if (reference_spec.has_value() && !reference_spec->source_path.empty() && !rel.is_absolute()) {
      fs::path probe = reference_spec->source_path.parent_path();
      for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
        if (fs::path hit = try_file(probe / rel); !hit.empty()) {
          return hit;
        }
        const fs::path parent = probe.parent_path();
        if (parent == probe) {
          break;
        }
        probe = parent;
      }
    }
  }

  const std::string png_name = SanitizeFilenameToken(checkpoint_label) + ".png";
  if (cp != nullptr && !golden_dir.empty()) {
    if (fs::path hit = try_file(golden_dir / png_name); !hit.empty()) {
      return hit;
    }
  }

  const std::uint32_t eff_tid = (reference_spec.has_value() && reference_spec->title_id != 0U)
                                    ? reference_spec->title_id
                                    : ResolveCanonicalTitleIdAlias(active_title_id);
  if (eff_tid != 0U) {
    const fs::path canonical_rel = fs::path(".local-baselines") / "playtest" /
                                   TitleProfile::FormatTitleId(eff_tid) / "reference" / png_name;
    if (fs::path hit = try_file(canonical_rel); !hit.empty()) {
      return hit;
    }
    if (reference_spec.has_value() && !reference_spec->source_path.empty()) {
      fs::path probe = reference_spec->source_path.parent_path();
      for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
        if (fs::path hit = try_file(probe / canonical_rel); !hit.empty()) {
          return hit;
        }
        const fs::path parent = probe.parent_path();
        if (parent == probe) {
          break;
        }
        probe = parent;
      }
    }
  }

  return {};
}

namespace {

[[nodiscard]] fs::path FindRepoRelativePath(const fs::path& rel_path, bool expect_dir) {
  std::error_code ec;
  const auto matches = [&](const fs::path& p) -> bool {
    return expect_dir ? fs::is_directory(p, ec) : fs::is_regular_file(p, ec);
  };
  if (matches(rel_path)) {
    return rel_path;
  }

  fs::path probe = fs::current_path(ec);
  for (int depth = 0; depth < 6 && !probe.empty(); ++depth) {
    fs::path cand = probe / rel_path;
    if (matches(cand)) {
      return cand;
    }
    const fs::path parent = probe.parent_path();
    if (parent == probe) {
      break;
    }
    probe = parent;
  }

  std::uint32_t exe_len = 0U;
  (void)_NSGetExecutablePath(nullptr, &exe_len);
  if (exe_len > 0U) {
    std::string exe_buf(exe_len, '\0');
    if (_NSGetExecutablePath(exe_buf.data(), &exe_len) == 0) {
      fs::path exe_probe = fs::path(exe_buf.c_str()).parent_path();
      for (int depth = 0; depth < 6 && !exe_probe.empty(); ++depth) {
        fs::path cand = exe_probe / rel_path;
        if (matches(cand)) {
          return cand;
        }
        const fs::path parent = exe_probe.parent_path();
        if (parent == exe_probe) {
          break;
        }
        exe_probe = parent;
      }
    }
  }
  return {};
}

}  // namespace

std::uint32_t PlaytestHarness::ResolveCanonicalTitleIdAlias(
    std::uint32_t title_id, const std::filesystem::path& compat_matrix_path) {
  if (title_id == 0U) {
    return 0U;
  }

  // Known PIRS/XBLA launcher relaunch pairs (e.g. Resident Evil: Revelations 2 PIRS 5841144C
  // launched from retail disc 43430840).
  if (title_id == 0x5841144CU) {
    return 0x43430840U;
  }

  const fs::path matrix_path =
      !compat_matrix_path.empty()
          ? compat_matrix_path
          : FindRepoRelativePath(fs::path("docs") / "COMPATIBILITY_MATRIX.toml",
                                 /*expect_dir=*/false);
  if (matrix_path.empty()) {
    return title_id;
  }

  std::ifstream in(matrix_path, std::ios::in | std::ios::binary);
  if (!in.is_open()) {
    return title_id;
  }
  std::ostringstream buf;
  buf << in.rdbuf();
  try {
    const toml::table root = toml::parse(buf.str());
    const auto* titles = root["titles"].as_array();
    if (titles == nullptr) {
      return title_id;
    }
    for (const toml::node& entry_node : *titles) {
      const auto* tbl = entry_node.as_table();
      if (tbl == nullptr) {
        continue;
      }
      const auto* aliases = tbl->get_as<toml::array>("alias_title_ids");
      if (aliases == nullptr) {
        continue;
      }
      bool matched = false;
      for (const toml::node& alias_elem : *aliases) {
        if (const auto* s = alias_elem.as_string()) {
          if (const auto parsed = TitleProfile::ParseTitleId(s->get());
              parsed.has_value() && *parsed == title_id) {
            matched = true;
            break;
          }
        }
      }
      if (!matched) {
        continue;
      }
      if (const auto* primary_s = tbl->get_as<std::string>("title_id")) {
        if (const auto primary_tid = TitleProfile::ParseTitleId(primary_s->get());
            primary_tid.has_value() && *primary_tid != 0U) {
          return *primary_tid;
        }
      }
    }
  } catch (const toml::parse_error&) {
    return title_id;
  }

  return title_id;
}

std::filesystem::path PlaytestHarness::ResolveReferenceSpecPathForTitle(
    std::uint32_t title_id, const std::filesystem::path& reference_specs_dir) {
  if (title_id == 0U) {
    return {};
  }
  std::error_code ec;
  fs::path ref_dir = reference_specs_dir;
  if (ref_dir.empty()) {
    ref_dir = FindRepoRelativePath(fs::path("tests") / "playtest" / "reference_specs",
                                   /*expect_dir=*/true);
  }
  if (ref_dir.empty() || !fs::is_directory(ref_dir, ec)) {
    return {};
  }

  const auto try_tid = [&](std::uint32_t tid) -> fs::path {
    if (tid == 0U) {
      return {};
    }
    fs::path cand = ref_dir / (TitleProfile::FormatTitleId(tid) + ".reference.toml");
    if (fs::is_regular_file(cand, ec)) {
      return cand;
    }
    return {};
  };

  if (fs::path direct = try_tid(title_id); !direct.empty()) {
    return direct;
  }

  const std::uint32_t canonical_tid = ResolveCanonicalTitleIdAlias(title_id);
  if (canonical_tid != title_id) {
    if (fs::path aliased = try_tid(canonical_tid); !aliased.empty()) {
      return aliased;
    }
  }

  // Fallback: scan reference manifests in `ref_dir` for an explicit `[title].alias_title_ids`.
  for (const auto& entry : fs::directory_iterator(ref_dir, ec)) {
    if (ec || !entry.is_regular_file(ec)) {
      continue;
    }
    const std::string fname = entry.path().filename().string();
    if (!fname.ends_with(".reference.toml")) {
      continue;
    }
    const ReferenceSpecLoadResult loaded = LoadReferenceSpecFromFile(entry.path());
    if (!loaded.ok) {
      continue;
    }
    for (const std::uint32_t alias_tid : loaded.spec.alias_title_ids) {
      if (alias_tid == title_id) {
        return entry.path();
      }
    }
  }

  return {};
}

std::optional<ReferenceSpec> PlaytestHarness::AutoDiscoverReferenceSpecForTitle(
    std::uint32_t title_id, const std::filesystem::path& reference_specs_dir) {
  const fs::path spec_path = ResolveReferenceSpecPathForTitle(title_id, reference_specs_dir);
  if (spec_path.empty()) {
    return std::nullopt;
  }
  const ReferenceSpecLoadResult loaded = LoadReferenceSpecFromFile(spec_path);
  if (!loaded.ok) {
    return std::nullopt;
  }
  return loaded.spec;
}

}  // namespace xello::runtime
