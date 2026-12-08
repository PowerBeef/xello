// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/runtime/playtest_harness.h"

#include "xello/base/bit_ops.h"
#include "xello/base/cvar.h"
#include "xello/base/endian.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/hid/gamepad_mapping.h"
#include "xello/hid/xinput_state.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xex_headers.h"
#include "xello/runtime/emulator.h"
#include "xello/runtime/title_profile.h"

#include <algorithm>
#include <array>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mach-o/dyld.h>
#include <string>
#include <string_view>
#include <sys/wait.h>
#include <vector>

namespace {

namespace fs = std::filesystem;
using xello::base::AlignUp;
using xello::base::StoreBigEndian;
using xello::base::StoreLittleEndian;
using namespace xello::kernel;
using namespace xello::runtime;

// ============================================================================
// Synthetic RGBA8 Pattern Builders for Visual Quality & Anomaly Matrix Tests
// ============================================================================

[[nodiscard]] RgbaImage MakeSolidImage(std::uint32_t w, std::uint32_t h, std::uint8_t r,
                                       std::uint8_t g, std::uint8_t b, std::uint8_t a = 255U) {
  RgbaImage img{};
  img.width = w;
  img.height = h;
  img.rgba.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U);
  for (std::size_t i = 0U; i < img.pixel_count(); ++i) {
    img.rgba[i * 4U + 0U] = r;
    img.rgba[i * 4U + 1U] = g;
    img.rgba[i * 4U + 2U] = b;
    img.rgba[i * 4U + 3U] = a;
  }
  return img;
}

// Smooth 3D-like procedural landscape with sky gradient, shaded sphere, horizon, and UI bar.
// Zero periodic tile seams, rich color histogram, healthy Sobel edge energy, zero magenta.
[[nodiscard]] RgbaImage MakeCleanSceneImage(std::uint32_t w, std::uint32_t h,
                                            std::uint32_t shift_x = 0U) {
  RgbaImage img{};
  img.width = w;
  img.height = h;
  img.rgba.resize(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4U);

  const double cx = static_cast<double>(w) * 0.5 + static_cast<double>(shift_x);
  const double cy = static_cast<double>(h) * 0.48;
  const double radius = static_cast<double>(std::min(w, h)) * 0.24;

  for (std::uint32_t y = 0U; y < h; ++y) {
    const double v = static_cast<double>(y) / static_cast<double>(h);
    for (std::uint32_t x = 0U; x < w; ++x) {
      const double u = static_cast<double>(x) / static_cast<double>(w);
      double r = 0.0;
      double g = 0.0;
      double b = 0.0;

      if (v < 0.55) {
        // Sky gradient (deep cobalt to warm horizon).
        const double t = v / 0.55;
        r = 20.0 + 150.0 * t;
        g = 60.0 + 135.0 * t;
        b = 145.0 + 75.0 * (1.0 - 0.5 * t);
      } else {
        // Shaded terrain with non-periodic gentle wave variation.
        const double t = (v - 0.55) / 0.45;
        const double wave = 0.5 + 0.5 * std::sin((u * 13.0) + (v * 9.0));
        r = 42.0 + 45.0 * t + 18.0 * wave;
        g = 95.0 + 70.0 * (1.0 - t) + 22.0 * wave;
        b = 38.0 + 30.0 * t;
      }

      // Shaded 3D sphere centered near (cx, cy).
      const double dx = static_cast<double>(x) - cx;
      const double dy = static_cast<double>(y) - cy;
      const double dist2 = dx * dx + dy * dy;
      if (dist2 < radius * radius) {
        const double nx = dx / radius;
        const double ny = dy / radius;
        const double nz = std::sqrt(std::max(0.0, 1.0 - nx * nx - ny * ny));
        const double ndotl = std::max(0.15, -0.45 * nx - 0.55 * ny + 0.70 * nz);
        r = 225.0 * ndotl;
        g = 175.0 * ndotl;
        b = 75.0 * ndotl + 30.0;
      }

      // Crisp HUD health/status bar in normalized top-left coordinates (resolution-independent).
      if (u >= 0.07 && u <= 0.44 && v >= 0.07 && v <= 0.14) {
        r = 235.0;
        g = 215.0;
        b = 55.0;
      }

      const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4U;
      img.rgba[off + 0U] = static_cast<std::uint8_t>(std::clamp(r, 0.0, 255.0));
      img.rgba[off + 1U] = static_cast<std::uint8_t>(std::clamp(g, 0.0, 255.0));
      img.rgba[off + 2U] = static_cast<std::uint8_t>(std::clamp(b, 0.0, 255.0));
      img.rgba[off + 3U] = 255U;
    }
  }
  return img;
}

[[nodiscard]] bool HasIssueCategory(const std::vector<PlaytestIssue>& issues,
                                    IssueCategory category) noexcept {
  for (const auto& iss : issues) {
    if (iss.category == category) {
      return true;
    }
  }
  return false;
}

// ============================================================================
// Minimal Big-Endian PPC64 Encoders & Interactive Synthetic XEX2 Builder
// ============================================================================

[[nodiscard]] constexpr std::uint32_t PpcAddi(std::uint32_t rd, std::uint32_t ra,
                                              std::int16_t simm) noexcept {
  return (14U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcAddis(std::uint32_t rd, std::uint32_t ra,
                                               std::int16_t simm) noexcept {
  return (15U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcOri(std::uint32_t ra, std::uint32_t rs,
                                             std::uint16_t uimm) noexcept {
  return (24U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) | uimm;
}

[[nodiscard]] constexpr std::uint32_t PpcAndiDot(std::uint32_t ra, std::uint32_t rs,
                                                 std::uint16_t uimm) noexcept {
  return (28U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) | uimm;
}

[[nodiscard]] constexpr std::uint32_t PpcAdd(std::uint32_t rd, std::uint32_t ra,
                                             std::uint32_t rb) noexcept {
  return (31U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) | ((rb & 31U) << 11U) |
         (266U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcLwz(std::uint32_t rd, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (32U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcLhz(std::uint32_t rd, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (40U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcLha(std::uint32_t rd, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (42U << 26U) | ((rd & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcStw(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (36U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcStwu(std::uint32_t rs, std::uint32_t ra,
                                              std::int16_t disp) noexcept {
  return (37U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp));
}

[[nodiscard]] constexpr std::uint32_t PpcStd(std::uint32_t rs, std::uint32_t ra,
                                             std::int16_t disp) noexcept {
  return (62U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) |
         (static_cast<std::uint32_t>(static_cast<std::uint16_t>(disp)) & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcStdu(std::uint32_t rs, std::uint32_t ra,
                                              std::int16_t disp) noexcept {
  return PpcStd(rs, ra, disp) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcMflr(std::uint32_t rd) noexcept {
  return (31U << 26U) | ((rd & 31U) << 21U) | (8U << 16U) | (339U << 1U);
}

[[nodiscard]] constexpr std::uint32_t PpcBl(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (18U << 26U) | (delta & 0x03FFFFFCU) | 1U;
}

[[nodiscard]] constexpr std::uint32_t PpcB(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (18U << 26U) | (delta & 0x03FFFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcCmpwi(std::uint32_t ra, std::int16_t simm) noexcept {
  return (11U << 26U) | ((ra & 31U) << 16U) |
         static_cast<std::uint32_t>(static_cast<std::uint16_t>(simm));
}

[[nodiscard]] constexpr std::uint32_t PpcBeq(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (16U << 26U) | (12U << 21U) | (2U << 16U) | (delta & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcBne(std::uint32_t pc, std::uint32_t target) noexcept {
  const std::uint32_t delta = target - pc;
  return (16U << 26U) | (4U << 21U) | (2U << 16U) | (delta & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcBle(std::uint32_t pc, std::uint32_t target) noexcept {
  // Branch if not GT (BO=4, BI=1).
  const std::uint32_t delta = target - pc;
  return (16U << 26U) | (4U << 21U) | (1U << 16U) | (delta & 0xFFFCU);
}

[[nodiscard]] constexpr std::uint32_t PpcRlwinm(std::uint32_t ra, std::uint32_t rs,
                                                std::uint32_t sh, std::uint32_t mb,
                                                std::uint32_t me) noexcept {
  return (21U << 26U) | ((rs & 31U) << 21U) | ((ra & 31U) << 16U) | ((sh & 31U) << 11U) |
         ((mb & 31U) << 6U) | ((me & 31U) << 1U);
}

struct PpcAsm {
  std::uint32_t base_va = 0U;
  std::vector<std::uint32_t> words;

  [[nodiscard]] std::uint32_t Pc() const noexcept {
    return base_va + static_cast<std::uint32_t>(words.size() * 4U);
  }

  void Emit(std::uint32_t w) { words.push_back(w); }

  void LoadU32(std::uint32_t rd, std::uint32_t val) {
    const auto hi = static_cast<std::int16_t>((val >> 16U) & 0xFFFFU);
    const auto lo = static_cast<std::uint16_t>(val & 0xFFFFU);
    Emit(PpcAddis(rd, 0U, hi));
    if (lo != 0U) {
      Emit(PpcOri(rd, rd, lo));
    }
  }

  void Call(std::uint32_t target_va) { Emit(PpcBl(Pc(), target_va)); }
};

struct SynthImport {
  std::string library;
  std::uint16_t ordinal = 0U;
};

constexpr std::uint32_t k_pt_img_base = 0x82000000U;
constexpr std::uint32_t k_pt_img_size = 0x6000U;
constexpr std::uint32_t k_pt_main_rva = 0x1000U;
constexpr std::uint32_t k_pt_main_va = k_pt_img_base + k_pt_main_rva;
constexpr std::uint32_t k_pt_data_va = k_pt_img_base + 0x4000U;
constexpr std::uint32_t k_pt_fb_va = 0xA1000000U;  // Physical 64K mirror @ 16 MiB (permanently RW)
constexpr std::uint32_t k_pt_title_id = 0x584D0009U;
constexpr std::uint32_t k_pt_media_id = 0x99990009U;

constexpr std::uint32_t k_pt_input_state_va = k_pt_data_va + 0x000U;
constexpr std::uint32_t k_pt_delay_va = k_pt_data_va + 0x020U;
constexpr std::uint32_t k_pt_scene_va = k_pt_data_va + 0x030U;

// Builds an interactive synthetic PPC64 XEX2 guest that continuously:
//  1. Polls XamInputGetState(0, 0, &input_state).
//  2. Updates its persistent scene mode when START, DPAD_DOWN, A, B, or analog thumb_lx > 10000
//     are observed (pressing B triggers a deliberate magenta error-shader regression!).
//  3. Renders a distinct multi-color textured 1280x720 RGBA8 frame into k_pt_fb_va.
//  4. Presents via VdSwap(k_pt_fb_va, ...) and sleeps 5 ms via KeDelayExecutionThread.
[[nodiscard]] std::vector<std::byte> BuildInteractivePlaytestGuestXex2() {
  const std::vector<SynthImport> imports = {
      {.library = "xam.xex", .ordinal = 0x0191U},       // 0: XamInputGetState
      {.library = "xboxkrnl.exe", .ordinal = 0x025BU},  // 1: VdSwap
      {.library = "xboxkrnl.exe", .ordinal = 0x005AU},  // 2: KeDelayExecutionThread
  };
  const auto thunk = [](std::size_t idx) -> std::uint32_t {
    return k_pt_img_base + 0x2000U + static_cast<std::uint32_t>(idx * 16U);
  };

  PpcAsm m{.base_va = k_pt_main_va, .words = {}};
  m.Emit(PpcMflr(0U));
  m.Emit(PpcStdu(1U, 1U, -0x80));
  m.Emit(PpcStd(0U, 1U, 0x70));

  // Initialize persistent scene_mode = 0.
  m.LoadU32(25U, k_pt_scene_va);
  m.Emit(PpcAddi(4U, 0U, 0));
  m.Emit(PpcStw(4U, 25U, 0));

  const std::uint32_t loop_pc = m.Pc();

  // 1. XamInputGetState(0, 0, k_pt_input_state_va)
  m.Emit(PpcAddi(3U, 0U, 0));
  m.Emit(PpcAddi(4U, 0U, 0));
  m.LoadU32(5U, k_pt_input_state_va);
  m.Call(thunk(0U));

  // Load current scene_mode -> r26, buttons -> r27, thumb_lx -> r28.
  m.LoadU32(25U, k_pt_scene_va);
  m.Emit(PpcLwz(26U, 25U, 0));
  m.LoadU32(24U, k_pt_input_state_va);
  m.Emit(PpcLhz(27U, 24U, 4));  // gamepad.buttons
  m.Emit(PpcLha(28U, 24U, 8));  // gamepad.thumb_lx

  // Check START (0x0010) -> scene = 1
  m.Emit(PpcAndiDot(10U, 27U, xello::hid::xinput_button_start));
  const std::size_t skip_start = m.words.size();
  m.Emit(0U);
  m.Emit(PpcAddi(26U, 0U, 1));
  m.words[skip_start] = PpcBeq(k_pt_main_va + static_cast<std::uint32_t>(skip_start * 4U), m.Pc());

  // Check DPAD_DOWN (0x0002) -> scene = 2
  m.Emit(PpcAndiDot(10U, 27U, xello::hid::xinput_button_dpad_down));
  const std::size_t skip_down = m.words.size();
  m.Emit(0U);
  m.Emit(PpcAddi(26U, 0U, 2));
  m.words[skip_down] = PpcBeq(k_pt_main_va + static_cast<std::uint32_t>(skip_down * 4U), m.Pc());

  // Check A (0x1000) -> scene = 3
  m.Emit(PpcAndiDot(10U, 27U, xello::hid::xinput_button_a));
  const std::size_t skip_a = m.words.size();
  m.Emit(0U);
  m.Emit(PpcAddi(26U, 0U, 3));
  m.words[skip_a] = PpcBeq(k_pt_main_va + static_cast<std::uint32_t>(skip_a * 4U), m.Pc());

  // Check thumb_lx > 10000 -> scene = 4
  m.Emit(PpcCmpwi(28U, 10000));
  const std::size_t skip_lx = m.words.size();
  m.Emit(0U);
  m.Emit(PpcAddi(26U, 0U, 4));
  m.words[skip_lx] = PpcBle(k_pt_main_va + static_cast<std::uint32_t>(skip_lx * 4U), m.Pc());

  // Check B (0x2000) -> scene = 9 (deliberate magenta error-shader regression!)
  m.Emit(PpcAndiDot(10U, 27U, xello::hid::xinput_button_b));
  const std::size_t skip_b = m.words.size();
  m.Emit(0U);
  m.Emit(PpcAddi(26U, 0U, 9));
  m.words[skip_b] = PpcBeq(k_pt_main_va + static_cast<std::uint32_t>(skip_b * 4U), m.Pc());

  m.Emit(PpcStw(26U, 25U, 0));

  // 2. Render 1280x720 RGBA8 frame into k_pt_fb_va (921,600 pixels).
  //    Pick per-scene palette base (r14) and per-pixel smooth step (r15) so each scene is
  //    vividly distinct, non-black, textured (zero tile seams, rich histogram, non-zero edges),
  //    except scene 9 which renders hot-pink magenta (0xFF00FFFF) to simulate a shader bug!
  m.LoadU32(14U, 0x2060B8FFU);  // scene 0: deep sky blue base
  m.LoadU32(15U, 0x00010100U);  // smooth G/B gradient

  m.Emit(PpcCmpwi(26U, 1));
  const std::size_t not_s1 = m.words.size();
  m.Emit(0U);
  m.LoadU32(14U, 0x18B070FFU);  // scene 1 (START): emerald main menu
  m.LoadU32(15U, 0x01000100U);
  m.words[not_s1] = PpcBne(k_pt_main_va + static_cast<std::uint32_t>(not_s1 * 4U), m.Pc());

  m.Emit(PpcCmpwi(26U, 2));
  const std::size_t not_s2 = m.words.size();
  m.Emit(0U);
  m.LoadU32(14U, 0xD08020FFU);  // scene 2 (DPAD_DOWN): amber menu cursor
  m.LoadU32(15U, 0x00010100U);
  m.words[not_s2] = PpcBne(k_pt_main_va + static_cast<std::uint32_t>(not_s2 * 4U), m.Pc());

  m.Emit(PpcCmpwi(26U, 3));
  const std::size_t not_s3 = m.words.size();
  m.Emit(0U);
  m.LoadU32(14U, 0x30C848FFU);  // scene 3 (A): vibrant gameplay field
  m.LoadU32(15U, 0x01010000U);
  m.words[not_s3] = PpcBne(k_pt_main_va + static_cast<std::uint32_t>(not_s3 * 4U), m.Pc());

  m.Emit(PpcCmpwi(26U, 4));
  const std::size_t not_s4 = m.words.size();
  m.Emit(0U);
  m.LoadU32(14U, 0x40A8E8FFU);  // scene 4 (analog lx): panned sky/ocean view
  m.LoadU32(15U, 0x01000000U);
  m.words[not_s4] = PpcBne(k_pt_main_va + static_cast<std::uint32_t>(not_s4 * 4U), m.Pc());

  m.Emit(PpcCmpwi(26U, 9));
  const std::size_t not_s9 = m.words.size();
  m.Emit(0U);
  m.LoadU32(14U, 0xFF00FFFFU);  // scene 9 (B): hot-pink magenta error shader
  m.Emit(PpcAddi(15U, 0U, 0));
  m.words[not_s9] = PpcBne(k_pt_main_va + static_cast<std::uint32_t>(not_s9 * 4U), m.Pc());

  // Outer loop over 720 rows (r18 = 0..719), inner loop over 1280 cols (r19 = 0..1279).
  // Advance pixel pointer r17 with stwu for speed; vary color smoothly per row/col so
  // gradient is continuous (zero periodic 80x16 / 32x32 seams).
  m.LoadU32(17U, k_pt_fb_va - 4U);
  m.Emit(PpcAddi(18U, 0U, 0));
  const std::uint32_t row_loop_pc = m.Pc();

  // row_color (r20) = base (r14) + ((y >> 2) << 16) when r15 != 0 (smooth vertical green ramp).
  m.Emit(PpcAddi(20U, 14U, 0));
  m.Emit(PpcCmpwi(15U, 0));
  const std::size_t skip_grad = m.words.size();
  m.Emit(0U);
  m.Emit(PpcRlwinm(21U, 18U, 14U, 10U, 15U));  // ((y >> 2) & 0x3F) << 16
  m.Emit(PpcAdd(20U, 20U, 21U));
  m.words[skip_grad] = PpcBeq(k_pt_main_va + static_cast<std::uint32_t>(skip_grad * 4U), m.Pc());

  // Inner loop: 1280 pixels per row; bump pixel color gently every 16 pixels (only if r15 != 0)
  // via non-periodic 19-pixel step (r22 countdown) to create smooth visible texture/edges
  // without aligning on 16/32/80 tile boundaries!
  m.Emit(PpcAddi(19U, 0U, 1280));
  m.Emit(PpcAddi(22U, 0U, 19));
  const std::uint32_t col_loop_pc = m.Pc();
  m.Emit(PpcStwu(20U, 17U, 4));
  m.Emit(PpcAddi(22U, 22U, -1));
  m.Emit(PpcCmpwi(22U, 0));
  const std::size_t skip_step = m.words.size();
  m.Emit(0U);
  m.Emit(PpcAddi(22U, 0U, 19));
  m.Emit(PpcAdd(20U, 20U, 15U));
  m.words[skip_step] = PpcBne(k_pt_main_va + static_cast<std::uint32_t>(skip_step * 4U), m.Pc());
  m.Emit(PpcAddi(19U, 19U, -1));
  m.Emit(PpcCmpwi(19U, 0));
  m.Emit(PpcBne(m.Pc(), col_loop_pc));

  m.Emit(PpcAddi(18U, 18U, 1));
  m.Emit(PpcCmpwi(18U, 720));
  m.Emit(PpcBne(m.Pc(), row_loop_pc));

  // 3. VdSwap(k_pt_fb_va, 0, 0, 0, 0, 0)
  m.LoadU32(3U, k_pt_fb_va);
  m.Emit(PpcAddi(4U, 0U, 0));
  m.Emit(PpcAddi(5U, 0U, 0));
  m.Emit(PpcAddi(6U, 0U, 0));
  m.Emit(PpcAddi(7U, 0U, 0));
  m.Emit(PpcAddi(8U, 0U, 0));
  m.Call(thunk(1U));

  // 4. KeDelayExecutionThread(0, 0, k_pt_delay_va) (5 ms)
  m.Emit(PpcAddi(3U, 0U, 0));
  m.Emit(PpcAddi(4U, 0U, 0));
  m.LoadU32(5U, k_pt_delay_va);
  m.Call(thunk(2U));

  // Loop until host requests title termination.
  m.Emit(PpcB(m.Pc(), loop_pc));

  // Build PE32 + XEX2 wrapper.
  std::vector<std::byte> pe(k_pt_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());

  for (std::size_t i = 0U; i < m.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_pt_main_rva + (i * 4U), m.words[i]);
  }
  // 5 ms relative NT interval = -50,000 * 100 ns.
  StoreBigEndian<std::int64_t>(pe_u8 + (k_pt_delay_va - k_pt_img_base), -50000LL);

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);

  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_pt_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_pt_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_pt_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, 8U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    const std::size_t copy_len = std::min<std::size_t>(name.size(), 8U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()), copy_len, s);
    StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);

  StoreBigEndian<std::uint32_t>(pe_u8 + 0x5000U, k_pt_main_va);
  const std::uint32_t pdata_packed =
      1U | ((static_cast<std::uint32_t>(m.words.size()) & 0x3FFFFFU) << 8U) | (1U << 30U);
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x5004U, pdata_packed);

  std::vector<std::string> unique_libs;
  const auto get_lib_idx = [&](const std::string& lib) -> std::uint16_t {
    for (std::size_t i = 0U; i < unique_libs.size(); ++i) {
      if (unique_libs[i] == lib) {
        return static_cast<std::uint16_t>(i);
      }
    }
    unique_libs.push_back(lib);
    return static_cast<std::uint16_t>(unique_libs.size() - 1U);
  };

  std::vector<std::vector<std::uint32_t>> records_by_lib;
  std::uint32_t next_iat_rva = 0x3000U;
  std::uint32_t next_thunk_rva = 0x2000U;
  for (const SynthImport& imp : imports) {
    const std::uint16_t lib_idx = get_lib_idx(imp.library);
    if (records_by_lib.size() <= lib_idx) {
      records_by_lib.resize(static_cast<std::size_t>(lib_idx) + 1U);
    }
    const std::uint32_t iat_va = k_pt_img_base + next_iat_rva;
    const std::uint32_t thunk_va = k_pt_img_base + next_thunk_rva;
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_iat_rva,
        (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_thunk_rva,
        (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    records_by_lib[lib_idx].push_back(iat_va);
    records_by_lib[lib_idx].push_back(thunk_va);
    next_iat_rva += 4U;
    next_thunk_rva += 16U;
  }

  std::vector<std::byte> hdr;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = hdr.size();
    hdr.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    hdr.resize(AlignUp<std::size_t>(hdr.size(), align), std::byte{0});
  };

  constexpr std::uint32_t k_opt_count = 7U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };

  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + fmt_off + 0U, 8U);
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 4U,
                                static_cast<std::uint16_t>(Xex2EncryptionType::kNotEncrypted));
  StoreBigEndian<std::uint16_t>(hdr.data() + fmt_off + 6U,
                                static_cast<std::uint16_t>(Xex2CompressionType::kNone));
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);

  add_opt(Xex2OptHeaderKey::kEntryPoint, k_pt_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_pt_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x20000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawExecutionInfo));
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x00U, k_pt_media_id);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x04U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x08U, ver_raw);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x0CU, k_pt_title_id);
  StoreBigEndian<std::uint32_t>(hdr.data() + exec_off + 0x14U, k_pt_title_id);
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(hdr.size());
  constexpr std::string_view pe_name = "xello_playtest_e2e.exe";
  const auto pe_name_sz =
      AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(hdr.data() + pe_name_off, pe_name_sz);
  std::memcpy(hdr.data() + pe_name_off + 4U, pe_name.data(), pe_name.size());
  add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(hdr.size());
  std::vector<std::byte> str_tbl;
  for (const std::string& lib : unique_libs) {
    const std::size_t off = str_tbl.size();
    const auto padded = AlignUp<std::size_t>(lib.size() + 1U, 4U);
    str_tbl.resize(off + padded, std::byte{0});
    std::memcpy(str_tbl.data() + off, lib.c_str(), lib.size() + 1U);
  }
  std::vector<std::byte> lib_entries;
  for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
    const auto& recs = records_by_lib[li];
    const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
    const std::size_t off = lib_entries.size();
    lib_entries.resize(off + entry_sz, std::byte{0});
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U, static_cast<std::uint32_t>(li));
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, ver_raw);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, ver_raw);
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x24U, static_cast<std::uint16_t>(li));
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x26U,
                                  static_cast<std::uint16_t>(recs.size()));
    for (std::size_t r = 0U; r < recs.size(); ++r) {
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x28U + (r * 4U), recs[r]);
    }
  }
  const auto imp_total = static_cast<std::uint32_t>(12U + str_tbl.size() + lib_entries.size());
  (void)append_zeros(imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 0U, imp_total);
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 4U,
                                static_cast<std::uint32_t>(str_tbl.size()));
  StoreBigEndian<std::uint32_t>(hdr.data() + imp_off + 8U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  std::memcpy(hdr.data() + imp_off + 12U, str_tbl.data(), str_tbl.size());
  std::memcpy(hdr.data() + imp_off + 12U + str_tbl.size(), lib_entries.data(), lib_entries.size());
  add_opt(Xex2OptHeaderKey::kImportLibraries, imp_off);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(hdr.size());
  (void)append_zeros(sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x004U, k_pt_img_size);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x10CU,
                                static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x110U, k_pt_img_base);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x128U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  StoreBigEndian<std::uint32_t>(hdr.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(hdr.size());
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(
      hdr.data() + 0x04U,
      static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kUserMode));
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x10U, sec_off);
  StoreBigEndian<std::uint32_t>(hdr.data() + 0x14U, k_opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 0U, opts[i].key);
    StoreBigEndian<std::uint32_t>(hdr.data() + off + 4U, opts[i].value);
  }
  hdr.insert(hdr.end(), pe.begin(), pe.end());
  return hdr;
}

}  // namespace

// ============================================================================
// 1. Declarative Playtest Script TOML Parsing & Validation Tests
// ============================================================================

TEST_CASE("PlaytestScript parses all actions, buttons, sticks, triggers, and assertions",
          "[runtime][playtest][toml]") {
  constexpr std::string_view k_script = R"(
name = "full_feature_parse_test"
description = "Exercises every PlaytestStep action and Xbox 360 control."
default_max_ms = 9000
sample_interval_ms = 5

[[steps]]
action = "wait"
label = "boot_wait"
duration_ms = 500
wait_swaps = 3

[[steps]]
action = "press"
label = "combo_press"
buttons = ["A", "B", "X", "Y", "START", "BACK", "GUIDE"]
user_index = 1
duration_ms = 120
release_after_ms = 80

[[steps]]
action = "hold"
label = "dpad_and_bumpers"
buttons = ["DPAD_UP", "DPAD_DOWN", "DPAD_LEFT", "DPAD_RIGHT", "LB", "RB", "LS", "RS"]
duration_frames = 2

[[steps]]
action = "release"
label = "release_all"
user_index = 0

[[steps]]
action = "analog"
label = "drive_and_aim"
lx = -1.0
ly = 0.5
rx = 1.0
ry = -0.25
lt = 0.5
rt = 1.0
ramp_ms = 60
duration_ms = 200
hold = true

[[steps]]
action = "capture"
label = "gameplay_shot"
golden_file = "expected_gameplay.png"

[[steps]]
action = "assert_visual"
label = "visual_checks"
expect_not_black = true
expect_changed_from_prev = true
min_non_black_ratio = 0.05
max_tile_seam_score = 1.1
max_magenta_ratio = 0.01
min_golden_ssim = 0.96
golden_file = "expected_gameplay.png"

[[steps]]
action = "assert_perf"
label = "perf_checks"
min_fps = 30.0
max_p99_frame_ms = 33.3
max_hitches_100ms = 0
max_audio_underruns = 0
max_rss_mib = 2048.0
)";

  const auto loaded = PlaytestScript::LoadFromString(k_script);
  REQUIRE(loaded.ok);
  REQUIRE(loaded.script != nullptr);
  const PlaytestScript& s = *loaded.script;

  CHECK(s.name == "full_feature_parse_test");
  CHECK(s.default_max_ms == 9000U);
  CHECK(s.sample_interval_ms == 5U);
  REQUIRE(s.steps.size() == 8U);

  CHECK(s.steps[0].action == PlaytestAction::kWait);
  CHECK(s.steps[0].wait_swaps == 3U);

  CHECK(s.steps[1].action == PlaytestAction::kPress);
  CHECK(s.steps[1].user_index == 1U);
  const auto expected_combo =
      static_cast<std::uint16_t>(static_cast<std::uint32_t>(xello::hid::xinput_button_a) |
                                 static_cast<std::uint32_t>(xello::hid::xinput_button_b) |
                                 static_cast<std::uint32_t>(xello::hid::xinput_button_x) |
                                 static_cast<std::uint32_t>(xello::hid::xinput_button_y) |
                                 static_cast<std::uint32_t>(xello::hid::xinput_button_start) |
                                 static_cast<std::uint32_t>(xello::hid::xinput_button_back) |
                                 static_cast<std::uint32_t>(xello::hid::xinput_button_guide));
  CHECK(s.steps[1].button_mask == expected_combo);
  CHECK(s.steps[1].duration_ms == 120U);
  CHECK(s.steps[1].release_after_ms == 80U);

  CHECK(s.steps[2].action == PlaytestAction::kHold);
  const auto expected_dpad_bumpers = static_cast<std::uint16_t>(
      static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_up) |
      static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_down) |
      static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_left) |
      static_cast<std::uint32_t>(xello::hid::xinput_button_dpad_right) |
      static_cast<std::uint32_t>(xello::hid::xinput_button_left_shoulder) |
      static_cast<std::uint32_t>(xello::hid::xinput_button_right_shoulder) |
      static_cast<std::uint32_t>(xello::hid::xinput_button_left_thumb) |
      static_cast<std::uint32_t>(xello::hid::xinput_button_right_thumb));
  CHECK(s.steps[2].button_mask == expected_dpad_bumpers);
  CHECK(s.steps[2].duration_frames == 2U);

  CHECK(s.steps[3].action == PlaytestAction::kRelease);
  CHECK(s.steps[3].button_mask == 0U);

  CHECK(s.steps[4].action == PlaytestAction::kAnalog);
  CHECK(NormalizedStickToInt16(s.steps[4].lx.value_or(0.0F)) == -32767);
  CHECK(NormalizedStickToInt16(s.steps[4].rx.value_or(0.0F)) == 32767);
  CHECK(NormalizedTriggerToUint8(s.steps[4].lt.value_or(0.0F)) == 128U);
  CHECK(NormalizedTriggerToUint8(s.steps[4].rt.value_or(0.0F)) == 255U);
  CHECK(s.steps[4].ramp_ms == 60U);
  CHECK(s.steps[4].hold_analog);

  CHECK(s.steps[5].action == PlaytestAction::kCapture);
  CHECK(s.steps[5].golden_file == "expected_gameplay.png");

  CHECK(s.steps[6].action == PlaytestAction::kAssertVisual);
  CHECK(s.steps[6].expect_not_black == true);
  CHECK(s.steps[6].expect_changed_from_prev == true);
  CHECK(s.steps[6].min_golden_ssim == Catch::Approx(0.96));

  CHECK(s.steps[7].action == PlaytestAction::kAssertPerf);
  CHECK(s.steps[7].min_fps == Catch::Approx(30.0));
  CHECK(s.steps[7].max_p99_frame_ms == Catch::Approx(33.3));
  CHECK(s.steps[7].max_hitches_100ms == 0U);
  CHECK(s.steps[7].max_audio_underruns == 0U);
  CHECK(s.steps[7].max_rss_mib == Catch::Approx(2048.0));

  const PlaytestScript default_probe = PlaytestScript::CreateDefaultMenuProbe();
  CHECK(default_probe.steps.size() >= 5U);
}

TEST_CASE("PlaytestScript rejects malformed scripts and loads built-in templates cleanly",
          "[runtime][playtest][toml]") {
  CHECK_FALSE(PlaytestScript::LoadFromString("not valid toml [[[").ok);
  CHECK_FALSE(PlaytestScript::LoadFromString("name = 'empty'").ok);
  CHECK_FALSE(PlaytestScript::LoadFromString("[[steps]]\naction = 'teleport'\n").ok);
  CHECK_FALSE(PlaytestScript::LoadFromString("[[steps]]\naction = 'press'\n").ok);
  CHECK_FALSE(
      PlaytestScript::LoadFromString("[[steps]]\naction = 'press'\nbutton = 'TURBO_Z'\n").ok);
  CHECK_FALSE(
      PlaytestScript::LoadFromString("[[steps]]\naction = 'press'\nbutton = 'A'\nuser_index = 4\n")
          .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString("[[steps]]\naction = 'analog'\nlx = 1.5\n").ok);
  CHECK_FALSE(PlaytestScript::LoadFromString("[[steps]]\naction = 'analog'\nrt = -0.1\n").ok);
  CHECK_FALSE(PlaytestScript::LoadFromFile("/nonexistent/does_not_exist.playtest.toml").ok);

  // Validate shipped generic template scripts in tests/playtest/templates/.
  const fs::path template_dir =
      fs::path(__FILE__).parent_path().parent_path().parent_path() / "playtest" / "templates";
  const auto t1 =
      PlaytestScript::LoadFromFile(template_dir / "title_boot_and_press_start.playtest.toml");
  REQUIRE(t1.ok);
  CHECK(t1.script->steps.size() >= 8U);

  const auto t2 = PlaytestScript::LoadFromFile(template_dir / "gameplay_input_sweep.playtest.toml");
  REQUIRE(t2.ok);
  CHECK(t2.script->steps.size() >= 8U);

  const auto t3 =
      PlaytestScript::LoadFromFile(template_dir / "deep_boot_progression.playtest.toml");
  REQUIRE(t3.ok);
  CHECK(t3.script->steps.size() >= 10U);

  const auto t4 =
      PlaytestScript::LoadFromFile(template_dir / "extended_bink_and_menu.playtest.toml");
  REQUIRE(t4.ok);
  CHECK(t4.script->steps.size() >= 14U);

  const auto t5 = PlaytestScript::LoadFromFile(template_dir / "menu_to_gameplay.playtest.toml");
  REQUIRE(t5.ok);
  CHECK(t5.script->steps.size() >= 25U);

  const auto t6 =
      PlaytestScript::LoadFromFile(template_dir / "soak_streaming_stability.playtest.toml");
  REQUIRE(t6.ok);
  CHECK(t6.script->steps.size() >= 20U);

  const auto t7 =
      PlaytestScript::LoadFromFile(template_dir / "multi_disc_swap_probe.playtest.toml");
  REQUIRE(t7.ok);
  CHECK(t7.script->steps.size() >= 8U);

  const auto t8 = PlaytestScript::LoadFromFile(template_dir / "deep_gameplay_push.playtest.toml");
  REQUIRE(t8.ok);
  CHECK(t8.script->steps.size() >= 30U);
}

// ============================================================================
// 2. Clean-Room PNG Encode + Decode Round-Trip Verification
// ============================================================================

TEST_CASE("Clean-room PNG codec round-trips multi-block RGBA8 images bit-identically",
          "[runtime][playtest][png]") {
  // 160x128x4 = 81,920 bytes > 65,535 bytes -> exercises multi-block stored DEFLATE!
  const RgbaImage original = MakeCleanSceneImage(160U, 128U);
  std::vector<std::uint8_t> png_bytes;
  std::string err;
  REQUIRE(EncodePngRgba8(original, &png_bytes, &err));
  REQUIRE(err.empty());

  // Verify PNG signature, IHDR, IDAT, and IEND markers.
  REQUIRE(png_bytes.size() > 64U);
  CHECK(png_bytes[0] == 0x89U);
  CHECK(png_bytes[1] == 'P');
  CHECK(png_bytes[2] == 'N');
  CHECK(png_bytes[3] == 'G');
  CHECK(std::string_view(reinterpret_cast<const char*>(png_bytes.data() + 12U), 4U) == "IHDR");

  const PngDecodeResult decoded = DecodePngRgba8(png_bytes);
  REQUIRE(decoded.ok);
  CHECK(decoded.image.width == original.width);
  CHECK(decoded.image.height == original.height);
  CHECK(decoded.image.rgba == original.rgba);

  // File I/O round-trip.
  const fs::path tmp_png = fs::temp_directory_path() / "xello_playtest_roundtrip_test.png";
  REQUIRE(WritePngFile(tmp_png, original, &err));
  const PngDecodeResult from_file = ReadPngFile(tmp_png);
  REQUIRE(from_file.ok);
  CHECK(from_file.image.rgba == original.rgba);
  std::error_code ec;
  fs::remove(tmp_png, ec);

  // Corrupt CRC detection.
  std::vector<std::uint8_t> bad_crc = png_bytes;
  bad_crc[20] ^= 0xFFU;
  CHECK_FALSE(DecodePngRgba8(bad_crc).ok);

  // Corrupt signature detection.
  std::vector<std::uint8_t> bad_sig = png_bytes;
  bad_sig[0] = 0x00U;
  CHECK_FALSE(DecodePngRgba8(bad_sig).ok);
}

// ============================================================================
// 3. Visual Quality & Glitch Detection Matrix
// ============================================================================

TEST_CASE("FrameQualityAnalyzer detects black, flat, frozen, flicker, tile seams, magenta & SSIM",
          "[runtime][playtest][visual]") {
  const VisualAnalyzerThresholds thr{};

  // 3A. Clean 3D-like scene passes with 0 anomalies.
  const RgbaImage clean = MakeCleanSceneImage(160U, 96U, 0U);
  const FrameVisualMetrics clean_m = FrameQualityAnalyzer::Analyze(clean);
  CHECK(clean_m.non_black_ratio > 0.95);
  CHECK(clean_m.edge_energy > 0.005);
  CHECK(clean_m.unique_quantized_colors > 20U);
  CHECK(clean_m.magenta_missing_shader_ratio == Catch::Approx(0.0));
  CHECK(clean_m.tile_seam_score < thr.max_tile_seam_score);
  const auto clean_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(clean_m, 0U, 1U, "clean.png", "", thr);
  CHECK(clean_issues.empty());

  // 3B. Black screen detection.
  const RgbaImage black = MakeSolidImage(160U, 96U, 0U, 0U, 0U);
  const FrameVisualMetrics black_m = FrameQualityAnalyzer::Analyze(black);
  CHECK(black_m.non_black_ratio == Catch::Approx(0.0));
  const auto black_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(black_m, 1U, 2U, "black.png", "", thr);
  CHECK(HasIssueCategory(black_issues, IssueCategory::kBlackScreen));

  // 3C. Solid flat non-black fill detection.
  const RgbaImage solid = MakeSolidImage(160U, 96U, 30U, 90U, 180U);
  const FrameVisualMetrics solid_m = FrameQualityAnalyzer::Analyze(solid);
  CHECK(solid_m.dominant_color_ratio == Catch::Approx(1.0));
  CHECK(solid_m.edge_energy == Catch::Approx(0.0));
  const auto solid_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(solid_m, 2U, 3U, "solid.png", "", thr);
  CHECK(HasIssueCategory(solid_issues, IssueCategory::kFlatSolidFrame));

  // 3D. Frozen consecutive identical frames.
  const FrameVisualMetrics frozen_m = FrameQualityAnalyzer::Analyze(clean, &clean, &clean_m);
  CHECK(frozen_m.has_prev_comparison);
  CHECK(frozen_m.frame_diff_mad == Catch::Approx(0.0));
  CHECK(frozen_m.consecutive_ssim == Catch::Approx(1.0));
  const auto frozen_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(frozen_m, 3U, 4U, "frozen.png", "", thr);
  CHECK(HasIssueCategory(frozen_issues, IssueCategory::kFrozenFrame));

  // 3E. Abrupt luminance flicker spike (dark scene -> blinding bright flash).
  const RgbaImage dark_scene = MakeSolidImage(160U, 96U, 16U, 18U, 22U);
  const RgbaImage flash_scene = MakeSolidImage(160U, 96U, 250U, 250U, 248U);
  const FrameVisualMetrics dark_m = FrameQualityAnalyzer::Analyze(dark_scene);
  const FrameVisualMetrics flash_m =
      FrameQualityAnalyzer::Analyze(flash_scene, &dark_scene, &dark_m);
  CHECK(flash_m.luma_delta_from_prev > 0.70);
  const auto flicker_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(flash_m, 4U, 5U, "flicker.png", "", thr);
  CHECK(HasIssueCategory(flicker_issues, IssueCategory::kFlickerSpike));

  // 3F. Synthetic Xenos 80x16 eDRAM tile-boundary seam corruption.
  RgbaImage tiled_bug = MakeSolidImage(240U, 96U, 90U, 110U, 130U);
  for (std::uint32_t y = 0U; y < tiled_bug.height; ++y) {
    for (std::uint32_t x = 0U; x < tiled_bug.width; ++x) {
      const bool alt = (((x / 80U) + (y / 16U)) % 2U) == 1U;
      const std::size_t off = (static_cast<std::size_t>(y) * tiled_bug.width + x) * 4U;
      tiled_bug.rgba[off + 0U] = alt ? 220U : 40U;
      tiled_bug.rgba[off + 1U] = alt ? 210U : 50U;
      tiled_bug.rgba[off + 2U] = alt ? 190U : 60U;
    }
  }
  const FrameVisualMetrics tile_m = FrameQualityAnalyzer::Analyze(tiled_bug);
  CHECK(tile_m.tile_seam_score > thr.max_tile_seam_score);
  const auto tile_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(tile_m, 5U, 6U, "tile.png", "", thr);
  CHECK(HasIssueCategory(tile_issues, IssueCategory::kTileSeamCorruption));

  // 3G. Magenta missing-shader error fill.
  RgbaImage magenta = clean;
  for (std::uint32_t y = 0U; y < 48U; ++y) {
    for (std::uint32_t x = 0U; x < 80U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * magenta.width + x) * 4U;
      magenta.rgba[off + 0U] = 255U;
      magenta.rgba[off + 1U] = 0U;
      magenta.rgba[off + 2U] = 255U;
    }
  }
  const FrameVisualMetrics mag_m = FrameQualityAnalyzer::Analyze(magenta);
  CHECK(mag_m.magenta_missing_shader_ratio > 0.20);
  const auto mag_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(mag_m, 6U, 7U, "magenta.png", "", thr);
  CHECK(HasIssueCategory(mag_issues, IssueCategory::kMagentaErrorFill));

  // 3H. Golden SSIM/PSNR + amplified diff heatmap verification.
  const GoldenCompareResult exact = FrameQualityAnalyzer::CompareAgainstGolden(clean, clean);
  REQUIRE(exact.ok);
  CHECK(exact.ssim == Catch::Approx(1.0).margin(1e-4));
  CHECK(exact.psnr_db >= 99.0);
  CHECK(exact.max_abs_channel_error == 0U);
  CHECK(exact.mismatched_pixel_ratio == Catch::Approx(0.0));

  const GoldenCompareResult diff = FrameQualityAnalyzer::CompareAgainstGolden(magenta, clean);
  REQUIRE(diff.ok);
  CHECK(diff.ssim < 0.90);
  CHECK(diff.psnr_db < 25.0);
  CHECK(diff.max_abs_channel_error >= 150U);
  CHECK(diff.mismatched_pixel_ratio > 0.20);
  REQUIRE_FALSE(diff.diff_heatmap.empty());
  // Top-left corrupted pixel (0,0) must glow vivid red/yellow (R=255, B=0).
  CHECK(diff.diff_heatmap.rgba[0] == 255U);
  CHECK(diff.diff_heatmap.rgba[2] == 0U);
}

TEST_CASE("Perceptual reference comparison, Tier-A vs Tier-B diff, and ReferenceSpec loader",
          "[runtime][playtest][visual][refspec]") {
  const RgbaImage base = MakeCleanSceneImage(160U, 96U, 0U);

  // 1. Mild H.264/VP9-like compression noise (+-3 LSB checkerboard) keeps structural SSIM high
  //    and perceptual HSV/RGB Bhattacharyya distance very low.
  RgbaImage noisy = base;
  for (std::size_t i = 0U; i < noisy.pixel_count(); ++i) {
    const int delta = ((i % 2U) == 0U) ? 3 : -3;
    for (std::size_t c = 0U; c < 3U; ++c) {
      noisy.rgba[i * 4U + c] = static_cast<std::uint8_t>(
          std::clamp(static_cast<int>(noisy.rgba[i * 4U + c]) + delta, 0, 255));
    }
  }
  const double noisy_hist = FrameQualityAnalyzer::ComputeColorHistogramDistance(base, noisy);
  const double noisy_struct = FrameQualityAnalyzer::ComputeStructuralLumaSsim(base, noisy);
  CHECK(noisy_hist < 0.15);
  CHECK(noisy_struct > 0.96);

  // 2. Channel swap (R <-> B) or gamma darkening triggers high perceptual color-histogram distance!
  RgbaImage swapped = base;
  for (std::size_t i = 0U; i < swapped.pixel_count(); ++i) {
    std::swap(swapped.rgba[i * 4U + 0U], swapped.rgba[i * 4U + 2U]);
  }
  const double swapped_hist = FrameQualityAnalyzer::ComputeColorHistogramDistance(base, swapped);
  CHECK(swapped_hist > 0.35);

  RgbaImage gamma_bug = base;
  for (std::size_t i = 0U; i < gamma_bug.pixel_count(); ++i) {
    for (std::size_t c = 0U; c < 3U; ++c) {
      const double lin = static_cast<double>(gamma_bug.rgba[i * 4U + c]) / 255.0;
      gamma_bug.rgba[i * 4U + c] = static_cast<std::uint8_t>(std::lround(lin * lin * 255.0));
    }
  }
  const double gamma_hist = FrameQualityAnalyzer::ComputeColorHistogramDistance(base, gamma_bug);
  CHECK(gamma_hist > 0.30);

  // 3. Cross-resolution comparison (e.g. 160x96 capture vs 240x144 YouTube reference keyframe).
  const RgbaImage hi_res = MakeCleanSceneImage(240U, 144U, 0U);
  CHECK_FALSE(FrameQualityAnalyzer::CompareAgainstGolden(base, hi_res, 2U, false).ok);
  const GoldenCompareResult cross =
      FrameQualityAnalyzer::CompareAgainstGolden(base, hi_res, 4U, true);
  REQUIRE(cross.ok);
  CHECK(cross.structural_ssim > 0.90);
  CHECK(cross.color_hist_distance < 0.10);

  // 4. Tier-A TBDR vs Tier-B Bit-Exact ROV differential cross-check helper.
  //    Simulate 1-LSB rounding delta typical of RGBA16Float TBDR vs 8-bit ROV resolve.
  RgbaImage tier_b_close = base;
  for (std::size_t i = 0U; i < tier_b_close.pixel_count(); ++i) {
    if ((i % 3U) == 0U && tier_b_close.rgba[i * 4U] < 255U) {
      ++tier_b_close.rgba[i * 4U];
    }
  }
  const TierDifferentialResult tier_match = FrameQualityAnalyzer::CompareTierFrames(
      base.rgba, tier_b_close.rgba, base.width, base.height, 0.98, 0.05, 2U);
  REQUIRE(tier_match.ok);
  CHECK(tier_match.matches);
  CHECK(tier_match.ssim > 0.99);
  CHECK(tier_match.psnr_db > 50.0);

  const TierDifferentialResult tier_diverge = FrameQualityAnalyzer::CompareTierFrames(
      base.rgba, gamma_bug.rgba, base.width, base.height, 0.98, 0.05, 2U);
  REQUIRE(tier_diverge.ok);
  CHECK_FALSE(tier_diverge.matches);
  CHECK(tier_diverge.color_hist_distance > 0.30);
  CHECK(tier_diverge.diagnosis.find("Tier-B") != std::string::npos);
  CHECK_FALSE(tier_diverge.diff_heatmap.empty());

  // 5. Real-console ReferenceSpec (.reference.toml) parsing & checkpoint lookup.
  constexpr std::string_view k_ref_toml = R"(
[title]
title_id = "4D530919"
name = "Synthetic Reference Title"
engine = "Blam!"
publisher = "Microsoft Studios"
release_year = 2012

[hardware_spec]
native_width = 1280
native_height = 720
aa_mode = "FXAA"
target_fps = 30
vsync_behavior = "adaptive"
hdr_edram_notes = "7e3 FP10 + 20e4 depth"

[perceptual_thresholds]
min_structural_ssim = 0.78
max_color_hist_distance = 0.22
max_tile_seam_score = 1.20
max_fps_drop_pct = 15.0
allow_dynamic_sky_particles = true

[[checkpoints]]
id = "title_screen"
expected_menu_inputs = "Wait 2s"
local_reference_png = "title_screen.png"
visual_expectations = "Deep blue title backdrop"
known_emulation_glitches_to_watch = "7e3 bloom NaN boxes"
)";

  const auto ref_loaded = LoadReferenceSpecFromString(k_ref_toml);
  REQUIRE(ref_loaded.ok);
  CHECK(ref_loaded.spec.title_id == 0x4D530919U);
  CHECK(ref_loaded.spec.native_width == 1280U);
  CHECK(ref_loaded.spec.native_height == 720U);
  CHECK(ref_loaded.spec.native_fps == Catch::Approx(30.0));
  CHECK(ref_loaded.spec.min_structural_ssim == Catch::Approx(0.78));
  CHECK(ref_loaded.spec.max_color_hist_distance == Catch::Approx(0.22));
  REQUIRE(ref_loaded.spec.checkpoints.size() == 1U);
  const ReferenceCheckpoint* cp = ref_loaded.spec.FindCheckpoint("title_screen");
  REQUIRE(cp != nullptr);
  CHECK(cp->local_reference_png == "title_screen.png");
  CHECK(ref_loaded.spec.FindCheckpoint("nonexistent") == nullptr);
  CHECK_FALSE(LoadReferenceSpecFromString("bad [[[").ok);
}

// ============================================================================
// 4. Performance Percentiles & Stutter / Hitch Calculation Tests
// ============================================================================

TEST_CASE("ComputePerfSummary computes exact frametime percentiles, FPS, and stutter/hitch counts",
          "[runtime][playtest][perf]") {
  std::vector<double> samples(96U, 16.0);
  samples.push_back(24.0);
  samples.push_back(28.0);
  samples.push_back(45.0);
  samples.push_back(130.0);

  const PlaytestPerfSummary perf = ComputePerfSummary(samples, 512.5, 490.25);
  CHECK(perf.sample_count == 100U);
  CHECK(perf.p50_ms == Catch::Approx(16.0));
  CHECK(perf.p95_ms == Catch::Approx(16.0));
  CHECK(perf.p99_ms > 45.0);
  CHECK(perf.max_ms == Catch::Approx(130.0));
  CHECK(perf.avg_fps > 50.0);
  CHECK(perf.stutters_gt_16_7ms == 4U);
  CHECK(perf.stutters_gt_33_3ms == 2U);
  CHECK(perf.hitches_gt_100ms == 1U);
  CHECK(perf.peak_rss_mib == Catch::Approx(512.5));
  CHECK(perf.final_rss_mib == Catch::Approx(490.25));
}

// ============================================================================
// 5. End-to-End Live Synthetic PPC64 Guest Playtest & Regression Detection
// ============================================================================

TEST_CASE("PlaytestHarness drives live PPC64 guest inputs, captures PNGs, and catches regressions",
          "[runtime][playtest][e2e]") {
  const std::vector<std::byte> guest_xex = BuildInteractivePlaytestGuestXex2();
  const fs::path scratch_root = fs::temp_directory_path() / "xello_playtest_e2e_scratch";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);

  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  // --- Run 1: Clean interactive playtest script driving START -> DPAD_DOWN -> A -> Analog LX ---
  constexpr std::string_view k_happy_script = R"(
name = "synthetic_interactive_e2e"
default_max_ms = 6000
sample_interval_ms = 4

[[steps]]
action = "wait"
label = "boot_title"
duration_ms = 1200
wait_swaps = 2

[[steps]]
action = "capture"
label = "title_screen"

[[steps]]
action = "assert_visual"
label = "title_visible"
expect_not_black = true
min_non_black_ratio = 0.50
max_tile_seam_score = 1.25
max_magenta_ratio = 0.01

[[steps]]
action = "press"
label = "press_start"
button = "START"
duration_ms = 80
release_after_ms = 40

[[steps]]
action = "wait"
label = "wait_main_menu"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "main_menu"

[[steps]]
action = "assert_visual"
label = "menu_changed"
expect_not_black = true
expect_changed_from_prev = true
max_tile_seam_score = 1.25
max_magenta_ratio = 0.01

[[steps]]
action = "press"
label = "menu_down"
button = "DPAD_DOWN"
duration_ms = 70
release_after_ms = 30

[[steps]]
action = "press"
label = "select_play"
button = "A"
duration_ms = 80
release_after_ms = 30

[[steps]]
action = "wait"
label = "wait_gameplay"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "gameplay"

[[steps]]
action = "assert_visual"
label = "gameplay_changed"
expect_not_black = true
expect_changed_from_prev = true
max_magenta_ratio = 0.01

[[steps]]
action = "analog"
label = "pan_right_and_trigger"
lx = 0.90
rt = 0.80
ramp_ms = 30
duration_ms = 90

[[steps]]
action = "wait"
label = "wait_after_analog"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "after_analog"

[[steps]]
action = "assert_visual"
label = "analog_changed"
expect_not_black = true
expect_changed_from_prev = true
max_tile_seam_score = 1.25
max_magenta_ratio = 0.01

[[steps]]
action = "assert_perf"
label = "check_perf"
min_fps = 5.0
max_audio_underruns = 0
max_rss_mib = 4096.0
)";

  const auto happy_loaded = PlaytestScript::LoadFromString(k_happy_script);
  REQUIRE(happy_loaded.ok);

  PlaytestRunConfig run1_cfg{};
  run1_cfg.output_dir = scratch_root / "run1_clean";
  run1_cfg.max_ms = 6000U;

  const PlaytestReport rep1 = PlaytestHarness::RunXexBuffer("playtest_e2e.xex", guest_xex, emu_cfg,
                                                            *happy_loaded.script, run1_cfg);
  INFO("summary=" << rep1.summary << " stop=" << rep1.boot.stop_reason);
  REQUIRE(rep1.boot.ok);
  CHECK_FALSE(rep1.boot.crashed);
  CHECK(rep1.passed);
  CHECK(rep1.error_count == 0U);
  CHECK(rep1.boot.swaps >= 6U);
  REQUIRE(rep1.frames.size() == 4U);

  for (const auto& f : rep1.frames) {
    CHECK(f.source == "guest_frontbuffer");
    CHECK(f.metrics.width == 1280U);
    CHECK(f.metrics.height == 720U);
    CHECK(f.metrics.non_black_ratio > 0.90);
    CHECK(f.metrics.magenta_missing_shader_ratio == Catch::Approx(0.0));
    REQUIRE_FALSE(f.screenshot_path.empty());
    CHECK(fs::is_regular_file(f.screenshot_path));
    const PngDecodeResult dec = ReadPngFile(f.screenshot_path);
    REQUIRE(dec.ok);
    CHECK(dec.image.width == 1280U);
    CHECK(dec.image.height == 720U);
  }
  // Confirm every input stage caused a genuine visual change in the guest framebuffer!
  CHECK(rep1.frames[1].metrics.frame_diff_mad > 0.05);
  CHECK(rep1.frames[2].metrics.frame_diff_mad > 0.05);
  CHECK(rep1.frames[3].metrics.frame_diff_mad > 0.05);

  // Confirm playtest_report.json was written cleanly.
  REQUIRE(fs::is_regular_file(rep1.report_json_path));
  {
    std::ifstream jf(rep1.report_json_path);
    std::string content((std::istreambuf_iterator<char>(jf)), std::istreambuf_iterator<char>());
    CHECK(content.find(R"("passed": true)") != std::string::npos);
    CHECK(content.find(R"("script_name": "synthetic_interactive_e2e")") != std::string::npos);
  }

  // --- Run 2: Deliberately injected visual regression (press B -> magenta fill vs golden!) ---
  const fs::path golden_dir = scratch_root / "goldens";
  fs::create_directories(golden_dir, ec);
  fs::copy_file(rep1.frames[2].screenshot_path, golden_dir / "gameplay_golden.png",
                fs::copy_options::overwrite_existing, ec);
  REQUIRE_FALSE(ec);

  constexpr std::string_view k_regression_script = R"(
name = "synthetic_regression_probe"
default_max_ms = 5000
sample_interval_ms = 4

[[steps]]
action = "wait"
label = "boot_wait"
duration_ms = 800
wait_swaps = 2

[[steps]]
action = "press"
label = "trigger_broken_shader"
button = "B"
duration_ms = 80
release_after_ms = 40

[[steps]]
action = "wait"
label = "wait_magenta_frame"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "broken_shader_frame"
golden_file = "gameplay_golden.png"

[[steps]]
action = "assert_visual"
label = "catch_regression"
max_magenta_ratio = 0.02
min_golden_ssim = 0.95
golden_file = "gameplay_golden.png"
)";

  const auto reg_loaded = PlaytestScript::LoadFromString(k_regression_script);
  REQUIRE(reg_loaded.ok);

  PlaytestRunConfig run2_cfg{};
  run2_cfg.output_dir = scratch_root / "run2_regression";
  run2_cfg.golden_dir = golden_dir;
  run2_cfg.max_ms = 5000U;

  const PlaytestReport rep2 = PlaytestHarness::RunXexBuffer(
      "playtest_regression_e2e.xex", guest_xex, emu_cfg, *reg_loaded.script, run2_cfg);
  REQUIRE(rep2.boot.ok);
  CHECK_FALSE(rep2.passed);
  CHECK(rep2.error_count >= 2U);
  CHECK(HasIssueCategory(rep2.issues, IssueCategory::kMagentaErrorFill));
  CHECK(HasIssueCategory(rep2.issues, IssueCategory::kGoldenSsimRegression));
  REQUIRE(rep2.frames.size() == 1U);
  CHECK(rep2.frames[0].metrics.has_golden_comparison);
  CHECK(rep2.frames[0].metrics.golden_ssim < 0.90);
  REQUIRE_FALSE(rep2.frames[0].diff_path.empty());
  CHECK(fs::is_regular_file(rep2.frames[0].diff_path));
  CHECK(ReadPngFile(rep2.frames[0].diff_path).ok);

  fs::remove_all(scratch_root, ec);
}

TEST_CASE("PlaytestHarness extended bring-up honors max_ms until swaps/draws or deadline",
          "[runtime][playtest]") {
  namespace fs = std::filesystem;

  const fs::path scratch_root = fs::temp_directory_path() / "xello_playtest_extended_bringup_test";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);
  fs::create_directories(scratch_root, ec);

  const std::vector<std::byte> guest_xex = BuildInteractivePlaytestGuestXex2();

  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  // Short script with 10 ms wait + extended bring-up enabled on a title that renders swaps fast:
  // must reach swaps promptly and complete well before the 2000 ms budget.
  PlaytestScript script{};
  script.name = "short_probe";
  script.default_max_ms = 2000U;
  script.sample_interval_ms = 4U;
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kWait;
    s.label = "boot_settle";
    s.duration_ms = 10U;
    s.wait_swaps = 1U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kCapture;
    s.label = "title_boot";
    script.steps.push_back(std::move(s));
  }

  PlaytestRunConfig run_cfg{};
  run_cfg.output_dir = scratch_root / "run_ext";
  run_cfg.max_ms = 2000U;
  run_cfg.extend_until_draw_or_deadline = true;
  run_cfg.emit_auto_issues = false;

  const PlaytestReport rep =
      PlaytestHarness::RunXexBuffer("playtest_ext.xex", guest_xex, emu_cfg, script, run_cfg);
  REQUIRE(rep.boot.ok);
  CHECK(rep.gpu.swaps_committed >= 1U);
  CHECK(rep.elapsed_ms < 1800.0);
  REQUIRE(rep.frames.size() >= 1U);

  fs::remove_all(scratch_root, ec);
}

TEST_CASE("PlaytestHarness delivers VK_PAD keydown/keyup keystrokes to NullInputSystem",
          "[runtime][playtest]") {
  namespace fs = std::filesystem;

  // Build a minimal guest XEX2 polling XamInputGetKeystrokeEx(0x0198) until it receives both
  // VK_PAD_START (0x5814) KEYDOWN (flags bit 0) and KEYUP (flags bit 1), then calls
  // ExTerminateTitleProcess(0x5814) so PlaytestHarness observes clean completion.
  const std::vector<SynthImport> imports = {
      {.library = "xam.xex", .ordinal = 0x0198U},       // 0: XamInputGetKeystrokeEx
      {.library = "xboxkrnl.exe", .ordinal = 0x005AU},  // 1: KeDelayExecutionThread
      {.library = "xboxkrnl.exe", .ordinal = 0x001AU},  // 2: ExTerminateTitleProcess
  };
  const auto thunk = [](std::size_t idx) -> std::uint32_t {
    return k_pt_img_base + 0x2000U + static_cast<std::uint32_t>(idx * 16U);
  };

  constexpr std::uint32_t k_user_idx_va = k_pt_data_va + 0x040U;
  constexpr std::uint32_t k_ks_buf_va = k_pt_data_va + 0x048U;

  PpcAsm m{.base_va = k_pt_main_va, .words = {}};
  m.Emit(PpcMflr(0U));
  m.Emit(PpcStdu(1U, 1U, -0x80));
  m.Emit(PpcStd(0U, 1U, 0x70));
  // r26 = observed mask (bit 0 = keydown seen, bit 1 = keyup seen).
  m.Emit(PpcAddi(26U, 0U, 0));

  const std::uint32_t poll_pc = m.Pc();
  // *k_user_idx_va = 0xFF (XUSER_INDEX_ANY)
  m.LoadU32(10U, k_user_idx_va);
  m.Emit(PpcAddi(11U, 0U, 0xFF));
  m.Emit(PpcStw(11U, 10U, 0));

  // XamInputGetKeystrokeEx(&user_idx, 0, &keystroke)
  m.LoadU32(3U, k_user_idx_va);
  m.Emit(PpcAddi(4U, 0U, 0));
  m.LoadU32(5U, k_ks_buf_va);
  m.Call(thunk(0U));

  // If r3 != 0 (ERROR_EMPTY), sleep 2 ms and retry.
  m.Emit(PpcCmpwi(3U, 0));
  const std::size_t br_sleep = m.words.size();
  m.Emit(0U);

  // Load virtual_key (be16 at +0) and flags (be16 at +4); check virtual_key == 0x5814 (START).
  m.LoadU32(10U, k_ks_buf_va);
  m.Emit(PpcLhz(11U, 10U, 0));
  m.Emit(PpcCmpwi(11U, 0x5814));
  const std::size_t br_not_start = m.words.size();
  m.Emit(0U);

  m.Emit(PpcLhz(12U, 10U, 4));
  // r26 |= (flags & 3)
  m.Emit(PpcAndiDot(12U, 12U, 3U));
  m.Emit(PpcAdd(26U, 26U, 12U));
  // Done once both keydown (1) and keyup (2) have been received (r26 >= 3).
  m.Emit(PpcCmpwi(26U, 3));
  const std::size_t br_wait_more = m.words.size();
  m.Emit(0U);

  m.LoadU32(3U, 0x5814U);
  m.Call(thunk(2U));
  m.Emit(0x4E800020U);  // blr

  const std::uint32_t sleep_pc = m.Pc();
  m.words[br_sleep] = PpcBne(k_pt_main_va + static_cast<std::uint32_t>(br_sleep * 4U), sleep_pc);
  m.words[br_not_start] =
      PpcBne(k_pt_main_va + static_cast<std::uint32_t>(br_not_start * 4U), poll_pc);
  m.words[br_wait_more] =
      PpcBne(k_pt_main_va + static_cast<std::uint32_t>(br_wait_more * 4U), poll_pc);

  m.Emit(PpcAddi(3U, 0U, 0));
  m.Emit(PpcAddi(4U, 0U, 0));
  m.LoadU32(5U, k_pt_delay_va);
  m.Call(thunk(1U));
  m.Emit(PpcB(m.Pc(), poll_pc));

  // Wrap PE32 + XEX2 (identical minimal unencrypted layout to BuildInteractivePlaytestGuestXex2).
  std::vector<std::byte> pe(k_pt_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());
  for (std::size_t i = 0U; i < m.words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_pt_main_rva + (i * 4U), m.words[i]);
  }
  StoreBigEndian<std::int64_t>(pe_u8 + (k_pt_delay_va - k_pt_img_base), -20000LL);  // 2 ms

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);
  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_pt_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_pt_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_pt_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, 8U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()),
                std::min<std::size_t>(name.size(), 8U), s);
    StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);

  StoreBigEndian<std::uint32_t>(pe_u8 + 0x5000U, k_pt_main_va);
  StoreBigEndian<std::uint32_t>(
      pe_u8 + 0x5004U,
      1U | ((static_cast<std::uint32_t>(m.words.size()) & 0x3FFFFFU) << 8U) | (1U << 30U));

  std::vector<std::string> unique_libs;
  const auto get_lib_idx = [&](const std::string& lib) -> std::uint16_t {
    for (std::size_t i = 0U; i < unique_libs.size(); ++i) {
      if (unique_libs[i] == lib) {
        return static_cast<std::uint16_t>(i);
      }
    }
    unique_libs.push_back(lib);
    return static_cast<std::uint16_t>(unique_libs.size() - 1U);
  };
  std::vector<std::vector<std::uint32_t>> records_by_lib;
  std::uint32_t next_iat_rva = 0x3000U;
  std::uint32_t next_thunk_rva = 0x2000U;
  for (const SynthImport& imp : imports) {
    const std::uint16_t lib_idx = get_lib_idx(imp.library);
    if (records_by_lib.size() <= lib_idx) {
      records_by_lib.resize(static_cast<std::size_t>(lib_idx) + 1U);
    }
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_iat_rva,
        (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_thunk_rva,
        (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    records_by_lib[lib_idx].push_back(k_pt_img_base + next_iat_rva);
    records_by_lib[lib_idx].push_back(k_pt_img_base + next_thunk_rva);
    next_iat_rva += 4U;
    next_thunk_rva += 16U;
  }

  std::vector<std::byte> xex;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = xex.size();
    xex.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    xex.resize(AlignUp<std::size_t>(xex.size(), align), std::byte{0});
  };
  constexpr std::uint32_t k_opt_count = 7U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };
  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(xex.size());
  (void)append_zeros(8U);
  StoreBigEndian<std::uint32_t>(xex.data() + fmt_off + 0U, 8U);
  StoreBigEndian<std::uint16_t>(xex.data() + fmt_off + 4U,
                                static_cast<std::uint16_t>(Xex2EncryptionType::kNotEncrypted));
  StoreBigEndian<std::uint16_t>(xex.data() + fmt_off + 6U,
                                static_cast<std::uint16_t>(Xex2CompressionType::kNone));
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);
  add_opt(Xex2OptHeaderKey::kEntryPoint, k_pt_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_pt_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x20000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(xex.size());
  (void)append_zeros(sizeof(Xex2RawExecutionInfo));
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x00U, k_pt_media_id);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x04U, ver_raw);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x08U, ver_raw);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x0CU, k_pt_title_id);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x14U, k_pt_title_id);
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(xex.size());
  constexpr std::string_view pe_name = "xello_ks_probe.exe";
  const auto pe_name_sz =
      AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(xex.data() + pe_name_off, pe_name_sz);
  std::memcpy(xex.data() + pe_name_off + 4U, pe_name.data(), pe_name.size());
  add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(xex.size());
  std::vector<std::byte> str_tbl;
  for (const std::string& lib : unique_libs) {
    const std::size_t off = str_tbl.size();
    str_tbl.resize(off + AlignUp<std::size_t>(lib.size() + 1U, 4U), std::byte{0});
    std::memcpy(str_tbl.data() + off, lib.c_str(), lib.size() + 1U);
  }
  std::vector<std::byte> lib_entries;
  for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
    const auto& recs = records_by_lib[li];
    const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
    const std::size_t off = lib_entries.size();
    lib_entries.resize(off + entry_sz, std::byte{0});
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U, static_cast<std::uint32_t>(li));
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, ver_raw);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, ver_raw);
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x24U, static_cast<std::uint16_t>(li));
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x26U,
                                  static_cast<std::uint16_t>(recs.size()));
    for (std::size_t r = 0U; r < recs.size(); ++r) {
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x28U + (r * 4U), recs[r]);
    }
  }
  const auto imp_total = static_cast<std::uint32_t>(12U + str_tbl.size() + lib_entries.size());
  (void)append_zeros(imp_total);
  StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 0U, imp_total);
  StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 4U,
                                static_cast<std::uint32_t>(str_tbl.size()));
  StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 8U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  std::memcpy(xex.data() + imp_off + 12U, str_tbl.data(), str_tbl.size());
  std::memcpy(xex.data() + imp_off + 12U + str_tbl.size(), lib_entries.data(), lib_entries.size());
  add_opt(Xex2OptHeaderKey::kImportLibraries, imp_off);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(xex.size());
  (void)append_zeros(sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x004U, k_pt_img_size);
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x10CU,
                                static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x110U, k_pt_img_base);
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x128U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(xex.size());
  StoreBigEndian<std::uint32_t>(xex.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(
      xex.data() + 0x04U,
      static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kUserMode));
  StoreBigEndian<std::uint32_t>(xex.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(xex.data() + 0x10U, sec_off);
  StoreBigEndian<std::uint32_t>(xex.data() + 0x14U, k_opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(xex.data() + off + 0U, opts[i].key);
    StoreBigEndian<std::uint32_t>(xex.data() + off + 4U, opts[i].value);
  }
  xex.insert(xex.end(), pe.begin(), pe.end());

  const fs::path scratch_root = fs::temp_directory_path() / "xello_playtest_keystroke_test";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);
  fs::create_directories(scratch_root, ec);

  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = false;
  emu_cfg.enable_audio_pump = false;

  PlaytestScript script{};
  script.name = "keystroke_probe";
  script.default_max_ms = 2000U;
  script.sample_interval_ms = 4U;
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kWait;
    s.label = "boot_wait";
    s.duration_ms = 30U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kPress;
    s.label = "press_start";
    s.button_mask = xello::hid::xinput_button_start;
    s.duration_ms = 40U;
    script.steps.push_back(std::move(s));
  }
  {
    PlaytestStep s{};
    s.action = PlaytestAction::kWait;
    s.label = "after_press";
    s.duration_ms = 200U;
    script.steps.push_back(std::move(s));
  }

  PlaytestRunConfig run_cfg{};
  run_cfg.output_dir = scratch_root / "run";
  run_cfg.max_ms = 2000U;
  run_cfg.emit_auto_issues = false;

  const PlaytestReport rep =
      PlaytestHarness::RunXexBuffer("keystroke_probe.xex", xex, emu_cfg, script, run_cfg);
  REQUIRE(rep.boot.ok);
  CHECK_FALSE(rep.boot.crashed);
  CHECK(rep.boot.stop_reason == "title_terminated");
  CHECK(rep.boot.exit_code == 0x5814U);

  fs::remove_all(scratch_root, ec);
}

TEST_CASE("FrameQualityAnalyzer reports per-channel RGBA metrics and catches dead_color_channel",
          "[runtime][playtest][visual]") {
  const VisualAnalyzerThresholds thr{};

  // 1. Clean 3-channel scene reports accurate per-channel means/maxima & 5-bit color diversity,
  //    with zero dead_color_channel warnings.
  const RgbaImage clean = MakeCleanSceneImage(160U, 96U, 0U);
  const FrameVisualMetrics clean_m = FrameQualityAnalyzer::Analyze(clean);
  CHECK(clean_m.r_mean > 20.0);
  CHECK(clean_m.g_mean > 40.0);
  CHECK(clean_m.b_mean > 30.0);
  CHECK(clean_m.a_mean == Catch::Approx(255.0));
  CHECK(clean_m.r_max >= 200U);
  CHECK(clean_m.g_max >= 200U);
  CHECK(clean_m.b_max >= 150U);
  CHECK(clean_m.a_max == 255U);
  CHECK(clean_m.unique_colors_5bit >= 32U);
  const auto clean_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(clean_m, 0U, 1U, "clean.png", "", thr);
  CHECK_FALSE(HasIssueCategory(clean_issues, IssueCategory::kDeadColorChannel));

  // 2. Sprint #2 swizzle-shift class bug: non-black textured cyan scene (R=0 everywhere,
  //    G/B active up to ~186, unique_colors_5bit >= 4) triggers [warning/dead_color_channel]!
  RgbaImage swizzle_bug = clean;
  for (std::size_t i = 0U; i < swizzle_bug.pixel_count(); ++i) {
    swizzle_bug.rgba[i * 4U + 0U] = 0U;
    swizzle_bug.rgba[i * 4U + 1U] =
        static_cast<std::uint8_t>(std::min<int>(186, swizzle_bug.rgba[i * 4U + 1U]));
    swizzle_bug.rgba[i * 4U + 2U] =
        static_cast<std::uint8_t>(std::min<int>(186, swizzle_bug.rgba[i * 4U + 2U]));
  }
  const FrameVisualMetrics swiz_m = FrameQualityAnalyzer::Analyze(swizzle_bug);
  CHECK(swiz_m.r_mean == Catch::Approx(0.0));
  CHECK(swiz_m.r_max == 0U);
  CHECK(swiz_m.g_max >= 150U);
  CHECK(swiz_m.b_max >= 150U);
  CHECK(swiz_m.unique_colors_5bit >= 8U);
  const auto swiz_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(swiz_m, 2U, 3U, "swizzle_bug.png", "", thr);
  REQUIRE(HasIssueCategory(swiz_issues, IssueCategory::kDeadColorChannel));
  for (const auto& iss : swiz_issues) {
    if (iss.category == IssueCategory::kDeadColorChannel) {
      CHECK(iss.severity == IssueSeverity::kWarning);
      CHECK(ToString(iss.category) == "dead_color_channel");
      CHECK(iss.suggested_subsystem == "xello-gpu-metal4 (SQ_TEX swizzle / channel mask)");
      CHECK(iss.diagnosis.find("[R]") != std::string::npos);
    }
  }

  // 3. Single-channel shaded gradient (G=0, B=0, R gradient with active edge energy) also triggers!
  RgbaImage red_only_grad = clean;
  for (std::size_t i = 0U; i < red_only_grad.pixel_count(); ++i) {
    red_only_grad.rgba[i * 4U + 1U] = 0U;
    red_only_grad.rgba[i * 4U + 2U] = 0U;
  }
  const FrameVisualMetrics red_grad_m = FrameQualityAnalyzer::Analyze(red_only_grad);
  CHECK(red_grad_m.r_max >= 200U);
  CHECK(red_grad_m.g_max == 0U);
  CHECK(red_grad_m.b_max == 0U);
  CHECK(red_grad_m.unique_colors_5bit >= 6U);
  const auto red_grad_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(red_grad_m, 3U, 4U, "red_grad.png", "", thr);
  CHECK(HasIssueCategory(red_grad_issues, IssueCategory::kDeadColorChannel));

  // 4. Intentional solid pure-R / pure-G / pure-B / solid-(0,186,186) test clears have
  //    unique_colors_5bit == 1 (< 4) and MUST NOT false-fire dead_color_channel!
  for (const RgbaImage& solid_clear : {
           MakeSolidImage(64U, 64U, 255U, 0U, 0U),
           MakeSolidImage(64U, 64U, 0U, 255U, 0U),
           MakeSolidImage(64U, 64U, 0U, 0U, 255U),
           MakeSolidImage(64U, 64U, 0U, 186U, 186U),
       }) {
    const FrameVisualMetrics sm = FrameQualityAnalyzer::Analyze(solid_clear);
    CHECK(sm.unique_colors_5bit == 1U);
    const auto issues =
        FrameQualityAnalyzer::DetectVisualAnomalies(sm, 0U, 1U, "solid_clear.png", "", thr);
    CHECK_FALSE(HasIssueCategory(issues, IssueCategory::kDeadColorChannel));
  }

  // 5. Verify SerializeReportJson serializes per-channel RGBA fields and issue "code".
  PlaytestReport rep{};
  rep.passed = true;
  rep.ok = true;
  PlaytestCapturedFrame cf{};
  cf.capture_index = 1U;
  cf.label = "swizzle_probe";
  cf.metrics = swiz_m;
  rep.frames.push_back(cf);
  rep.issues = swiz_issues;
  rep.warning_count = static_cast<std::uint32_t>(swiz_issues.size());
  const std::string json = PlaytestHarness::SerializeReportJson(rep);
  CHECK(json.find(R"("unique_colors_5bit": )") != std::string::npos);
  CHECK(json.find(R"("r_mean": 0.000)") != std::string::npos);
  CHECK(json.find(R"("r_max": 0)") != std::string::npos);
  CHECK(json.find(R"("code": "dead_color_channel")") != std::string::npos);
}

TEST_CASE("PlaytestHarness automated A/B Tier-A bisect, Metal 4 guardrail & SoC tier defaults",
          "[runtime][playtest][ab]") {
  const fs::path scratch_root = fs::temp_directory_path() / "xello_playtest_ab_tier_test";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);
  fs::create_directories(scratch_root / "synth_auto", ec);
  fs::create_directories(scratch_root / "synth_tier_a", ec);

  // 1. Deterministic CompareAbTierReports locus classification:
  //    Case A: Auto is blank/black while Tier-A renders clean geometry -> tier_b_rov_or_clear.
  const RgbaImage black_img = MakeSolidImage(128U, 72U, 0U, 0U, 0U);
  const RgbaImage clean_img = MakeCleanSceneImage(128U, 72U, 0U);
  const fs::path auto_black_png = scratch_root / "synth_auto" / "frame_001.png";
  const fs::path tier_a_clean_png = scratch_root / "synth_tier_a" / "frame_001.png";
  REQUIRE(WritePngFile(auto_black_png, black_img));
  REQUIRE(WritePngFile(tier_a_clean_png, clean_img));

  PlaytestReport auto_blank_rep{};
  auto_blank_rep.output_dir = (scratch_root / "synth_auto").string();
  {
    PlaytestCapturedFrame f{};
    f.capture_index = 1U;
    f.label = "title_boot";
    f.screenshot_path = auto_black_png.string();
    f.metrics = FrameQualityAnalyzer::Analyze(black_img);
    auto_blank_rep.frames.push_back(std::move(f));
  }
  auto_blank_rep.issues = FrameQualityAnalyzer::DetectVisualAnomalies(
      auto_blank_rep.frames[0].metrics, 0U, 1U, auto_black_png.string(), "");

  PlaytestReport tier_a_good_rep{};
  tier_a_good_rep.output_dir = (scratch_root / "synth_tier_a").string();
  {
    PlaytestCapturedFrame f{};
    f.capture_index = 1U;
    f.label = "title_boot";
    f.screenshot_path = tier_a_clean_png.string();
    f.metrics = FrameQualityAnalyzer::Analyze(clean_img);
    tier_a_good_rep.frames.push_back(std::move(f));
  }

  const AbTierComparisonSummary rov_div = PlaytestHarness::CompareAbTierReports(
      auto_blank_rep, tier_a_good_rep, scratch_root / "diff_rov");
  CHECK(rov_div.enabled);
  CHECK(rov_div.ok);
  CHECK_FALSE(rov_div.all_frames_match);
  CHECK(rov_div.compared_frames == 1U);
  CHECK(rov_div.divergent_frames == 1U);
  CHECK(rov_div.white_or_black_divergence);
  CHECK(rov_div.suspected_locus == "tier_b_rov_or_clear");
  CHECK(rov_div.summary_line.starts_with("[A/B Tier-A vs Auto]"));
  REQUIRE(rov_div.frames.size() == 1U);
  CHECK_FALSE(rov_div.frames[0].diff_heatmap_path.empty());
  CHECK(fs::is_regular_file(rov_div.frames[0].diff_heatmap_path));

  //    Case B: Both Auto and Tier-A are identically black -> shared_upstream_cpu_ucode.
  const AbTierComparisonSummary upstream_bug =
      PlaytestHarness::CompareAbTierReports(auto_blank_rep, auto_blank_rep);
  CHECK(upstream_bug.all_frames_match);
  CHECK(upstream_bug.suspected_locus == "shared_upstream_cpu_ucode");

  //    Case C: Both Auto and Tier-A render matching clean scenes -> consistent.
  const AbTierComparisonSummary consistent =
      PlaytestHarness::CompareAbTierReports(tier_a_good_rep, tier_a_good_rep);
  CHECK(consistent.all_frames_match);
  CHECK(consistent.divergent_frames == 0U);
  CHECK(consistent.suspected_locus == "consistent");

  // 2. End-to-end RunXexBufferAbTierA on live PPC64 guest + CVar restoration + JSON serialization.
  auto& cvars = xello::base::CVarRegistry::Instance();
  auto edram_cvar = cvars.Register<std::string>("gpu", "edram_mode", std::string("auto"));
  REQUIRE(edram_cvar.Set("tier_b", xello::base::CVarSource::kCli));

  const std::vector<std::byte> guest_xex = BuildInteractivePlaytestGuestXex2();
  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  PlaytestScript ab_script{};
  ab_script.name = "ab_bisect_probe";
  ab_script.default_max_ms = 2500U;
  ab_script.sample_interval_ms = 4U;
  {
    PlaytestStep w{};
    w.action = PlaytestAction::kWait;
    w.label = "boot_settle";
    w.duration_ms = 120U;
    w.wait_swaps = 2U;
    ab_script.steps.push_back(std::move(w));
  }
  {
    PlaytestStep c{};
    c.action = PlaytestAction::kCapture;
    c.label = "boot_frame";
    ab_script.steps.push_back(std::move(c));
  }

  PlaytestRunConfig ab_cfg{};
  ab_cfg.output_dir = scratch_root / "e2e_ab";
  ab_cfg.max_ms = 2500U;

  const PlaytestReport ab_rep = PlaytestHarness::RunXexBufferAbTierA(
      "ab_bisect_guest.xex", guest_xex, emu_cfg, ab_script, ab_cfg);
  REQUIRE(ab_rep.boot.ok);
  CHECK(ab_rep.passed);
  REQUIRE(ab_rep.ab_tier_comparison.has_value());
  if (ab_rep.ab_tier_comparison.has_value()) {
    const auto& ab_cmp = *ab_rep.ab_tier_comparison;
    CHECK(ab_cmp.enabled);
    CHECK(ab_cmp.all_frames_match);
    CHECK(ab_cmp.suspected_locus == "consistent");
  }
  CHECK(fs::is_regular_file(scratch_root / "e2e_ab" / "auto" / "playtest_report.json"));
  CHECK(fs::is_regular_file(scratch_root / "e2e_ab" / "tier_a" / "playtest_report.json"));
  CHECK(fs::is_regular_file(scratch_root / "e2e_ab" / "playtest_report.json"));

  {
    std::ifstream jf(scratch_root / "e2e_ab" / "playtest_report.json");
    const std::string json_text((std::istreambuf_iterator<char>(jf)),
                                std::istreambuf_iterator<char>());
    CHECK(json_text.find(R"("ab_tier_comparison": {)") != std::string::npos);
    CHECK(json_text.find(R"("suspected_locus": "consistent")") != std::string::npos);
  }

  // Confirm ScopedEdramModeOverride restored previous CLI CVar value & source cleanly!
  CHECK(edram_cvar.Get() == "tier_b");
  CHECK(edram_cvar.Source() == xello::base::CVarSource::kCli);
  edram_cvar.ResetToDefault();

  // 3. Hard-fail require_live_metal4 guardrail when Metal4GraphicsSystem is unavailable.
  EmulatorConfig fallback_cfg = emu_cfg;
  fallback_cfg.gpu_backend = GpuBackendKind::kMetal4;
  fallback_cfg.graphics_factory = []() {
    return std::make_unique<xello::gpu::NullGraphicsSystem>(
        xello::gpu::NullGraphicsConfig{.enable_vblank_thread = false});
  };
  PlaytestRunConfig strict_m4_cfg{};
  strict_m4_cfg.output_dir = scratch_root / "strict_metal4_fail";
  strict_m4_cfg.max_ms = 1000U;
  strict_m4_cfg.require_live_metal4 = true;

  const PlaytestReport fail_rep = PlaytestHarness::RunXexBuffer(
      "strict_metal4.xex", guest_xex, fallback_cfg, ab_script, strict_m4_cfg);
  CHECK_FALSE(fail_rep.passed);
  CHECK_FALSE(fail_rep.ok);
  CHECK(fail_rep.error_count == 1U);
  CHECK(fail_rep.boot.stop_reason == "metal4_gpu_unavailable");

  // 4. Verify RecommendHostTierDefaults cleanly integrates with playtest CVar overrides.
  HostCapabilityProbe m6_probe{};
  m6_probe.has_metal4_gpu = true;
  m6_probe.supports_apple9 = true;
  m6_probe.supports_apple10 = true;
  m6_probe.supports_apple11 = true;
  m6_probe.supports_metal4 = true;
  m6_probe.supports_metalfx4 = true;
  m6_probe.feat_rpres = true;
  m6_probe.super_cores = 2U;
  m6_probe.performance_cores = 4U;
  m6_probe.efficiency_cores = 6U;
  m6_probe.total_physical_cpus = 12U;
  m6_probe.unified_memory_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
  const HostTierDefaults m6_def = RecommendHostTierDefaults(m6_probe);
  CHECK(m6_def.tier == AppleSiliconTier::kM6_Apple11);
  CHECK(m6_def.upscaler == "spatial");
  CHECK(m6_def.target_fps == 120);

  fs::remove_all(scratch_root, ec);
}

// ============================================================================
// 10. Sprint #5 P2-1: 7-Suite Clean-Room Hardware Micro-Test ROM Goldens & CLI
// ============================================================================

TEST_CASE("PlaytestScript::CreateSwapCheckpointProbe builds monotonic multi-swap menu probes",
          "[runtime][playtest][sprint5]") {
  const std::array<std::uint32_t, 5U> checkpoints = {45U, 95U, 145U, 220U, 300U};
  const PlaytestScript probe = PlaytestScript::CreateSwapCheckpointProbe(checkpoints);
  CHECK(probe.name == "swap_checkpoint_progression");
  CHECK(probe.default_max_ms >= 300U * 100U);

  std::vector<std::uint32_t> wait_deltas;
  std::vector<std::string> capture_labels;
  std::size_t press_count = 0U;
  for (const auto& step : probe.steps) {
    if (step.action == PlaytestAction::kWait && step.wait_swaps > 0U) {
      wait_deltas.push_back(step.wait_swaps);
    } else if (step.action == PlaytestAction::kCapture) {
      capture_labels.push_back(step.label);
    } else if (step.action == PlaytestAction::kPress) {
      ++press_count;
    }
  }

  REQUIRE(wait_deltas == std::vector<std::uint32_t>{45U, 50U, 50U, 75U, 80U});
  REQUIRE(capture_labels ==
          std::vector<std::string>{"swap_45", "swap_95", "swap_145", "swap_220", "swap_300"});
  CHECK(press_count == 4U);

  // KRN-NEW-05: Verify Emulator::ScopedSharedLifecycleLock + AcquireSubsystemSnapshot serialize
  // concurrent observer snapshots cleanly across Emulator re-initialization / relaunch cycles.
  Emulator emu;
  EmulatorConfig cfg{};
  cfg.gpu_backend = GpuBackendKind::kNull;
  cfg.audio_backend = AudioBackendKind::kNull;
  cfg.input_backend = InputBackendKind::kNull;
  cfg.enable_aot_cache = false;
  cfg.enable_vblank_thread = false;
  cfg.enable_audio_pump = false;
  REQUIRE(emu.Initialize(cfg));

  std::atomic<bool> stop_observer{false};
  std::atomic<std::uint32_t> valid_snapshots{0U};
  std::thread observer([&]() {
    while (!stop_observer.load(std::memory_order_acquire)) {
      const Emulator::ScopedSharedLifecycleLock lock(emu);
      const Emulator::SubsystemSnapshot snap = emu.AcquireSubsystemSnapshot();
      if (snap.memory != nullptr && snap.kernel_state != nullptr &&
          snap.graphics_system != nullptr) {
        (void)snap.memory->IsInitialized();
        (void)snap.kernel_state->ActiveThreadCount();
        (void)snap.graphics_system->swap_count();
        valid_snapshots.fetch_add(1U, std::memory_order_relaxed);
      }
    }
  });

  for (int cycle = 0; cycle < 3; ++cycle) {
    REQUIRE(emu.Initialize(cfg));
  }
  stop_observer.store(true, std::memory_order_release);
  observer.join();
  emu.Shutdown();
  CHECK(valid_snapshots.load(std::memory_order_relaxed) > 0U);
}

TEST_CASE("HwGoldenVerifier passes all 10 clean-room hardware ROM suites and detects tampering",
          "[runtime][playtest][hw_golden][sprint5][sprint10]") {
  const fs::path repo_root =
      fs::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
  const fs::path fixtures_dir = repo_root / "tests" / "hw_fixtures";
  REQUIRE(fs::is_directory(fixtures_dir));

  const auto canonical_ids = HwGoldenVerifier::CanonicalSuiteIds();
  REQUIRE(canonical_ids.size() == 10U);

  // 1. Full 10/10 offline verification across CPU/VMX128, LL/SC+UMA, Xenos eDRAM/MSAA/UCODE/
  //    MemExport/Tess/Cube+Array+LOD, XMA2, and multi-module Kernel DLL/TLS/SEH.
  HwGoldenVerifyOptions opts{};
  opts.fixtures_dir = fixtures_dir;
  const HwGoldenVerifySummary summary = HwGoldenVerifier::Verify(opts);
  INFO(HwGoldenVerifier::FormatTableReport(summary));
  REQUIRE(summary.ok);
  CHECK(summary.passed);
  CHECK(summary.suites_requested == 10U);
  CHECK(summary.suites_passed == 10U);
  CHECK(summary.suites_failed == 0U);
  REQUIRE(summary.suites.size() == 10U);
  for (const auto& s : summary.suites) {
    INFO("Suite: " << s.suite_id << " err=" << s.error_message);
    CHECK(s.ok);
    CHECK(s.passed);
    CHECK(s.checks_total >= 12U);
    CHECK(s.checks_passed == s.checks_total);
    CHECK(s.computed_crc32 != 0U);
    CHECK(s.computed_crc32 == s.expected_crc32);
    if (s.suite_id == "hw_vmx128_d3d_pack" || s.suite_id == "hw_ppc_llsc_mem" ||
        s.suite_id == "hw_krnl_dll_tls_seh") {
      CHECK(s.tier2_aot_parity_checked);
      CHECK(s.tier2_aot_parity_passed);
    } else {
      CHECK_FALSE(s.live_gpu_parity_checked);
    }
  }

  // Verify table & JSON report formatters.
  const std::string table_txt = HwGoldenVerifier::FormatTableReport(summary);
  CHECK(table_txt.find("10/10 suites PASSED") != std::string::npos);
  CHECK(table_txt.find("Tier-2 .xlaot AOT 3/3 PASS") != std::string::npos);
  CHECK(table_txt.find("6 GPU suites (NullGraphicsSystem — GPU draw verification skipped)") !=
        std::string::npos);
  CHECK(table_txt.find("[SKIP-GPU] hw_xenos_edram_alias") != std::string::npos);
  CHECK(table_txt.find("[SKIP-GPU] hw_xenos_memexport_tess") != std::string::npos);
  CHECK(table_txt.find("[SKIP-GPU] hw_xenos_tess_patches") != std::string::npos);
  CHECK(table_txt.find("[SKIP-GPU] hw_xenos_cube_array_resolve") != std::string::npos);
  const std::string json_txt = HwGoldenVerifier::SerializeJsonReport(summary);
  CHECK(json_txt.find(R"("passed": true)") != std::string::npos);
  CHECK(json_txt.find(R"("suites_passed": 10)") != std::string::npos);
  CHECK(json_txt.find(R"("tier2_aot_parity_checked": true)") != std::string::npos);
  CHECK(json_txt.find(R"("tier2_aot_parity_passed": true)") != std::string::npos);

  // 2. Single-suite filter (including Sprint #10 suites 8-10) + unknown suite error handling.
  for (const std::string_view suite_id : {"hw_vmx128_d3d_pack", "hw_xenos_tess_patches",
                                          "hw_xenos_cube_array_resolve", "hw_krnl_dll_tls_seh"}) {
    HwGoldenVerifyOptions single_opts{};
    single_opts.fixtures_dir = fixtures_dir;
    single_opts.suite_filter = std::string(suite_id);
    const HwGoldenVerifySummary single_sum = HwGoldenVerifier::Verify(single_opts);
    REQUIRE(single_sum.ok);
    CHECK(single_sum.passed);
    CHECK(single_sum.suites_requested == 1U);
    CHECK(single_sum.suites_passed == 1U);
  }

  HwGoldenVerifyOptions bad_opts{};
  bad_opts.fixtures_dir = fixtures_dir;
  bad_opts.suite_filter = "hw_nonexistent_suite";
  const HwGoldenVerifySummary bad_sum = HwGoldenVerifier::Verify(bad_opts);
  CHECK_FALSE(bad_sum.ok);
  CHECK_FALSE(bad_sum.passed);

  // 3. Tamper detection: corrupt 1 expected check value in a scratch copy and assert failure.
  const fs::path tamper_dir = fs::temp_directory_path() / "xello_hw_golden_tamper_test";
  std::error_code ec;
  fs::remove_all(tamper_dir, ec);
  fs::create_directories(tamper_dir, ec);
  {
    std::ifstream src(fixtures_dir / "hw_xenos_alu_cube_kill.golden.toml");
    std::string content((std::istreambuf_iterator<char>(src)), std::istreambuf_iterator<char>());
    const std::size_t pos = content.find("expected = \"0x");
    REQUIRE(pos != std::string::npos);
    content[pos + 14U] = (content[pos + 14U] == 'F') ? '0' : 'F';
    std::ofstream dst(tamper_dir / "hw_xenos_alu_cube_kill.golden.toml");
    dst << content;
  }
  HwGoldenVerifyOptions tamper_opts{};
  tamper_opts.fixtures_dir = tamper_dir;
  tamper_opts.suite_filter = "hw_xenos_alu_cube_kill";
  const HwGoldenVerifySummary tamper_sum = HwGoldenVerifier::Verify(tamper_opts);
  CHECK(tamper_sum.ok);
  CHECK_FALSE(tamper_sum.passed);
  CHECK(tamper_sum.suites_failed == 1U);
  REQUIRE(tamper_sum.suites.size() == 1U);
  CHECK_FALSE(tamper_sum.suites[0].failed_checks.empty());
  fs::remove_all(tamper_dir, ec);

  // 4. End-to-end subprocess check on sibling `xello-cli --headless --verify-golden --json`.
  std::uint32_t exe_buf_sz = 0U;
  (void)_NSGetExecutablePath(nullptr, &exe_buf_sz);
  if (exe_buf_sz > 0U) {
    std::string exe_buf(exe_buf_sz, '\0');
    if (_NSGetExecutablePath(exe_buf.data(), &exe_buf_sz) == 0) {
      const fs::path cli_bin = fs::path(exe_buf.c_str()).parent_path() / "xello-cli";
      if (fs::is_regular_file(cli_bin, ec)) {
        const std::string cmd = "\"" + cli_bin.string() +
                                "\" --headless --verify-golden --fixtures-dir \"" +
                                fixtures_dir.string() + "\" --json";
        // NOLINTNEXTLINE(bugprone-command-processor) -- self-invoking xello-cli binary in test
        FILE* pipe = ::popen(cmd.c_str(), "r");
        REQUIRE(pipe != nullptr);
        std::string cli_out;
        std::array<char, 512U> chunk{};
        while (std::fgets(chunk.data(), static_cast<int>(chunk.size()), pipe) != nullptr) {
          cli_out.append(chunk.data());
        }
        const int wait_status = ::pclose(pipe);
        INFO("xello-cli output:\n" << cli_out);
        REQUIRE(WIFEXITED(wait_status));
        CHECK(WEXITSTATUS(wait_status) == 0);
        CHECK(cli_out.find(R"("passed": true)") != std::string::npos);
        CHECK(cli_out.find(R"("suites_passed": 10)") != std::string::npos);
      }
    }
  }
}

// ============================================================================
// 11. Sprint #7 Track 4: menu_to_gameplay Template, Diagnostics & Edge Delivery
// ============================================================================

TEST_CASE("menu_to_gameplay.playtest.toml parses multi-stage menu-to-gameplay progression",
          "[runtime][playtest][toml][sprint7]") {
  const fs::path template_path = fs::path(__FILE__).parent_path().parent_path().parent_path() /
                                 "playtest" / "templates" / "menu_to_gameplay.playtest.toml";
  const PlaytestScriptLoadResult loaded = PlaytestScript::LoadFromFile(template_path);
  INFO("error=" << loaded.error_message);
  REQUIRE(loaded.ok);
  REQUIRE(loaded.script != nullptr);

  const PlaytestScript& script = *loaded.script;
  CHECK(script.name == "menu_to_gameplay");
  CHECK(script.default_max_ms == 60000U);
  CHECK(script.sample_interval_ms == 4U);

  std::vector<std::uint32_t> cumulative_wait_swaps;
  std::vector<std::string> capture_labels;
  std::vector<std::uint16_t> press_masks;
  std::size_t analog_steps = 0U;
  std::size_t visual_asserts = 0U;
  std::size_t perf_asserts = 0U;
  std::uint32_t running_swaps = 0U;

  for (const PlaytestStep& step : script.steps) {
    if (step.action == PlaytestAction::kWait && step.wait_swaps > 0U) {
      running_swaps += step.wait_swaps;
      cumulative_wait_swaps.push_back(running_swaps);
    } else if (step.action == PlaytestAction::kCapture) {
      capture_labels.push_back(step.label);
    } else if (step.action == PlaytestAction::kPress) {
      press_masks.push_back(step.button_mask);
      CHECK(step.duration_ms > 0U);
      CHECK(step.release_after_ms > 0U);
    } else if (step.action == PlaytestAction::kAnalog) {
      ++analog_steps;
      CHECK(step.ly.has_value());
      CHECK(step.rt.has_value());
    } else if (step.action == PlaytestAction::kAssertVisual) {
      ++visual_asserts;
      CHECK(step.max_tile_seam_score.has_value());
      CHECK(step.max_magenta_ratio.has_value());
    } else if (step.action == PlaytestAction::kAssertPerf) {
      ++perf_asserts;
      CHECK(step.max_audio_underruns == 0U);
      CHECK(step.max_rss_mib.has_value());
    }
  }

  REQUIRE(cumulative_wait_swaps ==
          std::vector<std::uint32_t>{45U, 120U, 240U, 320U, 420U, 560U, 564U});
  REQUIRE(capture_labels == std::vector<std::string>{"swap_45", "swap_120", "swap_240", "swap_320",
                                                     "swap_420", "swap_560", "early_gameplay"});
  REQUIRE(press_masks ==
          std::vector<std::uint16_t>{xello::hid::xinput_button_start, xello::hid::xinput_button_a,
                                     xello::hid::xinput_button_start, xello::hid::xinput_button_a,
                                     xello::hid::xinput_button_a});
  CHECK(analog_steps == 1U);
  CHECK(visual_asserts == 7U);
  CHECK(perf_asserts == 1U);
}

TEST_CASE("PlaytestHarness classifies compatibility tiers and serializes diagnostics JSON",
          "[runtime][playtest][diagnostics][sprint7]") {
  const auto make_frame = [](std::size_t step_idx, std::string label, double non_black,
                             bool has_prev, double mad, std::uint32_t colors_5bit,
                             double edge) -> PlaytestCapturedFrame {
    PlaytestCapturedFrame f{};
    f.capture_index = step_idx + 1U;
    f.step_index = step_idx;
    f.label = std::move(label);
    f.source = "metal4_readback";
    f.metrics.width = 1280U;
    f.metrics.height = 720U;
    f.metrics.non_black_ratio = non_black;
    f.metrics.has_prev_comparison = has_prev;
    f.metrics.frame_diff_mad = mad;
    f.metrics.unique_colors_5bit = colors_5bit;
    f.metrics.edge_energy = edge;
    return f;
  };

  const auto make_step = [](std::size_t step_idx, PlaytestAction action, std::uint64_t swaps_start,
                            std::uint64_t swaps_end) -> PlaytestStepRecord {
    PlaytestStepRecord s{};
    s.step_index = step_idx;
    s.action = action;
    s.swaps_at_start = swaps_start;
    s.swaps_at_end = swaps_end;
    return s;
  };

  // 1. None: boot failure, crash, 0 swaps, all-black frames, or unimplemented ordinal.
  {
    PlaytestReport rep{};
    rep.boot.ok = false;
    CHECK(PlaytestHarness::ClassifyCompatibilityTier(rep) == CompatibilityTier::kNone);
    CHECK(ToString(CompatibilityTier::kNone) == "none");

    rep.boot.ok = true;
    rep.boot.swaps = 150U;
    rep.frames.push_back(make_frame(0U, "black_fade", 0.0, false, 0.0, 1U, 0.0));
    CHECK(PlaytestHarness::ClassifyCompatibilityTier(rep) == CompatibilityTier::kNone);

    rep.frames.front().metrics.non_black_ratio = 0.40;
    rep.boot.crashed = true;
    CHECK(PlaytestHarness::ClassifyCompatibilityTier(rep) == CompatibilityTier::kNone);

    rep.boot.crashed = false;
    rep.boot.unimplemented_ordinals.push_back(UnimplementedOrdinalStat{
        .library = "xam.xex", .ordinal = 999U, .name = "XamFakeStub", .hit_count = 3U});
    CHECK(PlaytestHarness::ClassifyCompatibilityTier(rep) == CompatibilityTier::kNone);
  }

  // 2. Booting: non-black swaps with 0 faults and 0 unimpl ordinals, but no menu inputs or stalled.
  {
    PlaytestReport rep{};
    rep.boot.ok = true;
    rep.boot.swaps = 105U;
    rep.gpu.swaps_committed = 105U;
    rep.gpu.draws_executed = 800U;
    rep.frames.push_back(make_frame(1U, "swap_45", 0.25, false, 0.0, 24U, 0.02));
    CHECK(PlaytestHarness::ClassifyCompatibilityTier(rep) == CompatibilityTier::kBooting);
    CHECK(ToString(CompatibilityTier::kBooting) == "booting");

    // Adding inputs that stall at swap=105 for > 3000 ms stays at Booting (never false Menus).
    rep.steps.push_back(make_step(2U, PlaytestAction::kPress, 45U, 50U));
    rep.steps.push_back(make_step(4U, PlaytestAction::kPress, 105U, 105U));
    rep.frames.push_back(make_frame(3U, "swap_120", 0.30, true, 0.12, 30U, 0.02));
    rep.diagnostics.swap_timeline = {
        PlaytestSwapTimelinePoint{.step_index = 0U,
                                  .step_label = "wait_45",
                                  .elapsed_ms = 2000.0,
                                  .swaps = 45U,
                                  .draws = 300U,
                                  .resolves = 45U,
                                  .tier_a = 45U,
                                  .tier_b = 0U},
        PlaytestSwapTimelinePoint{.step_index = 3U,
                                  .step_label = "wait_120",
                                  .elapsed_ms = 8000.0,
                                  .swaps = 105U,
                                  .draws = 800U,
                                  .resolves = 105U,
                                  .tier_a = 105U,
                                  .tier_b = 0U},
        PlaytestSwapTimelinePoint{.step_index = 5U,
                                  .step_label = "wait_240",
                                  .elapsed_ms = 16000.0,
                                  .swaps = 105U,
                                  .draws = 800U,
                                  .resolves = 105U,
                                  .tier_a = 105U,
                                  .tier_b = 0U},
    };
    CHECK(PlaytestHarness::ClassifyCompatibilityTier(rep) == CompatibilityTier::kBooting);
  }

  // 3. Menus: responsive multi-input progression with visual transitions, 0 stalls, 2D GPU counts.
  PlaytestReport menus_rep{};
  menus_rep.boot.ok = true;
  menus_rep.boot.swaps = 240U;
  menus_rep.gpu.swaps_committed = 240U;
  menus_rep.gpu.draws_executed = 180U;
  menus_rep.gpu.resolves_executed = 240U;
  menus_rep.gpu.shader_compiles = 6U;
  menus_rep.gpu.tier_a_passes = 240U;
  menus_rep.steps = {
      make_step(0U, PlaytestAction::kWait, 0U, 45U),
      make_step(1U, PlaytestAction::kCapture, 45U, 45U),
      make_step(2U, PlaytestAction::kPress, 45U, 52U),
      make_step(3U, PlaytestAction::kWait, 52U, 120U),
      make_step(4U, PlaytestAction::kCapture, 120U, 120U),
      make_step(5U, PlaytestAction::kPress, 120U, 128U),
      make_step(6U, PlaytestAction::kWait, 128U, 240U),
      make_step(7U, PlaytestAction::kCapture, 240U, 240U),
  };
  menus_rep.frames = {
      make_frame(1U, "swap_45", 0.20, false, 0.0, 20U, 0.02),
      make_frame(4U, "swap_120", 0.35, true, 0.14, 48U, 0.03),
      make_frame(7U, "swap_240", 0.55, true, 0.22, 64U, 0.04),
  };
  CHECK(PlaytestHarness::ClassifyCompatibilityTier(menus_rep) == CompatibilityTier::kMenus);
  CHECK(ToString(CompatibilityTier::kMenus) == "menus");

  // 4. In-Game: Menus + >=3 responsive inputs + analog probe + rich 3D visual & GPU complexity.
  PlaytestReport ingame_rep = menus_rep;
  ingame_rep.boot.swaps = 564U;
  ingame_rep.gpu.swaps_committed = 564U;
  ingame_rep.gpu.draws_executed = 18500U;
  ingame_rep.gpu.resolves_executed = 564U;
  ingame_rep.gpu.shader_compiles = 64U;
  ingame_rep.gpu.pipeline_compiles = 96U;
  ingame_rep.gpu.tier_a_passes = 520U;
  ingame_rep.gpu.tier_b_passes = 44U;
  ingame_rep.steps.push_back(make_step(8U, PlaytestAction::kAnalog, 560U, 564U));
  ingame_rep.frames.push_back(make_frame(9U, "early_gameplay", 0.85, true, 0.18, 180U, 0.06));
  CHECK(PlaytestHarness::ClassifyCompatibilityTier(ingame_rep) == CompatibilityTier::kInGame);
  CHECK(ToString(CompatibilityTier::kInGame) == "in_game");

  // 5. Verify complete "diagnostics" JSON serialization payload.
  ingame_rep.diagnostics.compatibility_tier = CompatibilityTier::kInGame;
  ingame_rep.diagnostics.hle_calls_total = 420000U;
  ingame_rep.diagnostics.unimplemented_ordinals_hit = 0U;
  ingame_rep.diagnostics.active_thread_count = 1U;
  ingame_rep.diagnostics.stalled = false;
  ingame_rep.diagnostics.stall_swap = 0U;
  ingame_rep.diagnostics.stall_since_ms = 0.0;
  ingame_rep.diagnostics.active_threads.push_back(PlaytestActiveThreadInfo{
      .thread_id = 16U,
      .name = "main_thread",
      .state = "running",
      .start_address = 0x82001000U,
      .last_pc = 0x82001234U,
  });
  ingame_rep.diagnostics.swap_timeline.push_back(PlaytestSwapTimelinePoint{
      .step_index = 8U,
      .step_label = "gameplay_stick_trigger_probe",
      .elapsed_ms = 14250.50,
      .swaps = 564U,
      .draws = 18500U,
      .resolves = 564U,
      .tier_a = 520U,
      .tier_b = 44U,
  });

  const std::string json = PlaytestHarness::SerializeReportJson(ingame_rep);
  CHECK(json.find(R"("diagnostics": {)") != std::string::npos);
  CHECK(json.find(R"("compatibility_tier": "in_game")") != std::string::npos);
  CHECK(json.find(R"("hle_calls_total": 420000)") != std::string::npos);
  CHECK(json.find(R"("unimplemented_ordinals_hit": 0)") != std::string::npos);
  CHECK(json.find(R"("active_thread_count": 1)") != std::string::npos);
  CHECK(json.find(R"("stalled": false)") != std::string::npos);
  CHECK(json.find(R"("active_threads": [)") != std::string::npos);
  CHECK(json.find(R"("thread_id": 16)") != std::string::npos);
  CHECK(json.find(R"("name": "main_thread")") != std::string::npos);
  CHECK(json.find(R"("state": "running")") != std::string::npos);
  CHECK(json.find(R"("start_address": "0x82001000")") != std::string::npos);
  CHECK(json.find(R"("last_pc": "0x82001234")") != std::string::npos);
  CHECK(json.find(R"("swap_timeline": [)") != std::string::npos);
  CHECK(json.find(R"("step_label": "gameplay_stick_trigger_probe")") != std::string::npos);
  CHECK(json.find(R"("elapsed_ms": 14250.50)") != std::string::npos);
  CHECK(json.find(R"("swaps": 564)") != std::string::npos);
  CHECK(json.find(R"("draws": 18500)") != std::string::npos);
  CHECK(json.find(R"("resolves": 564)") != std::string::npos);
  CHECK(json.find(R"("tier_a": 520)") != std::string::npos);
  CHECK(json.find(R"("tier_b": 44)") != std::string::npos);
}

TEST_CASE("PlaytestHarness populates live diagnostics and delivers overlapping hold->press edges",
          "[runtime][playtest][diagnostics][sprint7]") {
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s7_playtest_diag_edge_test";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);
  fs::create_directories(scratch_root, ec);

  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = false;
  emu_cfg.enable_audio_pump = false;

  // Part A: Live interactive guest verifies swap_timeline, active_threads snapshot, HLE counters,
  // compatibility_tier == kMenus, and on-disk playtest_report.json diagnostics payload.
  {
    const std::vector<std::byte> xex = BuildInteractivePlaytestGuestXex2();
    const auto loaded = PlaytestScript::LoadFromString(R"(
name = "diag_menu_check"
default_max_ms = 3000
sample_interval_ms = 4

[[steps]]
action = "wait"
label = "boot_wait"
duration_ms = 800
wait_swaps = 4

[[steps]]
action = "capture"
label = "splash"

[[steps]]
action = "press"
label = "press_start"
button = "START"
duration_ms = 60
release_after_ms = 40

[[steps]]
action = "wait"
label = "wait_after_start"
duration_ms = 600
wait_swaps = 3

[[steps]]
action = "capture"
label = "title_menu"

[[steps]]
action = "press"
label = "press_a"
button = "A"
duration_ms = 60
release_after_ms = 40

[[steps]]
action = "wait"
label = "wait_after_a"
duration_ms = 600
wait_swaps = 3

[[steps]]
action = "capture"
label = "main_menu"
)");
    REQUIRE(loaded.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "diag_run";
    run_cfg.max_ms = 3000U;
    run_cfg.emit_auto_issues = false;

    const PlaytestReport rep =
        PlaytestHarness::RunXexBuffer("diag_guest.xex", xex, emu_cfg, *loaded.script, run_cfg);
    INFO("summary=" << rep.summary);
    REQUIRE(rep.boot.ok);
    REQUIRE(rep.passed);
    CHECK(rep.diagnostics.hle_calls_total > 0U);
    CHECK(rep.diagnostics.unimplemented_ordinals_hit == 0U);
    CHECK_FALSE(rep.diagnostics.stalled);
    CHECK(rep.diagnostics.swap_timeline.size() == rep.steps.size());
    REQUIRE(!rep.diagnostics.swap_timeline.empty());
    for (std::size_t i = 1U; i < rep.diagnostics.swap_timeline.size(); ++i) {
      CHECK(rep.diagnostics.swap_timeline[i].elapsed_ms >=
            rep.diagnostics.swap_timeline[i - 1U].elapsed_ms);
      CHECK(rep.diagnostics.swap_timeline[i].swaps >= rep.diagnostics.swap_timeline[i - 1U].swaps);
    }
    CHECK(rep.diagnostics.swap_timeline.back().swaps >= 10U);
    CHECK(rep.diagnostics.active_thread_count >= 1U);
    REQUIRE(!rep.diagnostics.active_threads.empty());
    CHECK(rep.diagnostics.active_threads.front().thread_id >= 16U);
    CHECK_FALSE(rep.diagnostics.active_threads.front().name.empty());
    CHECK(rep.diagnostics.active_threads.front().start_address == k_pt_main_va);
    CHECK(rep.diagnostics.active_threads.front().last_pc >= k_pt_img_base);
    CHECK(rep.diagnostics.compatibility_tier == CompatibilityTier::kMenus);

    REQUIRE(!rep.report_json_path.empty());
    std::ifstream in(rep.report_json_path);
    const std::string json_disk((std::istreambuf_iterator<char>(in)),
                                std::istreambuf_iterator<char>());
    CHECK(json_disk.find(R"("diagnostics": {)") != std::string::npos);
    CHECK(json_disk.find(R"("compatibility_tier": "menus")") != std::string::npos);
    CHECK(json_disk.find(R"("swap_timeline": [)") != std::string::npos);
    CHECK(json_disk.find(R"("active_threads": [)") != std::string::npos);
  }

  // Part B: Verify `hold A` followed immediately by `press A` delivers BOTH two rising edges on
  // `XamInputGetState` (0->A, then release->re-press 0->A) AND two VK_PAD_A KEYDOWN + two KEYUP
  // events via `XamInputGetKeystrokeEx` without dropping the overlapping press edge.
  {
    const std::vector<SynthImport> imports = {
        {.library = "xam.xex", .ordinal = 0x0191U},       // 0: XamInputGetState
        {.library = "xam.xex", .ordinal = 0x0198U},       // 1: XamInputGetKeystrokeEx
        {.library = "xboxkrnl.exe", .ordinal = 0x005AU},  // 2: KeDelayExecutionThread
        {.library = "xboxkrnl.exe", .ordinal = 0x001AU},  // 3: ExTerminateTitleProcess
    };
    const auto thunk = [](std::size_t idx) -> std::uint32_t {
      return k_pt_img_base + 0x2000U + static_cast<std::uint32_t>(idx * 16U);
    };

    constexpr std::uint32_t k_user_idx_va = k_pt_data_va + 0x040U;
    constexpr std::uint32_t k_ks_buf_va = k_pt_data_va + 0x048U;

    PpcAsm m{.base_va = k_pt_main_va, .words = {}};
    m.Emit(PpcMflr(0U));
    m.Emit(PpcStdu(1U, 1U, -0x80));
    m.Emit(PpcStd(0U, 1U, 0x70));
    // r24 = prev A-button state (0 or 1), r25 = state rising-edge count,
    // r26 = VK_PAD_A keydown count, r27 = VK_PAD_A keyup count.
    m.Emit(PpcAddi(24U, 0U, 0));
    m.Emit(PpcAddi(25U, 0U, 0));
    m.Emit(PpcAddi(26U, 0U, 0));
    m.Emit(PpcAddi(27U, 0U, 0));

    const std::uint32_t poll_pc = m.Pc();

    // 1) Poll XamInputGetState(0, 0, &input_state) and detect 0 -> 1 rising edges on A (0x1000).
    m.Emit(PpcAddi(3U, 0U, 0));
    m.Emit(PpcAddi(4U, 0U, 0));
    m.LoadU32(5U, k_pt_input_state_va);
    m.Call(thunk(0U));
    m.Emit(PpcCmpwi(3U, 0));
    const std::size_t br_state_fail = m.words.size();
    m.Emit(0U);

    m.LoadU32(10U, k_pt_input_state_va);
    m.Emit(PpcLhz(11U, 10U, 4));
    m.Emit(PpcAndiDot(11U, 11U, xello::hid::xinput_button_a));
    const std::size_t br_a_not_pressed = m.words.size();
    m.Emit(0U);

    // A is currently pressed: increment r25 iff prev (r24) == 0, then set r24 = 1.
    m.Emit(PpcCmpwi(24U, 0));
    const std::size_t br_already_pressed = m.words.size();
    m.Emit(0U);
    m.Emit(PpcAddi(25U, 25U, 1));
    const std::uint32_t set_prev_one_pc = m.Pc();
    m.words[br_already_pressed] =
        PpcBne(k_pt_main_va + static_cast<std::uint32_t>(br_already_pressed * 4U), set_prev_one_pc);
    m.Emit(PpcAddi(24U, 0U, 1));
    const std::size_t br_after_state = m.words.size();
    m.Emit(0U);

    const std::uint32_t a_released_pc = m.Pc();
    m.words[br_a_not_pressed] =
        PpcBeq(k_pt_main_va + static_cast<std::uint32_t>(br_a_not_pressed * 4U), a_released_pc);
    m.Emit(PpcAddi(24U, 0U, 0));

    // 2) Drain all queued keystrokes via XamInputGetKeystrokeEx and count VK_PAD_A (0x5800) edges.
    const std::uint32_t ks_loop_pc = m.Pc();
    m.words[br_state_fail] =
        PpcBne(k_pt_main_va + static_cast<std::uint32_t>(br_state_fail * 4U), ks_loop_pc);
    m.words[br_after_state] =
        PpcB(k_pt_main_va + static_cast<std::uint32_t>(br_after_state * 4U), ks_loop_pc);

    m.LoadU32(10U, k_user_idx_va);
    m.Emit(PpcAddi(11U, 0U, 0xFF));
    m.Emit(PpcStw(11U, 10U, 0));
    m.LoadU32(3U, k_user_idx_va);
    m.Emit(PpcAddi(4U, 0U, 0));
    m.LoadU32(5U, k_ks_buf_va);
    m.Call(thunk(1U));
    m.Emit(PpcCmpwi(3U, 0));
    const std::size_t br_ks_empty = m.words.size();
    m.Emit(0U);

    m.LoadU32(10U, k_ks_buf_va);
    m.Emit(PpcLhz(11U, 10U, 0));
    m.Emit(PpcCmpwi(11U, static_cast<std::int16_t>(xello::hid::xinput_vk_pad_a)));
    const std::size_t br_not_vk_a = m.words.size();
    m.Emit(0U);

    m.Emit(PpcLhz(12U, 10U, 4));
    m.Emit(PpcAndiDot(13U, 12U, xello::hid::xinput_keystroke_keydown));
    const std::size_t br_not_kd = m.words.size();
    m.Emit(0U);
    m.Emit(PpcAddi(26U, 26U, 1));
    const std::uint32_t check_ku_pc = m.Pc();
    m.words[br_not_kd] =
        PpcBeq(k_pt_main_va + static_cast<std::uint32_t>(br_not_kd * 4U), check_ku_pc);

    m.Emit(PpcAndiDot(13U, 12U, xello::hid::xinput_keystroke_keyup));
    const std::size_t br_not_ku = m.words.size();
    m.Emit(0U);
    m.Emit(PpcAddi(27U, 27U, 1));
    const std::uint32_t ks_next_pc = m.Pc();
    m.words[br_not_vk_a] =
        PpcBne(k_pt_main_va + static_cast<std::uint32_t>(br_not_vk_a * 4U), ks_next_pc);
    m.words[br_not_ku] =
        PpcBeq(k_pt_main_va + static_cast<std::uint32_t>(br_not_ku * 4U), ks_next_pc);
    m.Emit(PpcB(m.Pc(), ks_loop_pc));

    // 3) Exit cleanly with 0x00020202 once >=2 rising edges, >=2 keydowns, >=2 keyups observed.
    const std::uint32_t check_done_pc = m.Pc();
    m.words[br_ks_empty] =
        PpcBne(k_pt_main_va + static_cast<std::uint32_t>(br_ks_empty * 4U), check_done_pc);

    m.Emit(PpcCmpwi(25U, 1));
    const std::size_t br_need_edges = m.words.size();
    m.Emit(0U);
    m.Emit(PpcCmpwi(26U, 1));
    const std::size_t br_need_kd = m.words.size();
    m.Emit(0U);
    m.Emit(PpcCmpwi(27U, 1));
    const std::size_t br_need_ku = m.words.size();
    m.Emit(0U);

    m.LoadU32(3U, 0x00020202U);
    m.Call(thunk(3U));
    m.Emit(0x4E800020U);  // blr

    const std::uint32_t sleep_pc = m.Pc();
    m.words[br_need_edges] =
        PpcBle(k_pt_main_va + static_cast<std::uint32_t>(br_need_edges * 4U), sleep_pc);
    m.words[br_need_kd] =
        PpcBle(k_pt_main_va + static_cast<std::uint32_t>(br_need_kd * 4U), sleep_pc);
    m.words[br_need_ku] =
        PpcBle(k_pt_main_va + static_cast<std::uint32_t>(br_need_ku * 4U), sleep_pc);

    m.Emit(PpcAddi(3U, 0U, 0));
    m.Emit(PpcAddi(4U, 0U, 0));
    m.LoadU32(5U, k_pt_delay_va);
    m.Call(thunk(2U));
    m.Emit(PpcB(m.Pc(), poll_pc));

    std::vector<std::byte> pe(k_pt_img_size, std::byte{0});
    auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());
    for (std::size_t i = 0U; i < m.words.size(); ++i) {
      StoreBigEndian<std::uint32_t>(pe_u8 + k_pt_main_rva + (i * 4U), m.words[i]);
    }
    StoreBigEndian<std::int64_t>(pe_u8 + (k_pt_delay_va - k_pt_img_base), -10000LL);  // 1 ms

    StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
    constexpr std::uint32_t k_pe_off = 0x80U;
    StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
    StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
    StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);
    const std::size_t opt_off = k_pe_off + 24U;
    StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_pt_main_rva);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_pt_img_base);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_pt_img_size);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
    StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, 8U);

    const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                               std::uint32_t sz, std::uint32_t chars) {
      std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
      std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()),
                  std::min<std::size_t>(name.size(), 8U), s);
      StoreLittleEndian<std::uint32_t>(s + 8U, sz);
      StoreLittleEndian<std::uint32_t>(s + 12U, va);
      StoreLittleEndian<std::uint32_t>(s + 16U, sz);
      StoreLittleEndian<std::uint32_t>(s + 20U, va);
      StoreLittleEndian<std::uint32_t>(s + 36U, chars);
    };
    write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
    write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
    write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);
    write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);
    StoreBigEndian<std::uint32_t>(pe_u8 + 0x5000U, k_pt_main_va);
    StoreBigEndian<std::uint32_t>(
        pe_u8 + 0x5004U,
        1U | ((static_cast<std::uint32_t>(m.words.size()) & 0x3FFFFFU) << 8U) | (1U << 30U));

    std::vector<std::string> unique_libs;
    const auto get_lib_idx = [&](const std::string& lib) -> std::uint16_t {
      for (std::size_t i = 0U; i < unique_libs.size(); ++i) {
        if (unique_libs[i] == lib) {
          return static_cast<std::uint16_t>(i);
        }
      }
      unique_libs.push_back(lib);
      return static_cast<std::uint16_t>(unique_libs.size() - 1U);
    };
    std::vector<std::vector<std::uint32_t>> records_by_lib;
    std::uint32_t next_iat_rva = 0x3000U;
    std::uint32_t next_thunk_rva = 0x2000U;
    for (const SynthImport& imp : imports) {
      const std::uint16_t lib_idx = get_lib_idx(imp.library);
      if (records_by_lib.size() <= lib_idx) {
        records_by_lib.resize(static_cast<std::size_t>(lib_idx) + 1U);
      }
      StoreBigEndian<std::uint32_t>(
          pe_u8 + next_iat_rva,
          (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
      StoreBigEndian<std::uint32_t>(
          pe_u8 + next_thunk_rva,
          (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
      records_by_lib[lib_idx].push_back(k_pt_img_base + next_iat_rva);
      records_by_lib[lib_idx].push_back(k_pt_img_base + next_thunk_rva);
      next_iat_rva += 4U;
      next_thunk_rva += 16U;
    }

    std::vector<std::byte> xex;
    const auto append_zeros = [&](std::size_t n) -> std::size_t {
      const std::size_t off = xex.size();
      xex.resize(off + n, std::byte{0});
      return off;
    };
    const auto align_hdr = [&](std::size_t align) {
      xex.resize(AlignUp<std::size_t>(xex.size(), align), std::byte{0});
    };
    constexpr std::uint32_t k_opt_count = 7U;
    (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
    std::vector<Xex2OptHeader> opts;
    const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
      opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
    };
    align_hdr(4U);
    const auto fmt_off = static_cast<std::uint32_t>(xex.size());
    (void)append_zeros(8U);
    StoreBigEndian<std::uint32_t>(xex.data() + fmt_off + 0U, 8U);
    StoreBigEndian<std::uint16_t>(xex.data() + fmt_off + 4U,
                                  static_cast<std::uint16_t>(Xex2EncryptionType::kNotEncrypted));
    StoreBigEndian<std::uint16_t>(xex.data() + fmt_off + 6U,
                                  static_cast<std::uint16_t>(Xex2CompressionType::kNone));
    add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);
    add_opt(Xex2OptHeaderKey::kEntryPoint, k_pt_main_va);
    add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_pt_img_base);
    add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x20000U);

    align_hdr(4U);
    const auto exec_off = static_cast<std::uint32_t>(xex.size());
    (void)append_zeros(sizeof(Xex2RawExecutionInfo));
    const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
    StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x00U, k_pt_media_id);
    StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x04U, ver_raw);
    StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x08U, ver_raw);
    StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x0CU, k_pt_title_id);
    StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x14U, k_pt_title_id);
    add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

    align_hdr(4U);
    const auto pe_name_off = static_cast<std::uint32_t>(xex.size());
    constexpr std::string_view pe_name = "xello_edge_probe.exe";
    const auto pe_name_sz =
        AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + pe_name.size() + 1U), 4U);
    (void)append_zeros(pe_name_sz);
    StoreBigEndian<std::uint32_t>(xex.data() + pe_name_off, pe_name_sz);
    std::memcpy(xex.data() + pe_name_off + 4U, pe_name.data(), pe_name.size());
    add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

    align_hdr(4U);
    const auto imp_off = static_cast<std::uint32_t>(xex.size());
    std::vector<std::byte> str_tbl;
    for (const std::string& lib : unique_libs) {
      const std::size_t off = str_tbl.size();
      str_tbl.resize(off + AlignUp<std::size_t>(lib.size() + 1U, 4U), std::byte{0});
      std::memcpy(str_tbl.data() + off, lib.c_str(), lib.size() + 1U);
    }
    std::vector<std::byte> lib_entries;
    for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
      const auto& recs = records_by_lib[li];
      const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
      const std::size_t off = lib_entries.size();
      lib_entries.resize(off + entry_sz, std::byte{0});
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U,
                                    static_cast<std::uint32_t>(li));
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, ver_raw);
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, ver_raw);
      StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x24U,
                                    static_cast<std::uint16_t>(li));
      StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x26U,
                                    static_cast<std::uint16_t>(recs.size()));
      for (std::size_t r = 0U; r < recs.size(); ++r) {
        StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x28U + (r * 4U), recs[r]);
      }
    }
    const auto imp_total = static_cast<std::uint32_t>(12U + str_tbl.size() + lib_entries.size());
    (void)append_zeros(imp_total);
    StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 0U, imp_total);
    StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 4U,
                                  static_cast<std::uint32_t>(str_tbl.size()));
    StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 8U,
                                  static_cast<std::uint32_t>(unique_libs.size()));
    std::memcpy(xex.data() + imp_off + 12U, str_tbl.data(), str_tbl.size());
    std::memcpy(xex.data() + imp_off + 12U + str_tbl.size(), lib_entries.data(),
                lib_entries.size());
    add_opt(Xex2OptHeaderKey::kImportLibraries, imp_off);

    align_hdr(16U);
    const auto sec_off = static_cast<std::uint32_t>(xex.size());
    (void)append_zeros(sizeof(Xex2RawSecurityInfo));
    StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
    StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x004U, k_pt_img_size);
    StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x10CU,
                                  static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
    StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x110U, k_pt_img_base);
    StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x128U,
                                  static_cast<std::uint32_t>(unique_libs.size()));
    StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x178U, 0xFFFFFFFFU);
    StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x17CU, 0x000000FFU);

    align_hdr(0x100U);
    const auto pe_data_offset = static_cast<std::uint32_t>(xex.size());
    StoreBigEndian<std::uint32_t>(xex.data() + 0x00U, kXex2Magic);
    StoreBigEndian<std::uint32_t>(
        xex.data() + 0x04U,
        static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kUserMode));
    StoreBigEndian<std::uint32_t>(xex.data() + 0x08U, pe_data_offset);
    StoreBigEndian<std::uint32_t>(xex.data() + 0x10U, sec_off);
    StoreBigEndian<std::uint32_t>(xex.data() + 0x14U, k_opt_count);
    for (std::size_t i = 0U; i < opts.size(); ++i) {
      const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
      StoreBigEndian<std::uint32_t>(xex.data() + off + 0U, opts[i].key);
      StoreBigEndian<std::uint32_t>(xex.data() + off + 4U, opts[i].value);
    }
    xex.insert(xex.end(), pe.begin(), pe.end());

    const auto edge_script = PlaytestScript::LoadFromString(R"(
name = "hold_then_press_edge_probe"
default_max_ms = 2000
sample_interval_ms = 4

[[steps]]
action = "wait"
label = "boot_wait"
duration_ms = 30

[[steps]]
action = "hold"
label = "hold_a"
button = "A"
duration_ms = 40

[[steps]]
action = "press"
label = "press_a_while_held"
button = "A"
duration_ms = 40
release_after_ms = 60

[[steps]]
action = "wait"
label = "settle"
duration_ms = 200
)");
    REQUIRE(edge_script.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "edge_run";
    run_cfg.max_ms = 2000U;
    run_cfg.emit_auto_issues = false;

    const PlaytestReport rep =
        PlaytestHarness::RunXexBuffer("edge_probe.xex", xex, emu_cfg, *edge_script.script, run_cfg);
    REQUIRE(rep.boot.ok);
    CHECK_FALSE(rep.boot.crashed);
    CHECK(rep.boot.stop_reason == "title_terminated");
    CHECK(rep.boot.exit_code == 0x00020202U);
    CHECK(fs::is_directory(run_cfg.output_dir / "content"));
  }

  fs::remove_all(scratch_root, ec);
}

TEST_CASE(
    "HwGoldenVerifier enforces Tier-2 .xlaot AOT parity & real Metal 4.1 PM4 gating across all 6 "
    "GPU suites",
    "[runtime][playtest][hw_golden][sprint7][sprint10]") {
  const fs::path repo_root =
      fs::path(__FILE__).parent_path().parent_path().parent_path().parent_path();
  const fs::path fixtures_dir = repo_root / "tests" / "hw_fixtures";
  REQUIRE(fs::is_directory(fixtures_dir));

  const bool has_live_metal4 = xello::gpu::metal4::ProbeMetal4Capabilities().MeetsMinimumFloor();
  constexpr std::array<std::string_view, 6U> k_gpu_suites = {
      "hw_xenos_edram_alias",    "hw_xenos_msaa_centroid", "hw_xenos_alu_cube_kill",
      "hw_xenos_memexport_tess", "hw_xenos_tess_patches",  "hw_xenos_cube_array_resolve",
  };

  // 1. Optional live GPU mode (try_live_metal4=true, require_live_metal4=false):
  //    Passes 10/10 in both host Metal 4.1 (checking all 6 GPU suites live) and offline sandboxed
  //    CI (cleanly skipping live GPU parity without fabricating fake Metal results).
  HwGoldenVerifyOptions opt_gpu{};
  opt_gpu.fixtures_dir = fixtures_dir;
  opt_gpu.try_live_metal4 = true;
  opt_gpu.require_live_metal4 = false;
  const HwGoldenVerifySummary opt_summary = HwGoldenVerifier::Verify(opt_gpu);
  INFO(HwGoldenVerifier::FormatTableReport(opt_summary));
  REQUIRE(opt_summary.ok);
  CHECK(opt_summary.passed);
  CHECK(opt_summary.suites_passed == 10U);
  for (const auto& s : opt_summary.suites) {
    if (s.suite_id == "hw_vmx128_d3d_pack" || s.suite_id == "hw_ppc_llsc_mem" ||
        s.suite_id == "hw_krnl_dll_tls_seh") {
      CHECK(s.tier2_aot_parity_checked);
      CHECK(s.tier2_aot_parity_passed);
    } else if (std::ranges::find(k_gpu_suites, s.suite_id) != k_gpu_suites.end()) {
      CHECK(s.live_gpu_parity_checked == has_live_metal4);
      CHECK(s.live_gpu_parity_passed);
      if (has_live_metal4) {
        CHECK(s.live_gpu_crc32 != 0U);
      }
    }
  }

  // 2. Strict live GPU mode (try_live_metal4=true, require_live_metal4=true):
  //    On live Apple9 + Metal 4.1 hardware, all 6 GPU suites must execute real PM4 command buffers
  //    against Metal4GraphicsSystem and produce non-zero resolved CRCs. In sandboxed CI without a
  //    GPU, all 6 GPU suites must fail explicitly (never fake a Metal pass).
  for (const std::string_view suite_id : k_gpu_suites) {
    HwGoldenVerifyOptions req_gpu{};
    req_gpu.fixtures_dir = fixtures_dir;
    req_gpu.suite_filter = std::string(suite_id);
    req_gpu.try_live_metal4 = true;
    req_gpu.require_live_metal4 = true;
    const HwGoldenVerifySummary req_sum = HwGoldenVerifier::Verify(req_gpu);
    REQUIRE(req_sum.ok);
    REQUIRE(req_sum.suites.size() == 1U);
    const auto& s = req_sum.suites[0];
    INFO("Strict Metal4 Suite=" << s.suite_id << " err=" << s.error_message);
    CHECK(s.live_gpu_parity_checked);
    if (has_live_metal4) {
      CHECK(req_sum.passed);
      CHECK(s.passed);
      CHECK(s.live_gpu_parity_passed);
      CHECK(s.live_gpu_crc32 != 0U);
      const std::string json = HwGoldenVerifier::SerializeJsonReport(req_sum);
      CHECK(json.find(R"("live_gpu_crc32": "0x)") != std::string::npos);
    } else {
      CHECK_FALSE(req_sum.passed);
      CHECK_FALSE(s.passed);
      CHECK_FALSE(s.live_gpu_parity_passed);
      CHECK(s.error_message.find("Live Apple9 + Metal 4.1 GPU unavailable") != std::string::npos);
    }
  }
}

// ============================================================================
// 12. Pre-Sprint #9 Playtest Harness Upgrade:
//     settle_non_black_swaps, [[steps.roi]] Assertions & kGeometryExplosionSuspect
// ============================================================================

namespace {

[[nodiscard]] std::vector<std::byte> WrapMinimalPlaytestPpcXex2(
    const std::vector<std::uint32_t>& code_words, const std::vector<SynthImport>& imports,
    std::int64_t relative_delay_100ns = -60000LL) {
  std::vector<std::byte> pe(k_pt_img_size, std::byte{0});
  auto* pe_u8 = reinterpret_cast<std::uint8_t*>(pe.data());
  for (std::size_t i = 0U; i < code_words.size(); ++i) {
    StoreBigEndian<std::uint32_t>(pe_u8 + k_pt_main_rva + (i * 4U), code_words[i]);
  }
  StoreBigEndian<std::int64_t>(pe_u8 + (k_pt_delay_va - k_pt_img_base), relative_delay_100ns);

  StoreLittleEndian<std::uint16_t>(pe_u8 + 0x00U, 0x5A4DU);
  constexpr std::uint32_t k_pe_off = 0x80U;
  StoreLittleEndian<std::uint32_t>(pe_u8 + 0x3CU, k_pe_off);
  StoreLittleEndian<std::uint32_t>(pe_u8 + k_pe_off, 0x00004550U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 4U, 0x01F2U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 6U, 4U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 20U, 0xE0U);
  StoreLittleEndian<std::uint16_t>(pe_u8 + k_pe_off + 22U, 0x0102U);
  const std::size_t opt_off = k_pe_off + 24U;
  StoreLittleEndian<std::uint16_t>(pe_u8 + opt_off + 0U, 0x010BU);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 16U, k_pt_main_rva);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 28U, k_pt_img_base);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 56U, k_pt_img_size);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 92U, 16U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 0U, 0x5000U);
  StoreLittleEndian<std::uint32_t>(pe_u8 + opt_off + 96U + (3U * 8U) + 4U, 8U);

  const auto write_sec = [&](std::size_t idx, std::string_view name, std::uint32_t va,
                             std::uint32_t sz, std::uint32_t chars) {
    std::uint8_t* s = pe_u8 + opt_off + 0xE0U + (idx * 40U);
    std::copy_n(reinterpret_cast<const std::uint8_t*>(name.data()),
                std::min<std::size_t>(name.size(), 8U), s);
    StoreLittleEndian<std::uint32_t>(s + 8U, sz);
    StoreLittleEndian<std::uint32_t>(s + 12U, va);
    StoreLittleEndian<std::uint32_t>(s + 16U, sz);
    StoreLittleEndian<std::uint32_t>(s + 20U, va);
    StoreLittleEndian<std::uint32_t>(s + 36U, chars);
  };
  write_sec(0U, ".text", 0x1000U, 0x2000U, 0x60000020U);
  write_sec(1U, ".rdata", 0x3000U, 0x1000U, 0x40000040U);
  write_sec(2U, ".data", 0x4000U, 0x1000U, 0xC0000040U);
  write_sec(3U, ".pdata", 0x5000U, 0x1000U, 0x40000040U);
  StoreBigEndian<std::uint32_t>(pe_u8 + 0x5000U, k_pt_main_va);
  StoreBigEndian<std::uint32_t>(
      pe_u8 + 0x5004U,
      1U | ((static_cast<std::uint32_t>(code_words.size()) & 0x3FFFFFU) << 8U) | (1U << 30U));

  std::vector<std::string> unique_libs;
  const auto get_lib_idx = [&](const std::string& lib) -> std::uint16_t {
    for (std::size_t i = 0U; i < unique_libs.size(); ++i) {
      if (unique_libs[i] == lib) {
        return static_cast<std::uint16_t>(i);
      }
    }
    unique_libs.push_back(lib);
    return static_cast<std::uint16_t>(unique_libs.size() - 1U);
  };
  std::vector<std::vector<std::uint32_t>> records_by_lib;
  std::uint32_t next_iat_rva = 0x3000U;
  std::uint32_t next_thunk_rva = 0x2000U;
  for (const SynthImport& imp : imports) {
    const std::uint16_t lib_idx = get_lib_idx(imp.library);
    if (records_by_lib.size() <= lib_idx) {
      records_by_lib.resize(static_cast<std::size_t>(lib_idx) + 1U);
    }
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_iat_rva,
        (0x00U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    StoreBigEndian<std::uint32_t>(
        pe_u8 + next_thunk_rva,
        (0x01U << 24U) | (static_cast<std::uint32_t>(lib_idx) << 16U) | imp.ordinal);
    records_by_lib[lib_idx].push_back(k_pt_img_base + next_iat_rva);
    records_by_lib[lib_idx].push_back(k_pt_img_base + next_thunk_rva);
    next_iat_rva += 4U;
    next_thunk_rva += 16U;
  }

  std::vector<std::byte> xex;
  const auto append_zeros = [&](std::size_t n) -> std::size_t {
    const std::size_t off = xex.size();
    xex.resize(off + n, std::byte{0});
    return off;
  };
  const auto align_hdr = [&](std::size_t align) {
    xex.resize(AlignUp<std::size_t>(xex.size(), align), std::byte{0});
  };
  constexpr std::uint32_t k_opt_count = 7U;
  (void)append_zeros(sizeof(Xex2RawHeader) + (k_opt_count * sizeof(Xex2RawOptHeader)));
  std::vector<Xex2OptHeader> opts;
  const auto add_opt = [&](Xex2OptHeaderKey key, std::uint32_t val) {
    opts.push_back(Xex2OptHeader{.key = static_cast<std::uint32_t>(key), .value = val});
  };
  align_hdr(4U);
  const auto fmt_off = static_cast<std::uint32_t>(xex.size());
  (void)append_zeros(8U);
  StoreBigEndian<std::uint32_t>(xex.data() + fmt_off + 0U, 8U);
  StoreBigEndian<std::uint16_t>(xex.data() + fmt_off + 4U,
                                static_cast<std::uint16_t>(Xex2EncryptionType::kNotEncrypted));
  StoreBigEndian<std::uint16_t>(xex.data() + fmt_off + 6U,
                                static_cast<std::uint16_t>(Xex2CompressionType::kNone));
  add_opt(Xex2OptHeaderKey::kBaseFileFormat, fmt_off);
  add_opt(Xex2OptHeaderKey::kEntryPoint, k_pt_main_va);
  add_opt(Xex2OptHeaderKey::kImageBaseAddress, k_pt_img_base);
  add_opt(Xex2OptHeaderKey::kDefaultStackSize, 0x20000U);

  align_hdr(4U);
  const auto exec_off = static_cast<std::uint32_t>(xex.size());
  (void)append_zeros(sizeof(Xex2RawExecutionInfo));
  const std::uint32_t ver_raw = (2U << 28U) | (17559U << 8U);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x00U, k_pt_media_id);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x04U, ver_raw);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x08U, ver_raw);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x0CU, k_pt_title_id);
  StoreBigEndian<std::uint32_t>(xex.data() + exec_off + 0x14U, k_pt_title_id);
  add_opt(Xex2OptHeaderKey::kExecutionInfo, exec_off);

  align_hdr(4U);
  const auto pe_name_off = static_cast<std::uint32_t>(xex.size());
  constexpr std::string_view pe_name = "xello_s85_playtest.exe";
  const auto pe_name_sz =
      AlignUp<std::uint32_t>(static_cast<std::uint32_t>(4U + pe_name.size() + 1U), 4U);
  (void)append_zeros(pe_name_sz);
  StoreBigEndian<std::uint32_t>(xex.data() + pe_name_off, pe_name_sz);
  std::memcpy(xex.data() + pe_name_off + 4U, pe_name.data(), pe_name.size());
  add_opt(Xex2OptHeaderKey::kOriginalPeName, pe_name_off);

  align_hdr(4U);
  const auto imp_off = static_cast<std::uint32_t>(xex.size());
  std::vector<std::byte> str_tbl;
  for (const std::string& lib : unique_libs) {
    const std::size_t off = str_tbl.size();
    str_tbl.resize(off + AlignUp<std::size_t>(lib.size() + 1U, 4U), std::byte{0});
    std::memcpy(str_tbl.data() + off, lib.c_str(), lib.size() + 1U);
  }
  std::vector<std::byte> lib_entries;
  for (std::size_t li = 0U; li < unique_libs.size(); ++li) {
    const auto& recs = records_by_lib[li];
    const auto entry_sz = static_cast<std::uint32_t>(0x28U + (recs.size() * 4U));
    const std::size_t off = lib_entries.size();
    lib_entries.resize(off + entry_sz, std::byte{0});
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x00U, entry_sz);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x18U, static_cast<std::uint32_t>(li));
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x1CU, ver_raw);
    StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x20U, ver_raw);
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x24U, static_cast<std::uint16_t>(li));
    StoreBigEndian<std::uint16_t>(lib_entries.data() + off + 0x26U,
                                  static_cast<std::uint16_t>(recs.size()));
    for (std::size_t r = 0U; r < recs.size(); ++r) {
      StoreBigEndian<std::uint32_t>(lib_entries.data() + off + 0x28U + (r * 4U), recs[r]);
    }
  }
  const auto imp_total = static_cast<std::uint32_t>(12U + str_tbl.size() + lib_entries.size());
  (void)append_zeros(imp_total);
  StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 0U, imp_total);
  StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 4U,
                                static_cast<std::uint32_t>(str_tbl.size()));
  StoreBigEndian<std::uint32_t>(xex.data() + imp_off + 8U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  std::memcpy(xex.data() + imp_off + 12U, str_tbl.data(), str_tbl.size());
  std::memcpy(xex.data() + imp_off + 12U + str_tbl.size(), lib_entries.data(), lib_entries.size());
  add_opt(Xex2OptHeaderKey::kImportLibraries, imp_off);

  align_hdr(16U);
  const auto sec_off = static_cast<std::uint32_t>(xex.size());
  (void)append_zeros(sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x000U, sizeof(Xex2RawSecurityInfo));
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x004U, k_pt_img_size);
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x10CU,
                                static_cast<std::uint32_t>(Xex2ImageFlags::kPageSize4KB));
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x110U, k_pt_img_base);
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x128U,
                                static_cast<std::uint32_t>(unique_libs.size()));
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x178U, 0xFFFFFFFFU);
  StoreBigEndian<std::uint32_t>(xex.data() + sec_off + 0x17CU, 0x000000FFU);

  align_hdr(0x100U);
  const auto pe_data_offset = static_cast<std::uint32_t>(xex.size());
  StoreBigEndian<std::uint32_t>(xex.data() + 0x00U, kXex2Magic);
  StoreBigEndian<std::uint32_t>(
      xex.data() + 0x04U,
      static_cast<std::uint32_t>(Xex2ModuleFlags::kTitle | Xex2ModuleFlags::kUserMode));
  StoreBigEndian<std::uint32_t>(xex.data() + 0x08U, pe_data_offset);
  StoreBigEndian<std::uint32_t>(xex.data() + 0x10U, sec_off);
  StoreBigEndian<std::uint32_t>(xex.data() + 0x14U, k_opt_count);
  for (std::size_t i = 0U; i < opts.size(); ++i) {
    const std::size_t off = sizeof(Xex2RawHeader) + (i * sizeof(Xex2RawOptHeader));
    StoreBigEndian<std::uint32_t>(xex.data() + off + 0U, opts[i].key);
    StoreBigEndian<std::uint32_t>(xex.data() + off + 4U, opts[i].value);
  }
  xex.insert(xex.end(), pe.begin(), pe.end());
  return xex;
}

// Double-buffered PPC64 guest that presents pure black frames for swaps 1..black_until_swap
// (simulating an inter-logo fade-to-black) and renders a bright multi-color scene on subsequent
// swaps (or exploded diagonal 3D triangle wedges when render_exploded_wedge == true).
[[nodiscard]] std::vector<std::byte> BuildFadeOrWedgePlaytestGuestXex2(
    std::int16_t black_until_swap, bool render_exploded_wedge = false) {
  const std::vector<SynthImport> imports = {
      {.library = "xboxkrnl.exe", .ordinal = 0x025BU},  // 0: VdSwap
      {.library = "xboxkrnl.exe", .ordinal = 0x005AU},  // 1: KeDelayExecutionThread
  };
  const auto thunk = [](std::size_t idx) -> std::uint32_t {
    return k_pt_img_base + 0x2000U + static_cast<std::uint32_t>(idx * 16U);
  };

  constexpr std::uint32_t k_fb0_va = 0xA1000000U;

  PpcAsm m{.base_va = k_pt_main_va, .words = {}};
  m.Emit(PpcMflr(0U));
  m.Emit(PpcStdu(1U, 1U, -0x80));
  m.Emit(PpcStd(0U, 1U, 0x70));
  m.Emit(PpcAddi(26U, 0U, 0));  // r26 = swap_idx

  const std::uint32_t loop_pc = m.Pc();
  m.Emit(PpcAddi(26U, 26U, 1));

  // 4-slot ring of frontbuffers (0xA1000000 + ((swap_idx & 3) << 22)) so completed frames stay
  // immutable for >= 4 swaps while host readback inspects them.
  m.LoadU32(16U, k_fb0_va);
  m.Emit(PpcRlwinm(10U, 26U, 22U, 8U, 9U));  // ((r26 & 3) << 22) = {0, 4, 8, 12} MiB
  m.Emit(PpcAdd(16U, 16U, 10U));

  // r17 = write cursor (fb_base - 4 for stwu)
  m.Emit(PpcAddi(17U, 16U, -4));

  // Check swap_idx <= black_until_swap -> fill pure black (0x000000FF).
  m.Emit(PpcCmpwi(26U, black_until_swap));
  const std::size_t br_non_black = m.words.size();
  m.Emit(0U);

  m.LoadU32(20U, 0x000000FFU);
  m.LoadU32(19U, 1280U * 720U);
  const std::uint32_t black_loop_pc = m.Pc();
  m.Emit(PpcStwu(20U, 17U, 4));
  m.Emit(PpcAddi(19U, 19U, -1));
  m.Emit(PpcCmpwi(19U, 0));
  m.Emit(PpcBne(m.Pc(), black_loop_pc));
  const std::size_t br_present = m.words.size();
  m.Emit(0U);

  const std::uint32_t non_black_pc = m.Pc();
  m.words[br_non_black] =
      PpcBle(k_pt_main_va + static_cast<std::uint32_t>(br_non_black * 4U),
             k_pt_main_va + static_cast<std::uint32_t>((br_non_black + 1U) * 4U));
  // Fix branch above: branch to non_black_pc when NOT <= (i.e. GT: BO=12, BI=1).
  m.words[br_non_black] =
      (16U << 26U) | (12U << 21U) | (1U << 16U) |
      ((non_black_pc - (k_pt_main_va + static_cast<std::uint32_t>(br_non_black * 4U))) & 0xFFFCU);

  if (!render_exploded_wedge) {
    m.LoadU32(14U, 0x2498D8FFU);
    m.LoadU32(15U, 0x01010000U);
    m.Emit(PpcAddi(18U, 0U, 0));
    const std::uint32_t row_pc = m.Pc();
    m.Emit(PpcRlwinm(21U, 18U, 14U, 10U, 15U));
    m.Emit(PpcAdd(20U, 14U, 21U));
    m.Emit(PpcAddi(19U, 0U, 1280));
    m.Emit(PpcAddi(22U, 0U, 19));
    const std::uint32_t col_pc = m.Pc();
    m.Emit(PpcStwu(20U, 17U, 4));
    m.Emit(PpcAddi(22U, 22U, -1));
    m.Emit(PpcCmpwi(22U, 0));
    const std::size_t skip_bump = m.words.size();
    m.Emit(0U);
    m.Emit(PpcAddi(22U, 0U, 19));
    m.Emit(PpcAdd(20U, 20U, 15U));
    m.words[skip_bump] = PpcBne(k_pt_main_va + static_cast<std::uint32_t>(skip_bump * 4U), m.Pc());
    m.Emit(PpcAddi(19U, 19U, -1));
    m.Emit(PpcCmpwi(19U, 0));
    m.Emit(PpcBne(m.Pc(), col_pc));
    m.Emit(PpcAddi(18U, 18U, 1));
    m.Emit(PpcCmpwi(18U, 720));
    m.Emit(PpcBne(m.Pc(), row_pc));
  } else {
    // Render two giant diagonal exploded 3D wedges across 1280x720:
    //   x > y + 200  -> warm orange wedge (0xDC6828FF)
    //   x + y > 960  -> cyan-blue wedge   (0x28A8E0FF)
    //   else         -> black             (0x000000FF)
    m.LoadU32(14U, 0xDC6828FFU);
    m.LoadU32(15U, 0x28A8E0FFU);
    m.LoadU32(23U, 0x000000FFU);
    m.Emit(PpcAddi(18U, 0U, 0));  // y = 0..719
    const std::uint32_t row_pc = m.Pc();
    m.Emit(PpcAddi(19U, 0U, 0));  // x = 0..1279
    const std::uint32_t col_pc = m.Pc();

    // Default black -> r20
    m.Emit(PpcAddi(20U, 23U, 0));
    // r21 = y + 200; if x > r21 -> r20 = orange (subf r22, r21, r19 = x - (y+200); cmpwi r22, 0)
    m.Emit(PpcAddi(21U, 18U, 200));
    // subf r22, r21, r19: opcode 31, xo=40 -> r22 = r19 - r21
    m.Emit((31U << 26U) | (22U << 21U) | (21U << 16U) | (19U << 11U) | (40U << 1U));
    m.Emit(PpcCmpwi(22U, 0));
    const std::size_t skip_w1 = m.words.size();
    m.Emit(0U);
    m.Emit(PpcAddi(20U, 14U, 0));
    const std::size_t done_px = m.words.size();
    m.Emit(0U);

    const std::uint32_t check_w2_pc = m.Pc();
    m.words[skip_w1] = PpcBle(k_pt_main_va + static_cast<std::uint32_t>(skip_w1 * 4U), check_w2_pc);
    m.Emit(PpcAdd(22U, 18U, 19U));
    m.Emit(PpcCmpwi(22U, 960));
    const std::size_t skip_w2 = m.words.size();
    m.Emit(0U);
    m.Emit(PpcAddi(20U, 15U, 0));

    const std::uint32_t store_px_pc = m.Pc();
    m.words[done_px] = PpcB(k_pt_main_va + static_cast<std::uint32_t>(done_px * 4U), store_px_pc);
    m.words[skip_w2] = PpcBle(k_pt_main_va + static_cast<std::uint32_t>(skip_w2 * 4U), store_px_pc);

    m.Emit(PpcStwu(20U, 17U, 4));
    m.Emit(PpcAddi(19U, 19U, 1));
    m.Emit(PpcCmpwi(19U, 1280));
    m.Emit(PpcBne(m.Pc(), col_pc));
    m.Emit(PpcAddi(18U, 18U, 1));
    m.Emit(PpcCmpwi(18U, 720));
    m.Emit(PpcBne(m.Pc(), row_pc));
  }

  const std::uint32_t present_pc = m.Pc();
  m.words[br_present] =
      PpcB(k_pt_main_va + static_cast<std::uint32_t>(br_present * 4U), present_pc);

  // VdSwap(fb_base, 0, 0, 0, 0, 0)
  m.Emit(PpcAddi(3U, 16U, 0));
  m.Emit(PpcAddi(4U, 0U, 0));
  m.Emit(PpcAddi(5U, 0U, 0));
  m.Emit(PpcAddi(6U, 0U, 0));
  m.Emit(PpcAddi(7U, 0U, 0));
  m.Emit(PpcAddi(8U, 0U, 0));
  m.Call(thunk(0U));

  // KeDelayExecutionThread(0, 0, k_pt_delay_va)
  m.Emit(PpcAddi(3U, 0U, 0));
  m.Emit(PpcAddi(4U, 0U, 0));
  m.LoadU32(5U, k_pt_delay_va);
  m.Call(thunk(1U));
  m.Emit(PpcB(m.Pc(), loop_pc));

  return WrapMinimalPlaytestPpcXex2(m.words, imports, -120000LL);  // 12 ms per swap
}

// Synthetic exploded 3D triangle wedge image (flat or Gouraud-shaded wedges fanning across the
// viewport over a dark/sky background).
[[nodiscard]] RgbaImage MakeExplodedWedgeImage(std::uint32_t w, std::uint32_t h,
                                               bool gouraud_shaded) {
  RgbaImage img = MakeSolidImage(w, h, 8U, 10U, 14U, 255U);
  const auto edge_fn = [](double px, double py, double x0, double y0, double x1,
                          double y1) noexcept {
    return (px - x0) * (y1 - y0) - (py - y0) * (x1 - x0);
  };

  struct TriWedge {
    double x0, y0, x1, y1, x2, y2;
    double r0, g0, b0;
    double r1, g1, b1;
    double r2, g2, b2;
  };
  const std::array<TriWedge, 3U> tris = {{
      // Giant stretched wedge 1 shooting from top-left across bottom-right
      {.x0 = 0.05,
       .y0 = 0.02,
       .x1 = 0.96,
       .y1 = 0.28,
       .x2 = 0.58,
       .y2 = 0.96,
       .r0 = 225.0,
       .g0 = 75.0,
       .b0 = 45.0,
       .r1 = 180.0,
       .g1 = 145.0,
       .b1 = 60.0,
       .r2 = 95.0,
       .g2 = 55.0,
       .b2 = 190.0},
      // Giant stretched wedge 2 slicing from bottom-left across upper-middle
      {.x0 = 0.02,
       .y0 = 0.92,
       .x1 = 0.48,
       .y1 = 0.06,
       .x2 = 0.88,
       .y2 = 0.78,
       .r0 = 40.0,
       .g0 = 185.0,
       .b0 = 215.0,
       .r1 = 85.0,
       .g1 = 220.0,
       .b1 = 130.0,
       .r2 = 35.0,
       .g2 = 95.0,
       .b2 = 185.0},
      // Overlapping folded wedge 3 across center-right
      {.x0 = 0.28,
       .y0 = 0.18,
       .x1 = 0.98,
       .y1 = 0.62,
       .x2 = 0.34,
       .y2 = 0.88,
       .r0 = 210.0,
       .g0 = 195.0,
       .b0 = 65.0,
       .r1 = 155.0,
       .g1 = 90.0,
       .b1 = 50.0,
       .r2 = 70.0,
       .g2 = 140.0,
       .b2 = 95.0},
  }};

  for (std::uint32_t y = 0U; y < h; ++y) {
    const double py = (static_cast<double>(y) + 0.5) / static_cast<double>(h);
    for (std::uint32_t x = 0U; x < w; ++x) {
      const double px = (static_cast<double>(x) + 0.5) / static_cast<double>(w);
      for (const auto& t : tris) {
        const double area = edge_fn(t.x2, t.y2, t.x0, t.y0, t.x1, t.y1);
        const double w0 = edge_fn(px, py, t.x1, t.y1, t.x2, t.y2) / area;
        const double w1 = edge_fn(px, py, t.x2, t.y2, t.x0, t.y0) / area;
        const double w2 = 1.0 - w0 - w1;
        if (w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0) {
          const double r = gouraud_shaded ? (w0 * t.r0 + w1 * t.r1 + w2 * t.r2) : t.r0;
          const double g = gouraud_shaded ? (w0 * t.g0 + w1 * t.g1 + w2 * t.g2) : t.g0;
          const double b = gouraud_shaded ? (w0 * t.b0 + w1 * t.b1 + w2 * t.b2) : t.b0;
          const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4U;
          img.rgba[off + 0U] = static_cast<std::uint8_t>(std::clamp(std::lround(r), 0L, 255L));
          img.rgba[off + 1U] = static_cast<std::uint8_t>(std::clamp(std::lround(g), 0L, 255L));
          img.rgba[off + 2U] = static_cast<std::uint8_t>(std::clamp(std::lround(b), 0L, 255L));
        }
      }
    }
  }
  return img;
}

// Clean perspective-textured 3D road + horizon scene (contains straight diagonal road curb edges
// AND a sky gradient, but rich per-texel asphalt/grass surface detail).
[[nodiscard]] RgbaImage MakeTextured3dRoadSceneImage(std::uint32_t w, std::uint32_t h) {
  RgbaImage img = MakeSolidImage(w, h, 0U, 0U, 0U, 255U);
  for (std::uint32_t y = 0U; y < h; ++y) {
    const double v = static_cast<double>(y) / static_cast<double>(h);
    for (std::uint32_t x = 0U; x < w; ++x) {
      const double u = static_cast<double>(x) / static_cast<double>(w);
      double r = 0.0;
      double g = 0.0;
      double b = 0.0;
      if (v < 0.36) {
        // Sky with subtle procedural cloud detail.
        const double cloud = 14.0 * std::sin(u * 29.0 + v * 17.0) * std::cos(u * 19.0 - v * 23.0);
        r = 65.0 + 70.0 * (v / 0.36) + cloud;
        g = 115.0 + 65.0 * (v / 0.36) + cloud;
        b = 195.0 + 30.0 * (1.0 - v / 0.36) + cloud * 0.6;
      } else {
        const double depth = (v - 0.36) / 0.64;
        const double half_road = 0.06 + 0.38 * depth;
        const std::uint32_t hash =
            ((x * 73856093U) ^ (y * 19349663U) ^ ((x / 3U) * 83492791U)) & 0xFFU;
        const double tex_noise = (static_cast<double>(hash) / 255.0 - 0.5) * 34.0;
        if (std::fabs(u - 0.5) < half_road) {
          // Textured asphalt + crisp perspective curb lines.
          const bool curb = std::fabs(std::fabs(u - 0.5) - half_road) < 0.015;
          r = (curb ? 215.0 : 72.0) + tex_noise;
          g = (curb ? 210.0 : 74.0) + tex_noise;
          b = (curb ? 195.0 : 78.0) + tex_noise;
        } else {
          // Textured grass/foliage terrain.
          r = 48.0 + 28.0 * depth + tex_noise;
          g = 112.0 + 36.0 * (1.0 - depth) + tex_noise * 1.2;
          b = 42.0 + 18.0 * depth + tex_noise * 0.7;
        }
      }
      const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4U;
      img.rgba[off + 0U] = static_cast<std::uint8_t>(std::clamp(std::lround(r), 0L, 255L));
      img.rgba[off + 1U] = static_cast<std::uint8_t>(std::clamp(std::lround(g), 0L, 255L));
      img.rgba[off + 2U] = static_cast<std::uint8_t>(std::clamp(std::lround(b), 0L, 255L));
    }
  }
  return img;
}

}  // namespace

TEST_CASE(
    "PlaytestScript parses and validates settle_non_black_swaps, [[steps.roi]], and "
    "forbid_geometry_explosion",
    "[runtime][playtest][toml][sprint85]") {
  // 1. Verify deep_boot_progression.playtest.toml enables settle_non_black_swaps = 15 on
  //    swap_45, swap_95, and swap_145.
  const fs::path template_path = fs::path(__FILE__).parent_path().parent_path().parent_path() /
                                 "playtest" / "templates" / "deep_boot_progression.playtest.toml";
  const auto deep_boot = PlaytestScript::LoadFromFile(template_path);
  REQUIRE(deep_boot.ok);
  REQUIRE(deep_boot.script != nullptr);
  std::size_t settled_captures = 0U;
  for (const auto& step : deep_boot.script->steps) {
    if (step.action == PlaytestAction::kCapture &&
        (step.label == "swap_45" || step.label == "swap_95" || step.label == "swap_145")) {
      CHECK(step.settle_non_black_swaps == 15U);
      ++settled_captures;
    }
  }
  CHECK(settled_captures == 3U);

  // 2. Parse full TOML schema for settle_*, forbid_geometry_explosion, and [[steps.roi]].
  constexpr std::string_view k_toml = R"(
name = "s85_schema_test"
default_max_ms = 12000

[[steps]]
action = "capture"
label = "splash_capture"
settle_non_black_swaps = 15
settle_min_non_black_ratio = 0.02
forbid_geometry_explosion = true
max_geometry_explosion_span_ratio = 0.55

  [[steps.roi]]
  name = "press_start_bar"
  x0 = 0.25
  y0 = 0.75
  x1 = 0.75
  y1 = 0.88
  min_non_black_ratio = 0.08
  max_non_black_ratio = 0.90
  min_edge_energy = 0.015
  max_edge_energy = 0.65
  max_dominant_color_ratio = 0.92
  min_unique_colors_5bit = 4
  min_mean_luma = 0.05
  max_mean_luma = 0.85

  [[steps.roi]]
  name = "letterbox_top"
  x0 = 0.0
  y0 = 0.0
  x1 = 1.0
  y1 = 0.10
  max_non_black_ratio = 0.01
  max_mean_luma = 0.02

[[steps]]
action = "assert_visual"
label = "verify_menu_rois"
detect_geometry_explosion = true

  [[steps.roi]]
  name = "hud_corner"
  x0 = 0.05
  y0 = 0.05
  x1 = 0.30
  y1 = 0.20
  min_non_black_ratio = 0.10
)";

  const auto parsed = PlaytestScript::LoadFromString(k_toml);
  INFO("err=" << parsed.error_message);
  REQUIRE(parsed.ok);
  REQUIRE(parsed.script != nullptr);
  REQUIRE(parsed.script->steps.size() == 2U);

  const PlaytestStep& c = parsed.script->steps[0];
  CHECK(c.settle_non_black_swaps == 15U);
  REQUIRE(c.settle_min_non_black_ratio.has_value());
  CHECK(c.settle_min_non_black_ratio.value_or(-1.0) == Catch::Approx(0.02));
  CHECK(c.forbid_geometry_explosion == true);
  REQUIRE(c.max_geometry_explosion_span_ratio.has_value());
  CHECK(c.max_geometry_explosion_span_ratio.value_or(-1.0) == Catch::Approx(0.55));
  REQUIRE(c.rois.size() == 2U);
  CHECK(c.rois[0].name == "press_start_bar");
  CHECK(c.rois[0].x0 == Catch::Approx(0.25));
  CHECK(c.rois[0].y0 == Catch::Approx(0.75));
  CHECK(c.rois[0].x1 == Catch::Approx(0.75));
  CHECK(c.rois[0].y1 == Catch::Approx(0.88));
  CHECK(c.rois[0].min_non_black_ratio.value_or(-1.0) == Catch::Approx(0.08));
  CHECK(c.rois[0].max_non_black_ratio.value_or(-1.0) == Catch::Approx(0.90));
  CHECK(c.rois[0].min_edge_energy.value_or(-1.0) == Catch::Approx(0.015));
  CHECK(c.rois[0].max_edge_energy.value_or(-1.0) == Catch::Approx(0.65));
  CHECK(c.rois[0].max_dominant_color_ratio.value_or(-1.0) == Catch::Approx(0.92));
  CHECK(c.rois[0].min_unique_colors_5bit.value_or(0U) == 4U);
  CHECK(c.rois[0].min_mean_luma.value_or(-1.0) == Catch::Approx(0.05));
  CHECK(c.rois[0].max_mean_luma.value_or(-1.0) == Catch::Approx(0.85));
  CHECK(c.rois[1].name == "letterbox_top");

  const PlaytestStep& av = parsed.script->steps[1];
  CHECK(av.forbid_geometry_explosion == true);
  REQUIRE(av.rois.size() == 1U);
  CHECK(av.rois[0].name == "hud_corner");

  // 3. Reject malformed settle & ROI configurations.
  CHECK_FALSE(
      PlaytestScript::LoadFromString("[[steps]]\naction = 'capture'\nsettle_non_black_swaps = -3\n")
          .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\nsettle_min_non_black_ratio = 1.5\n")
                  .ok);
  CHECK_FALSE(
      PlaytestScript::LoadFromString(
          "[[steps]]\naction = 'wait'\nduration_ms = 50\n[[steps.roi]]\nx0 = 0.1\nx1 = 0.5\n")
          .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\n[[steps.roi]]\nx0 = 0.6\nx1 = 0.6\n")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\n[[steps.roi]]\nx0 = -0.1\nx1 = 0.5\n")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\n[[steps.roi]]\ny0 = 0.4\ny1 = 1.1\n")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\n[[steps.roi]]\nmin_non_black_ratio = 0.8\n"
                  "max_non_black_ratio = 0.2\n")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\n[[steps.roi]]\nmin_mean_luma = 0.7\n"
                  "max_mean_luma = 0.3\n")
                  .ok);
}

TEST_CASE("PlaytestHarness settle_non_black_swaps rides through inter-logo black fades cleanly",
          "[runtime][playtest][settle][sprint85]") {
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s85_settle_test";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);
  fs::create_directories(scratch_root, ec);

  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  // Case A: Guest presents black frames on swaps 1..5 and bright logo on swap 6+.
  // Capture step lands around swap 2 (mid-fade) with settle_non_black_swaps = 10 -> advances to
  // swap >= 6 cleanly with settled_swaps > 0, zero black_screen/flicker_spike errors!
  {
    const std::vector<std::byte> fade_xex =
        BuildFadeOrWedgePlaytestGuestXex2(/*black_until_swap=*/5);
    const auto script = PlaytestScript::LoadFromString(R"(
name = "fade_settle_pass"
default_max_ms = 4000
sample_interval_ms = 2

[[steps]]
action = "wait"
label = "initial_swaps_in_fade"
duration_ms = 1000
wait_swaps = 2

[[steps]]
action = "capture"
label = "settled_logo"
settle_non_black_swaps = 10
settle_min_non_black_ratio = 0.20

[[steps]]
action = "capture"
label = "already_settled_logo"
settle_non_black_swaps = 10
)");
    REQUIRE(script.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "fade_pass";
    run_cfg.max_ms = 4000U;
    run_cfg.emit_auto_issues = true;

    const PlaytestReport rep =
        PlaytestHarness::RunXexBuffer("fade_guest.xex", fade_xex, emu_cfg, *script.script, run_cfg);
    INFO("summary=" << rep.summary
                    << " detail1=" << (rep.steps.size() > 1U ? rep.steps[1].detail : ""));
    REQUIRE(rep.boot.ok);
    CHECK(rep.passed);
    CHECK(rep.error_count == 0U);
    CHECK_FALSE(HasIssueCategory(rep.issues, IssueCategory::kBlackScreen));
    CHECK_FALSE(HasIssueCategory(rep.issues, IssueCategory::kFlickerSpike));
    REQUIRE(rep.frames.size() == 2U);
    CHECK(rep.frames[0].swap_count >= 6U);
    CHECK(rep.frames[0].metrics.non_black_ratio > 0.90);
    REQUIRE(rep.steps.size() == 3U);
    CHECK(rep.steps[1].detail.find("settled_swaps=") != std::string::npos);
    CHECK(rep.steps[1].detail.find("settled_swaps=0") == std::string::npos);
    CHECK(rep.steps[2].detail.find("settled_swaps=0") != std::string::npos);
  }

  // Case B: Persistent black screen exceeding settle_non_black_swaps = 3 stops at budget and
  // still reports [error/black_screen].
  {
    const std::vector<std::byte> stuck_black_xex =
        BuildFadeOrWedgePlaytestGuestXex2(/*black_until_swap=*/500);
    const auto script = PlaytestScript::LoadFromString(R"(
name = "fade_settle_exhausted"
default_max_ms = 3000
sample_interval_ms = 2

[[steps]]
action = "wait"
label = "boot_wait"
duration_ms = 800
wait_swaps = 2

[[steps]]
action = "capture"
label = "still_black"
settle_non_black_swaps = 3
)");
    REQUIRE(script.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "fade_exhausted";
    run_cfg.max_ms = 3000U;
    run_cfg.emit_auto_issues = true;

    const PlaytestReport rep = PlaytestHarness::RunXexBuffer("stuck_black.xex", stuck_black_xex,
                                                             emu_cfg, *script.script, run_cfg);
    REQUIRE(rep.boot.ok);
    CHECK_FALSE(rep.passed);
    CHECK(HasIssueCategory(rep.issues, IssueCategory::kBlackScreen));
    REQUIRE(rep.steps.size() == 2U);
    CHECK(rep.steps[1].detail.find("settled_swaps=3") != std::string::npos);
    REQUIRE(rep.frames.size() == 1U);
    CHECK(rep.frames[0].swap_count >= 5U);
  }

  fs::remove_all(scratch_root, ec);
}

TEST_CASE(
    "FrameQualityAnalyzer CropNormalizedRoi and EvaluateRoiAssertions catch blank/scrambled "
    "HUD bars vs clean margins",
    "[runtime][playtest][roi][sprint85]") {
  // Build a 320x180 letterboxed title screen with:
  //   - Clean black top/bottom letterbox margins: y in [0.00, 0.10] and [0.90, 1.00]
  //   - Shaded colorful central scene: y in [0.12, 0.72]
  //   - Crisp "PRESS START" glyph bar: x in [0.25, 0.75], y in [0.76, 0.86]
  RgbaImage menu_img = MakeSolidImage(320U, 180U, 0U, 0U, 0U, 255U);
  for (std::uint32_t y = 22U; y < 130U; ++y) {
    for (std::uint32_t x = 0U; x < 320U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      menu_img.rgba[off + 0U] = static_cast<std::uint8_t>(35U + (x % 97U));
      menu_img.rgba[off + 1U] = static_cast<std::uint8_t>(80U + (y % 83U));
      menu_img.rgba[off + 2U] = 155U;
    }
  }
  // Draw crisp anti-aliased glyph blocks inside [80..240, 138..154] ("PRESS START" bar).
  for (std::uint32_t y = 138U; y < 154U; ++y) {
    for (std::uint32_t x = 84U; x < 236U; ++x) {
      const bool char_cell = (((x - 84U) / 10U) % 2U) == 0U;
      const bool stroke = char_cell && ((((x + y) % 4U) != 0U) || ((y - 138U) % 5U == 0U));
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      if (stroke) {
        menu_img.rgba[off + 0U] = 240U;
        menu_img.rgba[off + 1U] = 225U;
        menu_img.rgba[off + 2U] = 95U;
      } else {
        menu_img.rgba[off + 0U] = 18U;
        menu_img.rgba[off + 1U] = 24U;
        menu_img.rgba[off + 2U] = 36U;
      }
    }
  }

  // 1. CropNormalizedRoi geometry & invalid-input safety.
  CHECK(FrameQualityAnalyzer::CropNormalizedRoi(menu_img, 0.7, 0.2, 0.3, 0.8).empty());
  CHECK(FrameQualityAnalyzer::CropNormalizedRoi(RgbaImage{}, 0.0, 0.0, 1.0, 1.0).empty());
  const RgbaImage bar_crop =
      FrameQualityAnalyzer::CropNormalizedRoi(menu_img, 0.25, 0.75, 0.75, 0.87);
  CHECK(bar_crop.width == 160U);
  CHECK(bar_crop.height >= 21U);

  PlaytestRoiAssertion bar_roi{};
  bar_roi.name = "press_start_bar";
  bar_roi.x0 = 0.25;
  bar_roi.y0 = 0.75;
  bar_roi.x1 = 0.75;
  bar_roi.y1 = 0.87;
  bar_roi.min_non_black_ratio = 0.35;
  bar_roi.min_edge_energy = 0.05;
  bar_roi.max_edge_energy = 0.45;
  bar_roi.max_dominant_color_ratio = 0.85;
  bar_roi.min_unique_colors_5bit = 2U;
  bar_roi.min_mean_luma = 0.15;
  bar_roi.max_mean_luma = 0.85;

  PlaytestRoiAssertion top_roi{};
  top_roi.name = "top_letterbox_margin";
  top_roi.x0 = 0.0;
  top_roi.y0 = 0.0;
  top_roi.x1 = 1.0;
  top_roi.y1 = 0.10;
  top_roi.max_non_black_ratio = 0.005;
  top_roi.max_mean_luma = 0.01;

  const std::vector<PlaytestRoiAssertion> rois = {bar_roi, top_roi};

  // 2. Clean menu image passes all ROI assertions.
  const auto pass_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(menu_img, rois, 1U, 1U);
  CHECK(pass_issues.empty());

  // 3. Blanked-out text bar fails min_non_black_ratio, min_edge_energy, min_unique_colors_5bit,
  //    and min_mean_luma while top_letterbox_margin still passes!
  RgbaImage blank_bar = menu_img;
  for (std::uint32_t y = 135U; y < 160U; ++y) {
    for (std::uint32_t x = 80U; x < 240U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      blank_bar.rgba[off + 0U] = 0U;
      blank_bar.rgba[off + 1U] = 0U;
      blank_bar.rgba[off + 2U] = 0U;
    }
  }
  const auto blank_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(blank_bar, rois, 2U, 2U);
  REQUIRE_FALSE(blank_issues.empty());
  for (const auto& iss : blank_issues) {
    CHECK(iss.severity == IssueSeverity::kError);
    CHECK(iss.category == IssueCategory::kAssertionFailed);
    CHECK(iss.diagnosis.find("roi 'press_start_bar'") != std::string::npos);
    CHECK(iss.diagnosis.find("actual=") != std::string::npos);
    CHECK(iss.diagnosis.find("expected=") != std::string::npos);
  }

  // 4. Scrambled 2px white/black block noise in text bar + garbage bleed in top margin fails
  //    max_edge_energy on press_start_bar and max_non_black_ratio on top_letterbox_margin!
  RgbaImage scrambled = menu_img;
  for (std::uint32_t y = 135U; y < 157U; ++y) {
    for (std::uint32_t x = 80U; x < 240U; ++x) {
      const std::uint8_t c = ((((x / 2U) + (y / 2U)) & 1U) != 0U) ? 255U : 0U;
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      scrambled.rgba[off + 0U] = c;
      scrambled.rgba[off + 1U] = c;
      scrambled.rgba[off + 2U] = c;
    }
  }
  for (std::uint32_t y = 0U; y < 12U; ++y) {
    for (std::uint32_t x = 0U; x < 160U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      scrambled.rgba[off + 0U] = 200U;
      scrambled.rgba[off + 1U] = 40U;
      scrambled.rgba[off + 2U] = 200U;
    }
  }
  const auto scram_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(scrambled, rois, 3U, 3U);
  bool saw_bar_scramble = false;
  bool saw_margin_bleed = false;
  for (const auto& iss : scram_issues) {
    if (iss.diagnosis.find("roi 'press_start_bar' max_edge_energy") != std::string::npos) {
      saw_bar_scramble = true;
    }
    if (iss.diagnosis.find("roi 'top_letterbox_margin' max_non_black_ratio") != std::string::npos) {
      saw_margin_bleed = true;
    }
  }
  CHECK(saw_bar_scramble);
  CHECK(saw_margin_bleed);

  // 5. End-to-end live PlaytestHarness ROI wiring on both `capture` and `assert_visual` steps.
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s85_roi_e2e_test";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);
  const std::vector<std::byte> guest_xex = BuildInteractivePlaytestGuestXex2();
  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  const auto fail_roi_script = PlaytestScript::LoadFromString(R"(
name = "roi_live_fail_check"
default_max_ms = 3000

[[steps]]
action = "wait"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "boot_cap"
  [[steps.roi]]
  name = "center_patch"
  x0 = 0.25
  y0 = 0.25
  x1 = 0.75
  y1 = 0.75
  min_non_black_ratio = 0.90

[[steps]]
action = "assert_visual"
label = "expect_margin_black_fail"
  [[steps.roi]]
  name = "top_bar_should_be_black"
  x0 = 0.0
  y0 = 0.0
  x1 = 1.0
  y1 = 0.12
  max_non_black_ratio = 0.01
)");
  REQUIRE(fail_roi_script.ok);

  PlaytestRunConfig run_cfg{};
  run_cfg.output_dir = scratch_root;
  run_cfg.max_ms = 3000U;
  run_cfg.emit_auto_issues = false;

  const PlaytestReport rep = PlaytestHarness::RunXexBuffer("roi_e2e.xex", guest_xex, emu_cfg,
                                                           *fail_roi_script.script, run_cfg);
  REQUIRE(rep.boot.ok);
  CHECK_FALSE(rep.passed);
  REQUIRE(rep.steps.size() == 3U);
  CHECK(rep.steps[1].passed);        // capture center_patch passed
  CHECK_FALSE(rep.steps[2].passed);  // assert_visual top_bar_should_be_black failed
  REQUIRE(rep.issues.size() == 1U);
  CHECK(rep.issues[0].category == IssueCategory::kAssertionFailed);
  CHECK(rep.issues[0].diagnosis.find("roi 'top_bar_should_be_black'") != std::string::npos);

  fs::remove_all(scratch_root, ec);
}

TEST_CASE(
    "FrameQualityAnalyzer detects kGeometryExplosionSuspect on flat/Gouraud 3D wedges with "
    "zero false positives",
    "[runtime][playtest][visual][geometry_explosion][sprint85]") {
  const VisualAnalyzerThresholds thr{};
  CHECK(ToString(IssueCategory::kGeometryExplosionSuspect) == "geometry_explosion_suspect");
  CHECK(static_cast<std::uint8_t>(IssueCategory::kGeometryExplosionSuspect) == 14U);

  // 1. POSITIVE: Screen-filling flat-shaded & Gouraud-shaded exploded 3D triangle wedges trigger!
  for (const bool gouraud : {false, true}) {
    for (const auto [w, h] :
         std::array<std::pair<std::uint32_t, std::uint32_t>, 2U>{{{320U, 180U}, {1280U, 720U}}}) {
      const RgbaImage wedge = MakeExplodedWedgeImage(w, h, gouraud);
      const FrameVisualMetrics wm = FrameQualityAnalyzer::Analyze(wedge);
      INFO("gouraud=" << gouraud << " res=" << w << "x" << h
                      << " span_ratio=" << wm.geometry_explosion_flat_span_ratio
                      << " non_black=" << wm.non_black_ratio << " dom=" << wm.dominant_color_ratio);
      CHECK(wm.non_black_ratio >= 0.35);
      CHECK(wm.dominant_color_ratio < 0.90);
      CHECK(wm.geometry_explosion_flat_span_ratio > thr.max_geometry_explosion_span_ratio);
      const auto issues =
          FrameQualityAnalyzer::DetectVisualAnomalies(wm, 0U, 1U, "wedge.png", "", thr);
      REQUIRE(HasIssueCategory(issues, IssueCategory::kGeometryExplosionSuspect));
      for (const auto& iss : issues) {
        if (iss.category == IssueCategory::kGeometryExplosionSuspect) {
          CHECK(iss.severity == IssueSeverity::kWarning);
          CHECK(iss.suggested_subsystem == "cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)");
        }
      }
    }
  }

  // 2. NEGATIVE A: Clean textured 3D road/landscape scene (even with straight diagonal curb edges
  //    and a 36% sky gradient!) has zero false positives.
  const RgbaImage road_3d = MakeTextured3dRoadSceneImage(640U, 360U);
  const FrameVisualMetrics road_m = FrameQualityAnalyzer::Analyze(road_3d);
  INFO("road_3d span_ratio=" << road_m.geometry_explosion_flat_span_ratio);
  CHECK(road_m.geometry_explosion_flat_span_ratio < thr.max_geometry_explosion_span_ratio);
  CHECK_FALSE(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(road_m, 0U, 1U, "road.png", "", thr),
      IssueCategory::kGeometryExplosionSuspect));

  // 3. NEGATIVE B: Clean smooth 2D horizontal/vertical/diagonal gradients have zero false
  //    positives.
  RgbaImage smooth_grad = MakeSolidImage(320U, 180U, 0U, 0U, 0U, 255U);
  for (std::uint32_t y = 0U; y < 180U; ++y) {
    for (std::uint32_t x = 0U; x < 320U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      smooth_grad.rgba[off + 0U] = static_cast<std::uint8_t>((x * 220U) / 320U + 20U);
      smooth_grad.rgba[off + 1U] = static_cast<std::uint8_t>((y * 200U) / 180U + 25U);
      smooth_grad.rgba[off + 2U] = static_cast<std::uint8_t>(230U - ((x + y) * 160U) / 500U);
    }
  }
  const FrameVisualMetrics grad_m = FrameQualityAnalyzer::Analyze(smooth_grad);
  CHECK(grad_m.geometry_explosion_flat_span_ratio == Catch::Approx(0.0));
  CHECK_FALSE(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(grad_m, 0U, 1U, "grad.png", "", thr),
      IssueCategory::kGeometryExplosionSuspect));

  // 4. NEGATIVE C: Legal / disclaimer text screen on dark background has zero false positives.
  RgbaImage text_screen = MakeSolidImage(640U, 360U, 4U, 4U, 6U, 255U);
  for (std::uint32_t line = 0U; line < 10U; ++line) {
    const std::uint32_t y_base = 50U + line * 26U;
    for (std::uint32_t y = y_base; y < y_base + 12U; ++y) {
      for (std::uint32_t x = 70U; x < 570U; ++x) {
        if (((x / 7U + line) % 3U != 0U) && (((x + y * 3U) % 4U) != 0U)) {
          const std::size_t off = (static_cast<std::size_t>(y) * 640U + x) * 4U;
          text_screen.rgba[off + 0U] = 225U;
          text_screen.rgba[off + 1U] = 225U;
          text_screen.rgba[off + 2U] = 230U;
        }
      }
    }
  }
  const FrameVisualMetrics text_m = FrameQualityAnalyzer::Analyze(text_screen);
  CHECK(text_m.geometry_explosion_flat_span_ratio == Catch::Approx(0.0));
  CHECK_FALSE(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(text_m, 0U, 1U, "text.png", "", thr),
      IssueCategory::kGeometryExplosionSuspect));

  // 5. NEGATIVE D: Letterboxed & pillarboxed widescreen splash logo has zero false positives.
  RgbaImage letterbox_splash = MakeSolidImage(640U, 360U, 0U, 0U, 0U, 255U);
  for (std::uint32_t y = 54U; y < 306U; ++y) {
    for (std::uint32_t x = 96U; x < 544U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 640U + x) * 4U;
      // Smooth studio backdrop inside 15%..85% viewport + centered circular emblem.
      double r = 24.0 + 0.12 * static_cast<double>(y - 54U);
      double g = 34.0 + 0.16 * static_cast<double>(y - 54U);
      double b = 68.0 + 0.20 * static_cast<double>(x - 96U) * 0.4;
      const double dx = static_cast<double>(x) - 320.0;
      const double dy = static_cast<double>(y) - 180.0;
      if (dx * dx + dy * dy < 52.0 * 52.0) {
        r = 235.0;
        g = 185.0;
        b = 55.0;
      }
      letterbox_splash.rgba[off + 0U] = static_cast<std::uint8_t>(std::clamp(r, 0.0, 255.0));
      letterbox_splash.rgba[off + 1U] = static_cast<std::uint8_t>(std::clamp(g, 0.0, 255.0));
      letterbox_splash.rgba[off + 2U] = static_cast<std::uint8_t>(std::clamp(b, 0.0, 255.0));
    }
  }
  const FrameVisualMetrics splash_m = FrameQualityAnalyzer::Analyze(letterbox_splash);
  CHECK(splash_m.geometry_explosion_flat_span_ratio < thr.max_geometry_explosion_span_ratio);
  CHECK_FALSE(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(splash_m, 0U, 1U, "splash.png", "", thr),
      IssueCategory::kGeometryExplosionSuspect));

  // 6. Live E2E `forbid_geometry_explosion = true` + JSON serialization check.
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s85_geo_explosion_e2e";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);

  const std::vector<std::byte> wedge_xex =
      BuildFadeOrWedgePlaytestGuestXex2(/*black_until_swap=*/0, /*render_exploded_wedge=*/true);
  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  const auto wedge_script = PlaytestScript::LoadFromString(R"(
name = "forbid_wedge_e2e"
default_max_ms = 3000

[[steps]]
action = "wait"
duration_ms = 800
wait_swaps = 2

[[steps]]
action = "capture"
label = "exploded_frame"

[[steps]]
action = "assert_visual"
label = "reject_geometry_explosion"
forbid_geometry_explosion = true
)");
  REQUIRE(wedge_script.ok);

  PlaytestRunConfig run_cfg{};
  run_cfg.output_dir = scratch_root;
  run_cfg.max_ms = 3000U;
  run_cfg.emit_auto_issues = true;

  const PlaytestReport rep = PlaytestHarness::RunXexBuffer("wedge_guest.xex", wedge_xex, emu_cfg,
                                                           *wedge_script.script, run_cfg);
  REQUIRE(rep.boot.ok);
  CHECK_FALSE(rep.passed);
  REQUIRE(rep.steps.size() == 3U);
  CHECK_FALSE(rep.steps[2].passed);
  CHECK(HasIssueCategory(rep.issues, IssueCategory::kGeometryExplosionSuspect));

  bool saw_error_wedge = false;
  for (const auto& iss : rep.issues) {
    if (iss.category == IssueCategory::kGeometryExplosionSuspect &&
        iss.severity == IssueSeverity::kError) {
      saw_error_wedge = true;
      CHECK(iss.suggested_subsystem == "cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)");
    }
  }
  CHECK(saw_error_wedge);

  const std::string json = PlaytestHarness::SerializeReportJson(rep);
  CHECK(json.find(R"("geometry_explosion_flat_span_ratio": )") != std::string::npos);
  CHECK(json.find(R"("code": "geometry_explosion_suspect")") != std::string::npos);

  fs::remove_all(scratch_root, ec);
}

// ============================================================================
// 13. Sprint #9 Track 5:
//     PlaytestAction::kSwapDisc, Soak / Multi-Bink Templates & 7-Title Reference Specs
// ============================================================================

TEST_CASE("PlaytestAction::kSwapDisc parses TOML and resolves {DISC2} & sibling paths",
          "[runtime][playtest][swap_disc][sprint9]") {
  CHECK(static_cast<std::uint8_t>(PlaytestAction::kSwapDisc) == 8U);
  CHECK(ToString(PlaytestAction::kSwapDisc) == "swap_disc");
  CHECK(ParsePlaytestAction("swap_disc") == PlaytestAction::kSwapDisc);
  CHECK(ParsePlaytestAction("SWAP_DISC") == PlaytestAction::kSwapDisc);

  const auto parsed = PlaytestScript::LoadFromString(R"(
name = "swap_disc_parse_check"
default_max_ms = 12000

[[steps]]
action = "swap_disc"
label = "insert_disc2"
disc_path = "{DISC2}"
duration_ms = 250
wait_swaps = 4
duration_frames = 2
)");
  REQUIRE(parsed.ok);
  REQUIRE(parsed.script != nullptr);
  REQUIRE(parsed.script->steps.size() == 1U);
  CHECK(parsed.script->steps[0].action == PlaytestAction::kSwapDisc);
  CHECK(parsed.script->steps[0].label == "insert_disc2");
  CHECK(parsed.script->steps[0].disc_path == "{DISC2}");
  CHECK(parsed.script->steps[0].duration_ms == 250U);
  CHECK(parsed.script->steps[0].wait_swaps == 4U);
  CHECK(parsed.script->steps[0].duration_frames == 2U);

  // Reject malformed swap_disc steps.
  CHECK_FALSE(PlaytestScript::LoadFromString("[[steps]]\naction = 'swap_disc'\n").ok);
  CHECK_FALSE(
      PlaytestScript::LoadFromString("[[steps]]\naction = 'swap_disc'\ndisc_path = ''\n").ok);
  CHECK_FALSE(
      PlaytestScript::LoadFromString("[[steps]]\naction = 'swap_disc'\ndisc_path = '   '\n").ok);
  CHECK_FALSE(
      PlaytestScript::LoadFromString("[[steps]]\naction = 'swap_disc'\ndisc_path = 42\n").ok);

  // Verify {DISC2} placeholder, {DISC2}/subpath, sibling file/directory resolution, and absolute
  // passthrough.
  const fs::path title_iso = "/tmp/xello_corpus/forza4_disc1.iso";
  const fs::path title_dir = "/tmp/xello_corpus/forza4_disc1_dir";
  const fs::path title_dir_slash = "/tmp/xello_corpus/forza4_disc1_dir/";
  const fs::path cli_disc2 = "/tmp/xello_corpus/forza4_disc2.iso";

  CHECK(PlaytestHarness::ResolveDiscSwapPath("{DISC2}", title_iso, cli_disc2) == cli_disc2);
  CHECK(PlaytestHarness::ResolveDiscSwapPath("  {disc2}  ", title_iso, cli_disc2) == cli_disc2);
  CHECK(PlaytestHarness::ResolveDiscSwapPath("{DISC2}", title_iso, {}).empty());
  CHECK(PlaytestHarness::ResolveDiscSwapPath("{DISC2}/content", title_iso,
                                             "/tmp/xello_corpus/disc2_root") ==
        fs::path("/tmp/xello_corpus/disc2_root/content"));
  CHECK(PlaytestHarness::ResolveDiscSwapPath("forza4_disc2.iso", title_iso, {}) ==
        fs::path("/tmp/xello_corpus/forza4_disc2.iso"));
  CHECK(PlaytestHarness::ResolveDiscSwapPath("forza4_disc2_dir", title_dir, {}) ==
        fs::path("/tmp/xello_corpus/forza4_disc2_dir"));
  CHECK(PlaytestHarness::ResolveDiscSwapPath("forza4_disc2_dir", title_dir_slash, {}) ==
        fs::path("/tmp/xello_corpus/forza4_disc2_dir"));
  CHECK(PlaytestHarness::ResolveDiscSwapPath("/tmp/explicit/disc2.zar", title_iso, cli_disc2) ==
        fs::path("/tmp/explicit/disc2.zar"));
  CHECK(PlaytestHarness::ResolveDiscSwapPath("", title_iso, cli_disc2).empty());
}

TEST_CASE(
    "PlaytestHarness executes live swap_disc during RunXexBuffer and reports missing-disc errors "
    "cleanly",
    "[runtime][playtest][swap_disc][e2e][sprint9]") {
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s9_swap_disc_e2e";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);

  const fs::path disc2_dir = scratch_root / "disc2_content";
  const fs::path disc3_sibling_dir = scratch_root / "disc3_sibling";
  fs::create_directories(disc2_dir, ec);
  fs::create_directories(disc3_sibling_dir, ec);
  {
    std::ofstream f2(disc2_dir / "disc2_marker.bin", std::ios::binary);
    f2.write("XELLO_DISC2", 11);
    std::ofstream f3(disc3_sibling_dir / "disc3_marker.bin", std::ios::binary);
    f3.write("XELLO_DISC3", 11);
  }
  const fs::path corrupt_pkg = scratch_root / "corrupt_disc.bin";
  {
    std::ofstream bad(corrupt_pkg, std::ios::binary);
    bad.write("NOT_AN_XBOX_DISC", 16);
  }

  const std::vector<std::byte> guest_xex = BuildInteractivePlaytestGuestXex2();
  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  const std::string module_path = (scratch_root / "disc1_runner.xex").string();

  // 1. Live {DISC2} + sibling swap_disc progression increments disc_swap_generation 0 -> 1 -> 2.
  {
    const auto script = PlaytestScript::LoadFromString(R"(
name = "live_swap_disc_e2e"
default_max_ms = 5000
sample_interval_ms = 4

[[steps]]
action = "wait"
label = "boot_disc1"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "disc1_frame"

[[steps]]
action = "swap_disc"
label = "swap_to_disc2"
disc_path = "{DISC2}"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "press"
label = "confirm_disc2"
button = "START"
duration_ms = 60
release_after_ms = 30

[[steps]]
action = "swap_disc"
label = "swap_to_sibling_disc3"
disc_path = "disc3_sibling"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "post_swap_frame"
settle_non_black_swaps = 5
forbid_geometry_explosion = true

[[steps]]
action = "assert_perf"
label = "post_swap_perf"
max_audio_underruns = 0
max_rss_mib = 3584.0
)");
    REQUIRE(script.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "run_ok";
    run_cfg.disc2_path = disc2_dir;
    run_cfg.max_ms = 5000U;
    run_cfg.emit_auto_issues = false;

    const PlaytestReport rep =
        PlaytestHarness::RunXexBuffer(module_path, guest_xex, emu_cfg, *script.script, run_cfg);
    INFO("summary=" << rep.summary);
    REQUIRE(rep.boot.ok);
    CHECK_FALSE(rep.boot.crashed);
    CHECK(rep.passed);
    CHECK(rep.error_count == 0U);
    CHECK(rep.diagnostics.disc_swap_generation == 2U);
    REQUIRE(rep.steps.size() == 7U);

    CHECK(rep.steps[2].action == PlaytestAction::kSwapDisc);
    CHECK(rep.steps[2].passed);
    CHECK(rep.steps[2].detail.find("disc2_content") != std::string::npos);
    CHECK(rep.steps[2].detail.find("disc_swap_gen=1") != std::string::npos);
    CHECK(rep.steps[2].swaps_at_end >= rep.steps[2].swaps_at_start + 2U);

    CHECK(rep.steps[4].action == PlaytestAction::kSwapDisc);
    CHECK(rep.steps[4].passed);
    CHECK(rep.steps[4].detail.find("disc3_sibling") != std::string::npos);
    CHECK(rep.steps[4].detail.find("disc_swap_gen=2") != std::string::npos);
    CHECK(rep.steps[4].swaps_at_end >= rep.steps[4].swaps_at_start + 2U);

    const std::string json = PlaytestHarness::SerializeReportJson(rep);
    CHECK(json.find(R"("disc_swap_generation": 2)") != std::string::npos);
    CHECK(json.find(R"("action": "swap_disc")") != std::string::npos);
  }

  // 2. Clean failure when {DISC2} is requested without --playtest-disc2.
  {
    const auto missing_placeholder = PlaytestScript::LoadFromString(R"(
name = "missing_disc2_placeholder"
default_max_ms = 3000

[[steps]]
action = "wait"
duration_ms = 400
wait_swaps = 1

[[steps]]
action = "swap_disc"
label = "missing_cli_disc2"
disc_path = "{DISC2}"
)");
    REQUIRE(missing_placeholder.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "run_missing_flag";
    run_cfg.max_ms = 3000U;
    run_cfg.emit_auto_issues = false;

    const PlaytestReport rep = PlaytestHarness::RunXexBuffer(module_path, guest_xex, emu_cfg,
                                                             *missing_placeholder.script, run_cfg);
    REQUIRE(rep.boot.ok);
    CHECK_FALSE(rep.boot.crashed);
    CHECK_FALSE(rep.passed);
    CHECK(rep.diagnostics.disc_swap_generation == 0U);
    REQUIRE(rep.steps.size() == 2U);
    CHECK_FALSE(rep.steps[1].passed);
    CHECK(rep.steps[1].detail.find("--playtest-disc2") != std::string::npos);
    CHECK(HasIssueCategory(rep.issues, IssueCategory::kAssertionFailed));
  }

  // 3. Clean failure on missing sibling file and unrecognized package format.
  {
    const auto invalid_disc_script = PlaytestScript::LoadFromString(R"(
name = "invalid_disc_paths"
default_max_ms = 3000

[[steps]]
action = "wait"
duration_ms = 400
wait_swaps = 1

[[steps]]
action = "swap_disc"
label = "nonexistent_disc"
disc_path = "does_not_exist_disc2.iso"

[[steps]]
action = "swap_disc"
label = "unrecognized_disc_format"
disc_path = "corrupt_disc.bin"
)");
    REQUIRE(invalid_disc_script.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "run_bad_paths";
    run_cfg.max_ms = 3000U;
    run_cfg.emit_auto_issues = false;

    const PlaytestReport rep = PlaytestHarness::RunXexBuffer(module_path, guest_xex, emu_cfg,
                                                             *invalid_disc_script.script, run_cfg);
    REQUIRE(rep.boot.ok);
    CHECK_FALSE(rep.boot.crashed);
    CHECK_FALSE(rep.passed);
    CHECK(rep.diagnostics.disc_swap_generation == 0U);
    REQUIRE(rep.steps.size() == 3U);
    CHECK_FALSE(rep.steps[1].passed);
    CHECK(rep.steps[1].detail.find("target disc path not found") != std::string::npos);
    CHECK_FALSE(rep.steps[2].passed);
    CHECK(rep.steps[2].detail.find("unsupported or unrecognized disc package format") !=
          std::string::npos);
    CHECK(rep.error_count == 2U);
    CHECK(HasIssueCategory(rep.issues, IssueCategory::kAssertionFailed));
  }

  fs::remove_all(scratch_root, ec);
}

TEST_CASE(
    "All shipped .playtest.toml templates and 7 real-hardware .reference.toml specs pass Sprint 9 "
    "audits",
    "[runtime][playtest][toml][refspec][sprint9]") {
  const fs::path playtest_dir =
      fs::path(__FILE__).parent_path().parent_path().parent_path() / "playtest";
  const fs::path template_dir = playtest_dir / "templates";
  const fs::path ref_dir = playtest_dir / "reference_specs";
  REQUIRE(fs::is_directory(template_dir));
  REQUIRE(fs::is_directory(ref_dir));

  // 1. Audit extended_bink_and_menu.playtest.toml (RES-MULTI-BINK):
  {
    const auto ext =
        PlaytestScript::LoadFromFile(template_dir / "extended_bink_and_menu.playtest.toml");
    INFO("err=" << ext.error_message);
    REQUIRE(ext.ok);
    CHECK(ext.script->name == "extended_bink_and_menu");
    CHECK(ext.script->default_max_ms >= 40000U);
    std::size_t capture_count = 0U;
    for (const PlaytestStep& st : ext.script->steps) {
      if (st.action == PlaytestAction::kCapture) {
        ++capture_count;
        CHECK(st.settle_non_black_swaps == 20U);
        CHECK(st.forbid_geometry_explosion == true);
      } else if (st.action == PlaytestAction::kAssertVisual) {
        CHECK(st.forbid_geometry_explosion == true);
      }
    }
    CHECK(capture_count == 4U);
  }

  // 2. Audit soak_streaming_stability.playtest.toml (Sprint #9 <= 3.5 GiB RSS, 0 hitches, 0
  //    underruns):
  {
    const auto soak =
        PlaytestScript::LoadFromFile(template_dir / "soak_streaming_stability.playtest.toml");
    INFO("err=" << soak.error_message);
    REQUIRE(soak.ok);
    CHECK(soak.script->name == "soak_streaming_stability");
    CHECK(soak.script->default_max_ms == 60000U);
    std::size_t capture_count = 0U;
    std::size_t perf_count = 0U;
    for (const PlaytestStep& st : soak.script->steps) {
      if (st.action == PlaytestAction::kCapture) {
        ++capture_count;
        CHECK(st.settle_non_black_swaps == 15U);
        CHECK(st.forbid_geometry_explosion == true);
      } else if (st.action == PlaytestAction::kAssertPerf) {
        ++perf_count;
        REQUIRE(st.max_rss_mib.has_value());
        CHECK(st.max_rss_mib.value_or(0.0) == Catch::Approx(3584.0));
        CHECK(st.max_hitches_100ms == 0U);
        CHECK(st.max_audio_underruns == 0U);
      }
    }
    CHECK(capture_count >= 5U);
    CHECK(perf_count >= 2U);
  }

  // 3. Audit multi_disc_swap_probe.playtest.toml:
  {
    const auto swap_tpl =
        PlaytestScript::LoadFromFile(template_dir / "multi_disc_swap_probe.playtest.toml");
    INFO("err=" << swap_tpl.error_message);
    REQUIRE(swap_tpl.ok);
    CHECK(swap_tpl.script->name == "multi_disc_swap_probe");
    CHECK(swap_tpl.script->default_max_ms == 30000U);
    bool saw_swap_disc = false;
    bool saw_perf_gate = false;
    for (const PlaytestStep& st : swap_tpl.script->steps) {
      if (st.action == PlaytestAction::kSwapDisc) {
        saw_swap_disc = true;
        CHECK(st.disc_path == "{DISC2}");
      } else if (st.action == PlaytestAction::kAssertPerf) {
        saw_perf_gate = true;
        CHECK(st.max_audio_underruns == 0U);
        REQUIRE(st.max_rss_mib.has_value());
        CHECK(st.max_rss_mib.value_or(0.0) == Catch::Approx(3584.0));
      }
    }
    CHECK(saw_swap_disc);
    CHECK(saw_perf_gate);
  }

  // 4. Audit all 7 real-hardware .reference.toml specs (Sprint #9 Ordered Step 4):
  struct ExpectedRefTitle {
    std::uint32_t title_id;
    std::string_view hex_id;
  };
  constexpr std::array<ExpectedRefTitle, 7U> k_anchor_titles = {{
      {.title_id = 0x394F07D4U, .hex_id = "394F07D4"},
      {.title_id = 0x434307D4U, .hex_id = "434307D4"},
      {.title_id = 0x43430840U, .hex_id = "43430840"},
      {.title_id = 0x4D53082DU, .hex_id = "4D53082D"},
      {.title_id = 0x4D530910U, .hex_id = "4D530910"},
      {.title_id = 0x4D530919U, .hex_id = "4D530919"},
      {.title_id = 0x545407F8U, .hex_id = "545407F8"},
  }};

  for (const auto& anchor : k_anchor_titles) {
    const fs::path spec_path = ref_dir / (std::string(anchor.hex_id) + ".reference.toml");
    INFO("spec=" << spec_path.string());
    REQUIRE(fs::is_regular_file(spec_path));

    std::ifstream raw_in(spec_path);
    const std::string raw_text((std::istreambuf_iterator<char>(raw_in)),
                               std::istreambuf_iterator<char>());
    const std::string host_home_prefix = std::string("/Us") + "ers/";
    CHECK(raw_text.find(host_home_prefix) == std::string::npos);

    const ReferenceSpecLoadResult loaded = LoadReferenceSpecFromFile(spec_path);
    INFO("err=" << loaded.error_message);
    REQUIRE(loaded.ok);
    const ReferenceSpec& spec = loaded.spec;

    CHECK(spec.title_id == anchor.title_id);
    CHECK_FALSE(spec.title_name.empty());
    CHECK_FALSE(spec.engine.empty());
    CHECK(spec.native_width >= 960U);
    CHECK(spec.native_width <= 1280U);
    CHECK(spec.native_height >= 540U);
    CHECK(spec.native_height <= 720U);
    CHECK(spec.native_fps >= 30.0);

    // Sprint #9 Ordered Step 4 real-hardware perceptual thresholds:
    CHECK(spec.min_structural_ssim >= 0.72);
    CHECK(spec.max_color_hist_distance <= 0.22);
    CHECK(spec.max_tile_seam_score <= 1.25);

    const ReferenceCheckpoint* early_gp = spec.FindCheckpoint("early_gameplay");
    REQUIRE(early_gp != nullptr);
    CHECK_FALSE(early_gp->expected_menu_inputs.empty());
    CHECK_FALSE(early_gp->local_reference_png.empty());
    CHECK_FALSE(fs::path(early_gp->local_reference_png).is_absolute());
    CHECK_FALSE(early_gp->visual_expectations.empty());
    CHECK_FALSE(early_gp->known_emulation_glitches_to_watch.empty());

    const ReferenceCheckpoint* heavy_lighting = spec.FindCheckpoint("heavy_lighting_stress");
    REQUIRE(heavy_lighting != nullptr);
    CHECK_FALSE(heavy_lighting->expected_menu_inputs.empty());
    CHECK_FALSE(heavy_lighting->local_reference_png.empty());
    CHECK_FALSE(fs::path(heavy_lighting->local_reference_png).is_absolute());
    CHECK_FALSE(heavy_lighting->visual_expectations.empty());
    CHECK_FALSE(heavy_lighting->known_emulation_glitches_to_watch.empty());
  }
}

// ============================================================================
// 14. Sprint #9 Soak Telemetry, Cold-Boot vs Steady-State Hitches, Reference
//     Parity, White-Canvas Geometry Guard & deep_gameplay_push Template
// ============================================================================

TEST_CASE(
    "Soak telemetry computes post-warmup RSS slope, separates cold-boot vs steady-state hitches, "
    "and serializes GPU/LRU metrics",
    "[runtime][playtest][perf][soak][sprint9]") {
  // 1. Flat steady-state plateau after steep 20% cold-boot ramp -> ~0 MiB/min RSS slope!
  {
    std::vector<RssSample> samples;
    samples.reserve(61U);
    // Minutes 0..2 (first 20% of 10-min soak): cold-boot allocation ramp 500 -> 1500 MiB.
    for (int m = 0; m < 12; ++m) {
      samples.push_back(RssSample{
          .elapsed_ms = static_cast<double>(m) * 10000.0,
          .rss_mib = 500.0 + (static_cast<double>(m) / 11.0) * 1000.0,
      });
    }
    // Minutes 2..10 (steady state): stable ~1500 MiB (+/- 1.5 MiB jitter).
    for (int s = 12; s <= 60; ++s) {
      const double jitter = ((s % 2) == 0) ? 1.5 : -1.5;
      samples.push_back(RssSample{
          .elapsed_ms = static_cast<double>(s) * 10000.0,
          .rss_mib = 1500.0 + jitter,
      });
    }
    std::uint64_t steady_cnt = 0U;
    double cutoff_ms = 0.0;
    const double slope =
        ComputeSteadyStateRssSlopeMiBPerMin(samples, 0.20, &steady_cnt, &cutoff_ms);
    CHECK(cutoff_ms == Catch::Approx(120000.0));
    CHECK(steady_cnt == 49U);
    CHECK(std::fabs(slope) < 0.25);
  }

  // 2. Sustained leak of +12.5 MiB/min during steady state (with non-uniform timestamps) is
  //    measured accurately via OLS after discarding the 20% warmup.
  {
    std::vector<RssSample> leaky_samples;
    // Warmup 0..60s (20% of 300s): noisy jump from 400 -> 1200 MiB.
    leaky_samples.push_back({.elapsed_ms = 0.0, .rss_mib = 400.0});
    leaky_samples.push_back({.elapsed_ms = 15000.0, .rss_mib = 950.0});
    leaky_samples.push_back({.elapsed_ms = 45000.0, .rss_mib = 1200.0});
    // Steady state 60s..300s (minutes 1..5): exact +12.5 MiB/min leak at irregular intervals.
    for (const double sec : {60.0, 75.0, 105.0, 150.0, 195.0, 240.0, 300.0}) {
      const double min_since_steady = (sec - 60.0) / 60.0;
      leaky_samples.push_back({
          .elapsed_ms = sec * 1000.0,
          .rss_mib = 1200.0 + (12.5 * min_since_steady),
      });
    }
    std::uint64_t steady_cnt = 0U;
    double cutoff_ms = 0.0;
    const double slope =
        ComputeSteadyStateRssSlopeMiBPerMin(leaky_samples, 0.20, &steady_cnt, &cutoff_ms);
    CHECK(cutoff_ms == Catch::Approx(60000.0));
    CHECK(steady_cnt == 7U);
    CHECK(slope == Catch::Approx(12.5).margin(1e-3));

    // Edge cases: empty / single sample / simultaneous timestamps -> 0.0 safely.
    CHECK(ComputeSteadyStateRssSlopeMiBPerMin({}) == Catch::Approx(0.0));
    const std::array<RssSample, 1U> one = {{{.elapsed_ms = 100.0, .rss_mib = 512.0}}};
    CHECK(ComputeSteadyStateRssSlopeMiBPerMin(one) == Catch::Approx(0.0));
    const std::array<RssSample, 2U> same_t = {{
        {.elapsed_ms = 500.0, .rss_mib = 512.0},
        {.elapsed_ms = 500.0, .rss_mib = 600.0},
    }};
    CHECK(ComputeSteadyStateRssSlopeMiBPerMin(same_t) == Catch::Approx(0.0));

    // 3. Separate cold-boot hitches vs steady-state hitches (> 100 ms).
    std::vector<double> frame_dt;
    std::vector<double> frame_ts;
    for (int i = 0; i < 100; ++i) {
      const double ts_ms = static_cast<double>(i) * 3000.0;  // 0..297s (300s run)
      double dt = 16.6;
      if (i == 1 || i == 3 || i == 8) {
        dt = 185.0;  // Cold-boot hitches (< 30s explicit warmup)
      }
      if (i == 40 || i == 85) {
        dt = 140.0;  // Steady-state hitches (>= 30s warmup)
      }
      frame_dt.push_back(dt);
      frame_ts.push_back(ts_ms);
    }

    const PlaytestPerfSummary perf_with_steady = ComputePerfSummaryWithSoakTelemetry(
        frame_dt, frame_ts, leaky_samples, 300000.0, 0.20, 30000.0);
    CHECK(perf_with_steady.sample_count == 100U);
    CHECK(perf_with_steady.hitches_gt_100ms == 5U);
    CHECK(perf_with_steady.cold_boot_hitches_gt_100ms == 3U);
    CHECK(perf_with_steady.steady_state_hitches_gt_100ms == 2U);
    CHECK(perf_with_steady.warmup_sample_count == 10U);
    CHECK(perf_with_steady.steady_state_sample_count == 90U);
    CHECK(perf_with_steady.warmup_cutoff_ms == Catch::Approx(30000.0));
    CHECK(perf_with_steady.steady_state_max_ms == Catch::Approx(140.0));
    CHECK(perf_with_steady.rss_start_mib == Catch::Approx(400.0));
    CHECK(perf_with_steady.rss_end_mib == Catch::Approx(1250.0));
    CHECK(perf_with_steady.final_rss_mib == Catch::Approx(1250.0));
    CHECK(perf_with_steady.peak_rss_mib == Catch::Approx(1250.0));
    CHECK(perf_with_steady.rss_slope_mib_per_min == Catch::Approx(12.5).margin(1e-3));
    CHECK(perf_with_steady.rss_sample_count == leaky_samples.size());
    CHECK(perf_with_steady.rss_steady_sample_count == 7U);

    // Clear the two steady-state hitches: cold-boot hitches stay isolated from steady-state!
    frame_dt[40] = 16.6;
    frame_dt[85] = 16.6;
    const PlaytestPerfSummary perf_cold_only = ComputePerfSummaryWithSoakTelemetry(
        frame_dt, frame_ts, leaky_samples, 300000.0, 0.20, 30000.0);
    CHECK(perf_cold_only.hitches_gt_100ms == 3U);
    CHECK(perf_cold_only.cold_boot_hitches_gt_100ms == 3U);
    CHECK(perf_cold_only.steady_state_hitches_gt_100ms == 0U);
    CHECK(perf_cold_only.steady_state_max_ms == Catch::Approx(16.6));
    CHECK(perf_cold_only.steady_state_p99_ms == Catch::Approx(16.6));

    // 4. Verify TOML schema parsing for warmup_ms, max_total_hitches_100ms &
    //    max_rss_slope_mib_per_min.
    const auto parsed = PlaytestScript::LoadFromString(R"(
name = "soak_schema_check"
default_max_ms = 120000
warmup_ms = 15000

[[steps]]
action = "assert_perf"
label = "check_soak_gates"
max_hitches_100ms = 0
max_total_hitches_100ms = 4
max_rss_mib = 3584.0
max_rss_slope_mib_per_min = 5.0
max_audio_underruns = 0
)");
    REQUIRE(parsed.ok);
    CHECK(parsed.script->warmup_ms == 15000U);
    REQUIRE(parsed.script->steps.size() == 1U);
    CHECK(parsed.script->steps[0].max_hitches_100ms == 0U);
    CHECK(parsed.script->steps[0].max_total_hitches_100ms == 4U);
    CHECK(parsed.script->steps[0].max_rss_slope_mib_per_min == Catch::Approx(5.0));

    CHECK_FALSE(PlaytestScript::LoadFromString(
                    "warmup_ms = -5\n[[steps]]\naction = 'wait'\nduration_ms = 10\n")
                    .ok);
    CHECK_FALSE(PlaytestScript::LoadFromString(
                    "[[steps]]\naction = 'assert_perf'\nmax_rss_slope_mib_per_min = -1.0\n")
                    .ok);

    // 5. Verify JSON report serializes soak perf + GPU/LRU + max_ms cap fields.
    PlaytestReport rep{};
    rep.ok = true;
    rep.passed = true;
    rep.terminated_by_max_ms_cap = true;
    rep.steps_total = 30U;
    rep.steps_skipped_by_cap = 12U;
    rep.perf = perf_cold_only;
    rep.gpu.backend_name = "metal4";
    rep.gpu.texture_cache_resident_bytes = 256ULL * 1024ULL * 1024ULL;
    rep.gpu.texture_cache_entries = 412U;
    rep.gpu.texture_cache_lru_evictions = 27U;
    rep.gpu.edram_private_resident_bytes = 64ULL * 1024ULL * 1024ULL;
    rep.gpu.edram_surface_evictions = 5U;
    rep.gpu.shader_archive_loaded = true;
    rep.gpu.shader_archive_binary_hits = 190U;
    rep.gpu.pipeline_hitches_gt_100ms = 0U;
    rep.gpu.pipeline_max_get_or_create_ms = 3.25;
    rep.gpu.async_specializations_completed = 64U;

    const std::string json = PlaytestHarness::SerializeReportJson(rep);
    CHECK(json.find(R"("terminated_by_max_ms_cap": true)") != std::string::npos);
    CHECK(json.find(R"("steps_total": 30)") != std::string::npos);
    CHECK(json.find(R"("steps_skipped_by_cap": 12)") != std::string::npos);
    CHECK(json.find(R"("cold_boot_hitches_gt_100ms": 3)") != std::string::npos);
    CHECK(json.find(R"("steady_state_hitches_gt_100ms": 0)") != std::string::npos);
    CHECK(json.find(R"("rss_start_mib": 400.00)") != std::string::npos);
    CHECK(json.find(R"("rss_end_mib": 1250.00)") != std::string::npos);
    CHECK(json.find(R"("rss_slope_mib_per_min": 12.5000)") != std::string::npos);
    CHECK(json.find(R"("texture_cache_resident_mib": 256.00)") != std::string::npos);
    CHECK(json.find(R"("texture_cache_lru_evictions": 27)") != std::string::npos);
    CHECK(json.find(R"("edram_private_resident_mib": 64.00)") != std::string::npos);
    CHECK(json.find(R"("shader_archive_loaded": true)") != std::string::npos);
    CHECK(json.find(R"("shader_archive_binary_hits": 190)") != std::string::npos);
  }
}

TEST_CASE(
    "PlaytestHarness handles --playtest-max-ms early cap on 30-min soak template cleanly with zero "
    "false failures",
    "[runtime][playtest][soak][e2e][sprint9]") {
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s9_max_ms_cap_e2e";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);

  const std::vector<std::byte> guest_xex = BuildInteractivePlaytestGuestXex2();
  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  // Multi-stage 30-minute soak script capped at 750 ms: early stages + assert_perf run, then the
  // 10-minute wait hits session_deadline cleanly -> passed=true, stop_reason="max_ms_cap",
  // terminated_by_max_ms_cap=true, steps_skipped_by_cap > 0, and populated RSS telemetry.
  const auto soak_script = PlaytestScript::LoadFromString(R"(
name = "capped_30min_soak_e2e"
default_max_ms = 1800000
sample_interval_ms = 4

[[steps]]
action = "wait"
label = "boot_settle"
duration_ms = 350
wait_swaps = 2

[[steps]]
action = "capture"
label = "title_screen"
settle_non_black_swaps = 5
forbid_geometry_explosion = true

[[steps]]
action = "assert_perf"
label = "early_perf_gate"
max_rss_mib = 4096.0
max_hitches_100ms = 0
max_audio_underruns = 0
max_rss_slope_mib_per_min = 500.0

[[steps]]
action = "wait"
label = "soak_10min_interval"
duration_ms = 600000
wait_swaps = 18000

[[steps]]
action = "capture"
label = "soak_checkpoint_10min"

[[steps]]
action = "assert_perf"
label = "soak_final_perf_gate"
max_rss_mib = 3584.0
max_hitches_100ms = 0
max_audio_underruns = 0
max_rss_slope_mib_per_min = 5.0
)");
  REQUIRE(soak_script.ok);

  PlaytestRunConfig run_cfg{};
  run_cfg.output_dir = scratch_root / "cap_run";
  run_cfg.max_ms = 750U;
  run_cfg.emit_auto_issues = true;

  const PlaytestReport rep = PlaytestHarness::RunXexBuffer("soak_cap_guest.xex", guest_xex, emu_cfg,
                                                           *soak_script.script, run_cfg);
  INFO("summary=" << rep.summary << " stop=" << rep.boot.stop_reason);
  REQUIRE(rep.boot.ok);
  CHECK_FALSE(rep.boot.crashed);
  CHECK(rep.passed);
  CHECK(rep.error_count == 0U);
  CHECK(rep.terminated_by_max_ms_cap);
  CHECK(rep.boot.stop_reason == "max_ms_cap");
  CHECK(rep.steps_total == 6U);
  CHECK(rep.steps_skipped_by_cap >= 2U);
  CHECK(rep.perf.rss_start_mib > 0.0);
  CHECK(rep.perf.rss_end_mib > 0.0);
  CHECK(rep.perf.peak_rss_mib >= rep.perf.rss_start_mib);
  CHECK(rep.perf.rss_sample_count >= 2U);

  REQUIRE(fs::is_regular_file(rep.report_json_path));
  {
    std::ifstream in(rep.report_json_path);
    const std::string json((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    CHECK(json.find(R"("passed": true)") != std::string::npos);
    CHECK(json.find(R"("terminated_by_max_ms_cap": true)") != std::string::npos);
    CHECK(json.find(R"("stop_reason": "max_ms_cap")") != std::string::npos);
    CHECK(json.find(R"("rss_slope_mib_per_min": )") != std::string::npos);
  }

  fs::remove_all(scratch_root, ec);
}

TEST_CASE(
    "ReferenceSpec checkpoint resolution, indexed PNG decode, and E2E ref_structural_ssim / "
    "ref_color_hist_distance parity",
    "[runtime][playtest][refspec][e2e][sprint9]") {
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s9_ref_parity_e2e";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);

  // 1. Tiny < 8px structural SSIM must never trigger clamp UB.
  const RgbaImage tiny = MakeSolidImage(4U, 4U, 80U, 140U, 200U);
  CHECK(FrameQualityAnalyzer::ComputeStructuralLumaSsim(tiny, tiny, 4U) ==
        Catch::Approx(1.0).margin(1e-4));

  // 2. Indexed/paletted PNG (color_type == 3 with PLTE + tRNS) decodes to exact RGBA8.
  {
    // Build a minimal 2x2 color_type=3 indexed PNG with stored DEFLATE.
    std::vector<std::uint8_t> png = {0x89U, 'P', 'N', 'G', 0x0DU, 0x0AU, 0x1AU, 0x0AU};
    const auto crc32 = [](std::span<const std::uint8_t> data) noexcept -> std::uint32_t {
      std::uint32_t c = 0xFFFFFFFFU;
      for (const std::uint8_t b : data) {
        c ^= b;
        for (int k = 0; k < 8; ++k) {
          c = ((c & 1U) != 0U) ? (0xEDB88320U ^ (c >> 1U)) : (c >> 1U);
        }
      }
      return c ^ 0xFFFFFFFFU;
    };
    const auto add_be32 = [&](std::uint32_t v) {
      png.push_back(static_cast<std::uint8_t>((v >> 24U) & 0xFFU));
      png.push_back(static_cast<std::uint8_t>((v >> 16U) & 0xFFU));
      png.push_back(static_cast<std::uint8_t>((v >> 8U) & 0xFFU));
      png.push_back(static_cast<std::uint8_t>(v & 0xFFU));
    };
    const auto add_chunk = [&](const char tag[4], std::span<const std::uint8_t> payload) {
      add_be32(static_cast<std::uint32_t>(payload.size()));
      const std::size_t start = png.size();
      png.insert(png.end(), tag, tag + 4);
      png.insert(png.end(), payload.begin(), payload.end());
      add_be32(crc32(std::span<const std::uint8_t>(png.data() + start, png.size() - start)));
    };
    const std::array<std::uint8_t, 13U> ihdr = {0U, 0U, 0U, 2U, 0U, 0U, 0U, 2U, 8U, 3U, 0U, 0U, 0U};
    const std::array<std::uint8_t, 6U> plte = {10U, 20U, 30U, 200U, 100U, 50U};
    const std::array<std::uint8_t, 2U> trns = {255U, 128U};
    // 2 scanlines of filter=0 + 2 palette indices = 6 raw bytes.
    const std::array<std::uint8_t, 6U> raw = {0U, 0U, 1U, 0U, 1U, 0U};
    std::uint32_t s1 = 1U;
    std::uint32_t s2 = 0U;
    for (const std::uint8_t b : raw) {
      s1 = (s1 + b) % 65521U;
      s2 = (s2 + s1) % 65521U;
    }
    const std::uint32_t adler = (s2 << 16U) | s1;
    const std::array<std::uint8_t, 17U> idat = {
        0x78U,
        0x01U,
        0x01U,
        0x06U,
        0x00U,
        0xF9U,
        0xFFU,
        raw[0],
        raw[1],
        raw[2],
        raw[3],
        raw[4],
        raw[5],
        static_cast<std::uint8_t>((adler >> 24U) & 0xFFU),
        static_cast<std::uint8_t>((adler >> 16U) & 0xFFU),
        static_cast<std::uint8_t>((adler >> 8U) & 0xFFU),
        static_cast<std::uint8_t>(adler & 0xFFU),
    };
    add_chunk("IHDR", ihdr);
    add_chunk("PLTE", plte);
    add_chunk("tRNS", trns);
    add_chunk("IDAT", idat);
    add_chunk("IEND", {});

    const PngDecodeResult dec = DecodePngRgba8(png);
    REQUIRE(dec.ok);
    REQUIRE(dec.image.width == 2U);
    REQUIRE(dec.image.height == 2U);
    CHECK(dec.image.rgba[0] == 10U);
    CHECK(dec.image.rgba[1] == 20U);
    CHECK(dec.image.rgba[2] == 30U);
    CHECK(dec.image.rgba[3] == 255U);
    CHECK(dec.image.rgba[4] == 200U);
    CHECK(dec.image.rgba[5] == 100U);
    CHECK(dec.image.rgba[6] == 50U);
    CHECK(dec.image.rgba[7] == 128U);
  }

  // 3. ResolveReferenceCheckpointPngPath handles canonical `.local-baselines/playtest/<TID>/
  //    reference/<checkpoint_id>.png` relative to ReferenceSpec ancestor root AND golden_dir.
  const fs::path fake_repo = scratch_root / "fake_repo";
  const fs::path fake_spec_path =
      fake_repo / "tests" / "playtest" / "reference_specs" / "584D0009.reference.toml";
  const fs::path fake_ref_png =
      fake_repo / ".local-baselines" / "playtest" / "584D0009" / "reference" / "title_screen.png";
  fs::create_directories(fake_spec_path.parent_path(), ec);
  REQUIRE(WritePngFile(fake_ref_png, MakeCleanSceneImage(160U, 90U)));

  ReferenceSpec spec{};
  spec.title_id = k_pt_title_id;  // 0x584D0009
  spec.title_name = "Synthetic Ref Parity Title";
  spec.native_width = 1280U;
  spec.native_height = 720U;
  spec.native_fps = 30.0;
  spec.min_structural_ssim = 0.72;
  spec.max_color_hist_distance = 0.22;
  spec.source_path = fake_spec_path;
  ReferenceCheckpoint cp{};
  cp.id = "title_screen";
  cp.local_reference_png = ".local-baselines/playtest/584D0009/reference/title_screen.png";
  spec.checkpoints.push_back(cp);

  const fs::path resolved_via_repo =
      PlaytestHarness::ResolveReferenceCheckpointPngPath("title_screen", k_pt_title_id, spec, {});
  CHECK(resolved_via_repo == fake_ref_png);

  const fs::path resolved_missing =
      PlaytestHarness::ResolveReferenceCheckpointPngPath("early_gameplay", k_pt_title_id, spec, {});
  CHECK(resolved_missing.empty());

  // 4. End-to-end live PlaytestHarness run computing ref_structural_ssim & ref_color_hist_distance
  //    against a real-hardware-style reference PNG (both passing match AND regression failure!).
  const std::vector<std::byte> guest_xex = BuildInteractivePlaytestGuestXex2();
  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  const auto cap_script = PlaytestScript::LoadFromString(R"(
name = "ref_parity_check"
default_max_ms = 3000

[[steps]]
action = "wait"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "title_screen"
)");
  REQUIRE(cap_script.ok);

  // First capture a clean baseline frame to synthesize a compressed/noisy real-hardware reference.
  PlaytestRunConfig base_cfg{};
  base_cfg.output_dir = scratch_root / "baseline_gen";
  base_cfg.max_ms = 3000U;
  base_cfg.emit_auto_issues = false;
  const PlaytestReport base_rep = PlaytestHarness::RunXexBuffer("ref_base.xex", guest_xex, emu_cfg,
                                                                *cap_script.script, base_cfg);
  REQUIRE(base_rep.boot.ok);
  REQUIRE(base_rep.frames.size() == 1U);
  const PngDecodeResult base_png = ReadPngFile(base_rep.frames[0].screenshot_path);
  REQUIRE(base_png.ok);

  // Add slight +/- 2 LSB H.264-like noise to simulate real-hardware capture keyframe.
  RgbaImage noisy_ref = base_png.image;
  for (std::size_t i = 0U; i < noisy_ref.pixel_count(); ++i) {
    const int d = ((i % 2U) == 0U) ? 2 : -2;
    for (std::size_t c = 0U; c < 3U; ++c) {
      noisy_ref.rgba[i * 4U + c] = static_cast<std::uint8_t>(
          std::clamp(static_cast<int>(noisy_ref.rgba[i * 4U + c]) + d, 0, 255));
    }
  }
  REQUIRE(WritePngFile(fake_ref_png, noisy_ref));

  // Matching run: resolves fake_ref_png via ReferenceSpec, passes perceptual thresholds cleanly!
  PlaytestRunConfig match_cfg{};
  match_cfg.output_dir = scratch_root / "match_run";
  match_cfg.reference_spec = spec;
  match_cfg.max_ms = 3000U;
  match_cfg.emit_auto_issues = true;
  const PlaytestReport match_rep = PlaytestHarness::RunXexBuffer(
      "ref_match.xex", guest_xex, emu_cfg, *cap_script.script, match_cfg);
  REQUIRE(match_rep.boot.ok);
  CHECK(match_rep.passed);
  CHECK(match_rep.error_count == 0U);
  REQUIRE(match_rep.frames.size() == 1U);
  CHECK(match_rep.frames[0].metrics.has_golden_comparison);
  CHECK(match_rep.frames[0].metrics.ref_structural_ssim >= 0.95);
  CHECK(match_rep.frames[0].metrics.ref_color_hist_distance < 0.15);
  CHECK(fs::is_regular_file(match_rep.frames[0].diff_path));

  // Regression run: press B (magenta bug) -> ref_structural_ssim & ref_color_hist_distance fail!
  const auto reg_script = PlaytestScript::LoadFromString(R"(
name = "ref_parity_regression"
default_max_ms = 3000

[[steps]]
action = "wait"
duration_ms = 500
wait_swaps = 2

[[steps]]
action = "press"
button = "B"
duration_ms = 80
release_after_ms = 40

[[steps]]
action = "wait"
duration_ms = 500
wait_swaps = 2

[[steps]]
action = "capture"
label = "title_screen"
)");
  REQUIRE(reg_script.ok);
  PlaytestRunConfig reg_cfg = match_cfg;
  reg_cfg.output_dir = scratch_root / "reg_run";
  const PlaytestReport reg_rep =
      PlaytestHarness::RunXexBuffer("ref_reg.xex", guest_xex, emu_cfg, *reg_script.script, reg_cfg);
  REQUIRE(reg_rep.boot.ok);
  CHECK_FALSE(reg_rep.passed);
  REQUIRE(reg_rep.frames.size() == 1U);
  CHECK(reg_rep.frames[0].metrics.has_golden_comparison);
  // Scene 9 (flat hot-pink magenta) is nearly isoluminant with Scene 0's sky-blue base
  // (Y ~ 105 vs ~102), so ref_structural_ssim drops moderately (< 0.85) while
  // ref_color_hist_distance explodes well above 0.50 and fails the checkpoint gate.
  CHECK(reg_rep.frames[0].metrics.ref_structural_ssim < 0.85);
  CHECK(reg_rep.frames[0].metrics.ref_color_hist_distance > 0.50);
  CHECK(HasIssueCategory(reg_rep.issues, IssueCategory::kGoldenSsimRegression));

  // Structural mismatch check: a high-contrast 16x16 checkerboard (4x4 after 4x downsample,
  // spanning every 8x8 SSIM window) drives ref_structural_ssim sharply below 0.30.
  RgbaImage struct_ref = base_png.image;
  for (std::uint32_t y = 0U; y < struct_ref.height; ++y) {
    for (std::uint32_t x = 0U; x < struct_ref.width; ++x) {
      const bool bright = (((x / 16U) + (y / 16U)) % 2U) == 0U;
      const std::uint8_t v = bright ? 240U : 15U;
      const std::size_t off = (static_cast<std::size_t>(y) * struct_ref.width + x) * 4U;
      struct_ref.rgba[off + 0U] = v;
      struct_ref.rgba[off + 1U] = v;
      struct_ref.rgba[off + 2U] = v;
      struct_ref.rgba[off + 3U] = 255U;
    }
  }
  CHECK(FrameQualityAnalyzer::ComputeStructuralLumaSsim(base_png.image, struct_ref, 4U) < 0.30);

  fs::remove_all(scratch_root, ec);
}

TEST_CASE(
    "Geometry explosion detector ignores pure-white cartoon canvases while catching real diagonal "
    "wedge explosions",
    "[runtime][playtest][visual][geometry_explosion][sprint9]") {
  const VisualAnalyzerThresholds thr{};

  const auto edge_fn = [](double px, double py, double x0, double y0, double x1,
                          double y1) noexcept {
    return (px - x0) * (y1 - y0) - (py - y0) * (x1 - x0);
  };

  // 1. NEGATIVE (Sprint #9 live probe regression): Colorful cartoon characters with sharp oblique
  //    pointed wings on a pure white #FFFFFF background (mirroring Viva Pinata swap_400).
  for (const double body_scale : {0.16, 0.28}) {
    RgbaImage cartoon = MakeSolidImage(640U, 360U, 255U, 255U, 255U, 255U);
    for (std::uint32_t y = 0U; y < cartoon.height; ++y) {
      const double py = (static_cast<double>(y) + 0.5) / static_cast<double>(cartoon.height);
      for (std::uint32_t x = 0U; x < cartoon.width; ++x) {
        const double px = (static_cast<double>(x) + 0.5) / static_cast<double>(cartoon.width);
        const std::size_t off = (static_cast<std::size_t>(y) * cartoon.width + x) * 4U;

        // Pointed translucent diagonal feather wings shooting up-left / up-right from body.
        const auto in_tri = [&](double x0, double y0, double x1, double y1, double x2, double y2) {
          const double area = edge_fn(x2, y2, x0, y0, x1, y1);
          const double w0 = edge_fn(px, py, x1, y1, x2, y2) / area;
          const double w1 = edge_fn(px, py, x2, y2, x0, y0) / area;
          const double w2 = 1.0 - w0 - w1;
          return w0 >= 0.0 && w1 >= 0.0 && w2 >= 0.0;
        };
        if (in_tri(0.45, 0.45, 0.30, 0.18, 0.48, 0.38) ||
            in_tri(0.47, 0.44, 0.43, 0.10, 0.51, 0.38) ||
            in_tri(0.50, 0.45, 0.62, 0.22, 0.55, 0.48)) {
          cartoon.rgba[off + 0U] = 240U;
          cartoon.rgba[off + 1U] = 246U;
          cartoon.rgba[off + 2U] = 250U;
        }

        // Colorful chevron-striped oval cartoon character body.
        const double dx = (px - 0.50) / body_scale;
        const double dy = (py - 0.60) / (body_scale * 1.15);
        if ((dx * dx + dy * dy) <= 1.0) {
          const bool stripe = (((x / 6U) + (y / 5U)) % 2U) == 0U;
          cartoon.rgba[off + 0U] = stripe ? 20U : 110U;
          cartoon.rgba[off + 1U] = stripe ? 130U : 210U;
          cartoon.rgba[off + 2U] = 240U;
        }
        // Second colorful piñata character bottom-right with pink/yellow/cyan stripes.
        const double dx2 = (px - 0.78) / (body_scale * 1.1);
        const double dy2 = (py - 0.84) / (body_scale * 0.9);
        if ((dx2 * dx2 + dy2 * dy2) <= 1.0) {
          const std::uint32_t band = ((x + y) / 7U) % 3U;
          cartoon.rgba[off + 0U] = (band == 0U) ? 245U : ((band == 1U) ? 240U : 50U);
          cartoon.rgba[off + 1U] = (band == 0U) ? 220U : ((band == 1U) ? 70U : 190U);
          cartoon.rgba[off + 2U] = (band == 0U) ? 35U : ((band == 1U) ? 220U : 240U);
        }
      }
    }
    const FrameVisualMetrics cm = FrameQualityAnalyzer::Analyze(cartoon);
    INFO("body_scale=" << body_scale << " span_ratio=" << cm.geometry_explosion_flat_span_ratio);
    CHECK(cm.geometry_explosion_flat_span_ratio < thr.max_geometry_explosion_span_ratio);
    CHECK_FALSE(HasIssueCategory(
        FrameQualityAnalyzer::DetectVisualAnomalies(cm, 0U, 1U, "cartoon_white.png", "", thr),
        IssueCategory::kGeometryExplosionSuspect));
  }

  // 2. POSITIVE: Real corrupted diagonal mid-tone polygon wedges rendered over a PURE WHITE
  //    #FFFFFF background MUST still be strictly caught as kGeometryExplosionSuspect!
  RgbaImage wedges_on_white = MakeExplodedWedgeImage(640U, 360U, /*gouraud_shaded=*/true);
  for (std::size_t i = 0U; i < wedges_on_white.pixel_count(); ++i) {
    const std::size_t off = i * 4U;
    if (wedges_on_white.rgba[off] == 8U && wedges_on_white.rgba[off + 1U] == 10U &&
        wedges_on_white.rgba[off + 2U] == 14U) {
      wedges_on_white.rgba[off + 0U] = 255U;
      wedges_on_white.rgba[off + 1U] = 255U;
      wedges_on_white.rgba[off + 2U] = 255U;
    }
  }
  const FrameVisualMetrics ww_m = FrameQualityAnalyzer::Analyze(wedges_on_white);
  INFO("wedges_on_white span_ratio=" << ww_m.geometry_explosion_flat_span_ratio);
  CHECK(ww_m.geometry_explosion_flat_span_ratio > thr.max_geometry_explosion_span_ratio);
  CHECK(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(ww_m, 0U, 1U, "wedges_white.png", "", thr),
      IssueCategory::kGeometryExplosionSuspect));
}

TEST_CASE(
    "deep_gameplay_push.playtest.toml and soak_streaming_stability.playtest.toml satisfy Sprint 9 "
    "title-agnostic gameplay & soak contracts",
    "[runtime][playtest][toml][sprint9]") {
  const fs::path template_dir =
      fs::path(__FILE__).parent_path().parent_path().parent_path() / "playtest" / "templates";

  // 1. Audit deep_gameplay_push.playtest.toml:
  {
    const fs::path push_path = template_dir / "deep_gameplay_push.playtest.toml";
    const auto loaded = PlaytestScript::LoadFromFile(push_path);
    INFO("err=" << loaded.error_message);
    REQUIRE(loaded.ok);
    REQUIRE(loaded.script != nullptr);

    const PlaytestScript& s = *loaded.script;
    CHECK(s.name == "deep_gameplay_push");
    CHECK(s.default_max_ms == 120000U);

    std::vector<std::string> capture_labels;
    std::uint16_t seen_buttons = 0U;
    std::size_t analog_waves = 0U;
    std::size_t perf_gates = 0U;
    bool saw_rss_slope_gate = false;
    for (const PlaytestStep& st : s.steps) {
      if (st.action == PlaytestAction::kCapture) {
        capture_labels.push_back(st.label);
        CHECK(st.settle_non_black_swaps == 20U);
        CHECK(st.forbid_geometry_explosion == true);
      } else if (st.action == PlaytestAction::kAssertVisual) {
        CHECK(st.forbid_geometry_explosion == true);
      } else if (st.action == PlaytestAction::kPress) {
        seen_buttons |= st.button_mask;
      } else if (st.action == PlaytestAction::kAnalog) {
        ++analog_waves;
      } else if (st.action == PlaytestAction::kAssertPerf) {
        ++perf_gates;
        CHECK(st.max_rss_mib.value_or(0.0) == Catch::Approx(3584.0));
        CHECK(st.max_audio_underruns == 0U);
        if (st.max_rss_slope_mib_per_min.has_value()) {
          saw_rss_slope_gate = true;
        }
      }
    }

    CHECK(std::ranges::find(capture_labels, "title_screen") != capture_labels.end());
    CHECK(std::ranges::find(capture_labels, "main_menu") != capture_labels.end());
    CHECK(std::ranges::find(capture_labels, "opening_scene") != capture_labels.end());
    CHECK(std::ranges::find(capture_labels, "early_gameplay") != capture_labels.end());
    CHECK(std::ranges::find(capture_labels, "heavy_lighting_stress") != capture_labels.end());
    CHECK((seen_buttons & xello::hid::xinput_button_start) != 0U);
    CHECK((seen_buttons & xello::hid::xinput_button_a) != 0U);
    CHECK((seen_buttons & xello::hid::xinput_button_dpad_down) != 0U);
    CHECK((seen_buttons & xello::hid::xinput_button_dpad_up) != 0U);
    CHECK((seen_buttons & xello::hid::xinput_button_right_shoulder) != 0U);
    CHECK(analog_waves >= 3U);
    CHECK(perf_gates >= 3U);
    CHECK(saw_rss_slope_gate);
  }

  // 2. Audit soak_streaming_stability.playtest.toml steady-state RSS slope gates:
  {
    const auto soak =
        PlaytestScript::LoadFromFile(template_dir / "soak_streaming_stability.playtest.toml");
    REQUIRE(soak.ok);
    std::size_t slope_gates = 0U;
    for (const PlaytestStep& st : soak.script->steps) {
      if (st.action == PlaytestAction::kAssertPerf && st.max_rss_slope_mib_per_min.has_value()) {
        ++slope_gates;
        CHECK(*st.max_rss_slope_mib_per_min <= 5.0);
      }
    }
    CHECK(slope_gates >= 3U);
  }
}

// ============================================================================
// 15. Sprint #10 Wave 2: Engine-Agnostic UI Chroma/Fill, Layout/Positioning,
//     Border Clipping, Hard-Cut Flat Occlusion Bands & [[checkpoints.ui_rois]]
// ============================================================================

TEST_CASE(
    "FrameQualityAnalyzer UI ROI assertions catch empty health bar, shifted widgets, and "
    "border-clipped text",
    "[runtime][playtest][roi][ui_layout][sprint10]") {
  // Build a 320x180 dark game HUD canvas with:
  //   - Red health bar inside ROI [0.10, 0.80, 0.40, 0.90] (px x=[32..128], y=[144..162])
  //   - Centered circular orb widget inside ROI [0.40, 0.15, 0.60, 0.45] (px x=[128..192],
  //   y=[27..81])
  //   - Properly inset text glyphs inside ROI [0.65, 0.15, 0.95, 0.45] (px x=[208..304],
  //   y=[27..81])
  RgbaImage good_hud = MakeSolidImage(320U, 180U, 6U, 6U, 8U, 255U);

  // 1. Vibrant red horizontal health bar centered in [32..128, 144..162].
  for (std::uint32_t y = 147U; y < 159U; ++y) {
    for (std::uint32_t x = 36U; x < 124U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      good_hud.rgba[off + 0U] = 215U;
      good_hud.rgba[off + 1U] = 28U;
      good_hud.rgba[off + 2U] = 24U;
    }
  }

  // 2. Symmetrically centered glowing orb in [128..192, 27..81] (center at x=160, y=54).
  for (std::uint32_t y = 27U; y < 81U; ++y) {
    for (std::uint32_t x = 128U; x < 192U; ++x) {
      const double dx = (static_cast<double>(x) + 0.5) - 160.0;
      const double dy = (static_cast<double>(y) + 0.5) - 54.0;
      const double r2 = dx * dx + dy * dy;
      if (r2 <= 18.0 * 18.0) {
        const double falloff = 1.0 - std::sqrt(r2) / 22.0;
        const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
        good_hud.rgba[off + 0U] = static_cast<std::uint8_t>(220.0 * falloff);
        good_hud.rgba[off + 1U] = static_cast<std::uint8_t>(205.0 * falloff);
        good_hud.rgba[off + 2U] = static_cast<std::uint8_t>(160.0 * falloff);
      }
    }
  }

  // 3. Cleanly inset text banner in [208..304, 27..81] (6 px margin on every side -> 0% clip).
  for (std::uint32_t y = 38U; y < 70U; ++y) {
    for (std::uint32_t x = 220U; x < 292U; ++x) {
      if ((((x - 220U) / 6U) % 2U) == 0U && (((y - 38U) / 5U) % 2U) == 0U) {
        const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
        good_hud.rgba[off + 0U] = 235U;
        good_hud.rgba[off + 1U] = 235U;
        good_hud.rgba[off + 2U] = 240U;
      }
    }
  }

  PlaytestRoiAssertion health_roi{};
  health_roi.name = "health_bar";
  health_roi.x0 = 0.10;
  health_roi.y0 = 0.80;
  health_roi.x1 = 0.40;
  health_roi.y1 = 0.90;
  health_roi.dominant_channel = "red";
  health_roi.min_channel_dominance_ratio = 2.0;
  health_roi.min_r_mean = 80.0;
  health_roi.max_g_mean = 40.0;
  health_roi.max_b_mean = 40.0;
  health_roi.min_saturation = 0.40;
  health_roi.min_centroid_x = 0.35;
  health_roi.max_centroid_x = 0.65;

  PlaytestRoiAssertion orb_roi{};
  orb_roi.name = "center_orb";
  orb_roi.x0 = 0.40;
  orb_roi.y0 = 0.15;
  orb_roi.x1 = 0.60;
  orb_roi.y1 = 0.45;
  orb_roi.min_centroid_x = 0.40;
  orb_roi.max_centroid_x = 0.60;
  orb_roi.min_centroid_y = 0.40;
  orb_roi.max_centroid_y = 0.60;
  orb_roi.max_horizontal_asymmetry = 0.05;

  PlaytestRoiAssertion text_roi{};
  text_roi.name = "hud_text_box";
  text_roi.x0 = 0.65;
  text_roi.y0 = 0.15;
  text_roi.x1 = 0.95;
  text_roi.y1 = 0.45;
  text_roi.max_border_clip_ratio = 0.05;

  const std::vector<PlaytestRoiAssertion> all_rois = {health_roi, orb_roi, text_roi};

  // Baseline healthy HUD passes all chroma, positioning, symmetry & border-clip assertions.
  const auto baseline_issues =
      FrameQualityAnalyzer::EvaluateRoiAssertions(good_hud, all_rois, 0U, 1U);
  CHECK(baseline_issues.empty());

  // Verify direct FrameVisualMetrics fields on cropped ROIs.
  const FrameVisualMetrics health_m = FrameQualityAnalyzer::Analyze(
      FrameQualityAnalyzer::CropNormalizedRoi(good_hud, 0.10, 0.80, 0.40, 0.90));
  CHECK(health_m.dominant_channel == "red");
  CHECK(health_m.channel_dominance_ratio > 3.0);
  CHECK(health_m.mean_saturation > 0.45);
  CHECK(health_m.active_bbox_norm[0] > 0.01);
  CHECK(health_m.active_bbox_norm[2] < 0.99);

  const FrameVisualMetrics orb_m = FrameQualityAnalyzer::Analyze(
      FrameQualityAnalyzer::CropNormalizedRoi(good_hud, 0.40, 0.15, 0.60, 0.45));
  CHECK(orb_m.luma_centroid_norm[0] == Catch::Approx(0.50).margin(0.03));
  CHECK(orb_m.luma_centroid_norm[1] == Catch::Approx(0.50).margin(0.03));
  CHECK(orb_m.edge_centroid_norm[0] == Catch::Approx(0.50).margin(0.05));
  CHECK(orb_m.horizontal_asymmetry < 0.02);

  // (a) Empty / blackened health bar fails dominant_channel="red", min_channel_dominance_ratio,
  //     min_r_mean, and min_saturation!
  RgbaImage empty_health = good_hud;
  for (std::uint32_t y = 144U; y < 162U; ++y) {
    for (std::uint32_t x = 32U; x < 128U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      empty_health.rgba[off + 0U] = 10U;
      empty_health.rgba[off + 1U] = 10U;
      empty_health.rgba[off + 2U] = 10U;
    }
  }
  const auto empty_issues =
      FrameQualityAnalyzer::EvaluateRoiAssertions(empty_health, all_rois, 1U, 2U);
  bool saw_dom_ch = false;
  bool saw_dom_ratio = false;
  bool saw_min_r = false;
  bool saw_min_sat = false;
  for (const auto& iss : empty_issues) {
    CHECK(iss.severity == IssueSeverity::kError);
    CHECK(iss.category == IssueCategory::kAssertionFailed);
    if (iss.diagnosis.find("roi 'health_bar' dominant_channel") != std::string::npos) {
      saw_dom_ch = true;
    }
    if (iss.diagnosis.find("roi 'health_bar' min_channel_dominance_ratio") != std::string::npos) {
      saw_dom_ratio = true;
    }
    if (iss.diagnosis.find("roi 'health_bar' min_r_mean") != std::string::npos) {
      saw_min_r = true;
    }
    if (iss.diagnosis.find("roi 'health_bar' min_saturation") != std::string::npos) {
      saw_min_sat = true;
    }
  }
  CHECK(saw_dom_ch);
  CHECK(saw_dom_ratio);
  CHECK(saw_min_r);
  CHECK(saw_min_sat);

  // (b) Shifted UI widget (orb shifted far right inside its ROI) fails max_centroid_x &
  //     max_horizontal_asymmetry; shifted far left fails min_centroid_x!
  RgbaImage shifted_right = good_hud;
  for (std::uint32_t y = 27U; y < 81U; ++y) {
    for (std::uint32_t x = 128U; x < 192U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      shifted_right.rgba[off + 0U] = 6U;
      shifted_right.rgba[off + 1U] = 6U;
      shifted_right.rgba[off + 2U] = 8U;
      const double dx = (static_cast<double>(x) + 0.5) - 180.0;
      const double dy = (static_cast<double>(y) + 0.5) - 54.0;
      if (dx * dx + dy * dy <= 11.0 * 11.0) {
        shifted_right.rgba[off + 0U] = 225U;
        shifted_right.rgba[off + 1U] = 210U;
        shifted_right.rgba[off + 2U] = 170U;
      }
    }
  }
  const auto shift_r_issues =
      FrameQualityAnalyzer::EvaluateRoiAssertions(shifted_right, all_rois, 2U, 3U);
  bool saw_max_cx = false;
  bool saw_asym = false;
  for (const auto& iss : shift_r_issues) {
    if (iss.diagnosis.find("roi 'center_orb' max_centroid_x") != std::string::npos) {
      saw_max_cx = true;
    }
    if (iss.diagnosis.find("roi 'center_orb' max_horizontal_asymmetry") != std::string::npos) {
      saw_asym = true;
    }
  }
  CHECK(saw_max_cx);
  CHECK(saw_asym);

  RgbaImage shifted_left = good_hud;
  for (std::uint32_t y = 27U; y < 81U; ++y) {
    for (std::uint32_t x = 128U; x < 192U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      shifted_left.rgba[off + 0U] = 6U;
      shifted_left.rgba[off + 1U] = 6U;
      shifted_left.rgba[off + 2U] = 8U;
      const double dx = (static_cast<double>(x) + 0.5) - 140.0;
      const double dy = (static_cast<double>(y) + 0.5) - 54.0;
      if (dx * dx + dy * dy <= 11.0 * 11.0) {
        shifted_left.rgba[off + 0U] = 225U;
        shifted_left.rgba[off + 1U] = 210U;
        shifted_left.rgba[off + 2U] = 170U;
      }
    }
  }
  const auto shift_l_issues =
      FrameQualityAnalyzer::EvaluateRoiAssertions(shifted_left, all_rois, 3U, 4U);
  bool saw_min_cx = false;
  for (const auto& iss : shift_l_issues) {
    if (iss.diagnosis.find("roi 'center_orb' min_centroid_x") != std::string::npos) {
      saw_min_cx = true;
    }
  }
  CHECK(saw_min_cx);

  // (c) Clipped UI text colliding with the right/top borders fails max_border_clip_ratio!
  RgbaImage clipped_text = good_hud;
  for (std::uint32_t y = 27U; y < 75U; ++y) {
    for (std::uint32_t x = 290U; x < 304U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      clipped_text.rgba[off + 0U] = 240U;
      clipped_text.rgba[off + 1U] = 240U;
      clipped_text.rgba[off + 2U] = 245U;
    }
  }
  const auto clip_issues =
      FrameQualityAnalyzer::EvaluateRoiAssertions(clipped_text, all_rois, 4U, 5U);
  bool saw_border_clip = false;
  for (const auto& iss : clip_issues) {
    if (iss.diagnosis.find("roi 'hud_text_box' max_border_clip_ratio") != std::string::npos) {
      saw_border_clip = true;
    }
  }
  CHECK(saw_border_clip);

  // Verify luma_centroid_norm fallback when edge_energy <= 0.002 (very smooth low-edge gradient).
  RgbaImage gentle_grad = MakeSolidImage(64U, 64U, 0U, 0U, 0U, 255U);
  for (std::uint32_t y = 0U; y < 64U; ++y) {
    for (std::uint32_t x = 0U; x < 64U; ++x) {
      const auto v = static_cast<std::uint8_t>((x * 10U) / 63U);
      const std::size_t off = (static_cast<std::size_t>(y) * 64U + x) * 4U;
      gentle_grad.rgba[off + 0U] = v;
      gentle_grad.rgba[off + 1U] = v;
      gentle_grad.rgba[off + 2U] = v;
    }
  }
  const FrameVisualMetrics gentle_m = FrameQualityAnalyzer::Analyze(gentle_grad);
  CHECK(gentle_m.edge_energy <= 0.002);
  CHECK(gentle_m.luma_centroid_norm[0] > 0.60);
  PlaytestRoiAssertion grad_roi{};
  grad_roi.name = "gentle_grad";
  grad_roi.max_centroid_x = 0.55;
  const auto grad_issues =
      FrameQualityAnalyzer::EvaluateRoiAssertions(gentle_grad, std::span(&grad_roi, 1U));
  REQUIRE(grad_issues.size() == 1U);
  CHECK(grad_issues[0].diagnosis.find("max_centroid_x") != std::string::npos);
}

TEST_CASE(
    "FrameQualityAnalyzer detects hard-cut flat occlusion bands with zero false positives on "
    "letterbox, pillarbox, and monochrome logos",
    "[runtime][playtest][visual][flat_occlusion][sprint10]") {
  const VisualAnalyzerThresholds thr{};
  CHECK(static_cast<std::uint8_t>(IssueCategory::kFlatOcclusionBand) == 15U);
  CHECK(ToString(IssueCategory::kFlatOcclusionBand) == "flat_occlusion_band");
  CHECK(thr.max_flat_occlusion_band_ratio == Catch::Approx(0.08));

  // Helper: rich textured 3D-like scene with high unique_colors_5bit (>= 200) and zero occlusion.
  const auto make_rich_scene = [](std::uint32_t w, std::uint32_t h) -> RgbaImage {
    RgbaImage img = MakeTextured3dRoadSceneImage(w, h);
    // Warm orange torch glow in the mid-frame to ensure diverse 5-bit color palette.
    for (std::uint32_t y = h / 4U; y < (h * 3U) / 4U; ++y) {
      for (std::uint32_t x = w / 5U; x < (w * 4U) / 5U; ++x) {
        const std::size_t off = (static_cast<std::size_t>(y) * w + x) * 4U;
        const double wave = 0.5 + 0.5 * std::sin(static_cast<double>(x) * 0.07) *
                                      std::cos(static_cast<double>(y) * 0.09);
        img.rgba[off + 0U] = static_cast<std::uint8_t>(std::clamp(
            static_cast<int>(img.rgba[off + 0U]) + static_cast<int>(55.0 * wave), 0, 255));
      }
    }
    return img;
  };

  // 1. Clean rich textured 3D scene has 0.0 flat occlusion band ratio.
  const RgbaImage clean_3d = make_rich_scene(320U, 180U);
  const FrameVisualMetrics clean_m = FrameQualityAnalyzer::Analyze(clean_3d);
  CHECK(clean_m.unique_colors_5bit >= 48U);
  CHECK(clean_m.flat_occlusion_band_ratio == Catch::Approx(0.0));
  CHECK(clean_m.flat_occlusion_band_orientation == "none");
  CHECK_FALSE(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(clean_m, 0U, 1U, "clean_3d.png", "", thr),
      IssueCategory::kFlatOcclusionBand));

  // 2. POSITIVE (Horizontal): Hard-cut dark occlusion band across bottom 28% (y in [0.72..1.0],
  //    x in [0.35..1.0]) mirrors real Overlook Road scissor/overlay regression!
  RgbaImage horiz_occluded = clean_3d;
  for (std::uint32_t y = 130U; y < 180U; ++y) {
    for (std::uint32_t x = 112U; x < 320U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      horiz_occluded.rgba[off + 0U] = 22U;
      horiz_occluded.rgba[off + 1U] = 22U;
      horiz_occluded.rgba[off + 2U] = 28U;
    }
  }
  const FrameVisualMetrics h_occ_m = FrameQualityAnalyzer::Analyze(horiz_occluded);
  INFO("h_occ ratio=" << h_occ_m.flat_occlusion_band_ratio
                      << " orient=" << h_occ_m.flat_occlusion_band_orientation);
  CHECK(h_occ_m.flat_occlusion_band_ratio > thr.max_flat_occlusion_band_ratio);
  CHECK(h_occ_m.max_abrupt_edge_run_ratio >= 0.60);
  CHECK(h_occ_m.flat_occlusion_band_orientation == "horizontal");
  CHECK(h_occ_m.flat_occlusion_band_bounds_norm[1] > 0.68);
  CHECK(h_occ_m.flat_occlusion_band_bounds_norm[3] == Catch::Approx(1.0));
  const auto h_occ_issues =
      FrameQualityAnalyzer::DetectVisualAnomalies(h_occ_m, 1U, 2U, "h_occ.png", "", thr);
  REQUIRE(HasIssueCategory(h_occ_issues, IssueCategory::kFlatOcclusionBand));
  for (const auto& iss : h_occ_issues) {
    if (iss.category == IssueCategory::kFlatOcclusionBand) {
      CHECK(iss.severity == IssueSeverity::kWarning);
      CHECK(iss.suggested_subsystem ==
            "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / overlay draw)");
    }
  }

  // 3. POSITIVE (Vertical): Hard-cut dark occlusion band across right 25% of frame!
  RgbaImage vert_occluded = clean_3d;
  for (std::uint32_t y = 0U; y < 180U; ++y) {
    for (std::uint32_t x = 240U; x < 320U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      vert_occluded.rgba[off + 0U] = 18U;
      vert_occluded.rgba[off + 1U] = 20U;
      vert_occluded.rgba[off + 2U] = 24U;
    }
  }
  const FrameVisualMetrics v_occ_m = FrameQualityAnalyzer::Analyze(vert_occluded);
  CHECK(v_occ_m.flat_occlusion_band_ratio > thr.max_flat_occlusion_band_ratio);
  CHECK(v_occ_m.flat_occlusion_band_orientation == "vertical");
  CHECK(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(v_occ_m, 2U, 3U, "v_occ.png", "", thr),
      IssueCategory::kFlatOcclusionBand));

  // 4. NEGATIVE A: Symmetric pure-black 2.35:1 cinematic letterbox bars MUST score 0.0!
  RgbaImage letterbox = clean_3d;
  for (std::uint32_t y = 0U; y < 26U; ++y) {
    for (std::uint32_t x = 0U; x < 320U; ++x) {
      const std::size_t top_off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      const std::size_t bot_off = (static_cast<std::size_t>(180U - 1U - y) * 320U + x) * 4U;
      letterbox.rgba[top_off + 0U] = 0U;
      letterbox.rgba[top_off + 1U] = 0U;
      letterbox.rgba[top_off + 2U] = 0U;
      letterbox.rgba[bot_off + 0U] = 0U;
      letterbox.rgba[bot_off + 1U] = 0U;
      letterbox.rgba[bot_off + 2U] = 0U;
    }
  }
  const FrameVisualMetrics lb_m = FrameQualityAnalyzer::Analyze(letterbox);
  CHECK(lb_m.unique_colors_5bit >= 48U);
  CHECK(lb_m.flat_occlusion_band_ratio == Catch::Approx(0.0));
  CHECK(lb_m.flat_occlusion_band_orientation == "none");
  CHECK_FALSE(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(lb_m, 3U, 4U, "letterbox.png", "", thr),
      IssueCategory::kFlatOcclusionBand));

  // 5. NEGATIVE B: Symmetric pure-black 4:3 pillarbox bars MUST score 0.0!
  RgbaImage pillarbox = MakeCleanSceneImage(320U, 180U);
  for (std::uint32_t y = 0U; y < 180U; ++y) {
    for (std::uint32_t x = 0U; x < 44U; ++x) {
      const std::size_t l_off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      const std::size_t r_off = (static_cast<std::size_t>(y) * 320U + (320U - 1U - x)) * 4U;
      pillarbox.rgba[l_off + 0U] = 0U;
      pillarbox.rgba[l_off + 1U] = 0U;
      pillarbox.rgba[l_off + 2U] = 0U;
      pillarbox.rgba[r_off + 0U] = 0U;
      pillarbox.rgba[r_off + 1U] = 0U;
      pillarbox.rgba[r_off + 2U] = 0U;
    }
  }
  const FrameVisualMetrics pb_m = FrameQualityAnalyzer::Analyze(pillarbox);
  CHECK(pb_m.flat_occlusion_band_ratio == Catch::Approx(0.0));
  CHECK_FALSE(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(pb_m, 4U, 5U, "pillarbox.png", "", thr),
      IssueCategory::kFlatOcclusionBand));

  // 6. NEGATIVE C: Sparse / monochrome logo canvas (`unique_colors_5bit < 48`) MUST score 0.0!
  RgbaImage mono_logo = MakeSolidImage(320U, 180U, 12U, 12U, 12U, 255U);
  for (std::uint32_t y = 50U; y < 120U; ++y) {
    for (std::uint32_t x = 60U; x < 260U; ++x) {
      const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
      mono_logo.rgba[off + 0U] = 230U;
      mono_logo.rgba[off + 1U] = 230U;
      mono_logo.rgba[off + 2U] = 230U;
    }
  }
  const FrameVisualMetrics logo_m = FrameQualityAnalyzer::Analyze(mono_logo);
  CHECK(logo_m.unique_colors_5bit < 48U);
  CHECK(logo_m.flat_occlusion_band_ratio == Catch::Approx(0.0));
  CHECK_FALSE(HasIssueCategory(
      FrameQualityAnalyzer::DetectVisualAnomalies(logo_m, 5U, 6U, "mono_logo.png", "", thr),
      IssueCategory::kFlatOcclusionBand));

  // 7. ROI-level max_flat_occlusion_band_ratio catches the band inside an ROI check too!
  PlaytestRoiAssertion full_roi{};
  full_roi.name = "viewport";
  full_roi.max_flat_occlusion_band_ratio = 0.08;
  const auto roi_occ_issues =
      FrameQualityAnalyzer::EvaluateRoiAssertions(horiz_occluded, std::span(&full_roi, 1U));
  REQUIRE(roi_occ_issues.size() == 1U);
  CHECK(roi_occ_issues[0].diagnosis.find("max_flat_occlusion_band_ratio") != std::string::npos);
}

TEST_CASE(
    "TOML parsing for extended [[steps.roi]], [[checkpoints.ui_rois]], 394F07D4 spec, JSON "
    "serialization & live reference_spec ui_rois auto-evaluation",
    "[runtime][playtest][toml][refspec][ui_layout][sprint10]") {
  // 1. Parse all extended [[steps.roi]] fields and step-level flat_occlusion_band controls.
  constexpr std::string_view k_script_toml = R"(
name = "ui_layout_full_parse"
default_max_ms = 5000

[[steps]]
action = "capture"
label = "hud_frame"
forbid_flat_occlusion_band = true
max_flat_occlusion_band_ratio = 0.06

  [[steps.roi]]
  name = "health_bar"
  x0 = 0.10
  y0 = 0.84
  x1 = 0.29
  y1 = 0.88
  min_r_mean = 70.0
  max_r_mean = 245.0
  min_g_mean = 0.0
  max_g_mean = 65.0
  min_b_mean = 0.0
  max_b_mean = 65.0
  min_saturation = 0.25
  max_saturation = 1.0
  dominant_channel = "RED"
  min_channel_dominance_ratio = 1.5
  max_flat_occlusion_band_ratio = 0.05
  min_centroid_x = 0.25
  max_centroid_x = 0.75
  min_centroid_y = 0.20
  max_centroid_y = 0.80
  max_border_clip_ratio = 0.20
  max_horizontal_asymmetry = 0.30
)";
  const auto script_res = PlaytestScript::LoadFromString(k_script_toml);
  INFO("err=" << script_res.error_message);
  REQUIRE(script_res.ok);
  REQUIRE(script_res.script->steps.size() == 1U);
  const PlaytestStep& st = script_res.script->steps[0];
  CHECK(st.forbid_flat_occlusion_band == true);
  CHECK(st.max_flat_occlusion_band_ratio.value_or(-1.0) == Catch::Approx(0.06));
  REQUIRE(st.rois.size() == 1U);
  const PlaytestRoiAssertion& r = st.rois[0];
  CHECK(r.name == "health_bar");
  CHECK(r.min_r_mean.value_or(-1.0) == Catch::Approx(70.0));
  CHECK(r.max_r_mean.value_or(-1.0) == Catch::Approx(245.0));
  CHECK(r.max_g_mean.value_or(-1.0) == Catch::Approx(65.0));
  CHECK(r.max_b_mean.value_or(-1.0) == Catch::Approx(65.0));
  CHECK(r.min_saturation.value_or(-1.0) == Catch::Approx(0.25));
  CHECK(r.max_saturation.value_or(-1.0) == Catch::Approx(1.0));
  CHECK(r.dominant_channel.value_or("") == "red");  // Normalized lowercase.
  CHECK(r.min_channel_dominance_ratio.value_or(-1.0) == Catch::Approx(1.5));
  CHECK(r.max_flat_occlusion_band_ratio.value_or(-1.0) == Catch::Approx(0.05));
  CHECK(r.min_centroid_x.value_or(-1.0) == Catch::Approx(0.25));
  CHECK(r.max_centroid_x.value_or(-1.0) == Catch::Approx(0.75));
  CHECK(r.min_centroid_y.value_or(-1.0) == Catch::Approx(0.20));
  CHECK(r.max_centroid_y.value_or(-1.0) == Catch::Approx(0.80));
  CHECK(r.max_border_clip_ratio.value_or(-1.0) == Catch::Approx(0.20));
  CHECK(r.max_horizontal_asymmetry.value_or(-1.0) == Catch::Approx(0.30));

  // Reject malformed UI ROI & flat-band values.
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\nmax_flat_occlusion_band_ratio = 1.5\n")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\n[[steps.roi]]\ndominant_channel = 'purple'\n")
                  .ok);
  CHECK_FALSE(
      PlaytestScript::LoadFromString(
          "[[steps]]\naction = 'capture'\n[[steps.roi]]\nmin_r_mean = 200\nmax_r_mean = 50\n")
          .ok);
  CHECK_FALSE(
      PlaytestScript::LoadFromString("[[steps]]\naction = 'capture'\n[[steps.roi]]\nmin_centroid_x "
                                     "= 0.8\nmax_centroid_x = 0.2\n")
          .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(
                  "[[steps]]\naction = 'capture'\n[[steps.roi]]\nmin_r_mean = 300.0\n")
                  .ok);

  // 2. Parse [[checkpoints.ui_rois]] in LoadReferenceSpecFromString & reject invalid ones.
  constexpr std::string_view k_ref_with_rois = R"(
[title]
title_id = "584D0009"
name = "Synthetic UI Ref Title"
engine = "GenericEngine"

[hardware_spec]
native_width = 1280
native_height = 720
target_fps = 60

[[checkpoints]]
id = "early_gameplay"
local_reference_png = ".local-baselines/playtest/584D0009/reference/early_gameplay.png"

  [[checkpoints.ui_rois]]
  name = "primary_meter"
  x0 = 0.10
  y0 = 0.80
  x1 = 0.30
  y1 = 0.90
  dominant_channel = "blue"
  min_channel_dominance_ratio = 1.25
  min_saturation = 0.20
  min_centroid_x = 0.20
  max_centroid_x = 0.80
  max_border_clip_ratio = 1.0
  max_horizontal_asymmetry = 0.50
)";
  const auto ref_ok = LoadReferenceSpecFromString(k_ref_with_rois);
  INFO("err=" << ref_ok.error_message);
  REQUIRE(ref_ok.ok);
  const ReferenceCheckpoint* cp = ref_ok.spec.FindCheckpoint("early_gameplay");
  REQUIRE(cp != nullptr);
  REQUIRE(cp->ui_rois.size() == 1U);
  CHECK(cp->ui_rois[0].name == "primary_meter");
  CHECK(cp->ui_rois[0].dominant_channel.value_or("") == "blue");
  CHECK(cp->ui_rois[0].min_channel_dominance_ratio.value_or(0.0) == Catch::Approx(1.25));

  CHECK_FALSE(LoadReferenceSpecFromString(R"(
[title]
title_id = "584D0009"
name = "Bad UI ROI"
[[checkpoints]]
id = "opening_scene"
  [[checkpoints.ui_rois]]
  name = "bad_dom"
  dominant_channel = "cyan"
)")
                  .ok);

  // 3. Audit shipped 394F07D4.reference.toml `[[checkpoints.ui_rois]]` on opening_scene &
  //    early_gameplay.
  const fs::path d3_spec_path = fs::path(__FILE__).parent_path().parent_path().parent_path() /
                                "playtest" / "reference_specs" / "394F07D4.reference.toml";
  const auto d3_loaded = LoadReferenceSpecFromFile(d3_spec_path);
  INFO("err=" << d3_loaded.error_message);
  REQUIRE(d3_loaded.ok);
  for (const std::string_view cp_id : {"opening_scene", "early_gameplay"}) {
    const ReferenceCheckpoint* d3_cp = d3_loaded.spec.FindCheckpoint(cp_id);
    REQUIRE(d3_cp != nullptr);
    REQUIRE(d3_cp->ui_rois.size() >= 2U);
    CHECK(d3_cp->ui_rois[0].name == "health_bar");
    CHECK(d3_cp->ui_rois[0].dominant_channel.value_or("") == "red");
    CHECK(d3_cp->ui_rois[0].min_channel_dominance_ratio.value_or(0.0) == Catch::Approx(1.5));
    CHECK(d3_cp->ui_rois[0].min_saturation.value_or(0.0) == Catch::Approx(0.25));
    CHECK(d3_cp->ui_rois[0].min_centroid_x.value_or(0.0) == Catch::Approx(0.25));
    CHECK(d3_cp->ui_rois[0].max_centroid_x.value_or(0.0) == Catch::Approx(0.75));
    CHECK(d3_cp->ui_rois[1].name == "spirit_orb");
    CHECK(d3_cp->ui_rois[1].min_centroid_x.has_value());
    CHECK(d3_cp->ui_rois[1].max_centroid_x.has_value());
  }

  // 4. Verify SerializeReportJson emits all 12 new FrameVisualMetrics fields & flat_occlusion_band.
  {
    PlaytestReport rep{};
    rep.ok = true;
    rep.passed = true;
    PlaytestCapturedFrame cf{};
    cf.capture_index = 1U;
    cf.label = "ui_json_check";
    cf.metrics.width = 320U;
    cf.metrics.height = 180U;
    cf.metrics.mean_saturation = 0.625;
    cf.metrics.dominant_channel = "red";
    cf.metrics.channel_dominance_ratio = 3.25;
    cf.metrics.luma_centroid_norm = {0.48, 0.52};
    cf.metrics.edge_centroid_norm = {0.49, 0.51};
    cf.metrics.active_bbox_norm = {0.10, 0.20, 0.90, 0.80};
    cf.metrics.border_clip_ratios = {0.0, 0.05, 0.0, 0.125};
    cf.metrics.horizontal_asymmetry = 0.042;
    cf.metrics.flat_occlusion_band_ratio = 0.185;
    cf.metrics.max_abrupt_edge_run_ratio = 0.75;
    cf.metrics.flat_occlusion_band_orientation = "horizontal";
    cf.metrics.flat_occlusion_band_bounds_norm = {0.25, 0.72, 1.0, 1.0};
    rep.frames.push_back(cf);
    rep.issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kWarning,
        .category = IssueCategory::kFlatOcclusionBand,
        .diagnosis = "hard-cut horizontal occlusion band",
    });

    const std::string json = PlaytestHarness::SerializeReportJson(rep);
    CHECK(json.find(R"("mean_saturation": 0.62500)") != std::string::npos);
    CHECK(json.find(R"("dominant_channel": "red")") != std::string::npos);
    CHECK(json.find(R"("channel_dominance_ratio": 3.2500)") != std::string::npos);
    CHECK(json.find(R"("luma_centroid_norm": [0.4800, 0.5200])") != std::string::npos);
    CHECK(json.find(R"("edge_centroid_norm": [0.4900, 0.5100])") != std::string::npos);
    CHECK(json.find(R"("active_bbox_norm": [0.1000, 0.2000, 0.9000, 0.8000])") !=
          std::string::npos);
    CHECK(json.find(R"("border_clip_ratios": [0.0000, 0.0500, 0.0000, 0.1250])") !=
          std::string::npos);
    CHECK(json.find(R"("horizontal_asymmetry": 0.04200)") != std::string::npos);
    CHECK(json.find(R"("flat_occlusion_band_ratio": 0.18500)") != std::string::npos);
    CHECK(json.find(R"("max_abrupt_edge_run_ratio": 0.75000)") != std::string::npos);
    CHECK(json.find(R"("flat_occlusion_band_orientation": "horizontal")") != std::string::npos);
    CHECK(json.find(R"("flat_occlusion_band_bounds_norm": [0.2500, 0.7200, 1.0000, 1.0000])") !=
          std::string::npos);
    CHECK(json.find(R"("code": "flat_occlusion_band")") != std::string::npos);
  }

  // 5. Live E2E: PlaytestHarness automatically evaluates `run_config.reference_spec`
  //    `[[checkpoints.ui_rois]]` on exact AND prefix-matched capture labels!
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s10_ref_ui_rois_e2e";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);

  const std::vector<std::byte> guest_xex = BuildInteractivePlaytestGuestXex2();
  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.input_backend = InputBackendKind::kNull;
  emu_cfg.enable_aot_cache = false;
  emu_cfg.enable_vblank_thread = true;
  emu_cfg.enable_audio_pump = false;

  // Scene 0 of BuildInteractivePlaytestGuestXex2 renders a deep sky-blue base (0x2060B8FF -> blue
  // dominant). Prefix-matched label `early_gameplay_probe` hits `early_gameplay` checkpoint!
  const auto probe_script = PlaytestScript::LoadFromString(R"(
name = "ref_ui_rois_prefix_e2e"
default_max_ms = 3000

[[steps]]
action = "wait"
duration_ms = 600
wait_swaps = 2

[[steps]]
action = "capture"
label = "early_gameplay_probe"
)");
  REQUIRE(probe_script.ok);

  // 5a. Matching blue-dominant ROI passes automatically via prefix match.
  {
    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "pass_run";
    run_cfg.reference_spec = ref_ok.spec;
    run_cfg.max_ms = 3000U;
    run_cfg.emit_auto_issues = false;

    const PlaytestReport pass_rep = PlaytestHarness::RunXexBuffer(
        "ui_rois_pass.xex", guest_xex, emu_cfg, *probe_script.script, run_cfg);
    INFO("summary=" << pass_rep.summary);
    REQUIRE(pass_rep.boot.ok);
    CHECK(pass_rep.passed);
    CHECK(pass_rep.error_count == 0U);
  }

  // 5b. Requiring dominant_channel="red" on the blue scene fails automatically via prefix match!
  {
    ReferenceSpec fail_spec = ref_ok.spec;
    fail_spec.checkpoints[0].ui_rois[0].dominant_channel = "red";

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "fail_run";
    run_cfg.reference_spec = fail_spec;
    run_cfg.max_ms = 3000U;
    run_cfg.emit_auto_issues = false;

    const PlaytestReport fail_rep = PlaytestHarness::RunXexBuffer(
        "ui_rois_fail.xex", guest_xex, emu_cfg, *probe_script.script, run_cfg);
    REQUIRE(fail_rep.boot.ok);
    CHECK_FALSE(fail_rep.passed);
    CHECK(fail_rep.error_count >= 1U);
    REQUIRE(fail_rep.steps.size() == 2U);
    CHECK_FALSE(fail_rep.steps[1].passed);
    CHECK(fail_rep.steps[1].detail.find("ref_ui_roi failed") != std::string::npos);
    bool saw_red_fail = false;
    for (const auto& iss : fail_rep.issues) {
      if (iss.diagnosis.find("roi 'primary_meter' dominant_channel") != std::string::npos) {
        saw_red_fail = true;
      }
    }
    CHECK(saw_red_fail);
  }

  fs::remove_all(scratch_root, ec);
}

TEST_CASE(
    "Sprint 11: 10/10 real-hardware reference specs with engine-agnostic ui_rois, "
    "playable_soak template, 1px hairline border non-false-positive & EvaluatePlayableRubric",
    "[runtime][playtest][refspec][playable_rubric][sprint11]") {
  const fs::path playtest_dir =
      fs::path(__FILE__).parent_path().parent_path().parent_path() / "playtest";
  const fs::path ref_dir = playtest_dir / "reference_specs";

  // 1. Verify all 10 real Xbox 360 hardware reference manifests load cleanly via
  //    LoadReferenceSpecFromFile() with perceptual parity thresholds & >= 2 ui_rois each.
  constexpr std::array<std::string_view, 10U> k_expected_title_ids = {
      "394F07D4", "434307D4", "43430840", "4D5307F1", "4D53082D",
      "4D53085F", "4D530910", "4D530919", "545407F8", "584109C0",
  };
  for (const std::string_view tid_str : k_expected_title_ids) {
    const fs::path spec_path = ref_dir / (std::string(tid_str) + ".reference.toml");
    INFO("spec_path=" << spec_path.string());
    REQUIRE(fs::exists(spec_path));
    const auto loaded = LoadReferenceSpecFromFile(spec_path);
    INFO("err=" << loaded.error_message);
    REQUIRE(loaded.ok);
    CHECK(TitleProfile::FormatTitleId(loaded.spec.title_id) == tid_str);
    CHECK_FALSE(loaded.spec.title_name.empty());
    CHECK_FALSE(loaded.spec.engine.empty());
    CHECK(loaded.spec.native_width > 0U);
    CHECK(loaded.spec.native_height > 0U);
    CHECK(loaded.spec.native_fps >= 30.0);
    CHECK(loaded.spec.min_structural_ssim >= 0.72);
    CHECK(loaded.spec.max_color_hist_distance <= 0.22);
    CHECK(loaded.spec.max_tile_seam_score <= 1.25);
    CHECK(loaded.spec.checkpoints.size() == 5U);
    std::size_t total_ui_rois = 0U;
    for (const auto& cp : loaded.spec.checkpoints) {
      total_ui_rois += cp.ui_rois.size();
    }
    CHECK(total_ui_rois >= 2U);
  }

  // Verify specific real-hardware specs on the 3 new Sprint #11 manifests.
  {
    const auto fable2 = LoadReferenceSpecFromFile(ref_dir / "4D5307F1.reference.toml");
    REQUIRE(fable2.ok);
    CHECK(fable2.spec.native_width == 1120U);
    CHECK(fable2.spec.native_height == 720U);
    CHECK(fable2.spec.native_fps == Catch::Approx(30.0));

    const auto viva = LoadReferenceSpecFromFile(ref_dir / "4D53085F.reference.toml");
    REQUIRE(viva.ok);
    CHECK(viva.spec.native_width == 1280U);
    CHECK(viva.spec.native_height == 720U);
    CHECK(viva.spec.native_fps == Catch::Approx(30.0));

    const auto fez = LoadReferenceSpecFromFile(ref_dir / "584109C0.reference.toml");
    REQUIRE(fez.ok);
    CHECK(fez.spec.native_width == 1280U);
    CHECK(fez.spec.native_height == 720U);
    CHECK(fez.spec.native_fps == Catch::Approx(60.0));
  }

  // 2. Verify playable_soak.playtest.toml template parses cleanly with 15-min soak gates.
  {
    const fs::path soak_tpl = playtest_dir / "templates" / "playable_soak.playtest.toml";
    REQUIRE(fs::exists(soak_tpl));
    const auto loaded_tpl = PlaytestScript::LoadFromFile(soak_tpl);
    INFO("err=" << loaded_tpl.error_message);
    REQUIRE(loaded_tpl.ok);
    REQUIRE(loaded_tpl.script != nullptr);
    CHECK(loaded_tpl.script->name == "playable_soak");
    CHECK(loaded_tpl.script->default_max_ms == 900000U);
    CHECK(loaded_tpl.script->warmup_ms == 30000U);
    CHECK(loaded_tpl.script->steps.size() >= 30U);
    bool saw_15min_gate = false;
    for (const auto& st : loaded_tpl.script->steps) {
      if (st.label == "verify_playable_soak_15min_final_rubric") {
        saw_15min_gate = true;
        CHECK(st.max_rss_mib.value_or(0.0) == Catch::Approx(3584.0));
        CHECK(st.max_hitches_100ms.value_or(99U) == 0U);
        CHECK(st.max_audio_underruns.value_or(99U) == 0U);
        CHECK(st.max_rss_slope_mib_per_min.value_or(99.0) == Catch::Approx(5.0));
      }
    }
    CHECK(saw_15min_gate);
  }

  // 3. Regression guard: thin 1px bright UI hairline frame (e.g., Safe Area white box) over a
  //    textured 3D scene MUST NOT false-trigger DetectFlatOcclusionBand!
  {
    RgbaImage safe_area = MakeTextured3dRoadSceneImage(320U, 180U);
    for (std::uint32_t y = 45U; y < 135U; ++y) {
      for (std::uint32_t x = 64U; x < 256U; ++x) {
        const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
        const double wave = 0.5 + 0.5 * std::sin(static_cast<double>(x) * 0.07) *
                                      std::cos(static_cast<double>(y) * 0.09);
        safe_area.rgba[off + 0U] = static_cast<std::uint8_t>(std::clamp(
            static_cast<int>(safe_area.rgba[off + 0U]) + static_cast<int>(55.0 * wave), 0, 255));
      }
    }
    for (std::uint32_t x = 12U; x < 308U; ++x) {
      for (const std::uint32_t y : {12U, 167U}) {
        const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
        safe_area.rgba[off + 0U] = 250U;
        safe_area.rgba[off + 1U] = 250U;
        safe_area.rgba[off + 2U] = 250U;
      }
    }
    for (std::uint32_t y = 12U; y < 168U; ++y) {
      for (const std::uint32_t x : {12U, 307U}) {
        const std::size_t off = (static_cast<std::size_t>(y) * 320U + x) * 4U;
        safe_area.rgba[off + 0U] = 250U;
        safe_area.rgba[off + 1U] = 250U;
        safe_area.rgba[off + 2U] = 250U;
      }
    }
    const FrameVisualMetrics sa_m = FrameQualityAnalyzer::Analyze(safe_area);
    CHECK(sa_m.unique_colors_5bit >= 48U);
    CHECK(sa_m.flat_occlusion_band_ratio == Catch::Approx(0.0));
    CHECK(sa_m.flat_occlusion_band_orientation == "none");
  }

  // 4. Exhaustive EvaluatePlayableRubric() checks across all 5 objective COMPATIBILITY_MATRIX
  //    criteria + optional 15-min soak duration + ReferenceSpec auto-binding + JSON output.
  auto make_passing_report = []() -> PlaytestReport {
    PlaytestReport r{};
    r.ok = true;
    r.passed = true;
    r.elapsed_ms = 920000.0;
    r.boot.ok = true;
    r.boot.crashed = false;
    r.boot.swaps = 54000U;
    r.boot.stop_reason = "max_ms_cap";
    r.diagnostics.compatibility_tier = CompatibilityTier::kInGame;
    r.diagnostics.unimplemented_ordinals_hit = 0U;
    r.diagnostics.stalled = false;

    r.perf.sample_count = 54000U;
    r.perf.avg_fps = 58.5;
    r.perf.p50_ms = 16.72;
    r.perf.p95_ms = 18.40;
    r.perf.p99_ms = 21.10;
    r.perf.steady_state_hitches_gt_100ms = 0U;
    r.perf.peak_rss_mib = 1310.0;
    r.perf.rss_steady_sample_count = 200U;
    r.perf.rss_slope_mib_per_min = 0.45;

    r.title_id = 0x394F07D4U;
    r.media_id = 0x55AA1234U;
    r.title_name = "Diablo III: Reaper of Souls - Ultimate Evil Edition";
    r.audio_backend_name = "auhal";
    r.gpu.backend_name = "metal4";
    r.telemetry.audio_frames = 44000000U;
    r.telemetry.audio_underruns = 0U;
    r.telemetry.audio_frames_rendered = 44000000U;

    PlaytestCapturedFrame cf{};
    cf.capture_index = 1U;
    cf.label = "early_gameplay";
    cf.source = "metal4_readback";
    cf.metrics.width = 1280U;
    cf.metrics.height = 720U;
    cf.metrics.non_black_ratio = 0.96;
    cf.metrics.tile_seam_score = 1.03;
    cf.metrics.flat_occlusion_band_ratio = 0.0;
    cf.metrics.has_golden_comparison = true;
    cf.metrics.ref_structural_ssim = 0.84;
    cf.metrics.ref_color_hist_distance = 0.09;
    r.frames.push_back(cf);
    return r;
  };

  // 4a. Clean 60 FPS Diablo III reference spec + 15-min soak -> PLAYABLE (5/5).
  const auto d3_spec = LoadReferenceSpecFromFile(ref_dir / "394F07D4.reference.toml");
  REQUIRE(d3_spec.ok);
  {
    PlaytestReport pass_rep = make_passing_report();
    const PlayableRubricEvaluation eval =
        PlaytestHarness::EvaluatePlayableRubric(pass_rep, d3_spec.spec, 900000.0);
    INFO("summary=" << eval.summary);
    CHECK(eval.playable);
    CHECK(eval.criteria_passed == 5U);
    CHECK(eval.criteria_total == 5U);
    CHECK(eval.target_fps_pacing_passed);
    CHECK(eval.zero_crashes_and_ordinals_passed);
    CHECK(eval.visual_and_ui_integrity_passed);
    CHECK(eval.audio_zero_dropouts_passed);
    CHECK(eval.memory_rss_budget_passed);
    CHECK(eval.soak_duration_passed);
    CHECK(eval.failure_reasons.empty());
    CHECK(eval.effective_target_fps == Catch::Approx(60.0));
    CHECK(eval.effective_min_fps == Catch::Approx(48.0));

    pass_rep.playable_rubric = eval;
    const std::string json = PlaytestHarness::SerializeReportJson(pass_rep);
    CHECK(json.find(R"("playable_rubric": {)") != std::string::npos);
    CHECK(json.find(R"("playable": true)") != std::string::npos);
    CHECK(json.find(R"("criteria_passed": 5)") != std::string::npos);
    CHECK(json.find(R"("name": "target_fps_pacing")") != std::string::npos);
    CHECK(json.find(R"("name": "memory_rss_budget")") != std::string::npos);
  }

  // 4b. Criterion 1 fail: low FPS or steady-state hitch > 0.
  {
    PlaytestReport r = make_passing_report();
    r.perf.avg_fps = 38.0;
    const auto eval = PlaytestHarness::EvaluatePlayableRubric(r, d3_spec.spec);
    CHECK_FALSE(eval.playable);
    CHECK_FALSE(eval.target_fps_pacing_passed);
    CHECK(eval.criteria_passed == 4U);

    PlaytestReport r_hitch = make_passing_report();
    r_hitch.perf.steady_state_hitches_gt_100ms = 2U;
    const auto eval_h = PlaytestHarness::EvaluatePlayableRubric(r_hitch, d3_spec.spec);
    CHECK_FALSE(eval_h.playable);
    CHECK_FALSE(eval_h.target_fps_pacing_passed);
  }

  // 4c. Criterion 2 fail: crash, unimplemented ordinal, stall, or menus-only tier.
  {
    PlaytestReport r_crash = make_passing_report();
    r_crash.boot.crashed = true;
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_crash, d3_spec.spec)
                    .zero_crashes_and_ordinals_passed);

    PlaytestReport r_ord = make_passing_report();
    r_ord.diagnostics.unimplemented_ordinals_hit = 2U;
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_ord, d3_spec.spec)
                    .zero_crashes_and_ordinals_passed);

    PlaytestReport r_stall = make_passing_report();
    r_stall.diagnostics.stalled = true;
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_stall, d3_spec.spec)
                    .zero_crashes_and_ordinals_passed);

    PlaytestReport r_menus = make_passing_report();
    r_menus.diagnostics.compatibility_tier = CompatibilityTier::kMenus;
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_menus, d3_spec.spec)
                    .zero_crashes_and_ordinals_passed);
  }

  // 4d. Criterion 3 fail: flat occlusion band, low ref_structural_ssim, or UI ROI error.
  {
    PlaytestReport r_band = make_passing_report();
    r_band.frames[0].metrics.flat_occlusion_band_ratio = 0.14;
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_band, d3_spec.spec)
                    .visual_and_ui_integrity_passed);

    PlaytestReport r_ssim = make_passing_report();
    r_ssim.frames[0].metrics.ref_structural_ssim = 0.61;
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_ssim, d3_spec.spec)
                    .visual_and_ui_integrity_passed);

    PlaytestReport r_err = make_passing_report();
    r_err.error_count = 1U;
    r_err.issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kAssertionFailed,
        .diagnosis = "roi 'health_bar' dominant_channel failed",
    });
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_err, d3_spec.spec)
                    .visual_and_ui_integrity_passed);
  }

  // 4e. Criterion 4 fail: AUHAL audio underruns > 0.
  {
    PlaytestReport r_audio = make_passing_report();
    r_audio.telemetry.audio_underruns = 3U;
    const auto eval = PlaytestHarness::EvaluatePlayableRubric(r_audio, d3_spec.spec);
    CHECK_FALSE(eval.playable);
    CHECK_FALSE(eval.audio_zero_dropouts_passed);
    CHECK(eval.criteria_passed == 4U);
  }

  // 4f. Criterion 5 fail: RSS > 3.5 GiB (3584 MiB), RSS slope leak, or short soak duration.
  {
    PlaytestReport r_rss = make_passing_report();
    r_rss.perf.peak_rss_mib = 3720.0;
    const auto eval = PlaytestHarness::EvaluatePlayableRubric(r_rss, d3_spec.spec);
    CHECK_FALSE(eval.playable);
    CHECK_FALSE(eval.memory_rss_budget_passed);

    PlayableRubricConfig slope_cfg = PlayableRubricConfig::FromReferenceSpec(d3_spec.spec);
    slope_cfg.max_rss_slope_mib_per_min = 5.0;
    PlaytestReport r_leak = make_passing_report();
    r_leak.perf.rss_slope_mib_per_min = 12.5;
    CHECK_FALSE(
        PlaytestHarness::EvaluatePlayableRubric(r_leak, slope_cfg).memory_rss_budget_passed);

    PlaytestReport r_short = make_passing_report();
    r_short.elapsed_ms = 60000.0;
    const auto eval_short =
        PlaytestHarness::EvaluatePlayableRubric(r_short, d3_spec.spec, 900000.0);
    CHECK_FALSE(eval_short.playable);
    CHECK(eval_short.criteria_passed == 5U);
    CHECK_FALSE(eval_short.soak_duration_passed);
  }
}

TEST_CASE(
    "Sprint 13: 60-FPS soak duration math, kAuhal Criterion 4, steady-state FPS/p50, @0x0257 "
    "stall reset, false-positive/negative rubric guards, alias auto-discovery & cert receipts",
    "[runtime][playtest][playable_rubric][sprint13]") {
  const fs::path playtest_dir =
      fs::path(__FILE__).parent_path().parent_path().parent_path() / "playtest";
  const fs::path ref_dir = playtest_dir / "reference_specs";
  const auto d3_spec = LoadReferenceSpecFromFile(ref_dir / "394F07D4.reference.toml");
  REQUIRE(d3_spec.ok);

  // 1. 60-FPS Soak Duration Math (playable_soak.playtest.toml):
  //    Stages 5, 6, 7 MUST NOT have 30-FPS-hardcoded wait_swaps caps, and simulated wall-clock
  //    execution at 30, 60, and 120 FPS MUST reach >= 900,000 ms (15.0 min) while executing
  //    playable_soak_15min & verify_playable_soak_15min_final_rubric before the cap.
  {
    const auto loaded_tpl =
        PlaytestScript::LoadFromFile(playtest_dir / "templates" / "playable_soak.playtest.toml");
    REQUIRE(loaded_tpl.ok);
    REQUIRE(loaded_tpl.script != nullptr);
    const PlaytestScript& tpl = *loaded_tpl.script;
    CHECK(tpl.default_max_ms == 900000U);

    bool found_5m = false;
    bool found_10m = false;
    bool found_15m = false;
    for (const PlaytestStep& st : tpl.steps) {
      if (st.label == "playable_soak_interval_5min") {
        found_5m = true;
        CHECK(st.duration_ms == 240000U);
        CHECK(st.wait_swaps == 0U);
      } else if (st.label == "playable_soak_interval_10min") {
        found_10m = true;
        CHECK(st.duration_ms == 290000U);
        CHECK(st.wait_swaps == 0U);
      } else if (st.label == "playable_soak_interval_15min") {
        found_15m = true;
        CHECK(st.duration_ms == 290000U);
        CHECK(st.wait_swaps == 0U);
      }
    }
    CHECK(found_5m);
    CHECK(found_10m);
    CHECK(found_15m);

    for (const double sim_fps : {30.0, 60.0, 120.0}) {
      double elapsed_ms = 0.0;
      bool ran_15min_capture = false;
      bool ran_15min_assert = false;
      for (const PlaytestStep& st : tpl.steps) {
        if (elapsed_ms >= static_cast<double>(tpl.default_max_ms)) {
          break;
        }
        if (st.label == "playable_soak_15min") {
          ran_15min_capture = true;
        } else if (st.label == "verify_playable_soak_15min_final_rubric") {
          ran_15min_assert = true;
        }
        double step_ms = 0.0;
        if (st.action == PlaytestAction::kWait) {
          if (st.wait_swaps > 0U && st.duration_ms > 0U) {
            step_ms = std::min(static_cast<double>(st.duration_ms),
                               static_cast<double>(st.wait_swaps) * (1000.0 / sim_fps));
          } else if (st.wait_swaps > 0U) {
            step_ms = static_cast<double>(st.wait_swaps) * (1000.0 / sim_fps);
          } else {
            step_ms = static_cast<double>(st.duration_ms);
          }
        } else if (st.action == PlaytestAction::kPress || st.action == PlaytestAction::kAnalog) {
          step_ms = static_cast<double>(st.duration_ms + st.release_after_ms + st.ramp_ms);
        } else if (st.action == PlaytestAction::kRelease) {
          step_ms = static_cast<double>(st.duration_ms);
        }
        elapsed_ms = std::min(static_cast<double>(tpl.default_max_ms), elapsed_ms + step_ms);
      }
      INFO("sim_fps=" << sim_fps << ", elapsed_ms=" << elapsed_ms);
      CHECK(ran_15min_capture);
      CHECK(ran_15min_assert);
      CHECK(elapsed_ms >= 900000.0);
    }
  }

  auto make_clean_60fps_report = []() -> PlaytestReport {
    PlaytestReport r{};
    r.ok = true;
    r.passed = true;
    r.title_id = 0x394F07D4U;
    r.media_id = 0xAABBCCDD;
    r.title_name = "Diablo III: Reaper of Souls - Ultimate Evil Edition";
    r.audio_backend_name = "auhal";
    r.gpu.backend_name = "metal4";
    r.elapsed_ms = 905000.0;
    r.boot.ok = true;
    r.boot.crashed = false;
    r.boot.swaps = 54000U;
    r.boot.audio_frames = 170000U;
    r.boot.stop_reason = "max_ms_cap";
    r.diagnostics.compatibility_tier = CompatibilityTier::kInGame;
    r.diagnostics.unimplemented_ordinals_hit = 0U;
    r.diagnostics.stalled = false;
    r.perf.sample_count = 54000U;
    r.perf.warmup_cutoff_ms = 30000.0;
    r.perf.avg_fps = 59.6;
    r.perf.p50_ms = 16.68;
    r.perf.p95_ms = 18.20;
    r.perf.p99_ms = 20.50;
    r.perf.steady_state_hitches_gt_100ms = 0U;
    r.perf.peak_rss_mib = 1420.0;
    r.perf.rss_steady_sample_count = 200U;
    r.perf.rss_slope_mib_per_min = 0.30;
    r.telemetry.audio_frames = 170000U;
    r.telemetry.audio_frames_rendered = 43400000U;
    r.telemetry.audio_underruns = 0U;
    r.telemetry.xma_contexts_active = 12U;
    r.telemetry.xma_muted_contexts = 0U;

    PlaytestCapturedFrame cf{};
    cf.capture_index = 1U;
    cf.timestamp_ms = 60000.0;
    cf.label = "early_gameplay";
    cf.source = "metal4_readback";
    cf.metrics.width = 1280U;
    cf.metrics.height = 720U;
    cf.metrics.non_black_ratio = 0.94;
    cf.metrics.tile_seam_score = 1.02;
    cf.metrics.flat_occlusion_band_ratio = 0.0;
    cf.metrics.has_golden_comparison = true;
    cf.metrics.ref_structural_ssim = 0.86;
    cf.metrics.ref_color_hist_distance = 0.08;
    r.frames.push_back(cf);
    return r;
  };

  // 2. [P1-QA-01] Honest kAuhal Criterion 4 enforcement (null backend, muted XMA,
  // active-no-frames).
  {
    PlaytestReport r_null = make_clean_60fps_report();
    r_null.audio_backend_name = "null";
    const auto eval_null = PlaytestHarness::EvaluatePlayableRubric(r_null, d3_spec.spec, 900000.0);
    CHECK_FALSE(eval_null.audio_zero_dropouts_passed);
    CHECK_FALSE(eval_null.playable);

    // Explicit synthetic override passes Criterion 4 for headless unit tests.
    PlayableRubricConfig synth_cfg =
        PlayableRubricConfig::FromReferenceSpec(d3_spec.spec, 900000.0);
    synth_cfg.require_auhal_backend = false;
    const auto eval_synth = PlaytestHarness::EvaluatePlayableRubric(r_null, synth_cfg);
    CHECK(eval_synth.audio_zero_dropouts_passed);
    CHECK(eval_synth.playable);

    // Muted XMA contexts MUST fail Criterion 4 even with auhal + 0 underruns.
    PlaytestReport r_muted = make_clean_60fps_report();
    r_muted.telemetry.xma_muted_contexts = 2U;
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_muted, d3_spec.spec, 900000.0)
                    .audio_zero_dropouts_passed);

    // Active XMA contexts with 0 submitted audio frames MUST fail Criterion 4.
    PlaytestReport r_silent_xma = make_clean_60fps_report();
    r_silent_xma.telemetry.xma_contexts_active = 4U;
    r_silent_xma.telemetry.audio_frames = 0U;
    r_silent_xma.boot.audio_frames = 0U;
    CHECK_FALSE(PlaytestHarness::EvaluatePlayableRubric(r_silent_xma, d3_spec.spec, 900000.0)
                    .audio_zero_dropouts_passed);
  }

  // 3. [P1-PT-02] Steady-state avg_fps and p50_ms from post-warmup steady_sorted.
  {
    std::vector<double> dt;
    std::vector<double> ts;
    // 20 heavy cold-boot loading frames (280 ms each) inside the first 30s warmup window.
    for (int i = 0; i < 20; ++i) {
      dt.push_back(280.0);
      ts.push_back(1000.0 + static_cast<double>(i) * 1000.0);
    }
    // 200 steady-state 60-FPS frames (16.66 ms each) after 30s warmup.
    for (int i = 0; i < 200; ++i) {
      dt.push_back(16.66);
      ts.push_back(35000.0 + static_cast<double>(i) * 16.66);
    }
    const PlaytestPerfSummary perf =
        ComputePerfSummaryWithSoakTelemetry(dt, ts, {}, 60000.0, 0.20, 30000.0);
    CHECK(perf.cold_boot_hitches_gt_100ms == 20U);
    CHECK(perf.steady_state_hitches_gt_100ms == 0U);
    CHECK(perf.steady_state_sample_count == 200U);
    CHECK(perf.p50_ms == Catch::Approx(16.66).margin(0.05));
    CHECK(perf.avg_fps == Catch::Approx(1000.0 / 16.66).margin(0.2));

    PlaytestReport r_steady = make_clean_60fps_report();
    r_steady.perf = perf;
    r_steady.perf.peak_rss_mib = 1200.0;
    const auto eval = PlaytestHarness::EvaluatePlayableRubric(r_steady, d3_spec.spec, 900000.0);
    CHECK(eval.target_fps_pacing_passed);
    CHECK(eval.playable);
  }

  // 4. [P1-PT-02] @0x0257 title relaunch resets best_swaps in DetectSwapTimelineStall.
  {
    const std::vector<PlaytestSwapTimelinePoint> relaunch_progressing = {
        {.step_index = 0U,
         .step_label = "launcher_boot",
         .elapsed_ms = 2000.0,
         .swaps = 120U,
         .draws = 4000U},
        {.step_index = 1U,
         .step_label = "pirs_relaunch",
         .elapsed_ms = 4000.0,
         .swaps = 0U,
         .draws = 0U},
        {.step_index = 2U,
         .step_label = "relaunch_logo",
         .elapsed_ms = 6000.0,
         .swaps = 35U,
         .draws = 900U},
        {.step_index = 3U,
         .step_label = "relaunch_menu",
         .elapsed_ms = 8500.0,
         .swaps = 90U,
         .draws = 2400U},
    };
    std::uint64_t stall_swap = 999U;
    double stall_ms = 999.0;
    CHECK_FALSE(PlaytestHarness::DetectSwapTimelineStall(relaunch_progressing, "max_ms_cap",
                                                         &stall_swap, &stall_ms));

    // Genuine stall AFTER relaunch MUST still be caught accurately with post-relaunch swap count.
    const std::vector<PlaytestSwapTimelinePoint> relaunch_then_stalled = {
        {.step_index = 0U,
         .step_label = "launcher_boot",
         .elapsed_ms = 2000.0,
         .swaps = 120U,
         .draws = 4000U},
        {.step_index = 1U,
         .step_label = "pirs_relaunch",
         .elapsed_ms = 4000.0,
         .swaps = 10U,
         .draws = 200U},
        {.step_index = 2U,
         .step_label = "relaunch_hang",
         .elapsed_ms = 6000.0,
         .swaps = 25U,
         .draws = 600U},
        {.step_index = 3U,
         .step_label = "still_hung",
         .elapsed_ms = 10500.0,
         .swaps = 25U,
         .draws = 600U},
    };
    CHECK(PlaytestHarness::DetectSwapTimelineStall(relaunch_then_stalled, "max_ms_cap", &stall_swap,
                                                   &stall_ms));
    CHECK(stall_swap == 25U);
    CHECK(stall_ms == Catch::Approx(6000.0));
  }

  // 5. [P1-PT-01] Unresponsive animated 3D menu MUST NOT falsely pass kMenus / kInGame / PLAYABLE.
  {
    PlaytestReport anim_menu{};
    anim_menu.boot.ok = true;
    anim_menu.boot.swaps = 600U;
    anim_menu.gpu.swaps_committed = 600U;
    anim_menu.gpu.draws_executed = 24000U;
    anim_menu.gpu.resolves_executed = 600U;
    anim_menu.gpu.shader_compiles = 64U;
    anim_menu.gpu.pipeline_compiles = 96U;
    anim_menu.gpu.tier_a_passes = 560U;
    anim_menu.gpu.tier_b_passes = 40U;

    const auto make_anim_frame = [](std::size_t step_idx, std::string label, bool has_prev,
                                    double mad, double ssim) -> PlaytestCapturedFrame {
      PlaytestCapturedFrame f{};
      f.capture_index = step_idx + 1U;
      f.step_index = step_idx;
      f.label = std::move(label);
      f.source = "metal4_readback";
      f.metrics.width = 1280U;
      f.metrics.height = 720U;
      f.metrics.non_black_ratio = 0.85;
      f.metrics.unique_colors_5bit = 180U;
      f.metrics.edge_energy = 0.05;
      f.metrics.has_prev_comparison = has_prev;
      f.metrics.frame_diff_mad = mad;
      f.metrics.consecutive_ssim = ssim;
      f.metrics.luma_delta_from_prev = 0.004;
      return f;
    };

    // Swaps advance continuously, but inputs produce only tiny background-particle jitter &
    // identical draw-call signatures (pre_post_frame_mad = 0.01, draw_rate_delta = 0.01).
    anim_menu.steps = {
        PlaytestStepRecord{.step_index = 0U,
                           .action = PlaytestAction::kCapture,
                           .swaps_at_start = 45U,
                           .swaps_at_end = 45U},
        PlaytestStepRecord{.step_index = 1U,
                           .action = PlaytestAction::kPress,
                           .swaps_at_start = 45U,
                           .swaps_at_end = 60U,
                           .has_visual_delta_probe = true,
                           .pre_post_frame_mad = 0.010,
                           .pre_post_luma_delta = 0.003,
                           .pre_post_draw_rate_delta = 0.01},
        PlaytestStepRecord{.step_index = 2U,
                           .action = PlaytestAction::kCapture,
                           .swaps_at_start = 120U,
                           .swaps_at_end = 120U},
        PlaytestStepRecord{.step_index = 3U,
                           .action = PlaytestAction::kPress,
                           .swaps_at_start = 120U,
                           .swaps_at_end = 135U,
                           .has_visual_delta_probe = true,
                           .pre_post_frame_mad = 0.012,
                           .pre_post_luma_delta = 0.004,
                           .pre_post_draw_rate_delta = 0.01},
        PlaytestStepRecord{.step_index = 4U,
                           .action = PlaytestAction::kCapture,
                           .swaps_at_start = 240U,
                           .swaps_at_end = 240U},
        PlaytestStepRecord{.step_index = 5U,
                           .action = PlaytestAction::kAnalog,
                           .swaps_at_start = 540U,
                           .swaps_at_end = 600U,
                           .has_visual_delta_probe = true,
                           .pre_post_frame_mad = 0.011,
                           .pre_post_luma_delta = 0.002,
                           .pre_post_draw_rate_delta = 0.02},
        PlaytestStepRecord{.step_index = 6U,
                           .action = PlaytestAction::kCapture,
                           .swaps_at_start = 600U,
                           .swaps_at_end = 600U},
    };
    anim_menu.frames = {
        make_anim_frame(0U, "title_screen", false, 0.0, 1.0),
        make_anim_frame(2U, "main_menu", true, 0.011, 0.985),
        make_anim_frame(4U, "opening_scene", true, 0.012, 0.982),
        make_anim_frame(6U, "early_gameplay", true, 0.010, 0.988),
    };
    CHECK(PlaytestHarness::ClassifyCompatibilityTier(anim_menu) == CompatibilityTier::kBooting);

    // Once real input transitions occur (draw-signature shift / ROI transition / frame delta),
    // classification promotes cleanly to kInGame!
    anim_menu.steps[1].pre_post_draw_rate_delta = 0.35;
    anim_menu.steps[3].ref_roi_transition_observed = true;
    anim_menu.steps[5].pre_post_frame_mad = 0.16;
    CHECK(PlaytestHarness::ClassifyCompatibilityTier(anim_menu) == CompatibilityTier::kInGame);
  }

  // 6. [P1-PT-01] Missing ReferenceSpec baselines MUST fail Criterion 3 unless explicitly allowed.
  {
    PlaytestReport r_missing_ref = make_clean_60fps_report();
    r_missing_ref.frames[0].metrics.has_golden_comparison = false;
    r_missing_ref.frames[0].metrics.ref_structural_ssim = 0.0;
    r_missing_ref.reference_spec_active = true;
    r_missing_ref.reference_checkpoints_expected = 5U;
    r_missing_ref.reference_baselines_missing = 5U;

    const auto eval_strict =
        PlaytestHarness::EvaluatePlayableRubric(r_missing_ref, d3_spec.spec, 900000.0);
    CHECK(eval_strict.reference_baselines_missing);
    CHECK(eval_strict.missing_reference_baseline_count == 5U);
    CHECK_FALSE(eval_strict.visual_and_ui_integrity_passed);
    CHECK_FALSE(eval_strict.playable);

    // Explicit smoke opt-in records missing flag transparently without failing Criterion 3.
    PlayableRubricConfig smoke_cfg =
        PlayableRubricConfig::FromReferenceSpec(d3_spec.spec, 900000.0);
    smoke_cfg.allow_missing_reference_baselines = true;
    const auto eval_smoke = PlaytestHarness::EvaluatePlayableRubric(r_missing_ref, smoke_cfg);
    CHECK(eval_smoke.reference_baselines_missing);
    CHECK(eval_smoke.visual_and_ui_integrity_passed);
  }

  // 7. [P1-PT-02] Transient early loading black/flat/frozen capture vs steady-state defect.
  {
    PlaytestReport r_transient = make_clean_60fps_report();
    PlaytestCapturedFrame boot_black{};
    boot_black.capture_index = 1U;
    boot_black.timestamp_ms = 4000.0;  // Inside warmup_cutoff_ms = 30000.0
    boot_black.label = "boot_splash";
    boot_black.source = "metal4_readback";
    boot_black.metrics.width = 1280U;
    boot_black.metrics.height = 720U;
    boot_black.metrics.non_black_ratio = 0.0;

    PlaytestCapturedFrame steady_ok = r_transient.frames[0];
    steady_ok.capture_index = 2U;
    steady_ok.timestamp_ms = 60000.0;
    r_transient.frames = {boot_black, steady_ok};
    r_transient.error_count = 1U;
    r_transient.issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kBlackScreen,
        .step_index = 0U,
        .frame_index = 1U,
        .diagnosis = "transient cold-boot black fade",
    });

    const auto eval_transient =
        PlaytestHarness::EvaluatePlayableRubric(r_transient, d3_spec.spec, 900000.0);
    CHECK(eval_transient.visual_and_ui_integrity_passed);
    CHECK(eval_transient.playable);

    // A kBlackScreen on the settled steady-state frame (index 2, >= warmup) MUST still fail!
    r_transient.issues.push_back(PlaytestIssue{
        .severity = IssueSeverity::kError,
        .category = IssueCategory::kBlackScreen,
        .step_index = 5U,
        .frame_index = 2U,
        .diagnosis = "steady-state black screen regression",
    });
    const auto eval_steady_defect =
        PlaytestHarness::EvaluatePlayableRubric(r_transient, d3_spec.spec, 900000.0);
    CHECK_FALSE(eval_steady_defect.visual_and_ui_integrity_passed);
    CHECK_FALSE(eval_steady_defect.playable);
  }

  // 8. [P1-PT-02] Auto-discover reference_specs/<TITLE_ID>.reference.toml incl. alias 5841144C.
  {
    CHECK(PlaytestHarness::ResolveCanonicalTitleIdAlias(0x5841144CU) == 0x43430840U);
    const auto direct = PlaytestHarness::AutoDiscoverReferenceSpecForTitle(0x394F07D4U, ref_dir);
    REQUIRE(direct.has_value());
    CHECK(direct->title_id == 0x394F07D4U);

    const auto aliased = PlaytestHarness::AutoDiscoverReferenceSpecForTitle(0x5841144CU, ref_dir);
    REQUIRE(aliased.has_value());
    CHECK(aliased->title_id == 0x43430840U);
    CHECK(aliased->title_name.find("Revelations 2") != std::string::npos);
  }

  // 9. [P1-QA-02] Rotation-persistent certification receipts (<TITLE_ID>.playable.json).
  {
    const fs::path cert_dir = fs::temp_directory_path() / "xello_s13_cert_receipt_test";
    std::error_code ec;
    fs::remove_all(cert_dir, ec);

    PlaytestReport pass_rep = make_clean_60fps_report();
    pass_rep.playable_rubric =
        PlaytestHarness::EvaluatePlayableRubric(pass_rep, d3_spec.spec, 900000.0);
    REQUIRE(pass_rep.playable_rubric->playable);

    fs::path receipt_path;
    REQUIRE(PlaytestHarness::WriteCertificationReceipt(pass_rep, cert_dir, &receipt_path));
    CHECK(receipt_path.filename() == "394F07D4.playable.json");
    REQUIRE(fs::is_regular_file(receipt_path));

    std::ifstream in(receipt_path, std::ios::in | std::ios::binary);
    REQUIRE(in.is_open());
    std::ostringstream buf;
    buf << in.rdbuf();
    const std::string json = buf.str();
    CHECK(json.find(R"("title_id": "394F07D4")") != std::string::npos);
    CHECK(json.find(R"("title_name": "Diablo III: Reaper of Souls - Ultimate Evil Edition")") !=
          std::string::npos);
    CHECK(json.find(R"("media_id": "AABBCCDD")") != std::string::npos);
    CHECK(json.find(R"("timestamp_utc": ")") != std::string::npos);
    CHECK(json.find(R"("audio_backend": "auhal")") != std::string::npos);
    CHECK(json.find(R"("gpu_backend": "metal4")") != std::string::npos);
    CHECK(json.find(R"("soak_duration_ms": 905000.00)") != std::string::npos);
    CHECK(json.find(R"("steady_avg_fps": 59.60)") != std::string::npos);
    CHECK(json.find(R"("p50_ms": 16.680)") != std::string::npos);
    CHECK(json.find(R"("p95_ms": 18.200)") != std::string::npos);
    CHECK(json.find(R"("p99_ms": 20.500)") != std::string::npos);
    CHECK(json.find(R"("peak_rss_mib": 1420.00)") != std::string::npos);
    CHECK(json.find(R"("audio_underruns": 0)") != std::string::npos);
    CHECK(json.find(R"("hitches_over_100ms": 0)") != std::string::npos);
    CHECK(json.find(R"("structural_ssim": 0.86000)") != std::string::npos);
    CHECK(json.find(R"("playable_rubric_passed": true)") != std::string::npos);

    // Non-passing rubric or synthetic title_id == 0 MUST NOT emit a receipt.
    PlaytestReport fail_rep = pass_rep;
    fail_rep.playable_rubric->playable = false;
    fs::path no_path;
    CHECK_FALSE(PlaytestHarness::WriteCertificationReceipt(fail_rep, cert_dir, &no_path));
    CHECK(no_path.empty());

    PlaytestReport zero_tid = pass_rep;
    zero_tid.title_id = 0U;
    CHECK_FALSE(PlaytestHarness::WriteCertificationReceipt(zero_tid, cert_dir, &no_path));

    fs::remove_all(cert_dir, ec);
  }
}

// ============================================================================
// 11. Sprint 16: PlaytestAction::kWaitVisualChange, archive_state & Scenarios
// ============================================================================

TEST_CASE("PlaytestAction::kWaitVisualChange TOML parsing and validation",
          "[runtime][playtest][toml][sprint16]") {
  CHECK(static_cast<std::uint8_t>(PlaytestAction::kWaitVisualChange) == 9U);
  CHECK(ToString(PlaytestAction::kWaitVisualChange) == "wait_visual_change");
  CHECK(ParsePlaytestAction("wait_visual_change") == PlaytestAction::kWaitVisualChange);
  CHECK(ParsePlaytestAction("WAIT_VISUAL_CHANGE") == PlaytestAction::kWaitVisualChange);

  constexpr std::string_view k_valid_script = R"(
name = "wait_visual_change_parse"
default_max_ms = 12000
sample_interval_ms = 4

[[steps]]
action = "wait_visual_change"
label = "wait_menu_transition"
min_luma_delta = 0.035
min_hash_hamming = 8
min_non_black_ratio = 0.15
max_wait_swaps = 240
poll_interval_swaps = 2
duration_ms = 8000
fail_on_timeout = true

[[steps]]
action = "wait_visual_change"
label = "wait_defaults"
duration_ms = 2000
)";

  const auto loaded = PlaytestScript::LoadFromString(k_valid_script);
  INFO("err=" << loaded.error_message);
  REQUIRE(loaded.ok);
  REQUIRE(loaded.script != nullptr);
  REQUIRE(loaded.script->steps.size() == 2U);

  const PlaytestStep& s0 = loaded.script->steps[0];
  CHECK(s0.action == PlaytestAction::kWaitVisualChange);
  CHECK(s0.label == "wait_menu_transition");
  CHECK(s0.min_luma_delta.value_or(0.0) == Catch::Approx(0.035));
  CHECK(s0.min_hash_hamming.value_or(0U) == 8U);
  CHECK(s0.min_non_black_ratio.value_or(0.0) == Catch::Approx(0.15));
  CHECK(s0.max_wait_swaps == 240U);
  CHECK(s0.poll_interval_swaps == 2U);
  CHECK(s0.duration_ms == 8000U);
  CHECK(s0.fail_on_timeout);

  const PlaytestStep& s1 = loaded.script->steps[1];
  CHECK(s1.action == PlaytestAction::kWaitVisualChange);
  CHECK_FALSE(s1.min_luma_delta.has_value());
  CHECK_FALSE(s1.min_hash_hamming.has_value());
  CHECK_FALSE(s1.min_non_black_ratio.has_value());
  CHECK(s1.max_wait_swaps == 0U);
  CHECK(s1.poll_interval_swaps == 0U);
  CHECK_FALSE(s1.fail_on_timeout);

  // Validation rejections for out-of-range fields.
  CHECK_FALSE(PlaytestScript::LoadFromString(R"(
[[steps]]
action = "wait_visual_change"
min_luma_delta = 1.5
)")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(R"(
[[steps]]
action = "wait_visual_change"
min_luma_delta = -0.05
)")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(R"(
[[steps]]
action = "wait_visual_change"
min_hash_hamming = 0
)")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(R"(
[[steps]]
action = "wait_visual_change"
min_hash_hamming = 65
)")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(R"(
[[steps]]
action = "wait_visual_change"
max_wait_swaps = -1
)")
                  .ok);
  CHECK_FALSE(PlaytestScript::LoadFromString(R"(
[[steps]]
action = "wait_visual_change"
fail_on_timeout = "yes"
)")
                  .ok);
}

TEST_CASE("PlaytestAction::kWaitVisualChange detects transitions and handles timeouts cleanly",
          "[runtime][playtest][e2e][sprint16]") {
  const fs::path scratch_root = fs::temp_directory_path() / "xello_s16_wait_visual_change_test";
  std::error_code ec;
  fs::remove_all(scratch_root, ec);

  EmulatorConfig emu_cfg{};
  emu_cfg.gpu_backend = GpuBackendKind::kNull;
  emu_cfg.audio_backend = AudioBackendKind::kNull;
  emu_cfg.enable_vblank_thread = true;

  // Case A: Guest presents black frames on swaps 1..6 and bright multi-color scene on swap 7+.
  // wait_visual_change with min_luma_delta + min_non_black_ratio rides out the fade and exits
  // immediately upon the scene transition so the subsequent capture sees zero black-screen errors.
  {
    const std::vector<std::byte> fade_xex =
        BuildFadeOrWedgePlaytestGuestXex2(/*black_until_swap=*/6);
    const auto script = PlaytestScript::LoadFromString(R"(
name = "wait_visual_change_luma_transition"
default_max_ms = 5000
sample_interval_ms = 2

[[steps]]
action = "wait"
label = "enter_black_fade"
duration_ms = 1000
wait_swaps = 2

[[steps]]
action = "wait_visual_change"
label = "wait_scene_fade_in"
min_luma_delta = 0.05
min_non_black_ratio = 0.50
max_wait_swaps = 30
duration_ms = 3000

[[steps]]
action = "capture"
label = "post_fade_scene"
)");
    REQUIRE(script.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "luma_transition";
    run_cfg.max_ms = 5000U;
    run_cfg.emit_auto_issues = true;

    const PlaytestReport rep =
        PlaytestHarness::RunXexBuffer("fade_wvc.xex", fade_xex, emu_cfg, *script.script, run_cfg);
    INFO("summary=" << rep.summary
                    << " detail1=" << (rep.steps.size() > 1U ? rep.steps[1].detail : ""));
    REQUIRE(rep.boot.ok);
    CHECK(rep.passed);
    CHECK(rep.error_count == 0U);
    CHECK_FALSE(HasIssueCategory(rep.issues, IssueCategory::kBlackScreen));
    REQUIRE(rep.steps.size() == 3U);
    CHECK(rep.steps[1].action == PlaytestAction::kWaitVisualChange);
    CHECK(rep.steps[1].passed);
    CHECK(rep.steps[1].has_visual_delta_probe);
    CHECK(rep.steps[1].pre_post_frame_mad >= 0.05);
    CHECK(rep.steps[1].detail.find("visual change detected") != std::string::npos);
    CHECK(rep.steps[1].swaps_at_end >= 7U);
    CHECK(rep.steps[1].swaps_at_end < rep.steps[1].swaps_at_start + 30U);
    REQUIRE(rep.frames.size() == 1U);
    CHECK(rep.frames[0].metrics.non_black_ratio > 0.90);

    const std::string json = PlaytestHarness::SerializeReportJson(rep);
    CHECK(json.find(R"("action": "wait_visual_change")") != std::string::npos);
  }

  // Case B: Transition detected via min_hash_hamming alone (64-bit dHash Hamming distance).
  {
    const std::vector<std::byte> fade_xex =
        BuildFadeOrWedgePlaytestGuestXex2(/*black_until_swap=*/6);
    const auto script = PlaytestScript::LoadFromString(R"(
name = "wait_visual_change_hash_transition"
default_max_ms = 5000
sample_interval_ms = 2

[[steps]]
action = "wait"
label = "enter_black_fade"
duration_ms = 1000
wait_swaps = 2

[[steps]]
action = "wait_visual_change"
label = "wait_hash_change"
min_hash_hamming = 4
min_non_black_ratio = 0.25
max_wait_swaps = 30
duration_ms = 3000
)");
    REQUIRE(script.ok);

    PlaytestRunConfig run_cfg{};
    run_cfg.output_dir = scratch_root / "hash_transition";
    run_cfg.max_ms = 5000U;
    run_cfg.emit_auto_issues = false;

    const PlaytestReport rep =
        PlaytestHarness::RunXexBuffer("hash_wvc.xex", fade_xex, emu_cfg, *script.script, run_cfg);
    INFO("summary=" << rep.summary
                    << " detail1=" << (rep.steps.size() > 1U ? rep.steps[1].detail : ""));
    REQUIRE(rep.boot.ok);
    CHECK(rep.passed);
    REQUIRE(rep.steps.size() == 2U);
    CHECK(rep.steps[1].detail.find("visual change detected") != std::string::npos);
    CHECK(rep.steps[1].swaps_at_end >= 7U);
  }

  // Case C: Static unchanged frames exhaust max_wait_swaps cleanly (fail_on_timeout = false)
  // AND fail cleanly with an AssertionFailed issue when fail_on_timeout = true.
  {
    const std::vector<std::byte> static_black_xex =
        BuildFadeOrWedgePlaytestGuestXex2(/*black_until_swap=*/500);
    const auto soft_script = PlaytestScript::LoadFromString(R"(
name = "wait_visual_change_soft_timeout"
default_max_ms = 4000
sample_interval_ms = 2

[[steps]]
action = "wait"
label = "settle_static"
duration_ms = 800
wait_swaps = 2

[[steps]]
action = "wait_visual_change"
label = "wait_timeout_soft"
min_luma_delta = 0.05
max_wait_swaps = 4
duration_ms = 2000
)");
    REQUIRE(soft_script.ok);

    PlaytestRunConfig soft_cfg{};
    soft_cfg.output_dir = scratch_root / "soft_timeout";
    soft_cfg.max_ms = 4000U;
    soft_cfg.emit_auto_issues = false;

    const PlaytestReport soft_rep = PlaytestHarness::RunXexBuffer(
        "static_soft.xex", static_black_xex, emu_cfg, *soft_script.script, soft_cfg);
    INFO("soft_detail=" << (soft_rep.steps.size() > 1U ? soft_rep.steps[1].detail : ""));
    REQUIRE(soft_rep.boot.ok);
    CHECK(soft_rep.passed);
    REQUIRE(soft_rep.steps.size() == 2U);
    CHECK(soft_rep.steps[1].passed);
    CHECK(soft_rep.steps[1].detail.find("visual change timed out") != std::string::npos);
    CHECK(soft_rep.steps[1].swaps_at_end >= soft_rep.steps[1].swaps_at_start + 4U);
    CHECK(soft_rep.steps[1].pre_post_frame_mad < 0.01);

    const auto strict_script = PlaytestScript::LoadFromString(R"(
name = "wait_visual_change_strict_timeout"
default_max_ms = 4000
sample_interval_ms = 2

[[steps]]
action = "wait"
label = "settle_static"
duration_ms = 800
wait_swaps = 2

[[steps]]
action = "wait_visual_change"
label = "wait_timeout_strict"
min_luma_delta = 0.05
max_wait_swaps = 4
duration_ms = 2000
fail_on_timeout = true
)");
    REQUIRE(strict_script.ok);

    PlaytestRunConfig strict_cfg{};
    strict_cfg.output_dir = scratch_root / "strict_timeout";
    strict_cfg.max_ms = 4000U;
    strict_cfg.emit_auto_issues = false;

    const PlaytestReport strict_rep = PlaytestHarness::RunXexBuffer(
        "static_strict.xex", static_black_xex, emu_cfg, *strict_script.script, strict_cfg);
    INFO("strict_detail=" << (strict_rep.steps.size() > 1U ? strict_rep.steps[1].detail : ""));
    REQUIRE(strict_rep.boot.ok);
    CHECK_FALSE(strict_rep.passed);
    REQUIRE(strict_rep.steps.size() == 2U);
    CHECK_FALSE(strict_rep.steps[1].passed);
    CHECK(strict_rep.steps[1].detail.find("visual change timed out") != std::string::npos);
    CHECK(HasIssueCategory(strict_rep.issues, IssueCategory::kAssertionFailed));

    // Duration timeout (duration_ms expires well before max_wait_swaps = 500).
    const auto dur_script = PlaytestScript::LoadFromString(R"(
name = "wait_visual_change_duration_timeout"
default_max_ms = 4000
sample_interval_ms = 2

[[steps]]
action = "wait"
label = "settle_static"
duration_ms = 800
wait_swaps = 2

[[steps]]
action = "wait_visual_change"
label = "wait_timeout_duration"
min_luma_delta = 0.05
max_wait_swaps = 500
duration_ms = 80
)");
    REQUIRE(dur_script.ok);

    PlaytestRunConfig dur_cfg{};
    dur_cfg.output_dir = scratch_root / "duration_timeout";
    dur_cfg.max_ms = 4000U;
    dur_cfg.emit_auto_issues = false;

    const PlaytestReport dur_rep = PlaytestHarness::RunXexBuffer(
        "static_dur.xex", static_black_xex, emu_cfg, *dur_script.script, dur_cfg);
    REQUIRE(dur_rep.boot.ok);
    CHECK(dur_rep.passed);
    REQUIRE(dur_rep.steps.size() == 2U);
    CHECK(dur_rep.steps[1].passed);
    CHECK(dur_rep.steps[1].detail.find("visual change timed out") != std::string::npos);
    CHECK(dur_rep.steps[1].swaps_at_end < dur_rep.steps[1].swaps_at_start + 500U);
  }

  fs::remove_all(scratch_root, ec);
}

TEST_CASE("ClassifyShaderArchiveState and playtest_report.json archive_state parity",
          "[runtime][playtest][archive_state][sprint16]") {
  // Matches scripts/diff_playtest.py::classify_archive_state() across every branch.
  {
    PlaytestGpuSummary gpu{};
    gpu.draws_executed = 0U;
    gpu.shader_archive_loaded = true;
    CHECK(ClassifyShaderArchiveState(gpu) == "n/a");

    PlaytestReport rep{};
    rep.gpu = gpu;
    const std::string json = PlaytestHarness::SerializeReportJson(rep);
    CHECK(json.find(R"("archive_state": "n/a")") != std::string::npos);
  }

  {
    PlaytestGpuSummary gpu{};
    gpu.draws_executed = 1000U;
    gpu.shader_archive_loaded = false;
    gpu.pipeline_compiles = 50U;
    gpu.shader_archive_binary_hits = 50U;
    gpu.pipeline_hitches_gt_100ms = 0U;
    CHECK(ClassifyShaderArchiveState(gpu) == "cold");

    PlaytestReport rep{};
    rep.gpu = gpu;
    const std::string json = PlaytestHarness::SerializeReportJson(rep);
    CHECK(json.find(R"("archive_state": "cold")") != std::string::npos);
  }

  {
    // Loaded archive with >= 5 PSO hitches is classified "cold".
    PlaytestGpuSummary gpu{};
    gpu.draws_executed = 5000U;
    gpu.shader_archive_loaded = true;
    gpu.pipeline_compiles = 100U;
    gpu.shader_archive_binary_hits = 95U;
    gpu.pipeline_hitches_gt_100ms = 5U;
    CHECK(ClassifyShaderArchiveState(gpu) == "cold");
  }

  {
    // Loaded archive with compiles > 8 and hit ratio < 30% is classified "cold".
    PlaytestGpuSummary gpu{};
    gpu.draws_executed = 5000U;
    gpu.shader_archive_loaded = true;
    gpu.pipeline_compiles = 100U;
    gpu.shader_archive_binary_hits = 29U;
    gpu.pipeline_hitches_gt_100ms = 0U;
    CHECK(ClassifyShaderArchiveState(gpu) == "cold");
  }

  {
    // Loaded archive with 30% <= hit ratio < 70% is classified "partial".
    PlaytestGpuSummary gpu{};
    gpu.draws_executed = 5000U;
    gpu.shader_archive_loaded = true;
    gpu.pipeline_compiles = 100U;
    gpu.shader_archive_binary_hits = 69U;
    gpu.pipeline_hitches_gt_100ms = 0U;
    CHECK(ClassifyShaderArchiveState(gpu) == "partial");

    PlaytestReport rep{};
    rep.gpu = gpu;
    const std::string json = PlaytestHarness::SerializeReportJson(rep);
    CHECK(json.find(R"("archive_state": "partial")") != std::string::npos);
  }

  {
    // Loaded archive with high hit ratio but 3..4 PSO hitches is classified "partial".
    PlaytestGpuSummary gpu{};
    gpu.draws_executed = 5000U;
    gpu.shader_archive_loaded = true;
    gpu.pipeline_compiles = 100U;
    gpu.shader_archive_binary_hits = 90U;
    gpu.pipeline_hitches_gt_100ms = 3U;
    CHECK(ClassifyShaderArchiveState(gpu) == "partial");
  }

  {
    // Loaded archive with compiles <= 8 and PSO hitches <= 2 is classified "warm".
    PlaytestGpuSummary gpu{};
    gpu.draws_executed = 500U;
    gpu.shader_archive_loaded = true;
    gpu.pipeline_compiles = 8U;
    gpu.shader_archive_binary_hits = 0U;
    gpu.pipeline_hitches_gt_100ms = 2U;
    CHECK(ClassifyShaderArchiveState(gpu) == "warm");
  }

  {
    // Loaded archive with hits >= 70% of compiles and PSO hitches <= 2 is classified "warm".
    PlaytestGpuSummary gpu{};
    gpu.draws_executed = 50000U;
    gpu.shader_archive_loaded = true;
    gpu.pipeline_compiles = 100U;
    gpu.shader_archive_binary_hits = 70U;
    gpu.pipeline_hitches_gt_100ms = 2U;
    CHECK(ClassifyShaderArchiveState(gpu) == "warm");

    PlaytestReport rep{};
    rep.gpu = gpu;
    rep.gpu.archive_state = std::string(ClassifyShaderArchiveState(gpu));
    const std::string json = PlaytestHarness::SerializeReportJson(rep);
    CHECK(json.find(R"("archive_state": "warm")") != std::string::npos);
  }
}

TEST_CASE("All 6 external QA scenarios parse cleanly and align with reference_specs checkpoints",
          "[runtime][playtest][scenarios][sprint16]") {
  const fs::path playtest_dir =
      fs::path(__FILE__).parent_path().parent_path().parent_path() / "playtest";
  const fs::path scenarios_dir = playtest_dir / "scenarios";
  const fs::path ref_dir = playtest_dir / "reference_specs";
  REQUIRE(fs::is_directory(scenarios_dir));

  constexpr std::array<std::string_view, 6U> k_scenario_tids = {
      "4D530910",  // Forza Motorsport 4
      "4D53085F",  // Viva Pinata: Trouble in Paradise
      "4D53082D",  // Gears of War 2
      "4D530919",  // Halo 4
      "545407F8",  // Midnight Club: Los Angeles
      "584109C0",  // Fez
  };
  constexpr std::array<std::string_view, 5U> k_canonical_checkpoints = {
      "title_screen", "main_menu", "opening_scene", "early_gameplay", "heavy_lighting_stress",
  };

  for (const std::string_view tid : k_scenario_tids) {
    const fs::path scen_path = scenarios_dir / (std::string(tid) + ".playtest.toml");
    INFO("scenario=" << scen_path.string());
    REQUIRE(fs::is_regular_file(scen_path));

    const auto loaded = PlaytestScript::LoadFromFile(scen_path);
    INFO("err=" << loaded.error_message);
    REQUIRE(loaded.ok);
    REQUIRE(loaded.script != nullptr);

    const PlaytestScript& script = *loaded.script;
    CHECK_FALSE(script.name.empty());
    CHECK(script.default_max_ms >= 90000U);
    CHECK(script.warmup_ms >= 20000U);

    // Cross-check against the corresponding real-hardware ReferenceSpec.
    const fs::path ref_path = ref_dir / (std::string(tid) + ".reference.toml");
    REQUIRE(fs::is_regular_file(ref_path));
    const auto loaded_ref = LoadReferenceSpecFromFile(ref_path);
    REQUIRE(loaded_ref.ok);

    std::size_t wait_visual_change_count = 0U;
    std::size_t input_step_count = 0U;
    std::size_t analog_step_count = 0U;
    bool has_perf_gate = false;
    bool fez_has_fade_guard = false;
    std::array<bool, 5U> seen_checkpoints{};

    for (const PlaytestStep& st : script.steps) {
      if (st.action == PlaytestAction::kWaitVisualChange) {
        ++wait_visual_change_count;
        if (tid == "584109C0" && st.min_non_black_ratio.value_or(0.0) >= 0.15) {
          fez_has_fade_guard = true;
        }
      } else if (st.action == PlaytestAction::kPress || st.action == PlaytestAction::kHold) {
        ++input_step_count;
      } else if (st.action == PlaytestAction::kAnalog) {
        ++input_step_count;
        ++analog_step_count;
      } else if (st.action == PlaytestAction::kCapture) {
        CHECK(st.settle_non_black_swaps >= 20U);
        for (std::size_t c = 0U; c < k_canonical_checkpoints.size(); ++c) {
          if (st.label == k_canonical_checkpoints[c]) {
            seen_checkpoints[c] = true;
            CHECK(loaded_ref.spec.FindCheckpoint(st.label) != nullptr);
          }
        }
      } else if (st.action == PlaytestAction::kAssertPerf) {
        has_perf_gate = true;
        CHECK(st.max_rss_mib.value_or(0.0) == Catch::Approx(3584.0));
        CHECK(st.max_audio_underruns.value_or(99U) == 0U);
      }
    }

    CHECK(wait_visual_change_count >= 2U);
    CHECK(input_step_count >= 4U);
    CHECK(analog_step_count >= 1U);
    CHECK(has_perf_gate);
    for (std::size_t c = 0U; c < k_canonical_checkpoints.size(); ++c) {
      INFO("tid=" << tid << " checkpoint=" << k_canonical_checkpoints[c]);
      CHECK(seen_checkpoints[c]);
    }
    if (tid == "584109C0") {
      CHECK(fez_has_fade_guard);
    }
  }
}
