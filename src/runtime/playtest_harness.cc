// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/audio_system.h"
#include "xello/base/clock.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/gpu/common/graphics_system.h"
#include "xello/gpu/metal4/edram_manager.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/metal4_graphics_system.h"
#include "xello/hid/input_system.h"
#include "xello/hid/mac_input_system.h"
#include "xello/kernel/export_resolver.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xthread.h"
#include "xello/memory/memory.h"
#include "xello/runtime/title_profile.h"
#include "xello/vfs/disc_image_device.h"
#include "xello/vfs/host_path_device.h"
#include "xello/vfs/stfs_container_device.h"
#include "xello/vfs/virtual_file_system.h"
#include "xello/vfs/xcontent_device.h"
#include "xello/vfs/zarchive_device.h"

#include "playtest_internal.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <mach/mach.h>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace xello::runtime {

namespace {

namespace fs = std::filesystem;

using detail::ComputeFrameDiffMad;
using detail::ComputeMeanLuma;
using detail::ComputeNonBlackRatio;
using detail::EqualsIgnoreCaseAscii;
using detail::FindMatchingReferenceCheckpoint;
using detail::MakeIssue;
using detail::PixelLuma01;
using detail::ResizeRgbaBilinear;
using detail::SanitizeFilenameToken;
using detail::TrimAscii;

struct FrameFingerprint {
  static constexpr std::uint32_t k_grid_w = 32U;
  static constexpr std::uint32_t k_grid_h = 18U;
  static constexpr std::size_t k_grid_size =
      static_cast<std::size_t>(k_grid_w) * static_cast<std::size_t>(k_grid_h);

  bool valid = false;
  double mean_luma = 0.0;
  double non_black_ratio = 0.0;
  std::uint64_t dhash64 = 0U;
  std::array<float, k_grid_size> luma_grid{};
};

[[nodiscard]] FrameFingerprint ComputeFrameFingerprint(const RgbaImage& image) noexcept {
  FrameFingerprint fp{};
  if (image.empty()) {
    return fp;
  }

  constexpr double k_black_luma_thresh = 4.0 / 255.0;
  const std::uint64_t w = image.width;
  const std::uint64_t h = image.height;
  const auto sample_luma = [&](std::uint32_t x, std::uint32_t y) noexcept -> double {
    const std::size_t off =
        (static_cast<std::size_t>(y) * static_cast<std::size_t>(image.width) + x) * 4U;
    return PixelLuma01(image.rgba[off + 0U], image.rgba[off + 1U], image.rgba[off + 2U]);
  };

  double luma_sum = 0.0;
  std::uint32_t non_black = 0U;
  for (std::uint32_t gy = 0U; gy < FrameFingerprint::k_grid_h; ++gy) {
    const auto sy = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        h - 1U, ((static_cast<std::uint64_t>(gy) * 2U + 1U) * h) /
                    (static_cast<std::uint64_t>(FrameFingerprint::k_grid_h) * 2U)));
    for (std::uint32_t gx = 0U; gx < FrameFingerprint::k_grid_w; ++gx) {
      const auto sx = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          w - 1U, ((static_cast<std::uint64_t>(gx) * 2U + 1U) * w) /
                      (static_cast<std::uint64_t>(FrameFingerprint::k_grid_w) * 2U)));
      const double luma = sample_luma(sx, sy);
      const std::size_t idx =
          static_cast<std::size_t>(gy) * FrameFingerprint::k_grid_w + static_cast<std::size_t>(gx);
      fp.luma_grid[idx] = static_cast<float>(luma);
      luma_sum += luma;
      if (luma > k_black_luma_thresh) {
        ++non_black;
      }
    }
  }
  fp.mean_luma = luma_sum / static_cast<double>(FrameFingerprint::k_grid_size);
  fp.non_black_ratio =
      static_cast<double>(non_black) / static_cast<double>(FrameFingerprint::k_grid_size);

  // 9x8 anti-aliased luma grid -> 64-bit horizontal difference hash (dHash).
  constexpr std::uint32_t k_hash_cols = 9U;
  constexpr std::uint32_t k_hash_rows = 8U;
  std::array<std::array<double, k_hash_cols>, k_hash_rows> tiles{};
  for (std::uint32_t ty = 0U; ty < k_hash_rows; ++ty) {
    const auto sy0 = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        h - 1U, ((static_cast<std::uint64_t>(ty) * 4U + 1U) * h) / (k_hash_rows * 4U)));
    const auto sy1 = static_cast<std::uint32_t>(std::min<std::uint64_t>(
        h - 1U, ((static_cast<std::uint64_t>(ty) * 4U + 3U) * h) / (k_hash_rows * 4U)));
    for (std::uint32_t tx = 0U; tx < k_hash_cols; ++tx) {
      const auto sx0 = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          w - 1U, ((static_cast<std::uint64_t>(tx) * 4U + 1U) * w) / (k_hash_cols * 4U)));
      const auto sx1 = static_cast<std::uint32_t>(std::min<std::uint64_t>(
          w - 1U, ((static_cast<std::uint64_t>(tx) * 4U + 3U) * w) / (k_hash_cols * 4U)));
      tiles[ty][tx] = 0.25 * (sample_luma(sx0, sy0) + sample_luma(sx1, sy0) +
                              sample_luma(sx0, sy1) + sample_luma(sx1, sy1));
    }
  }

  std::uint64_t dhash = 0U;
  for (std::uint32_t ty = 0U; ty < k_hash_rows; ++ty) {
    for (std::uint32_t tx = 0U; tx < 8U; ++tx) {
      if (tiles[ty][tx] > tiles[ty][tx + 1U] + 1e-4) {
        dhash |= (std::uint64_t{1U} << ((ty * 8U) + tx));
      }
    }
  }
  fp.dhash64 = dhash;
  fp.valid = true;
  return fp;
}

[[nodiscard]] double ComputeFingerprintLumaDelta(const FrameFingerprint& a,
                                                 const FrameFingerprint& b) noexcept {
  double abs_sum = 0.0;
  for (std::size_t i = 0U; i < FrameFingerprint::k_grid_size; ++i) {
    abs_sum += std::fabs(static_cast<double>(a.luma_grid[i]) - static_cast<double>(b.luma_grid[i]));
  }
  return abs_sum / static_cast<double>(FrameFingerprint::k_grid_size);
}

[[nodiscard]] std::uint32_t ComputeFingerprintHammingDistance(const FrameFingerprint& a,
                                                              const FrameFingerprint& b) noexcept {
  return static_cast<std::uint32_t>(std::popcount(a.dhash64 ^ b.dhash64));
}

[[nodiscard]] double QueryResidentMemoryMiB() noexcept {
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (::task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info),
                  &count) == KERN_SUCCESS) {
    return static_cast<double>(vm_info.phys_footprint) / (1024.0 * 1024.0);
  }
  return 0.0;
}

[[nodiscard]] bool IsGuestVirtualRangeReadable(const xello::memory::Memory& memory,
                                               std::uint32_t guest_addr,
                                               std::size_t byte_size) noexcept {
  if (guest_addr == 0U || byte_size == 0U) {
    return false;
  }
  const std::uint64_t end_addr = static_cast<std::uint64_t>(guest_addr) + byte_size;
  if (end_addr > 0x100000000ULL) {
    return false;
  }
  if (memory.IsPhysicalMirrorAddress(guest_addr)) {
    const std::uint32_t phys = memory.PhysicalMirrorToPhysical(guest_addr);
    return (static_cast<std::uint64_t>(phys) + byte_size) <= xello::memory::physical_ram_size;
  }
  constexpr std::uint64_t k_page = 0x1000ULL;
  for (std::uint64_t addr = guest_addr & ~0xFFFULL; addr < end_addr; addr += k_page) {
    if (memory.QueryProtect(static_cast<std::uint32_t>(addr)) ==
        xello::memory::PageAccess::kNoAccess) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool HasAnyNonZeroRgb(std::span<const std::uint8_t> rgba) noexcept {
  for (std::size_t i = 0U; i + 3U < rgba.size(); i += 4U) {
    if (rgba[i] != 0U || rgba[i + 1U] != 0U || rgba[i + 2U] != 0U) {
      return true;
    }
  }
  return false;
}

[[nodiscard]] bool TryReadGuestFrontbufferRgba8(const Emulator& emulator, RgbaImage* out_image) {
  const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
  const Emulator::SubsystemSnapshot snap = emulator.AcquireSubsystemSnapshot();
  const auto* gfx = snap.graphics_system.get();
  const auto* mem = snap.memory.get();
  if (gfx == nullptr || mem == nullptr || !mem->IsInitialized()) {
    return false;
  }

  const gpu::SwapEventInfo swap = gfx->LastSwapInfo();
  if (swap.frontbuffer_ptr == 0U) {
    return false;
  }

  const gpu::DisplayMode mode = gfx->GetCurrentDisplayMode();
  const std::uint32_t width = (swap.frontbuffer_width > 0U) ? swap.frontbuffer_width : mode.width;
  const std::uint32_t height =
      (swap.frontbuffer_height > 0U) ? swap.frontbuffer_height : mode.height;
  if (width == 0U || height == 0U || width > 4096U || height > 4096U) {
    return false;
  }

  const std::size_t byte_size =
      static_cast<std::size_t>(width) * static_cast<std::size_t>(height) * 4U;
  if (byte_size > 64ULL * 1024ULL * 1024ULL) {
    return false;
  }

  const std::uint8_t* src = nullptr;
  if (IsGuestVirtualRangeReadable(*mem, swap.frontbuffer_ptr, byte_size)) {
    src = mem->TranslateVirtual(swap.frontbuffer_ptr);
  } else if (static_cast<std::uint64_t>(swap.frontbuffer_ptr) + byte_size <=
             xello::memory::physical_ram_size) {
    src = mem->TranslatePhysical(swap.frontbuffer_ptr);
  }
  if (src == nullptr) {
    return false;
  }

  out_image->width = width;
  out_image->height = height;
  out_image->rgba.resize(byte_size);
  std::memcpy(out_image->rgba.data(), src, byte_size);

  // If the guest frontbuffer stores RGBX (all alpha bytes == 0) with visible RGB data,
  // normalize alpha to 255 so saved PNGs render visibly in standard image viewers.
  bool any_nonzero_alpha = false;
  for (std::size_t i = 3U; i < byte_size; i += 4U) {
    if (out_image->rgba[i] != 0U) {
      any_nonzero_alpha = true;
      break;
    }
  }
  if (!any_nonzero_alpha && HasAnyNonZeroRgb(out_image->rgba)) {
    for (std::size_t i = 3U; i < byte_size; i += 4U) {
      out_image->rgba[i] = 255U;
    }
  }
  return true;
}

[[nodiscard]] bool CaptureFrameFromEmulator(const Emulator& emulator, RgbaImage* out_image,
                                            std::string* out_source) {
  if (out_image == nullptr || out_source == nullptr) {
    return false;
  }
  out_image->width = 0U;
  out_image->height = 0U;
  out_image->rgba.clear();
  *out_source = "unavailable";

  const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
  const auto gfx_holder = emulator.graphics_system_shared();
  if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx_holder.get())) {
    RgbaImage m4_img{};
    if (m4->ReadbackLastFrameRGBA8(&m4_img.rgba, &m4_img.width, &m4_img.height) &&
        !m4_img.empty()) {
      const gpu::metal4::Metal4GraphicsStats m4_stats = m4->Stats();
      if (m4_stats.draws_executed > 0U || HasAnyNonZeroRgb(m4_img.rgba)) {
        *out_image = std::move(m4_img);
        *out_source = "metal4_readback";
        return true;
      }
      // No Metal 4.1 draws yet and readback is blank: check if guest wrote directly to a
      // guest RAM frontbuffer (e.g. homebrew/synthetic software-rendered frontbuffer).
      RgbaImage fb_img{};
      if (TryReadGuestFrontbufferRgba8(emulator, &fb_img) && HasAnyNonZeroRgb(fb_img.rgba)) {
        *out_image = std::move(fb_img);
        *out_source = "guest_frontbuffer";
        return true;
      }
      *out_image = std::move(m4_img);
      *out_source = "metal4_readback";
      return true;
    }
  }

  if (TryReadGuestFrontbufferRgba8(emulator, out_image)) {
    *out_source = "guest_frontbuffer";
    return true;
  }
  return false;
}

void PushNullInputKeystrokeTransitions(hid::NullInputSystem& null_in, std::uint32_t user_index,
                                       std::uint16_t prev_buttons, std::uint16_t next_buttons) {
  const auto changed = static_cast<std::uint16_t>(prev_buttons ^ next_buttons);
  if (changed == 0U) {
    return;
  }
  for (std::uint32_t bit = 0U; bit < 16U; ++bit) {
    const auto mask = static_cast<std::uint16_t>(1U << bit);
    if ((changed & mask) == 0U) {
      continue;
    }
    const std::uint16_t vk = hid::XInputButtonBitToVirtualKey(mask);
    if (vk == 0U) {
      continue;
    }
    hid::XInputKeystroke ks{};
    ks.virtual_key = vk;
    ks.flags =
        ((next_buttons & mask) != 0U) ? hid::xinput_keystroke_keydown : hid::xinput_keystroke_keyup;
    ks.user_index = static_cast<std::uint8_t>(user_index);
    null_in.PushVirtualKeystroke(ks);
  }
}

void ApplyVirtualControllerState(Emulator& emulator, std::uint32_t user_index,
                                 const hid::XInputGamepad& gamepad) {
  const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
  const auto input_holder = emulator.input_system_shared();
  hid::IInputSystem* input = input_holder.get();
  if (input == nullptr || user_index >= hid::max_input_users) {
    return;
  }
  if (auto* null_in = dynamic_cast<hid::NullInputSystem*>(input)) {
    hid::XInputState prev_state{};
    std::uint16_t prev_buttons = 0U;
    if (null_in->GetState(user_index, &prev_state) == hid::InputResult::kSuccess) {
      prev_buttons = prev_state.gamepad.buttons;
    }
    null_in->SetUserConnected(user_index, true);
    null_in->SetVirtualState(user_index, gamepad);
    PushNullInputKeystrokeTransitions(*null_in, user_index, prev_buttons, gamepad.buttons);
    return;
  }
  input->SetVirtualState(user_index, gamepad);
}

void ReleaseAllVirtualControllers(Emulator& emulator) {
  const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
  const auto input_holder = emulator.input_system_shared();
  hid::IInputSystem* input = input_holder.get();
  if (input == nullptr) {
    return;
  }
  const hid::XInputGamepad neutral{};
  if (auto* null_in = dynamic_cast<hid::NullInputSystem*>(input)) {
    for (std::uint32_t u = 0U; u < hid::max_input_users; ++u) {
      hid::XInputState prev_state{};
      std::uint16_t prev_buttons = 0U;
      if (null_in->GetState(u, &prev_state) == hid::InputResult::kSuccess) {
        prev_buttons = prev_state.gamepad.buttons;
      }
      null_in->SetVirtualState(u, neutral);
      PushNullInputKeystrokeTransitions(*null_in, u, prev_buttons, 0U);
    }
    return;
  }
  for (std::uint32_t u = 0U; u < hid::max_input_users; ++u) {
    input->SetVirtualState(u, neutral);
  }
  if (auto* mac_in = dynamic_cast<hid::MacInputSystem*>(input)) {
    for (std::uint32_t u = 0U; u < hid::max_input_users; ++u) {
      mac_in->ClearVirtualState(u);
    }
  }
}

struct SwapTelemetryTracker {
  std::mutex mutex;
  std::uint64_t session_start_ns = xello::base::QueryHostUptimeNs();
  double configured_warmup_ms = 0.0;
  bool warmup_explicit = false;
  std::uint64_t last_swap_count = 0U;
  std::uint64_t last_swap_ns = 0U;
  std::vector<double> frame_times_ms;
  std::vector<double> frame_elapsed_ms;
  std::vector<RssSample> rss_samples;
  double peak_rss_mib = 0.0;

  [[nodiscard]] double ElapsedMsFromNs(std::uint64_t timestamp_ns) const noexcept {
    if (timestamp_ns <= session_start_ns) {
      return 0.0;
    }
    return static_cast<double>(timestamp_ns - session_start_ns) / 1'000'000.0;
  }

  void RecordRssSampleLocked(double elapsed_ms, double rss_mib, bool force = false) {
    peak_rss_mib = std::max(peak_rss_mib, rss_mib);
    const double clamped_ms = std::max(0.0, elapsed_ms);
    if (!force && !rss_samples.empty()) {
      const double min_interval_ms = (clamped_ms < 5000.0) ? 25.0 : 250.0;
      if ((clamped_ms - rss_samples.back().elapsed_ms) < min_interval_ms) {
        return;
      }
    }
    const double mono_ms =
        rss_samples.empty() ? clamped_ms : std::max(clamped_ms, rss_samples.back().elapsed_ms);
    rss_samples.push_back(RssSample{.elapsed_ms = mono_ms, .rss_mib = rss_mib});
  }

  void SampleRss(bool force = false) {
    const double rss = QueryResidentMemoryMiB();
    const double elapsed_ms = ElapsedMsFromNs(xello::base::QueryHostUptimeNs());
    std::scoped_lock lock(mutex);
    RecordRssSampleLocked(elapsed_ms, rss, force);
  }

  void RecordSwapEvent(std::uint64_t swap_count, std::uint64_t timestamp_ns) {
    std::scoped_lock lock(mutex);
    if (swap_count == 0U || swap_count == last_swap_count) {
      return;
    }
    if (swap_count < last_swap_count) {
      // Title relaunch (@0x0257) reset the active graphics backend's swap counter.
      last_swap_count = swap_count;
      last_swap_ns = timestamp_ns;
      return;
    }
    if (last_swap_count > 0U && timestamp_ns > last_swap_ns) {
      const std::uint64_t delta_swaps = swap_count - last_swap_count;
      const double total_ms = static_cast<double>(timestamp_ns - last_swap_ns) / 1'000'000.0;
      const double per_swap_ms = total_ms / static_cast<double>(delta_swaps);
      const double prev_elapsed_ms = ElapsedMsFromNs(last_swap_ns);
      const std::uint64_t capped = std::min<std::uint64_t>(delta_swaps, 64U);
      for (std::uint64_t i = 0U; i < capped; ++i) {
        frame_times_ms.push_back(per_swap_ms);
        frame_elapsed_ms.push_back(prev_elapsed_ms + (per_swap_ms * static_cast<double>(i + 1U)));
      }
    }
    last_swap_count = swap_count;
    last_swap_ns = timestamp_ns;
  }

  void SampleFromEmulator(const Emulator& emulator) {
    SampleRss(/*force=*/false);
    const Emulator::ScopedSharedLifecycleLock lifecycle_lock(emulator);
    if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
      const gpu::SwapEventInfo info = gfx->LastSwapInfo();
      const std::uint64_t sc = std::max(info.swap_count, gfx->swap_count());
      if (sc > 0U) {
        const std::uint64_t ts =
            (info.timestamp_ns != 0U) ? info.timestamp_ns : xello::base::QueryHostUptimeNs();
        RecordSwapEvent(sc, ts);
      }
    }
  }

  [[nodiscard]] PlaytestPerfSummary SnapshotPerf(double current_elapsed_ms = -1.0) {
    const double final_rss = QueryResidentMemoryMiB();
    const double now_ms = (current_elapsed_ms >= 0.0)
                              ? current_elapsed_ms
                              : ElapsedMsFromNs(xello::base::QueryHostUptimeNs());
    std::scoped_lock lock(mutex);
    RecordRssSampleLocked(now_ms, final_rss, /*force=*/true);
    std::optional<double> hitch_warmup_ms;
    if (warmup_explicit && configured_warmup_ms > 0.0) {
      hitch_warmup_ms = configured_warmup_ms;
    } else if (configured_warmup_ms > 0.0) {
      const double observed_span =
          std::max(now_ms, frame_elapsed_ms.empty() ? 0.0 : frame_elapsed_ms.back());
      if (observed_span >= configured_warmup_ms) {
        hitch_warmup_ms = configured_warmup_ms;
      }
    }
    return ComputePerfSummaryWithSoakTelemetry(frame_times_ms, frame_elapsed_ms, rss_samples,
                                               now_ms, 0.20, hitch_warmup_ms, peak_rss_mib,
                                               final_rss);
  }
};

struct PlaytestLaunchTarget {
  bool is_buffer = false;
  fs::path title_path;
  std::string module_name;
  std::span<const std::byte> xex_bytes;
};

[[nodiscard]] std::unique_ptr<vfs::VfsDevice> CreateReadOnlyDiscDevice(
    const fs::path& resolved_path, vfs::PackageFormat* out_format, std::string* out_error) {
  if (out_format != nullptr) {
    *out_format = vfs::PackageFormat::kUnknown;
  }
  std::error_code ec;
  if (!fs::exists(resolved_path, ec)) {
    if (out_error != nullptr) {
      *out_error = "target disc path not found: '" + resolved_path.string() + "'";
    }
    return nullptr;
  }

  const vfs::PackageFormat fmt = vfs::DetectPackageFormat(resolved_path);
  if (out_format != nullptr) {
    *out_format = fmt;
  }
  switch (fmt) {
    case vfs::PackageFormat::kDiscImage:
      return std::make_unique<vfs::DiscImageDevice>(vfs::kCdromDevicePath, resolved_path);
    case vfs::PackageFormat::kZArchive:
      return std::make_unique<vfs::DiscZArchiveDevice>(vfs::kCdromDevicePath, resolved_path);
    case vfs::PackageFormat::kStfs:
      return std::make_unique<vfs::StfsContainerDevice>(vfs::kCdromDevicePath, resolved_path);
    case vfs::PackageFormat::kSvod:
      return std::make_unique<vfs::XContentContainerDevice>(vfs::kCdromDevicePath, resolved_path);
    case vfs::PackageFormat::kHostDirectory:
      return std::make_unique<vfs::HostPathDevice>(vfs::kCdromDevicePath, resolved_path,
                                                   /*read_only=*/true);
    case vfs::PackageFormat::kUnknown:
      if (out_error != nullptr) {
        *out_error =
            "unsupported or unrecognized disc package format at '" + resolved_path.string() + "'";
      }
      return nullptr;
  }
  return nullptr;
}

[[nodiscard]] PlaytestReport ExecutePlaytestSession(const PlaytestLaunchTarget& target,
                                                    const EmulatorConfig& emu_config,
                                                    const PlaytestScript& script,
                                                    const PlaytestRunConfig& run_config) {
  const auto session_t0 = std::chrono::steady_clock::now();
  const auto elapsed_since_start_ms = [&]() -> double {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - session_t0)
        .count();
  };

  PlaytestReport report{};
  report.script_name = script.name;
  report.title_path = target.is_buffer ? target.module_name : target.title_path.string();
  report.audio_backend_name =
      (emu_config.audio_backend == AudioBackendKind::kAuhal) ? "auhal" : "null";
  report.output_dir = run_config.output_dir.string();
  report.steps_total = script.steps.size();
  if (run_config.reference_spec.has_value()) {
    report.title_name = run_config.reference_spec->title_name;
    report.reference_spec_active = true;
  }

  const std::uint32_t max_ms = (run_config.max_ms > 0U)
                                   ? run_config.max_ms
                                   : ((script.default_max_ms > 0U) ? script.default_max_ms : 8000U);
  const std::uint32_t sample_ms = std::clamp(script.sample_interval_ms, 1U, 50U);
  const bool warmup_explicit = (run_config.cold_boot_warmup_ms > 0U) || (script.warmup_ms > 0U);
  const double configured_warmup_ms =
      (run_config.cold_boot_warmup_ms > 0U)
          ? static_cast<double>(run_config.cold_boot_warmup_ms)
          : ((script.warmup_ms > 0U) ? static_cast<double>(script.warmup_ms)
                                     : std::min(static_cast<double>(max_ms) * 0.20, 30000.0));
  // When a long bring-up budget (> 8 s) is explicitly requested on the built-in default_menu_probe
  // (or via extend_until_draw_or_deadline), keep executing until draws/swaps happen or `max_ms`
  // expires instead of stopping after ~1.8 s of short probe sleeps.
  const bool extended_bringup = run_config.extend_until_draw_or_deadline ||
                                (script.name == "default_menu_probe" &&
                                 script.source_path.empty() && run_config.max_ms > 8000U);

  VisualAnalyzerThresholds effective_thresholds = run_config.thresholds;
  if (run_config.reference_spec.has_value()) {
    const ReferenceSpec& spec = *run_config.reference_spec;
    effective_thresholds.max_tile_seam_score = spec.max_tile_seam_score;
    effective_thresholds.min_ref_structural_ssim = spec.min_structural_ssim;
    effective_thresholds.max_ref_color_hist_distance = spec.max_color_hist_distance;
    if (spec.native_fps > 0.0) {
      effective_thresholds.low_fps_threshold =
          spec.native_fps * std::clamp(1.0 - (spec.max_fps_drop_pct / 100.0), 0.1, 1.0);
    }
  }

  std::error_code ec;
  if (!run_config.output_dir.empty()) {
    fs::create_directories(run_config.output_dir / "frames", ec);
  }

  // Allocate SwapTelemetryTracker BEFORE Emulator and share ownership with the frame-present
  // callback so stack unwinding on any early return or exception can never cause a tracker UAF.
  auto tracker = std::make_shared<SwapTelemetryTracker>();
  tracker->session_start_ns = xello::base::QueryHostUptimeNs();
  tracker->configured_warmup_ms = configured_warmup_ms;
  tracker->warmup_explicit = warmup_explicit;

  if (run_config.require_live_metal4 && !emu_config.graphics_factory) {
    const auto caps = gpu::metal4::ProbeMetal4Capabilities();
    if (!caps.MeetsMinimumFloor()) {
      report.boot.ok = false;
      report.boot.stop_reason = "metal4_gpu_unavailable";
      report.issues.push_back(MakeIssue(
          IssueSeverity::kError, IssueCategory::kAssertionFailed, 0U, 0U,
          "Explicit Metal 4.1 backend requested, but live Apple9 + Metal 4.1 GPU device is "
          "unavailable (" +
              (caps.has_device
                   ? ("device '" + caps.device_name + "' lacks Apple9/Metal4 support")
                   : std::string("MTLCreateSystemDefaultDevice() returned nil / sandbox-blocked")) +
              ")",
          "xello-gpu-metal4 (device probe)"));
      report.error_count = 1U;
      report.ok = false;
      report.passed = false;
      report.elapsed_ms = elapsed_since_start_ms();
      report.summary = "FAIL: live Metal 4.1 GPU unavailable";
      if (run_config.write_report_json && !run_config.output_dir.empty()) {
        const fs::path json_path = run_config.output_dir / "playtest_report.json";
        if (PlaytestHarness::WriteReportJson(report, json_path)) {
          report.report_json_path = json_path.string();
        }
      }
      return report;
    }
  }

  EmulatorConfig effective_emu_config = emu_config;
  if (effective_emu_config.content_root.empty() && !run_config.output_dir.empty()) {
    effective_emu_config.content_root = run_config.output_dir / "content";
    fs::create_directories(effective_emu_config.content_root, ec);
  }

  Emulator emulator;
  if (!emulator.Initialize(effective_emu_config)) {
    report.boot.ok = false;
    report.boot.stop_reason = "emulator_init_failed";
    report.issues.push_back(
        MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, 0U, 0U,
                  "Failed to initialize Xello Emulator for playtest session", "xello-runtime"));
    report.error_count = 1U;
    report.ok = false;
    report.passed = false;
    report.elapsed_ms = elapsed_since_start_ms();
    report.summary = "FAIL: emulator initialization failed";
    if (run_config.write_report_json && !run_config.output_dir.empty()) {
      const fs::path json_path = run_config.output_dir / "playtest_report.json";
      if (PlaytestHarness::WriteReportJson(report, json_path)) {
        report.report_json_path = json_path.string();
      }
    }
    return report;
  }

  {
    const Emulator::ScopedSharedLifecycleLock init_gfx_lock(emulator);
    const auto init_gfx = emulator.graphics_system_shared();
    const auto* init_m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(init_gfx.get());
    if (run_config.require_live_metal4 && (init_m4 == nullptr || !init_m4->IsInitialized())) {
      report.boot.ok = false;
      report.boot.stop_reason = "metal4_gpu_unavailable";
    }
  }
  if (report.boot.stop_reason == "metal4_gpu_unavailable") {
    emulator.Shutdown();
    report.issues.push_back(MakeIssue(
        IssueSeverity::kError, IssueCategory::kAssertionFailed, 0U, 0U,
        "Explicit Metal 4.1 backend requested, but Metal4GraphicsSystem failed to initialize",
        "xello-gpu-metal4 (context initialization)"));
    report.error_count = 1U;
    report.ok = false;
    report.passed = false;
    report.elapsed_ms = elapsed_since_start_ms();
    report.summary = "FAIL: Metal4GraphicsSystem initialization failed";
    if (run_config.write_report_json && !run_config.output_dir.empty()) {
      const fs::path json_path = run_config.output_dir / "playtest_report.json";
      if (PlaytestHarness::WriteReportJson(report, json_path)) {
        report.report_json_path = json_path.string();
      }
    }
    return report;
  }

  class FramePresentCallbackGuard {
   public:
    FramePresentCallbackGuard(Emulator* emu, std::shared_ptr<SwapTelemetryTracker> tracker) noexcept
        : emu_(emu), tracker_(std::move(tracker)) {
      RebindIfNeeded();
    }
    ~FramePresentCallbackGuard() { Reset(); }
    FramePresentCallbackGuard(const FramePresentCallbackGuard&) = delete;
    FramePresentCallbackGuard& operator=(const FramePresentCallbackGuard&) = delete;
    FramePresentCallbackGuard(FramePresentCallbackGuard&&) = delete;
    FramePresentCallbackGuard& operator=(FramePresentCallbackGuard&&) = delete;

    void RebindIfNeeded() noexcept {
      if (emu_ == nullptr || tracker_ == nullptr) {
        return;
      }
      try {
        const Emulator::ScopedSharedLifecycleLock lock(*emu_);
        auto cur = emu_->graphics_system_shared();
        if (cur == bound_gfx_) {
          return;
        }
        if (auto* old_m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(bound_gfx_.get());
            old_m4 != nullptr) {
          old_m4->SetFramePresentCallback(nullptr);
        }
        bound_gfx_ = std::move(cur);
        if (auto* new_m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(bound_gfx_.get());
            new_m4 != nullptr) {
          auto tr = tracker_;
          new_m4->SetFramePresentCallback(
              [tr](std::uint32_t /*w*/, std::uint32_t /*h*/, std::uint64_t swap_count) {
                tr->RecordSwapEvent(swap_count, xello::base::QueryHostUptimeNs());
              });
        }
      } catch (...) {
        std::fputs(
            "PlaytestHarness::FramePresentCallbackGuard caught exception during RebindIfNeeded()\n",
            stderr);
      }
    }

    void Reset() noexcept {
      try {
        if (emu_ != nullptr) {
          const Emulator::ScopedSharedLifecycleLock lock(*emu_);
          if (auto* old_m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(bound_gfx_.get());
              old_m4 != nullptr) {
            old_m4->SetFramePresentCallback(nullptr);
          }
          if (const auto cur = emu_->graphics_system_shared();
              cur != nullptr && cur != bound_gfx_) {
            if (auto* cur_m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(cur.get());
                cur_m4 != nullptr) {
              cur_m4->SetFramePresentCallback(nullptr);
            }
          }
        }
      } catch (...) {
        std::fputs("PlaytestHarness::FramePresentCallbackGuard caught exception during Reset()\n",
                   stderr);
      }
      bound_gfx_.reset();
      emu_ = nullptr;
    }

   private:
    Emulator* emu_ = nullptr;
    std::shared_ptr<SwapTelemetryTracker> tracker_;
    std::shared_ptr<gpu::IGraphicsSystem> bound_gfx_;
  };

  FramePresentCallbackGuard frame_callback_guard(&emulator, tracker);
  // Capture baseline RSS immediately after Emulator initialization so rss_start_mib is always
  // populated even on rapid-exit or short-budget runs.
  tracker->SampleRss(/*force=*/true);

  // Launch the title on an RAII-guarded worker thread so the playtest harness can synchronously
  // inject virtual controller states, read back rendered frames, and assert live telemetry without
  // risking std::terminate() on exception or early return.
  class LaunchThreadGuard {
   public:
    LaunchThreadGuard(Emulator* emu, std::atomic<bool>* finished, std::thread&& worker) noexcept
        : emu_(emu), finished_(finished), thread_(std::move(worker)) {}
    ~LaunchThreadGuard() { StopAndJoin(); }
    LaunchThreadGuard(const LaunchThreadGuard&) = delete;
    LaunchThreadGuard& operator=(const LaunchThreadGuard&) = delete;
    LaunchThreadGuard(LaunchThreadGuard&&) = delete;
    LaunchThreadGuard& operator=(LaunchThreadGuard&&) = delete;

    void StopAndJoin() noexcept {
      try {
        while (finished_ != nullptr && !finished_->load(std::memory_order_acquire)) {
          if (emu_ != nullptr) {
            const Emulator::ScopedSharedLifecycleLock lock(*emu_);
            if (const auto ks = emu_->kernel_state_shared(); ks != nullptr) {
              ks->RequestTitleTermination(0U);
            }
          }
          if (finished_->load(std::memory_order_acquire)) {
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        if (thread_.joinable()) {
          thread_.join();
        }
      } catch (...) {
        std::fputs("PlaytestHarness::LaunchThreadGuard caught exception during StopAndJoin()\n",
                   stderr);
      }
    }

   private:
    Emulator* emu_ = nullptr;
    std::atomic<bool>* finished_ = nullptr;
    std::thread thread_;
  };

  std::atomic<bool> launch_finished{false};
  BootReport boot_report{};
  const std::uint32_t emulator_timeout_ms = max_ms + 1500U;
  LaunchThreadGuard launch_guard(&emulator, &launch_finished, std::thread([&]() {
    if (target.is_buffer) {
      boot_report =
          emulator.LaunchXexBuffer(target.module_name, target.xex_bytes, emulator_timeout_ms);
    } else {
      boot_report = emulator.LaunchTitle(target.title_path, emulator_timeout_ms);
    }
    launch_finished.store(true, std::memory_order_release);
  }));

  const auto session_deadline = session_t0 + std::chrono::milliseconds(max_ms);

  // Wait briefly until guest execution actually starts (or the title finishes/fails fast).
  {
    const auto boot_wait_deadline =
        std::min(session_deadline, session_t0 + std::chrono::milliseconds(2000));
    while (!launch_finished.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < boot_wait_deadline) {
      frame_callback_guard.RebindIfNeeded();
      tracker->SampleFromEmulator(emulator);
      {
        const Emulator::ScopedSharedLifecycleLock lock(emulator);
        if (const auto ks = emulator.kernel_state_shared();
            ks != nullptr && (ks->ActiveThreadCount() > 0U || ks->total_threads_created() > 0U)) {
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
  }

  std::array<hid::XInputGamepad, hid::max_input_users> virtual_states{};
  std::optional<RgbaImage> prev_captured_image;
  std::optional<FrameVisualMetrics> prev_captured_metrics;
  std::optional<std::size_t> pending_input_step_idx;
  std::optional<RgbaImage> pending_input_pre_frame;
  double pending_input_pre_luma = 0.0;
  std::optional<double> pending_input_pre_dps;
  std::string last_passed_ref_checkpoint_id;
  bool gputrace_scheduled = false;
  std::uint64_t next_capture_index = 1U;
  bool all_steps_passed = true;

  struct GpuProgressCounters {
    std::uint64_t swaps = 0U;
    std::uint64_t draws = 0U;
    std::uint64_t resolves = 0U;
  };
  const auto snapshot_gpu_counters = [&]() -> GpuProgressCounters {
    GpuProgressCounters c{};
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
      c.swaps = gfx->swap_count();
      if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
          m4 != nullptr) {
        const gpu::metal4::Metal4GraphicsStats st = m4->Stats();
        c.swaps = std::max(c.swaps, st.swaps_committed);
        c.draws = st.draws_executed;
        c.resolves = st.resolves_executed;
      }
    }
    return c;
  };

  const auto current_timeline_dps = [&]() -> std::optional<double> {
    const auto& tl = report.diagnostics.swap_timeline;
    for (std::size_t idx = tl.size(); idx >= 2U; --idx) {
      const auto& cur = tl[idx - 1U];
      const auto& prev = tl[idx - 2U];
      if (cur.swaps > prev.swaps && cur.draws >= prev.draws) {
        const std::uint64_t ds = cur.swaps - prev.swaps;
        const std::uint64_t dd = cur.draws - prev.draws;
        if (ds > 0U && dd > 0U) {
          return static_cast<double>(dd) / static_cast<double>(ds);
        }
      }
    }
    return std::nullopt;
  };

  const auto schedule_gputrace_if_requested = [&]() {
    if (!run_config.capture_gputrace_on_error || gputrace_scheduled ||
        run_config.output_dir.empty()) {
      return;
    }
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    const auto gfx = emulator.graphics_system_shared();
    auto* m4 = dynamic_cast<gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
    if (m4 == nullptr) {
      return;
    }
    const std::uint64_t target_frame = gfx->swap_count() + 1U;
    const fs::path trace_path = run_config.output_dir / "error_capture.gputrace";
    m4->ConfigureFrameCapture(target_frame, trace_path);
    report.gputrace_path = trace_path.string();
    gputrace_scheduled = true;
  };

  const auto observed_swap_count = [&]() -> std::uint64_t {
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    const auto gfx = emulator.graphics_system_shared();
    std::uint64_t swaps = (gfx != nullptr) ? gfx->swap_count() : 0U;
    if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
        m4 != nullptr) {
      swaps = std::max(swaps, m4->Stats().swaps_committed);
    }
    return swaps;
  };

  const auto has_render_activity = [&]() -> bool {
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    const auto gfx = emulator.graphics_system_shared();
    if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
        m4 != nullptr) {
      const auto st = m4->Stats();
      return st.draws_executed > 0U && std::max(m4->swap_count(), st.swaps_committed) > 0U;
    }
    return (gfx != nullptr) && (gfx->swap_count() > 0U);
  };

  const auto record_timeline_point = [&](std::size_t step_idx,
                                         std::string_view label) -> std::uint64_t {
    PlaytestSwapTimelinePoint pt{};
    pt.step_index = step_idx;
    pt.step_label = std::string(label);
    pt.elapsed_ms = elapsed_since_start_ms();
    {
      const Emulator::ScopedSharedLifecycleLock lock(emulator);
      if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
        pt.swaps = gfx->swap_count();
        if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get());
            m4 != nullptr) {
          const gpu::metal4::Metal4GraphicsStats st = m4->Stats();
          pt.swaps = std::max(pt.swaps, st.swaps_committed);
          pt.draws = st.draws_executed;
          pt.resolves = st.resolves_executed;
          pt.tier_a = st.tier_a_passes;
          pt.tier_b = st.tier_b_passes;
        }
      }
    }
    const std::uint64_t swaps_out = pt.swaps;
    report.diagnostics.swap_timeline.push_back(std::move(pt));
    return swaps_out;
  };

  const auto wait_loop = [&](std::uint32_t wait_ms, std::uint32_t wait_swaps,
                             std::uint64_t start_swaps, bool require_render_activity = false) {
    const auto step_t0 = std::chrono::steady_clock::now();
    const auto step_deadline =
        (wait_ms > 0U) ? std::min(session_deadline, step_t0 + std::chrono::milliseconds(wait_ms))
                       : session_deadline;
    while (!launch_finished.load(std::memory_order_acquire)) {
      frame_callback_guard.RebindIfNeeded();
      tracker->SampleFromEmulator(emulator);
      const std::uint64_t cur_swaps = observed_swap_count();
      const bool swaps_satisfied = (wait_swaps == 0U) || (cur_swaps >= start_swaps + wait_swaps);
      const bool render_satisfied = !require_render_activity || has_render_activity();
      const bool time_satisfied =
          (wait_ms == 0U) || (std::chrono::steady_clock::now() >= step_deadline);
      if (wait_swaps > 0U && wait_ms > 0U) {
        if ((swaps_satisfied && render_satisfied) ||
            std::chrono::steady_clock::now() >= step_deadline) {
          break;
        }
      } else if (wait_swaps > 0U) {
        if ((swaps_satisfied && render_satisfied) ||
            std::chrono::steady_clock::now() >= session_deadline) {
          break;
        }
      } else if (require_render_activity) {
        if (render_satisfied || time_satisfied) {
          break;
        }
      } else {
        if (time_satisfied) {
          break;
        }
      }
      if (std::chrono::steady_clock::now() >= session_deadline) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(sample_ms));
    }
  };

  const auto perform_capture =
      [&](std::size_t step_idx, std::string_view raw_label, const std::string& golden_file,
          bool check_frozen_anomaly, std::uint32_t settle_non_black_swaps = 0U,
          std::optional<double> settle_min_non_black_ratio = std::nullopt,
          std::uint64_t* out_settled_swaps = nullptr, bool* out_settle_cut_short_by_cap = nullptr,
          std::size_t* out_ref_ui_roi_failures = nullptr) -> PlaytestCapturedFrame {
    if (out_settled_swaps != nullptr) {
      *out_settled_swaps = 0U;
    }
    if (out_settle_cut_short_by_cap != nullptr) {
      *out_settle_cut_short_by_cap = false;
    }
    if (out_ref_ui_roi_failures != nullptr) {
      *out_ref_ui_roi_failures = 0U;
    }
    PlaytestCapturedFrame cf{};
    cf.capture_index = next_capture_index++;
    cf.step_index = step_idx;
    cf.label = raw_label.empty() ? ("step_" + std::to_string(step_idx)) : std::string(raw_label);
    cf.swap_count = observed_swap_count();
    cf.timestamp_ms = elapsed_since_start_ms();

    RgbaImage captured{};
    bool got_frame = CaptureFrameFromEmulator(emulator, &captured, &cf.source);
    cf.swap_count = std::max(cf.swap_count, observed_swap_count());
    bool settle_cut_short_by_cap = false;

    if (settle_non_black_swaps > 0U) {
      const double min_ratio =
          settle_min_non_black_ratio.value_or(run_config.thresholds.black_screen_non_black_ratio);
      std::uint64_t settled_swaps = 0U;
      std::uint64_t cur_swap = cf.swap_count;
      double cur_ratio = (got_frame && !captured.empty()) ? ComputeNonBlackRatio(captured) : 0.0;

      while (cur_ratio < min_ratio && settled_swaps < settle_non_black_swaps &&
             !launch_finished.load(std::memory_order_acquire) &&
             std::chrono::steady_clock::now() < session_deadline) {
        std::uint64_t next_swap = cur_swap;
        while (!launch_finished.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < session_deadline) {
          frame_callback_guard.RebindIfNeeded();
          tracker->SampleFromEmulator(emulator);
          next_swap = observed_swap_count();
          if (next_swap != cur_swap) {
            break;
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        if (next_swap == cur_swap) {
          break;
        }

        RgbaImage retry_img{};
        std::string retry_source;
        const bool retry_ok = CaptureFrameFromEmulator(emulator, &retry_img, &retry_source);
        next_swap = std::max(next_swap, observed_swap_count());
        const std::uint64_t advance = (next_swap > cur_swap) ? (next_swap - cur_swap) : 1U;
        settled_swaps = std::min<std::uint64_t>(static_cast<std::uint64_t>(settle_non_black_swaps),
                                                settled_swaps + advance);
        cur_swap = next_swap;
        cf.swap_count = cur_swap;
        cf.timestamp_ms = elapsed_since_start_ms();

        if (retry_ok && !retry_img.empty()) {
          captured = std::move(retry_img);
          cf.source = std::move(retry_source);
          got_frame = true;
          cur_ratio = ComputeNonBlackRatio(captured);
        }
      }
      if (cur_ratio < min_ratio && settled_swaps < settle_non_black_swaps &&
          !launch_finished.load(std::memory_order_acquire) &&
          std::chrono::steady_clock::now() >= session_deadline) {
        settle_cut_short_by_cap = true;
      }
      if (out_settled_swaps != nullptr) {
        *out_settled_swaps = settled_swaps;
      }
      if (out_settle_cut_short_by_cap != nullptr) {
        *out_settle_cut_short_by_cap = settle_cut_short_by_cap;
      }
    }

    if (!got_frame || captured.empty()) {
      report.frames.push_back(cf);
      return cf;
    }

    if (!run_config.output_dir.empty()) {
      char prefix[32];
      std::snprintf(prefix, sizeof(prefix), "frame_%06llu_",
                    static_cast<unsigned long long>(cf.capture_index));
      const std::string fname = std::string(prefix) + SanitizeFilenameToken(cf.label) + ".png";
      const fs::path png_path = run_config.output_dir / "frames" / fname;
      if (WritePngFile(png_path, captured)) {
        cf.screenshot_path = png_path.string();
      }
    }

    const RgbaImage* prev_img_ptr = prev_captured_image ? &(*prev_captured_image) : nullptr;
    const FrameVisualMetrics* prev_met_ptr =
        prev_captured_metrics ? &(*prev_captured_metrics) : nullptr;
    cf.metrics = FrameQualityAnalyzer::Analyze(captured, prev_img_ptr, prev_met_ptr);

    std::string effective_golden_file = golden_file;
    bool using_ref_spec_checkpoint = false;
    if (effective_golden_file.empty()) {
      std::uint32_t live_title_id =
          run_config.reference_spec.has_value() ? run_config.reference_spec->title_id : 0U;
      if (live_title_id == 0U) {
        live_title_id = emulator.CaptureTelemetry().title_id;
      }
      if (live_title_id == 0U) {
        const Emulator::ScopedSharedLifecycleLock lock(emulator);
        if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
          live_title_id = gfx->ActiveTitleId();
        }
      }
      const fs::path ref_png = PlaytestHarness::ResolveReferenceCheckpointPngPath(
          cf.label, live_title_id, run_config.reference_spec, run_config.golden_dir);
      if (!ref_png.empty()) {
        effective_golden_file = ref_png.string();
        using_ref_spec_checkpoint = true;
      }
    }

    if (!effective_golden_file.empty()) {
      const fs::path golden_path = (using_ref_spec_checkpoint || run_config.golden_dir.empty())
                                       ? fs::path(effective_golden_file)
                                       : (run_config.golden_dir / effective_golden_file);
      const PngDecodeResult golden_dec = ReadPngFile(golden_path);
      if (golden_dec.ok) {
        const GoldenCompareResult cmp = FrameQualityAnalyzer::CompareAgainstGolden(
            captured, golden_dec.image, effective_thresholds.golden_pixel_tolerance,
            /*allow_resize=*/using_ref_spec_checkpoint);
        if (cmp.ok) {
          cf.metrics.has_golden_comparison = true;
          cf.metrics.golden_file = effective_golden_file;
          cf.metrics.golden_ssim = cmp.ssim;
          cf.metrics.golden_psnr_db = cmp.psnr_db;
          cf.metrics.ref_color_hist_distance = cmp.color_hist_distance;
          cf.metrics.ref_structural_ssim = cmp.structural_ssim;
          cf.metrics.max_abs_channel_error = cmp.max_abs_channel_error;
          cf.metrics.mismatched_pixel_ratio = cmp.mismatched_pixel_ratio;
          if (!run_config.output_dir.empty() && !cmp.diff_heatmap.empty()) {
            char prefix[32];
            std::snprintf(prefix, sizeof(prefix), "frame_%06llu_",
                          static_cast<unsigned long long>(cf.capture_index));
            const fs::path diff_path =
                run_config.output_dir / "frames" /
                (std::string(prefix) + SanitizeFilenameToken(cf.label) + "_diff.png");
            if (WritePngFile(diff_path, cmp.diff_heatmap)) {
              cf.diff_path = diff_path.string();
            }
          }
        } else {
          report.issues.push_back(
              MakeIssue(IssueSeverity::kError, IssueCategory::kGoldenSsimRegression, step_idx,
                        cf.capture_index, "Golden comparison failed: " + cmp.error_message,
                        "xello-gpu-metal4 (render target dimensions)", cf.screenshot_path));
        }
      } else {
        report.issues.push_back(MakeIssue(
            IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
            "Unable to load golden reference PNG '" + golden_path.string() +
                "': " + golden_dec.error_message,
            "tests/playtest (golden assets)", cf.screenshot_path));
      }
    }

    if (run_config.emit_auto_issues && !settle_cut_short_by_cap) {
      VisualAnalyzerThresholds cap_thr = effective_thresholds;
      if (using_ref_spec_checkpoint) {
        // Real-console compressed capture keyframes use perceptual structural SSIM + color
        // histogram distance rather than pixel-exact raw SSIM.
        cap_thr.default_min_golden_ssim = 0.0;
      }
      if (!report.frames.empty() && cf.swap_count > report.frames.back().swap_count &&
          (cf.swap_count - report.frames.back().swap_count) > 8ULL) {
        // Checkpoints separated by >8 VdSwaps span distinct logo/menu scenes (e.g. dark boot logo
        // -> white Microsoft Studios splash); suppress consecutive-frame strobing false positives.
        cap_thr.flicker_min_luma_delta = 2.0;
      }
      auto anomalies = FrameQualityAnalyzer::DetectVisualAnomalies(
          cf.metrics, step_idx, cf.capture_index, cf.screenshot_path, cf.diff_path, cap_thr,
          check_frozen_anomaly);
      for (auto& issue : anomalies) {
        if (issue.severity == IssueSeverity::kError) {
          schedule_gputrace_if_requested();
        }
        report.issues.push_back(std::move(issue));
      }
      if (run_config.reference_spec.has_value() &&
          (cf.metrics.width != run_config.reference_spec->native_width ||
           cf.metrics.height != run_config.reference_spec->native_height)) {
        report.issues.push_back(MakeIssue(
            IssueSeverity::kInfo, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
            "Captured resolution " + std::to_string(cf.metrics.width) + "x" +
                std::to_string(cf.metrics.height) + " differs from reference native " +
                std::to_string(run_config.reference_spec->native_width) + "x" +
                std::to_string(run_config.reference_spec->native_height),
            "xello-gpu-metal4 (display mode / render target)", cf.screenshot_path, {},
            static_cast<double>(cf.metrics.width),
            static_cast<double>(run_config.reference_spec->native_width)));
      }
    }

    if (!settle_cut_short_by_cap && run_config.reference_spec.has_value()) {
      if (const ReferenceCheckpoint* ref_cp =
              FindMatchingReferenceCheckpoint(*run_config.reference_spec, cf.label);
          ref_cp != nullptr && !ref_cp->ui_rois.empty()) {
        auto ref_roi_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(
            captured, ref_cp->ui_rois, step_idx, cf.capture_index, cf.screenshot_path,
            cf.diff_path);
        if (!ref_roi_issues.empty()) {
          schedule_gputrace_if_requested();
          if (out_ref_ui_roi_failures != nullptr) {
            *out_ref_ui_roi_failures = ref_roi_issues.size();
          }
          for (auto& iss : ref_roi_issues) {
            report.issues.push_back(std::move(iss));
          }
        } else if (ref_cp->id != last_passed_ref_checkpoint_id) {
          last_passed_ref_checkpoint_id = ref_cp->id;
          if (pending_input_step_idx.has_value() && *pending_input_step_idx < report.steps.size()) {
            report.steps[*pending_input_step_idx].ref_roi_transition_observed = true;
          }
        }
      }
    }

    prev_captured_image = std::move(captured);
    prev_captured_metrics = cf.metrics;
    report.frames.push_back(cf);
    return cf;
  };

  // Execute declarative script steps sequentially.
  for (std::size_t step_idx = 0U; step_idx < script.steps.size(); ++step_idx) {
    if (std::chrono::steady_clock::now() >= session_deadline) {
      report.terminated_by_max_ms_cap = true;
      report.steps_skipped_by_cap = script.steps.size() - step_idx;
      break;
    }

    const PlaytestStep& step = script.steps[step_idx];
    PlaytestStepRecord rec{};
    rec.step_index = step_idx;
    rec.action = step.action;
    rec.label = step.label;
    rec.started_ms = elapsed_since_start_ms();
    const GpuProgressCounters start_counters = snapshot_gpu_counters();
    rec.swaps_at_start = start_counters.swaps;
    rec.draws_at_start = start_counters.draws;
    rec.resolves_at_start = start_counters.resolves;

    const bool is_input_step =
        (step.action == PlaytestAction::kPress || step.action == PlaytestAction::kHold ||
         step.action == PlaytestAction::kAnalog);
    std::optional<RgbaImage> step_pre_frame;
    double step_pre_luma = 0.0;
    std::optional<double> step_pre_dps;
    if (is_input_step) {
      step_pre_dps = current_timeline_dps();
      RgbaImage probe_img{};
      std::string probe_src;
      if (CaptureFrameFromEmulator(emulator, &probe_img, &probe_src) && !probe_img.empty()) {
        step_pre_luma = ComputeMeanLuma(probe_img);
        step_pre_frame = std::move(probe_img);
      } else if (prev_captured_image.has_value() && !prev_captured_image->empty()) {
        step_pre_luma = ComputeMeanLuma(*prev_captured_image);
        step_pre_frame = *prev_captured_image;
      }
    }

    const std::uint32_t user = std::min(step.user_index, hid::max_input_users - 1U);

    switch (step.action) {
      case PlaytestAction::kPress: {
        // Guarantee a clean rising edge (0 -> 1 in XInputGetState + VK_PAD_* KEYDOWN) even if
        // the button was already held by an earlier `hold` step (hold gap >= 20 ms > 1 60Hz frame).
        if ((virtual_states[user].buttons & step.button_mask) != 0U) {
          virtual_states[user].buttons =
              static_cast<std::uint16_t>(static_cast<std::uint32_t>(virtual_states[user].buttons) &
                                         ~static_cast<std::uint32_t>(step.button_mask));
          ApplyVirtualControllerState(emulator, user, virtual_states[user]);
          wait_loop(std::max<std::uint32_t>(sample_ms, 20U), 0U, observed_swap_count());
        }

        const std::uint64_t press_start_swaps = observed_swap_count();
        virtual_states[user].buttons =
            static_cast<std::uint16_t>(virtual_states[user].buttons | step.button_mask);
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);

        const std::uint32_t hold_ms =
            (step.duration_ms > 0U) ? step.duration_ms : ((step.duration_frames > 0U) ? 0U : 120U);
        wait_loop(hold_ms, step.duration_frames, press_start_swaps);

        // If the title is actively swapping but a slow frame / PSO compile hitch prevented any
        // VdSwap during `hold_ms`, extend the hold briefly until 1 swap commits so polling titles
        // (`XamInputGetState`) do not drop the button-press edge before release.
        if (step.duration_frames == 0U && press_start_swaps > 0U &&
            observed_swap_count() == press_start_swaps &&
            !launch_finished.load(std::memory_order_acquire) &&
            std::chrono::steady_clock::now() < session_deadline) {
          const std::uint32_t grace_ms =
              std::min<std::uint32_t>(std::max<std::uint32_t>(hold_ms * 2U, 300U), 600U);
          wait_loop(grace_ms, 1U, press_start_swaps);
        }

        virtual_states[user].buttons =
            static_cast<std::uint16_t>(static_cast<std::uint32_t>(virtual_states[user].buttons) &
                                       ~static_cast<std::uint32_t>(step.button_mask));
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);

        if (step.release_after_ms > 0U) {
          const std::uint64_t post_swaps = observed_swap_count();
          wait_loop(step.release_after_ms, 0U, post_swaps);
        }
        rec.detail = "pressed " + FormatXboxButtonMask(step.button_mask) + " on user " +
                     std::to_string(user);
        break;
      }

      case PlaytestAction::kHold: {
        virtual_states[user].buttons =
            static_cast<std::uint16_t>(virtual_states[user].buttons | step.button_mask);
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);
        if (step.duration_ms > 0U || step.duration_frames > 0U) {
          wait_loop(step.duration_ms, step.duration_frames, rec.swaps_at_start);
        }
        rec.detail = "holding " + FormatXboxButtonMask(step.button_mask) + " on user " +
                     std::to_string(user);
        break;
      }

      case PlaytestAction::kRelease: {
        if (step.button_mask == 0U) {
          virtual_states[user] = hid::XInputGamepad{};
          rec.detail = "released all inputs on user " + std::to_string(user);
        } else {
          virtual_states[user].buttons =
              static_cast<std::uint16_t>(static_cast<std::uint32_t>(virtual_states[user].buttons) &
                                         ~static_cast<std::uint32_t>(step.button_mask));
          rec.detail = "released " + FormatXboxButtonMask(step.button_mask) + " on user " +
                       std::to_string(user);
        }
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);
        if (step.duration_ms > 0U || step.duration_frames > 0U) {
          wait_loop(step.duration_ms, step.duration_frames, rec.swaps_at_start);
        }
        break;
      }

      case PlaytestAction::kAnalog: {
        const hid::XInputGamepad start_state = virtual_states[user];
        hid::XInputGamepad target_state = start_state;
        if (step.lx.has_value()) {
          target_state.thumb_lx = NormalizedStickToInt16(*step.lx);
        }
        if (step.ly.has_value()) {
          target_state.thumb_ly = NormalizedStickToInt16(*step.ly);
        }
        if (step.rx.has_value()) {
          target_state.thumb_rx = NormalizedStickToInt16(*step.rx);
        }
        if (step.ry.has_value()) {
          target_state.thumb_ry = NormalizedStickToInt16(*step.ry);
        }
        if (step.lt.has_value()) {
          target_state.left_trigger = NormalizedTriggerToUint8(*step.lt);
        }
        if (step.rt.has_value()) {
          target_state.right_trigger = NormalizedTriggerToUint8(*step.rt);
        }

        if (step.ramp_ms > 0U) {
          const auto ramp_t0 = std::chrono::steady_clock::now();
          const auto ramp_end =
              std::min(session_deadline, ramp_t0 + std::chrono::milliseconds(step.ramp_ms));
          while (!launch_finished.load(std::memory_order_acquire)) {
            const auto now = std::chrono::steady_clock::now();
            const double elapsed = std::chrono::duration<double, std::milli>(now - ramp_t0).count();
            const double t = std::clamp(elapsed / static_cast<double>(step.ramp_ms), 0.0, 1.0);
            const auto lerp_i16 = [t](std::int16_t a, std::int16_t b) -> std::int16_t {
              return static_cast<std::int16_t>(
                  std::lround(static_cast<double>(a) + t * (static_cast<double>(b) - a)));
            };
            const auto lerp_u8 = [t](std::uint8_t a, std::uint8_t b) -> std::uint8_t {
              return static_cast<std::uint8_t>(
                  std::lround(static_cast<double>(a) + t * (static_cast<double>(b) - a)));
            };
            virtual_states[user].thumb_lx = lerp_i16(start_state.thumb_lx, target_state.thumb_lx);
            virtual_states[user].thumb_ly = lerp_i16(start_state.thumb_ly, target_state.thumb_ly);
            virtual_states[user].thumb_rx = lerp_i16(start_state.thumb_rx, target_state.thumb_rx);
            virtual_states[user].thumb_ry = lerp_i16(start_state.thumb_ry, target_state.thumb_ry);
            virtual_states[user].left_trigger =
                lerp_u8(start_state.left_trigger, target_state.left_trigger);
            virtual_states[user].right_trigger =
                lerp_u8(start_state.right_trigger, target_state.right_trigger);
            ApplyVirtualControllerState(emulator, user, virtual_states[user]);
            tracker->SampleFromEmulator(emulator);
            if (now >= ramp_end) {
              break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(sample_ms));
          }
        }

        virtual_states[user] = target_state;
        ApplyVirtualControllerState(emulator, user, virtual_states[user]);

        const std::uint32_t hold_ms =
            (step.duration_ms > 0U) ? step.duration_ms
                                    : ((step.release_after_ms > 0U) ? step.release_after_ms : 0U);
        if (hold_ms > 0U || step.duration_frames > 0U) {
          wait_loop(hold_ms, step.duration_frames, rec.swaps_at_start);
        }

        if (!step.hold_analog && (hold_ms > 0U || step.duration_frames > 0U)) {
          if (step.lx.has_value()) {
            virtual_states[user].thumb_lx = 0;
          }
          if (step.ly.has_value()) {
            virtual_states[user].thumb_ly = 0;
          }
          if (step.rx.has_value()) {
            virtual_states[user].thumb_rx = 0;
          }
          if (step.ry.has_value()) {
            virtual_states[user].thumb_ry = 0;
          }
          if (step.lt.has_value()) {
            virtual_states[user].left_trigger = 0U;
          }
          if (step.rt.has_value()) {
            virtual_states[user].right_trigger = 0U;
          }
          ApplyVirtualControllerState(emulator, user, virtual_states[user]);
        }
        rec.detail = "analog axes updated on user " + std::to_string(user);
        break;
      }

      case PlaytestAction::kWait: {
        std::uint32_t wait_ms =
            (step.duration_ms > 0U || step.wait_swaps > 0U) ? step.duration_ms : 100U;
        const bool expand_boot_wait =
            extended_bringup && step.label == "boot_settle" && step.wait_swaps > 0U;
        if (expand_boot_wait) {
          const std::uint32_t reserve_ms = (max_ms > 2000U) ? 1500U : 0U;
          wait_ms = std::max(wait_ms, max_ms - reserve_ms);
        }
        wait_loop(wait_ms, step.wait_swaps, rec.swaps_at_start, expand_boot_wait);
        rec.detail = "waited " + std::to_string(wait_ms) + " ms / " +
                     std::to_string(step.wait_swaps) + " swaps";
        break;
      }

      case PlaytestAction::kWaitVisualChange: {
        RgbaImage base_img{};
        std::string last_source;
        FrameFingerprint baseline_fp{};
        if (CaptureFrameFromEmulator(emulator, &base_img, &last_source) && !base_img.empty()) {
          baseline_fp = ComputeFrameFingerprint(base_img);
        }

        const std::uint32_t max_swaps =
            (step.max_wait_swaps > 0U) ? step.max_wait_swaps : step.wait_swaps;
        const std::uint32_t max_ms_step =
            (step.duration_ms > 0U) ? step.duration_ms : ((max_swaps == 0U) ? 10000U : 0U);
        const auto step_t0 = std::chrono::steady_clock::now();
        const auto step_deadline =
            (max_ms_step > 0U)
                ? std::min(session_deadline, step_t0 + std::chrono::milliseconds(max_ms_step))
                : session_deadline;
        const bool use_default_luma =
            !step.min_luma_delta.has_value() && !step.min_hash_hamming.has_value();
        constexpr double k_default_min_luma_delta = 0.02;

        std::uint64_t last_swap = observed_swap_count();
        std::uint64_t swaps_waited = 0U;
        std::uint64_t swaps_since_poll = 0U;
        bool change_detected = false;
        double last_luma_delta = 0.0;
        double max_luma_delta = 0.0;
        double last_mean_luma_delta = 0.0;
        double last_non_black = baseline_fp.valid ? baseline_fp.non_black_ratio : 0.0;
        std::uint32_t last_hamming = 0U;
        std::uint32_t max_hamming = 0U;

        while (!launch_finished.load(std::memory_order_acquire) &&
               std::chrono::steady_clock::now() < step_deadline &&
               std::chrono::steady_clock::now() < session_deadline) {
          frame_callback_guard.RebindIfNeeded();
          tracker->SampleFromEmulator(emulator);

          const std::uint64_t cur_swap = observed_swap_count();
          if (cur_swap != last_swap) {
            const std::uint64_t advance = (cur_swap > last_swap) ? (cur_swap - last_swap) : 1U;
            swaps_waited += advance;
            swaps_since_poll += advance;
            last_swap = cur_swap;

            const std::uint32_t poll_stride =
                (step.poll_interval_swaps > 0U)
                    ? step.poll_interval_swaps
                    : ((max_swaps > 0U && max_swaps <= 30U)
                           ? 1U
                           : ((last_source == "metal4_readback") ? 4U : 1U));
            const bool hit_swap_cap = (max_swaps > 0U) && (swaps_waited >= max_swaps);

            if (swaps_since_poll >= poll_stride || hit_swap_cap) {
              swaps_since_poll = 0U;
              RgbaImage cur_img{};
              std::string cur_src;
              if (CaptureFrameFromEmulator(emulator, &cur_img, &cur_src) && !cur_img.empty()) {
                last_source = std::move(cur_src);
                const FrameFingerprint cur_fp = ComputeFrameFingerprint(cur_img);
                if (cur_fp.valid) {
                  last_luma_delta = ComputeFingerprintLumaDelta(baseline_fp, cur_fp);
                  max_luma_delta = std::max(max_luma_delta, last_luma_delta);
                  last_mean_luma_delta = std::fabs(cur_fp.mean_luma - baseline_fp.mean_luma);
                  last_hamming = ComputeFingerprintHammingDistance(baseline_fp, cur_fp);
                  max_hamming = std::max(max_hamming, last_hamming);
                  last_non_black = cur_fp.non_black_ratio;

                  const bool luma_ok =
                      step.min_luma_delta.has_value()
                          ? (last_luma_delta >= *step.min_luma_delta)
                          : (use_default_luma && last_luma_delta >= k_default_min_luma_delta);
                  const bool hash_ok =
                      step.min_hash_hamming.has_value() && (last_hamming >= *step.min_hash_hamming);
                  const bool delta_ok = luma_ok || hash_ok;

                  bool non_black_ok = true;
                  if (step.min_non_black_ratio.has_value()) {
                    if (delta_ok && (last_non_black + 0.02 >= *step.min_non_black_ratio)) {
                      last_non_black = ComputeNonBlackRatio(cur_img);
                    }
                    non_black_ok = (last_non_black >= *step.min_non_black_ratio);
                  }

                  if (delta_ok && non_black_ok) {
                    change_detected = true;
                    break;
                  }
                }
              }
            }
            if (hit_swap_cap) {
              break;
            }
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(sample_ms));
        }

        const bool cut_short_by_cap = !change_detected &&
                                      !launch_finished.load(std::memory_order_acquire) &&
                                      std::chrono::steady_clock::now() >= session_deadline;
        if (cut_short_by_cap) {
          report.terminated_by_max_ms_cap = true;
        }

        rec.has_visual_delta_probe = true;
        rec.pre_post_frame_mad = change_detected ? last_luma_delta : max_luma_delta;
        rec.pre_post_luma_delta = last_mean_luma_delta;

        std::ostringstream det;
        det << std::fixed << std::setprecision(4);
        if (change_detected) {
          det << "visual change detected after " << swaps_waited
              << " swaps (luma_delta=" << last_luma_delta << ", hamming=" << last_hamming
              << ", non_black=" << last_non_black << ")";
        } else {
          det << "visual change timed out after " << swaps_waited
              << " swaps (max_luma_delta=" << max_luma_delta << ", max_hamming=" << max_hamming
              << ", non_black=" << last_non_black
              << (cut_short_by_cap ? ", truncated_by_max_ms_cap" : "") << ")";
          if (step.fail_on_timeout && !cut_short_by_cap) {
            rec.passed = false;
            schedule_gputrace_if_requested();
            const double reported_thr =
                step.min_luma_delta.value_or(use_default_luma ? k_default_min_luma_delta : 0.0);
            report.issues.push_back(
                MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx,
                          report.frames.empty() ? 0U : report.frames.back().capture_index,
                          "wait_visual_change timed out without observing required visual delta: " +
                              det.str(),
                          "xello-hid / xello-gpu-metal4 (scene transition or input response)", {},
                          {}, max_luma_delta, reported_thr));
          }
        }
        rec.detail = det.str();
        break;
      }

      case PlaytestAction::kCapture: {
        std::uint64_t settled_swaps = 0U;
        bool settle_cut_short = false;
        std::size_t ref_ui_roi_failures = 0U;
        const PlaytestCapturedFrame cf =
            perform_capture(step_idx, step.label, step.golden_file, /*check_frozen_anomaly=*/true,
                            step.settle_non_black_swaps, step.settle_min_non_black_ratio,
                            &settled_swaps, &settle_cut_short, &ref_ui_roi_failures);
        rec.detail = "captured via " + cf.source +
                     (cf.screenshot_path.empty() ? "" : (" -> " + cf.screenshot_path));
        if (step.settle_non_black_swaps > 0U) {
          rec.detail += " (settled_swaps=" + std::to_string(settled_swaps) +
                        (settle_cut_short ? ", truncated_by_max_ms_cap" : "") + ")";
        }
        if (settle_cut_short) {
          report.terminated_by_max_ms_cap = true;
        }
        if (ref_ui_roi_failures > 0U) {
          rec.passed = false;
          rec.detail += " [ref_ui_roi failed: " + std::to_string(ref_ui_roi_failures) + "]";
        }
        if (step.forbid_geometry_explosion.value_or(false)) {
          const double max_geo = step.max_geometry_explosion_span_ratio.value_or(
              effective_thresholds.max_geometry_explosion_span_ratio);
          if (cf.source == "unavailable") {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(MakeIssue(
                IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
                "capture forbid_geometry_explosion failed: no rendered frame available",
                "xello-gpu-metal4 (VdSwap / readback)"));
          } else if (cf.metrics.geometry_explosion_flat_span_ratio > max_geo) {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(PlaytestIssue{
                .severity = IssueSeverity::kError,
                .category = IssueCategory::kGeometryExplosionSuspect,
                .step_index = step_idx,
                .frame_index = cf.capture_index,
                .screenshot_path = cf.screenshot_path,
                .diff_path = cf.diff_path,
                .metric_value = cf.metrics.geometry_explosion_flat_span_ratio,
                .threshold = max_geo,
                .diagnosis = "capture forbid_geometry_explosion failed: central viewport "
                             "flat/Gouraud wedge span ratio exceeded threshold",
                .suggested_subsystem = "cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)",
            });
          }
        }
        if (step.forbid_flat_occlusion_band.value_or(false) ||
            step.max_flat_occlusion_band_ratio.has_value()) {
          const double max_band = step.max_flat_occlusion_band_ratio.value_or(
              effective_thresholds.max_flat_occlusion_band_ratio);
          if (cf.source == "unavailable") {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(MakeIssue(
                IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
                "capture flat_occlusion_band check failed: no rendered frame available",
                "xello-gpu-metal4 (VdSwap / readback)"));
          } else if (cf.metrics.flat_occlusion_band_ratio > max_band) {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(PlaytestIssue{
                .severity = IssueSeverity::kError,
                .category = IssueCategory::kFlatOcclusionBand,
                .step_index = step_idx,
                .frame_index = cf.capture_index,
                .screenshot_path = cf.screenshot_path,
                .diff_path = cf.diff_path,
                .metric_value = cf.metrics.flat_occlusion_band_ratio,
                .threshold = max_band,
                .diagnosis = "capture flat_occlusion_band check failed: abrupt hard-cut " +
                             cf.metrics.flat_occlusion_band_orientation +
                             " flat occlusion band ratio exceeded threshold",
                .suggested_subsystem =
                    "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / "
                    "overlay draw)",
            });
          }
        }
        if (!step.rois.empty()) {
          if (!prev_captured_image.has_value() || prev_captured_image->empty() ||
              cf.source == "unavailable") {
            rec.passed = false;
            schedule_gputrace_if_requested();
            report.issues.push_back(MakeIssue(
                IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, cf.capture_index,
                "capture roi assertions failed: no rendered frame available",
                "xello-gpu-metal4 (VdSwap / readback)"));
          } else {
            auto roi_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(
                *prev_captured_image, step.rois, step_idx, cf.capture_index, cf.screenshot_path,
                cf.diff_path);
            if (!roi_issues.empty()) {
              rec.passed = false;
              schedule_gputrace_if_requested();
              rec.detail += " [roi failed: " + std::to_string(roi_issues.size()) + "]";
              for (auto& iss : roi_issues) {
                report.issues.push_back(std::move(iss));
              }
            }
          }
        }
        break;
      }

      case PlaytestAction::kAssertVisual: {
        const bool need_fresh_capture =
            report.frames.empty() || (!step.golden_file.empty() &&
                                      report.frames.back().metrics.golden_file != step.golden_file);
        if (need_fresh_capture) {
          (void)perform_capture(step_idx, step.label.empty() ? "assert_visual" : step.label,
                                step.golden_file, /*check_frozen_anomaly=*/false);
        }

        if (report.frames.empty() || report.frames.back().source == "unavailable") {
          rec.passed = false;
          rec.detail = "no rendered frame available for visual assertion";
          report.issues.push_back(
              MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx, 0U,
                        "assert_visual failed: no rendered frame available from Metal 4.1 or "
                        "guest frontbuffer",
                        "xello-gpu-metal4 (VdSwap / readback)"));
          break;
        }

        const PlaytestCapturedFrame& cf = report.frames.back();
        const FrameVisualMetrics& m = cf.metrics;
        const auto fail_assert = [&](IssueCategory cat, double val, double thr, std::string msg,
                                     std::string subsys) {
          rec.passed = false;
          schedule_gputrace_if_requested();
          report.issues.push_back(PlaytestIssue{
              .severity = IssueSeverity::kError,
              .category = cat,
              .step_index = step_idx,
              .frame_index = cf.capture_index,
              .screenshot_path = cf.screenshot_path,
              .diff_path = cf.diff_path,
              .metric_value = val,
              .threshold = thr,
              .diagnosis = std::move(msg),
              .suggested_subsystem = std::move(subsys),
          });
        };

        if (step.expect_not_black.has_value() && *step.expect_not_black &&
            m.non_black_ratio < run_config.thresholds.black_screen_non_black_ratio) {
          fail_assert(IssueCategory::kAssertionFailed, m.non_black_ratio,
                      run_config.thresholds.black_screen_non_black_ratio,
                      "assert_visual expect_not_black failed: frame is effectively black",
                      "xello-gpu-metal4 (eDRAM resolve / VdSwap)");
        }
        if (step.min_non_black_ratio.has_value() && m.non_black_ratio < *step.min_non_black_ratio) {
          fail_assert(IssueCategory::kAssertionFailed, m.non_black_ratio, *step.min_non_black_ratio,
                      "assert_visual min_non_black_ratio failed",
                      "xello-gpu-metal4 (render pass / resolve)");
        }
        if (step.expect_changed_from_prev.has_value() && *step.expect_changed_from_prev) {
          if (!m.has_prev_comparison ||
              m.frame_diff_mad <= run_config.thresholds.frozen_frame_max_mad) {
            fail_assert(IssueCategory::kAssertionFailed, m.frame_diff_mad,
                        run_config.thresholds.frozen_frame_max_mad,
                        "assert_visual expect_changed_from_prev failed: frame did not change "
                        "after input/wait",
                        "xello-hid / xello-kernel (input handling or guest freeze)");
          }
        }
        if (step.max_tile_seam_score.has_value() && m.tile_seam_score > *step.max_tile_seam_score) {
          fail_assert(IssueCategory::kAssertionFailed, m.tile_seam_score, *step.max_tile_seam_score,
                      "assert_visual max_tile_seam_score failed: tile boundary seam detected",
                      "xello-gpu-metal4 (TextureCache untiling / eDRAM pitch)");
        }
        if (step.max_magenta_ratio.has_value() &&
            m.magenta_missing_shader_ratio > *step.max_magenta_ratio) {
          fail_assert(IssueCategory::kAssertionFailed, m.magenta_missing_shader_ratio,
                      *step.max_magenta_ratio,
                      "assert_visual max_magenta_ratio failed: missing-shader magenta pixels "
                      "exceeded limit",
                      "xello-gpu-ucode (MSL4 shader translation)");
        }
        if (step.min_golden_ssim.has_value()) {
          if (!m.has_golden_comparison) {
            fail_assert(IssueCategory::kAssertionFailed, 0.0, *step.min_golden_ssim,
                        "assert_visual min_golden_ssim failed: no golden comparison performed",
                        "tests/playtest (golden_file configuration)");
          } else if (m.golden_ssim < *step.min_golden_ssim) {
            fail_assert(IssueCategory::kGoldenSsimRegression, m.golden_ssim, *step.min_golden_ssim,
                        "assert_visual min_golden_ssim failed: SSIM below golden threshold",
                        "xello-gpu-metal4 (visual regression)");
          }
        }
        if (step.forbid_geometry_explosion.value_or(false)) {
          const double max_geo = step.max_geometry_explosion_span_ratio.value_or(
              effective_thresholds.max_geometry_explosion_span_ratio);
          if (m.geometry_explosion_flat_span_ratio > max_geo) {
            fail_assert(IssueCategory::kGeometryExplosionSuspect,
                        m.geometry_explosion_flat_span_ratio, max_geo,
                        "assert_visual forbid_geometry_explosion failed: central viewport "
                        "flat/Gouraud wedge span ratio exceeded threshold",
                        "cpu-a64 (vupkd3d128) / gpu-ucode (vfetch)");
          }
        }
        if (step.forbid_flat_occlusion_band.value_or(false) ||
            step.max_flat_occlusion_band_ratio.has_value()) {
          const double max_band = step.max_flat_occlusion_band_ratio.value_or(
              effective_thresholds.max_flat_occlusion_band_ratio);
          if (m.flat_occlusion_band_ratio > max_band) {
            fail_assert(
                IssueCategory::kFlatOcclusionBand, m.flat_occlusion_band_ratio, max_band,
                "assert_visual flat_occlusion_band check failed: abrupt hard-cut " +
                    m.flat_occlusion_band_orientation +
                    " flat occlusion band ratio exceeded threshold",
                "xello-gpu-metal4 / xello-gpu-ucode (scissor / eDRAM resolve height / overlay "
                "draw)");
          }
        }
        if (!step.rois.empty()) {
          if (!prev_captured_image.has_value() || prev_captured_image->empty()) {
            fail_assert(IssueCategory::kAssertionFailed, 0.0, 1.0,
                        "assert_visual roi assertions failed: no captured RGBA image available",
                        "xello-gpu-metal4 (VdSwap / readback)");
          } else {
            auto roi_issues = FrameQualityAnalyzer::EvaluateRoiAssertions(
                *prev_captured_image, step.rois, step_idx, cf.capture_index, cf.screenshot_path,
                cf.diff_path);
            if (!roi_issues.empty()) {
              rec.passed = false;
              schedule_gputrace_if_requested();
              for (auto& iss : roi_issues) {
                report.issues.push_back(std::move(iss));
              }
            }
          }
        }
        rec.detail = rec.passed ? "visual assertions passed" : "visual assertion(s) failed";
        break;
      }

      case PlaytestAction::kAssertPerf: {
        tracker->SampleFromEmulator(emulator);
        const PlaytestPerfSummary perf_now = tracker->SnapshotPerf(elapsed_since_start_ms());
        const TelemetrySnapshot tele_now = emulator.CaptureTelemetry();

        const auto fail_perf = [&](double val, double thr, std::string msg, std::string subsys) {
          rec.passed = false;
          report.issues.push_back(
              MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx,
                        report.frames.empty() ? 0U : report.frames.back().capture_index,
                        std::move(msg), std::move(subsys), {}, {}, val, thr));
        };

        if (step.min_fps.has_value() && perf_now.sample_count > 0U &&
            perf_now.avg_fps < *step.min_fps) {
          fail_perf(perf_now.avg_fps, *step.min_fps, "assert_perf min_fps failed",
                    "xello-cpu-a64 / xello-gpu-metal4 (frame pacing)");
        }
        if (step.max_p99_frame_ms.has_value() && perf_now.sample_count > 0U &&
            perf_now.p99_ms > *step.max_p99_frame_ms) {
          fail_perf(perf_now.p99_ms, *step.max_p99_frame_ms, "assert_perf max_p99_frame_ms failed",
                    "xello-gpu-metal4 (pipeline compilation / frame stutters)");
        }
        if (step.max_hitches_100ms.has_value() &&
            perf_now.steady_state_hitches_gt_100ms > *step.max_hitches_100ms) {
          fail_perf(static_cast<double>(perf_now.steady_state_hitches_gt_100ms),
                    static_cast<double>(*step.max_hitches_100ms),
                    "assert_perf max_hitches_100ms failed (steady_state=" +
                        std::to_string(perf_now.steady_state_hitches_gt_100ms) +
                        ", cold_boot=" + std::to_string(perf_now.cold_boot_hitches_gt_100ms) + ")",
                    "xello-cpu-a64 / xello-gpu-metal4 (steady-state hitch elimination)");
        }
        if (step.max_total_hitches_100ms.has_value() &&
            perf_now.hitches_gt_100ms > *step.max_total_hitches_100ms) {
          fail_perf(static_cast<double>(perf_now.hitches_gt_100ms),
                    static_cast<double>(*step.max_total_hitches_100ms),
                    "assert_perf max_total_hitches_100ms failed (total=" +
                        std::to_string(perf_now.hitches_gt_100ms) + ")",
                    "xello-cpu-a64 / xello-gpu-metal4 (hitch elimination)");
        }
        if (step.max_audio_underruns.has_value() &&
            tele_now.audio_underruns > *step.max_audio_underruns) {
          fail_perf(static_cast<double>(tele_now.audio_underruns),
                    static_cast<double>(*step.max_audio_underruns),
                    "assert_perf max_audio_underruns failed",
                    "xello-apu (AUHAL / XMA2 ring buffer)");
        }
        if (step.max_rss_mib.has_value() && perf_now.peak_rss_mib > *step.max_rss_mib) {
          fail_perf(perf_now.peak_rss_mib, *step.max_rss_mib, "assert_perf max_rss_mib failed",
                    "xello-memory / xello-gpu-metal4 (memory residency)");
        }
        if (step.max_rss_slope_mib_per_min.has_value() && perf_now.rss_steady_sample_count >= 2U &&
            perf_now.rss_slope_mib_per_min > *step.max_rss_slope_mib_per_min) {
          fail_perf(perf_now.rss_slope_mib_per_min, *step.max_rss_slope_mib_per_min,
                    "assert_perf max_rss_slope_mib_per_min failed (sustained post-warmup RSS "
                    "growth)",
                    "xello-memory / xello-gpu-metal4 (UMA residency leak)");
        }
        rec.detail =
            rec.passed ? "performance assertions passed" : "performance assertion(s) failed";
        break;
      }

      case PlaytestAction::kSwapDisc: {
        const fs::path ref_title_path =
            target.is_buffer ? fs::path(target.module_name) : target.title_path;
        const fs::path resolved_disc_path = PlaytestHarness::ResolveDiscSwapPath(
            step.disc_path, ref_title_path, run_config.disc2_path);
        const auto fail_swap = [&](std::string msg) {
          rec.passed = false;
          rec.detail = msg;
          schedule_gputrace_if_requested();
          report.issues.push_back(
              MakeIssue(IssueSeverity::kError, IssueCategory::kAssertionFailed, step_idx,
                        report.frames.empty() ? 0U : report.frames.back().capture_index,
                        std::move(msg), "xello-vfs (swap_disc)"));
        };

        if (resolved_disc_path.empty()) {
          fail_swap("swap_disc failed: target disc_path is empty" +
                    (EqualsIgnoreCaseAscii(TrimAscii(step.disc_path), "{DISC2}")
                         ? std::string(" ({DISC2} placeholder requires --playtest-disc2)")
                         : std::string()));
          break;
        }

        vfs::PackageFormat detected_fmt = vfs::PackageFormat::kUnknown;
        std::string dev_err;
        std::unique_ptr<vfs::VfsDevice> new_dev =
            CreateReadOnlyDiscDevice(resolved_disc_path, &detected_fmt, &dev_err);
        if (!new_dev) {
          fail_swap("swap_disc failed: " + dev_err);
          break;
        }

        vfs::VfsStatus swap_status = vfs::VfsStatus::kNotFound;
        std::uint64_t new_gen = 0U;
        {
          const Emulator::ScopedSharedLifecycleLock lock(emulator);
          if (vfs::VirtualFileSystem* vfs_ptr = emulator.vfs(); vfs_ptr != nullptr) {
            swap_status = vfs_ptr->SwapDisc(std::move(new_dev));
            new_gen = vfs_ptr->disc_swap_generation();
          }
        }

        if (swap_status != vfs::VfsStatus::kSuccess) {
          fail_swap("swap_disc failed: VirtualFileSystem::SwapDisc returned " +
                    std::string(vfs::ToString(swap_status)) + " for '" +
                    resolved_disc_path.string() + "'");
          break;
        }

        if (step.duration_ms > 0U || step.wait_swaps > 0U || step.duration_frames > 0U) {
          const std::uint32_t target_swaps =
              (step.wait_swaps > 0U) ? step.wait_swaps : step.duration_frames;
          wait_loop(step.duration_ms, target_swaps, rec.swaps_at_start);
        }

        const std::string display_name = resolved_disc_path.filename().empty()
                                             ? resolved_disc_path.parent_path().filename().string()
                                             : resolved_disc_path.filename().string();
        rec.detail = "swapped disc to '" + display_name + "' [" +
                     std::string(vfs::ToString(detected_fmt)) +
                     "] (disc_swap_gen=" + std::to_string(new_gen) + ")";
        break;
      }
    }

    const std::string tl_label = rec.label.empty() ? std::string(ToString(rec.action)) : rec.label;
    rec.swaps_at_end = record_timeline_point(step_idx, tl_label);
    const GpuProgressCounters end_counters = snapshot_gpu_counters();
    rec.draws_at_end = end_counters.draws;
    rec.resolves_at_end = end_counters.resolves;
    rec.duration_ms = elapsed_since_start_ms() - rec.started_ms;

    if (is_input_step) {
      const auto post_dps = current_timeline_dps();
      if (step_pre_dps.has_value() && post_dps.has_value()) {
        rec.has_visual_delta_probe = true;
        rec.pre_post_draw_rate_delta =
            std::fabs(*post_dps - *step_pre_dps) / std::max(1.0, *step_pre_dps);
      }
      if (step_pre_frame.has_value() && !step_pre_frame->empty()) {
        RgbaImage post_img{};
        std::string post_src;
        if (CaptureFrameFromEmulator(emulator, &post_img, &post_src) && !post_img.empty()) {
          if (post_img.width != step_pre_frame->width ||
              post_img.height != step_pre_frame->height) {
            post_img = ResizeRgbaBilinear(post_img, step_pre_frame->width, step_pre_frame->height);
          }
          rec.has_visual_delta_probe = true;
          rec.pre_post_frame_mad = ComputeFrameDiffMad(*step_pre_frame, post_img);
          rec.pre_post_luma_delta = std::fabs(ComputeMeanLuma(post_img) - step_pre_luma);
        }
      }
    } else if ((step.action == PlaytestAction::kWait ||
                step.action == PlaytestAction::kWaitVisualChange) &&
               pending_input_step_idx.has_value() &&
               *pending_input_step_idx < report.steps.size()) {
      PlaytestStepRecord& prev_input = report.steps[*pending_input_step_idx];
      if (const auto post_dps = current_timeline_dps();
          pending_input_pre_dps.has_value() && post_dps.has_value()) {
        prev_input.has_visual_delta_probe = true;
        prev_input.pre_post_draw_rate_delta = std::max(
            prev_input.pre_post_draw_rate_delta,
            std::fabs(*post_dps - *pending_input_pre_dps) / std::max(1.0, *pending_input_pre_dps));
      }
      if (pending_input_pre_frame.has_value() && !pending_input_pre_frame->empty()) {
        RgbaImage post_img{};
        std::string post_src;
        if (CaptureFrameFromEmulator(emulator, &post_img, &post_src) && !post_img.empty()) {
          if (post_img.width != pending_input_pre_frame->width ||
              post_img.height != pending_input_pre_frame->height) {
            post_img = ResizeRgbaBilinear(post_img, pending_input_pre_frame->width,
                                          pending_input_pre_frame->height);
          }
          prev_input.has_visual_delta_probe = true;
          prev_input.pre_post_frame_mad =
              std::max(prev_input.pre_post_frame_mad,
                       ComputeFrameDiffMad(*pending_input_pre_frame, post_img));
          prev_input.pre_post_luma_delta =
              std::max(prev_input.pre_post_luma_delta,
                       std::fabs(ComputeMeanLuma(post_img) - pending_input_pre_luma));
        }
      }
    }

    if (!rec.passed) {
      all_steps_passed = false;
    }
    const std::size_t pushed_idx = report.steps.size();
    report.steps.push_back(std::move(rec));
    if (is_input_step) {
      pending_input_step_idx = pushed_idx;
      pending_input_pre_frame = std::move(step_pre_frame);
      pending_input_pre_luma = step_pre_luma;
      pending_input_pre_dps = step_pre_dps;
    }
  }

  // Extended bring-up tail: when a caller requests a long budget and the title is still booting
  // without observed draw/swap activity after the probe steps finish, continue executing until
  // draws+swaps land or `session_deadline` is reached, then take one final capture.
  if (extended_bringup && !launch_finished.load(std::memory_order_acquire) &&
      std::chrono::steady_clock::now() < session_deadline && !has_render_activity()) {
    PlaytestStepRecord tail_rec{};
    tail_rec.step_index = script.steps.size();
    tail_rec.action = PlaytestAction::kWait;
    tail_rec.label = "bringup_extend";
    tail_rec.started_ms = elapsed_since_start_ms();
    tail_rec.swaps_at_start = observed_swap_count();
    wait_loop(0U, 0U, tail_rec.swaps_at_start, /*require_render_activity=*/true);
    if (has_render_activity() && !launch_finished.load(std::memory_order_acquire) &&
        std::chrono::steady_clock::now() < session_deadline) {
      wait_loop(250U, 1U, observed_swap_count(), /*require_render_activity=*/false);
    }
    tail_rec.swaps_at_end = record_timeline_point(script.steps.size(), "bringup_extend");
    tail_rec.duration_ms = elapsed_since_start_ms() - tail_rec.started_ms;
    tail_rec.detail = has_render_activity() ? "extended bring-up reached render activity"
                                            : "extended bring-up reached max_ms budget";
    report.steps.push_back(std::move(tail_rec));
    (void)perform_capture(script.steps.size() + 1U, "bringup_final", {},
                          /*check_frozen_anomaly=*/false);
  }

  // Snapshot live/stalled guest threads and unimplemented HLE hit count immediately before
  // requesting title termination (zero runtime overhead; PPCContext::lr is read only after
  // StopAndJoin() completes so host threads have strictly joined).
  struct PinnedThreadCapture {
    kernel::ObjectRef<kernel::XThread> thread;
    PlaytestActiveThreadInfo info{};
  };
  std::shared_ptr<kernel::KernelState> pinned_ks;
  std::vector<PinnedThreadCapture> pinned_threads;
  std::uint64_t live_unimpl_hits = 0U;
  {
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    pinned_ks = emulator.kernel_state_shared();
    if (pinned_ks != nullptr) {
      live_unimpl_hits = pinned_ks->hle_dispatcher().TotalUnimplementedHits();
      const auto threads = pinned_ks->GetAllThreads();
      pinned_threads.reserve(threads.size());
      for (const auto& th : threads) {
        if (!th) {
          continue;
        }
        PlaytestActiveThreadInfo info{};
        info.thread_id = th->thread_id();
        info.name = th->name();
        if (info.name.empty()) {
          info.name = "xthread-" + std::to_string(info.thread_id);
        }
        if (th->is_terminated()) {
          info.state = "terminated";
        } else if (th->is_running()) {
          info.state = "running";
        } else {
          info.state = "suspended";
        }
        info.start_address = th->start_address();
        info.last_pc = info.start_address;
        pinned_threads.push_back(PinnedThreadCapture{.thread = th, .info = std::move(info)});
      }
    }
  }

  // Cleanly release all virtual inputs and terminate the title so guest threads join promptly.
  const bool guest_finished_before_stop = launch_finished.load(std::memory_order_acquire);
  if (!report.terminated_by_max_ms_cap && !guest_finished_before_stop &&
      std::chrono::steady_clock::now() >= session_deadline) {
    report.terminated_by_max_ms_cap = true;
  }
  ReleaseAllVirtualControllers(emulator);
  frame_callback_guard.Reset();
  launch_guard.StopAndJoin();

  // All guest XThreads are now joined: safely extract final guest LR as last_pc and release refs
  // strictly before Emulator::Shutdown().
  report.diagnostics.active_threads.reserve(pinned_threads.size());
  for (auto& entry : pinned_threads) {
    if (entry.thread && entry.thread->context() != nullptr) {
      const auto lr = static_cast<std::uint32_t>(entry.thread->context()->lr);
      if (lr != 0U) {
        entry.info.last_pc = lr;
      }
    }
    report.diagnostics.active_threads.push_back(std::move(entry.info));
  }
  std::ranges::sort(report.diagnostics.active_threads,
                    [](const PlaytestActiveThreadInfo& a, const PlaytestActiveThreadInfo& b) {
                      return a.thread_id < b.thread_id;
                    });
  report.diagnostics.active_thread_count =
      static_cast<std::uint32_t>(report.diagnostics.active_threads.size());
  pinned_threads.clear();
  pinned_ks.reset();

  // Snapshot correlated final telemetry before Emulator::Shutdown().
  report.boot = std::move(boot_report);
  if (report.terminated_by_max_ms_cap && !guest_finished_before_stop && !report.boot.crashed &&
      (report.boot.stop_reason == "title_terminated" || report.boot.stop_reason == "timeout")) {
    report.boot.stop_reason = "max_ms_cap";
  }
  report.title_id = report.boot.title_id;
  report.media_id = report.boot.media_id;
  report.telemetry = emulator.CaptureTelemetry();
  report.perf = tracker->SnapshotPerf(elapsed_since_start_ms());

  {
    const Emulator::ScopedSharedLifecycleLock lock(emulator);
    if (const vfs::VirtualFileSystem* vfs_ptr = emulator.vfs(); vfs_ptr != nullptr) {
      report.diagnostics.disc_swap_generation = vfs_ptr->disc_swap_generation();
    }
    if (const auto apu = emulator.audio_system_shared(); apu != nullptr) {
      report.audio_backend_name = std::string(apu->BackendName());
    }
    if (const auto gfx = emulator.graphics_system_shared(); gfx != nullptr) {
      report.gpu.backend_name = std::string(gfx->BackendName());
      report.gpu.swaps_committed = gfx->swap_count();
      if (const auto* m4 = dynamic_cast<const gpu::metal4::Metal4GraphicsSystem*>(gfx.get())) {
        const gpu::metal4::Metal4GraphicsStats st = m4->Stats();
        report.gpu.draws_executed = st.draws_executed;
        report.gpu.resolves_executed = st.resolves_executed;
        report.gpu.swaps_committed = std::max(report.gpu.swaps_committed, st.swaps_committed);
        report.gpu.tier_a_passes = st.tier_a_passes;
        report.gpu.tier_b_passes = st.tier_b_passes;
        report.gpu.tier_escalations = st.tier_escalations;
        report.gpu.memexport_draws = st.memexport_draws;
        report.gpu.pipeline_compiles = st.pipelines.compiled_unspecialized_psos +
                                       st.pipelines.specialized_psos +
                                       st.pipelines.compiled_rov_psos;
        report.gpu.shader_compiles = st.pipelines.compiled_shaders;
        report.gpu.texture_cache_resident_bytes = st.textures.resident_bytes;
        report.gpu.texture_cache_entries = st.textures.cached_texture_count;
        report.gpu.texture_cache_hits = st.textures.cache_hits;
        report.gpu.texture_cache_misses = st.textures.cache_misses;
        report.gpu.texture_cache_lru_evictions = st.textures.lru_evictions;
        report.gpu.texture_staging_bytes = st.textures.staging_buffer_bytes;
        report.gpu.texture_staging_trims = st.textures.staging_trims;
        report.gpu.edram_private_resident_bytes = st.edram.private_resident_bytes;
        report.gpu.edram_surface_evictions = st.edram.surface_evictions;
        report.gpu.edram_staging_bytes = st.edram.staging_buffer_bytes;
        report.gpu.edram_staging_trims = st.edram.staging_trims;
        report.gpu.shader_archive_loaded = st.pipelines.archive_loaded;
        report.gpu.shader_archive_binary_hits = st.pipelines.archive_binary_hits;
        report.gpu.pipeline_hitches_gt_100ms = st.pipelines.hitches_gt_100ms;
        report.gpu.pipeline_max_get_or_create_ms = st.pipelines.max_get_or_create_ms;
        report.gpu.async_specializations_completed = st.pipelines.async_specializations_completed;
      }
      report.gpu.archive_state = std::string(ClassifyShaderArchiveState(report.gpu));
    }
  }

  if (report.diagnostics.swap_timeline.empty()) {
    PlaytestSwapTimelinePoint final_pt{};
    final_pt.step_index = report.steps.size();
    final_pt.step_label = "session_end";
    final_pt.elapsed_ms = elapsed_since_start_ms();
    final_pt.swaps = std::max(report.boot.swaps, report.gpu.swaps_committed);
    final_pt.draws = report.gpu.draws_executed;
    final_pt.resolves = report.gpu.resolves_executed;
    final_pt.tier_a = report.gpu.tier_a_passes;
    final_pt.tier_b = report.gpu.tier_b_passes;
    report.diagnostics.swap_timeline.push_back(std::move(final_pt));
  }

  report.diagnostics.hle_calls_total = report.boot.hle_calls_total;
  std::uint64_t unimpl_hits_sum = 0U;
  for (const auto& hit : report.boot.unimplemented_ordinals) {
    unimpl_hits_sum += hit.hit_count;
  }
  report.diagnostics.unimplemented_ordinals_hit = std::max(unimpl_hits_sum, live_unimpl_hits);
  report.diagnostics.stalled = PlaytestHarness::DetectSwapTimelineStall(
      report.diagnostics.swap_timeline, report.boot.stop_reason, &report.diagnostics.stall_swap,
      &report.diagnostics.stall_since_ms);

  if (run_config.emit_auto_issues) {
    if (report.perf.sample_count >= 5U &&
        report.perf.avg_fps < effective_thresholds.low_fps_threshold) {
      report.issues.push_back(
          MakeIssue(IssueSeverity::kWarning, IssueCategory::kLowFps, report.steps.size(),
                    report.frames.empty() ? 0U : report.frames.back().capture_index,
                    "Average FPS dropped below target threshold during playtest",
                    "xello-cpu-a64 / xello-gpu-metal4 (frame throughput)", {}, {},
                    report.perf.avg_fps, effective_thresholds.low_fps_threshold));
    }
    if (report.perf.sample_count >= 5U &&
        (report.perf.p99_ms > effective_thresholds.stutter_p99_ms_threshold ||
         report.perf.steady_state_hitches_gt_100ms > 0U)) {
      report.issues.push_back(MakeIssue(
          IssueSeverity::kWarning, IssueCategory::kFrameStutter, report.steps.size(),
          report.frames.empty() ? 0U : report.frames.back().capture_index,
          "Elevated p99 frametime or steady-state >100 ms hitch observed during playtest "
          "(steady_state_hitches=" +
              std::to_string(report.perf.steady_state_hitches_gt_100ms) +
              ", cold_boot_hitches=" + std::to_string(report.perf.cold_boot_hitches_gt_100ms) + ")",
          "xello-gpu-metal4 (async PSO specialization / shader cache)", {}, {}, report.perf.p99_ms,
          effective_thresholds.stutter_p99_ms_threshold));
    } else if (report.perf.sample_count >= 5U && report.perf.cold_boot_hitches_gt_100ms > 0U) {
      report.issues.push_back(
          MakeIssue(IssueSeverity::kInfo, IssueCategory::kFrameStutter, report.steps.size(),
                    report.frames.empty() ? 0U : report.frames.back().capture_index,
                    "Cold-boot >100 ms hitch(es) observed during warmup window (" +
                        std::to_string(report.perf.cold_boot_hitches_gt_100ms) +
                        " cold-boot, 0 steady-state)",
                    "xello-cpu-a64 / xello-gpu-metal4 (cold boot JIT / shader archive warmup)", {},
                    {}, static_cast<double>(report.perf.cold_boot_hitches_gt_100ms), 0.0));
    }
    if (report.telemetry.audio_underruns > 0U) {
      report.issues.push_back(
          MakeIssue(IssueSeverity::kWarning, IssueCategory::kAudioUnderrun, report.steps.size(), 0U,
                    "AUHAL audio ring underruns detected during playtest",
                    "xello-apu (AUHAL / XMA2 decode timing)", {}, {},
                    static_cast<double>(report.telemetry.audio_underruns), 0.0));
    }
    if (report.perf.peak_rss_mib > run_config.thresholds.high_rss_mib_threshold) {
      report.issues.push_back(
          MakeIssue(IssueSeverity::kWarning, IssueCategory::kHighRss, report.steps.size(), 0U,
                    "Peak physical memory footprint exceeded high-RSS threshold",
                    "xello-memory / xello-gpu-metal4 (texture & heap residency)", {}, {},
                    report.perf.peak_rss_mib, run_config.thresholds.high_rss_mib_threshold));
    }
    if (!report.boot.unimplemented_ordinals.empty()) {
      std::string hits_desc;
      const std::size_t max_listed =
          std::min<std::size_t>(report.boot.unimplemented_ordinals.size(), 5U);
      for (std::size_t i = 0U; i < max_listed; ++i) {
        const auto& hit = report.boot.unimplemented_ordinals[i];
        if (i > 0U) {
          hits_desc += ", ";
        }
        hits_desc += hit.library + "!@" + std::to_string(hit.ordinal) + " (" + hit.name + ") x" +
                     std::to_string(hit.hit_count);
      }
      report.issues.push_back(MakeIssue(
          IssueSeverity::kInfo, IssueCategory::kUnimplementedKernelOrdinal, report.steps.size(), 0U,
          "Guest invoked " + std::to_string(report.boot.unimplemented_ordinals.size()) +
              " unique unimplemented kernel ordinal(s); top hit: " + hits_desc,
          "xello-kernel (xboxkrnl / xam HLE)", {}, {},
          static_cast<double>(report.boot.unimplemented_ordinals.size()), 0.0));
    }
  }

  emulator.Shutdown();

  for (const PlaytestIssue& issue : report.issues) {
    switch (issue.severity) {
      case IssueSeverity::kError:
        ++report.error_count;
        break;
      case IssueSeverity::kWarning:
        ++report.warning_count;
        break;
      case IssueSeverity::kInfo:
        ++report.info_count;
        break;
    }
  }

  if (run_config.reference_spec.has_value()) {
    const ReferenceSpec& spec = *run_config.reference_spec;
    report.reference_spec_active = true;
    report.reference_checkpoints_expected = 0U;
    report.reference_baselines_found = 0U;
    report.reference_baselines_missing = 0U;
    report.missing_reference_checkpoints.clear();

    for (const ReferenceCheckpoint& cp : spec.checkpoints) {
      if (cp.id.empty() || cp.local_reference_png.empty()) {
        continue;
      }
      ++report.reference_checkpoints_expected;
      bool matched_with_baseline = false;
      for (const PlaytestCapturedFrame& cf : report.frames) {
        if (cf.metrics.has_golden_comparison &&
            (cf.label == cp.id || cf.label.starts_with(cp.id))) {
          matched_with_baseline = true;
          break;
        }
      }
      if (!matched_with_baseline) {
        const fs::path on_disk = PlaytestHarness::ResolveReferenceCheckpointPngPath(
            cp.id, report.title_id, run_config.reference_spec, run_config.golden_dir);
        if (!on_disk.empty()) {
          matched_with_baseline = true;
        }
      }
      if (matched_with_baseline) {
        ++report.reference_baselines_found;
      } else {
        ++report.reference_baselines_missing;
        report.missing_reference_checkpoints.push_back(cp.id);
      }
    }
  }

  report.elapsed_ms = elapsed_since_start_ms();
  report.passed =
      report.boot.ok && !report.boot.crashed && all_steps_passed && (report.error_count == 0U);
  report.ok = report.passed;
  report.diagnostics.compatibility_tier = PlaytestHarness::ClassifyCompatibilityTier(report);
  {
    PlayableRubricConfig rubric_cfg{};
    if (run_config.reference_spec.has_value()) {
      rubric_cfg = PlayableRubricConfig::FromReferenceSpec(*run_config.reference_spec,
                                                           run_config.min_soak_duration_ms);
    } else {
      rubric_cfg.min_soak_duration_ms = run_config.min_soak_duration_ms;
    }
    rubric_cfg.allow_missing_reference_baselines = run_config.allow_missing_reference_baselines;
    report.playable_rubric = PlaytestHarness::EvaluatePlayableRubric(report, rubric_cfg);
  }

  {
    std::ostringstream sum;
    sum << (report.passed ? "PASS" : "FAIL") << " | script=" << report.script_name
        << " | tier=" << ToString(report.diagnostics.compatibility_tier)
        << " | swaps=" << report.boot.swaps << " | frames=" << report.frames.size()
        << " | errors=" << report.error_count << " | warnings=" << report.warning_count
        << " | stop=" << report.boot.stop_reason;
    report.summary = sum.str();
  }

  if (run_config.write_report_json && !run_config.output_dir.empty()) {
    const fs::path json_path = run_config.output_dir / "playtest_report.json";
    if (PlaytestHarness::WriteReportJson(report, json_path)) {
      report.report_json_path = json_path.string();
    }
  }

  return report;
}

}  // namespace

PlaytestReport PlaytestHarness::RunTitle(const std::filesystem::path& title_path,
                                         const EmulatorConfig& emu_config,
                                         const PlaytestScript& script,
                                         const PlaytestRunConfig& run_config) {
  PlaytestLaunchTarget target{};
  target.is_buffer = false;
  target.title_path = title_path;
  return ExecutePlaytestSession(target, emu_config, script, run_config);
}

PlaytestReport PlaytestHarness::RunXexBuffer(std::string_view module_name,
                                             std::span<const std::byte> xex_bytes,
                                             const EmulatorConfig& emu_config,
                                             const PlaytestScript& script,
                                             const PlaytestRunConfig& run_config) {
  PlaytestLaunchTarget target{};
  target.is_buffer = true;
  target.module_name = std::string(module_name);
  target.xex_bytes = xex_bytes;
  return ExecutePlaytestSession(target, emu_config, script, run_config);
}

AbTierComparisonSummary PlaytestHarness::CompareAbTierReports(
    const PlaytestReport& auto_report, const PlaytestReport& tier_a_report,
    const std::filesystem::path& diff_output_dir, std::uint8_t pixel_tolerance) {
  AbTierComparisonSummary out{};
  out.enabled = true;
  out.auto_output_dir = auto_report.output_dir;
  out.tier_a_output_dir = tier_a_report.output_dir;
  out.auto_report_json_path = auto_report.report_json_path;
  out.tier_a_report_json_path = tier_a_report.report_json_path;
  out.auto_swaps = auto_report.boot.swaps;
  out.tier_a_swaps = tier_a_report.boot.swaps;
  out.auto_tier_a_passes = auto_report.gpu.tier_a_passes;
  out.auto_tier_b_passes = auto_report.gpu.tier_b_passes;
  out.tier_a_mode_tier_a_passes = tier_a_report.gpu.tier_a_passes;
  out.tier_a_mode_tier_b_passes = tier_a_report.gpu.tier_b_passes;

  const std::size_t pair_count =
      std::min<std::size_t>(auto_report.frames.size(), tier_a_report.frames.size());
  out.frames.reserve(pair_count);

  double ssim_sum = 0.0;
  double mad_sum = 0.0;
  double min_ssim = 1.0;
  std::uint8_t max_diff = 0U;
  std::size_t compared = 0U;
  std::size_t divergent = 0U;
  bool any_wb_div = false;
  bool tier_a_visibly_better = false;
  bool auto_visibly_better = false;

  for (std::size_t i = 0U; i < pair_count; ++i) {
    const PlaytestCapturedFrame& af = auto_report.frames[i];
    const PlaytestCapturedFrame& tf = tier_a_report.frames[i];

    AbTierFrameComparison fc{};
    fc.frame_index = i;
    fc.label = !af.label.empty() ? af.label : tf.label;
    fc.auto_screenshot_path = af.screenshot_path;
    fc.tier_a_screenshot_path = tf.screenshot_path;
    fc.auto_non_black_ratio = af.metrics.non_black_ratio;
    fc.tier_a_non_black_ratio = tf.metrics.non_black_ratio;
    fc.auto_mean_luma = af.metrics.mean_luma;
    fc.tier_a_mean_luma = tf.metrics.mean_luma;

    if (af.screenshot_path.empty() || tf.screenshot_path.empty()) {
      fc.diagnosis = "Missing screenshot artifact for Auto or Tier-A capture";
      out.frames.push_back(std::move(fc));
      continue;
    }

    const PngDecodeResult auto_png = ReadPngFile(af.screenshot_path);
    const PngDecodeResult tier_a_png = ReadPngFile(tf.screenshot_path);
    if (!auto_png.ok || !tier_a_png.ok) {
      fc.diagnosis = "Failed to decode Auto or Tier-A screenshot PNG";
      out.frames.push_back(std::move(fc));
      continue;
    }

    RgbaImage tier_a_aligned = tier_a_png.image;
    if (tier_a_aligned.width != auto_png.image.width ||
        tier_a_aligned.height != auto_png.image.height) {
      tier_a_aligned =
          ResizeRgbaBilinear(tier_a_png.image, auto_png.image.width, auto_png.image.height);
    }

    const TierDifferentialResult diff = FrameQualityAnalyzer::CompareTierFrames(
        tier_a_aligned.rgba, auto_png.image.rgba, auto_png.image.width, auto_png.image.height, 0.98,
        0.05, pixel_tolerance);
    if (!diff.ok) {
      fc.diagnosis = diff.error_message;
      out.frames.push_back(std::move(fc));
      continue;
    }

    fc.ok = true;
    fc.ssim = diff.ssim;
    fc.structural_ssim = diff.structural_ssim;
    fc.psnr_db = diff.psnr_db;
    fc.color_hist_distance = diff.color_hist_distance;
    fc.mean_abs_diff = ComputeFrameDiffMad(tier_a_aligned, auto_png.image) * 255.0;
    fc.max_abs_diff = diff.max_abs_channel_error;
    fc.mismatched_pixel_ratio = diff.mismatched_pixel_ratio;

    const FrameVisualMetrics am = FrameQualityAnalyzer::Analyze(auto_png.image);
    const FrameVisualMetrics tm = FrameQualityAnalyzer::Analyze(tier_a_aligned);
    fc.auto_non_black_ratio = am.non_black_ratio;
    fc.tier_a_non_black_ratio = tm.non_black_ratio;
    fc.auto_mean_luma = am.mean_luma;
    fc.tier_a_mean_luma = tm.mean_luma;

    const bool auto_black = am.non_black_ratio < 0.005;
    const bool tier_a_black = tm.non_black_ratio < 0.005;
    const bool auto_white = (am.mean_luma > 0.97 && am.dominant_color_ratio >= 0.98);
    const bool tier_a_white = (tm.mean_luma > 0.97 && tm.dominant_color_ratio >= 0.98);
    fc.white_or_black_divergence = (auto_black != tier_a_black) || (auto_white != tier_a_white) ||
                                   (std::fabs(am.mean_luma - tm.mean_luma) >= 0.35);
    fc.matches = diff.matches && !fc.white_or_black_divergence;
    fc.diagnosis = diff.diagnosis;

    if (!diff_output_dir.empty() && !diff.diff_heatmap.empty()) {
      char prefix[32];
      std::snprintf(prefix, sizeof(prefix), "frame_%06zu_", i + 1U);
      const fs::path heatmap_path =
          diff_output_dir /
          (std::string(prefix) + SanitizeFilenameToken(fc.label) + "_ab_diff.png");
      if (WritePngFile(heatmap_path, diff.diff_heatmap)) {
        fc.diff_heatmap_path = heatmap_path.string();
      }
    }

    ++compared;
    ssim_sum += fc.ssim;
    mad_sum += fc.mean_abs_diff;
    min_ssim = std::min(min_ssim, fc.ssim);
    max_diff = std::max(max_diff, fc.max_abs_diff);
    if (fc.white_or_black_divergence) {
      any_wb_div = true;
    }
    if (!fc.matches) {
      ++divergent;
      const bool auto_blank_or_flat =
          auto_black || auto_white || (am.unique_colors_5bit < 4U && am.edge_energy <= 0.003);
      const bool tier_a_blank_or_flat =
          tier_a_black || tier_a_white || (tm.unique_colors_5bit < 4U && tm.edge_energy <= 0.003);
      if (auto_blank_or_flat && !tier_a_blank_or_flat) {
        tier_a_visibly_better = true;
      } else if (tier_a_blank_or_flat && !auto_blank_or_flat) {
        auto_visibly_better = true;
      }
    }

    out.frames.push_back(std::move(fc));
  }

  out.compared_frames = compared;
  out.divergent_frames = divergent;
  out.ok = (compared > 0U);
  out.all_frames_match = (compared > 0U) && (divergent == 0U);
  out.min_ssim = (compared > 0U) ? min_ssim : 0.0;
  out.mean_ssim = (compared > 0U) ? (ssim_sum / static_cast<double>(compared)) : 0.0;
  out.mean_abs_diff = (compared > 0U) ? (mad_sum / static_cast<double>(compared)) : 0.0;
  out.max_abs_diff = max_diff;
  out.white_or_black_divergence = any_wb_div;

  const auto has_upstream_visual_bug = [](const PlaytestReport& r) noexcept -> bool {
    for (const auto& iss : r.issues) {
      if (iss.category == IssueCategory::kBlackScreen ||
          iss.category == IssueCategory::kFlatSolidFrame ||
          iss.category == IssueCategory::kMagentaErrorFill ||
          iss.category == IssueCategory::kDeadColorChannel ||
          iss.category == IssueCategory::kGeometryExplosionSuspect) {
        return true;
      }
    }
    return false;
  };

  std::string explanation;
  if (compared == 0U) {
    out.suspected_locus = "shared_upstream_cpu_ucode";
    explanation =
        "No comparable frames captured in Auto or Tier-A; inspect shared upstream CPU/JIT, Kernel "
        "VBlank/VdSwap, or PM4 submission";
  } else if (divergent > 0U) {
    if (tier_a_visibly_better && !auto_visibly_better) {
      out.suspected_locus = "tier_b_rov_or_clear";
      explanation =
          "Divergence isolated to Tier-B ROV / eDRAM clear/resolve (Tier-A TBDR renders visible "
          "content while Auto is blank/flat; upstream CPU/UCODE OK)";
    } else if (auto_visibly_better && !tier_a_visibly_better) {
      out.suspected_locus = "tier_a_tbdr";
      explanation =
          "Divergence isolated to Tier-A TBDR attachment/blend/resolve (Auto Tier-B ROV renders "
          "visible content while Tier-A is blank/flat; upstream CPU/UCODE OK)";
    } else {
      out.suspected_locus = "tier_b_rov_or_clear";
      explanation =
          "Divergence isolated to eDRAM Tier-B ROV/clear vs Tier-A TBDR Output-Merger (inspect "
          "7e3/20e4/PWL/tile aliasing; shared upstream CPU/UCODE OK)";
    }
  } else if (has_upstream_visual_bug(auto_report) && has_upstream_visual_bug(tier_a_report)) {
    out.suspected_locus = "shared_upstream_cpu_ucode";
    explanation =
        "Auto and Tier-A produced identical anomalous frames; Tier-B ROV/clear ruled out — inspect "
        "shared upstream CPU/JIT, Kernel sync, PM4, or UCODE";
  } else {
    out.suspected_locus = "consistent";
    explanation = "Tier-A TBDR matches Auto (Two-Tier ROV) within tolerance";
  }

  std::ostringstream line;
  line << std::fixed << "[A/B Tier-A vs Auto] frames=" << out.compared_frames
       << " divergent=" << out.divergent_frames << " min_ssim=" << std::setprecision(3)
       << out.min_ssim << " mean_abs_diff=" << std::setprecision(2) << out.mean_abs_diff
       << " max_diff=" << static_cast<std::uint32_t>(out.max_abs_diff)
       << " wb_div=" << (out.white_or_black_divergence ? 1 : 0) << " locus=" << out.suspected_locus
       << " | " << explanation;
  out.summary_line = line.str();
  return out;
}

namespace {

class ScopedEdramModeOverride {
 public:
  ScopedEdramModeOverride() {
    gpu::metal4::RegisterEdramModeCVar();
    cvar_ = base::CVarRegistry::Instance().Register<std::string>("gpu", "edram_mode",
                                                                 std::string("auto"));
    saved_value_ = cvar_.Get();
    saved_source_ = cvar_.Source();
  }

  ~ScopedEdramModeOverride() noexcept {
    try {
      if (cvar_.IsValid()) {
        cvar_.ResetToDefault();
        if (saved_source_ != base::CVarSource::kDefault) {
          (void)cvar_.Set(std::move(saved_value_), saved_source_);
        }
      }
    } catch (...) {
      std::fputs("ScopedEdramModeOverride::~ScopedEdramModeOverride caught exception\n", stderr);
    }
  }

  ScopedEdramModeOverride(const ScopedEdramModeOverride&) = delete;
  ScopedEdramModeOverride& operator=(const ScopedEdramModeOverride&) = delete;

  void ForceMode(std::string_view mode) {
    if (cvar_.IsValid()) {
      (void)cvar_.Set(std::string(mode), base::CVarSource::kRuntimeOverride);
    }
  }

 private:
  base::CVar<std::string> cvar_;
  std::string saved_value_;
  base::CVarSource saved_source_ = base::CVarSource::kDefault;
};

[[nodiscard]] PlaytestReport ExecuteAbTierASession(const PlaytestLaunchTarget& target,
                                                   const EmulatorConfig& emu_config,
                                                   const PlaytestScript& script,
                                                   const PlaytestRunConfig& run_config) {
  ScopedEdramModeOverride edram_guard;
  const fs::path base_out = run_config.output_dir;

  PlaytestRunConfig auto_cfg = run_config;
  if (!base_out.empty()) {
    auto_cfg.output_dir = base_out / "auto";
  }
  edram_guard.ForceMode("auto");
  PlaytestReport auto_rep = ExecutePlaytestSession(target, emu_config, script, auto_cfg);
  if (auto_rep.boot.stop_reason == "metal4_gpu_unavailable") {
    return auto_rep;
  }

  PlaytestRunConfig tier_a_cfg = run_config;
  if (!base_out.empty()) {
    tier_a_cfg.output_dir = base_out / "tier_a";
  }
  edram_guard.ForceMode("tier_a");
  const PlaytestReport tier_a_rep = ExecutePlaytestSession(target, emu_config, script, tier_a_cfg);

  const fs::path diff_dir = base_out.empty() ? fs::path{} : (base_out / "ab_diff");
  auto_rep.ab_tier_comparison = PlaytestHarness::CompareAbTierReports(
      auto_rep, tier_a_rep, diff_dir, run_config.thresholds.golden_pixel_tolerance);
  if (!base_out.empty()) {
    auto_rep.output_dir = base_out.string();
    if (run_config.write_report_json) {
      const fs::path top_json = base_out / "playtest_report.json";
      if (PlaytestHarness::WriteReportJson(auto_rep, top_json)) {
        auto_rep.report_json_path = top_json.string();
      }
    }
  }
  return auto_rep;
}

}  // namespace

PlaytestReport PlaytestHarness::RunTitleAbTierA(const std::filesystem::path& title_path,
                                                const EmulatorConfig& emu_config,
                                                const PlaytestScript& script,
                                                const PlaytestRunConfig& run_config) {
  PlaytestLaunchTarget target{};
  target.is_buffer = false;
  target.title_path = title_path;
  return ExecuteAbTierASession(target, emu_config, script, run_config);
}

PlaytestReport PlaytestHarness::RunXexBufferAbTierA(std::string_view module_name,
                                                    std::span<const std::byte> xex_bytes,
                                                    const EmulatorConfig& emu_config,
                                                    const PlaytestScript& script,
                                                    const PlaytestRunConfig& run_config) {
  PlaytestLaunchTarget target{};
  target.is_buffer = true;
  target.module_name = std::string(module_name);
  target.xex_bytes = xex_bytes;
  return ExecuteAbTierASession(target, emu_config, script, run_config);
}

}  // namespace xello::runtime
