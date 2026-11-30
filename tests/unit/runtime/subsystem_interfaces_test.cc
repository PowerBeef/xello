// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/clock.h"
#include "xmetal/base/endian.h"
#include "xmetal/gpu/common/graphics_system.h"
#include "xmetal/gpu/metal4/metal4_graphics_system.h"
#include "xmetal/hid/input_system.h"
#include "xmetal/hid/xinput_state.h"
#include "xmetal/memory/dirty_tracker.h"
#include "xmetal/memory/memory.h"

#include <atomic>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

template <typename Predicate>
bool WaitUntil(Predicate&& predicate, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (predicate()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return predicate();
}

}  // namespace

TEST_CASE("IGraphicsSystem lifecycle works cleanly on Metal4GraphicsSystem", "[runtime][gpu]") {
  xmetal::gpu::metal4::Metal4GraphicsConfig cfg{};
  cfg.enable_vblank_thread = false;
  cfg.start_command_processor_thread = false;
  cfg.enable_mmio_hooks = false;
  xmetal::gpu::metal4::Metal4GraphicsSystem metal4(cfg);
  xmetal::gpu::IGraphicsSystem& gfx = metal4;

  CHECK(gfx.BackendName() == "metal4");
  CHECK(gfx.backend_name() == "metal4");
  if (!xmetal::gpu::metal4::ProbeMetal4Capabilities().has_device) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  REQUIRE(gfx.Initialize(nullptr));
  CHECK(gfx.InitializeEngines(0x80000000U, 0xA0100000U, 10U));
  CHECK(gfx.InitializeRingBuffer(0xA0100000U, 10U));
  gfx.EnableReadPointerWriteBack(0xA0104000U, 3U);
  gfx.UpdateWritePointer(64U);
  CHECK(gfx.GetReadPointer() == 0U);
  const auto swap_info = gfx.Swap(0xA0200000U, 1280U, 720U);
  CHECK(swap_info.swap_count == 1U);
  CHECK(swap_info.frontbuffer_width == 1280U);
  CHECK(swap_info.frontbuffer_height == 720U);
  CHECK(gfx.LastSwapInfo().swap_count == 1U);
  const auto mode = gfx.GetCurrentDisplayMode();
  CHECK(mode.width == 1280U);
  CHECK(mode.height == 720U);
  gfx.SetDisplayMode(mode);
  gfx.SetInterruptCallback({});
  CHECK(gfx.swap_count() == 1U);
  CHECK(gfx.vblank_count() == 0U);
  gfx.Shutdown();
}

TEST_CASE("NullGraphicsSystem ring-buffer writeback, Swap, and DisplayMode", "[runtime][gpu]") {
  xmetal::memory::Memory memory;
  REQUIRE(memory.Initialize());

  xmetal::gpu::NullGraphicsConfig cfg{};
  cfg.enable_vblank_thread = false;
  cfg.vblank_interval_us = 10U;  // Clamped internally to minimum safe interval
  xmetal::gpu::NullGraphicsSystem gfx(cfg);

  CHECK(gfx.BackendName() == "null");
  CHECK(gfx.backend_name() == "null");
  CHECK(xmetal::gpu::ModuleName() == "xmetal-gpu-common");
  CHECK_FALSE(gfx.IsInitialized());
  CHECK_FALSE(gfx.IsVBlankThreadRunning());

  REQUIRE(gfx.Initialize(&memory));
  CHECK(gfx.IsInitialized());
  CHECK_FALSE(gfx.IsVBlankThreadRunning());

  // Re-initialize cleanly resets state.
  REQUIRE(gfx.Initialize(&memory));

  // Invalid ring-buffer log2 size is rejected.
  CHECK_FALSE(gfx.InitializeRingBuffer(0xA0100000U, 30U));
  CHECK_FALSE(gfx.InitializeEngines(0xA0080000U, 0xA0100000U, 28U));

  REQUIRE(gfx.InitializeEngines(0xA0080000U, 0xA0100000U, 12U));
  CHECK(gfx.gpu_write_back_ptr() == 0xA0080000U);
  CHECK(gfx.ring_buffer_base() == 0xA0100000U);
  CHECK(gfx.ring_buffer_log2_size() == 12U);
  CHECK(gfx.GetReadPointer() == 0U);

  // 1. Writeback via 0xA0000000 physical mirror stores big-endian rptr into guest RAM.
  const std::uint32_t phys_mirror_wb =
      memory.AllocatePhysical(0x1000U, 0x1000U, xmetal::memory::PageAccess::kReadWrite);
  REQUIRE(phys_mirror_wb != 0U);
  memory.Write<std::uint32_t>(phys_mirror_wb, 0xDEADBEEFU);

  gfx.EnableReadPointerWriteBack(phys_mirror_wb, 3U);
  CHECK(gfx.read_pointer_writeback_ptr() == phys_mirror_wb);
  CHECK(memory.Read<std::uint32_t>(phys_mirror_wb) == 0U);

  gfx.UpdateWritePointer(0x00000124U);
  CHECK(gfx.GetReadPointer() == 0x00000124U);
  CHECK(memory.Read<std::uint32_t>(phys_mirror_wb) == 0x00000124U);

  // Confirm raw physical RAM bytes are exact big-endian (0x00, 0x00, 0x01, 0x24).
  const std::uint32_t phys_offset =
      xmetal::memory::Memory::PhysicalMirrorToPhysical(phys_mirror_wb);
  const std::uint8_t* raw_phys = memory.TranslatePhysical(phys_offset);
  CHECK(raw_phys[0] == 0x00U);
  CHECK(raw_phys[1] == 0x00U);
  CHECK(raw_phys[2] == 0x01U);
  CHECK(raw_phys[3] == 0x24U);
  CHECK(xmetal::base::LoadBigEndian<std::uint32_t>(raw_phys) == 0x00000124U);

  // 2. Writeback via raw 29-bit Xbox 360 physical address (< 512 MiB).
  const std::uint32_t phys_mirror_wb2 =
      memory.AllocatePhysical(0x1000U, 0x1000U, xmetal::memory::PageAccess::kReadWrite);
  REQUIRE(phys_mirror_wb2 != 0U);
  const std::uint32_t raw_phys_addr =
      xmetal::memory::Memory::PhysicalMirrorToPhysical(phys_mirror_wb2);
  gfx.EnableReadPointerWriteBack(raw_phys_addr, 2U);
  gfx.UpdateWritePointer(0x0000ABCDU);
  CHECK(gfx.GetReadPointer() == 0x0000ABCDU);
  CHECK(memory.Read<std::uint32_t>(phys_mirror_wb2) == 0x0000ABCDU);

  // 3. Writeback via allocated VirtualHeap address.
  const std::uint32_t virt_wb =
      memory.AllocateVirtual(0x1000U, 0x1000U, xmetal::memory::PageAccess::kReadWrite);
  REQUIRE(virt_wb != 0U);
  gfx.EnableReadPointerWriteBack(virt_wb, 2U);
  gfx.UpdateWritePointer(0x00000777U);
  CHECK(memory.Read<std::uint32_t>(virt_wb) == 0x00000777U);

  // 4. Null / unallocated / near-overflow writeback addresses safely no-op without faulting.
  gfx.EnableReadPointerWriteBack(0U, 2U);
  gfx.UpdateWritePointer(0x10U);
  CHECK(gfx.GetReadPointer() == 0x10U);
  gfx.EnableReadPointerWriteBack(0x50000000U, 2U);  // Unallocated 64 KiB heap
  gfx.UpdateWritePointer(0x20U);
  CHECK(gfx.GetReadPointer() == 0x20U);
  gfx.EnableReadPointerWriteBack(0xFFFFFFFEU, 2U);
  gfx.UpdateWritePointer(0x30U);
  CHECK(gfx.GetReadPointer() == 0x30U);

  // DisplayMode get/set round-trip.
  const auto default_mode = gfx.GetCurrentDisplayMode();
  CHECK(default_mode.width == 1280U);
  CHECK(default_mode.height == 720U);
  CHECK_FALSE(default_mode.is_interlaced);
  CHECK(default_mode.is_widescreen);
  CHECK(default_mode.is_hi_def);
  CHECK(default_mode.refresh_rate == Catch::Approx(60.0F));
  CHECK(default_mode.aspect_ratio == Catch::Approx(16.0F / 9.0F));

  xmetal::gpu::DisplayMode hd_mode{};
  hd_mode.width = 1920U;
  hd_mode.height = 1080U;
  hd_mode.refresh_rate = 59.94F;
  hd_mode.video_standard = 2U;
  gfx.SetDisplayMode(hd_mode);
  CHECK(gfx.GetCurrentDisplayMode() == hd_mode);

  // Warm GuestClock::Global() and advance past at least one 24 MHz CNTVCT_EL0 tick (~41.67 ns)
  // so swap1.timestamp_ns is guaranteed non-zero even under -O3 -flto=thin.
  static_cast<void>(xmetal::base::QueryHostUptimeNs());
  std::this_thread::sleep_for(std::chrono::microseconds(1));

  // Swap records frontbuffer metadata and increments swap_count.
  const auto swap1 = gfx.Swap(0xA1000000U, 1280U, 720U);
  CHECK(swap1.frontbuffer_ptr == 0xA1000000U);
  CHECK(swap1.frontbuffer_width == 1280U);
  CHECK(swap1.frontbuffer_height == 720U);
  CHECK(swap1.swap_count == 1U);
  CHECK(swap1.timestamp_ns > 0U);
  CHECK(gfx.swap_count() == 1U);
  CHECK(gfx.LastSwapInfo() == swap1);

  const auto swap2 = gfx.Swap(0xA1400000U, 1920U, 1080U);
  CHECK(swap2.swap_count == 2U);
  CHECK(swap2.timestamp_ns >= swap1.timestamp_ns);
  CHECK(gfx.swap_count() == 2U);
  CHECK(gfx.LastSwapInfo() == swap2);

  // Manual VBlank trigger increments counter and invokes callback.
  std::atomic<std::uint32_t> cb_calls{0U};
  std::atomic<std::uint32_t> observed_source{99U};
  std::atomic<std::uint32_t> observed_cpu{99U};
  gfx.SetInterruptCallback([&](std::uint32_t source, std::uint32_t cpu) {
    observed_source.store(source, std::memory_order_relaxed);
    observed_cpu.store(cpu, std::memory_order_relaxed);
    cb_calls.fetch_add(1U, std::memory_order_acq_rel);
  });

  gfx.TriggerVBlank();
  CHECK(gfx.vblank_count() == 1U);
  CHECK(cb_calls.load() == 1U);
  CHECK(observed_source.load() == xmetal::gpu::vblank_interrupt_source);
  CHECK(observed_cpu.load() == 0U);

  gfx.Shutdown();
  CHECK_FALSE(gfx.IsInitialized());
}

TEST_CASE("NullGraphicsSystem synthetic VBlank thread fires callbacks and joins cleanly",
          "[runtime][gpu]") {
  xmetal::gpu::NullGraphicsConfig cfg{};
  cfg.enable_vblank_thread = true;
  cfg.vblank_interval_us = 2000U;  // Fast 2 ms cadence for deterministic CI test speed
  cfg.vblank_source = xmetal::gpu::vblank_interrupt_source;
  cfg.vblank_cpu = 2U;

  xmetal::gpu::NullGraphicsSystem gfx(cfg);

  std::atomic<std::uint32_t> callback_count{0U};
  std::atomic<std::uint32_t> last_source{0xFFFFU};
  std::atomic<std::uint32_t> last_cpu{0xFFFFU};
  gfx.SetInterruptCallback([&](std::uint32_t source, std::uint32_t cpu) {
    last_source.store(source, std::memory_order_relaxed);
    last_cpu.store(cpu, std::memory_order_relaxed);
    callback_count.fetch_add(1U, std::memory_order_acq_rel);
  });

  REQUIRE(gfx.Initialize(nullptr));
  CHECK(gfx.IsVBlankThreadRunning());
  // Calling StartVBlankThread again is an idempotent no-op.
  gfx.StartVBlankThread();
  CHECK(gfx.IsVBlankThreadRunning());

  REQUIRE(WaitUntil([&]() { return callback_count.load(std::memory_order_acquire) >= 3U; },
                    std::chrono::milliseconds(500)));
  CHECK(gfx.vblank_count() >= 3U);
  CHECK(last_source.load() == xmetal::gpu::vblank_interrupt_source);
  CHECK(last_cpu.load() == 2U);

  const auto stop_start = std::chrono::steady_clock::now();
  gfx.Shutdown();
  const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - stop_start)
                           .count();
  CHECK_FALSE(gfx.IsVBlankThreadRunning());
  CHECK(stop_ms < 200);

  // Calling Shutdown again is cleanly idempotent.
  gfx.Shutdown();
}

TEST_CASE("NullAudioSystem manages 8 client slots, frame submission, and pump thread",
          "[runtime][apu]") {
  // Also exercise IAudioSystem virtual defaults through a minimal concrete stub.
  class MinimalAudioStub final : public xmetal::apu::IAudioSystem {
   public:
    [[nodiscard]] std::string_view BackendName() const noexcept override { return "stub"; }
  };
  MinimalAudioStub stub;
  CHECK(stub.BackendName() == "stub");
  CHECK(stub.backend_name() == "stub");
  CHECK(stub.Initialize(nullptr));
  std::uint32_t dummy_idx = 99U;
  CHECK_FALSE(stub.RegisterClient({}, 0U, &dummy_idx));
  CHECK_FALSE(stub.UnregisterClient(0U));
  CHECK_FALSE(stub.SubmitFrame(0U, 0xA0001000U));
  CHECK(stub.GetSpeakerConfig() == xmetal::apu::default_speaker_config);
  CHECK(stub.frames_submitted() == 0U);
  stub.Shutdown();

  xmetal::apu::NullAudioConfig cfg{};
  cfg.enable_pump_thread = false;
  cfg.frame_interval_us = 10U;  // Clamped internally
  xmetal::apu::NullAudioSystem apu(cfg);

  CHECK(apu.BackendName() == "null");
  CHECK(apu.backend_name() == "null");
  CHECK(xmetal::apu::ModuleName() == "xmetal-apu");
  CHECK_FALSE(apu.IsInitialized());
  CHECK(apu.GetSpeakerConfig() == xmetal::apu::default_speaker_config);

  REQUIRE(apu.Initialize(nullptr));
  CHECK(apu.IsInitialized());
  CHECK_FALSE(apu.IsPumpThreadRunning());
  REQUIRE(apu.Initialize(nullptr));  // Re-initialize resets cleanly

  apu.SetSpeakerConfig(0x0000003FU);
  CHECK(apu.GetSpeakerConfig() == 0x0000003FU);

  // Null out_client_index is rejected.
  CHECK_FALSE(apu.RegisterClient({}, 0U, nullptr));

  // Register all 8 slots.
  std::vector<std::uint32_t> indices;
  std::atomic<std::uint32_t> pump_hits{0U};
  for (std::uint32_t i = 0U; i < xmetal::apu::max_audio_clients; ++i) {
    std::uint32_t idx = 0xFFU;
    xmetal::apu::AudioClientCallback cb;
    if (i == 0U) {
      // Callback re-entrantly submits a frame to verify lock-free callback dispatch.
      cb = [&apu, &pump_hits](std::uint32_t ctx) {
        pump_hits.fetch_add(1U, std::memory_order_acq_rel);
        CHECK(ctx == 0x80001000U);
        CHECK(apu.SubmitFrame(0U, 0xA0500000U));
      };
    } else if (i == 1U) {
      cb = [&pump_hits](std::uint32_t ctx) {
        CHECK(ctx == 0x80001001U);
        pump_hits.fetch_add(1U, std::memory_order_acq_rel);
      };
    }
    const bool registered = apu.RegisterClient(std::move(cb), 0x80001000U + i, &idx);
    REQUIRE(registered);
    CHECK(idx == i);
    indices.push_back(idx);
  }
  CHECK(apu.active_client_count() == xmetal::apu::max_audio_clients);

  // 9th registration fails cleanly.
  std::uint32_t overflow_idx = 99U;
  CHECK_FALSE(apu.RegisterClient({}, 0U, &overflow_idx));

  // Manual PumpOnce triggers callbacks for clients 0 & 1; client 0 submits a frame.
  apu.PumpOnce();
  CHECK(pump_hits.load() == 2U);
  CHECK(apu.callbacks_invoked() == 2U);
  CHECK(apu.frames_submitted() == 1U);
  CHECK(apu.last_submitted_samples_ptr(0U) == 0xA0500000U);
  CHECK(apu.last_submitted_samples_ptr(99U) == 0U);

  // SubmitFrame directly on another active slot.
  REQUIRE(apu.SubmitFrame(3U, 0xA0600000U));
  CHECK(apu.frames_submitted() == 2U);
  CHECK(apu.last_submitted_samples_ptr(3U) == 0xA0600000U);

  // Unregister slot 3 and verify reuse & rejection on inactive/out-of-range slots.
  CHECK(apu.UnregisterClient(3U));
  CHECK_FALSE(apu.UnregisterClient(3U));
  CHECK_FALSE(apu.UnregisterClient(xmetal::apu::max_audio_clients));
  CHECK_FALSE(apu.SubmitFrame(3U, 0xA0700000U));
  CHECK_FALSE(apu.SubmitFrame(xmetal::apu::max_audio_clients, 0xA0700000U));
  CHECK(apu.last_submitted_samples_ptr(3U) == 0U);
  CHECK(apu.active_client_count() == xmetal::apu::max_audio_clients - 1U);

  std::uint32_t reused_idx = 99U;
  REQUIRE(apu.RegisterClient({}, 0x1234U, &reused_idx));
  CHECK(reused_idx == 3U);

  // Start background pump thread and confirm periodic invocation + clean join.
  xmetal::apu::NullAudioConfig live_cfg{};
  live_cfg.enable_pump_thread = true;
  live_cfg.frame_interval_us = 2000U;
  xmetal::apu::NullAudioSystem live_apu(live_cfg);
  REQUIRE(live_apu.Initialize(nullptr));
  CHECK(live_apu.IsPumpThreadRunning());
  live_apu.StartPumpThread();  // Idempotent

  std::atomic<std::uint32_t> live_hits{0U};
  std::uint32_t live_client = 0U;
  REQUIRE(live_apu.RegisterClient(
      [&](std::uint32_t ctx) {
        if (ctx == 0xCAFEBABEU) {
          live_hits.fetch_add(1U, std::memory_order_acq_rel);
        }
      },
      0xCAFEBABEU, &live_client));

  REQUIRE(WaitUntil([&]() { return live_hits.load(std::memory_order_acquire) >= 3U; },
                    std::chrono::milliseconds(500)));
  CHECK(live_apu.callbacks_invoked() >= 3U);

  live_apu.Shutdown();
  CHECK_FALSE(live_apu.IsPumpThreadRunning());
  CHECK(live_apu.active_client_count() == 0U);
  live_apu.Shutdown();  // Idempotent

  apu.Shutdown();
}

TEST_CASE("NullInputSystem handles XInput state injection, vibration, capabilities, and keystrokes",
          "[runtime][hid]") {
  using namespace xmetal::hid;

  NullInputSystem hid;
  CHECK(hid.BackendName() == "null");
  CHECK(hid.backend_name() == "null");
  CHECK(ModuleName() == "xmetal-hid");
  CHECK_FALSE(hid.IsInitialized());
  REQUIRE(hid.Initialize());
  CHECK(hid.IsInitialized());

  // User 0 connected by default; users 1..3 disconnected.
  CHECK(hid.IsUserConnected(0U));
  CHECK_FALSE(hid.IsUserConnected(1U));
  CHECK_FALSE(hid.IsUserConnected(max_input_users));

  // Default state is zeroed.
  XInputState state{};
  CHECK(hid.GetState(0U, &state) == InputResult::kSuccess);
  CHECK(state.packet_number == 0U);
  CHECK(state.gamepad == XInputGamepad{});

  // Invalid params / disconnected users.
  CHECK(hid.GetState(0U, nullptr) == InputResult::kInvalidParameter);
  CHECK(hid.GetState(1U, &state) == InputResult::kDeviceNotConnected);
  CHECK(hid.GetState(max_input_users, &state) == InputResult::kDeviceNotConnected);

  // Inject virtual gamepad state and verify packet_number increments only on change.
  XInputGamepad pad{};
  pad.buttons = static_cast<std::uint16_t>(static_cast<std::uint32_t>(xinput_button_a) |
                                           static_cast<std::uint32_t>(xinput_button_start) |
                                           static_cast<std::uint32_t>(xinput_button_guide));
  pad.left_trigger = 128U;
  pad.right_trigger = 255U;
  pad.thumb_lx = -16384;
  pad.thumb_ly = 24000;
  pad.thumb_rx = 12000;
  pad.thumb_ry = -32768;

  hid.SetVirtualState(0U, pad);
  REQUIRE(hid.GetState(0U, &state) == InputResult::kSuccess);
  CHECK(state.packet_number == 1U);
  CHECK(state.gamepad == pad);

  // Identical state does not bump packet_number.
  hid.SetVirtualState(0U, pad);
  REQUIRE(hid.GetState(0U, &state) == InputResult::kSuccess);
  CHECK(state.packet_number == 1U);

  // Out-of-range SetVirtualState / SetUserConnected safely no-op.
  hid.SetVirtualState(max_input_users, pad);
  hid.SetUserConnected(max_input_users, true);

  // Vibration SetState & GetLastVibration.
  const XInputVibration vib{.left_motor_speed = 0x8000U, .right_motor_speed = 0xFFFFU};
  CHECK(hid.SetState(0U, vib) == InputResult::kSuccess);
  CHECK(hid.GetLastVibration(0U) == vib);
  CHECK(hid.SetState(1U, vib) == InputResult::kDeviceNotConnected);
  CHECK(hid.SetState(max_input_users, vib) == InputResult::kDeviceNotConnected);
  CHECK(hid.GetLastVibration(max_input_users) == XInputVibration{});

  // Capabilities.
  XInputCapabilities caps{};
  CHECK(hid.GetCapabilities(0U, 0U, &caps) == InputResult::kSuccess);
  CHECK(caps.type == xinput_devtype_gamepad);
  CHECK(caps.sub_type == xinput_devsubtype_gamepad);
  CHECK(caps.flags == xinput_caps_ffb_supported);
  CHECK(caps.gamepad.buttons == xinput_button_standard_mask);
  CHECK(caps.vibration.left_motor_speed == 0xFF00U);
  CHECK(hid.GetCapabilities(0U, xinput_flag_gamepad, &caps) == InputResult::kSuccess);
  CHECK(hid.GetCapabilities(0U, 0x2U, &caps) == InputResult::kInvalidParameter);
  CHECK(hid.GetCapabilities(0U, 0U, nullptr) == InputResult::kInvalidParameter);
  CHECK(hid.GetCapabilities(1U, 0U, &caps) == InputResult::kDeviceNotConnected);
  CHECK(hid.GetCapabilities(max_input_users, 0U, &caps) == InputResult::kDeviceNotConnected);

  // Keystrokes: empty by default, queued per-user and user_index_any.
  XInputKeystroke ks{};
  CHECK(hid.GetKeystroke(0U, 0U, nullptr) == InputResult::kInvalidParameter);
  CHECK(hid.GetKeystroke(0U, 0U, &ks) == InputResult::kEmpty);
  CHECK(hid.GetKeystroke(user_index_any, 0U, &ks) == InputResult::kEmpty);
  CHECK(hid.GetKeystroke(1U, 0U, &ks) == InputResult::kDeviceNotConnected);
  CHECK(hid.GetKeystroke(max_input_users, 0U, &ks) == InputResult::kDeviceNotConnected);

  hid.SetUserConnected(1U, true);
  const XInputKeystroke ks_u1{
      .virtual_key = 0x5800U,
      .unicode = 0U,
      .flags = xinput_keystroke_keydown,
      .user_index = 1U,
      .hid_code = 0U,
  };
  const XInputKeystroke ks_u0{
      .virtual_key = 0x5801U,
      .unicode = 0U,
      .flags = xinput_keystroke_keyup,
      .user_index = 0U,
      .hid_code = 0U,
  };
  hid.PushVirtualKeystroke(ks_u1);
  hid.PushVirtualKeystroke(ks_u0);

  // Querying specifically user 0 skips user 1's keystroke and returns ks_u0.
  CHECK(hid.GetKeystroke(0U, 0U, &ks) == InputResult::kSuccess);
  CHECK(ks == ks_u0);
  // Querying user_index_any pops ks_u1.
  CHECK(hid.GetKeystroke(user_index_any, 0U, &ks) == InputResult::kSuccess);
  CHECK(ks == ks_u1);
  CHECK(hid.GetKeystroke(user_index_any, 0U, &ks) == InputResult::kEmpty);

  // Disconnecting all users causes user_index_any to report kDeviceNotConnected.
  hid.SetUserConnected(0U, false);
  hid.SetUserConnected(1U, false);
  CHECK(hid.GetKeystroke(user_index_any, 0U, &ks) == InputResult::kDeviceNotConnected);

  // Shutdown resets slots to defaults (user 0 connected, zeroed state).
  hid.Shutdown();
  CHECK_FALSE(hid.IsInitialized());
  CHECK(hid.IsUserConnected(0U));
  CHECK_FALSE(hid.IsUserConnected(1U));
  CHECK(hid.GetState(0U, &state) == InputResult::kSuccess);
  CHECK(state.packet_number == 0U);
  CHECK(state.gamepad == XInputGamepad{});
}
