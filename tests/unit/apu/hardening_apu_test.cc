// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Foundation Hardening Track 2 regression tests (apu):
// CRIT-18, CRIT-19, CRIT-20, HIGH-12, HIGH-13, HIGH-14, MED-05.

#include "xello/apu/auhal_audio_system.h"
#include "xello/apu/auhal_driver.h"
#include "xello/apu/spsc_ring_buffer.h"
#include "xello/apu/vdsp_mixer.h"
#include "xello/apu/xaudio_bridge.h"
#include "xello/apu/xma_context.h"
#include "xello/apu/xma_decoder.h"
#include "xello/base/endian.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <thread>
#include <vector>

namespace {

using xello::apu::AudioFrame;
using xello::apu::AuhalAudioConfig;
using xello::apu::AuhalAudioSystem;
using xello::apu::AuhalDriver;
using xello::apu::AuhalDriverConfig;
using xello::apu::ChannelIndex;
using xello::apu::MixerConfig;
using xello::apu::SpscAudioRingBuffer;
using xello::apu::VdspMixer;
using xello::apu::XAudioBridge;
using xello::apu::XAudioBridgeConfig;
using xello::apu::XmaContext;
using xello::apu::XmaContextData;
using xello::apu::XmaDecoder;
using xello::apu::XmaDecoderConfig;
using xello::apu::XmaErrorStatus;
using xello::apu::XmaPacketHeader;
using xello::memory::Memory;
using xello::memory::MemoryConfig;
using xello::memory::PageAccess;

constexpr float guard_canary = -1337.25F;

class BitWriter {
 public:
  void WriteBits(std::uint32_t value, std::uint32_t count) {
    for (std::uint32_t i = 0U; i < count; ++i) {
      const std::uint32_t shift = count - 1U - i;
      WriteBit((value >> shift) & 1U);
    }
  }

  void WriteBit(std::uint32_t bit) {
    const std::size_t byte_idx = bit_pos_ >> 3U;
    const std::uint32_t bit_shift = 7U - (bit_pos_ & 7U);
    if (byte_idx >= bytes_.size()) {
      bytes_.resize(byte_idx + 1U, 0U);
    }
    if ((bit & 1U) != 0U) {
      bytes_[byte_idx] |= static_cast<std::uint8_t>(1U << bit_shift);
    }
    ++bit_pos_;
  }

  [[nodiscard]] std::uint32_t bit_count() const noexcept { return bit_pos_; }
  [[nodiscard]] std::uint32_t ReadBit(std::uint32_t idx) const noexcept {
    return (static_cast<std::uint32_t>(bytes_[idx >> 3U]) >> (7U - (idx & 7U))) & 1U;
  }

 private:
  std::vector<std::uint8_t> bytes_;
  std::uint32_t bit_pos_ = 0U;
};

BitWriter MakeValidXma2MonoFrame(bool more_frames) {
  BitWriter bw;
  bw.WriteBits(31U, 15U);  // 15-bit frame length prefix
  bw.WriteBit(1U);         // fixed_channel_layout = 1
  bw.WriteBit(0U);         // max_subframe_len_bit = 0 -> 1 subframe of 512 samples
  bw.WriteBits(0U, 8U);    // drc_gain = 0
  bw.WriteBit(0U);         // has_trim = 0
  bw.WriteBit(0U);         // ext_header = 0
  bw.WriteBit(0U);         // reserved = 0
  bw.WriteBit(0U);         // transmit_coefs[0] = 0
  bw.WriteBit(0U);         // 1-bit pad
  bw.WriteBit(more_frames ? 1U : 0U);
  REQUIRE(bw.bit_count() == 31U);
  return bw;
}

void WriteBitToPacket(std::array<std::uint8_t, xello::apu::xma_packet_size_bytes>& pkt,
                      std::uint32_t bit_index, std::uint32_t bit_val) {
  const std::uint32_t byte_idx = bit_index >> 3U;
  const std::uint32_t shift = 7U - (bit_index & 7U);
  if (bit_val != 0U) {
    pkt[byte_idx] |= static_cast<std::uint8_t>(1U << shift);
  } else {
    pkt[byte_idx] &= static_cast<std::uint8_t>(~(1U << shift));
  }
}

void WriteBitsToPacket(std::array<std::uint8_t, xello::apu::xma_packet_size_bytes>& pkt,
                       std::uint32_t start_bit, std::uint32_t value, std::uint32_t count) {
  for (std::uint32_t i = 0U; i < count; ++i) {
    const std::uint32_t bit = (value >> (count - 1U - i)) & 1U;
    WriteBitToPacket(pkt, start_bit + i, bit);
  }
}

AudioFrame MakeConstantChannelFrame(float fl, float fr, float c, float lfe, float bl, float br) {
  AudioFrame frame{};
  for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_samples; ++i) {
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kFrontLeft))[i] = fl;
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kFrontRight))[i] = fr;
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kCenter))[i] = c;
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kLfe))[i] = lfe;
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kBackLeft))[i] = bl;
    frame.ChannelData(static_cast<std::uint32_t>(ChannelIndex::kBackRight))[i] = br;
  }
  return frame;
}

void StoreGuestPlanarFrame(Memory& mem, std::uint32_t guest_addr, float value) {
  std::array<std::uint8_t, xello::apu::xaudio_frame_bytes> be_bytes{};
  for (std::uint32_t i = 0U; i < xello::apu::xaudio_frame_floats; ++i) {
    xello::base::StoreBigEndian<float>(be_bytes.data() + (i * sizeof(float)), value);
  }
  mem.CopyToGuest(guest_addr, be_bytes.data(), be_bytes.size());
}

}  // namespace

// ============================================================================
// CRIT-18: Interleaved & non-interleaved AUHAL RT callback chunking (>= 2048 frames)
// ============================================================================

TEST_CASE("AuhalDriver RT callback terminates and fills buffer for 2048 and 4096 frames (CRIT-18)",
          "[apu][hardening]") {
  for (const std::uint32_t requested_frames : {2048U, 4096U}) {
    SpscAudioRingBuffer ring(16U);
    AuhalDriver driver(&ring);
    AuhalDriverConfig cfg{};
    cfg.headless_only = true;
    cfg.force_stereo = true;
    REQUIRE(driver.StartHeadless(cfg));

    // Seed ring with 16 x 256 = 4096 frames of constant 0.5F audio on L/R.
    const AudioFrame tone = MakeConstantChannelFrame(0.5F, -0.5F, 0.0F, 0.0F, 0.0F, 0.0F);
    for (std::uint32_t i = 0U; i < 16U; ++i) {
      REQUIRE(ring.TryPush(tone));
    }

    constexpr std::uint32_t channels = 2U;
    constexpr std::size_t canary_count = 32U;
    const std::size_t payload_floats = static_cast<std::size_t>(requested_frames) * channels;
    std::vector<float> buf(payload_floats + canary_count, guard_canary);

    float* ptr = buf.data();
    CHECK_FALSE(driver.InvokeRenderCallbackForTest(&ptr, 1U, channels, requested_frames));
    CHECK(driver.frames_rendered() == requested_frames);
    CHECK(driver.render_callbacks() == 1U);

    // Every sample in the rendered buffer must be overwritten (no untouched canary) and carry
    // the expected non-zero steady-state signal.
    std::uint32_t nonzero_samples = 0U;
    for (std::size_t i = 0U; i < payload_floats; ++i) {
      CHECK(buf[i] != guard_canary);
      if (std::abs(buf[i]) > 0.1F) {
        ++nonzero_samples;
      }
    }
    CHECK(nonzero_samples > (payload_floats / 2U));

    // Guard canary past buffer end must remain untouched.
    for (std::size_t i = 0U; i < canary_count; ++i) {
      CHECK(buf[payload_floats + i] == guard_canary);
    }

    driver.Stop();
  }

  // Also verify RenderForTest direct call with 4096 frames terminates cleanly.
  SpscAudioRingBuffer ring(8U);
  AuhalDriver driver(&ring);
  REQUIRE(driver.StartHeadless(AuhalDriverConfig{.force_stereo = true, .headless_only = true}));
  std::vector<float> direct_buf((4096U * 2U) + 16U, guard_canary);
  driver.RenderForTest(direct_buf.data(), 4096U);
  CHECK(driver.frames_rendered() == 4096U);
  for (std::size_t i = 0U; i < 16U; ++i) {
    CHECK(direct_buf[(4096U * 2U) + i] == guard_canary);
  }
  driver.Stop();
}

// ============================================================================
// CRIT-19: VdspMixer exact channel stride (1/3/4/5/6/8ch + force_stereo) & zero OOB writes
// ============================================================================

TEST_CASE(
    "VdspMixer RenderFromReservoir honors exact channel stride 1..8 and force_stereo "
    "without OOB writes (CRIT-19)",
    "[apu][hardening]") {
  const AudioFrame frame = MakeConstantChannelFrame(0.6F, 0.2F, 0.0F, 0.4F, 0.0F, 0.0F);
  constexpr float norm = VdspMixer::DownmixNormGain(0.0F);
  constexpr std::uint32_t out_frames = 64U;
  constexpr std::size_t canary_count = 32U;

  // 1. Mono (1ch): exact normalized (L + R) * 0.5 downmix, zero OOB past 1-ch buffer.
  {
    VdspMixer mixer;
    mixer.PushReservoirFrame(frame);
    std::vector<float> out(out_frames + canary_count, guard_canary);
    const MixerConfig cfg{.force_stereo = false, .output_channels = 1U};
    mixer.RenderFromReservoir(out.data(), out_frames, cfg, 1.0);

    // Steady-state after 2-sample cubic Hermite warmup: (0.6 + 0.2) * 0.5 * norm.
    for (std::uint32_t i = 4U; i < out_frames; ++i) {
      CHECK(out[i] == Catch::Approx(0.4F * norm).margin(1e-4F));
    }
    for (std::size_t c = 0U; c < canary_count; ++c) {
      CHECK(out[out_frames + c] == guard_canary);
    }
  }

  // 2. 3ch, 4ch, 5ch: L/R stereo in channels 0..1, zero-fill unused channels 2..stride-1, zero OOB.
  for (const std::uint32_t ch_count : {3U, 4U, 5U}) {
    VdspMixer mixer;
    mixer.PushReservoirFrame(frame);
    const std::size_t payload = static_cast<std::size_t>(out_frames) * ch_count;
    std::vector<float> out(payload + canary_count, guard_canary);
    const MixerConfig cfg{.force_stereo = false, .output_channels = ch_count};
    mixer.RenderFromReservoir(out.data(), out_frames, cfg, 1.0);

    for (std::uint32_t i = 4U; i < out_frames; ++i) {
      CHECK(out[(i * ch_count) + 0U] == Catch::Approx(0.6F * norm).margin(1e-4F));
      CHECK(out[(i * ch_count) + 1U] == Catch::Approx(0.2F * norm).margin(1e-4F));
      for (std::uint32_t ch = 2U; ch < ch_count; ++ch) {
        CHECK(out[(i * ch_count) + ch] == 0.0F);
      }
    }
    for (std::size_t c = 0U; c < canary_count; ++c) {
      CHECK(out[payload + c] == guard_canary);
    }
  }

  // 3. 6ch native vs force_stereo=true (zeros ch 2..5 instead of leaving garbage).
  {
    VdspMixer mixer_51;
    mixer_51.PushReservoirFrame(frame);
    const std::size_t payload = static_cast<std::size_t>(out_frames) * 6U;
    std::vector<float> out_51(payload + canary_count, guard_canary);
    mixer_51.RenderFromReservoir(out_51.data(), out_frames,
                                 MixerConfig{.force_stereo = false, .output_channels = 6U}, 1.0);
    for (std::uint32_t i = 4U; i < out_frames; ++i) {
      CHECK(out_51[(i * 6U) + 0U] == Catch::Approx(0.6F).margin(1e-4F));
      CHECK(out_51[(i * 6U) + 1U] == Catch::Approx(0.2F).margin(1e-4F));
      CHECK(out_51[(i * 6U) + 3U] == Catch::Approx(0.4F).margin(1e-4F));  // LFE preserved.
    }
    for (std::size_t c = 0U; c < canary_count; ++c) {
      CHECK(out_51[payload + c] == guard_canary);
    }

    VdspMixer mixer_fs;
    mixer_fs.PushReservoirFrame(frame);
    std::vector<float> out_fs(payload + canary_count, guard_canary);
    mixer_fs.RenderFromReservoir(out_fs.data(), out_frames,
                                 MixerConfig{.force_stereo = true, .output_channels = 6U}, 1.0);
    for (std::uint32_t i = 4U; i < out_frames; ++i) {
      CHECK(out_fs[(i * 6U) + 0U] == Catch::Approx(0.6F * norm).margin(1e-4F));
      CHECK(out_fs[(i * 6U) + 1U] == Catch::Approx(0.2F * norm).margin(1e-4F));
      for (std::uint32_t ch = 2U; ch < 6U; ++ch) {
        CHECK(out_fs[(i * 6U) + ch] == 0.0F);
      }
    }
    for (std::size_t c = 0U; c < canary_count; ++c) {
      CHECK(out_fs[payload + c] == guard_canary);
    }
  }

  // 4. 8ch (7.1): native 5.1 in 0..5, zero-fill 6..7; force_stereo zeros 2..7; zero OOB.
  for (const bool force_stereo : {false, true}) {
    VdspMixer mixer;
    mixer.PushReservoirFrame(frame);
    const std::size_t payload = static_cast<std::size_t>(out_frames) * 8U;
    std::vector<float> out(payload + canary_count, guard_canary);
    mixer.RenderFromReservoir(out.data(), out_frames,
                              MixerConfig{.force_stereo = force_stereo, .output_channels = 8U},
                              1.0);
    const float expected_scale = force_stereo ? norm : 1.0F;
    for (std::uint32_t i = 4U; i < out_frames; ++i) {
      CHECK(out[(i * 8U) + 0U] == Catch::Approx(0.6F * expected_scale).margin(1e-4F));
      CHECK(out[(i * 8U) + 1U] == Catch::Approx(0.2F * expected_scale).margin(1e-4F));
      if (force_stereo) {
        for (std::uint32_t ch = 2U; ch < 8U; ++ch) {
          CHECK(out[(i * 8U) + ch] == 0.0F);
        }
      } else {
        CHECK(out[(i * 8U) + 3U] == Catch::Approx(0.4F).margin(1e-4F));
        CHECK(out[(i * 8U) + 6U] == 0.0F);
        CHECK(out[(i * 8U) + 7U] == 0.0F);
      }
    }
    for (std::size_t c = 0U; c < canary_count; ++c) {
      CHECK(out[payload + c] == guard_canary);
    }
  }

  // 5. Non-interleaved 5-channel callback via AuhalDriver: exact deinterleave stride + no OOB.
  {
    SpscAudioRingBuffer ring(4U);
    REQUIRE(ring.TryPush(frame));
    AuhalDriver driver(&ring);
    REQUIRE(driver.StartHeadless(AuhalDriverConfig{.force_stereo = false, .headless_only = true}));
    std::array<std::vector<float>, 5> planes;
    std::array<float*, 5> plane_ptrs{};
    for (std::size_t ch = 0U; ch < 5U; ++ch) {
      planes[ch].assign(out_frames + canary_count, guard_canary);
      plane_ptrs[ch] = planes[ch].data();
    }
    CHECK_FALSE(driver.InvokeRenderCallbackForTest(plane_ptrs.data(), 5U, 1U, out_frames));
    for (std::uint32_t i = 4U; i < out_frames; ++i) {
      CHECK(planes[0U][i] == Catch::Approx(0.6F * norm).margin(1e-4F));
      CHECK(planes[1U][i] == Catch::Approx(0.2F * norm).margin(1e-4F));
      CHECK(planes[2U][i] == 0.0F);
      CHECK(planes[3U][i] == 0.0F);
      CHECK(planes[4U][i] == 0.0F);
    }
    for (std::size_t ch = 0U; ch < 5U; ++ch) {
      for (std::size_t c = 0U; c < canary_count; ++c) {
        CHECK(planes[ch][out_frames + c] == guard_canary);
      }
    }
    driver.Stop();
  }
}

// ============================================================================
// CRIT-20 & HIGH-14(2) & HIGH-12(1): XAudioBridge Shutdown race, multi-client mixdown, RT workgroup
// ============================================================================

TEST_CASE("XAudioBridge SubmitFrame and SubmitHostFrame racing Shutdown is UAF-free (CRIT-20)",
          "[apu][hardening]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));
  const std::uint32_t samples_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(samples_va != 0U);
  StoreGuestPlanarFrame(mem, samples_va, 0.25F);

  const AudioFrame host_frame = MakeConstantChannelFrame(0.1F, 0.1F, 0.0F, 0.0F, 0.0F, 0.0F);

  for (int iter = 0; iter < 40; ++iter) {
    auto ring = std::make_unique<SpscAudioRingBuffer>(8U);
    XAudioBridge bridge;
    REQUIRE(bridge.Initialize(&mem, ring.get(), nullptr,
                              XAudioBridgeConfig{.enable_pump_thread = false}));
    std::uint32_t client_idx = 0xFFU;
    REQUIRE(bridge.RegisterClient({}, 0U, &client_idx));

    std::atomic<bool> start_race{false};
    std::atomic<bool> stop_workers{false};

    std::thread submitter_guest([&]() {
      while (!start_race.load(std::memory_order_acquire)) {
      }
      while (!stop_workers.load(std::memory_order_acquire)) {
        (void)bridge.SubmitFrame(client_idx, samples_va);
      }
    });

    std::thread submitter_host([&]() {
      while (!start_race.load(std::memory_order_acquire)) {
      }
      while (!stop_workers.load(std::memory_order_acquire)) {
        (void)bridge.SubmitHostFrame(host_frame);
      }
    });

    start_race.store(true, std::memory_order_release);
    std::this_thread::yield();

    // Shutdown MUST synchronize with producer_mutex_ before ring is destroyed right below!
    bridge.Shutdown();
    ring.reset();

    // Let workers hammer SubmitFrame/SubmitHostFrame against the torn-down bridge briefly.
    std::this_thread::yield();
    stop_workers.store(true, std::memory_order_release);
    submitter_guest.join();
    submitter_host.join();

    CHECK_FALSE(bridge.SubmitFrame(client_idx, samples_va));
    CHECK_FALSE(bridge.SubmitHostFrame(host_frame));
  }
}

TEST_CASE(
    "XAudioBridge mixes multiple active clients into one 256-sample frame per quantum "
    "(HIGH-14) and stays out of hardware RT workgroup (HIGH-12)",
    "[apu][hardening]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));
  const std::uint32_t buf_c0 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t buf_c1 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(buf_c0 != 0U);
  REQUIRE(buf_c1 != 0U);
  StoreGuestPlanarFrame(mem, buf_c0, 0.30F);
  StoreGuestPlanarFrame(mem, buf_c1, 0.45F);

  AuhalAudioConfig cfg{};
  cfg.headless_mode = true;
  cfg.enable_pump_thread = false;
  cfg.enable_xma_worker = false;
  cfg.respect_cvars = false;
  cfg.max_queued_frames = 4U;

  AuhalAudioSystem apu(cfg);
  REQUIRE(apu.Initialize(&mem));

  std::uint32_t c0 = 0xFFU;
  std::uint32_t c1 = 0xFFU;
  REQUIRE(apu.RegisterClient([&](std::uint32_t) { CHECK(apu.SubmitFrame(c0, buf_c0)); }, 0U, &c0));
  REQUIRE(apu.RegisterClient([&](std::uint32_t) { CHECK(apu.SubmitFrame(c1, buf_c1)); }, 0U, &c1));

  // One quantum with 2 active clients must push EXACTLY 1 mixed 256-sample frame (not 2!).
  apu.PumpOnce();
  CHECK(apu.ring_buffer().QueuedFrames() == 1U);
  CHECK(apu.ring_buffer().pushed_frames() == 1U);
  CHECK(apu.ring_buffer().overruns() == 0U);

  AudioFrame popped{};
  REQUIRE(apu.ring_buffer().TryPop(&popped));
  CHECK(popped.ChannelData(0U)[0U] == Catch::Approx(0.75F).margin(1e-4F));
  CHECK(popped.ChannelData(1U)[255U] == Catch::Approx(0.75F).margin(1e-4F));

  // Direct/async submission without PumpOnce also mixes active clients into one frame.
  CHECK(apu.SubmitFrame(c0, buf_c0));
  CHECK(apu.ring_buffer().QueuedFrames() == 0U);
  CHECK(apu.SubmitFrame(c1, buf_c1));
  CHECK(apu.ring_buffer().QueuedFrames() == 1U);
  REQUIRE(apu.ring_buffer().TryPop(&popped));
  CHECK(popped.ChannelData(0U)[128U] == Catch::Approx(0.75F).margin(1e-4F));

  // PumpThreadMain must stay out of hardware RT workgroup (HIGH-12).
  CHECK_FALSE(apu.xaudio_bridge().IsWorkgroupJoined());
  apu.Shutdown();
}

// ============================================================================
// HIGH-13, HIGH-14(1), MED-05(c): XMA selective writeback, range validation, HW lock, cross-buf
// loop
// ============================================================================

TEST_CASE(
    "XmaContext preserves words 10..15 and guest fields, validates guest ranges, and "
    "honors hardware lock (HIGH-13, MED-05)",
    "[apu][hardening]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t ctx_guest = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf0 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_buf = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_guest != 0U);
  REQUIRE(in_buf0 != 0U);
  REQUIRE(out_buf != 0U);

  // Build valid 1-frame packet.
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
  xello::base::StoreBigEndian<std::uint32_t>(
      pkt.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                      .frame_count = 1U,
                      .frame_offset_in_bits = 0U,
                      .packet_metadata = 1U,
                      .packet_skip_count = xello::apu::xma_packet_skip_eos,
                  }));
  const BitWriter f0 = MakeValidXma2MonoFrame(false);
  for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
    WriteBitToPacket(pkt, xello::apu::xma_packet_header_bits + b, f0.ReadBit(b));
  }
  WriteBitsToPacket(pkt, xello::apu::xma_packet_header_bits + f0.bit_count(), 0x7FFFU, 15U);
  mem.CopyToGuest(in_buf0, pkt.data(), pkt.size());

  // Pre-fill words 10..15 with distinctive guest-owned sentinel patterns.
  for (std::uint32_t w = 10U; w < xello::apu::xma_context_word_count; ++w) {
    mem.Write<std::uint32_t>(ctx_guest + (w * 4U), 0xCAFE0000U | w);
  }

  XmaContextData ctx_data{};
  ctx_data.input_buffer_0_ptr = in_buf0;
  ctx_data.input_buffer_0_packet_count = 1U;
  ctx_data.input_buffer_0_valid = true;
  ctx_data.output_buffer_ptr = out_buf;
  ctx_data.output_buffer_block_count = 16U;
  ctx_data.output_buffer_read_offset = 7U;
  ctx_data.output_buffer_valid = true;
  ctx_data.subframe_decode_count = 8U;
  ctx_data.sample_rate = 3U;
  ctx_data.StoreToGuest(mem, ctx_guest);

  // StoreToGuest itself must not clobber words 10..15.
  for (std::uint32_t w = 10U; w < xello::apu::xma_context_word_count; ++w) {
    CHECK(mem.Read<std::uint32_t>(ctx_guest + (w * 4U)) == (0xCAFE0000U | w));
  }

  XmaDecoder decoder;
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
  REQUIRE(decoder.BindContextGuestPtr(0U, ctx_guest));
  REQUIRE(decoder.EnableContext(0U));

  // Hardware lock via retail LE MMIO 0x7FEA1A40 (Context0Lock) prevents Work()/TickOnce().
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_lock_mask_base,
                           std::byteswap(1U << 0U));
  CHECK(decoder.context(0U)->is_locked());
  CHECK_FALSE(decoder.context(0U)->is_enabled());
  const std::uint32_t cur_ctx_le = std::byteswap(mem.Read<std::uint32_t>(
      xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_current_context));
  CHECK((cur_ctx_le & 0x200U) == 0U);
  CHECK_FALSE(decoder.ProcessContext(0U).did_work);
  CHECK(decoder.TickOnce() == 0U);

  // Unlock & kick via retail LE MMIO 0x7FEA1940 (Context0Kick) resumes decoding cleanly.
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base,
                           std::byteswap(1U << 0U));
  CHECK_FALSE(decoder.context(0U)->is_locked());
  CHECK(decoder.context(0U)->is_enabled());
  const auto res = decoder.ProcessContext(0U);
  CHECK(res.did_work);
  CHECK(res.frames_decoded == 1U);

  // Words 10..15 and guest-owned output_buffer_read_offset (Word 9) must remain untouched.
  for (std::uint32_t w = 10U; w < xello::apu::xma_context_word_count; ++w) {
    CHECK(mem.Read<std::uint32_t>(ctx_guest + (w * 4U)) == (0xCAFE0000U | w));
  }
  CHECK(XmaContextData::LoadFromGuest(mem, ctx_guest).output_buffer_read_offset == 7U);

  // Unmapped input & output guest pointers must fail cleanly with kInvalidBuffer (zero SIGSEGV).
  XmaContextData bad_in{};
  bad_in.input_buffer_0_ptr = 0x12340000U;  // Unmapped virtual address
  bad_in.input_buffer_0_packet_count = 1U;
  bad_in.input_buffer_0_valid = true;
  bad_in.output_buffer_ptr = out_buf;
  bad_in.output_buffer_block_count = 8U;
  bad_in.output_buffer_valid = true;
  bad_in.subframe_decode_count = 4U;
  bad_in.StoreToGuest(mem, ctx_guest);

  const auto bad_in_res = decoder.ProcessContext(0U);
  CHECK_FALSE(bad_in_res.did_work);
  const auto after_bad_in = XmaContextData::LoadFromGuest(mem, ctx_guest);
  CHECK(after_bad_in.error_status == static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer));
  CHECK_FALSE(after_bad_in.input_buffer_0_valid);

  XmaContextData bad_out{};
  bad_out.input_buffer_0_ptr = in_buf0;
  bad_out.input_buffer_0_packet_count = 1U;
  bad_out.input_buffer_0_valid = true;
  bad_out.output_buffer_ptr = 0x12345000U;  // Unmapped virtual address
  bad_out.output_buffer_block_count = 8U;
  bad_out.output_buffer_valid = true;
  bad_out.subframe_decode_count = 4U;
  bad_out.StoreToGuest(mem, ctx_guest);

  (void)decoder.ProcessContext(0U);
  const auto after_bad_out = XmaContextData::LoadFromGuest(mem, ctx_guest);
  CHECK(after_bad_out.error_status == static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer));
  CHECK_FALSE(after_bad_out.output_buffer_valid);

  // Shutdown unregisters 0x7FEA0000 MMIO cleanly (MED-05).
  decoder.Shutdown();
  CHECK_FALSE(decoder.IsMmioRegistered());
  CHECK_FALSE(mem.mmio_registry().IsMmioAddress(xello::apu::xma_mmio_base_addr));
}

TEST_CASE("XmaContext handles cross-buffer loop wrap and restarts in loop_start buffer (HIGH-14)",
          "[apu][hardening]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t in_buf0 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf1 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(in_buf0 != 0U);
  REQUIRE(in_buf1 != 0U);

  // Case A: Frame straddling input_buffer_0 -> input_buffer_1 crosses loop_end.
  // buf0 starts a 31-bit frame at bit 16368 (16 bits in buf0 + 15 bits in buf1).
  // loop_start = 16368 (in buf0), loop_end = 16368, loop_count = 2.
  {
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt0{};
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt1{};
    constexpr std::uint32_t straddle_bit = xello::apu::xma_packet_size_bits - 16U;  // 16368
    xello::base::StoreBigEndian<std::uint32_t>(
        pkt0.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                         .frame_count = 1U,
                         .frame_offset_in_bits = static_cast<std::uint16_t>(
                             straddle_bit - xello::apu::xma_packet_header_bits),
                         .packet_metadata = 1U,
                         .packet_skip_count = 0U,
                     }));
    xello::base::StoreBigEndian<std::uint32_t>(
        pkt1.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                         .frame_count = 1U,
                         .frame_offset_in_bits = 15U,
                         .packet_metadata = 1U,
                         .packet_skip_count = xello::apu::xma_packet_skip_eos,
                     }));

    const BitWriter f_straddle = MakeValidXma2MonoFrame(false);
    for (std::uint32_t b = 0U; b < 16U; ++b) {
      WriteBitToPacket(pkt0, straddle_bit + b, f_straddle.ReadBit(b));
    }
    for (std::uint32_t b = 16U; b < 31U; ++b) {
      WriteBitToPacket(pkt1, xello::apu::xma_packet_header_bits + (b - 16U), f_straddle.ReadBit(b));
    }
    // Follow-up frame in buf1 after the straddling continuation tail.
    const BitWriter f_after = MakeValidXma2MonoFrame(false);
    const std::uint32_t after_start = xello::apu::xma_packet_header_bits + 15U;
    for (std::uint32_t b = 0U; b < f_after.bit_count(); ++b) {
      WriteBitToPacket(pkt1, after_start + b, f_after.ReadBit(b));
    }
    WriteBitsToPacket(pkt1, after_start + f_after.bit_count(), 0x7FFFU, 15U);

    mem.CopyToGuest(in_buf0, pkt0.data(), pkt0.size());
    mem.CopyToGuest(in_buf1, pkt1.data(), pkt1.size());

    XmaContextData d{};
    d.input_buffer_0_ptr = in_buf0;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.input_buffer_1_ptr = in_buf1;
    d.input_buffer_1_packet_count = 1U;
    d.input_buffer_1_valid = true;
    d.loop_start = straddle_bit;
    d.loop_end = straddle_bit;
    d.loop_count = 2U;

    std::optional<std::uint8_t> loop_buf;
    XmaContext::ExtractedFrame ext{};

    // First two extractions cross loop_end while straddling buf0 -> buf1 and restart in buf0.
    for (std::uint8_t expected_remaining : {std::uint8_t{1U}, std::uint8_t{0U}}) {
      REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext, &loop_buf));
      CHECK(ext.crossed_loop_end);
      CHECK(d.loop_count == expected_remaining);
      CHECK(d.current_buffer == 0U);
      CHECK(d.input_buffer_0_valid);
      CHECK(d.input_buffer_1_valid);
      CHECK(d.input_buffer_read_offset == straddle_bit);
    }

    // Final pass (loop_count == 0): straddles into buf1, invalidates buf0, continues in buf1.
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext, &loop_buf));
    CHECK_FALSE(ext.crossed_loop_end);
    CHECK_FALSE(d.input_buffer_0_valid);
    CHECK(d.current_buffer == 1U);
    CHECK(d.input_buffer_read_offset == after_start);

    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext, &loop_buf));
    CHECK(ext.bit_length == 31U);
  }

  // Case B: loop_start lives in buf0 (1 packet) and loop_end lives in buf1 (2 packets, pkt 1).
  // After crossing buf0 -> buf1 and hitting loop_end in buf1, decoder MUST restart in buf0!
  {
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> b0_pkt0{};
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> b1_pkt0{};
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> b1_pkt1{};

    xello::base::StoreBigEndian<std::uint32_t>(b0_pkt0.data(),
                                               xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                                                   .frame_count = 1U,
                                                   .frame_offset_in_bits = 0U,
                                                   .packet_metadata = 1U,
                                                   .packet_skip_count = 0U,
                                               }));
    xello::base::StoreBigEndian<std::uint32_t>(b1_pkt0.data(),
                                               xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                                                   .frame_count = 1U,
                                                   .frame_offset_in_bits = 0U,
                                                   .packet_metadata = 1U,
                                                   .packet_skip_count = 0U,
                                               }));
    xello::base::StoreBigEndian<std::uint32_t>(
        b1_pkt1.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                            .frame_count = 1U,
                            .frame_offset_in_bits = 0U,
                            .packet_metadata = 1U,
                            .packet_skip_count = xello::apu::xma_packet_skip_eos,
                        }));

    const BitWriter f = MakeValidXma2MonoFrame(false);
    for (auto* pkt : {&b0_pkt0, &b1_pkt0, &b1_pkt1}) {
      for (std::uint32_t b = 0U; b < f.bit_count(); ++b) {
        WriteBitToPacket(*pkt, xello::apu::xma_packet_header_bits + b, f.ReadBit(b));
      }
      WriteBitsToPacket(*pkt, xello::apu::xma_packet_header_bits + f.bit_count(), 0x7FFFU, 15U);
    }

    mem.CopyToGuest(in_buf0, b0_pkt0.data(), b0_pkt0.size());
    mem.CopyToGuest(in_buf1, b1_pkt0.data(), b1_pkt0.size());
    mem.CopyToGuest(in_buf1 + xello::apu::xma_packet_size_bytes, b1_pkt1.data(), b1_pkt1.size());

    const std::uint32_t loop_end_in_b1_pkt1 =
        xello::apu::xma_packet_size_bits + xello::apu::xma_packet_header_bits;

    XmaContextData d{};
    d.input_buffer_0_ptr = in_buf0;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.input_buffer_1_ptr = in_buf1;
    d.input_buffer_1_packet_count = 2U;
    d.input_buffer_1_valid = true;
    d.loop_start = xello::apu::xma_packet_header_bits;  // bit 32 in buf0
    d.loop_end = loop_end_in_b1_pkt1;                   // pkt 1 of buf1
    d.loop_count = 1U;

    std::optional<std::uint8_t> loop_buf;
    XmaContext::ExtractedFrame ext{};

    // Frame 0 in buf0.
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext, &loop_buf));
    CHECK_FALSE(ext.crossed_loop_end);
    CHECK(d.current_buffer == 0U);

    // Frame 1 advances from buf0 -> buf1 pkt0 while preserving buf0 as loop_start buffer.
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext, &loop_buf));
    CHECK_FALSE(ext.crossed_loop_end);
    CHECK(d.current_buffer == 1U);
    CHECK(d.input_buffer_0_valid);

    // Frame 2 in buf1 pkt1 hits loop_end -> MUST restart in buf0 at loop_start!
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext, &loop_buf));
    CHECK(ext.crossed_loop_end);
    CHECK(d.loop_count == 0U);
    CHECK(d.current_buffer == 0U);
    CHECK(d.input_buffer_0_valid);
    CHECK(d.input_buffer_read_offset == xello::apu::xma_packet_header_bits);
  }
}

TEST_CASE(
    "Sprint11: XAudioBridge bounded queue depth (apu.max_queued_frames) under rapid cutscene "
    "start/stop churn and mid-quantum slot reuse",
    "[apu][hardening][sprint11]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));
  const std::uint32_t buf_a = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t buf_b = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(buf_a != 0U);
  REQUIRE(buf_b != 0U);
  StoreGuestPlanarFrame(mem, buf_a, 0.25F);
  StoreGuestPlanarFrame(mem, buf_b, 0.35F);

  // 1. Mid-quantum UnregisterClient -> immediate RegisterClient reusing the exact same slot 0
  //    MUST mix cleanly without premature double-flush or lost samples.
  {
    AuhalAudioConfig cfg{};
    cfg.headless_mode = true;
    cfg.enable_pump_thread = false;
    cfg.enable_xma_worker = false;
    cfg.respect_cvars = false;
    cfg.max_queued_frames = 4U;

    AuhalAudioSystem apu(cfg);
    REQUIRE(apu.Initialize(&mem));

    std::uint32_t c0 = 0xFFU;
    std::uint32_t c1 = 0xFFU;
    std::uint32_t replacement = 0xFFU;
    REQUIRE(apu.RegisterClient(
        [&](std::uint32_t) {
          REQUIRE(apu.SubmitFrame(c0, buf_a));
          // Cutscene stops old client 0 and immediately registers replacement into slot 0 inside
          // the active PumpOnce quantum!
          REQUIRE(apu.UnregisterClient(c0));
          REQUIRE(apu.RegisterClient({}, 0U, &replacement));
          CHECK(replacement == 0U);
          REQUIRE(apu.SubmitFrame(replacement, buf_b));
        },
        0U, &c0));
    REQUIRE(
        apu.RegisterClient([&](std::uint32_t) { REQUIRE(apu.SubmitFrame(c1, buf_a)); }, 0U, &c1));

    apu.PumpOnce();
    // All submissions inside one PumpOnce quantum must coalesce into EXACTLY 1 mixed frame!
    CHECK(apu.ring_buffer().QueuedFrames() == 1U);
    CHECK(apu.ring_buffer().overruns() == 0U);

    AudioFrame popped{};
    REQUIRE(apu.ring_buffer().TryPop(&popped));
    // 0.25 (old c0) + 0.35 (replacement c0) + 0.25 (c1) = 0.85F!
    CHECK(popped.ChannelData(0U)[0U] == Catch::Approx(0.85F).margin(1e-4F));
    apu.Shutdown();
  }

  // 2. Strict apu.max_queued_frames cap enforcement across 2 / 4 / 8 caps + dynamic resize +
  //    concurrent cutscene register/unregister/submit churn racing a live pump thread!
  for (const std::uint32_t cap : {2U, 4U, 8U}) {
    AuhalAudioConfig cfg{};
    cfg.headless_mode = true;
    cfg.enable_pump_thread = false;
    cfg.enable_xma_worker = false;
    cfg.respect_cvars = false;
    cfg.max_queued_frames = cap;

    AuhalAudioSystem apu(cfg);
    REQUIRE(apu.Initialize(&mem));
    REQUIRE(apu.ring_buffer().max_queued_frames() == cap);

    std::uint32_t c = 0xFFU;
    REQUIRE(apu.RegisterClient([&](std::uint32_t) { (void)apu.SubmitFrame(c, buf_a); }, 0U, &c));

    // Burst-submit 3x cap frames without draining -> QueuedFrames MUST NEVER exceed cap!
    for (std::uint32_t i = 0U; i < cap * 3U; ++i) {
      apu.PumpOnce();
      CHECK(apu.ring_buffer().QueuedFrames() <= cap);
    }
    CHECK(apu.ring_buffer().QueuedFrames() == cap);
    CHECK(apu.ring_buffer().overruns() == cap * 2U);

    // Dynamically lower max_queued_frames below current queued count -> extra pushes stay blocked
    // cleanly until consumer drains below the new cap.
    const std::uint32_t lower_cap = 1U;
    apu.SetMaxQueuedFrames(lower_cap);
    const std::uint64_t overruns_before = apu.ring_buffer().overruns();
    apu.PumpOnce();
    CHECK(apu.ring_buffer().overruns() == overruns_before + 1U);
    CHECK(apu.ring_buffer().QueuedFrames() == cap);

    AudioFrame tmp{};
    while (apu.ring_buffer().TryPop(&tmp)) {
    }
    CHECK(apu.ring_buffer().QueuedFrames() == 0U);
    apu.PumpOnce();
    apu.PumpOnce();
    CHECK(apu.ring_buffer().QueuedFrames() == lower_cap);

    apu.Shutdown();
  }

  // 3. Multi-threaded cutscene churn with live pump thread + RT consumer under strict cap = 4.
  {
    AuhalAudioConfig cfg{};
    cfg.headless_mode = true;
    cfg.force_stereo = true;
    cfg.enable_pump_thread = true;
    cfg.enable_xma_worker = false;
    cfg.frame_interval_us = 1000U;
    cfg.respect_cvars = false;
    cfg.max_queued_frames = 4U;

    AuhalAudioSystem apu(cfg);
    REQUIRE(apu.Initialize(&mem));
    REQUIRE(apu.driver().output_channels() == 2U);

    std::atomic<bool> stop_churn{false};
    std::atomic<bool> cap_violated{false};
    std::atomic<std::uint32_t> slot0_idx{0xFFU};
    std::atomic<std::uint32_t> slot1_idx{0xFFU};
    std::thread churn_thread([&]() {
      for (int iter = 0; iter < 60 && !stop_churn.load(std::memory_order_acquire); ++iter) {
        std::uint32_t idx0 = 0xFFU;
        std::uint32_t idx1 = 0xFFU;
        if (apu.RegisterClient(
                [&apu, &slot0_idx, buf_a](std::uint32_t) {
                  const std::uint32_t id = slot0_idx.load(std::memory_order_acquire);
                  if (id < xello::apu::max_audio_clients) {
                    (void)apu.SubmitFrame(id, buf_a);
                  }
                },
                0U, &idx0)) {
          slot0_idx.store(idx0, std::memory_order_release);
          (void)apu.SubmitFrame(idx0, buf_a);
        }
        if (apu.RegisterClient(
                [&apu, &slot1_idx, buf_b](std::uint32_t) {
                  const std::uint32_t id = slot1_idx.load(std::memory_order_acquire);
                  if (id < xello::apu::max_audio_clients) {
                    (void)apu.SubmitFrame(id, buf_b);
                  }
                },
                0U, &idx1)) {
          slot1_idx.store(idx1, std::memory_order_release);
          (void)apu.SubmitFrame(idx1, buf_b);
        }
        if (apu.ring_buffer().QueuedFrames() > 4U) {
          cap_violated.store(true, std::memory_order_release);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (idx0 != 0xFFU) {
          slot0_idx.store(0xFFU, std::memory_order_release);
          (void)apu.UnregisterClient(idx0);
        }
        if (idx1 != 0xFFU) {
          slot1_idx.store(0xFFU, std::memory_order_release);
          (void)apu.UnregisterClient(idx1);
        }
      }
    });

    std::array<float, xello::apu::xaudio_frame_samples * 2U> rt_out{};
    for (int i = 0; i < 40; ++i) {
      CHECK(apu.ring_buffer().QueuedFrames() <= 4U);
      apu.driver().RenderForTest(rt_out.data(), xello::apu::xaudio_frame_samples);
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }

    stop_churn.store(true, std::memory_order_release);
    churn_thread.join();
    CHECK_FALSE(cap_violated.load(std::memory_order_acquire));
    CHECK(apu.ring_buffer().QueuedFrames() <= 4U);
    apu.Shutdown();
  }
}

TEST_CASE(
    "Sprint13 [P1-APU-04]: XAudioBridge PumpThreadMain 25 ms HW stall fallback, hot-swap rebase, "
    "and WorkgroupJoinToken lifecycle",
    "[apu][hardening][sprint13]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  SpscAudioRingBuffer ring(4U);
  AuhalDriver driver(&ring);
  REQUIRE(driver.StartHeadless(AuhalDriverConfig{.force_stereo = true, .headless_only = true}));

  // Simulate live hardware mode with a stalled DAC counter (frames_rendered == 0).
  driver.ConfigureSimulatedHardwareForTest(/*live_hw_mode=*/true, /*initial_frames=*/0U);

  XAudioBridge bridge;
  REQUIRE(bridge.Initialize(&mem, &ring, &driver,
                            XAudioBridgeConfig{
                                .enable_pump_thread = true,
                                .frame_interval_us = 5333U,
                            }));

  std::atomic<std::uint32_t> callbacks{0U};
  std::uint32_t client_idx = 0xFFU;
  REQUIRE(bridge.RegisterClient(
      [&](std::uint32_t) { callbacks.fetch_add(1U, std::memory_order_acq_rel); }, 0x82001000U,
      &client_idx));

  // Even with frames_rendered stuck at 0, PumpThreadMain MUST time out after ~25 ms and fall back
  // to steady_clock pacing so guest XAudio2 callbacks keep firing.
  const auto stall_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(400);
  while (callbacks.load(std::memory_order_acquire) < 4U &&
         std::chrono::steady_clock::now() < stall_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const std::uint32_t after_stall = callbacks.load(std::memory_order_acquire);
  CHECK(after_stall >= 4U);

  // Now simulate hardware hot-swap (device_epoch bump) & live counter advancing: PumpThreadMain
  // MUST rebase next_hw_sample cleanly and continue pumping without stalling or bursting.
  driver.BumpDeviceEpochForTest();
  driver.AdvanceSimulatedFramesRenderedForTest(256U);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  driver.AdvanceSimulatedFramesRenderedForTest(256U);
  std::this_thread::sleep_for(std::chrono::milliseconds(10));
  driver.AdvanceSimulatedFramesRenderedForTest(256U);
  const auto resume_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(200);
  while (callbacks.load(std::memory_order_acquire) < after_stall + 2U &&
         std::chrono::steady_clock::now() < resume_deadline) {
    driver.AdvanceSimulatedFramesRenderedForTest(256U);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  CHECK(callbacks.load(std::memory_order_acquire) >= after_stall + 2U);

  // Verify WorkgroupJoinToken safe join/leave across Stop() if host has an audio workgroup.
  bridge.Shutdown();
  driver.Stop();

  AuhalDriver live_drv(&ring);
  if (live_drv.Start(AuhalDriverConfig{.force_stereo = true, .headless_only = false}) &&
      live_drv.HasDeviceWorkgroup()) {
    xello::apu::WorkgroupJoinToken tok{};
    if (live_drv.JoinDeviceWorkgroup(&tok)) {
      CHECK(tok.joined);
      CHECK(tok.workgroup != nullptr);
      // Stopping driver destroys driver's reference to device_workgroup_, while tok retains its
      // own os_workgroup_t reference so LeaveDeviceWorkgroup leaves & releases cleanly!
      live_drv.Stop();
      live_drv.LeaveDeviceWorkgroup(&tok);
      CHECK_FALSE(tok.joined);
      CHECK(tok.workgroup == nullptr);
    }
  }
  live_drv.Stop();
}
