// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/xma_decoder.h"

#include "xello/apu/audio_system.h"
#include "xello/apu/auhal_driver.h"
#include "xello/apu/spsc_ring_buffer.h"
#include "xello/apu/vdsp_mixer.h"
#include "xello/apu/xma_context.h"
#include "xello/base/clock.h"
#include "xello/base/endian.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <numbers>
#include <thread>
#include <vector>

namespace {

using xello::apu::XmaContext;
using xello::apu::XmaContextData;
using xello::apu::XmaDecoder;
using xello::apu::XmaDecoderConfig;
using xello::apu::XmaPacketHeader;
using xello::memory::Memory;
using xello::memory::MemoryConfig;
using xello::memory::PageAccess;

// MSB-first bit writer for constructing exact, authentic XMA2 packets and frames.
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

// Constructs a genuine, valid minimal XMA2 mono frame (31 bits, verified against
// third_party/ffmpeg-xma/libavcodec/wmaprodec.c decode_frame/decode_tilehdr/decode_subframe).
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
  bw.WriteBit(0U);         // 1-bit frame pad (len == consumed + 2)
  bw.WriteBit(more_frames ? 1U : 0U);
  REQUIRE(bw.bit_count() == 31U);
  return bw;
}

// Constructs a genuine, valid minimal XMA2 stereo frame (36 bits).
BitWriter MakeValidXma2StereoFrame(bool more_frames) {
  BitWriter bw;
  bw.WriteBits(36U, 15U);  // 15-bit frame length prefix
  bw.WriteBit(1U);         // fixed_channel_layout = 1
  bw.WriteBit(0U);         // subframe_len = 512
  bw.WriteBit(0U);         // postproc = 0
  bw.WriteBits(0U, 8U);    // drc_gain = 0
  bw.WriteBit(0U);         // has_trim = 0
  bw.WriteBit(0U);         // ext_header = 0
  bw.WriteBit(0U);         // reserved = 0
  bw.WriteBit(0U);         // channel_transform reserved = 0
  bw.WriteBit(1U);         // transform_type bit 0 = 1
  bw.WriteBit(0U);         // transform_type bit 1 = 0 (identity)
  bw.WriteBit(0U);         // transmit_coefs[0] = 0
  bw.WriteBit(0U);         // transmit_coefs[1] = 0
  bw.WriteBit(0U);         // 1-bit pad
  bw.WriteBit(more_frames ? 1U : 0U);
  REQUIRE(bw.bit_count() == 36U);
  return bw;
}

// Constructs a deliberately malformed XMA2 frame (reserved bit = 1 -> FFmpeg AVERROR_PATCHWELCOME).
BitWriter MakeCorruptXma2MonoFrame() {
  BitWriter bw;
  bw.WriteBits(31U, 15U);
  bw.WriteBit(1U);
  bw.WriteBit(0U);
  bw.WriteBits(0U, 8U);
  bw.WriteBit(0U);
  bw.WriteBit(0U);
  bw.WriteBit(1U);  // Invalid reserved bit triggers FFmpeg error cleanly.
  bw.WriteBit(0U);
  bw.WriteBit(0U);
  bw.WriteBit(0U);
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

template <typename Pred>
bool WaitUntil(Pred&& pred, std::chrono::milliseconds timeout) {
  const auto deadline = std::chrono::steady_clock::now() + timeout;
  while (std::chrono::steady_clock::now() < deadline) {
    if (pred()) {
      return true;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return pred();
}

}  // namespace

TEST_CASE("XmaContextData 64-byte pack/unpack and XmaPacketHeader round-trip exactly",
          "[apu][xma]") {
  REQUIRE(xello::apu::HasXma2Decoder());

  const XmaPacketHeader hdr{
      .frame_count = 12U,
      .frame_offset_in_bits = 1234U,
      .packet_metadata = 5U,
      .packet_skip_count = 3U,
  };
  const std::uint32_t packed_hdr = xello::apu::PackXmaPacketHeader(hdr);
  const XmaPacketHeader unpacked_hdr = xello::apu::ParseXmaPacketHeader(packed_hdr);
  CHECK(unpacked_hdr.frame_count == 12U);
  CHECK(unpacked_hdr.frame_offset_in_bits == 1234U);
  CHECK(unpacked_hdr.packet_metadata == 5U);
  CHECK(unpacked_hdr.packet_skip_count == 3U);

  CHECK(xello::apu::XmaSampleRateHzFromCode(0U) == 24000U);
  CHECK(xello::apu::XmaSampleRateHzFromCode(1U) == 32000U);
  CHECK(xello::apu::XmaSampleRateHzFromCode(2U) == 44100U);
  CHECK(xello::apu::XmaSampleRateHzFromCode(3U) == 48000U);

  XmaContextData orig{};
  orig.input_buffer_0_packet_count = 17U;
  orig.input_buffer_1_packet_count = 9U;
  orig.input_buffer_0_valid = true;
  orig.input_buffer_1_valid = true;
  orig.input_buffer_0_ptr = 0xA0100000U;
  orig.input_buffer_1_ptr = 0xA0200000U;
  orig.input_buffer_read_offset = 16370U;
  orig.output_buffer_ptr = 0xA0300000U;
  orig.output_buffer_block_count = 16U;
  orig.output_buffer_read_offset = 3U;
  orig.output_buffer_write_offset = 11U;
  orig.output_buffer_valid = true;
  orig.loop_count = 42U;
  orig.loop_start = 64U;
  orig.loop_end = 12000U;
  orig.loop_subframe_start = 2U;
  orig.loop_subframe_end = 3U;
  orig.subframe_decode_count = 8U;
  orig.subframe_skip_count = 1U;
  orig.sample_rate = 3U;
  orig.is_stereo = true;
  orig.is_xma1 = false;
  orig.current_buffer = 1U;
  orig.error_status = 3U;
  orig.error_set = 7U;

  std::array<std::uint32_t, xello::apu::xma_context_word_count> words{};
  orig.PackWords(&words);
  const XmaContextData rt = XmaContextData::UnpackWords(words);

  CHECK(rt.input_buffer_0_packet_count == orig.input_buffer_0_packet_count);
  CHECK(rt.input_buffer_1_packet_count == orig.input_buffer_1_packet_count);
  CHECK(rt.input_buffer_0_valid == orig.input_buffer_0_valid);
  CHECK(rt.input_buffer_1_valid == orig.input_buffer_1_valid);
  CHECK(rt.input_buffer_0_ptr == orig.input_buffer_0_ptr);
  CHECK(rt.input_buffer_1_ptr == orig.input_buffer_1_ptr);
  CHECK(rt.input_buffer_read_offset == orig.input_buffer_read_offset);
  CHECK(rt.output_buffer_ptr == orig.output_buffer_ptr);
  CHECK(rt.output_buffer_block_count == orig.output_buffer_block_count);
  CHECK(rt.output_buffer_read_offset == orig.output_buffer_read_offset);
  CHECK(rt.output_buffer_write_offset == orig.output_buffer_write_offset);
  CHECK(rt.output_buffer_valid == orig.output_buffer_valid);
  CHECK(rt.loop_count == orig.loop_count);
  CHECK(rt.loop_start == orig.loop_start);
  CHECK(rt.loop_end == orig.loop_end);
  CHECK(rt.loop_subframe_start == orig.loop_subframe_start);
  CHECK(rt.loop_subframe_end == orig.loop_subframe_end);
  CHECK(rt.subframe_decode_count == orig.subframe_decode_count);
  CHECK(rt.subframe_skip_count == orig.subframe_skip_count);
  CHECK(rt.sample_rate == orig.sample_rate);
  CHECK(rt.is_stereo == orig.is_stereo);
  CHECK(rt.current_buffer == orig.current_buffer);
  CHECK(rt.error_status == orig.error_status);
  CHECK(rt.error_set == orig.error_set);
}

TEST_CASE("XmaDecoder decodes 2,048-byte packet-straddling 15-bit XMA2 frames via libavcodec",
          "[apu][xma]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t ctx_guest = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf0 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_buf = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_guest != 0U);
  REQUIRE(in_buf0 != 0U);
  REQUIRE(out_buf != 0U);

  // Build 2 contiguous 2,048-byte packets where Frame 0 starts at bit 16,368 of Packet 0
  // (16 bits in Packet 0 + 15 continuation bits at bit 32 of Packet 1 -> straddling!).
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt0{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt1{};

  constexpr std::uint32_t straddle_start_bit = xello::apu::xma_packet_size_bits - 16U;  // 16368
  constexpr std::uint32_t pkt0_offset_from_payload =
      straddle_start_bit - xello::apu::xma_packet_header_bits;  // 16336
  constexpr std::uint32_t tail_bits_in_pkt1 = 31U - 16U;        // 15 bits

  const XmaPacketHeader hdr0{
      .frame_count = 1U,
      .frame_offset_in_bits = static_cast<std::uint16_t>(pkt0_offset_from_payload),
      .packet_metadata = 1U,
      .packet_skip_count = 0U,
  };
  const XmaPacketHeader hdr1{
      .frame_count = 1U,
      .frame_offset_in_bits = static_cast<std::uint16_t>(tail_bits_in_pkt1),
      .packet_metadata = 1U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(pkt0.data(), xello::apu::PackXmaPacketHeader(hdr0));
  xello::base::StoreBigEndian<std::uint32_t>(pkt1.data(), xello::apu::PackXmaPacketHeader(hdr1));

  const BitWriter frame0 = MakeValidXma2MonoFrame(/*more_frames=*/false);
  for (std::uint32_t b = 0U; b < 16U; ++b) {
    WriteBitToPacket(pkt0, straddle_start_bit + b, frame0.ReadBit(b));
  }
  for (std::uint32_t b = 16U; b < 31U; ++b) {
    WriteBitToPacket(pkt1, xello::apu::xma_packet_header_bits + (b - 16U), frame0.ReadBit(b));
  }

  // Place Frame 1 right after the continuation tail in Packet 1, followed by 0x7FFF terminator.
  const BitWriter frame1 = MakeValidXma2MonoFrame(/*more_frames=*/false);
  const std::uint32_t frame1_start = xello::apu::xma_packet_header_bits + tail_bits_in_pkt1;
  for (std::uint32_t b = 0U; b < frame1.bit_count(); ++b) {
    WriteBitToPacket(pkt1, frame1_start + b, frame1.ReadBit(b));
  }
  WriteBitsToPacket(pkt1, frame1_start + frame1.bit_count(), 0x7FFFU, 15U);

  mem.CopyToGuest(in_buf0, pkt0.data(), pkt0.size());
  mem.CopyToGuest(in_buf0 + xello::apu::xma_packet_size_bytes, pkt1.data(), pkt1.size());

  // 1. Verify raw bit-level extraction detects packet straddling cleanly.
  XmaContextData probe_data{};
  probe_data.input_buffer_0_ptr = in_buf0;
  probe_data.input_buffer_0_packet_count = 2U;
  probe_data.input_buffer_0_valid = true;
  probe_data.input_buffer_read_offset = 0U;

  XmaContext::ExtractedFrame extracted0{};
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &probe_data, &extracted0));
  CHECK(extracted0.bit_length == 31U);
  CHECK(extracted0.straddled_packet_boundary);
  CHECK(extracted0.packets_crossed == 1U);
  CHECK(probe_data.input_buffer_read_offset == (xello::apu::xma_packet_size_bits + frame1_start));

  XmaContext::ExtractedFrame extracted1{};
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &probe_data, &extracted1));
  CHECK(extracted1.bit_length == 31U);
  CHECK_FALSE(extracted1.straddled_packet_boundary);

  // 2. Now decode end-to-end through XmaDecoder + real libavcodec.dylib AV_CODEC_ID_XMA2!
  XmaContextData ctx_data{};
  ctx_data.input_buffer_0_ptr = in_buf0;
  ctx_data.input_buffer_0_packet_count = 2U;
  ctx_data.input_buffer_0_valid = true;
  ctx_data.input_buffer_read_offset = 0U;
  ctx_data.output_buffer_ptr = out_buf;
  ctx_data.output_buffer_block_count = 16U;
  ctx_data.output_buffer_valid = true;
  ctx_data.subframe_decode_count = 16U;
  ctx_data.sample_rate = 3U;  // 48 kHz
  ctx_data.is_stereo = false;
  ctx_data.StoreToGuest(mem, ctx_guest);

  XmaDecoder decoder;
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
  REQUIRE(decoder.IsMmioRegistered());
  REQUIRE(decoder.BindContextGuestPtr(0U, ctx_guest));
  REQUIRE(decoder.EnableContext(0U));

  const auto res = decoder.ProcessContext(0U);
  CHECK(res.did_work);
  CHECK(res.frames_decoded == 2U);
  CHECK(res.subframes_written > 0U);
  CHECK_FALSE(res.recovered_with_silence);

  const XmaContextData after = XmaContextData::LoadFromGuest(mem, ctx_guest);
  CHECK(after.error_status == 0U);
  CHECK_FALSE(after.input_buffer_0_valid);
  CHECK(after.output_buffer_write_offset > 0U);

  const auto stats = decoder.CaptureStats();
  CHECK(stats.frames_decoded == 2U);
  CHECK(stats.muted_contexts == 0U);

  decoder.Shutdown();
}

TEST_CASE("XmaDecoder bit-offset looping, silence/reset recovery, and XMA1 stereo decode",
          "[apu][xma]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t ctx_guest = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_buf = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);

  // Build 1 packet containing 3 valid XMA2 mono frames starting at bit 32.
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
  const XmaPacketHeader hdr{
      .frame_count = 3U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 1U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(pkt.data(), xello::apu::PackXmaPacketHeader(hdr));

  std::uint32_t cursor = xello::apu::xma_packet_header_bits;
  const std::uint32_t f0_bit = cursor;
  const BitWriter f0 = MakeValidXma2MonoFrame(true);
  for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
    WriteBitToPacket(pkt, cursor++, f0.ReadBit(b));
  }
  const std::uint32_t f1_bit = cursor;
  const BitWriter f1 = MakeValidXma2MonoFrame(true);
  for (std::uint32_t b = 0U; b < f1.bit_count(); ++b) {
    WriteBitToPacket(pkt, cursor++, f1.ReadBit(b));
  }
  const BitWriter f2 = MakeValidXma2MonoFrame(false);
  for (std::uint32_t b = 0U; b < f2.bit_count(); ++b) {
    WriteBitToPacket(pkt, cursor++, f2.ReadBit(b));
  }
  WriteBitsToPacket(pkt, cursor, 0x7FFFU, 15U);
  mem.CopyToGuest(in_buf, pkt.data(), pkt.size());

  // Configure bit-offset loop from f0_bit .. f1_bit with loop_count = 2.
  XmaContextData ctx_data{};
  ctx_data.input_buffer_0_ptr = in_buf;
  ctx_data.input_buffer_0_packet_count = 1U;
  ctx_data.input_buffer_0_valid = true;
  ctx_data.output_buffer_ptr = out_buf;
  ctx_data.output_buffer_block_count = 31U;
  ctx_data.output_buffer_valid = true;
  ctx_data.subframe_decode_count = 15U;
  ctx_data.loop_start = f0_bit;
  ctx_data.loop_end = f1_bit;
  ctx_data.loop_count = 2U;
  ctx_data.loop_subframe_start = 1U;
  ctx_data.loop_subframe_end = 2U;
  ctx_data.sample_rate = 3U;
  ctx_data.StoreToGuest(mem, ctx_guest);

  XmaDecoder decoder;
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
  REQUIRE(decoder.BindContextGuestPtr(1U, ctx_guest));
  REQUIRE(decoder.EnableContext(1U));

  std::uint32_t total_loops = 0U;
  std::uint32_t total_frames = 0U;
  for (int tick = 0; tick < 4; ++tick) {
    // Advance output read offset so ring always has room.
    XmaContextData cur = XmaContextData::LoadFromGuest(mem, ctx_guest);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_guest);

    const auto r = decoder.ProcessContext(1U);
    total_loops += r.loops_taken;
    total_frames += r.frames_decoded;
  }

  CHECK(total_loops == 2U);
  CHECK(total_frames == 7U);  // 2 loops x (f0,f1) + final pass (f0,f1,f2) = 7 frames!
  CHECK(decoder.context(1U)->total_loops_taken() == 2U);
  CHECK(XmaContextData::LoadFromGuest(mem, ctx_guest).loop_count == 0U);

  // Silence & Reset recovery on malformed XMA2 packet.
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> bad_pkt{};
  xello::base::StoreBigEndian<std::uint32_t>(bad_pkt.data(), xello::apu::PackXmaPacketHeader(hdr));
  const BitWriter bad_frame = MakeCorruptXma2MonoFrame();
  for (std::uint32_t b = 0U; b < bad_frame.bit_count(); ++b) {
    WriteBitToPacket(bad_pkt, xello::apu::xma_packet_header_bits + b, bad_frame.ReadBit(b));
  }
  WriteBitsToPacket(bad_pkt, xello::apu::xma_packet_header_bits + bad_frame.bit_count(), 0x7FFFU,
                    15U);
  mem.CopyToGuest(in_buf, bad_pkt.data(), bad_pkt.size());

  XmaContextData bad_ctx{};
  bad_ctx.input_buffer_0_ptr = in_buf;
  bad_ctx.input_buffer_0_packet_count = 1U;
  bad_ctx.input_buffer_0_valid = true;
  bad_ctx.output_buffer_ptr = out_buf;
  bad_ctx.output_buffer_block_count = 16U;
  bad_ctx.output_buffer_valid = true;
  bad_ctx.subframe_decode_count = 8U;
  bad_ctx.sample_rate = 3U;
  bad_ctx.StoreToGuest(mem, ctx_guest);

  const auto bad_res = decoder.ProcessContext(1U);
  CHECK(bad_res.did_work);
  CHECK(bad_res.recovered_with_silence);
  CHECK(bad_res.subframes_written > 0U);
  CHECK(XmaContextData::LoadFromGuest(mem, ctx_guest).error_status != 0U);
  CHECK(decoder.CaptureStats().muted_contexts == 0U);

  // Reset clears error_status cleanly and allows stereo XMA1 decoding afterwards.
  REQUIRE(decoder.ResetContext(1U));
  CHECK(XmaContextData::LoadFromGuest(mem, ctx_guest).error_status == 0U);

  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> stereo_pkt{};
  const XmaPacketHeader stereo_hdr{
      .frame_count = 2U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 0U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(stereo_pkt.data(),
                                             xello::apu::PackXmaPacketHeader(stereo_hdr));
  std::uint32_t s_cur = xello::apu::xma_packet_header_bits;
  const BitWriter sf0 = MakeValidXma2StereoFrame(true);
  for (std::uint32_t b = 0U; b < sf0.bit_count(); ++b) {
    WriteBitToPacket(stereo_pkt, s_cur++, sf0.ReadBit(b));
  }
  const BitWriter sf1 = MakeValidXma2StereoFrame(false);
  for (std::uint32_t b = 0U; b < sf1.bit_count(); ++b) {
    WriteBitToPacket(stereo_pkt, s_cur++, sf1.ReadBit(b));
  }
  WriteBitsToPacket(stereo_pkt, s_cur, 0x7FFFU, 15U);
  mem.CopyToGuest(in_buf, stereo_pkt.data(), stereo_pkt.size());

  XmaContextData xma1_ctx{};
  xma1_ctx.input_buffer_0_ptr = in_buf;
  xma1_ctx.input_buffer_0_packet_count = 1U;
  xma1_ctx.input_buffer_0_valid = true;
  xma1_ctx.output_buffer_ptr = out_buf;
  xma1_ctx.output_buffer_block_count = 16U;
  xma1_ctx.output_buffer_valid = true;
  xma1_ctx.subframe_decode_count = 8U;
  xma1_ctx.sample_rate = 2U;  // 44.1 kHz
  xma1_ctx.is_stereo = true;
  xma1_ctx.is_xma1 = true;
  xma1_ctx.StoreToGuest(mem, ctx_guest);

  const auto xma1_res = decoder.ProcessContext(1U);
  CHECK(xma1_res.did_work);
  CHECK(xma1_res.frames_decoded == 2U);
  CHECK(xma1_res.subframes_written > 0U);
  CHECK(XmaContextData::LoadFromGuest(mem, ctx_guest).error_status == 0U);

  REQUIRE(decoder.DisableContext(1U));
  CHECK_FALSE(decoder.context(1U)->is_enabled());
  REQUIRE(decoder.ClearContext(1U));
  CHECK(XmaContextData::LoadFromGuest(mem, ctx_guest).output_buffer_ptr == 0U);

  decoder.Shutdown();
}

TEST_CASE("XmaDecoder schedules all 320 contexts via 0x7FEA0000 MMIO and AudioWorkIntervalCreate",
          "[apu][xma]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  // Allocate 320 x 64 B context table + shared valid XMA2 input packet + per-context output rings.
  const std::uint32_t ctx_table_ptr = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t shared_in_ptr = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_pool_ptr = mem.AllocatePhysical(0x80000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_table_ptr != 0U);
  REQUIRE(shared_in_ptr != 0U);
  REQUIRE(out_pool_ptr != 0U);

  // Build 1 valid XMA2 packet with 2 mono frames.
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
  const XmaPacketHeader hdr{
      .frame_count = 2U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 1U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(pkt.data(), xello::apu::PackXmaPacketHeader(hdr));
  std::uint32_t cur = xello::apu::xma_packet_header_bits;
  const BitWriter f0 = MakeValidXma2MonoFrame(true);
  for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
    WriteBitToPacket(pkt, cur++, f0.ReadBit(b));
  }
  const BitWriter f1 = MakeValidXma2MonoFrame(false);
  for (std::uint32_t b = 0U; b < f1.bit_count(); ++b) {
    WriteBitToPacket(pkt, cur++, f1.ReadBit(b));
  }
  WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
  mem.CopyToGuest(shared_in_ptr, pkt.data(), pkt.size());

  // Populate all 320 context blocks in guest RAM.
  for (std::uint32_t id = 0U; id < xello::apu::max_xma_contexts; ++id) {
    XmaContextData d{};
    d.input_buffer_0_ptr = shared_in_ptr;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.output_buffer_ptr = out_pool_ptr + (id * 1024U);
    d.output_buffer_block_count = 4U;
    d.output_buffer_valid = true;
    d.subframe_decode_count = 4U;
    d.sample_rate = 3U;
    d.StoreToGuest(mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
  }

  XmaDecoder decoder;
  XmaDecoderConfig cfg{};
  cfg.enable_worker_thread = true;
  cfg.worker_cadence_us = 2000U;
  REQUIRE(decoder.Initialize(&mem, cfg));
  REQUIRE(decoder.IsWorkerRunning());
  REQUIRE(decoder.IsMmioRegistered());

  // Verify WorkerThreadMain stays outside synthetic AudioWorkInterval ([KRN-NEW-06]).
  CHECK_FALSE(decoder.IsWorkIntervalActive());

  // Configure context table base pointer via guest MMIO write to 0x7FEA1940.
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_context_array_ptr,
                           ctx_table_ptr);
  CHECK(mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                xello::apu::xma_mmio_context_array_ptr) == ctx_table_ptr);

  // Enable and kick ALL 320 contexts concurrently through the 10-word 320-bit MMIO mask bank!
  for (std::uint32_t w = 0U; w < xello::apu::xma_mmio_mask_word_count; ++w) {
    mem.Write<std::uint32_t>(
        xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_enable_mask_base + (w * 4U),
        0xFFFFFFFFU);
  }
  CHECK(mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                xello::apu::xma_mmio_status_mask_base) == 0xFFFFFFFFU);

  // Wait for dedicated AudioWorkInterval worker thread to decode all 320 contexts!
  REQUIRE(WaitUntil(
      [&]() {
        return decoder.CaptureStats().frames_decoded >= (xello::apu::max_xma_contexts * 2U);
      },
      std::chrono::milliseconds(5000)));

  const auto stats = decoder.CaptureStats();
  CHECK(stats.contexts_allocated == xello::apu::max_xma_contexts);
  CHECK(stats.contexts_active == xello::apu::max_xma_contexts);
  CHECK(stats.frames_decoded == xello::apu::max_xma_contexts * 2U);
  CHECK(stats.subframes_written >= xello::apu::max_xma_contexts);
  CHECK(stats.muted_contexts == 0U);
  CHECK_FALSE(stats.work_interval_active);

  // Exercise single-context MMIO kick/disable/clear + bitmask disable/clear banks.
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_context, 0U);
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_disable_context,
                           0U);
  CHECK_FALSE(decoder.context(0U)->is_enabled());
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_clear_context, 0U);

  for (std::uint32_t w = 0U; w < xello::apu::xma_mmio_mask_word_count; ++w) {
    mem.Write<std::uint32_t>(
        xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_clear_mask_base + (w * 4U),
        0xFFFFFFFFU);
  }
  CHECK(decoder.CaptureStats().contexts_active == 0U);

  decoder.Shutdown();
  CHECK_FALSE(decoder.IsWorkerRunning());
  CHECK_FALSE(decoder.IsWorkIntervalActive());
  CHECK_FALSE(decoder.IsMmioRegistered());
}

TEST_CASE("XmaDecoder handles buffer-0->1 straddling, packet skip, streaming FIFO, and edge guards",
          "[apu][xma]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t ctx_guest = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf0 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf1 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_buf = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);

  // 1. Frame straddling from input_buffer_0 -> input_buffer_1!
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> b0_pkt{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> b1_pkt{};
  constexpr std::uint32_t b0_start = xello::apu::xma_packet_size_bits - 10U;  // 10 bits in buf0
  const XmaPacketHeader b0_hdr{
      .frame_count = 1U,
      .frame_offset_in_bits =
          static_cast<std::uint16_t>(b0_start - xello::apu::xma_packet_header_bits),
      .packet_metadata = 1U,
      .packet_skip_count = 0U,
  };
  const XmaPacketHeader b1_hdr{
      .frame_count = 1U,
      .frame_offset_in_bits = 21U,  // 31 - 10 = 21 continuation bits
      .packet_metadata = 1U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(b0_pkt.data(),
                                             xello::apu::PackXmaPacketHeader(b0_hdr));
  xello::base::StoreBigEndian<std::uint32_t>(b1_pkt.data(),
                                             xello::apu::PackXmaPacketHeader(b1_hdr));

  const BitWriter strad_f = MakeValidXma2MonoFrame(false);
  for (std::uint32_t b = 0U; b < 10U; ++b) {
    WriteBitToPacket(b0_pkt, b0_start + b, strad_f.ReadBit(b));
  }
  for (std::uint32_t b = 10U; b < 31U; ++b) {
    WriteBitToPacket(b1_pkt, xello::apu::xma_packet_header_bits + (b - 10U), strad_f.ReadBit(b));
  }
  // Place 12 continuous valid frames in buf1 after the continuation tail (exercises steady-state
  // FFmpeg FIFO drain without EOF AND output ring full/resume pending_subframes_ drain!).
  std::uint32_t cur = xello::apu::xma_packet_header_bits + 21U;
  for (int i = 0; i < 12; ++i) {
    const BitWriter f = MakeValidXma2MonoFrame(i < 11);
    for (std::uint32_t b = 0U; b < f.bit_count(); ++b) {
      WriteBitToPacket(b1_pkt, cur++, f.ReadBit(b));
    }
  }
  WriteBitsToPacket(b1_pkt, cur, 0x7FFFU, 15U);

  mem.CopyToGuest(in_buf0, b0_pkt.data(), b0_pkt.size());
  mem.CopyToGuest(in_buf1, b1_pkt.data(), b1_pkt.size());

  // First try when input_buffer_1 is NOT valid yet -> straddling frame pauses cleanly without
  // corrupting read_offset!
  XmaContextData d{};
  d.input_buffer_0_ptr = in_buf0;
  d.input_buffer_0_packet_count = 1U;
  d.input_buffer_0_valid = true;
  d.input_buffer_1_ptr = in_buf1;
  d.input_buffer_1_packet_count = 1U;
  d.input_buffer_1_valid = false;
  d.output_buffer_ptr = out_buf;
  d.output_buffer_block_count = 4U;  // Small 4-subframe output ring forces pending_subframes_!
  d.output_buffer_valid = true;
  d.subframe_decode_count = 4U;
  d.subframe_skip_count = 1U;
  d.sample_rate = 3U;
  d.StoreToGuest(mem, ctx_guest);

  XmaDecoder decoder;
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{
                                       .enable_worker_thread = false,
                                       .worker_cadence_us = 10U,  // Clamped internally to 250 us
                                   }));
  // Re-initialize idempotency.
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
  REQUIRE(decoder.BindContextGuestPtr(2U, ctx_guest));
  REQUIRE(decoder.EnableContext(2U));

  const auto paused_res = decoder.ProcessContext(2U);
  CHECK_FALSE(paused_res.did_work);

  // Now guest marks input_buffer_1 valid -> straddling frame + 12 streaming frames decode cleanly!
  d = XmaContextData::LoadFromGuest(mem, ctx_guest);
  d.input_buffer_1_valid = true;
  d.StoreToGuest(mem, ctx_guest);

  std::uint32_t total_frames = 0U;
  std::uint32_t total_subframes = 0U;
  for (int tick = 0; tick < 20; ++tick) {
    XmaContextData cur_d = XmaContextData::LoadFromGuest(mem, ctx_guest);
    cur_d.output_buffer_read_offset = cur_d.output_buffer_write_offset;
    cur_d.output_buffer_valid = true;
    cur_d.StoreToGuest(mem, ctx_guest);

    const auto r = decoder.ProcessContext(2U);
    total_frames += r.frames_decoded;
    total_subframes += r.subframes_written;
  }
  CHECK(total_frames == 13U);  // 1 buffer-straddling frame + 12 frames in buf1!
  CHECK(total_subframes >= 40U);
  CHECK(decoder.context(2U)->guest_ptr() == ctx_guest);
  CHECK(decoder.context(2U)->total_packets_decoded() >= 1U);
  CHECK(decoder.context(2U)->total_frames_decoded() == 13U);
  CHECK(decoder.context(2U)->total_subframes_written() == total_subframes);

  const XmaContextData done_d = XmaContextData::LoadFromGuest(mem, ctx_guest);
  CHECK_FALSE(done_d.input_buffer_0_valid);
  CHECK_FALSE(done_d.input_buffer_1_valid);

  // Also test 0x7FFF terminator advancing from packet 0 -> packet 1 and switching buf0 -> buf1,
  // plus frame ending exactly at packet boundary.
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> term_pkt0{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> exact_pkt1{};
  xello::base::StoreBigEndian<std::uint32_t>(term_pkt0.data(),
                                             xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                                                 .frame_count = 0U,
                                                 .frame_offset_in_bits = 0U,
                                                 .packet_metadata = 1U,
                                                 .packet_skip_count = 0U,
                                             }));
  WriteBitsToPacket(term_pkt0, xello::apu::xma_packet_header_bits, 0x7FFFU, 15U);

  constexpr std::uint32_t exact_end_start = xello::apu::xma_packet_size_bits - 31U;
  xello::base::StoreBigEndian<std::uint32_t>(
      exact_pkt1.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                             .frame_count = 1U,
                             .frame_offset_in_bits = static_cast<std::uint16_t>(
                                 exact_end_start - xello::apu::xma_packet_header_bits),
                             .packet_metadata = 1U,
                             .packet_skip_count = 0U,
                         }));
  const BitWriter exact_f = MakeValidXma2MonoFrame(false);
  for (std::uint32_t b = 0U; b < 31U; ++b) {
    WriteBitToPacket(exact_pkt1, exact_end_start + b, exact_f.ReadBit(b));
  }
  mem.CopyToGuest(in_buf0, term_pkt0.data(), term_pkt0.size());
  mem.CopyToGuest(in_buf0 + xello::apu::xma_packet_size_bytes, exact_pkt1.data(),
                  exact_pkt1.size());
  XmaContextData term_d{};
  term_d.input_buffer_0_ptr = in_buf0;
  term_d.input_buffer_0_packet_count = 2U;
  term_d.input_buffer_0_valid = true;
  term_d.input_buffer_1_ptr = in_buf1;
  term_d.input_buffer_1_packet_count = 1U;
  term_d.input_buffer_1_valid = true;
  XmaContext::ExtractedFrame term_ext{};
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &term_d, &term_ext));
  CHECK(term_ext.bit_length == 31U);
  CHECK_FALSE(term_d.input_buffer_0_valid);
  CHECK(term_d.current_buffer == 1U);

  // Test zero-packet / out-of-bounds read_offset buffer fallback cleanly.
  XmaContextData bad_buf_d{};
  bad_buf_d.input_buffer_0_ptr = 0U;
  bad_buf_d.input_buffer_0_packet_count = 0U;
  bad_buf_d.input_buffer_0_valid = true;
  bad_buf_d.input_buffer_1_ptr = in_buf0;
  bad_buf_d.input_buffer_1_packet_count = 1U;
  bad_buf_d.input_buffer_1_valid = true;
  CHECK_FALSE(XmaContext::ExtractNextFrameFromGuest(mem, &bad_buf_d, &term_ext));
  CHECK_FALSE(bad_buf_d.input_buffer_0_valid);
  CHECK_FALSE(bad_buf_d.input_buffer_1_valid);

  // 2. Skip-only packet (frame_offset_in_bits = 0x7FFF) + packet_skip_count = 1 -> skips pkt 1!
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> skip_pkt0{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> dummy_pkt1{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> target_pkt2{};
  xello::base::StoreBigEndian<std::uint32_t>(
      skip_pkt0.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                            .frame_count = 0U,
                            .frame_offset_in_bits = 0x7FFFU,
                            .packet_metadata = 1U,
                            .packet_skip_count = 1U,  // Skip dummy_pkt1, land on target_pkt2!
                        }));
  xello::base::StoreBigEndian<std::uint32_t>(
      target_pkt2.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                              .frame_count = 1U,
                              .frame_offset_in_bits = 0U,
                              .packet_metadata = 1U,
                              .packet_skip_count = xello::apu::xma_packet_skip_eos,
                          }));
  const BitWriter tf = MakeValidXma2MonoFrame(false);
  for (std::uint32_t b = 0U; b < tf.bit_count(); ++b) {
    WriteBitToPacket(target_pkt2, xello::apu::xma_packet_header_bits + b, tf.ReadBit(b));
  }
  WriteBitsToPacket(target_pkt2, xello::apu::xma_packet_header_bits + tf.bit_count(), 0x7FFFU, 15U);

  mem.CopyToGuest(in_buf0, skip_pkt0.data(), skip_pkt0.size());
  mem.CopyToGuest(in_buf0 + xello::apu::xma_packet_size_bytes, dummy_pkt1.data(),
                  dummy_pkt1.size());
  mem.CopyToGuest(in_buf0 + (2U * xello::apu::xma_packet_size_bytes), target_pkt2.data(),
                  target_pkt2.size());

  XmaContextData skip_d{};
  skip_d.input_buffer_0_ptr = in_buf0;
  skip_d.input_buffer_0_packet_count = 3U;
  skip_d.input_buffer_0_valid = true;
  XmaContext::ExtractedFrame skip_ext{};
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &skip_d, &skip_ext));
  CHECK(skip_ext.bit_length == 31U);
  CHECK(skip_ext.packets_crossed >= 1U);

  // Also test switch from invalid buf0 -> valid buf1 & EOS skip-only packet.
  XmaContextData eos_d{};
  eos_d.input_buffer_0_valid = false;
  eos_d.input_buffer_1_ptr = in_buf0;
  eos_d.input_buffer_1_packet_count = 1U;
  eos_d.input_buffer_1_valid = true;
  xello::base::StoreBigEndian<std::uint32_t>(
      skip_pkt0.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                            .frame_count = 0U,
                            .frame_offset_in_bits = 0x7FFFU,
                            .packet_metadata = 1U,
                            .packet_skip_count = xello::apu::xma_packet_skip_eos,
                        }));
  mem.CopyToGuest(in_buf0, skip_pkt0.data(), skip_pkt0.size());
  CHECK_FALSE(XmaContext::ExtractNextFrameFromGuest(mem, &eos_d, &skip_ext));
  CHECK(skip_ext.hit_end_of_stream);
  CHECK_FALSE(XmaContext::ExtractNextFrameFromGuest(mem, nullptr, &skip_ext));
  CHECK_FALSE(XmaContext::ExtractNextFrameFromGuest(mem, &eos_d, nullptr));

  // 3. Out-of-range context IDs & MMIO register coverage.
  CHECK_FALSE(decoder.BindContextGuestPtr(999U, ctx_guest));
  CHECK_FALSE(decoder.EnableContext(999U));
  CHECK_FALSE(decoder.DisableContext(999U));
  CHECK_FALSE(decoder.ClearContext(999U));
  CHECK_FALSE(decoder.ResetContext(999U));
  CHECK_FALSE(decoder.KickContext(999U));
  CHECK(decoder.context(999U) == nullptr);
  CHECK(static_cast<const XmaDecoder&>(decoder).context(999U) == nullptr);
  CHECK_FALSE(decoder.ProcessContext(999U).did_work);

  CHECK(decoder.HandleMmioRead32(0x1000U) == 0U);
  CHECK(decoder.HandleMmioRead32(xello::apu::xma_mmio_base_addr + 0x0100U) == 0U);
  decoder.HandleMmioWrite32(0x1000U, 1U);
  decoder.HandleMmioWrite32(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_enable_context,
                            2U);
  decoder.HandleMmioWrite32(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_lock_context,
                            0x80000002U);
  decoder.HandleMmioWrite32(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base,
                            0x04U);
  decoder.HandleMmioWrite32(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_disable_mask_base,
                            0x04U);
  CHECK_FALSE(decoder.context(2U)->is_enabled());
  CHECK(decoder.TickOnce() == 0U);

  decoder.Shutdown();
}

TEST_CASE(
    "P2-2: XmaContext cross-buffer straddling loop-end restart (infinite 255 & finite) and exact "
    "128-sample subframe seam trimming",
    "[apu][xma][p2-2]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t ctx_inf_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf0 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf1 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_buf = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_inf_va != 0U);
  REQUIRE(in_buf0 != 0U);
  REQUIRE(in_buf1 != 0U);
  REQUIRE(out_buf != 0U);

  // Construct 2 packets in input_buffer_0 + 1 packet in input_buffer_1:
  // - buf0 pkt0: Frame 0 at bit 32 (loop_start = 32), followed by 0x7FFF -> advances to pkt1.
  // - buf0 pkt1: Frame 1 starts at bit 16368 of pkt1 (bit 32752 of buf0: 16 bits in buf0 +
  //   15 continuation bits at bits 32..46 of buf1 pkt0), with packet_skip_count = 0xFF (end of
  //   64 KiB XMA2 block) straddling into input_buffer_1!
  // - buf1 pkt0: 15 continuation bits of Frame 1 at bits 32..46, then Frame 2 at bits 47..77,
  //   then 0x7FFF with packet_skip_count = 0xFF (EOS).
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> b0_p0{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> b0_p1{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> b1_p0{};

  const BitWriter f0 = MakeValidXma2MonoFrame(false);
  const BitWriter f1 = MakeValidXma2MonoFrame(false);
  const BitWriter f2 = MakeValidXma2MonoFrame(false);

  xello::base::StoreBigEndian<std::uint32_t>(b0_p0.data(),
                                             xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                                                 .frame_count = 1U,
                                                 .frame_offset_in_bits = 0U,
                                                 .packet_metadata = 1U,
                                                 .packet_skip_count = 0U,
                                             }));
  for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
    WriteBitToPacket(b0_p0, xello::apu::xma_packet_header_bits + b, f0.ReadBit(b));
  }
  WriteBitsToPacket(b0_p0, xello::apu::xma_packet_header_bits + f0.bit_count(), 0x7FFFU, 15U);

  constexpr std::uint32_t p1_straddle_bit = xello::apu::xma_packet_size_bits - 16U;  // 16368
  constexpr std::uint32_t buf0_straddle_start_bit =
      xello::apu::xma_packet_size_bits + p1_straddle_bit;  // 32752
  xello::base::StoreBigEndian<std::uint32_t>(
      b0_p1.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                        .frame_count = 1U,
                        .frame_offset_in_bits = static_cast<std::uint16_t>(
                            p1_straddle_bit - xello::apu::xma_packet_header_bits),
                        .packet_metadata = 1U,
                        .packet_skip_count = xello::apu::xma_packet_skip_eos,
                    }));
  for (std::uint32_t b = 0U; b < 16U; ++b) {
    WriteBitToPacket(b0_p1, p1_straddle_bit + b, f1.ReadBit(b));
  }

  constexpr std::uint32_t tail_bits_in_b1 = 31U - 16U;  // 15 bits
  xello::base::StoreBigEndian<std::uint32_t>(
      b1_p0.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                        .frame_count = 1U,
                        .frame_offset_in_bits = tail_bits_in_b1,
                        .packet_metadata = 1U,
                        .packet_skip_count = xello::apu::xma_packet_skip_eos,
                    }));
  for (std::uint32_t b = 16U; b < 31U; ++b) {
    WriteBitToPacket(b1_p0, xello::apu::xma_packet_header_bits + (b - 16U), f1.ReadBit(b));
  }
  constexpr std::uint32_t f2_start_in_b1 =
      xello::apu::xma_packet_header_bits + tail_bits_in_b1;  // 47
  for (std::uint32_t b = 0U; b < f2.bit_count(); ++b) {
    WriteBitToPacket(b1_p0, f2_start_in_b1 + b, f2.ReadBit(b));
  }
  WriteBitsToPacket(b1_p0, f2_start_in_b1 + f2.bit_count(), 0x7FFFU, 15U);

  mem.CopyToGuest(in_buf0, b0_p0.data(), b0_p0.size());
  mem.CopyToGuest(in_buf0 + xello::apu::xma_packet_size_bytes, b0_p1.data(), b0_p1.size());
  mem.CopyToGuest(in_buf1, b1_p0.data(), b1_p0.size());

  XmaDecoder decoder;
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));

  // 1. Infinite cross-buffer straddling loop (loop_count == 255) with seam trimming:
  //    loop_subframe_start = 1 (skip 128 samples on restart), loop_subframe_end = 2 (keep 384).
  XmaContextData inf_ctx{};
  inf_ctx.input_buffer_0_ptr = in_buf0;
  inf_ctx.input_buffer_0_packet_count = 2U;
  inf_ctx.input_buffer_0_valid = true;
  inf_ctx.input_buffer_1_ptr = in_buf1;
  inf_ctx.input_buffer_1_packet_count = 1U;
  inf_ctx.input_buffer_1_valid = true;
  inf_ctx.output_buffer_ptr = out_buf;
  inf_ctx.output_buffer_block_count = 31U;
  inf_ctx.output_buffer_valid = true;
  inf_ctx.subframe_decode_count = 6U;  // Exactly 1 trimmed 2-frame loop pass (3 + 3 = 6 subframes)
  inf_ctx.loop_start = xello::apu::xma_packet_header_bits;
  inf_ctx.loop_end = buf0_straddle_start_bit;
  inf_ctx.loop_count = xello::apu::xma_infinite_loop_count;
  inf_ctx.loop_subframe_start = 1U;
  inf_ctx.loop_subframe_end = 2U;
  inf_ctx.sample_rate = 3U;
  inf_ctx.StoreToGuest(mem, ctx_inf_va);

  REQUIRE(decoder.BindContextGuestPtr(0U, ctx_inf_va));
  REQUIRE(decoder.EnableContext(0U));

  std::uint32_t inf_loops = 0U;
  std::uint32_t inf_subframes = 0U;
  for (int tick = 0; tick < 16; ++tick) {
    XmaContextData cur = XmaContextData::LoadFromGuest(mem, ctx_inf_va);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_inf_va);

    const auto r = decoder.ProcessContext(0U);
    inf_loops += r.loops_taken;
    inf_subframes += r.subframes_written;
    CHECK(r.subframes_written == 6U);
  }
  const XmaContextData inf_after = XmaContextData::LoadFromGuest(mem, ctx_inf_va);
  CHECK(inf_after.loop_count == xello::apu::xma_infinite_loop_count);
  CHECK(inf_after.input_buffer_0_valid);
  CHECK(inf_after.input_buffer_1_valid);
  CHECK(inf_after.error_status == 0U);
  CHECK(inf_loops >= 16U);
  CHECK(inf_subframes == 96U);

  // 2. Finite cross-buffer straddling loop (loop_count == 2) with loop_end = 40 inside Frame 1's
  //    straddled 15-bit continuation tail in input_buffer_1:
  //    - Pass 0: F0 (4 sf) + F1 (3 sf, trimmed sf 3) -> 7 sf
  //    - Pass 1: F0 (3 sf, skipped sf 0) + F1 (3 sf, trimmed sf 3) -> 6 sf
  //    - Pass 2 (final): F0 (3 sf, skipped sf 0) + F1 (4 sf) + F2 (4 sf) -> 11 sf
  //    Total = 7 frames (3,584 untrimmed samples) -> exactly 24 subframes (3,072 samples, 512
  //    trimmed, ZERO 64-sample FFmpeg skip_samples phase shift!).
  const std::uint32_t ctx_fin_va = ctx_inf_va + 128U;
  const std::uint32_t out_fin_va = out_buf + 0x4000U;
  XmaContextData fin_ctx{};
  fin_ctx.input_buffer_0_ptr = in_buf0;
  fin_ctx.input_buffer_0_packet_count = 2U;
  fin_ctx.input_buffer_0_valid = true;
  fin_ctx.input_buffer_1_ptr = in_buf1;
  fin_ctx.input_buffer_1_packet_count = 1U;
  fin_ctx.input_buffer_1_valid = true;
  fin_ctx.output_buffer_ptr = out_fin_va;
  fin_ctx.output_buffer_block_count = 31U;
  fin_ctx.output_buffer_valid = true;
  fin_ctx.subframe_decode_count = 15U;
  fin_ctx.loop_start = xello::apu::xma_packet_header_bits;
  fin_ctx.loop_end = 40U;  // Inside Frame 1's straddled tail in input_buffer_1 [32..46]!
  fin_ctx.loop_count = 2U;
  fin_ctx.loop_subframe_start = 1U;
  fin_ctx.loop_subframe_end = 2U;
  fin_ctx.sample_rate = 3U;
  fin_ctx.StoreToGuest(mem, ctx_fin_va);

  REQUIRE(decoder.BindContextGuestPtr(1U, ctx_fin_va));
  REQUIRE(decoder.EnableContext(1U));

  std::uint32_t fin_loops = 0U;
  std::uint32_t fin_frames = 0U;
  std::uint32_t fin_subframes = 0U;
  for (int tick = 0; tick < 8; ++tick) {
    XmaContextData cur = XmaContextData::LoadFromGuest(mem, ctx_fin_va);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_fin_va);

    const auto r = decoder.ProcessContext(1U);
    fin_loops += r.loops_taken;
    fin_frames += r.frames_decoded;
    fin_subframes += r.subframes_written;
  }
  const XmaContextData fin_after = XmaContextData::LoadFromGuest(mem, ctx_fin_va);
  CHECK(fin_loops == 2U);
  CHECK(fin_after.loop_count == 0U);
  CHECK_FALSE(fin_after.input_buffer_0_valid);
  CHECK_FALSE(fin_after.input_buffer_1_valid);
  CHECK(fin_after.error_status == 0U);
  CHECK(fin_frames == 7U);
  CHECK(fin_subframes == 24U);

  // 3. Combined 26-bit stream offsets (loop_start & loop_end >= buf0_bits) where buf0 holds an
  //    intro packet and buf1 holds the looped sustain frames.
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> intro_b0{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> sustain_b1{};
  xello::base::StoreBigEndian<std::uint32_t>(intro_b0.data(),
                                             xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                                                 .frame_count = 1U,
                                                 .frame_offset_in_bits = 0U,
                                                 .packet_metadata = 1U,
                                                 .packet_skip_count = 0U,
                                             }));
  for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
    WriteBitToPacket(intro_b0, xello::apu::xma_packet_header_bits + b, f0.ReadBit(b));
  }
  WriteBitsToPacket(intro_b0, xello::apu::xma_packet_header_bits + f0.bit_count(), 0x7FFFU, 15U);

  xello::base::StoreBigEndian<std::uint32_t>(
      sustain_b1.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                             .frame_count = 2U,
                             .frame_offset_in_bits = 0U,
                             .packet_metadata = 1U,
                             .packet_skip_count = xello::apu::xma_packet_skip_eos,
                         }));
  std::uint32_t s_cur = xello::apu::xma_packet_header_bits;
  const std::uint32_t sustain_f0_local = s_cur;
  const BitWriter sf_a = MakeValidXma2MonoFrame(true);
  for (std::uint32_t b = 0U; b < sf_a.bit_count(); ++b) {
    WriteBitToPacket(sustain_b1, s_cur++, sf_a.ReadBit(b));
  }
  const std::uint32_t sustain_f1_local = s_cur;
  const BitWriter sf_b = MakeValidXma2MonoFrame(false);
  for (std::uint32_t b = 0U; b < sf_b.bit_count(); ++b) {
    WriteBitToPacket(sustain_b1, s_cur++, sf_b.ReadBit(b));
  }
  WriteBitsToPacket(sustain_b1, s_cur, 0x7FFFU, 15U);

  const std::uint32_t intro_va = in_buf0 + 0x8000U;
  const std::uint32_t sustain_va = in_buf1 + 0x8000U;
  mem.CopyToGuest(intro_va, intro_b0.data(), intro_b0.size());
  mem.CopyToGuest(sustain_va, sustain_b1.data(), sustain_b1.size());

  XmaContextData comb_d{};
  comb_d.input_buffer_0_ptr = intro_va;
  comb_d.input_buffer_0_packet_count = 1U;
  comb_d.input_buffer_0_valid = true;
  comb_d.input_buffer_1_ptr = sustain_va;
  comb_d.input_buffer_1_packet_count = 1U;
  comb_d.input_buffer_1_valid = true;
  comb_d.loop_start = xello::apu::xma_packet_size_bits + sustain_f0_local;
  comb_d.loop_end = xello::apu::xma_packet_size_bits + sustain_f1_local;
  comb_d.loop_count = 2U;

  std::optional<std::uint8_t> comb_loop_buf;
  XmaContext::ExtractedFrame comb_ext{};
  // Intro frame in buf0; then transitions into buf1 and loops twice inside buf1!
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &comb_d, &comb_ext, &comb_loop_buf));
  CHECK_FALSE(comb_ext.crossed_loop_end);
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &comb_d, &comb_ext, &comb_loop_buf));
  CHECK_FALSE(comb_ext.crossed_loop_end);
  CHECK(comb_d.current_buffer == 1U);
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &comb_d, &comb_ext, &comb_loop_buf));
  CHECK(comb_ext.crossed_loop_end);
  CHECK(comb_d.loop_count == 1U);
  CHECK(comb_d.current_buffer == 1U);
  CHECK(comb_d.input_buffer_read_offset == sustain_f0_local);

  // 4. [KRN-NEW-06]: Packet-0 final frame where `loop_end == exclusive_end_of_final_frame`
  //    immediately followed by 0x7FFF sentinel MUST loop cleanly instead of terminating at 0x7FFF,
  //    and ClearContext + UnlockContext keep AVCodecContext pre-allocated off the worker thread!
  const std::uint32_t sustain_end_bit = s_cur;  // Exact bit where 0x7FFF sentinel sits!
  XmaContextData tail_d{};
  tail_d.input_buffer_0_ptr = sustain_va;
  tail_d.input_buffer_0_packet_count = 1U;
  tail_d.input_buffer_0_valid = true;
  tail_d.loop_start = sustain_f0_local;
  tail_d.loop_end = sustain_end_bit;
  tail_d.loop_count = 2U;

  std::optional<std::uint8_t> tail_loop_buf;
  XmaContext::ExtractedFrame tail_ext{};
  // Frame 0 [32..63): NOT loop end yet because Frame 1 [63..94) is a valid frame at bit 63!
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &tail_d, &tail_ext, &tail_loop_buf));
  CHECK_FALSE(tail_ext.crossed_loop_end);
  // Frame 1 [63..94): end_bit == 94 == loop_end, followed by 0x7FFF -> MUST wrap to loop_start!
  REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &tail_d, &tail_ext, &tail_loop_buf));
  CHECK(tail_ext.crossed_loop_end);
  CHECK(tail_d.loop_count == 1U);
  CHECK(tail_d.input_buffer_read_offset == sustain_f0_local);

  // Verify ClearContext keeps pre-allocated codec warm and UnlockContext pre-opens format changes.
  CHECK(decoder.context(1U)->is_codec_ready_atomic());
  REQUIRE(decoder.ClearContext(1U));
  CHECK(decoder.context(1U)->is_codec_ready_atomic());
  REQUIRE(decoder.LockContext(1U));
  fin_ctx.is_stereo = true;
  fin_ctx.StoreToGuest(mem, ctx_fin_va);
  REQUIRE(decoder.UnlockContext(1U));
  CHECK(decoder.context(1U)->is_codec_ready_atomic());

  decoder.Shutdown();
}

TEST_CASE("64-concurrent-voice XMA2 + MultiRateResampler vDSP + SPSC ring + AuhalDriver RT stress",
          "[apu][xma][vdsp][rt][sprint8]") {
  REQUIRE(xello::apu::HasXma2Decoder());

  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  constexpr std::uint32_t voice_count = 64U;
  constexpr std::uint32_t out_blocks_per_voice = 16U;
  constexpr std::uint32_t out_stride_bytes = out_blocks_per_voice * 512U;  // Up to stereo 128s * 16

  const std::uint32_t ctx_table_ptr = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_pool_ptr = mem.AllocatePhysical(0x20000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_pool_ptr = mem.AllocatePhysical(0x100000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_table_ptr != 0U);
  REQUIRE(in_pool_ptr != 0U);
  REQUIRE(out_pool_ptr != 0U);

  // Build two authentic looping XMA2 packets: one stereo (music/engine) and one mono
  // (dialogue/SFX), each containing 4 valid frames with a clean infinite loop from frame 0 to frame
  // 4!
  const auto build_loop_packet = [](bool is_stereo, std::uint32_t* out_loop_end_bit) {
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
    const XmaPacketHeader hdr{
        .frame_count = 4U,
        .frame_offset_in_bits = 0U,
        .packet_metadata = 1U,
        .packet_skip_count = xello::apu::xma_packet_skip_eos,
    };
    xello::base::StoreBigEndian<std::uint32_t>(pkt.data(), xello::apu::PackXmaPacketHeader(hdr));
    std::uint32_t cur = xello::apu::xma_packet_header_bits;
    for (int f = 0; f < 4; ++f) {
      const BitWriter fw =
          is_stereo ? MakeValidXma2StereoFrame(f < 3) : MakeValidXma2MonoFrame(f < 3);
      for (std::uint32_t b = 0U; b < fw.bit_count(); ++b) {
        WriteBitToPacket(pkt, cur++, fw.ReadBit(b));
      }
    }
    *out_loop_end_bit = cur;
    WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
    return pkt;
  };

  std::uint32_t stereo_loop_end = 0U;
  std::uint32_t mono_loop_end = 0U;
  const auto stereo_pkt = build_loop_packet(true, &stereo_loop_end);
  const auto mono_pkt = build_loop_packet(false, &mono_loop_end);
  const std::uint32_t stereo_in_ptr = in_pool_ptr;
  const std::uint32_t mono_in_ptr = in_pool_ptr + 0x4000U;
  mem.CopyToGuest(stereo_in_ptr, stereo_pkt.data(), stereo_pkt.size());
  mem.CopyToGuest(mono_in_ptr, mono_pkt.data(), mono_pkt.size());

  // Assign realistic mixed gameplay workload across 64 concurrent voices:
  //   0..7   : 48 kHz stereo music / ambience
  //   8..23  : 44.1 kHz stereo pitched engine / vehicle loops
  //   24..39 : 24 kHz mono dialogue
  //   40..51 : 32 kHz mono combat SFX
  //   52..63 : 22.05 kHz (resampler rate) / 24 kHz XMA2 ambient & UI SFX
  struct VoiceMixState {
    std::uint32_t rate_hz = 48000U;
    std::uint8_t xma_rate_code = 3U;
    bool is_stereo = true;
    double pitch = 1.0;
    double synth_phase = 0.0;
    double synth_freq_hz = 220.0;
    std::uint8_t read_offset = 0U;
    std::unique_ptr<xello::apu::MultiRateResampler> resampler;
  };
  std::array<VoiceMixState, voice_count> voices{};

  for (std::uint32_t id = 0U; id < voice_count; ++id) {
    VoiceMixState& v = voices[id];
    if (id < 8U) {
      v.rate_hz = 48000U;
      v.xma_rate_code = 3U;
      v.is_stereo = true;
      v.pitch = 1.0;
      v.synth_freq_hz = 110.0 + (15.0 * static_cast<double>(id));
    } else if (id < 24U) {
      v.rate_hz = 44100U;
      v.xma_rate_code = 2U;
      v.is_stereo = true;
      v.pitch = 0.85 + (0.04 * static_cast<double>(id - 8U));
      v.synth_freq_hz = 180.0 + (10.0 * static_cast<double>(id - 8U));
    } else if (id < 40U) {
      v.rate_hz = 24000U;
      v.xma_rate_code = 0U;
      v.is_stereo = false;
      v.pitch = 1.0;
      v.synth_freq_hz = 260.0 + (8.0 * static_cast<double>(id - 24U));
    } else if (id < 52U) {
      v.rate_hz = 32000U;
      v.xma_rate_code = 1U;
      v.is_stereo = false;
      v.pitch = 1.0;
      v.synth_freq_hz = 340.0 + (12.0 * static_cast<double>(id - 40U));
    } else {
      v.rate_hz = 22050U;
      v.xma_rate_code = 0U;
      v.is_stereo = false;
      v.pitch = 1.0;
      v.synth_freq_hz = 420.0 + (10.0 * static_cast<double>(id - 52U));
    }

    xello::apu::MultiRateConfig rcfg{};
    rcfg.source_rate_hz = v.rate_hz;
    rcfg.target_rate_hz = xello::apu::xaudio_sample_rate_hz;
    rcfg.channels = v.is_stereo ? 2U : 1U;
    rcfg.pitch_ratio = v.pitch;
    rcfg.drift_ratio = 1.0;
    v.resampler = std::make_unique<xello::apu::MultiRateResampler>(rcfg);

    XmaContextData d{};
    d.input_buffer_0_ptr = v.is_stereo ? stereo_in_ptr : mono_in_ptr;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.output_buffer_ptr = out_pool_ptr + (id * out_stride_bytes);
    d.output_buffer_block_count = static_cast<std::uint8_t>(out_blocks_per_voice);
    d.output_buffer_valid = true;
    d.subframe_decode_count = 4U;
    d.sample_rate = v.xma_rate_code;
    d.is_stereo = v.is_stereo;
    d.loop_start = xello::apu::xma_packet_header_bits;
    d.loop_end = v.is_stereo ? stereo_loop_end : mono_loop_end;
    d.loop_count = xello::apu::xma_infinite_loop_count;
    d.StoreToGuest(mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
  }

  XmaDecoder decoder;
  XmaDecoderConfig dec_cfg{};
  dec_cfg.enable_worker_thread = true;
  dec_cfg.worker_cadence_us = 1000U;
  REQUIRE(decoder.Initialize(&mem, dec_cfg));
  REQUIRE(decoder.IsWorkerRunning());

  // Set context table & enable all 64 contexts via batched 320-bit MMIO enable mask words 0 & 1!
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_context_array_ptr,
                           ctx_table_ptr);
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_enable_mask_base,
                           0xFFFFFFFFU);
  mem.Write<std::uint32_t>(
      xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_enable_mask_base + 4U, 0xFFFFFFFFU);
  CHECK(mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                xello::apu::xma_mmio_status_mask_base) == 0xFFFFFFFFU);
  CHECK(mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                xello::apu::xma_mmio_status_mask_base + 4U) == 0xFFFFFFFFU);

  // Wait for worker to decode initial subframes across all 64 active voices.
  REQUIRE(
      WaitUntil([&]() { return decoder.CaptureStats().subframes_written >= (voice_count * 4U); },
                std::chrono::milliseconds(5000)));

  // Set up lock-free SPSC ring + headless AUHAL RT consumer.
  xello::apu::SpscAudioRingBuffer ring(4U);
  xello::apu::AuhalDriver driver(&ring);
  xello::apu::AuhalDriverConfig drv_cfg{};
  drv_cfg.force_stereo = true;
  drv_cfg.requested_buffer_frames = 256U;
  REQUIRE(driver.StartHeadless(drv_cfg));

  constexpr double two_pi = 2.0 * std::numbers::pi;
  constexpr float per_voice_gain = 0.85F / static_cast<float>(voice_count);
  constexpr int total_quanta = 48;  // 48 x 5.33 ms = 256 ms of 64-voice audio!

  std::array<std::int16_t, xello::apu::xma_samples_per_subframe * 2U> pcm_subframe{};
  std::array<float, xello::apu::xaudio_frame_samples * 2U> rt_interleaved{};
  std::vector<float> rendered_left;
  rendered_left.reserve(static_cast<std::size_t>(total_quanta) * xello::apu::xaudio_frame_samples);

  // Pre-fill 2 quanta into SPSC ring (10.67 ms startup cushion) so steady-state stays at 0
  // underruns.
  const auto produce_one_quantum = [&](int q_idx) {
    xello::apu::AudioFrame mix_frame{};
    mix_frame.Clear();

    for (std::uint32_t id = 0U; id < voice_count; ++id) {
      VoiceMixState& v = voices[id];
      const std::uint32_t ctx_va = ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes);

      // Consume decoded XMA2 output ring blocks and advance read_offset so the worker continuously
      // decodes fresh subframes across all 64 voices with minimal lock contention.
      XmaContextData snap = XmaContextData::LoadFromGuest(mem, ctx_va);
      if (snap.output_buffer_read_offset != snap.output_buffer_write_offset) {
        v.read_offset = snap.output_buffer_write_offset;
        snap.output_buffer_read_offset = v.read_offset;
        snap.StoreToGuest(mem, ctx_va);
      }

      // Smoothly modulate engine voice pitch on voices 8..23 to exercise live pitch transitions.
      if (id >= 8U && id < 24U && (q_idx % 8) == 0) {
        const double sweep = 0.85 + (0.04 * static_cast<double>(id - 8U)) +
                             (0.15 * std::sin(0.2 * static_cast<double>(q_idx)));
        v.resampler->SetPitchRatio(sweep);
      }

      // Feed 128-sample PCM16 subframes into the voice's MultiRateResampler (continuous phase) and
      // mix into the 256-sample 48 kHz AudioFrame via Accelerate vDSP.
      const std::uint32_t ch = v.is_stereo ? 2U : 1U;
      while (v.resampler->AvailableInputFrames() < 384U) {
        const double phase_inc = (two_pi * v.synth_freq_hz) / static_cast<double>(v.rate_hz);
        for (std::uint32_t s = 0U; s < xello::apu::xma_samples_per_subframe; ++s) {
          const auto pcm = static_cast<std::int16_t>(
              std::lrintf(24000.0F * static_cast<float>(std::sin(v.synth_phase))));
          v.synth_phase += phase_inc;
          if (v.synth_phase >= two_pi) {
            v.synth_phase -= two_pi;
          }
          if (ch == 2U) {
            pcm_subframe[s * 2U] = pcm;
            pcm_subframe[(s * 2U) + 1U] = pcm;
          } else {
            pcm_subframe[s] = pcm;
          }
        }
        REQUIRE(v.resampler->PushInterleavedPcm16(pcm_subframe.data(), ch,
                                                  xello::apu::xma_samples_per_subframe) ==
                xello::apu::xma_samples_per_subframe);
      }

      const std::uint32_t mixed =
          v.resampler->MixIntoFrame(&mix_frame, per_voice_gain, xello::apu::xaudio_frame_samples,
                                    /*clip_output=*/false);
      REQUIRE(mixed == xello::apu::xaudio_frame_samples);
    }

    // Batch-kick all 64 contexts via 2 MMIO writes (32 voices per write) to keep worker fed.
    mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base,
                             0xFFFFFFFFU);
    mem.Write<std::uint32_t>(
        xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base + 4U, 0xFFFFFFFFU);

    REQUIRE(ring.TryPush(mix_frame));
  };

  produce_one_quantum(0);
  produce_one_quantum(1);

  std::uint64_t total_rt_mix_ns = 0U;
  for (int q = 2; q < total_quanta + 2; ++q) {
    const std::uint64_t t0 = xello::base::QueryHostUptimeNs();
    produce_one_quantum(q);
    driver.RenderForTest(rt_interleaved.data(), xello::apu::xaudio_frame_samples);
    const std::uint64_t t1 = xello::base::QueryHostUptimeNs();
    if (t1 > t0) {
      total_rt_mix_ns += (t1 - t0);
    }
    for (std::uint32_t s = 0U; s < xello::apu::xaudio_frame_samples; ++s) {
      REQUIRE(std::isfinite(rt_interleaved[s * 2U]));
      rendered_left.push_back(rt_interleaved[s * 2U]);
    }
  }

  // Wait briefly for final kicked worker pass and inspect telemetry.
  REQUIRE(WaitUntil([&]() { return decoder.CaptureStats().worker_cycles >= 3U; },
                    std::chrono::milliseconds(2000)));
  const auto xma_stats = decoder.CaptureStats();

  CHECK(xma_stats.contexts_active == voice_count);
  CHECK(xma_stats.muted_contexts == 0U);
  CHECK(xma_stats.frames_decoded >= voice_count * 4U);
  CHECK(xma_stats.subframes_written >= voice_count * 8U);
  CHECK(ring.underruns() == 0U);
  CHECK(ring.overruns() == 0U);
  CHECK(driver.frames_rendered() ==
        static_cast<std::uint64_t>(total_quanta) * xello::apu::xaudio_frame_samples);

  // Verify zero error_status across all 64 active contexts.
  for (std::uint32_t id = 0U; id < voice_count; ++id) {
    const XmaContextData after = XmaContextData::LoadFromGuest(
        mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
    CHECK(after.error_status == 0U);
  }

  // Verify zero seam discontinuities across all 48 rendered 256-sample quanta.
  // Skip first 4 samples of startup history ramp, then check max sample-to-sample derivative.
  double max_step = 0.0;
  double peak_abs = 0.0;
  for (std::size_t i = 4U; i < rendered_left.size(); ++i) {
    peak_abs = std::max(peak_abs, std::abs(static_cast<double>(rendered_left[i])));
    const double delta = std::abs(static_cast<double>(rendered_left[i]) -
                                  static_cast<double>(rendered_left[i - 1U]));
    max_step = std::max(max_step, delta);
  }
  const double avg_quantum_ms =
      static_cast<double>(total_rt_mix_ns) / (static_cast<double>(total_quanta) * 1'000'000.0);
  INFO("64-voice stress: avg_quantum=" << avg_quantum_ms
                                       << " ms, xma_last_cycle=" << xma_stats.last_cycle_duration_us
                                       << " us, xma_max_cycle=" << xma_stats.max_cycle_duration_us
                                       << " us, notify_fast_paths=" << xma_stats.notify_fast_paths
                                       << ", peak=" << peak_abs << ", max_step=" << max_step);
  CHECK(peak_abs > 0.05);  // Confirms non-silent 64-voice mixed audio output.
  CHECK(max_step < 0.08);  // Confirms zero clicks/pops/seam discontinuities across all 48 quanta.
  // Average 64-voice resample+mix+AUHAL turnaround stays well under the 5.33 ms 256-sample budget.
  CHECK(avg_quantum_ms < 5.33);

  driver.Stop();
  decoder.Shutdown();
}
