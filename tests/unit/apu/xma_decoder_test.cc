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
#include <atomic>
#include <bit>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <mach/mach.h>
#include <malloc/malloc.h>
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

std::uint64_t CurrentLiveHeapBytes() noexcept {
#if defined(__has_feature) && __has_feature(address_sanitizer)
  task_vm_info_data_t vm_info{};
  mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm_info), &count) !=
      KERN_SUCCESS) {
    return 0U;
  }
  return vm_info.phys_footprint;
#else
  malloc_statistics_t stats{};
  malloc_zone_statistics(nullptr, &stats);
  return static_cast<std::uint64_t>(stats.size_in_use);
#endif
}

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
  // Each context decodes 2 mono frames (8 subframes) with zero holdback, so allocate 12 blocks
  // (3,072 bytes) per context so both frames fit without waiting for a guest consumer drain.
  const std::uint32_t ctx_table_ptr = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t shared_in_ptr = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_pool_ptr = mem.AllocatePhysical(0x100000U, 4096U, PageAccess::kReadWrite);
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
    d.output_buffer_ptr = out_pool_ptr + (id * 3072U);
    d.output_buffer_block_count = 12U;
    d.output_buffer_valid = true;
    d.subframe_decode_count = 8U;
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

  // Configure context table base pointer via retail LE MMIO 0x7FEA1800 (`ContextArrayAddress`).
  const std::uint32_t ctx_table_phys = Memory::PhysicalMirrorToPhysical(ctx_table_ptr);
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_context_array_ptr,
                           std::byteswap(ctx_table_phys));
  CHECK(std::byteswap(mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                              xello::apu::xma_mmio_context_array_ptr)) ==
        ctx_table_phys);

  // Enable and kick ALL 320 contexts concurrently through the 10-word 320-bit LE MMIO mask bank!
  for (std::uint32_t w = 0U; w < xello::apu::xma_mmio_mask_word_count; ++w) {
    mem.Write<std::uint32_t>(
        xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_enable_mask_base + (w * 4U),
        0xFFFFFFFFU);
  }
  CHECK(std::byteswap(mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                              xello::apu::xma_mmio_status_mask_base)) ==
        0xFFFFFFFFU);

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

  // Exercise single-bit retail LE MMIO kick (0x1940), lock/disable (0x1A40), and clear (0x1A80).
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base,
                           std::byteswap(1U << 0U));
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_lock_mask_base,
                           std::byteswap(1U << 0U));
  CHECK_FALSE(decoder.context(0U)->is_enabled());
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_clear_mask_base,
                           std::byteswap(1U << 0U));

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
  decoder.HandleMmioWrite32(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_hardware_control,
                            0x03000000U);
  CHECK(decoder.HandleMmioRead32(xello::apu::xma_mmio_base_addr +
                                 xello::apu::xma_mmio_hardware_control) == 0x03000000U);
  decoder.HandleMmioWrite32(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base,
                            std::byteswap(0x04U));
  CHECK(decoder.context(2U)->is_enabled());
  decoder.HandleMmioWrite32(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_lock_mask_base,
                            std::byteswap(0x04U));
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
#if defined(__has_feature) && (__has_feature(thread_sanitizer) || __has_feature(address_sanitizer))
  // Sanitizer instrumentation (-O0 + shadow memory checks) adds ~3-5x CPU overhead.
  CHECK(avg_quantum_ms < 25.0);
#else
  CHECK(avg_quantum_ms < 5.33);
#endif

  driver.Stop();
  decoder.Shutdown();
}

TEST_CASE(
    "Sprint11: Legacy XMA1 32-bit packet header layout, 11-bit skip_count, packet/buffer "
    "straddling, looping, and XMA1<->XMA2 slot reuse",
    "[apu][xma][xma1][sprint11]") {
  REQUIRE(xello::apu::HasXma2Decoder());

  // 1. Raw hex-anchored verification of Xbox 360 XMA1 32-bit big-endian packet header layout:
  //    [31:28] sequence_number (4b), [27:26] unknown (2b), [25:11] bit_offset (15b),
  //    [10:0]  skip_count (11b, 0x7FF = EOS)
  //    Contrast with XMA2: [31:26] frame_count (6b), [25:11] frame_offset (15b),
  //    [10:8] metadata (3b), [7:0] skip_count (8b, 0xFF = EOS).
  {
    // seq=0xA (10), unknown=0b10 (2), bit_offset=0x1234 (4660), skip_count=0x1FF (511)
    // Raw word = (0xA << 28) | (0x2 << 26) | (0x1234 << 11) | 0x1FF = 0xA891A1FF
    constexpr std::uint32_t raw_xma1_word = 0xA891A1FFU;
    const xello::apu::Xma1PacketHeader parsed = xello::apu::ParseXma1PacketHeader(raw_xma1_word);
    CHECK(parsed.sequence_number == 0x0AU);
    CHECK(parsed.unknown == 0x02U);
    CHECK(parsed.bit_offset == 0x1234U);
    CHECK(parsed.skip_count == 0x01FFU);
    CHECK(xello::apu::PackXma1PacketHeader(parsed) == raw_xma1_word);

    // XMA1 EOS header: seq=0xF, unknown=2, bit_offset=0x7FFF, skip_count=0x7FF -> 0xFBFFFFFF
    constexpr std::uint32_t raw_xma1_eos = 0xFBFFFFFFU;
    const xello::apu::Xma1PacketHeader eos_hdr = xello::apu::ParseXma1PacketHeader(raw_xma1_eos);
    CHECK(eos_hdr.sequence_number == 0x0FU);
    CHECK(eos_hdr.unknown == 0x02U);
    CHECK(eos_hdr.bit_offset == 0x7FFFU);
    CHECK(eos_hdr.skip_count == xello::apu::xma1_packet_skip_eos);
    CHECK(xello::apu::PackXma1PacketHeader(eos_hdr) == raw_xma1_eos);

    // XMA2 raw hex anchor: frame_count=5, frame_offset=0x0020, metadata=1, skip_count=0xFF
    // Raw word = (5 << 26) | (0x20 << 11) | (1 << 8) | 0xFF = 0x140101FF
    constexpr std::uint32_t raw_xma2_word = 0x140101FFU;
    const XmaPacketHeader xma2_hdr = xello::apu::ParseXmaPacketHeader(raw_xma2_word);
    CHECK(xma2_hdr.frame_count == 5U);
    CHECK(xma2_hdr.frame_offset_in_bits == 0x0020U);
    CHECK(xma2_hdr.packet_metadata == 1U);
    CHECK(xma2_hdr.packet_skip_count == xello::apu::xma_packet_skip_eos);
    CHECK(xello::apu::PackXmaPacketHeader(xma2_hdr) == raw_xma2_word);
  }

  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  // 2. Verify XMA1 11-bit skip_count > 255 (specifically skip_count = 0x1FF = 511, whose low 8
  //    bits are 0xFF — MUST NOT be misclassified as XMA2 8-bit EOS!) and skip_count = 0x101 (257).
  {
    constexpr std::uint32_t total_pkts = 514U;  // > 512 packets (> 1 MiB)
    const std::uint32_t big_buf = mem.AllocatePhysical(
        total_pkts * xello::apu::xma_packet_size_bytes, 4096U, PageAccess::kReadWrite);
    REQUIRE(big_buf != 0U);
    mem.ZeroGuest(big_buf, total_pkts * xello::apu::xma_packet_size_bytes);

    // Packet 0: XMA1 frame 0 + 0x7FFF terminator, 11-bit skip_count = 0x1FF (511) -> jumps to
    // Packet 512 (0 + 1 + 511)!
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt0{};
    xello::base::StoreBigEndian<std::uint32_t>(
        pkt0.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                         .sequence_number = 0U,
                         .unknown = 2U,
                         .bit_offset = 0U,
                         .skip_count = 0x1FFU,
                     }));
    const BitWriter f0 = MakeValidXma2MonoFrame(false);
    for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
      WriteBitToPacket(pkt0, xello::apu::xma_packet_header_bits + b, f0.ReadBit(b));
    }
    WriteBitsToPacket(pkt0, xello::apu::xma_packet_header_bits + f0.bit_count(), 0x7FFFU, 15U);

    // Packet 512: XMA1 frame 1 + 0x7FFF terminator, 11-bit skip_count = 0x7FF (true XMA1 EOS).
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt512{};
    xello::base::StoreBigEndian<std::uint32_t>(
        pkt512.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                           .sequence_number = 1U,
                           .unknown = 2U,
                           .bit_offset = 0U,
                           .skip_count = xello::apu::xma1_packet_skip_eos,
                       }));
    const BitWriter f1 = MakeValidXma2MonoFrame(false);
    for (std::uint32_t b = 0U; b < f1.bit_count(); ++b) {
      WriteBitToPacket(pkt512, xello::apu::xma_packet_header_bits + b, f1.ReadBit(b));
    }
    WriteBitsToPacket(pkt512, xello::apu::xma_packet_header_bits + f1.bit_count(), 0x7FFFU, 15U);

    mem.CopyToGuest(big_buf, pkt0.data(), pkt0.size());
    mem.CopyToGuest(big_buf + (512U * xello::apu::xma_packet_size_bytes), pkt512.data(),
                    pkt512.size());

    XmaContextData d{};
    d.input_buffer_0_ptr = big_buf;
    d.input_buffer_0_packet_count = static_cast<std::uint16_t>(total_pkts);
    d.input_buffer_0_valid = true;
    d.is_xma1 = true;

    XmaContext::ExtractedFrame ext{};
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext));
    CHECK(ext.bit_length == 31U);
    CHECK_FALSE(ext.hit_end_of_stream);

    // Second extraction MUST skip 511 packets to land directly on Packet 512 (NOT EOS!).
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext));
    CHECK(ext.bit_length == 31U);
    CHECK(ext.start_bit_offset == (512U * xello::apu::xma_packet_size_bits) + 32U);

    // Third extraction hits 0x7FFF + 0x7FF XMA1 EOS cleanly.
    CHECK_FALSE(XmaContext::ExtractNextFrameFromGuest(mem, &d, &ext));
    CHECK(ext.hit_end_of_stream);
    CHECK_FALSE(d.input_buffer_0_valid);
  }

  // 3. Verify truncated <15-bit zero-padding at the end of an XMA1 packet followed by a fresh
  //    bit_offset == 0 next packet never merges padding into the next packet's frame header!
  {
    const std::uint32_t pad_buf = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
    REQUIRE(pad_buf != 0U);
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> p0{};
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> p1{};

    // Put a 31-bit frame ending 6 bits before the end of Packet 0 (leaving 6 zero-padding bits!).
    constexpr std::uint32_t p0_frame_start = xello::apu::xma_packet_size_bits - 31U - 6U;
    xello::base::StoreBigEndian<std::uint32_t>(
        p0.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                       .sequence_number = 3U,
                       .unknown = 2U,
                       .bit_offset = static_cast<std::uint16_t>(p0_frame_start -
                                                                xello::apu::xma_packet_header_bits),
                       .skip_count = 0U,
                   }));
    const BitWriter f0 = MakeValidXma2MonoFrame(false);
    for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
      WriteBitToPacket(p0, p0_frame_start + b, f0.ReadBit(b));
    }
    // Trailing 6 bits of p0 stay 0 (zero-padding).

    // Packet 1 declares bit_offset == 0 (fresh frame starts immediately at bit 32).
    xello::base::StoreBigEndian<std::uint32_t>(
        p1.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                       .sequence_number = 4U,
                       .unknown = 2U,
                       .bit_offset = 0U,
                       .skip_count = xello::apu::xma1_packet_skip_eos,
                   }));
    const BitWriter f1 = MakeValidXma2MonoFrame(false);
    for (std::uint32_t b = 0U; b < f1.bit_count(); ++b) {
      WriteBitToPacket(p1, xello::apu::xma_packet_header_bits + b, f1.ReadBit(b));
    }
    WriteBitsToPacket(p1, xello::apu::xma_packet_header_bits + f1.bit_count(), 0x7FFFU, 15U);

    mem.CopyToGuest(pad_buf, p0.data(), p0.size());
    mem.CopyToGuest(pad_buf + xello::apu::xma_packet_size_bytes, p1.data(), p1.size());

    XmaContextData pd{};
    pd.input_buffer_0_ptr = pad_buf;
    pd.input_buffer_0_packet_count = 2U;
    pd.input_buffer_0_valid = true;
    pd.is_xma1 = true;

    XmaContext::ExtractedFrame ext{};
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &pd, &ext));
    CHECK(ext.bit_length == 31U);
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &pd, &ext));
    CHECK(ext.bit_length == 31U);
    CHECK(ext.start_bit_offset == xello::apu::xma_packet_size_bits + 32U);
  }

  // 4. Real AV_CODEC_ID_XMA1 packet-straddling + cross-buffer (buf0 -> buf1) infinite (255) and
  //    finite (2) loops with exact 128-sample subframe seam trimming + exclusive straddled tail!
  const std::uint32_t ctx_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf0 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_buf1 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_buf0 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_buf1 = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_va != 0U);
  REQUIRE(in_buf0 != 0U);
  REQUIRE(in_buf1 != 0U);
  REQUIRE(out_buf0 != 0U);
  REQUIRE(out_buf1 != 0U);

  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> x1_b0_p0{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> x1_b0_p1{};
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> x1_b1_p0{};

  const BitWriter sf0 = MakeValidXma2StereoFrame(false);  // 36 bits
  const BitWriter sf1 = MakeValidXma2StereoFrame(false);  // 36 bits
  const BitWriter sf2 = MakeValidXma2StereoFrame(false);  // 36 bits

  // buf0 pkt0 (seq=0): Frame 0 at bit 32, followed by 0x7FFF -> pkt1.
  xello::base::StoreBigEndian<std::uint32_t>(
      x1_b0_p0.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                           .sequence_number = 0U,
                           .unknown = 2U,
                           .bit_offset = 0U,
                           .skip_count = 0U,
                       }));
  for (std::uint32_t b = 0U; b < sf0.bit_count(); ++b) {
    WriteBitToPacket(x1_b0_p0, xello::apu::xma_packet_header_bits + b, sf0.ReadBit(b));
  }
  WriteBitsToPacket(x1_b0_p0, xello::apu::xma_packet_header_bits + sf0.bit_count(), 0x7FFFU, 15U);

  // buf0 pkt1 (seq=1): Frame 1 (36 bits) starts 12 bits before end of pkt1 (bit 16372 -> straddles
  // both its 15-bit length prefix AND payload across buf0 -> buf1 with 24 tail bits in buf1!).
  constexpr std::uint32_t x1_p1_straddle = xello::apu::xma_packet_size_bits - 12U;  // 16372
  constexpr std::uint32_t x1_b0_straddle_bit =
      xello::apu::xma_packet_size_bits + x1_p1_straddle;  // 32756
  constexpr std::uint32_t x1_tail_bits = 36U - 12U;       // 24 bits in buf1
  xello::base::StoreBigEndian<std::uint32_t>(
      x1_b0_p1.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                           .sequence_number = 1U,
                           .unknown = 2U,
                           .bit_offset = static_cast<std::uint16_t>(
                               x1_p1_straddle - xello::apu::xma_packet_header_bits),
                           .skip_count = xello::apu::xma1_packet_skip_eos,
                       }));
  for (std::uint32_t b = 0U; b < 12U; ++b) {
    WriteBitToPacket(x1_b0_p1, x1_p1_straddle + b, sf1.ReadBit(b));
  }

  // buf1 pkt0 (seq=2): 24 continuation bits of Frame 1 at [32..56), then Frame 2 at [56..92),
  // then 0x7FFF with XMA1 EOS 0x7FF.
  xello::base::StoreBigEndian<std::uint32_t>(
      x1_b1_p0.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                           .sequence_number = 2U,
                           .unknown = 2U,
                           .bit_offset = x1_tail_bits,
                           .skip_count = xello::apu::xma1_packet_skip_eos,
                       }));
  for (std::uint32_t b = 12U; b < 36U; ++b) {
    WriteBitToPacket(x1_b1_p0, xello::apu::xma_packet_header_bits + (b - 12U), sf1.ReadBit(b));
  }
  constexpr std::uint32_t x1_f2_start = xello::apu::xma_packet_header_bits + x1_tail_bits;  // 56
  for (std::uint32_t b = 0U; b < sf2.bit_count(); ++b) {
    WriteBitToPacket(x1_b1_p0, x1_f2_start + b, sf2.ReadBit(b));
  }
  WriteBitsToPacket(x1_b1_p0, x1_f2_start + sf2.bit_count(), 0x7FFFU, 15U);

  mem.CopyToGuest(in_buf0, x1_b0_p0.data(), x1_b0_p0.size());
  mem.CopyToGuest(in_buf0 + xello::apu::xma_packet_size_bytes, x1_b0_p1.data(), x1_b0_p1.size());
  mem.CopyToGuest(in_buf1, x1_b1_p0.data(), x1_b1_p0.size());

  XmaDecoder decoder;
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));

  // 4a. Infinite (255) cross-buffer straddling stereo XMA1 loop with 128-sample seam trim.
  XmaContextData x1_inf{};
  x1_inf.input_buffer_0_ptr = in_buf0;
  x1_inf.input_buffer_0_packet_count = 2U;
  x1_inf.input_buffer_0_valid = true;
  x1_inf.input_buffer_1_ptr = in_buf1;
  x1_inf.input_buffer_1_packet_count = 1U;
  x1_inf.input_buffer_1_valid = true;
  x1_inf.output_buffer_ptr = out_buf0;
  x1_inf.output_buffer_block_count = 31U;
  x1_inf.output_buffer_valid = true;
  x1_inf.subframe_decode_count = 6U;  // Exact 1 trimmed 2-frame pass (3 + 3 subframes)
  x1_inf.loop_start = xello::apu::xma_packet_header_bits;
  x1_inf.loop_end = x1_b0_straddle_bit;
  x1_inf.loop_count = xello::apu::xma_infinite_loop_count;
  x1_inf.loop_subframe_start = 1U;
  x1_inf.loop_subframe_end = 2U;
  x1_inf.sample_rate = 2U;  // 44.1 kHz
  x1_inf.is_stereo = true;
  x1_inf.is_xma1 = true;
  x1_inf.StoreToGuest(mem, ctx_va);

  REQUIRE(decoder.BindContextGuestPtr(0U, ctx_va));
  REQUIRE(decoder.EnableContext(0U));
  CHECK(decoder.context(0U)->is_xma1_codec_active());

  std::uint32_t x1_inf_loops = 0U;
  std::uint32_t x1_inf_subframes = 0U;
  for (int tick = 0; tick < 12; ++tick) {
    XmaContextData cur = XmaContextData::LoadFromGuest(mem, ctx_va);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_va);
    const auto r = decoder.ProcessContext(0U);
    x1_inf_loops += r.loops_taken;
    x1_inf_subframes += r.subframes_written;
    CHECK(r.subframes_written == 6U);
  }
  const XmaContextData x1_inf_after = XmaContextData::LoadFromGuest(mem, ctx_va);
  CHECK(x1_inf_after.loop_count == xello::apu::xma_infinite_loop_count);
  CHECK(x1_inf_after.error_status == 0U);
  CHECK(x1_inf_loops >= 12U);
  CHECK(x1_inf_subframes == 72U);

  // 4b. Finite (2) cross-buffer straddling XMA1 loop where loop_end targets the interior of
  //     Frame 1's straddled tail in buf1 (bit 44 in [32..56)), verifying exact 24 trimmed
  //     subframes (7 frames -> 24 subframes, zero 64-sample shift).
  const std::uint32_t ctx_fin_va = ctx_va + 128U;
  XmaContextData x1_fin{};
  x1_fin.input_buffer_0_ptr = in_buf0;
  x1_fin.input_buffer_0_packet_count = 2U;
  x1_fin.input_buffer_0_valid = true;
  x1_fin.input_buffer_1_ptr = in_buf1;
  x1_fin.input_buffer_1_packet_count = 1U;
  x1_fin.input_buffer_1_valid = true;
  x1_fin.output_buffer_ptr = out_buf1;
  x1_fin.output_buffer_block_count = 31U;
  x1_fin.output_buffer_valid = true;
  x1_fin.subframe_decode_count = 15U;
  x1_fin.loop_start = xello::apu::xma_packet_header_bits;
  x1_fin.loop_end = 44U;  // Inside Frame 1's 24-bit straddled tail [32..56) in buf1!
  x1_fin.loop_count = 2U;
  x1_fin.loop_subframe_start = 1U;
  x1_fin.loop_subframe_end = 2U;
  x1_fin.sample_rate = 0U;  // 24 kHz
  x1_fin.is_stereo = true;
  x1_fin.is_xma1 = true;
  x1_fin.StoreToGuest(mem, ctx_fin_va);

  REQUIRE(decoder.BindContextGuestPtr(1U, ctx_fin_va));
  REQUIRE(decoder.EnableContext(1U));
  CHECK(decoder.context(1U)->is_xma1_codec_active());

  std::uint32_t x1_fin_loops = 0U;
  std::uint32_t x1_fin_frames = 0U;
  std::uint32_t x1_fin_subframes = 0U;
  for (int tick = 0; tick < 8; ++tick) {
    XmaContextData cur = XmaContextData::LoadFromGuest(mem, ctx_fin_va);
    cur.output_buffer_read_offset = cur.output_buffer_write_offset;
    cur.output_buffer_valid = true;
    cur.StoreToGuest(mem, ctx_fin_va);
    const auto r = decoder.ProcessContext(1U);
    x1_fin_loops += r.loops_taken;
    x1_fin_frames += r.frames_decoded;
    x1_fin_subframes += r.subframes_written;
  }
  const XmaContextData x1_fin_after = XmaContextData::LoadFromGuest(mem, ctx_fin_va);
  CHECK(x1_fin_loops == 2U);
  CHECK(x1_fin_frames == 7U);
  CHECK(x1_fin_subframes == 24U);
  CHECK(x1_fin_after.loop_count == 0U);
  CHECK_FALSE(x1_fin_after.input_buffer_0_valid);
  CHECK_FALSE(x1_fin_after.input_buffer_1_valid);
  CHECK(x1_fin_after.error_status == 0U);

  // 4c. Straddled final frame where loop_end == exact exclusive end_in_cursor_buf (bit 56) in
  //     buf1 immediately followed by 0x7FFF sentinel MUST loop cleanly!
  {
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> tail_b1{};
    xello::base::StoreBigEndian<std::uint32_t>(
        tail_b1.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                            .sequence_number = 2U,
                            .unknown = 2U,
                            .bit_offset = x1_tail_bits,
                            .skip_count = xello::apu::xma1_packet_skip_eos,
                        }));
    for (std::uint32_t b = 12U; b < 36U; ++b) {
      WriteBitToPacket(tail_b1, xello::apu::xma_packet_header_bits + (b - 12U), sf1.ReadBit(b));
    }
    WriteBitsToPacket(tail_b1, x1_f2_start, 0x7FFFU, 15U);  // 0x7FFF immediately at bit 56!
    const std::uint32_t tail_b1_va = in_buf1 + 0x4000U;
    mem.CopyToGuest(tail_b1_va, tail_b1.data(), tail_b1.size());

    XmaContextData td{};
    td.input_buffer_0_ptr = in_buf0;
    td.input_buffer_0_packet_count = 2U;
    td.input_buffer_0_valid = true;
    td.input_buffer_1_ptr = tail_b1_va;
    td.input_buffer_1_packet_count = 1U;
    td.input_buffer_1_valid = true;
    td.loop_start = xello::apu::xma_packet_header_bits;
    td.loop_end = x1_f2_start;  // Exact exclusive end (bit 56) before 0x7FFF!
    td.loop_count = 1U;
    td.is_xma1 = true;

    std::optional<std::uint8_t> t_loop_buf;
    XmaContext::ExtractedFrame t_ext{};
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &td, &t_ext, &t_loop_buf));
    CHECK_FALSE(t_ext.crossed_loop_end);
    REQUIRE(XmaContext::ExtractNextFrameFromGuest(mem, &td, &t_ext, &t_loop_buf));
    CHECK(t_ext.crossed_loop_end);
    CHECK(td.loop_count == 0U);
    CHECK(td.current_buffer == 0U);
    CHECK(td.input_buffer_read_offset == xello::apu::xma_packet_header_bits);
  }

  // 5. Clean XMA1 <-> XMA2 codec re-open and cutscene slot reuse on the SAME context slot (slot 0),
  //    testing both Disable->Reset->Reconfigure->Enable AND direct un-reset format/ring switch!
  const std::uint32_t x2_mono_in = in_buf0 + 0x4000U;
  const std::uint32_t x2_stereo_in = in_buf0 + 0x6000U;
  const std::uint32_t x1_mono_in = in_buf0 + 0x8000U;
  const auto write_single_pkt = [&](std::uint32_t guest_dst, bool is_xma1, bool is_stereo,
                                    int frame_count) {
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
    if (is_xma1) {
      xello::base::StoreBigEndian<std::uint32_t>(
          pkt.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                          .sequence_number = 0U,
                          .unknown = 2U,
                          .bit_offset = 0U,
                          .skip_count = xello::apu::xma1_packet_skip_eos,
                      }));
    } else {
      xello::base::StoreBigEndian<std::uint32_t>(
          pkt.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                          .frame_count = static_cast<std::uint8_t>(frame_count),
                          .frame_offset_in_bits = 0U,
                          .packet_metadata = 1U,
                          .packet_skip_count = xello::apu::xma_packet_skip_eos,
                      }));
    }
    std::uint32_t cur = xello::apu::xma_packet_header_bits;
    for (int f = 0; f < frame_count; ++f) {
      const BitWriter fw = is_stereo ? MakeValidXma2StereoFrame(f + 1 < frame_count)
                                     : MakeValidXma2MonoFrame(f + 1 < frame_count);
      for (std::uint32_t b = 0U; b < fw.bit_count(); ++b) {
        WriteBitToPacket(pkt, cur++, fw.ReadBit(b));
      }
    }
    WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
    mem.CopyToGuest(guest_dst, pkt.data(), pkt.size());
  };
  write_single_pkt(x2_mono_in, false, false, 4);
  write_single_pkt(x2_stereo_in, false, true, 4);
  write_single_pkt(x1_mono_in, true, false, 4);

  struct ReuseStage {
    bool is_xma1;
    bool is_stereo;
    std::uint8_t rate_code;
    std::uint32_t in_va;
    std::uint32_t out_va;
    bool use_reset;
  };
  const std::array<ReuseStage, 6> stages = {{
      {.is_xma1 = false,
       .is_stereo = true,
       .rate_code = 3U,
       .in_va = x2_stereo_in,
       .out_va = out_buf1,
       .use_reset = true},
      {.is_xma1 = true,
       .is_stereo = false,
       .rate_code = 0U,
       .in_va = x1_mono_in,
       .out_va = out_buf0,
       .use_reset = false},
      {.is_xma1 = false,
       .is_stereo = false,
       .rate_code = 1U,
       .in_va = x2_mono_in,
       .out_va = out_buf1,
       .use_reset = true},
      {.is_xma1 = true,
       .is_stereo = true,
       .rate_code = 2U,
       .in_va = in_buf0,
       .out_va = out_buf0,
       .use_reset = false},
      {.is_xma1 = false,
       .is_stereo = true,
       .rate_code = 3U,
       .in_va = x2_stereo_in,
       .out_va = out_buf1,
       .use_reset = true},
      {.is_xma1 = true,
       .is_stereo = false,
       .rate_code = 3U,
       .in_va = x1_mono_in,
       .out_va = out_buf0,
       .use_reset = true},
  }};

  for (const ReuseStage& st : stages) {
    if (st.use_reset) {
      REQUIRE(decoder.DisableContext(0U));
      REQUIRE(decoder.ResetContext(0U));
      CHECK(decoder.context(0U)->pending_subframe_count() == 0U);
      CHECK(decoder.context(0U)->pending_frame_window_count() == 0U);
    }

    XmaContextData d{};
    d.input_buffer_0_ptr = st.in_va;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.output_buffer_ptr = st.out_va;
    d.output_buffer_block_count = 4U;  // Small ring intentionally leaves pending subframes!
    d.output_buffer_valid = true;
    d.subframe_decode_count = 2U;
    d.sample_rate = st.rate_code;
    d.is_stereo = st.is_stereo;
    d.is_xma1 = st.is_xma1;
    d.StoreToGuest(mem, ctx_va);

    if (st.use_reset) {
      REQUIRE(decoder.EnableContext(0U));
      CHECK(decoder.context(0U)->is_xma1_codec_active() == st.is_xma1);
    }

    const auto r = decoder.ProcessContext(0U);
    CHECK(r.did_work);
    CHECK(r.frames_decoded >= 1U);
    CHECK(r.subframes_written >= 1U);
    CHECK(decoder.context(0U)->is_xma1_codec_active() == st.is_xma1);
    CHECK(XmaContextData::LoadFromGuest(mem, ctx_va).error_status == 0U);
    CHECK(decoder.CaptureStats().muted_contexts == 0U);
  }

  decoder.Shutdown();
}

TEST_CASE(
    "Sprint11: 128-voice & 320-voice concurrent XMA1/XMA2 saturation and rapid cutscene "
    "reset/reuse soak",
    "[apu][xma][vdsp][rt][sprint11]") {
  REQUIRE(xello::apu::HasXma2Decoder());

  for (const std::uint32_t voice_count : {128U, xello::apu::max_xma_contexts}) {
    DYNAMIC_SECTION("Concurrent saturation + rapid cutscene reuse at " << voice_count
                                                                       << " voices") {
      Memory mem;
      REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

      constexpr std::uint32_t out_blocks_per_voice = 8U;
      constexpr std::uint32_t out_stride_bytes = out_blocks_per_voice * 512U;
      const std::uint32_t ctx_table_ptr =
          mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
      const std::uint32_t in_pool_ptr =
          mem.AllocatePhysical(0x20000U, 4096U, PageAccess::kReadWrite);
      const std::uint32_t out_pool_ptr = mem.AllocatePhysical(
          voice_count * out_stride_bytes + 0x10000U, 4096U, PageAccess::kReadWrite);
      REQUIRE(ctx_table_ptr != 0U);
      REQUIRE(in_pool_ptr != 0U);
      REQUIRE(out_pool_ptr != 0U);

      // Build 4 real looping packets: XMA1 mono, XMA1 stereo, XMA2 mono, XMA2 stereo.
      const auto build_loop_pkt = [](bool is_xma1, bool is_stereo, std::uint32_t* out_loop_end) {
        std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
        if (is_xma1) {
          xello::base::StoreBigEndian<std::uint32_t>(
              pkt.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                              .sequence_number = 0U,
                              .unknown = 2U,
                              .bit_offset = 0U,
                              .skip_count = xello::apu::xma1_packet_skip_eos,
                          }));
        } else {
          xello::base::StoreBigEndian<std::uint32_t>(
              pkt.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                              .frame_count = 4U,
                              .frame_offset_in_bits = 0U,
                              .packet_metadata = 1U,
                              .packet_skip_count = xello::apu::xma_packet_skip_eos,
                          }));
        }
        std::uint32_t cur = xello::apu::xma_packet_header_bits;
        for (int f = 0; f < 4; ++f) {
          const BitWriter fw =
              is_stereo ? MakeValidXma2StereoFrame(f < 3) : MakeValidXma2MonoFrame(f < 3);
          for (std::uint32_t b = 0U; b < fw.bit_count(); ++b) {
            WriteBitToPacket(pkt, cur++, fw.ReadBit(b));
          }
        }
        *out_loop_end = cur;
        WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
        return pkt;
      };

      std::array<std::uint32_t, 4> pkt_vas{};
      std::array<std::uint32_t, 4> pkt_loop_ends{};
      for (std::uint32_t kind = 0U; kind < 4U; ++kind) {
        const bool is_xma1 = (kind & 2U) != 0U;
        const bool is_stereo = (kind & 1U) != 0U;
        const auto pkt = build_loop_pkt(is_xma1, is_stereo, &pkt_loop_ends[kind]);
        pkt_vas[kind] = in_pool_ptr + (kind * 0x4000U);
        mem.CopyToGuest(pkt_vas[kind], pkt.data(), pkt.size());
      }

      const auto write_voice_ctx = [&](std::uint32_t id, std::uint32_t kind,
                                       std::uint8_t rate_code) {
        const bool is_xma1 = (kind & 2U) != 0U;
        const bool is_stereo = (kind & 1U) != 0U;
        XmaContextData d{};
        d.input_buffer_0_ptr = pkt_vas[kind];
        d.input_buffer_0_packet_count = 1U;
        d.input_buffer_0_valid = true;
        d.output_buffer_ptr = out_pool_ptr + (id * out_stride_bytes);
        d.output_buffer_block_count = static_cast<std::uint8_t>(out_blocks_per_voice);
        d.output_buffer_valid = true;
        d.subframe_decode_count = 4U;
        d.sample_rate = rate_code;
        d.is_stereo = is_stereo;
        d.is_xma1 = is_xma1;
        d.loop_start = xello::apu::xma_packet_header_bits;
        d.loop_end = pkt_loop_ends[kind];
        d.loop_count = xello::apu::xma_infinite_loop_count;
        d.StoreToGuest(mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
      };

      for (std::uint32_t id = 0U; id < voice_count; ++id) {
        write_voice_ctx(id, id & 3U, static_cast<std::uint8_t>(id & 3U));
      }

      XmaDecoder decoder;
      XmaDecoderConfig cfg{};
      cfg.enable_worker_thread = true;
      cfg.worker_cadence_us = 1000U;
      REQUIRE(decoder.Initialize(&mem, cfg));
      REQUIRE(decoder.IsWorkerRunning());

      // Configure table & enable all `voice_count` voices via batched 320-bit MMIO mask writes!
      mem.Write<std::uint32_t>(
          xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_context_array_ptr, ctx_table_ptr);
      const std::uint32_t mask_words = (voice_count + 31U) / 32U;
      for (std::uint32_t w = 0U; w < mask_words; ++w) {
        const std::uint32_t rem = voice_count - (w * 32U);
        const std::uint32_t mask = (rem >= 32U) ? 0xFFFFFFFFU : ((1U << rem) - 1U);
        mem.Write<std::uint32_t>(
            xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_enable_mask_base + (w * 4U),
            std::byteswap(mask));
      }

      // 1. Fair scheduling check: EVERY SINGLE VOICE 0..voice_count-1 (including 64..319!) MUST
      //    decode frames & write subframes without starvation!
      REQUIRE(WaitUntil(
          [&]() {
            for (std::uint32_t id = 0U; id < voice_count; ++id) {
              if (decoder.context(id)->total_subframes_written() < 4U) {
                return false;
              }
            }
            return true;
          },
          std::chrono::milliseconds(10000)));

      // 2. Drive continuous consumer + SPSC ring + AUHAL RT render + concurrent rapid cutscene
      //    Disable -> Reset -> Reconfigure (flipping XMA1 <-> XMA2, mono <-> stereo, rate) ->
      //    Enable and Lock -> Unlock churn across high-index & low-index voices!
      xello::apu::SpscAudioRingBuffer ring(4U);
      xello::apu::AuhalDriver driver(&ring);
      REQUIRE(driver.StartHeadless(
          xello::apu::AuhalDriverConfig{.requested_buffer_frames = 256U, .force_stereo = true}));

      // Create 5 representative multi-rate resamplers (22.05 / 24 / 32 / 44.1 / 48 kHz -> 48 kHz)
      // mixed into the AUHAL SPSC ring alongside the 128/320 live XMA contexts.
      constexpr std::array<std::uint32_t, 5> mix_rates = {22050U, 24000U, 32000U, 44100U, 48000U};
      std::array<std::unique_ptr<xello::apu::MultiRateResampler>, 5> mix_rs;
      std::array<double, 5> synth_phases{};
      for (std::size_t r = 0U; r < mix_rates.size(); ++r) {
        mix_rs[r] = std::make_unique<xello::apu::MultiRateResampler>(xello::apu::MultiRateConfig{
            .source_rate_hz = mix_rates[r],
            .target_rate_hz = xello::apu::xaudio_sample_rate_hz,
            .channels = 2U,
        });
      }

      constexpr double two_pi = 2.0 * std::numbers::pi;
      std::array<std::int16_t, xello::apu::xma_samples_per_subframe * 2U> pcm_sf{};
      std::array<float, xello::apu::xaudio_frame_samples * 2U> rt_out{};

      const auto push_mixed_quantum = [&]() {
        xello::apu::AudioFrame frame{};
        frame.Clear();
        for (std::size_t r = 0U; r < mix_rates.size(); ++r) {
          while (mix_rs[r]->AvailableInputFrames() < 384U) {
            const double inc = (two_pi * (220.0 + (80.0 * static_cast<double>(r)))) /
                               static_cast<double>(mix_rates[r]);
            for (std::uint32_t s = 0U; s < xello::apu::xma_samples_per_subframe; ++s) {
              const auto v = static_cast<std::int16_t>(
                  std::lrintf(18000.0F * static_cast<float>(std::sin(synth_phases[r]))));
              synth_phases[r] += inc;
              if (synth_phases[r] >= two_pi) {
                synth_phases[r] -= two_pi;
              }
              pcm_sf[s * 2U] = v;
              pcm_sf[(s * 2U) + 1U] = v;
            }
            REQUIRE(mix_rs[r]->PushInterleavedPcm16(pcm_sf.data(), 2U,
                                                    xello::apu::xma_samples_per_subframe) ==
                    xello::apu::xma_samples_per_subframe);
          }
          REQUIRE(mix_rs[r]->MixIntoFrame(&frame, 0.16F, xello::apu::xaudio_frame_samples, false) ==
                  xello::apu::xaudio_frame_samples);
        }
        REQUIRE(ring.TryPush(frame));
      };

      // Pre-fill 2 quanta so RT steady state has 0 underruns.
      push_mixed_quantum();
      push_mixed_quantum();

      const auto atomic_read_guest_be32 = [&](std::uint32_t guest_va) noexcept {
        std::atomic_ref<std::uint32_t> word(
            *reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(guest_va)));
        return std::byteswap(word.load(std::memory_order_acquire));
      };
      const auto atomic_write_guest_be32 = [&](std::uint32_t guest_va,
                                               std::uint32_t host_val) noexcept {
        std::atomic_ref<std::uint32_t> word(
            *reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(guest_va)));
        word.store(std::byteswap(host_val), std::memory_order_release);
      };

      constexpr std::uint32_t soak_rounds = 24U;
      std::uint64_t heap_after_warmup = 0U;
      for (std::uint32_t round = 0U; round < soak_rounds; ++round) {
        // Advance guest output ring read offsets across ALL voices so worker decodes continuously.
        for (std::uint32_t id = 0U; id < voice_count; ++id) {
          const std::uint32_t ctx_va = ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes);
          const auto w0 = atomic_read_guest_be32(ctx_va + 0U);
          const auto write_off = static_cast<std::uint8_t>((w0 >> 27U) & 0x1FU);
          atomic_write_guest_be32(ctx_va + (9U * 4U), write_off);
          const auto w1_peek = atomic_read_guest_be32(ctx_va + 4U);
          if ((w1_peek & (1U << 31U)) == 0U) {
            REQUIRE(decoder.LockContext(id));
            const auto w1_locked = atomic_read_guest_be32(ctx_va + 4U);
            atomic_write_guest_be32(ctx_va + 4U, w1_locked | (1U << 31U));
            REQUIRE(decoder.UnlockContext(id));
          }
        }

        // Rapid cutscene context reuse wave on 16 voices per round (flipping XMA1 <-> XMA2,
        // mono <-> stereo, sample rate) + Lock/Unlock contention on 8 other voices!
        const std::uint32_t reuse_base = (round * 16U) % voice_count;
        for (std::uint32_t k = 0U; k < 16U; ++k) {
          const std::uint32_t id = (reuse_base + k) % voice_count;
          REQUIRE(decoder.DisableContext(id));
          REQUIRE(decoder.ResetContext(id));
          CHECK(decoder.context(id)->pending_subframe_count() == 0U);
          CHECK(decoder.context(id)->pending_frame_window_count() == 0U);
          const std::uint32_t next_kind = (id + round + 1U) & 3U;
          const auto next_rate = static_cast<std::uint8_t>((id + round) & 3U);
          write_voice_ctx(id, next_kind, next_rate);
          REQUIRE(decoder.EnableContext(id));
        }

        const std::uint32_t lock_base = ((round * 16U) + 64U) % voice_count;
        for (std::uint32_t k = 0U; k < 8U; ++k) {
          const std::uint32_t id = (lock_base + k) % voice_count;
          REQUIRE(decoder.LockContext(id));
          REQUIRE(decoder.UnlockContext(id));
        }

        // Batch-kick all active voices via 32-bit MMIO mask bank writes.
        for (std::uint32_t w = 0U; w < mask_words; ++w) {
          const std::uint32_t rem = voice_count - (w * 32U);
          const std::uint32_t mask = (rem >= 32U) ? 0xFFFFFFFFU : ((1U << rem) - 1U);
          mem.Write<std::uint32_t>(
              xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base + (w * 4U),
              std::byteswap(mask));
        }

        push_mixed_quantum();
        driver.RenderForTest(rt_out.data(), xello::apu::xaudio_frame_samples);
        for (const float s : rt_out) {
          REQUIRE(std::isfinite(s));
        }
        if (round == 3U) {
          heap_after_warmup = CurrentLiveHeapBytes();
        }
      }

      const std::uint64_t heap_after_soak = CurrentLiveHeapBytes();
      if (heap_after_warmup > 0U && heap_after_soak > heap_after_warmup) {
        const std::uint64_t heap_growth_bytes = heap_after_soak - heap_after_warmup;
#if defined(__has_feature) && (__has_feature(address_sanitizer) || __has_feature(thread_sanitizer))
        constexpr std::uint64_t max_allowed_heap_growth = 128ULL * 1024ULL * 1024ULL;
#else
        // Exact live malloc bytes across 320 XMA1<->XMA2 codec re-opens (each XMADecodeCtx is
        // ~5.7 MiB, so even a single leaked codec context would exceed 4 MiB immediately).
        constexpr std::uint64_t max_allowed_heap_growth = 4ULL * 1024ULL * 1024ULL;
#endif
        INFO("heap_after_warmup=" << heap_after_warmup << " heap_after_soak=" << heap_after_soak
                                  << " heap_growth_bytes=" << heap_growth_bytes);
        CHECK(heap_growth_bytes <= max_allowed_heap_growth);
      }

      // Confirm post-churn voices continue decoding smoothly while the guest drains output rings.
      const std::uint64_t frames_before = decoder.CaptureStats().frames_decoded;
      REQUIRE(WaitUntil(
          [&]() {
            for (std::uint32_t id = 0U; id < voice_count; ++id) {
              const std::uint32_t ctx_va =
                  ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes);
              const auto w0 = atomic_read_guest_be32(ctx_va + 0U);
              const auto write_off = static_cast<std::uint8_t>((w0 >> 27U) & 0x1FU);
              atomic_write_guest_be32(ctx_va + (9U * 4U), write_off);
              const auto w1_peek = atomic_read_guest_be32(ctx_va + 4U);
              if ((w1_peek & (1U << 31U)) == 0U && decoder.LockContext(id)) {
                const auto w1_locked = atomic_read_guest_be32(ctx_va + 4U);
                atomic_write_guest_be32(ctx_va + 4U, w1_locked | (1U << 31U));
                (void)decoder.UnlockContext(id);
              }
            }
            return decoder.CaptureStats().frames_decoded > frames_before + voice_count;
          },
          std::chrono::milliseconds(5000)));

      const auto stats = decoder.CaptureStats();
      INFO("voice_count=" << voice_count << " active=" << stats.contexts_active << " frames="
                          << stats.frames_decoded << " subframes=" << stats.subframes_written
                          << " cycles=" << stats.worker_cycles
                          << " contention_skips=" << stats.worker_lock_contention_skips
                          << " notify_fast=" << stats.notify_fast_paths
                          << " last_cycle_us=" << stats.last_cycle_duration_us
                          << " max_cycle_us=" << stats.max_cycle_duration_us);
      CHECK(stats.contexts_active == voice_count);
      CHECK(stats.muted_contexts == 0U);
      CHECK(ring.underruns() == 0U);
      CHECK(ring.overruns() == 0U);

      // Verify every single voice (0..voice_count-1) decoded frames & wrote subframes with 0 error.
      for (std::uint32_t id = 0U; id < voice_count; ++id) {
        CHECK(decoder.context(id)->total_frames_decoded() >= 1U);
        CHECK(decoder.context(id)->total_subframes_written() >= 4U);
        const XmaContextData after = XmaContextData::LoadFromGuest(
            mem, ctx_table_ptr + (id * xello::apu::xma_context_guest_bytes));
        CHECK(after.error_status == 0U);
      }

      driver.Stop();
      decoder.Shutdown();
    }
  }
}

TEST_CASE(
    "Sprint11: Authentic retail Xbox 360 XMA LE MMIO register map, Forza 4 raw 10-word layout, "
    "29-bit physical DMA, and 256-byte stereo output ring bounds",
    "[apu][xma][sprint11]") {
  // 1. Anchor PackWords/UnpackWords directly to raw Forza Motorsport 4 retail XDK hex words!
  std::array<std::uint32_t, xello::apu::xma_context_word_count> raw_words{};
  raw_words[0U] = 0x02300001U;  // in0_pkts=1, loop=0, in0_v=1, in1_v=1, out_blks=8, out_w=0
  raw_words[1U] = 0x90400001U;  // in1_pkts=1, sf_dec=4, rate=2 (44.1kHz), stereo=0, out_v=1
  raw_words[2U] = 0x00000020U;  // in_read_offset=32
  raw_words[3U] = 0x00000020U;  // loop_start=32
  raw_words[4U] = 0x80001234U;  // cur_buf=1, loop_end=0x1234
  raw_words[5U] = 0x15E45800U;  // raw 29-bit physical in0_ptr
  raw_words[6U] = 0x15E46000U;  // raw 29-bit physical in1_ptr
  raw_words[7U] = 0x15E44100U;  // raw 29-bit physical out_ptr
  raw_words[8U] = 0x15E44900U;  // work_buffer_ptr (exactly out_ptr + 8 * 256 = +0x800!)
  raw_words[9U] = 0x00000003U;  // out_read_offset=3, err_status=0, err_set=0

  const XmaContextData f4 = XmaContextData::UnpackWords(raw_words);
  CHECK(f4.input_buffer_0_packet_count == 1U);
  CHECK(f4.input_buffer_1_packet_count == 1U);
  CHECK(f4.input_buffer_0_valid);
  CHECK(f4.input_buffer_1_valid);
  CHECK(f4.output_buffer_block_count == 8U);
  CHECK(f4.output_buffer_write_offset == 0U);
  CHECK(f4.subframe_decode_count == 4U);
  CHECK(f4.subframe_skip_count == 0U);
  CHECK(f4.sample_rate == 2U);
  CHECK(f4.SampleRateHz() == 44100U);
  CHECK_FALSE(f4.is_stereo);
  CHECK_FALSE(f4.is_xma1);
  CHECK(f4.output_buffer_valid);
  CHECK(f4.input_buffer_read_offset == 32U);
  CHECK(f4.loop_start == 32U);
  CHECK(f4.loop_end == 0x1234U);
  CHECK(f4.current_buffer == 1U);
  CHECK(f4.input_buffer_0_ptr == 0x15E45800U);
  CHECK(f4.input_buffer_1_ptr == 0x15E46000U);
  CHECK(f4.output_buffer_ptr == 0x15E44100U);
  CHECK(f4.work_buffer_ptr == 0x15E44900U);
  CHECK(f4.output_buffer_read_offset == 3U);

  std::array<std::uint32_t, xello::apu::xma_context_word_count> repacked{};
  f4.PackWords(&repacked);
  for (std::uint32_t i = 0U; i < 10U; ++i) {
    CHECK(repacked[i] == raw_words[i]);
  }

  // Verify Word 1 loop_subframe_start [19:17] and loop_subframe_end [13:12] exact bit positions.
  std::array<std::uint32_t, xello::apu::xma_context_word_count> loop_sf_words{};
  loop_sf_words[1U] = (3U << 12U) | (5U << 17U) | (1U << 29U) | (1U << 31U);
  const XmaContextData loop_sf = XmaContextData::UnpackWords(loop_sf_words);
  CHECK(loop_sf.loop_subframe_end == 3U);
  CHECK(loop_sf.loop_subframe_start == 5U);
  CHECK(loop_sf.is_stereo);
  CHECK(loop_sf.output_buffer_valid);

  // 2. Authentic retail LE MMIO map (0x1800, 0x1804, 0x1818, 0x181C, 0x1940, 0x1A40, 0x1A80) +
  //    29-bit physical DMA resolution + 256-byte stereo ring bounds (zero overwrite into
  //    immediately adjacent work_buffer_ptr!).
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t ctx_table_va = mem.AllocatePhysical(0x10000U, 65536U, PageAccess::kReadWrite);
  const std::uint32_t in_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_and_work_va =
      mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_table_va != 0U);
  REQUIRE(in_va != 0U);
  REQUIRE(out_and_work_va != 0U);

  // Place a valid stereo XMA2 packet (2 stereo frames) at in_va.
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
  const XmaPacketHeader hdr{
      .frame_count = 2U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 1U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(pkt.data(), xello::apu::PackXmaPacketHeader(hdr));
  std::uint32_t cur = xello::apu::xma_packet_header_bits;
  const BitWriter sf0 = MakeValidXma2StereoFrame(true);
  for (std::uint32_t b = 0U; b < sf0.bit_count(); ++b) {
    WriteBitToPacket(pkt, cur++, sf0.ReadBit(b));
  }
  const BitWriter sf1 = MakeValidXma2StereoFrame(false);
  for (std::uint32_t b = 0U; b < sf1.bit_count(); ++b) {
    WriteBitToPacket(pkt, cur++, sf1.ReadBit(b));
  }
  WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
  mem.CopyToGuest(in_va, pkt.data(), pkt.size());

  // 8 hardware output blocks = 8 * 256 = 2048 bytes, followed immediately by canary work buffer.
  constexpr std::uint32_t ring_blocks = 8U;
  constexpr std::uint32_t ring_bytes = ring_blocks * xello::apu::xma_output_block_bytes;
  const std::uint32_t work_va = out_and_work_va + ring_bytes;
  constexpr std::uint32_t work_canary_words = 128U;
  for (std::uint32_t i = 0U; i < work_canary_words; ++i) {
    mem.Write<std::uint32_t>(work_va + (i * 4U), 0xDEADBEEFU ^ i);
  }

  // Pass raw 29-bit physical RAM addresses (matching retail MmGetPhysicalAddress).
  const std::uint32_t ctx_table_phys = Memory::PhysicalMirrorToPhysical(ctx_table_va);
  const std::uint32_t in_phys = Memory::PhysicalMirrorToPhysical(in_va);
  const std::uint32_t out_phys = Memory::PhysicalMirrorToPhysical(out_and_work_va);
  const std::uint32_t work_phys = Memory::PhysicalMirrorToPhysical(work_va);

  XmaContextData ctx_d{};
  ctx_d.input_buffer_0_ptr = in_phys;
  ctx_d.input_buffer_0_packet_count = 1U;
  ctx_d.input_buffer_0_valid = true;
  ctx_d.output_buffer_ptr = out_phys;
  ctx_d.work_buffer_ptr = work_phys;
  ctx_d.output_buffer_block_count = static_cast<std::uint8_t>(ring_blocks);
  ctx_d.output_buffer_valid = true;
  ctx_d.subframe_decode_count = 4U;
  ctx_d.sample_rate = 3U;
  ctx_d.is_stereo = true;
  ctx_d.StoreToGuest(mem, ctx_table_va);

  XmaDecoder decoder;
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));

  // Program 0x7FEA1800 via retail LE stwbrx, verify lwbrx readback returns 29-bit physical base.
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_context_array_ptr,
                           std::byteswap(ctx_table_phys));
  CHECK(std::byteswap(mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                              xello::apu::xma_mmio_context_array_ptr)) ==
        ctx_table_phys);

  // Writing 0x7FEA1804 HardwareControl (0x02000000 / 0x03000000) must NOT spuriously enable ctx 0.
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_hardware_control,
                           0x03000000U);
  CHECK(mem.Read<std::uint32_t>(xello::apu::xma_mmio_base_addr +
                                xello::apu::xma_mmio_hardware_control) == 0x03000000U);
  CHECK(decoder.CaptureStats().contexts_active == 0U);

  // Polling 0x7FEA1818 CurrentContextIndex rotates across 0..319 with bit 9 (0x200) ALWAYS clear.
  const std::uint32_t poll0 = std::byteswap(mem.Read<std::uint32_t>(
      xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_current_context));
  const std::uint32_t poll1 = std::byteswap(mem.Read<std::uint32_t>(
      xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_current_context));
  CHECK(poll0 != poll1);
  CHECK((poll0 & 0x200U) == 0U);
  CHECK((poll1 & 0x200U) == 0U);
  CHECK(poll1 < xello::apu::max_xma_contexts);

  // Kick context 0 via retail LE 0x7FEA1940, tick & consume ring until stereo stream drains.
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base,
                           std::byteswap(1U << 0U));
  CHECK(decoder.context(0U)->is_enabled());

  std::uint32_t total_blocks_consumed = 0U;
  for (int iter = 0; iter < 16; ++iter) {
    (void)decoder.ProcessContext(0U);
    XmaContextData snap = XmaContextData::LoadFromGuest(mem, ctx_table_va);
    CHECK(snap.error_status == 0U);
    CHECK(snap.output_buffer_write_offset < ring_blocks);
    const std::uint32_t delta =
        (snap.output_buffer_write_offset + ring_blocks - snap.output_buffer_read_offset) %
        ring_blocks;
    if (delta > 0U || !snap.output_buffer_valid) {
      total_blocks_consumed += (delta > 0U) ? delta : ring_blocks;
      snap.output_buffer_read_offset = snap.output_buffer_write_offset;
      snap.output_buffer_valid = true;
      snap.StoreToGuest(mem, ctx_table_va);
    }
    if (!snap.input_buffer_0_valid && decoder.context(0U)->pending_subframe_count() == 0U) {
      break;
    }
  }
  CHECK(decoder.context(0U)->total_frames_decoded() == 2U);
  CHECK(total_blocks_consumed >= 8U);

  // Adjacent work_buffer_ptr memory MUST be 100% untouched (zero 512-byte stereo overflow!).
  for (std::uint32_t i = 0U; i < work_canary_words; ++i) {
    CHECK(mem.Read<std::uint32_t>(work_va + (i * 4U)) == (0xDEADBEEFU ^ i));
  }

  // Retail 0x7FEA1A40 ContextLock locks & disables; 0x7FEA1A80 ContextClear resets decoder state
  // WITHOUT zeroing guest-owned RAM words (matching XMAPlaybackAllocateContexts).
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_lock_mask_base,
                           std::byteswap(1U << 0U));
  CHECK(decoder.context(0U)->is_locked());
  CHECK_FALSE(decoder.context(0U)->is_enabled());

  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_clear_mask_base,
                           std::byteswap(1U << 0U));
  CHECK_FALSE(decoder.context(0U)->is_locked());
  CHECK_FALSE(decoder.context(0U)->is_enabled());
  CHECK(XmaContextData::LoadFromGuest(mem, ctx_table_va).output_buffer_ptr == out_phys);

  decoder.Shutdown();
}

TEST_CASE(
    "Sprint11: Short one-shot XMA2 confirm-chime contexts complete and drain cleanly without "
    "stalling",
    "[apu][xma][sprint11]") {
  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  constexpr std::uint32_t chime_voices = 6U;
  const std::uint32_t ctx_table_va = mem.AllocatePhysical(0x10000U, 65536U, PageAccess::kReadWrite);
  const std::uint32_t chime_pkt_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_pool_va = mem.AllocatePhysical(0x20000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_table_va != 0U);
  REQUIRE(chime_pkt_va != 0U);
  REQUIRE(out_pool_va != 0U);

  // Build a short 1-frame one-shot stereo XMA2 confirm chime (packet_skip_count = 0xFF EOS).
  std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
  const XmaPacketHeader hdr{
      .frame_count = 1U,
      .frame_offset_in_bits = 0U,
      .packet_metadata = 1U,
      .packet_skip_count = xello::apu::xma_packet_skip_eos,
  };
  xello::base::StoreBigEndian<std::uint32_t>(pkt.data(), xello::apu::PackXmaPacketHeader(hdr));
  std::uint32_t cur = xello::apu::xma_packet_header_bits;
  const BitWriter frame = MakeValidXma2StereoFrame(true);
  for (std::uint32_t b = 0U; b < frame.bit_count(); ++b) {
    WriteBitToPacket(pkt, cur++, frame.ReadBit(b));
  }
  WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
  mem.CopyToGuest(chime_pkt_va, pkt.data(), pkt.size());

  const std::uint32_t ctx_table_phys = Memory::PhysicalMirrorToPhysical(ctx_table_va);
  const std::uint32_t chime_pkt_phys = Memory::PhysicalMirrorToPhysical(chime_pkt_va);
  constexpr std::uint32_t out_blocks = 25U;  // Matches RE:Rev2 25-block stereo rings.
  constexpr std::uint32_t out_stride = 0x2000U;

  for (std::uint32_t i = 0U; i < chime_voices; ++i) {
    XmaContextData d{};
    d.input_buffer_0_ptr = chime_pkt_phys;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.input_buffer_read_offset = xello::apu::xma_packet_header_bits;
    d.output_buffer_ptr = Memory::PhysicalMirrorToPhysical(out_pool_va + (i * out_stride));
    d.output_buffer_block_count = static_cast<std::uint8_t>(out_blocks);
    d.output_buffer_valid = true;
    d.subframe_decode_count = 4U;
    d.sample_rate = 3U;
    d.is_stereo = true;
    d.StoreToGuest(mem, ctx_table_va + (i * xello::apu::xma_context_guest_bytes));
  }

  XmaDecoder decoder;
  REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_context_array_ptr,
                           std::byteswap(ctx_table_phys));
  mem.Write<std::uint32_t>(xello::apu::xma_mmio_base_addr + xello::apu::xma_mmio_kick_mask_base,
                           std::byteswap((1U << chime_voices) - 1U));

  for (int tick = 0; tick < 8; ++tick) {
    (void)decoder.TickOnce();
    for (std::uint32_t i = 0U; i < chime_voices; ++i) {
      const std::uint32_t slot_va = ctx_table_va + (i * xello::apu::xma_context_guest_bytes);
      XmaContextData snap = XmaContextData::LoadFromGuest(mem, slot_va);
      if (snap.output_buffer_read_offset != snap.output_buffer_write_offset ||
          !snap.output_buffer_valid) {
        snap.output_buffer_read_offset = snap.output_buffer_write_offset;
        snap.output_buffer_valid = true;
        snap.StoreToGuest(mem, slot_va);
      }
    }
  }

  // Every single one-shot chime context MUST finish cleanly: 0 errors, input_buffer_0_valid
  // cleared, 0 pending subframes stranded, and real subframes delivered.
  for (std::uint32_t i = 0U; i < chime_voices; ++i) {
    const XmaContextData after = XmaContextData::LoadFromGuest(
        mem, ctx_table_va + (i * xello::apu::xma_context_guest_bytes));
    CHECK(after.error_status == 0U);
    CHECK_FALSE(after.input_buffer_0_valid);
    CHECK(decoder.context(i)->total_frames_decoded() == 1U);
    CHECK(decoder.context(i)->total_subframes_written() > 0U);
    CHECK(decoder.context(i)->pending_subframe_count() == 0U);
  }

  decoder.Shutdown();
}

TEST_CASE(
    "Sprint13 [P0-APU-01][P1-APU-02..03]: WMAPro 0-holdback short cues, 1:1 loop trims, clean "
    "trim_start reset, external seek flush, and Word 0/1/9 CAS race",
    "[apu][xma][sprint13]") {
  REQUIRE(xello::apu::HasXma2Decoder());

  Memory mem;
  REQUIRE(mem.Initialize(MemoryConfig{.protect_zero = true}));

  const std::uint32_t ctx_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_a_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t in_b_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  const std::uint32_t out_va = mem.AllocatePhysical(0x10000U, 4096U, PageAccess::kReadWrite);
  REQUIRE(ctx_va != 0U);
  REQUIRE(in_a_va != 0U);
  REQUIRE(in_b_va != 0U);
  REQUIRE(out_va != 0U);

  // 1. [P0-APU-01] Short <= 8-frame XMA1 & XMA2 cues WITHOUT EOS (packet_skip_count = 0,
  //    not 0xFF/0x7FF) MUST emit every 512-sample frame immediately with ZERO 4,096-sample
  //    AVAudioFifo holdback!
  for (const bool is_xma1 : {false, true}) {
    for (const std::uint32_t frame_count : {1U, 3U, 7U}) {
      std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
      if (!is_xma1) {
        xello::base::StoreBigEndian<std::uint32_t>(
            pkt.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                            .frame_count = static_cast<std::uint8_t>(frame_count),
                            .frame_offset_in_bits = 0U,
                            .packet_metadata = 1U,
                            .packet_skip_count = 0U,  // NO EOS!
                        }));
      } else {
        xello::base::StoreBigEndian<std::uint32_t>(
            pkt.data(), xello::apu::PackXma1PacketHeader(xello::apu::Xma1PacketHeader{
                            .sequence_number = 0U,
                            .unknown = 2U,
                            .bit_offset = 0U,
                            .skip_count = 0U,  // NO EOS!
                        }));
      }
      std::uint32_t cur = xello::apu::xma_packet_header_bits;
      for (std::uint32_t i = 0U; i < frame_count; ++i) {
        const BitWriter f = MakeValidXma2MonoFrame(true);
        for (std::uint32_t b = 0U; b < f.bit_count(); ++b) {
          WriteBitToPacket(pkt, cur++, f.ReadBit(b));
        }
      }
      WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
      mem.CopyToGuest(in_a_va, pkt.data(), pkt.size());

      XmaContextData d{};
      d.input_buffer_0_ptr = in_a_va;
      d.input_buffer_0_packet_count = 1U;
      d.input_buffer_0_valid = true;
      d.output_buffer_ptr = out_va;
      d.output_buffer_block_count = 31U;
      d.output_buffer_valid = true;
      // Hardware Word 0 `subframe_decode_count` is a 4-bit field (max 15 subframes per Work()).
      d.subframe_decode_count = 15U;
      d.sample_rate = 3U;
      d.is_stereo = false;
      d.is_xma1 = is_xma1;
      d.StoreToGuest(mem, ctx_va);

      XmaDecoder decoder;
      REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
      REQUIRE(decoder.BindContextGuestPtr(0U, ctx_va));
      REQUIRE(decoder.EnableContext(0U));

      std::uint32_t total_frames = 0U;
      std::uint32_t total_subframes = 0U;
      const std::uint32_t expected_subframes = frame_count * xello::apu::xma_subframes_per_frame;
      const std::uint32_t max_cycles = (expected_subframes + 14U) / 15U;
      for (std::uint32_t c = 0U; c < max_cycles; ++c) {
        const auto r = decoder.ProcessContext(0U);
        total_frames += r.frames_decoded;
        total_subframes += r.subframes_written;
      }
      CHECK(total_frames == frame_count);
      CHECK(total_subframes == expected_subframes);
      CHECK(decoder.context(0U)->pending_frame_window_count() == 0U);
      CHECK(decoder.context(0U)->pending_subframe_count() == 0U);
      CHECK(XmaContextData::LoadFromGuest(mem, ctx_va).error_status == 0U);
      decoder.Shutdown();
    }
  }

  // 2. [P0-APU-01] Exact 1:1 FrameSubframeWindow alignment on looping streams (ZERO +1 shift!):
  //    Decode 1 frame per Work() call and verify each individual frame emits its exact trimmed
  //    subframe count immediately: F0 -> 4 sf, F1 (loop_end, end=2) -> 3 sf,
  //    F0' (restart, skip=1) -> 3 sf, F1' (loop_end, end=2) -> 3 sf.
  {
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> loop_pkt{};
    xello::base::StoreBigEndian<std::uint32_t>(
        loop_pkt.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                             .frame_count = 2U,
                             .frame_offset_in_bits = 0U,
                             .packet_metadata = 1U,
                             .packet_skip_count = xello::apu::xma_packet_skip_eos,
                         }));
    std::uint32_t cur = xello::apu::xma_packet_header_bits;
    const BitWriter f0 = MakeValidXma2MonoFrame(true);
    for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
      WriteBitToPacket(loop_pkt, cur++, f0.ReadBit(b));
    }
    const std::uint32_t f1_start = cur;
    const BitWriter f1 = MakeValidXma2MonoFrame(false);
    for (std::uint32_t b = 0U; b < f1.bit_count(); ++b) {
      WriteBitToPacket(loop_pkt, cur++, f1.ReadBit(b));
    }
    WriteBitsToPacket(loop_pkt, cur, 0x7FFFU, 15U);
    mem.CopyToGuest(in_a_va, loop_pkt.data(), loop_pkt.size());

    XmaContextData d{};
    d.input_buffer_0_ptr = in_a_va;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.output_buffer_ptr = out_va;
    d.output_buffer_block_count = 31U;
    d.output_buffer_valid = true;
    d.subframe_decode_count = 15U;
    d.loop_start = xello::apu::xma_packet_header_bits;
    d.loop_end = f1_start;
    d.loop_count = xello::apu::xma_infinite_loop_count;
    d.loop_subframe_start = 1U;  // Skip sf 0 on restart -> 3 sf
    d.loop_subframe_end = 2U;    // Keep sf 0..2 on loop end -> 3 sf
    d.sample_rate = 3U;
    d.StoreToGuest(mem, ctx_va);

    XmaDecoder decoder;
    REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
    REQUIRE(decoder.BindContextGuestPtr(0U, ctx_va));
    REQUIRE(decoder.EnableContext(0U));

    constexpr std::array<std::uint32_t, 4> expected_sf = {4U, 3U, 3U, 3U};
    for (const std::uint32_t exp_sf : expected_sf) {
      XmaContextData cur_d = XmaContextData::LoadFromGuest(mem, ctx_va);
      cur_d.output_buffer_read_offset = cur_d.output_buffer_write_offset;
      cur_d.output_buffer_valid = true;
      cur_d.StoreToGuest(mem, ctx_va);

      const auto r = decoder.context(0U)->Work(/*non_blocking=*/false, /*max_frames_override=*/1U);
      CHECK(r.frames_decoded == 1U);
      CHECK(r.subframes_written == exp_sf);
      CHECK(decoder.context(0U)->pending_subframe_count() == 0U);
    }
    decoder.Shutdown();
  }

  // 3. [P0-APU-01] Malformed frame that sets bitstream has_trim=1 + trim_start=256 + trim_end=128
  //    and then errors on reserved=1 MUST NOT leak dirty trim_start/trim_end into the next frame!
  {
    BitWriter dirty_trim_bad;
    dirty_trim_bad.WriteBits(53U, 15U);   // 15-bit frame length prefix
    dirty_trim_bad.WriteBit(1U);          // fixed_channel_layout = 1
    dirty_trim_bad.WriteBit(0U);          // subframe_len = 512
    dirty_trim_bad.WriteBits(0U, 8U);     // drc_gain = 0
    dirty_trim_bad.WriteBit(1U);          // has_trim = 1
    dirty_trim_bad.WriteBit(1U);          // has_trim_start = 1
    dirty_trim_bad.WriteBits(256U, 10U);  // trim_start = 256 (av_log2(512 * 2) = 10 bits)
    dirty_trim_bad.WriteBit(1U);          // has_trim_end = 1
    dirty_trim_bad.WriteBits(128U, 10U);  // trim_end = 128
    dirty_trim_bad.WriteBit(0U);          // ext_header = 0
    dirty_trim_bad.WriteBit(1U);          // reserved = 1 -> AVERROR_PATCHWELCOME before trim clear!
    dirty_trim_bad.WriteBit(0U);          // transmit_coefs = 0
    dirty_trim_bad.WriteBit(0U);          // pad
    dirty_trim_bad.WriteBit(0U);          // more_frames = 0
    REQUIRE(dirty_trim_bad.bit_count() == 53U);

    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
    xello::base::StoreBigEndian<std::uint32_t>(
        pkt.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                        .frame_count = 2U,
                        .frame_offset_in_bits = 0U,
                        .packet_metadata = 1U,
                        .packet_skip_count = xello::apu::xma_packet_skip_eos,
                    }));
    std::uint32_t cur = xello::apu::xma_packet_header_bits;
    for (std::uint32_t b = 0U; b < dirty_trim_bad.bit_count(); ++b) {
      WriteBitToPacket(pkt, cur++, dirty_trim_bad.ReadBit(b));
    }
    const BitWriter clean_f = MakeValidXma2MonoFrame(false);
    for (std::uint32_t b = 0U; b < clean_f.bit_count(); ++b) {
      WriteBitToPacket(pkt, cur++, clean_f.ReadBit(b));
    }
    WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
    mem.CopyToGuest(in_a_va, pkt.data(), pkt.size());

    XmaContextData d{};
    d.input_buffer_0_ptr = in_a_va;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.output_buffer_ptr = out_va;
    d.output_buffer_block_count = 31U;
    d.output_buffer_valid = true;
    d.subframe_decode_count = 15U;
    d.sample_rate = 3U;
    d.StoreToGuest(mem, ctx_va);

    XmaDecoder decoder;
    REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
    REQUIRE(decoder.BindContextGuestPtr(0U, ctx_va));
    REQUIRE(decoder.EnableContext(0U));

    // Frame 0 recovers with 4 silent subframes and reopens/re-primes AV_CODEC_ID_WMAPRO cleanly.
    const auto r0 = decoder.context(0U)->Work(false, 1U);
    CHECK(r0.recovered_with_silence);
    CHECK(r0.subframes_written == 4U);

    // Frame 1 MUST decode with full 4 subframes (512 samples) — ZERO leaked trim_start/trim_end!
    const auto r1 = decoder.context(0U)->Work(false, 1U);
    CHECK_FALSE(r1.recovered_with_silence);
    CHECK(r1.frames_decoded == 1U);
    CHECK(r1.subframes_written == 4U);
    decoder.Shutdown();
  }

  // 4. [P1-APU-02] External seek (input_buffer_read_offset change) and same-ring voice reuse
  //    (input_buffer_0_ptr swap on identical output_buffer_ptr) flush stale pending_subframes!
  {
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> pkt{};
    xello::base::StoreBigEndian<std::uint32_t>(pkt.data(),
                                               xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                                                   .frame_count = 3U,
                                                   .frame_offset_in_bits = 0U,
                                                   .packet_metadata = 1U,
                                                   .packet_skip_count = 0U,
                                               }));
    std::uint32_t cur = xello::apu::xma_packet_header_bits;
    for (int i = 0; i < 3; ++i) {
      const BitWriter f = MakeValidXma2MonoFrame(i < 2);
      for (std::uint32_t b = 0U; b < f.bit_count(); ++b) {
        WriteBitToPacket(pkt, cur++, f.ReadBit(b));
      }
    }
    WriteBitsToPacket(pkt, cur, 0x7FFFU, 15U);
    mem.CopyToGuest(in_a_va, pkt.data(), pkt.size());
    mem.CopyToGuest(in_b_va, pkt.data(), pkt.size());

    XmaContextData d{};
    d.input_buffer_0_ptr = in_a_va;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.output_buffer_ptr = out_va;
    d.output_buffer_block_count = 8U;
    d.output_buffer_valid = true;
    d.subframe_decode_count = 1U;  // Write 1 subframe, leaving 3 pending_subframes buffered!
    d.sample_rate = 3U;
    d.StoreToGuest(mem, ctx_va);

    XmaDecoder decoder;
    REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
    REQUIRE(decoder.BindContextGuestPtr(0U, ctx_va));
    REQUIRE(decoder.EnableContext(0U));

    const auto r_init = decoder.context(0U)->Work(false, 1U);
    REQUIRE(r_init.frames_decoded == 1U);
    REQUIRE(r_init.subframes_written == 1U);
    REQUIRE(decoder.context(0U)->pending_subframe_count() == 3U);

    // 4a. Same-ring voice reuse: swap input_buffer_0_ptr -> in_b_va (same output_buffer_ptr!),
    //     with input_buffer_0_valid=false first so we directly observe stale pending flushed to 0!
    XmaContextData reuse = XmaContextData::LoadFromGuest(mem, ctx_va);
    reuse.input_buffer_0_ptr = in_b_va;
    reuse.input_buffer_0_valid = false;
    reuse.StoreToGuest(mem, ctx_va);
    const auto r_reuse = decoder.context(0U)->Work(false, 1U);
    CHECK(r_reuse.subframes_written == 0U);
    CHECK(decoder.context(0U)->pending_subframe_count() == 0U);

    // Re-populate pending subframes from in_b_va, then perform an external seek on read_offset!
    reuse.input_buffer_0_valid = true;
    reuse.input_buffer_read_offset = xello::apu::xma_packet_header_bits;
    reuse.StoreToGuest(mem, ctx_va);
    const auto r_b = decoder.context(0U)->Work(false, 1U);
    REQUIRE(r_b.frames_decoded == 1U);
    REQUIRE(decoder.context(0U)->pending_subframe_count() == 3U);

    // 4b. External seek: guest rewrites input_buffer_read_offset back to packet header while
    //     keeping same input_buffer_0_ptr & output_buffer_ptr.
    XmaContextData seek = XmaContextData::LoadFromGuest(mem, ctx_va);
    seek.input_buffer_read_offset = xello::apu::xma_packet_header_bits;
    seek.input_buffer_0_valid = false;
    seek.StoreToGuest(mem, ctx_va);
    const auto r_seek = decoder.context(0U)->Work(false, 1U);
    CHECK(r_seek.subframes_written == 0U);
    CHECK(decoder.context(0U)->pending_subframe_count() == 0U);
    decoder.Shutdown();
  }

  // 5. [P1-APU-03] Concurrent Word 0 / Word 1 / Word 9 CAS race stress test:
  //    Hammer Work() on a tight 4-block ring while a concurrent guest thread consumes blocks via
  //    Word 9 writes, verifying output_buffer_valid is never permanently lost on a non-full ring.
  {
    std::array<std::uint8_t, xello::apu::xma_packet_size_bytes> loop_pkt{};
    xello::base::StoreBigEndian<std::uint32_t>(
        loop_pkt.data(), xello::apu::PackXmaPacketHeader(XmaPacketHeader{
                             .frame_count = 1U,
                             .frame_offset_in_bits = 0U,
                             .packet_metadata = 1U,
                             .packet_skip_count = xello::apu::xma_packet_skip_eos,
                         }));
    std::uint32_t cur = xello::apu::xma_packet_header_bits;
    const BitWriter f0 = MakeValidXma2MonoFrame(false);
    for (std::uint32_t b = 0U; b < f0.bit_count(); ++b) {
      WriteBitToPacket(loop_pkt, cur++, f0.ReadBit(b));
    }
    WriteBitsToPacket(loop_pkt, cur, 0x7FFFU, 15U);
    mem.CopyToGuest(in_a_va, loop_pkt.data(), loop_pkt.size());

    XmaContextData d{};
    d.input_buffer_0_ptr = in_a_va;
    d.input_buffer_0_packet_count = 1U;
    d.input_buffer_0_valid = true;
    d.output_buffer_ptr = out_va;
    d.output_buffer_block_count = 4U;  // Tight 4-block ring maximizes Word 1 clear frequency!
    d.output_buffer_valid = true;
    d.subframe_decode_count = 4U;
    d.loop_start = xello::apu::xma_packet_header_bits;
    d.loop_end = xello::apu::xma_packet_header_bits;
    d.loop_count = xello::apu::xma_infinite_loop_count;
    d.sample_rate = 3U;
    d.StoreToGuest(mem, ctx_va);

    XmaDecoder decoder;
    REQUIRE(decoder.Initialize(&mem, XmaDecoderConfig{.enable_worker_thread = false}));
    REQUIRE(decoder.BindContextGuestPtr(0U, ctx_va));
    REQUIRE(decoder.EnableContext(0U));

    std::atomic<bool> stop{false};
    std::atomic<std::uint64_t> guest_consumes{0U};
    std::thread guest_consumer([&]() {
      auto* w0_ptr = reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(ctx_va + 0U));
      auto* w1_ptr = reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(ctx_va + 4U));
      auto* w9_ptr = reinterpret_cast<std::uint32_t*>(mem.TranslateVirtual(ctx_va + (9U * 4U)));
      std::atomic_ref<std::uint32_t> w0_ref(*w0_ptr);
      std::atomic_ref<std::uint32_t> w1_ref(*w1_ptr);
      std::atomic_ref<std::uint32_t> w9_ref(*w9_ptr);
      while (!stop.load(std::memory_order_acquire)) {
        const std::uint32_t w0 = std::byteswap(w0_ref.load(std::memory_order_acquire));
        const std::uint32_t write_off = (w0 >> 27U) & 0x1FU;
        const std::uint32_t w9 = std::byteswap(w9_ref.load(std::memory_order_acquire));
        const std::uint32_t read_off = w9 & 0x1FU;
        const std::uint32_t w1 = std::byteswap(w1_ref.load(std::memory_order_acquire));
        const bool out_valid = ((w1 >> 31U) & 1U) != 0U;
        if (read_off != write_off || !out_valid) {
          const std::uint32_t next_r = (read_off + 1U) % 4U;
          std::uint32_t exp9 = w9_ref.load(std::memory_order_acquire);
          for (;;) {
            const std::uint32_t cur9 = std::byteswap(exp9);
            const std::uint32_t des9 = std::byteswap((cur9 & ~0x1FU) | next_r);
            if (w9_ref.compare_exchange_weak(exp9, des9, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
              break;
            }
          }
          std::uint32_t exp1 = w1_ref.load(std::memory_order_acquire);
          for (;;) {
            const std::uint32_t cur1 = std::byteswap(exp1);
            if ((cur1 & (1U << 31U)) != 0U) {
              break;
            }
            const std::uint32_t des1 = std::byteswap(cur1 | (1U << 31U));
            if (w1_ref.compare_exchange_weak(exp1, des1, std::memory_order_acq_rel,
                                             std::memory_order_acquire)) {
              break;
            }
          }
          guest_consumes.fetch_add(1U, std::memory_order_relaxed);
        }
      }
    });

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    while (decoder.context(0U)->total_subframes_written() < 256U &&
           std::chrono::steady_clock::now() < deadline) {
      (void)decoder.context(0U)->Work(false, 2U);
    }
    stop.store(true, std::memory_order_release);
    guest_consumer.join();

    CHECK(decoder.context(0U)->total_subframes_written() >= 256U);
    CHECK(guest_consumes.load(std::memory_order_relaxed) > 0U);
    CHECK(XmaContextData::LoadFromGuest(mem, ctx_va).error_status == 0U);
    decoder.Shutdown();
  }
}
