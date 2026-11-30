// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/xma_context.h"

#include "xmetal/base/endian.h"
#include "xmetal/base/logging.h"
#include "xmetal/memory/memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
}

namespace xmetal::apu {

namespace {

constexpr std::uint32_t max_valid_xma_frame_bits = xma_packet_payload_bits;
constexpr std::uint32_t min_valid_xma_frame_bits = 16U;

[[nodiscard]] inline std::uint8_t ReadGuestByte(const xmetal::memory::Memory& memory,
                                                std::uint32_t guest_addr) noexcept {
  const std::uint8_t* ptr = memory.TranslateVirtual(guest_addr);
  return *ptr;
}

[[nodiscard]] inline std::uint32_t ReadGuestBe32(const xmetal::memory::Memory& memory,
                                                 std::uint32_t guest_addr) noexcept {
  return xmetal::base::LoadBigEndian<std::uint32_t>(memory.TranslateVirtual(guest_addr));
}

[[nodiscard]] inline std::uint32_t ReadBitFromGuestPacket(const xmetal::memory::Memory& memory,
                                                          std::uint32_t packet_guest_addr,
                                                          std::uint32_t bit_in_packet) noexcept {
  const std::uint32_t byte_idx = bit_in_packet >> 3U;
  const std::uint32_t bit_shift = 7U - (bit_in_packet & 7U);
  const std::uint8_t byte_val = ReadGuestByte(memory, packet_guest_addr + byte_idx);
  return (static_cast<std::uint32_t>(byte_val) >> bit_shift) & 1U;
}

inline void WriteBitMsb(std::uint8_t* dst, std::uint32_t bit_index,
                        std::uint32_t bit_val) noexcept {
  const std::uint32_t byte_idx = bit_index >> 3U;
  const std::uint32_t bit_shift = 7U - (bit_index & 7U);
  if (bit_val != 0U) {
    dst[byte_idx] |= static_cast<std::uint8_t>(1U << bit_shift);
  } else {
    dst[byte_idx] &= static_cast<std::uint8_t>(~(1U << bit_shift));
  }
}

[[nodiscard]] inline std::uint32_t ReadBitMsb(const std::uint8_t* src,
                                              std::uint32_t bit_index) noexcept {
  const std::uint32_t byte_idx = bit_index >> 3U;
  const std::uint32_t bit_shift = 7U - (bit_index & 7U);
  return (static_cast<std::uint32_t>(src[byte_idx]) >> bit_shift) & 1U;
}

[[nodiscard]] inline std::int16_t FloatToPcm16(float sample) noexcept {
  if (!std::isfinite(sample)) {
    return 0;
  }
  const float clamped = std::clamp(sample, -1.0F, 1.0F);
  const float scaled = clamped * 32767.0F;
  return static_cast<std::int16_t>(std::lrintf(scaled));
}

[[nodiscard]] inline std::uint32_t ActiveBufferPtr(const XmaContextData& d,
                                                   std::uint8_t buf_idx) noexcept {
  return (buf_idx == 0U) ? d.input_buffer_0_ptr : d.input_buffer_1_ptr;
}

[[nodiscard]] inline std::uint16_t ActiveBufferPacketCount(const XmaContextData& d,
                                                           std::uint8_t buf_idx) noexcept {
  return (buf_idx == 0U) ? d.input_buffer_0_packet_count : d.input_buffer_1_packet_count;
}

[[nodiscard]] inline bool ActiveBufferValid(const XmaContextData& d,
                                            std::uint8_t buf_idx) noexcept {
  return (buf_idx == 0U) ? d.input_buffer_0_valid : d.input_buffer_1_valid;
}

inline void SetActiveBufferValid(XmaContextData* d, std::uint8_t buf_idx, bool valid) noexcept {
  if (buf_idx == 0U) {
    d->input_buffer_0_valid = valid;
  } else {
    d->input_buffer_1_valid = valid;
  }
}

[[nodiscard]] inline bool SwitchToOtherValidBuffer(XmaContextData* data,
                                                   std::uint8_t exhausted_buf) noexcept {
  SetActiveBufferValid(data, exhausted_buf, false);
  data->input_buffer_read_offset = 0U;
  const auto other = static_cast<std::uint8_t>(exhausted_buf ^ 1U);
  if (ActiveBufferValid(*data, other)) {
    data->current_buffer = other;
    return true;
  }
  return false;
}

struct BitCursor {
  std::uint8_t buf_idx = 0U;
  std::uint32_t pkt_idx = 0U;
  std::uint32_t bit_in_pkt = 0U;
  bool switched_buffer = false;
  std::uint8_t exhausted_buf_idx = 0U;
  std::uint32_t packets_crossed = 0U;
  bool hit_eos = false;
};

// Reads `num_bits` MSB-first bits starting at `cursor`, automatically traversing 2,048-byte XMA2
// packet boundaries (skipping 32-bit headers and honoring packet_skip_count) and transitioning
// seamlessly from input_buffer_0 <-> input_buffer_1 when a frame straddles a buffer boundary.
[[nodiscard]] bool ReadBitsAcrossPackets(const xmetal::memory::Memory& memory,
                                         const XmaContextData& data, BitCursor* cursor,
                                         std::uint32_t num_bits, std::uint8_t* out_bits,
                                         std::uint32_t out_bit_offset) {
  std::uint32_t remaining = num_bits;
  std::uint32_t dst_bit = out_bit_offset;

  while (remaining > 0U) {
    const std::uint32_t buf_ptr = ActiveBufferPtr(data, cursor->buf_idx);
    const std::uint32_t pkt_count = ActiveBufferPacketCount(data, cursor->buf_idx);
    if (!ActiveBufferValid(data, cursor->buf_idx) || buf_ptr == 0U ||
        cursor->pkt_idx >= pkt_count) {
      return false;
    }

    if (cursor->bit_in_pkt < xma_packet_header_bits) {
      cursor->bit_in_pkt = xma_packet_header_bits;
    }

    const std::uint32_t pkt_addr = buf_ptr + (cursor->pkt_idx * xma_packet_size_bytes);
    const std::uint32_t avail = xma_packet_size_bits - cursor->bit_in_pkt;
    const std::uint32_t take = std::min(remaining, avail);

    for (std::uint32_t i = 0U; i < take; ++i) {
      const std::uint32_t bit = ReadBitFromGuestPacket(memory, pkt_addr, cursor->bit_in_pkt + i);
      WriteBitMsb(out_bits, dst_bit + i, bit);
    }

    cursor->bit_in_pkt += take;
    dst_bit += take;
    remaining -= take;

    if (cursor->bit_in_pkt >= xma_packet_size_bits) {
      const XmaPacketHeader hdr = ParseXmaPacketHeader(ReadGuestBe32(memory, pkt_addr));
      ++cursor->packets_crossed;

      if (hdr.packet_skip_count == xma_packet_skip_eos) {
        cursor->hit_eos = true;
        return remaining == 0U;
      }

      const std::uint32_t next_pkt = cursor->pkt_idx + 1U + hdr.packet_skip_count;
      if (next_pkt < pkt_count) {
        cursor->pkt_idx = next_pkt;
        cursor->bit_in_pkt = xma_packet_header_bits;
      } else {
        // Crossed the end of the active input buffer.
        const auto other_buf = static_cast<std::uint8_t>(cursor->buf_idx ^ 1U);
        if (remaining == 0U) {
          cursor->switched_buffer = true;
          cursor->exhausted_buf_idx = cursor->buf_idx;
          cursor->buf_idx = other_buf;
          cursor->pkt_idx = 0U;
          cursor->bit_in_pkt = 0U;
          return true;
        }
        // Frame straddles into the next buffer: require it to be valid before continuing.
        if (!ActiveBufferValid(data, other_buf) || ActiveBufferPtr(data, other_buf) == 0U ||
            ActiveBufferPacketCount(data, other_buf) == 0U) {
          return false;
        }
        cursor->switched_buffer = true;
        cursor->exhausted_buf_idx = cursor->buf_idx;
        cursor->buf_idx = other_buf;
        cursor->pkt_idx = 0U;
        cursor->bit_in_pkt = xma_packet_header_bits;
      }
    }
  }
  return true;
}

}  // namespace

// ============================================================================
// XmaContextData 64-byte guest RAM serialization
// ============================================================================

void XmaContextData::PackWords(
    std::array<std::uint32_t, xma_context_word_count>* out_words) const noexcept {
  if (out_words == nullptr) {
    return;
  }
  out_words->fill(0U);

  (*out_words)[0U] = (static_cast<std::uint32_t>(input_buffer_0_packet_count & 0x0FFFU)) |
                     (static_cast<std::uint32_t>(loop_count) << 12U) |
                     (static_cast<std::uint32_t>(input_buffer_0_valid ? 1U : 0U) << 20U) |
                     (static_cast<std::uint32_t>(input_buffer_1_valid ? 1U : 0U) << 21U) |
                     (static_cast<std::uint32_t>(output_buffer_block_count & 0x1FU) << 22U) |
                     (static_cast<std::uint32_t>(output_buffer_write_offset & 0x1FU) << 27U);

  (*out_words)[1U] = (static_cast<std::uint32_t>(input_buffer_1_packet_count & 0x0FFFU)) |
                     (static_cast<std::uint32_t>(loop_subframe_end & 0x03U) << 12U) |
                     (static_cast<std::uint32_t>(loop_subframe_start & 0x07U) << 14U) |
                     (static_cast<std::uint32_t>(subframe_decode_count & 0x0FU) << 17U) |
                     (static_cast<std::uint32_t>(subframe_skip_count & 0x07U) << 21U) |
                     (static_cast<std::uint32_t>(sample_rate & 0x03U) << 24U) |
                     (static_cast<std::uint32_t>(is_stereo ? 1U : 0U) << 26U) |
                     (static_cast<std::uint32_t>(is_xma1 ? 1U : 0U) << 27U) |
                     (static_cast<std::uint32_t>(output_buffer_valid ? 1U : 0U) << 28U);

  (*out_words)[2U] = input_buffer_0_ptr;
  (*out_words)[3U] = input_buffer_1_ptr;
  (*out_words)[4U] = loop_start & 0x03FFFFFFU;
  (*out_words)[5U] = loop_end & 0x03FFFFFFU;
  (*out_words)[6U] = input_buffer_read_offset & 0x03FFFFFFU;
  (*out_words)[7U] = output_buffer_ptr;
  (*out_words)[8U] = static_cast<std::uint32_t>(output_buffer_read_offset & 0x1FU);
  (*out_words)[9U] = static_cast<std::uint32_t>(current_buffer & 0x01U) |
                     (static_cast<std::uint32_t>(error_status & 0x1FU) << 5U) |
                     (static_cast<std::uint32_t>(error_set & 0x1FU) << 10U);
}

XmaContextData XmaContextData::UnpackWords(
    std::span<const std::uint32_t, xma_context_word_count> words) noexcept {
  XmaContextData d{};

  const std::uint32_t w0 = words[0U];
  d.input_buffer_0_packet_count = static_cast<std::uint16_t>(w0 & 0x0FFFU);
  d.loop_count = static_cast<std::uint8_t>((w0 >> 12U) & 0xFFU);
  d.input_buffer_0_valid = ((w0 >> 20U) & 1U) != 0U;
  d.input_buffer_1_valid = ((w0 >> 21U) & 1U) != 0U;
  d.output_buffer_block_count = static_cast<std::uint8_t>((w0 >> 22U) & 0x1FU);
  d.output_buffer_write_offset = static_cast<std::uint8_t>((w0 >> 27U) & 0x1FU);

  const std::uint32_t w1 = words[1U];
  d.input_buffer_1_packet_count = static_cast<std::uint16_t>(w1 & 0x0FFFU);
  d.loop_subframe_end = static_cast<std::uint8_t>((w1 >> 12U) & 0x03U);
  d.loop_subframe_start = static_cast<std::uint8_t>((w1 >> 14U) & 0x07U);
  d.subframe_decode_count = static_cast<std::uint8_t>((w1 >> 17U) & 0x0FU);
  d.subframe_skip_count = static_cast<std::uint8_t>((w1 >> 21U) & 0x07U);
  d.sample_rate = static_cast<std::uint8_t>((w1 >> 24U) & 0x03U);
  d.is_stereo = ((w1 >> 26U) & 1U) != 0U;
  d.is_xma1 = ((w1 >> 27U) & 1U) != 0U;
  d.output_buffer_valid = ((w1 >> 28U) & 1U) != 0U;

  d.input_buffer_0_ptr = words[2U];
  d.input_buffer_1_ptr = words[3U];
  d.loop_start = words[4U] & 0x03FFFFFFU;
  d.loop_end = words[5U] & 0x03FFFFFFU;
  d.input_buffer_read_offset = words[6U] & 0x03FFFFFFU;
  d.output_buffer_ptr = words[7U];
  d.output_buffer_read_offset = static_cast<std::uint8_t>(words[8U] & 0x1FU);

  const std::uint32_t w9 = words[9U];
  d.current_buffer = static_cast<std::uint8_t>(w9 & 0x01U);
  d.error_status = static_cast<std::uint8_t>((w9 >> 5U) & 0x1FU);
  d.error_set = static_cast<std::uint8_t>((w9 >> 10U) & 0x1FU);
  return d;
}

XmaContextData XmaContextData::LoadFromGuest(const xmetal::memory::Memory& memory,
                                             std::uint32_t guest_ptr) {
  std::array<std::uint32_t, xma_context_word_count> words{};
  for (std::uint32_t i = 0U; i < xma_context_word_count; ++i) {
    words[i] = memory.Read<std::uint32_t>(guest_ptr + (i * 4U));
  }
  return UnpackWords(words);
}

void XmaContextData::StoreToGuest(xmetal::memory::Memory& memory, std::uint32_t guest_ptr) const {
  std::array<std::uint32_t, xma_context_word_count> words{};
  PackWords(&words);
  for (std::uint32_t i = 0U; i < xma_context_word_count; ++i) {
    memory.Write<std::uint32_t>(guest_ptr + (i * 4U), words[i]);
  }
}

// ============================================================================
// XmaContext Frame Extraction (Packet-Straddling + Bit-Offset Looping)
// ============================================================================

bool XmaContext::ExtractNextFrameFromGuest(const xmetal::memory::Memory& memory,
                                           XmaContextData* data, ExtractedFrame* out_frame) {
  if (data == nullptr || out_frame == nullptr) {
    return false;
  }
  *out_frame = ExtractedFrame{};

  // Select active buffer; if current buffer is invalid, automatically switch if the other is valid.
  if (!ActiveBufferValid(*data, data->current_buffer)) {
    const auto other = static_cast<std::uint8_t>(data->current_buffer ^ 1U);
    if (!ActiveBufferValid(*data, other)) {
      return false;
    }
    data->current_buffer = other;
    data->input_buffer_read_offset = 0U;
  }

  for (std::uint32_t step_guard = 0U; step_guard < 4096U; ++step_guard) {
    const std::uint8_t buf_idx = data->current_buffer;
    const std::uint32_t buf_ptr = ActiveBufferPtr(*data, buf_idx);
    const std::uint32_t pkt_count = ActiveBufferPacketCount(*data, buf_idx);

    if (!ActiveBufferValid(*data, buf_idx) || buf_ptr == 0U || pkt_count == 0U) {
      if (SwitchToOtherValidBuffer(data, buf_idx)) {
        continue;
      }
      return false;
    }

    std::uint32_t pkt_idx = data->input_buffer_read_offset / xma_packet_size_bits;
    std::uint32_t bit_in_pkt = data->input_buffer_read_offset % xma_packet_size_bits;

    if (pkt_idx >= pkt_count) {
      if (SwitchToOtherValidBuffer(data, buf_idx)) {
        continue;
      }
      return false;
    }

    // If positioned at packet header (bits 0..31), parse XMA2 packet header and seek to
    // first frame starting in this packet (32 + frame_offset_in_bits).
    if (bit_in_pkt < xma_packet_header_bits) {
      const std::uint32_t pkt_addr = buf_ptr + (pkt_idx * xma_packet_size_bytes);
      const XmaPacketHeader hdr = ParseXmaPacketHeader(ReadGuestBe32(memory, pkt_addr));
      if (hdr.frame_offset_in_bits >= xma_packet_payload_bits) {
        // No new frame starts in this packet; advance by 1 + packet_skip_count packets.
        ++out_frame->packets_crossed;
        if (hdr.packet_skip_count == xma_packet_skip_eos) {
          SetActiveBufferValid(data, buf_idx, false);
          data->input_buffer_read_offset = 0U;
          out_frame->hit_end_of_stream = true;
          return false;
        }
        const std::uint32_t next_pkt = pkt_idx + 1U + hdr.packet_skip_count;
        if (next_pkt >= pkt_count) {
          if (SwitchToOtherValidBuffer(data, buf_idx)) {
            continue;
          }
          return false;
        }
        data->input_buffer_read_offset = next_pkt * xma_packet_size_bits;
        continue;
      }
      bit_in_pkt = xma_packet_header_bits + hdr.frame_offset_in_bits;
      data->input_buffer_read_offset = (pkt_idx * xma_packet_size_bits) + bit_in_pkt;
    }

    const std::uint32_t start_bit_offset = (pkt_idx * xma_packet_size_bits) + bit_in_pkt;

    // Peek 15-bit frame length prefix (capable of straddling a packet boundary itself).
    BitCursor peek_cursor{};
    peek_cursor.buf_idx = buf_idx;
    peek_cursor.pkt_idx = pkt_idx;
    peek_cursor.bit_in_pkt = bit_in_pkt;
    std::array<std::uint8_t, 2> len_bytes{};
    if (!ReadBitsAcrossPackets(memory, *data, &peek_cursor, xma_frame_length_prefix_bits,
                               len_bytes.data(), 0U)) {
      return false;
    }

    const std::uint32_t frame_len_bits = ((static_cast<std::uint32_t>(len_bytes[0U]) << 7U) |
                                          (static_cast<std::uint32_t>(len_bytes[1U]) >> 1U)) &
                                         0x7FFFU;

    // Terminator (0x7FFF) or padding -> advance to next packet in stream.
    if (frame_len_bits == xma_end_of_stream_sentinel || frame_len_bits < min_valid_xma_frame_bits ||
        frame_len_bits > max_valid_xma_frame_bits) {
      const std::uint32_t pkt_addr = buf_ptr + (pkt_idx * xma_packet_size_bytes);
      const XmaPacketHeader hdr = ParseXmaPacketHeader(ReadGuestBe32(memory, pkt_addr));
      ++out_frame->packets_crossed;

      if (hdr.packet_skip_count == xma_packet_skip_eos) {
        SetActiveBufferValid(data, buf_idx, false);
        data->input_buffer_read_offset = 0U;
        out_frame->hit_end_of_stream = true;
        return false;
      }
      const std::uint32_t next_pkt = pkt_idx + 1U + hdr.packet_skip_count;
      if (next_pkt >= pkt_count) {
        if (SwitchToOtherValidBuffer(data, buf_idx)) {
          continue;
        }
        return false;
      }
      data->input_buffer_read_offset = next_pkt * xma_packet_size_bits;
      continue;
    }

    // Extract the complete frame_len_bits across packet/buffer boundaries.
    BitCursor read_cursor{};
    read_cursor.buf_idx = buf_idx;
    read_cursor.pkt_idx = pkt_idx;
    read_cursor.bit_in_pkt = bit_in_pkt;

    const std::size_t frame_bytes = (frame_len_bits + 7U) / 8U;
    out_frame->bits.assign(frame_bytes, 0U);
    if (!ReadBitsAcrossPackets(memory, *data, &read_cursor, frame_len_bits, out_frame->bits.data(),
                               0U)) {
      // Straddling frame waiting on next guest buffer — preserve context cursor cleanly.
      out_frame->bits.clear();
      return false;
    }

    out_frame->bit_length = frame_len_bits;
    out_frame->start_bit_offset = start_bit_offset;
    out_frame->end_bit_offset =
        (read_cursor.pkt_idx * xma_packet_size_bits) + read_cursor.bit_in_pkt;
    out_frame->straddled_packet_boundary = (read_cursor.packets_crossed > 0U);
    out_frame->packets_crossed += read_cursor.packets_crossed;
    out_frame->hit_end_of_stream = read_cursor.hit_eos;

    // Check bit-offset loop boundary before finalizing next read offset.
    // Note: end_bit_offset is exclusive (the start bit of the next frame), so strict `>` avoids
    // triggering on the frame immediately preceding `loop_end`.
    const bool loop_active = (data->loop_count > 0U) && (data->loop_end > 0U);
    const bool reached_loop_end =
        loop_active && !read_cursor.switched_buffer &&
        (start_bit_offset == data->loop_end ||
         (start_bit_offset < data->loop_end && out_frame->end_bit_offset > data->loop_end));

    if (reached_loop_end) {
      out_frame->crossed_loop_end = true;
      if (data->loop_count != xma_infinite_loop_count) {
        --data->loop_count;
      }
      data->input_buffer_read_offset = data->loop_start;
      // Keep active buffer valid for the loop restart.
      SetActiveBufferValid(data, buf_idx, true);
      data->current_buffer = buf_idx;
    } else if (read_cursor.hit_eos) {
      SetActiveBufferValid(data, buf_idx, false);
      data->input_buffer_read_offset = 0U;
    } else if (read_cursor.switched_buffer) {
      SetActiveBufferValid(data, read_cursor.exhausted_buf_idx, false);
      data->current_buffer = read_cursor.buf_idx;
      data->input_buffer_read_offset =
          (read_cursor.pkt_idx * xma_packet_size_bits) + read_cursor.bit_in_pkt;
    } else {
      data->input_buffer_read_offset =
          (read_cursor.pkt_idx * xma_packet_size_bits) + read_cursor.bit_in_pkt;
    }
    return true;
  }

  return false;
}

// ============================================================================
// XmaContext Lifecycle & FFmpeg AV_CODEC_ID_XMA1 / AV_CODEC_ID_XMA2 Backend
// ============================================================================

XmaContext::~XmaContext() {
  std::scoped_lock lock(mutex_);
  DestroyCodecLocked();
}

void XmaContext::Initialize(std::uint32_t context_id, xmetal::memory::Memory* memory,
                            std::uint32_t guest_ptr) noexcept {
  std::scoped_lock lock(mutex_);
  id_ = context_id;
  memory_ = memory;
  guest_ptr_ = guest_ptr;
  allocated_ = (guest_ptr != 0U);
  enabled_ = false;
  muted_error_ = false;
  pending_subframes_.clear();
  partial_pcm_accum_.clear();
  subframe_skip_remaining_ = 0U;
  frames_sent_since_flush_ = 0U;
  xma1_seq_num_ = 0U;
  DestroyCodecLocked();
}

void XmaContext::SetGuestPtr(std::uint32_t guest_ptr) noexcept {
  std::scoped_lock lock(mutex_);
  guest_ptr_ = guest_ptr;
  allocated_ = (guest_ptr != 0U);
}

void XmaContext::Enable() noexcept {
  std::scoped_lock lock(mutex_);
  enabled_ = true;
}

void XmaContext::Disable() noexcept {
  std::scoped_lock lock(mutex_);
  enabled_ = false;
}

void XmaContext::Clear() noexcept {
  std::scoped_lock lock(mutex_);
  enabled_ = false;
  muted_error_ = false;
  pending_subframes_.clear();
  partial_pcm_accum_.clear();
  subframe_skip_remaining_ = 0U;
  frames_sent_since_flush_ = 0U;
  xma1_seq_num_ = 0U;
  DestroyCodecLocked();
  if (memory_ != nullptr && memory_->IsInitialized() && guest_ptr_ != 0U) {
    memory_->ZeroGuest(guest_ptr_, xma_context_guest_bytes);
  }
}

void XmaContext::Reset() noexcept {
  std::scoped_lock lock(mutex_);
  muted_error_ = false;
  pending_subframes_.clear();
  partial_pcm_accum_.clear();
  subframe_skip_remaining_ = 0U;
  frames_sent_since_flush_ = 0U;
  xma1_seq_num_ = 0U;
  if (av_ctx_ != nullptr) {
    avcodec_flush_buffers(av_ctx_);
  }
  if (memory_ != nullptr && memory_->IsInitialized() && guest_ptr_ != 0U) {
    XmaContextData data = XmaContextData::LoadFromGuest(*memory_, guest_ptr_);
    data.error_status = 0U;
    data.error_set = 0U;
    data.StoreToGuest(*memory_, guest_ptr_);
  }
}

std::uint32_t XmaContext::guest_ptr() const noexcept {
  std::scoped_lock lock(mutex_);
  return guest_ptr_;
}

bool XmaContext::is_enabled() const noexcept {
  std::scoped_lock lock(mutex_);
  return enabled_;
}

bool XmaContext::is_allocated() const noexcept {
  std::scoped_lock lock(mutex_);
  return allocated_;
}

bool XmaContext::is_muted_error() const noexcept {
  std::scoped_lock lock(mutex_);
  return muted_error_;
}

std::uint64_t XmaContext::total_packets_decoded() const noexcept {
  std::scoped_lock lock(mutex_);
  return total_packets_decoded_;
}

std::uint64_t XmaContext::total_frames_decoded() const noexcept {
  std::scoped_lock lock(mutex_);
  return total_frames_decoded_;
}

std::uint64_t XmaContext::total_subframes_written() const noexcept {
  std::scoped_lock lock(mutex_);
  return total_subframes_written_;
}

std::uint64_t XmaContext::total_loops_taken() const noexcept {
  std::scoped_lock lock(mutex_);
  return total_loops_taken_;
}

void XmaContext::DestroyCodecLocked() noexcept {
  if (av_packet_ != nullptr) {
    av_packet_free(&av_packet_);
  }
  if (av_frame_ != nullptr) {
    av_frame_free(&av_frame_);
  }
  if (av_ctx_ != nullptr) {
    avcodec_free_context(&av_ctx_);
  }
  codec_sample_rate_ = 0U;
  codec_is_stereo_ = false;
  codec_is_xma1_ = false;
  frames_sent_since_flush_ = 0U;
}

bool XmaContext::EnsureCodecInitializedLocked(const XmaContextData& data) {
  static std::once_flag av_log_once;
  std::call_once(av_log_once, []() { av_log_set_level(AV_LOG_QUIET); });

  const std::uint32_t rate = data.SampleRateHz();
  if (av_ctx_ != nullptr && codec_sample_rate_ == rate && codec_is_stereo_ == data.is_stereo &&
      codec_is_xma1_ == data.is_xma1) {
    return true;
  }

  DestroyCodecLocked();

  const AVCodecID codec_id = data.is_xma1 ? AV_CODEC_ID_XMA1 : AV_CODEC_ID_XMA2;
  const AVCodec* codec = avcodec_find_decoder(codec_id);
  if (codec == nullptr) {
    return false;
  }

  av_ctx_ = avcodec_alloc_context3(codec);
  av_frame_ = av_frame_alloc();
  av_packet_ = av_packet_alloc();
  if (av_ctx_ == nullptr || av_frame_ == nullptr || av_packet_ == nullptr) {
    DestroyCodecLocked();
    return false;
  }

  const int channels = data.is_stereo ? 2 : 1;
  av_channel_layout_default(&av_ctx_->ch_layout, channels);
  av_ctx_->sample_rate = static_cast<int>(rate);
  av_ctx_->pkt_timebase = AVRational{.num = 1, .den = static_cast<int>(rate)};
  av_ctx_->block_align = static_cast<int>(xma_packet_size_bytes);
  av_ctx_->bits_per_coded_sample = 16;

  // Build exact FFmpeg-expected extradata (verified against
  // third_party/ffmpeg-xma/libavcodec/wmaprodec.c).
  if (!data.is_xma1) {
    // XMA2WAVEFORMATEX (34 bytes): LE uint16 num_streams=1 at [0..1], LE uint32 channel_mask at
    // [2..5].
    constexpr std::size_t xma2_extradata_size = 34U;
    auto* extra = static_cast<std::uint8_t*>(
        av_mallocz(xma2_extradata_size + static_cast<std::size_t>(AV_INPUT_BUFFER_PADDING_SIZE)));
    if (extra == nullptr) {
      DestroyCodecLocked();
      return false;
    }
    extra[0U] = 1U;  // num_streams = 1 (LE uint16)
    extra[1U] = 0U;
    const std::uint32_t ch_mask = data.is_stereo ? 0x03U : 0x01U;
    extra[2U] = static_cast<std::uint8_t>(ch_mask & 0xFFU);
    extra[3U] = static_cast<std::uint8_t>((ch_mask >> 8U) & 0xFFU);
    extra[4U] = static_cast<std::uint8_t>((ch_mask >> 16U) & 0xFFU);
    extra[5U] = static_cast<std::uint8_t>((ch_mask >> 24U) & 0xFFU);
    av_ctx_->extradata = extra;
    av_ctx_->extradata_size = static_cast<int>(xma2_extradata_size);
  } else {
    // XMAWAVEFORMAT (8 + 20 * num_streams = 28 bytes): extradata[4] = num_streams, [25] = channels.
    constexpr std::size_t xma1_extradata_size = 28U;
    auto* extra = static_cast<std::uint8_t*>(
        av_mallocz(xma1_extradata_size + static_cast<std::size_t>(AV_INPUT_BUFFER_PADDING_SIZE)));
    if (extra == nullptr) {
      DestroyCodecLocked();
      return false;
    }
    extra[4U] = 1U;  // num_streams = 1
    extra[25U] = static_cast<std::uint8_t>(channels);
    av_ctx_->extradata = extra;
    av_ctx_->extradata_size = static_cast<int>(xma1_extradata_size);
  }

  if (avcodec_open2(av_ctx_, codec, nullptr) < 0) {
    DestroyCodecLocked();
    return false;
  }

  codec_sample_rate_ = rate;
  codec_is_stereo_ = data.is_stereo;
  codec_is_xma1_ = data.is_xma1;
  frames_sent_since_flush_ = 0U;
  xma1_seq_num_ = 0U;
  return true;
}

void XmaContext::AppendDecodedAvFrameLocked(const AVFrame* av_frame, bool is_stereo,
                                            std::uint32_t max_subframes) {
  if (av_frame == nullptr || av_frame->nb_samples <= 0) {
    return;
  }
  const std::uint32_t channels = is_stereo ? 2U : 1U;
  const auto* ch0 = reinterpret_cast<const float*>(av_frame->extended_data[0]);
  const auto* ch1 = (is_stereo && av_frame->extended_data[1] != nullptr)
                        ? reinterpret_cast<const float*>(av_frame->extended_data[1])
                        : ch0;
  if (ch0 == nullptr) {
    return;
  }

  const auto nb_samples = static_cast<std::uint32_t>(av_frame->nb_samples);
  const std::uint32_t sample_cap =
      (max_subframes > 0U && max_subframes < xma_subframes_per_frame)
          ? std::min(nb_samples, max_subframes * xma_samples_per_subframe)
          : nb_samples;

  for (std::uint32_t i = 0U; i < sample_cap; ++i) {
    partial_pcm_accum_.push_back(FloatToPcm16(ch0[i]));
    if (is_stereo) {
      partial_pcm_accum_.push_back(FloatToPcm16(ch1[i]));
    }
  }

  const std::size_t samples_per_sf = static_cast<std::size_t>(xma_samples_per_subframe) * channels;
  std::size_t consumed = 0U;
  while ((partial_pcm_accum_.size() - consumed) >= samples_per_sf) {
    if (subframe_skip_remaining_ > 0U) {
      --subframe_skip_remaining_;
    } else {
      DecodedSubframe sf{};
      sf.is_stereo = is_stereo;
      std::memcpy(sf.samples.data(), partial_pcm_accum_.data() + consumed,
                  samples_per_sf * sizeof(std::int16_t));
      pending_subframes_.push_back(sf);
    }
    consumed += samples_per_sf;
  }
  if (consumed > 0U) {
    partial_pcm_accum_.erase(partial_pcm_accum_.begin(),
                             partial_pcm_accum_.begin() + static_cast<std::ptrdiff_t>(consumed));
  }
}

bool XmaContext::DecodeExtractedFrameLocked(const ExtractedFrame& frame, const XmaContextData& data,
                                            std::uint32_t max_subframes_for_frame,
                                            bool* out_recovered_silence) {
  if (out_recovered_silence != nullptr) {
    *out_recovered_silence = false;
  }
  if (!EnsureCodecInitializedLocked(data)) {
    return false;
  }

  // Build a clean 2,048-byte single-frame XMA packet for libavcodec.
  av_packet_scratch_.fill(0U);
  if (!data.is_xma1) {
    const XmaPacketHeader hdr{
        .frame_count = 1U,
        .frame_offset_in_bits = 0U,
        .packet_metadata = 1U,
        .packet_skip_count = 0U,
    };
    xmetal::base::StoreBigEndian<std::uint32_t>(av_packet_scratch_.data(),
                                                PackXmaPacketHeader(hdr));
  } else {
    const std::uint32_t hdr_word = (static_cast<std::uint32_t>(xma1_seq_num_ & 0x0FU) << 28U);
    xma1_seq_num_ = static_cast<std::uint8_t>((xma1_seq_num_ + 1U) & 0x0FU);
    xmetal::base::StoreBigEndian<std::uint32_t>(av_packet_scratch_.data(), hdr_word);
  }

  // Copy frame bits starting right after the 32-bit packet header, clearing the final
  // `more_frames` trailer bit so FFmpeg completes the packet immediately after this 1 frame.
  const std::uint32_t bit_len = std::min(frame.bit_length, xma_packet_payload_bits);
  for (std::uint32_t b = 0U; b < bit_len; ++b) {
    const std::uint32_t bit_val = (b + 1U == bit_len) ? 0U : ReadBitMsb(frame.bits.data(), b);
    WriteBitMsb(av_packet_scratch_.data(), xma_packet_header_bits + b, bit_val);
  }

  av_packet_unref(av_packet_);
  av_packet_->data = av_packet_scratch_.data();
  av_packet_->size = static_cast<int>(xma_packet_size_bytes);

  const int send_ret = avcodec_send_packet(av_ctx_, av_packet_);
  if (send_ret < 0) {
    // Clean silence recovery: flush libavcodec so malformed packets never permanently mute context.
    avcodec_flush_buffers(av_ctx_);
    frames_sent_since_flush_ = 0U;
    const std::uint32_t sf_count =
        (max_subframes_for_frame > 0U) ? max_subframes_for_frame : xma_subframes_per_frame;
    for (std::uint32_t i = 0U; i < sf_count; ++i) {
      DecodedSubframe silent_sf{};
      silent_sf.is_stereo = data.is_stereo;
      pending_subframes_.push_back(silent_sf);
    }
    if (out_recovered_silence != nullptr) {
      *out_recovered_silence = true;
    }
    return false;
  }

  ++frames_sent_since_flush_;
  for (;;) {
    av_frame_unref(av_frame_);
    const int recv_ret = avcodec_receive_frame(av_ctx_, av_frame_);
    if (recv_ret == 0) {
      AppendDecodedAvFrameLocked(av_frame_, data.is_stereo, max_subframes_for_frame);
      continue;
    }
    if (recv_ret == AVERROR(EAGAIN) || recv_ret == AVERROR_EOF) {
      break;
    }
    // Decode error during frame receive -> flush and recover cleanly with silence.
    avcodec_flush_buffers(av_ctx_);
    frames_sent_since_flush_ = 0U;
    const std::uint32_t sf_count =
        (max_subframes_for_frame > 0U) ? max_subframes_for_frame : xma_subframes_per_frame;
    for (std::uint32_t i = 0U; i < sf_count; ++i) {
      DecodedSubframe silent_sf{};
      silent_sf.is_stereo = data.is_stereo;
      pending_subframes_.push_back(silent_sf);
    }
    if (out_recovered_silence != nullptr) {
      *out_recovered_silence = true;
    }
    return false;
  }

  return true;
}

void XmaContext::FlushCodecLocked(const XmaContextData& data) {
  if (av_ctx_ == nullptr || frames_sent_since_flush_ == 0U) {
    return;
  }

  if (avcodec_send_packet(av_ctx_, nullptr) == 0) {
    for (;;) {
      av_frame_unref(av_frame_);
      const int recv_ret = avcodec_receive_frame(av_ctx_, av_frame_);
      if (recv_ret == 0) {
        AppendDecodedAvFrameLocked(av_frame_, data.is_stereo, xma_subframes_per_frame);
        continue;
      }
      break;
    }
  }

  // Emit any trailing partial subframe padded with zero silence so short streams flush completely.
  if (!partial_pcm_accum_.empty()) {
    const std::uint32_t channels = data.is_stereo ? 2U : 1U;
    const std::size_t samples_per_sf =
        static_cast<std::size_t>(xma_samples_per_subframe) * channels;
    if (subframe_skip_remaining_ > 0U) {
      --subframe_skip_remaining_;
    } else {
      DecodedSubframe tail{};
      tail.is_stereo = data.is_stereo;
      const std::size_t copy_count = std::min(partial_pcm_accum_.size(), samples_per_sf);
      std::memcpy(tail.samples.data(), partial_pcm_accum_.data(),
                  copy_count * sizeof(std::int16_t));
      pending_subframes_.push_back(tail);
    }
    partial_pcm_accum_.clear();
  }

  avcodec_flush_buffers(av_ctx_);
  frames_sent_since_flush_ = 0U;
}

std::uint32_t XmaContext::DrainPendingSubframesToGuestLocked(XmaContextData* data,
                                                             std::uint32_t max_subframes_to_write) {
  if (memory_ == nullptr || data == nullptr || !data->output_buffer_valid ||
      data->output_buffer_ptr == 0U || data->output_buffer_block_count == 0U ||
      pending_subframes_.empty()) {
    return 0U;
  }

  const std::uint8_t cap = data->output_buffer_block_count;
  const std::uint32_t channels = data->ChannelCount();
  const std::uint32_t sf_bytes = data->SubframeBytes();
  std::uint32_t written = 0U;

  while (!pending_subframes_.empty() && data->output_buffer_valid &&
         written < max_subframes_to_write) {
    const auto w = static_cast<std::uint8_t>(data->output_buffer_write_offset % cap);
    const auto r = static_cast<std::uint8_t>(data->output_buffer_read_offset % cap);

    const DecodedSubframe& sf = pending_subframes_.front();
    const std::uint32_t dst_guest =
        data->output_buffer_ptr + (static_cast<std::uint32_t>(w) * sf_bytes);
    std::uint8_t* host_dst = memory_->TranslateVirtual(dst_guest);
    const std::uint32_t sample_count = xma_samples_per_subframe * channels;
    for (std::uint32_t i = 0U; i < sample_count; ++i) {
      xmetal::base::StoreBigEndian<std::int16_t>(
          host_dst + (static_cast<std::size_t>(i) * sizeof(std::int16_t)), sf.samples[i]);
    }

    pending_subframes_.pop_front();
    const auto next_w = static_cast<std::uint8_t>((w + 1U) % cap);
    data->output_buffer_write_offset = next_w;
    ++written;
    ++total_subframes_written_;

    if (next_w == r) {
      data->output_buffer_valid = false;
    }
  }

  return written;
}

XmaWorkResult XmaContext::Work() {
  XmaWorkResult result{};
  std::scoped_lock lock(mutex_);

  if (!enabled_ || !allocated_ || memory_ == nullptr || !memory_->IsInitialized() ||
      guest_ptr_ == 0U) {
    return result;
  }

  XmaContextData data = XmaContextData::LoadFromGuest(*memory_, guest_ptr_);
  if (!data.output_buffer_valid || data.output_buffer_ptr == 0U ||
      data.output_buffer_block_count == 0U) {
    return result;
  }

  const std::uint32_t decode_budget =
      (data.subframe_decode_count > 0U)
          ? static_cast<std::uint32_t>(data.subframe_decode_count)
          : static_cast<std::uint32_t>(data.output_buffer_block_count);

  if (data.subframe_skip_count > 0U) {
    subframe_skip_remaining_ += data.subframe_skip_count;
    data.subframe_skip_count = 0U;
  }

  // 1. Drain any leftover decoded subframes from previous frames first (zero dropped subframes).
  std::uint32_t written_total = DrainPendingSubframesToGuestLocked(&data, decode_budget);
  if (written_total > 0U) {
    result.did_work = true;
    result.subframes_written += written_total;
  }

  // 2. Decode new XMA2 frames while the guest output ring has space and we have valid input.
  constexpr std::uint32_t max_frames_per_tick = 16U;
  for (std::uint32_t iter = 0U;
       iter < max_frames_per_tick && data.output_buffer_valid && written_total < decode_budget;
       ++iter) {
    if (!data.input_buffer_0_valid && !data.input_buffer_1_valid) {
      // Input exhausted: flush any samples still buffered in FFmpeg's internal FIFO.
      if (frames_sent_since_flush_ > 0U) {
        FlushCodecLocked(data);
        const std::uint32_t drained =
            DrainPendingSubframesToGuestLocked(&data, decode_budget - written_total);
        written_total += drained;
        result.subframes_written += drained;
        if (drained > 0U) {
          result.did_work = true;
        }
      }
      break;
    }

    ExtractedFrame extracted{};
    const bool got_frame = ExtractNextFrameFromGuest(*memory_, &data, &extracted);
    if (extracted.packets_crossed > 0U) {
      result.packets_consumed += extracted.packets_crossed;
      total_packets_decoded_ += extracted.packets_crossed;
    }

    if (!got_frame) {
      if (extracted.hit_end_of_stream ||
          (!data.input_buffer_0_valid && !data.input_buffer_1_valid)) {
        FlushCodecLocked(data);
        const std::uint32_t drained =
            DrainPendingSubframesToGuestLocked(&data, decode_budget - written_total);
        written_total += drained;
        result.subframes_written += drained;
        if (drained > 0U) {
          result.did_work = true;
        }
      }
      break;
    }

    result.did_work = true;
    ++result.frames_decoded;
    ++total_frames_decoded_;

    std::uint32_t max_sf_for_frame = xma_subframes_per_frame;
    if (extracted.crossed_loop_end) {
      max_sf_for_frame = static_cast<std::uint32_t>(data.loop_subframe_end) + 1U;
      ++result.loops_taken;
      ++total_loops_taken_;
    }

    bool recovered_silence = false;
    const bool ok =
        DecodeExtractedFrameLocked(extracted, data, max_sf_for_frame, &recovered_silence);
    if (!ok) {
      data.error_status = static_cast<std::uint8_t>(XmaErrorStatus::kDecodeError);
      data.error_set |= data.error_status;
      if (recovered_silence) {
        // Silence recovery keeps the voice alive cleanly (never stuck permanently muted).
        result.recovered_with_silence = true;
        muted_error_ = false;
      } else {
        muted_error_ = true;
      }
    } else {
      muted_error_ = false;
    }

    if (extracted.crossed_loop_end) {
      subframe_skip_remaining_ = data.loop_subframe_start;
    }

    // If this was the last frame of the stream/buffer, flush FFmpeg's FIFO immediately.
    if (extracted.hit_end_of_stream ||
        (!data.input_buffer_0_valid && !data.input_buffer_1_valid && data.loop_count == 0U)) {
      FlushCodecLocked(data);
    }

    const std::uint32_t drained =
        DrainPendingSubframesToGuestLocked(&data, decode_budget - written_total);
    written_total += drained;
    result.subframes_written += drained;
  }

  data.StoreToGuest(*memory_, guest_ptr_);
  return result;
}

}  // namespace xmetal::apu
