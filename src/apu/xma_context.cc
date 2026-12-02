// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/apu/xma_context.h"

#include "xello/base/endian.h"
#include "xello/base/logging.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <new>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavutil/avutil.h>
#include <libavutil/channel_layout.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
}

namespace xello::apu {

namespace {

constexpr std::uint32_t max_valid_xma_frame_bits = xma_packet_payload_bits;
constexpr std::uint32_t min_valid_xma_frame_bits = 16U;
constexpr std::uint32_t xma_context_packed_word_count = 10U;  // Words 0..9; words 10..15 preserved.

void EnsureAvLogQuiet() noexcept {
  static std::once_flag av_log_once;
  std::call_once(av_log_once, []() { av_log_set_level(AV_LOG_QUIET); });
}

[[nodiscard]] bool IsGuestRangeValid(const xello::memory::Memory& memory, std::uint32_t guest_addr,
                                     std::uint32_t byte_size, bool require_write) noexcept {
  if (!memory.IsInitialized() || memory.virtual_membase() == nullptr || guest_addr == 0U ||
      byte_size == 0U) {
    return false;
  }
  const std::uint64_t end_addr = static_cast<std::uint64_t>(guest_addr) + byte_size;
  if (end_addr > xello::memory::virtual_address_space_size) {
    return false;
  }
  const auto& spt = memory.shadow_page_table();
  const std::uint32_t first_page = guest_addr >> xello::memory::guest_page_shift_4k;
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> xello::memory::guest_page_shift_4k);
  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    const auto entry = spt.Load(page);
    if (!entry.IsAllocated() || !entry.IsReadable() || (require_write && !entry.IsWritable())) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] bool ValidatePacketGuestAddr(const xello::memory::Memory& memory,
                                           std::uint32_t buf_ptr, std::uint32_t pkt_idx,
                                           std::uint32_t* out_pkt_addr) noexcept {
  if (buf_ptr == 0U) {
    return false;
  }
  const std::uint64_t addr64 = static_cast<std::uint64_t>(buf_ptr) +
                               (static_cast<std::uint64_t>(pkt_idx) * xma_packet_size_bytes);
  if ((addr64 + xma_packet_size_bytes) > xello::memory::virtual_address_space_size) {
    return false;
  }
  const auto addr32 = static_cast<std::uint32_t>(addr64);
  if (!IsGuestRangeValid(memory, addr32, xma_packet_size_bytes, /*require_write=*/false)) {
    return false;
  }
  if (out_pkt_addr != nullptr) {
    *out_pkt_addr = addr32;
  }
  return true;
}

template <typename TransformFn>
void AtomicUpdateGuestWord(xello::memory::Memory& memory, std::uint32_t word_guest_addr,
                           TransformFn&& transform_host_word) noexcept {
  std::uint8_t* raw_ptr = memory.TranslateVirtual(word_guest_addr);
  if ((reinterpret_cast<std::uintptr_t>(raw_ptr) & 3U) == 0U) {
    std::atomic_ref<std::uint32_t> atomic_word(*reinterpret_cast<std::uint32_t*>(raw_ptr));
    std::uint32_t expected_be = atomic_word.load(std::memory_order_acquire);
    for (;;) {
      const std::uint32_t cur_host = std::byteswap(expected_be);
      const std::uint32_t next_host = transform_host_word(cur_host);
      if (next_host == cur_host) {
        return;
      }
      const std::uint32_t desired_be = std::byteswap(next_host);
      if (atomic_word.compare_exchange_weak(expected_be, desired_be, std::memory_order_acq_rel,
                                            std::memory_order_acquire)) {
        break;
      }
    }
    if (xello::memory::Memory::IsPhysicalMirrorAddress(word_guest_addr)) {
      const std::uint32_t phys = xello::memory::Memory::PhysicalMirrorToPhysical(word_guest_addr);
      memory.dirty_tracker().MarkRangeDirty(phys,
                                            static_cast<std::uint32_t>(sizeof(std::uint32_t)));
    }
    return;
  }

  const auto cur_host = memory.Read<std::uint32_t>(word_guest_addr);
  const std::uint32_t next_host = transform_host_word(cur_host);
  if (next_host != cur_host) {
    memory.Write<std::uint32_t>(word_guest_addr, next_host);
  }
}

[[nodiscard]] inline std::uint32_t ReadValidatedGuestBe32(const xello::memory::Memory& memory,
                                                          std::uint32_t guest_addr) noexcept {
  return xello::base::LoadBigEndian<std::uint32_t>(memory.TranslateVirtual(guest_addr));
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

// Copies `bit_count` MSB-first bits from validated `src` to `dst` up to 8 bits per step (or bulk
// memcpy when byte-aligned), strictly touching only the exact source/destination bytes in range.
inline void CopyBitsMsb(const std::uint8_t* src, std::uint32_t src_bit, std::uint8_t* dst,
                        std::uint32_t dst_bit, std::uint32_t bit_count) noexcept {
  if (((src_bit | dst_bit) & 7U) == 0U && bit_count >= 8U) {
    const std::uint32_t full_bytes = bit_count >> 3U;
    std::memcpy(dst + (dst_bit >> 3U), src + (src_bit >> 3U), full_bytes);
    const std::uint32_t copied_bits = full_bytes << 3U;
    src_bit += copied_bits;
    dst_bit += copied_bits;
    bit_count -= copied_bits;
  }

  while (bit_count > 0U) {
    const std::uint32_t src_off = src_bit & 7U;
    const std::uint32_t dst_off = dst_bit & 7U;
    const std::uint32_t chunk = std::min({bit_count, 8U - src_off, 8U - dst_off});
    const std::uint32_t mask = (1U << chunk) - 1U;
    const std::uint32_t src_shift = 8U - src_off - chunk;
    const std::uint32_t dst_shift = 8U - dst_off - chunk;

    const auto src_val = static_cast<std::uint32_t>(src[src_bit >> 3U]);
    const std::uint32_t bits = (src_val >> src_shift) & mask;
    const auto dst_val = static_cast<std::uint32_t>(dst[dst_bit >> 3U]);
    const std::uint32_t clear_mask = ~(mask << dst_shift);
    dst[dst_bit >> 3U] = static_cast<std::uint8_t>((dst_val & clear_mask) | (bits << dst_shift));

    src_bit += chunk;
    dst_bit += chunk;
    bit_count -= chunk;
  }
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

[[nodiscard]] inline bool BufferContainsBitOffset(const XmaContextData& d, std::uint8_t buf_idx,
                                                  std::uint32_t bit_offset) noexcept {
  const std::uint32_t ptr = ActiveBufferPtr(d, buf_idx);
  const std::uint32_t pkts = ActiveBufferPacketCount(d, buf_idx);
  if (ptr == 0U || pkts == 0U) {
    return false;
  }
  const std::uint64_t total_bits = static_cast<std::uint64_t>(pkts) * xma_packet_size_bits;
  return static_cast<std::uint64_t>(bit_offset) < total_bits;
}

struct LoopStartTarget {
  std::uint8_t buf_idx = 0U;
  std::uint32_t bit_offset = 0U;
};

[[nodiscard]] inline std::uint64_t TotalBufferBits(const XmaContextData& d,
                                                   std::uint8_t buf_idx) noexcept {
  if (ActiveBufferPtr(d, buf_idx) == 0U) {
    return 0ULL;
  }
  return static_cast<std::uint64_t>(ActiveBufferPacketCount(d, buf_idx)) * xma_packet_size_bits;
}

[[nodiscard]] inline LoopStartTarget ResolveLoopStartTarget(
    const XmaContextData& d, std::uint8_t current_buf,
    std::optional<std::uint8_t> tracked_loop_buf) noexcept {
  const std::uint64_t buf0_bits = TotalBufferBits(d, 0U);
  const std::uint64_t buf1_bits = TotalBufferBits(d, 1U);

  // Support combined 26-bit stream bit offsets spanning [buf0, buf1] when loop_start exceeds
  // both individual buffer capacities.
  if (buf0_bits > 0ULL && buf1_bits > 0ULL && !BufferContainsBitOffset(d, 0U, d.loop_start) &&
      !BufferContainsBitOffset(d, 1U, d.loop_start) &&
      static_cast<std::uint64_t>(d.loop_start) >= buf0_bits &&
      (static_cast<std::uint64_t>(d.loop_start) - buf0_bits) < buf1_bits) {
    return LoopStartTarget{
        .buf_idx = 1U,
        .bit_offset = static_cast<std::uint32_t>(d.loop_start - buf0_bits),
    };
  }

  if (tracked_loop_buf.has_value() && BufferContainsBitOffset(d, *tracked_loop_buf, d.loop_start)) {
    return LoopStartTarget{.buf_idx = *tracked_loop_buf, .bit_offset = d.loop_start};
  }
  if (current_buf == 1U && d.input_buffer_0_valid && BufferContainsBitOffset(d, 0U, d.loop_start) &&
      static_cast<std::uint64_t>(d.loop_end) >= buf0_bits) {
    return LoopStartTarget{.buf_idx = 0U, .bit_offset = d.loop_start};
  }
  const auto other_buf = static_cast<std::uint8_t>(current_buf ^ 1U);
  if (!BufferContainsBitOffset(d, current_buf, d.loop_start) &&
      BufferContainsBitOffset(d, other_buf, d.loop_start)) {
    return LoopStartTarget{.buf_idx = other_buf, .bit_offset = d.loop_start};
  }
  return LoopStartTarget{.buf_idx = current_buf, .bit_offset = d.loop_start};
}

[[nodiscard]] inline bool SwitchToOtherValidBuffer(
    XmaContextData* data, std::uint8_t exhausted_buf, bool loop_active,
    std::optional<std::uint8_t>* active_loop_buffer) noexcept {
  const auto other = static_cast<std::uint8_t>(exhausted_buf ^ 1U);
  const bool preserve_loop_buf = loop_active && active_loop_buffer != nullptr &&
                                 active_loop_buffer->has_value() &&
                                 (*(*active_loop_buffer) == exhausted_buf);
  const bool other_is_preserved_loop_buf = loop_active && active_loop_buffer != nullptr &&
                                           active_loop_buffer->has_value() &&
                                           (*(*active_loop_buffer) == other);
  if (other_is_preserved_loop_buf) {
    // Reached end of the non-loop-start buffer without encountering loop_end: avoid infinite
    // ping-pong back to the preserved loop-start buffer.
    SetActiveBufferValid(data, exhausted_buf, false);
    SetActiveBufferValid(data, other, false);
    active_loop_buffer->reset();
    data->input_buffer_read_offset = 0U;
    return false;
  }
  if (ActiveBufferValid(*data, other)) {
    if (!preserve_loop_buf) {
      SetActiveBufferValid(data, exhausted_buf, false);
    }
    data->input_buffer_read_offset = 0U;
    data->current_buffer = other;
    return true;
  }
  SetActiveBufferValid(data, exhausted_buf, false);
  if (preserve_loop_buf) {
    active_loop_buffer->reset();
  }
  data->input_buffer_read_offset = 0U;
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
  bool invalid_buffer = false;
};

// Reads `num_bits` MSB-first bits starting at `cursor`, validating every 2,048-byte packet against
// Memory::shadow_page_table() before dereferencing, traversing packet boundaries (skipping 32-bit
// headers and honoring packet_skip_count), and transitioning across input_buffer_0 <-> 1 when a
// frame straddles a buffer boundary.
[[nodiscard]] bool ReadBitsAcrossPackets(const xello::memory::Memory& memory,
                                         const XmaContextData& data, BitCursor* cursor,
                                         std::uint32_t num_bits, std::uint8_t* out_bits,
                                         std::uint32_t out_bit_offset) noexcept {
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

    std::uint32_t pkt_addr = 0U;
    if (!ValidatePacketGuestAddr(memory, buf_ptr, cursor->pkt_idx, &pkt_addr)) {
      cursor->invalid_buffer = true;
      return false;
    }

    const std::uint32_t avail = xma_packet_size_bits - cursor->bit_in_pkt;
    const std::uint32_t take = std::min(remaining, avail);

    const std::uint8_t* pkt_host = memory.TranslateVirtual(pkt_addr);
    CopyBitsMsb(pkt_host, cursor->bit_in_pkt, out_bits, dst_bit, take);

    cursor->bit_in_pkt += take;
    dst_bit += take;
    remaining -= take;

    if (cursor->bit_in_pkt >= xma_packet_size_bits) {
      const XmaPacketHeader hdr = ParseXmaPacketHeader(ReadValidatedGuestBe32(memory, pkt_addr));
      ++cursor->packets_crossed;

      if (hdr.packet_skip_count == xma_packet_skip_eos) {
        const auto other_buf = static_cast<std::uint8_t>(cursor->buf_idx ^ 1U);
        const bool can_switch_to_other =
            !cursor->switched_buffer && ActiveBufferValid(data, other_buf) &&
            ActiveBufferPtr(data, other_buf) != 0U && ActiveBufferPacketCount(data, other_buf) > 0U;
        if (can_switch_to_other) {
          cursor->switched_buffer = true;
          cursor->exhausted_buf_idx = cursor->buf_idx;
          cursor->buf_idx = other_buf;
          cursor->pkt_idx = 0U;
          cursor->bit_in_pkt = (remaining == 0U) ? 0U : xma_packet_header_bits;
          if (remaining == 0U) {
            return true;
          }
          continue;
        }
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
        if (cursor->switched_buffer || !ActiveBufferValid(data, other_buf) ||
            ActiveBufferPtr(data, other_buf) == 0U ||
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

XmaContextData XmaContextData::LoadFromGuest(const xello::memory::Memory& memory,
                                             std::uint32_t guest_ptr) {
  if (!IsGuestRangeValid(memory, guest_ptr, xma_context_guest_bytes, /*require_write=*/false)) {
    return {};
  }
  std::array<std::uint32_t, xma_context_word_count> words{};
  for (std::uint32_t i = 0U; i < xma_context_packed_word_count; ++i) {
    words[i] = memory.Read<std::uint32_t>(guest_ptr + (i * 4U));
  }
  return UnpackWords(words);
}

void XmaContextData::StoreToGuest(xello::memory::Memory& memory, std::uint32_t guest_ptr) const {
  if (!IsGuestRangeValid(memory, guest_ptr, xma_context_guest_bytes, /*require_write=*/true)) {
    return;
  }
  std::array<std::uint32_t, xma_context_word_count> words{};
  PackWords(&words);
  // Write only words 0..9; preserve words 10..15 in guest RAM untouched.
  for (std::uint32_t i = 0U; i < xma_context_packed_word_count; ++i) {
    memory.Write<std::uint32_t>(guest_ptr + (i * 4U), words[i]);
  }
}

// ============================================================================
// XmaContext Frame Extraction (Packet-Straddling + Cross-Buffer Bit-Offset Looping)
// ============================================================================

bool XmaContext::ExtractNextFrameFromGuest(const xello::memory::Memory& memory,
                                           XmaContextData* data, ExtractedFrame* out_frame,
                                           std::optional<std::uint8_t>* active_loop_buffer) {
  if (data == nullptr || out_frame == nullptr) {
    return false;
  }
  out_frame->bit_length = 0U;
  out_frame->start_bit_offset = 0U;
  out_frame->end_bit_offset = 0U;
  out_frame->straddled_packet_boundary = false;
  out_frame->crossed_loop_end = false;
  out_frame->hit_end_of_stream = false;
  out_frame->invalid_buffer = false;
  out_frame->packets_crossed = 0U;

  std::optional<std::uint8_t> local_loop_buf;
  std::optional<std::uint8_t>* loop_buf_ptr =
      (active_loop_buffer != nullptr) ? active_loop_buffer : &local_loop_buf;

  const bool loop_active = (data->loop_count > 0U) && (data->loop_end > 0U);
  if (!loop_active) {
    loop_buf_ptr->reset();
  }

  // Select active buffer; if current buffer is invalid, automatically switch if the other is valid.
  if (!ActiveBufferValid(*data, data->current_buffer)) {
    const auto other = static_cast<std::uint8_t>(data->current_buffer ^ 1U);
    if (!ActiveBufferValid(*data, other)) {
      return false;
    }
    data->current_buffer = other;
    data->input_buffer_read_offset = 0U;
  }

  if (loop_active && !loop_buf_ptr->has_value()) {
    const LoopStartTarget target =
        ResolveLoopStartTarget(*data, data->current_buffer, std::nullopt);
    if (target.buf_idx == data->current_buffer &&
        BufferContainsBitOffset(*data, target.buf_idx, target.bit_offset)) {
      *loop_buf_ptr = target.buf_idx;
    }
  }

  for (std::uint32_t step_guard = 0U; step_guard < 4096U; ++step_guard) {
    const std::uint8_t buf_idx = data->current_buffer;
    const std::uint32_t buf_ptr = ActiveBufferPtr(*data, buf_idx);
    const std::uint32_t pkt_count = ActiveBufferPacketCount(*data, buf_idx);

    if (!ActiveBufferValid(*data, buf_idx) || buf_ptr == 0U || pkt_count == 0U) {
      if (SwitchToOtherValidBuffer(data, buf_idx, loop_active, loop_buf_ptr)) {
        continue;
      }
      return false;
    }

    std::uint32_t pkt_idx = data->input_buffer_read_offset / xma_packet_size_bits;
    std::uint32_t bit_in_pkt = data->input_buffer_read_offset % xma_packet_size_bits;

    if (pkt_idx >= pkt_count) {
      if (SwitchToOtherValidBuffer(data, buf_idx, loop_active, loop_buf_ptr)) {
        continue;
      }
      return false;
    }

    // If positioned at packet header (bits 0..31), parse XMA2 packet header and seek to
    // first frame starting in this packet (32 + frame_offset_in_bits).
    if (bit_in_pkt < xma_packet_header_bits) {
      std::uint32_t pkt_addr = 0U;
      if (!ValidatePacketGuestAddr(memory, buf_ptr, pkt_idx, &pkt_addr)) {
        out_frame->invalid_buffer = true;
        data->error_status = static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer);
        data->error_set |= data->error_status;
        SetActiveBufferValid(data, buf_idx, false);
        data->input_buffer_read_offset = 0U;
        return false;
      }
      const XmaPacketHeader hdr = ParseXmaPacketHeader(ReadValidatedGuestBe32(memory, pkt_addr));
      if (hdr.frame_offset_in_bits >= xma_packet_payload_bits) {
        // No new frame starts in this packet; advance by 1 + packet_skip_count packets.
        ++out_frame->packets_crossed;
        if (hdr.packet_skip_count == xma_packet_skip_eos) {
          if (SwitchToOtherValidBuffer(data, buf_idx, loop_active, loop_buf_ptr)) {
            continue;
          }
          loop_buf_ptr->reset();
          SetActiveBufferValid(data, buf_idx, false);
          data->input_buffer_read_offset = 0U;
          out_frame->hit_end_of_stream = true;
          return false;
        }
        const std::uint32_t next_pkt = pkt_idx + 1U + hdr.packet_skip_count;
        if (next_pkt >= pkt_count) {
          if (SwitchToOtherValidBuffer(data, buf_idx, loop_active, loop_buf_ptr)) {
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
      if (peek_cursor.invalid_buffer) {
        out_frame->invalid_buffer = true;
        data->error_status = static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer);
        data->error_set |= data->error_status;
        SetActiveBufferValid(data, peek_cursor.buf_idx, false);
      }
      return false;
    }

    const std::uint32_t frame_len_bits = ((static_cast<std::uint32_t>(len_bytes[0U]) << 7U) |
                                          (static_cast<std::uint32_t>(len_bytes[1U]) >> 1U)) &
                                         0x7FFFU;

    // Terminator (0x7FFF) or padding -> advance to next packet in stream.
    if (frame_len_bits == xma_end_of_stream_sentinel || frame_len_bits < min_valid_xma_frame_bits ||
        frame_len_bits > max_valid_xma_frame_bits) {
      std::uint32_t pkt_addr = 0U;
      if (!ValidatePacketGuestAddr(memory, buf_ptr, pkt_idx, &pkt_addr)) {
        out_frame->invalid_buffer = true;
        data->error_status = static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer);
        data->error_set |= data->error_status;
        SetActiveBufferValid(data, buf_idx, false);
        data->input_buffer_read_offset = 0U;
        return false;
      }
      const XmaPacketHeader hdr = ParseXmaPacketHeader(ReadValidatedGuestBe32(memory, pkt_addr));
      ++out_frame->packets_crossed;

      if (hdr.packet_skip_count == xma_packet_skip_eos) {
        if (SwitchToOtherValidBuffer(data, buf_idx, loop_active, loop_buf_ptr)) {
          continue;
        }
        loop_buf_ptr->reset();
        SetActiveBufferValid(data, buf_idx, false);
        data->input_buffer_read_offset = 0U;
        out_frame->hit_end_of_stream = true;
        return false;
      }
      const std::uint32_t next_pkt = pkt_idx + 1U + hdr.packet_skip_count;
      if (next_pkt >= pkt_count) {
        if (SwitchToOtherValidBuffer(data, buf_idx, loop_active, loop_buf_ptr)) {
          continue;
        }
        return false;
      }
      data->input_buffer_read_offset = next_pkt * xma_packet_size_bits;
      continue;
    }

    // Extract the complete frame_len_bits across packet/buffer boundaries (0 heap allocations).
    BitCursor read_cursor{};
    read_cursor.buf_idx = buf_idx;
    read_cursor.pkt_idx = pkt_idx;
    read_cursor.bit_in_pkt = bit_in_pkt;

    const std::size_t frame_bytes = (frame_len_bits + 7U) / 8U;
    std::memset(out_frame->bits.data(), 0, frame_bytes);
    if (!ReadBitsAcrossPackets(memory, *data, &read_cursor, frame_len_bits, out_frame->bits.data(),
                               0U)) {
      if (read_cursor.invalid_buffer) {
        out_frame->invalid_buffer = true;
        data->error_status = static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer);
        data->error_set |= data->error_status;
        SetActiveBufferValid(data, read_cursor.buf_idx, false);
      }
      // Straddling frame waiting on next guest buffer — preserve context cursor cleanly.
      return false;
    }

    const std::uint32_t end_in_cursor_buf =
        (read_cursor.pkt_idx * xma_packet_size_bits) + read_cursor.bit_in_pkt;

    out_frame->bit_length = frame_len_bits;
    out_frame->start_bit_offset = start_bit_offset;
    out_frame->end_bit_offset = end_in_cursor_buf;
    out_frame->straddled_packet_boundary = (read_cursor.packets_crossed > 0U);
    out_frame->packets_crossed += read_cursor.packets_crossed;
    out_frame->hit_end_of_stream = read_cursor.hit_eos;

    // Evaluate bit-offset loop boundary BEFORE finalizing next read offset, including frames that
    // straddle input_buffer_0 <-> input_buffer_1 and combined 26-bit stream bit offsets.
    // Note: end_bit_offset is exclusive (start bit of the next frame), so strict `>` / `<` avoids
    // triggering early on the frame immediately preceding `loop_end`.
    bool reached_loop_end = false;
    if (loop_active) {
      const std::uint64_t buf0_total_bits = TotalBufferBits(*data, 0U);
      const std::uint64_t buf1_total_bits = TotalBufferBits(*data, 1U);
      if (!read_cursor.switched_buffer) {
        std::uint32_t effective_loop_end = data->loop_end;
        if (buf_idx == 1U && !BufferContainsBitOffset(*data, 1U, data->loop_end) &&
            buf0_total_bits > 0ULL &&
            static_cast<std::uint64_t>(data->loop_end) >= buf0_total_bits &&
            (static_cast<std::uint64_t>(data->loop_end) - buf0_total_bits) < buf1_total_bits) {
          effective_loop_end = static_cast<std::uint32_t>(data->loop_end - buf0_total_bits);
        }

        // Guard against misinterpreting a loop_end pointing into the next valid buffer's straddled
        // continuation tail [32, 32 + next_hdr.frame_offset_in_bits) as an interior bit of Frame 0.
        bool loop_end_targets_next_buf_tail = false;
        const auto other_buf = static_cast<std::uint8_t>(buf_idx ^ 1U);
        if (start_bit_offset != effective_loop_end && ActiveBufferValid(*data, other_buf) &&
            ActiveBufferPacketCount(*data, other_buf) > 0U) {
          std::uint32_t other_pkt0_addr = 0U;
          if (ValidatePacketGuestAddr(memory, ActiveBufferPtr(*data, other_buf), 0U,
                                      &other_pkt0_addr)) {
            const XmaPacketHeader other_hdr =
                ParseXmaPacketHeader(ReadValidatedGuestBe32(memory, other_pkt0_addr));
            if (other_hdr.frame_offset_in_bits > 0U &&
                other_hdr.frame_offset_in_bits < xma_packet_payload_bits &&
                effective_loop_end >= xma_packet_header_bits &&
                effective_loop_end < (xma_packet_header_bits + other_hdr.frame_offset_in_bits)) {
              loop_end_targets_next_buf_tail = true;
            }
          }
        }

        bool end_matches_packet_tail_loop = false;
        if (!loop_end_targets_next_buf_tail && start_bit_offset < effective_loop_end &&
            end_in_cursor_buf == effective_loop_end) {
          // Distinguish `loop_end == start_of_next_frame` (where a valid frame length prefix in
          // [min_valid_xma_frame_bits, max_valid_xma_frame_bits] immediately follows) from
          // `loop_end == exclusive_end_of_final_frame` (followed by 0x7FFF sentinel, padding, or
          // packet EOS boundary).
          if (read_cursor.hit_eos || read_cursor.switched_buffer) {
            end_matches_packet_tail_loop = true;
          } else {
            BitCursor next_peek = read_cursor;
            std::array<std::uint8_t, 2> next_len_bytes{};
            if (!ReadBitsAcrossPackets(memory, *data, &next_peek, xma_frame_length_prefix_bits,
                                       next_len_bytes.data(), 0U)) {
              end_matches_packet_tail_loop = true;
            } else {
              const std::uint32_t next_len_bits =
                  ((static_cast<std::uint32_t>(next_len_bytes[0U]) << 7U) |
                   (static_cast<std::uint32_t>(next_len_bytes[1U]) >> 1U)) &
                  0x7FFFU;
              if (next_len_bits == xma_end_of_stream_sentinel ||
                  next_len_bits < min_valid_xma_frame_bits ||
                  next_len_bits > max_valid_xma_frame_bits) {
                end_matches_packet_tail_loop = true;
              }
            }
          }
        }

        reached_loop_end =
            (start_bit_offset == effective_loop_end) || end_matches_packet_tail_loop ||
            (!loop_end_targets_next_buf_tail && start_bit_offset < effective_loop_end &&
             end_in_cursor_buf > effective_loop_end);
      } else {
        const std::uint64_t start_buf_total_bits =
            static_cast<std::uint64_t>(pkt_count) * xma_packet_size_bits;
        const std::uint64_t next_buf_total_bits = TotalBufferBits(*data, read_cursor.buf_idx);
        std::uint32_t loop_end_in_next_buf = data->loop_end;
        if (!BufferContainsBitOffset(*data, buf_idx, data->loop_end) &&
            !BufferContainsBitOffset(*data, read_cursor.buf_idx, data->loop_end) &&
            static_cast<std::uint64_t>(data->loop_end) >= start_buf_total_bits &&
            (static_cast<std::uint64_t>(data->loop_end) - start_buf_total_bits) <
                next_buf_total_bits) {
          loop_end_in_next_buf = static_cast<std::uint32_t>(data->loop_end - start_buf_total_bits);
        }
        const bool crossed_in_start_buf =
            (start_bit_offset == data->loop_end) ||
            (start_bit_offset < data->loop_end &&
             static_cast<std::uint64_t>(data->loop_end) <= start_buf_total_bits);
        const bool crossed_in_next_buf = (end_in_cursor_buf > xma_packet_header_bits) &&
                                         (loop_end_in_next_buf >= xma_packet_header_bits) &&
                                         (loop_end_in_next_buf < end_in_cursor_buf);
        reached_loop_end = crossed_in_start_buf || crossed_in_next_buf;
      }
    }

    if (reached_loop_end) {
      out_frame->crossed_loop_end = true;
      out_frame->hit_end_of_stream = false;
      if (data->loop_count != xma_infinite_loop_count) {
        --data->loop_count;
      }
      const LoopStartTarget restart = ResolveLoopStartTarget(*data, buf_idx, *loop_buf_ptr);
      data->input_buffer_read_offset = restart.bit_offset;
      SetActiveBufferValid(data, restart.buf_idx, true);
      data->current_buffer = restart.buf_idx;
      if (data->loop_count == 0U) {
        loop_buf_ptr->reset();
      } else {
        *loop_buf_ptr = restart.buf_idx;
      }
    } else if (read_cursor.hit_eos) {
      loop_buf_ptr->reset();
      SetActiveBufferValid(data, buf_idx, false);
      data->input_buffer_read_offset = 0U;
    } else if (read_cursor.switched_buffer) {
      const bool preserve_loop_buf = loop_active && loop_buf_ptr->has_value() &&
                                     (*(*loop_buf_ptr) == read_cursor.exhausted_buf_idx);
      if (!preserve_loop_buf) {
        SetActiveBufferValid(data, read_cursor.exhausted_buf_idx, false);
      }
      data->current_buffer = read_cursor.buf_idx;
      data->input_buffer_read_offset = end_in_cursor_buf;
    } else {
      data->input_buffer_read_offset = end_in_cursor_buf;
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
  DestroyAllAvHandlesLocked();
  scratch_.reset();
}

void XmaContext::Initialize(std::uint32_t context_id, xello::memory::Memory* memory,
                            std::uint32_t guest_ptr) noexcept {
  EnsureAvLogQuiet();

  std::scoped_lock lock(mutex_);
  id_ = context_id;
  memory_ = memory;
  guest_ptr_ = guest_ptr;
  allocated_.store(guest_ptr != 0U, std::memory_order_release);
  enabled_.store(false, std::memory_order_release);
  muted_error_.store(false, std::memory_order_release);
  guest_locked_.store(false, std::memory_order_release);
  subframe_skip_remaining_ = 0U;
  frames_sent_since_flush_ = 0U;
  xma1_seq_num_ = 0U;
  loop_start_buffer_.reset();

  if (memory_ == nullptr) {
    DestroyAllAvHandlesLocked();
    scratch_.reset();
    return;
  }

  DestroyCodecContextLocked();
  // Pre-allocate fixed scratch storage and reusable AVFrame/AVPacket off the decode worker thread.
  (void)EnsureScratchAllocatedLocked();
  if (scratch_ != nullptr) {
    scratch_->ResetBuffers();
  }
  if (av_frame_ == nullptr) {
    av_frame_ = av_frame_alloc();
  }
  if (av_packet_ == nullptr) {
    av_packet_ = av_packet_alloc();
  }
  if (guest_ptr_ != 0U && memory_->IsInitialized() &&
      IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/false)) {
    const XmaContextData init_data = XmaContextData::LoadFromGuest(*memory_, guest_ptr_);
    (void)EnsureCodecInitializedLocked(init_data);
  }
}

void XmaContext::SetGuestPtr(std::uint32_t guest_ptr) noexcept {
  std::scoped_lock lock(mutex_);
  guest_ptr_ = guest_ptr;
  allocated_.store(guest_ptr != 0U, std::memory_order_release);
}

void XmaContext::Enable() noexcept {
  std::scoped_lock lock(mutex_);
  enabled_.store(true, std::memory_order_release);
}

void XmaContext::Disable() noexcept {
  std::scoped_lock lock(mutex_);
  enabled_.store(false, std::memory_order_release);
}

void XmaContext::Lock() noexcept {
  std::scoped_lock lock(mutex_);
  guest_locked_.store(true, std::memory_order_release);
}

bool XmaContext::TryLock() noexcept {
  std::unique_lock lock(mutex_, std::try_to_lock);
  if (!lock.owns_lock()) {
    return false;
  }
  bool expected = false;
  return guest_locked_.compare_exchange_strong(expected, true, std::memory_order_acq_rel);
}

void XmaContext::Unlock() noexcept {
  guest_locked_.store(false, std::memory_order_release);
}

void XmaContext::PrepareCodec() noexcept {
  std::scoped_lock lock(mutex_);
  if (memory_ == nullptr || !memory_->IsInitialized() || guest_ptr_ == 0U ||
      !IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/false)) {
    return;
  }
  const XmaContextData data = XmaContextData::LoadFromGuest(*memory_, guest_ptr_);
  (void)EnsureScratchAllocatedLocked();
  (void)EnsureCodecInitializedLocked(data);
}

void XmaContext::Clear() noexcept {
  std::scoped_lock lock(mutex_);
  enabled_.store(false, std::memory_order_release);
  muted_error_.store(false, std::memory_order_release);
  guest_locked_.store(false, std::memory_order_release);
  if (scratch_ != nullptr) {
    scratch_->ResetBuffers();
  }
  subframe_skip_remaining_ = 0U;
  frames_sent_since_flush_ = 0U;
  xma1_seq_num_ = 0U;
  loop_start_buffer_.reset();
  if (av_ctx_ != nullptr) {
    avcodec_flush_buffers(av_ctx_);
  }
  if (av_packet_ != nullptr) {
    av_packet_unref(av_packet_);
  }
  if (av_frame_ != nullptr) {
    av_frame_unref(av_frame_);
  }
  if (memory_ != nullptr && memory_->IsInitialized() && guest_ptr_ != 0U &&
      IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/true)) {
    memory_->ZeroGuest(guest_ptr_, xma_context_guest_bytes);
  }
}

void XmaContext::Reset() noexcept {
  std::scoped_lock lock(mutex_);
  muted_error_.store(false, std::memory_order_release);
  if (scratch_ != nullptr) {
    scratch_->ResetBuffers();
  }
  subframe_skip_remaining_ = 0U;
  frames_sent_since_flush_ = 0U;
  xma1_seq_num_ = 0U;
  loop_start_buffer_.reset();
  if (av_ctx_ != nullptr) {
    avcodec_flush_buffers(av_ctx_);
  }
  if (memory_ != nullptr && memory_->IsInitialized() && guest_ptr_ != 0U &&
      IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/true)) {
    // Clear only error_status [9:5] and error_set [14:10] in Word 9 via atomic CAS.
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + (9U * 4U), [](std::uint32_t cur_host) noexcept {
      constexpr std::uint32_t error_fields_mask = (0x1FU << 5U) | (0x1FU << 10U);
      return cur_host & ~error_fields_mask;
    });
  }
}

std::uint32_t XmaContext::guest_ptr() const noexcept {
  std::scoped_lock lock(mutex_);
  return guest_ptr_;
}

bool XmaContext::is_enabled() const noexcept {
  // Retains mutex_ acquisition so kernel XMABlockWhileInUse synchronizes with in-flight Work().
  std::scoped_lock lock(mutex_);
  return enabled_.load(std::memory_order_acquire);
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

bool XmaContext::EnsureScratchAllocatedLocked() noexcept {
  if (scratch_ != nullptr) {
    return true;
  }
  scratch_.reset(new (std::nothrow) ScratchStorage{});
  return scratch_ != nullptr;
}

void XmaContext::DestroyCodecContextLocked() noexcept {
  codec_ready_.store(false, std::memory_order_release);
  if (av_ctx_ != nullptr) {
    avcodec_free_context(&av_ctx_);
  }
  if (av_packet_ != nullptr) {
    av_packet_unref(av_packet_);
  }
  if (av_frame_ != nullptr) {
    av_frame_unref(av_frame_);
  }
  codec_sample_rate_ = 0U;
  codec_is_stereo_ = false;
  codec_is_xma1_ = false;
  frames_sent_since_flush_ = 0U;
}

void XmaContext::DestroyAllAvHandlesLocked() noexcept {
  DestroyCodecContextLocked();
  if (av_packet_ != nullptr) {
    av_packet_free(&av_packet_);
  }
  if (av_frame_ != nullptr) {
    av_frame_free(&av_frame_);
  }
}

bool XmaContext::EnsureCodecInitializedLocked(const XmaContextData& data) noexcept {
  EnsureAvLogQuiet();

  const std::uint32_t rate = data.SampleRateHz();
  if (av_ctx_ != nullptr && av_frame_ != nullptr && av_packet_ != nullptr &&
      codec_sample_rate_ == rate && codec_is_stereo_ == data.is_stereo &&
      codec_is_xma1_ == data.is_xma1) {
    return true;
  }

  DestroyCodecContextLocked();

  const AVCodecID codec_id = data.is_xma1 ? AV_CODEC_ID_XMA1 : AV_CODEC_ID_XMA2;
  const AVCodec* codec = avcodec_find_decoder(codec_id);
  if (codec == nullptr) {
    return false;
  }

  av_ctx_ = avcodec_alloc_context3(codec);
  if (av_frame_ == nullptr) {
    av_frame_ = av_frame_alloc();
  }
  if (av_packet_ == nullptr) {
    av_packet_ = av_packet_alloc();
  }
  if (av_ctx_ == nullptr || av_frame_ == nullptr || av_packet_ == nullptr) {
    DestroyCodecContextLocked();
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
      DestroyCodecContextLocked();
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
      DestroyCodecContextLocked();
      return false;
    }
    extra[4U] = 1U;  // num_streams = 1
    extra[25U] = static_cast<std::uint8_t>(channels);
    av_ctx_->extradata = extra;
    av_ctx_->extradata_size = static_cast<int>(xma1_extradata_size);
  }

  // Disable FFmpeg's automatic 64-sample first-packet strip (`wmaprodec.c:1847` `skip_samples=64`)
  // so every decoded XMA1/XMA2 frame aligns to exact 512-sample (4 x 128-sample subframe) units.
  av_ctx_->flags2 = static_cast<int>(static_cast<unsigned int>(av_ctx_->flags2) |
                                     static_cast<unsigned int>(AV_CODEC_FLAG2_SKIP_MANUAL));

  if (avcodec_open2(av_ctx_, codec, nullptr) < 0) {
    DestroyCodecContextLocked();
    return false;
  }

  codec_sample_rate_ = rate;
  codec_is_stereo_ = data.is_stereo;
  codec_is_xma1_ = data.is_xma1;
  codec_ready_.store(true, std::memory_order_release);
  frames_sent_since_flush_ = 0U;
  xma1_seq_num_ = 0U;
  if (scratch_ != nullptr) {
    scratch_->ResetFrameWindows();
  }
  return true;
}

void XmaContext::AppendDecodedAvFrameLocked(const AVFrame* av_frame, bool is_stereo) noexcept {
  if (av_frame == nullptr || av_frame->nb_samples <= 0 || scratch_ == nullptr) {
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
  const std::size_t samples_per_sf = static_cast<std::size_t>(xma_samples_per_subframe) * channels;

  for (std::uint32_t i = 0U; i < nb_samples; ++i) {
    scratch_->partial_pcm_accum[scratch_->partial_pcm_count++] = FloatToPcm16(ch0[i]);
    if (is_stereo) {
      scratch_->partial_pcm_accum[scratch_->partial_pcm_count++] = FloatToPcm16(ch1[i]);
    }
    if (scratch_->partial_pcm_count >= samples_per_sf) {
      if (scratch_->subframe_in_frame == 0U) {
        scratch_->active_window = scratch_->PopFrameWindowOrDefault();
      }
      const std::uint8_t sf_idx = scratch_->subframe_in_frame;
      if (sf_idx >= scratch_->active_window.skip_subframes &&
          sf_idx < scratch_->active_window.end_subframe) {
        DecodedSubframe sf{};
        sf.is_stereo = is_stereo;
        std::memcpy(sf.samples.data(), scratch_->partial_pcm_accum.data(),
                    samples_per_sf * sizeof(std::int16_t));
        scratch_->PushPendingSubframe(sf);
      }
      scratch_->subframe_in_frame =
          static_cast<std::uint8_t>((sf_idx + 1U) % xma_subframes_per_frame);
      scratch_->partial_pcm_count = 0U;
    }
  }
}

bool XmaContext::DecodeExtractedFrameLocked(const ExtractedFrame& frame, const XmaContextData& data,
                                            FrameSubframeWindow window,
                                            bool* out_recovered_silence) noexcept {
  if (out_recovered_silence != nullptr) {
    *out_recovered_silence = false;
  }
  if (scratch_ == nullptr || !EnsureCodecInitializedLocked(data)) {
    return false;
  }

  // Build a clean 2,048-byte single-frame XMA packet for libavcodec.
  scratch_->av_packet_scratch.fill(0U);
  if (!data.is_xma1) {
    const XmaPacketHeader hdr{
        .frame_count = 1U,
        .frame_offset_in_bits = 0U,
        .packet_metadata = 1U,
        .packet_skip_count = 0U,
    };
    xello::base::StoreBigEndian<std::uint32_t>(scratch_->av_packet_scratch.data(),
                                               PackXmaPacketHeader(hdr));
  } else {
    const std::uint32_t hdr_word = (static_cast<std::uint32_t>(xma1_seq_num_ & 0x0FU) << 28U);
    xma1_seq_num_ = static_cast<std::uint8_t>((xma1_seq_num_ + 1U) & 0x0FU);
    xello::base::StoreBigEndian<std::uint32_t>(scratch_->av_packet_scratch.data(), hdr_word);
  }

  // Copy frame bits starting right after the 32-bit packet header (byte 4), clearing the final
  // `more_frames` trailer bit so FFmpeg completes the packet immediately after this 1 frame.
  const std::uint32_t bit_len = std::min(frame.bit_length, xma_packet_payload_bits);
  if (bit_len > 0U) {
    const std::uint32_t full_bytes = bit_len >> 3U;
    const std::uint32_t rem_bits = bit_len & 7U;
    if (full_bytes > 0U) {
      std::memcpy(scratch_->av_packet_scratch.data() + 4U, frame.bits.data(), full_bytes);
    }
    if (rem_bits > 0U) {
      const auto tail_mask = static_cast<std::uint8_t>(0xFFU << (8U - rem_bits));
      scratch_->av_packet_scratch[4U + full_bytes] =
          static_cast<std::uint8_t>(frame.bits[full_bytes] & tail_mask);
    }
    WriteBitMsb(scratch_->av_packet_scratch.data(), xma_packet_header_bits + bit_len - 1U, 0U);
  }

  av_packet_unref(av_packet_);
  av_packet_->data = scratch_->av_packet_scratch.data();
  av_packet_->size = static_cast<int>(xma_packet_size_bytes);

  const auto push_recovery_silence = [&]() noexcept {
    avcodec_flush_buffers(av_ctx_);
    frames_sent_since_flush_ = 0U;
    scratch_->ResetFrameWindows();
    const std::uint32_t sf_count =
        (window.end_subframe > window.skip_subframes)
            ? static_cast<std::uint32_t>(window.end_subframe - window.skip_subframes)
            : 0U;
    for (std::uint32_t i = 0U; i < sf_count; ++i) {
      DecodedSubframe silent_sf{};
      silent_sf.is_stereo = data.is_stereo;
      scratch_->PushPendingSubframe(silent_sf);
    }
    if (out_recovered_silence != nullptr) {
      *out_recovered_silence = true;
    }
  };

  const int send_ret = avcodec_send_packet(av_ctx_, av_packet_);
  if (send_ret < 0) {
    // Clean silence recovery: flush libavcodec so malformed packets never permanently mute context.
    push_recovery_silence();
    return false;
  }

  scratch_->PushFrameWindow(window);
  ++frames_sent_since_flush_;
  for (;;) {
    av_frame_unref(av_frame_);
    const int recv_ret = avcodec_receive_frame(av_ctx_, av_frame_);
    if (recv_ret == 0) {
      AppendDecodedAvFrameLocked(av_frame_, data.is_stereo);
      continue;
    }
    if (recv_ret == AVERROR(EAGAIN) || recv_ret == AVERROR_EOF) {
      break;
    }
    // Decode error during frame receive -> flush and recover cleanly with silence.
    push_recovery_silence();
    return false;
  }

  return true;
}

void XmaContext::FlushCodecLocked(const XmaContextData& data) noexcept {
  if (av_ctx_ == nullptr || frames_sent_since_flush_ == 0U || scratch_ == nullptr) {
    return;
  }

  if (avcodec_send_packet(av_ctx_, nullptr) == 0) {
    for (;;) {
      av_frame_unref(av_frame_);
      const int recv_ret = avcodec_receive_frame(av_ctx_, av_frame_);
      if (recv_ret == 0) {
        AppendDecodedAvFrameLocked(av_frame_, data.is_stereo);
        continue;
      }
      break;
    }
  }

  // Emit any trailing partial subframe padded with zero silence so short streams flush completely.
  if (scratch_->partial_pcm_count > 0U) {
    const std::uint32_t channels = data.is_stereo ? 2U : 1U;
    const std::size_t samples_per_sf =
        static_cast<std::size_t>(xma_samples_per_subframe) * channels;
    if (scratch_->subframe_in_frame == 0U) {
      scratch_->active_window = scratch_->PopFrameWindowOrDefault();
    }
    const std::uint8_t sf_idx = scratch_->subframe_in_frame;
    if (sf_idx >= scratch_->active_window.skip_subframes &&
        sf_idx < scratch_->active_window.end_subframe) {
      DecodedSubframe tail{};
      tail.is_stereo = data.is_stereo;
      const std::size_t copy_count = std::min(scratch_->partial_pcm_count, samples_per_sf);
      std::memcpy(tail.samples.data(), scratch_->partial_pcm_accum.data(),
                  copy_count * sizeof(std::int16_t));
      scratch_->PushPendingSubframe(tail);
    }
  }

  avcodec_flush_buffers(av_ctx_);
  frames_sent_since_flush_ = 0U;
  scratch_->ResetFrameWindows();
}

std::uint32_t XmaContext::DrainPendingSubframesToGuestLocked(
    XmaContextData* data, std::uint32_t max_subframes_to_write) noexcept {
  if (memory_ == nullptr || data == nullptr || scratch_ == nullptr || !data->output_buffer_valid ||
      data->output_buffer_ptr == 0U || data->output_buffer_block_count == 0U ||
      scratch_->PendingEmpty()) {
    return 0U;
  }

  const std::uint8_t cap = data->output_buffer_block_count;
  const std::uint32_t channels = data->ChannelCount();
  const std::uint32_t sf_bytes = data->SubframeBytes();
  std::uint32_t written = 0U;
  std::array<std::uint8_t, xma_samples_per_subframe * 2U * sizeof(std::int16_t)> be_subframe{};

  while (!scratch_->PendingEmpty() && data->output_buffer_valid &&
         written < max_subframes_to_write) {
    const auto w = static_cast<std::uint8_t>(data->output_buffer_write_offset % cap);
    const auto r = static_cast<std::uint8_t>(data->output_buffer_read_offset % cap);

    const std::uint64_t dst_guest64 =
        static_cast<std::uint64_t>(data->output_buffer_ptr) +
        (static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(sf_bytes));
    if ((dst_guest64 + sf_bytes) > xello::memory::virtual_address_space_size ||
        !IsGuestRangeValid(*memory_, static_cast<std::uint32_t>(dst_guest64), sf_bytes,
                           /*require_write=*/true)) {
      data->error_status = static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer);
      data->error_set |= data->error_status;
      data->output_buffer_valid = false;
      break;
    }

    const DecodedSubframe& sf = scratch_->FrontPendingSubframe();
    const std::uint32_t sample_count = xma_samples_per_subframe * channels;
    for (std::uint32_t i = 0U; i < sample_count; ++i) {
      xello::base::StoreBigEndian<std::int16_t>(
          be_subframe.data() + (static_cast<std::size_t>(i) * sizeof(std::int16_t)), sf.samples[i]);
    }
    memory_->CopyToGuest(static_cast<std::uint32_t>(dst_guest64), be_subframe.data(), sf_bytes);

    scratch_->PopPendingSubframe();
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

void XmaContext::CommitDecoderStateToGuestLocked(const XmaContextData& snapshot,
                                                 const XmaContextData& updated) noexcept {
  if (memory_ == nullptr || !memory_->IsInitialized() || guest_ptr_ == 0U ||
      !IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/true)) {
    return;
  }

  // Word 0: update ONLY decoder-owned fields (loop_count [19:12], valid bit clears/loop-rearms
  // [20..21], output_buffer_write_offset [31:27]). Never overwrite concurrent guest 0->1 valid
  // transitions or guest-owned packet/block counts.
  const bool loop_count_changed = (updated.loop_count != snapshot.loop_count);
  const bool clear_buf0_valid = snapshot.input_buffer_0_valid && !updated.input_buffer_0_valid;
  const bool set_buf0_valid = !snapshot.input_buffer_0_valid && updated.input_buffer_0_valid;
  const bool clear_buf1_valid = snapshot.input_buffer_1_valid && !updated.input_buffer_1_valid;
  const bool set_buf1_valid = !snapshot.input_buffer_1_valid && updated.input_buffer_1_valid;
  const bool write_off_changed =
      (updated.output_buffer_write_offset != snapshot.output_buffer_write_offset);

  if (loop_count_changed || clear_buf0_valid || set_buf0_valid || clear_buf1_valid ||
      set_buf1_valid || write_off_changed) {
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + 0U, [&](std::uint32_t cur) noexcept {
      std::uint32_t next = cur;
      if (loop_count_changed) {
        next = (next & ~(0xFFU << 12U)) | (static_cast<std::uint32_t>(updated.loop_count) << 12U);
      }
      if (clear_buf0_valid) {
        next &= ~(1U << 20U);
      } else if (set_buf0_valid) {
        next |= (1U << 20U);
      }
      if (clear_buf1_valid) {
        next &= ~(1U << 21U);
      } else if (set_buf1_valid) {
        next |= (1U << 21U);
      }
      if (write_off_changed) {
        next = (next & ~(0x1FU << 27U)) |
               (static_cast<std::uint32_t>(updated.output_buffer_write_offset & 0x1FU) << 27U);
      }
      return next;
    });
  }

  // Word 1: update ONLY decoder-consumed subframe_skip_count [23:21] and output_buffer_valid [28].
  // Re-check live guest Word 8 output_buffer_read_offset before clearing output_buffer_valid so a
  // concurrent guest read advancing the ring is never lost.
  const bool consumed_skip =
      (snapshot.subframe_skip_count != 0U && updated.subframe_skip_count == 0U);
  bool clear_out_valid = snapshot.output_buffer_valid && !updated.output_buffer_valid;
  if (clear_out_valid &&
      updated.error_status != static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer) &&
      updated.output_buffer_block_count > 0U) {
    const auto live_w8 = memory_->Read<std::uint32_t>(guest_ptr_ + (8U * 4U));
    const auto live_read_offset = static_cast<std::uint8_t>(live_w8 & 0x1FU);
    const std::uint8_t cap = updated.output_buffer_block_count;
    if ((live_read_offset % cap) != (updated.output_buffer_write_offset % cap)) {
      clear_out_valid = false;
    }
  }
  if (consumed_skip || clear_out_valid) {
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + (1U * 4U), [&](std::uint32_t cur) noexcept {
      std::uint32_t next = cur;
      if (consumed_skip && (((cur >> 21U) & 0x07U) == snapshot.subframe_skip_count)) {
        next &= ~(0x07U << 21U);
      }
      if (clear_out_valid) {
        next &= ~(1U << 28U);
      }
      return next;
    });
  }

  // Word 6: update ONLY input_buffer_read_offset [25:0] when changed, preserving upper bits.
  if (updated.input_buffer_read_offset != snapshot.input_buffer_read_offset) {
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + (6U * 4U), [&](std::uint32_t cur) noexcept {
      return (cur & ~0x03FFFFFFU) | (updated.input_buffer_read_offset & 0x03FFFFFFU);
    });
  }

  // Word 9: update ONLY current_buffer [0], error_status [9:5], and OR-in error_set [14:10].
  const bool cur_buf_changed = (updated.current_buffer != snapshot.current_buffer);
  const bool err_status_changed = (updated.error_status != snapshot.error_status);
  const auto new_err_bits =
      static_cast<std::uint8_t>((static_cast<std::uint32_t>(updated.error_set) &
                                 ~static_cast<std::uint32_t>(snapshot.error_set)) &
                                0x1FU);
  if (cur_buf_changed || err_status_changed || new_err_bits != 0U) {
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + (9U * 4U), [&](std::uint32_t cur) noexcept {
      std::uint32_t next = cur;
      if (cur_buf_changed) {
        next = (next & ~0x01U) | static_cast<std::uint32_t>(updated.current_buffer & 0x01U);
      }
      if (err_status_changed) {
        next = (next & ~(0x1FU << 5U)) |
               (static_cast<std::uint32_t>(updated.error_status & 0x1FU) << 5U);
      }
      if (new_err_bits != 0U) {
        next |= (static_cast<std::uint32_t>(new_err_bits) << 10U);
      }
      return next;
    });
  }
  // Words 2, 3, 4, 5, 7, 8 (output_buffer_read_offset), and 10..15 are guest-owned and NEVER
  // written by Work().
}

XmaWorkResult XmaContext::Work(bool non_blocking) {
  XmaWorkResult result{};
  if (guest_locked_.load(std::memory_order_acquire)) {
    return result;
  }

  std::unique_lock<std::mutex> lock(mutex_, std::defer_lock);
  if (non_blocking) {
    if (!lock.try_lock()) {
      result.lock_contended = true;
      return result;
    }
  } else {
    lock.lock();
  }

  if (guest_locked_.load(std::memory_order_acquire) || !enabled_.load(std::memory_order_acquire) ||
      !allocated_.load(std::memory_order_acquire) || memory_ == nullptr ||
      !memory_->IsInitialized() || guest_ptr_ == 0U ||
      !IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/true) ||
      (non_blocking ? (scratch_ == nullptr) : !EnsureScratchAllocatedLocked())) {
    return result;
  }

  const XmaContextData snapshot = XmaContextData::LoadFromGuest(*memory_, guest_ptr_);
  XmaContextData data = snapshot;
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
  // Allow enough frames per tick to warm FFmpeg's 8-frame (4,096-sample) internal FIFO and still
  // fill a full 31-subframe guest ring even under aggressive loop subframe trimming.
  constexpr std::uint32_t max_frames_per_tick = 64U;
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

    ExtractedFrame& extracted = scratch_->extracted_scratch;
    const bool got_frame =
        ExtractNextFrameFromGuest(*memory_, &data, &extracted, &loop_start_buffer_);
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

    const auto skip_for_frame = static_cast<std::uint8_t>(
        std::min<std::uint32_t>(subframe_skip_remaining_, xma_subframes_per_frame));
    subframe_skip_remaining_ -= skip_for_frame;

    auto end_for_frame = static_cast<std::uint8_t>(xma_subframes_per_frame);
    if (extracted.crossed_loop_end) {
      end_for_frame = static_cast<std::uint8_t>(std::min<std::uint32_t>(
          static_cast<std::uint32_t>(data.loop_subframe_end) + 1U, xma_subframes_per_frame));
      ++result.loops_taken;
      ++total_loops_taken_;
    }

    const FrameSubframeWindow frame_win{
        .skip_subframes = skip_for_frame,
        .end_subframe = end_for_frame,
    };

    bool recovered_silence = false;
    const bool ok = DecodeExtractedFrameLocked(extracted, data, frame_win, &recovered_silence);
    if (!ok) {
      data.error_status = static_cast<std::uint8_t>(XmaErrorStatus::kDecodeError);
      data.error_set |= data.error_status;
      if (recovered_silence) {
        // Silence recovery keeps the voice alive cleanly (never stuck permanently muted).
        result.recovered_with_silence = true;
        muted_error_.store(false, std::memory_order_release);
      } else {
        muted_error_.store(true, std::memory_order_release);
      }
    } else {
      muted_error_.store(false, std::memory_order_release);
    }

    if (extracted.crossed_loop_end) {
      subframe_skip_remaining_ = data.loop_subframe_start;
    }

    // If this was the last frame of the stream/buffer, flush FFmpeg's FIFO immediately.
    if (!extracted.crossed_loop_end &&
        (extracted.hit_end_of_stream ||
         (!data.input_buffer_0_valid && !data.input_buffer_1_valid && data.loop_count == 0U))) {
      FlushCodecLocked(data);
    }

    const std::uint32_t drained =
        DrainPendingSubframesToGuestLocked(&data, decode_budget - written_total);
    written_total += drained;
    result.subframes_written += drained;
  }

  CommitDecoderStateToGuestLocked(snapshot, data);
  return result;
}

}  // namespace xello::apu
