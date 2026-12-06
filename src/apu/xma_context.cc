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
constexpr std::uint32_t xma_default_max_frames_per_tick = 64U;
// AV_CODEC_ID_WMAPRO packet header is 21 bits: [0..3] seq (4b), [4..5] pad (2b), [6..20] nbpf
// (15b).
constexpr std::uint32_t wmapro_packet_header_bits = 21U;
constexpr std::uint32_t wmapro_packet_payload_bits =
    xma_packet_size_bits - wmapro_packet_header_bits;
constexpr std::size_t wmapro_extradata_bytes = 18U;
constexpr std::uint16_t wmapro_xma_decode_flags = 0x10D6U;

struct ParsedGuestPacketHeader {
  std::uint16_t frame_offset_in_bits = 0U;
  std::uint16_t packet_skip_count = 0U;
  bool is_eos = false;
  std::uint8_t xma1_sequence_number = 0U;
};

[[nodiscard]] constexpr ParsedGuestPacketHeader ParseGuestPacketHeader(std::uint32_t word,
                                                                       bool is_xma1) noexcept {
  if (is_xma1) {
    const Xma1PacketHeader hdr = ParseXma1PacketHeader(word);
    return ParsedGuestPacketHeader{
        .frame_offset_in_bits = hdr.bit_offset,
        .packet_skip_count = hdr.skip_count,
        .is_eos = (hdr.skip_count == xma1_packet_skip_eos),
        .xma1_sequence_number = hdr.sequence_number,
    };
  }
  const XmaPacketHeader hdr = ParseXmaPacketHeader(word);
  return ParsedGuestPacketHeader{
      .frame_offset_in_bits = hdr.frame_offset_in_bits,
      .packet_skip_count = hdr.packet_skip_count,
      .is_eos = (hdr.packet_skip_count == xma_packet_skip_eos),
      .xma1_sequence_number = 0U,
  };
}

[[nodiscard]] constexpr std::uint32_t EncodeCodecFormatKey(std::uint8_t sample_rate_code,
                                                           bool is_stereo, bool is_xma1) noexcept {
  return 0x80000000U | (static_cast<std::uint32_t>(is_xma1 ? 1U : 0U) << 3U) |
         (static_cast<std::uint32_t>(is_stereo ? 1U : 0U) << 2U) |
         static_cast<std::uint32_t>(sample_rate_code & 0x03U);
}

[[nodiscard]] constexpr std::uint32_t EncodeCodecFormatKeyFromWord1(std::uint32_t word1) noexcept {
  const auto rate_code = static_cast<std::uint8_t>((word1 >> 27U) & 0x03U);
  const bool is_stereo = ((word1 >> 29U) & 1U) != 0U;
  const bool is_xma1 = ((word1 >> 30U) & 1U) != 0U;
  return EncodeCodecFormatKey(rate_code, is_stereo, is_xma1);
}

[[nodiscard]] std::uint32_t ResolveXmaDmaGuestAddr(const xello::memory::Memory& memory,
                                                   std::uint32_t raw_ptr) noexcept {
  if (raw_ptr == 0U) {
    return 0U;
  }
  // Authentic retail Xbox 360 XMA contexts store raw 29-bit physical RAM addresses (< 512 MiB)
  // returned by MmGetPhysicalAddress(). Map them into the 64 KiB physical mirror (0xA0000000+)
  // unless an explicit VirtualHeap allocation occupies that virtual address.
  if (raw_ptr < xello::memory::physical_ram_size &&
      !memory.shadow_page_table().LoadAddress(raw_ptr).IsAllocated()) {
    return xello::memory::Memory::PhysicalToVirtualMirror(
        raw_ptr, xello::memory::PhysicalMirror::kMirror64K);
  }
  return raw_ptr;
}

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
  const std::uint32_t resolved_base = ResolveXmaDmaGuestAddr(memory, buf_ptr);
  if (resolved_base == 0U) {
    return false;
  }
  const std::uint64_t addr64 = static_cast<std::uint64_t>(resolved_base) +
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

[[nodiscard]] std::uint32_t ReadGuestWordAtomicAcquire(const xello::memory::Memory& memory,
                                                       std::uint32_t word_guest_addr) noexcept {
  const std::uint8_t* raw_ptr = memory.TranslateVirtual(word_guest_addr);
  if ((reinterpret_cast<std::uintptr_t>(raw_ptr) & 3U) == 0U) {
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast)
    auto* aligned = const_cast<std::uint32_t*>(reinterpret_cast<const std::uint32_t*>(raw_ptr));
    const std::uint32_t be_val =
        std::atomic_ref<std::uint32_t>(*aligned).load(std::memory_order_acquire);
    return std::byteswap(be_val);
  }
  return memory.Read<std::uint32_t>(word_guest_addr);
}

void WriteGuestWordAtomicRelease(xello::memory::Memory& memory, std::uint32_t word_guest_addr,
                                 std::uint32_t host_val) noexcept {
  std::uint8_t* raw_ptr = memory.TranslateVirtual(word_guest_addr);
  if ((reinterpret_cast<std::uintptr_t>(raw_ptr) & 3U) == 0U) {
    std::atomic_ref<std::uint32_t> atomic_word(*reinterpret_cast<std::uint32_t*>(raw_ptr));
    atomic_word.store(std::byteswap(host_val), std::memory_order_release);
    if (xello::memory::Memory::IsPhysicalMirrorAddress(word_guest_addr)) {
      const std::uint32_t phys = xello::memory::Memory::PhysicalMirrorToPhysical(word_guest_addr);
      memory.dirty_tracker().MarkRangeDirty(phys,
                                            static_cast<std::uint32_t>(sizeof(std::uint32_t)));
    }
    return;
  }
  memory.Write<std::uint32_t>(word_guest_addr, host_val);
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

// Packs a single extracted XMA1/XMA2 frame into a 2,048-byte AV_CODEC_ID_WMAPRO packet:
//   [0..3]  packet_sequence_number (rolling 0..15)
//   [4..5]  reserved (0)
//   [6..20] num_bits_prev_frame (0)
//   [21..]  15-bit-length-prefixed XMA frame bits with final `more_frames` bit cleared to 0.
void PackWmaProSingleFramePacket(std::array<std::uint8_t, xma_packet_size_bytes>* dst,
                                 std::uint8_t seq_num, const std::uint8_t* frame_bits,
                                 std::uint32_t frame_bit_len) noexcept {
  dst->fill(0U);
  (*dst)[0U] = static_cast<std::uint8_t>((seq_num & 0x0FU) << 4U);
  const std::uint32_t bit_len = std::min(frame_bit_len, wmapro_packet_payload_bits);
  if (bit_len > 0U && frame_bits != nullptr) {
    CopyBitsMsb(frame_bits, 0U, dst->data(), wmapro_packet_header_bits, bit_len);
    WriteBitMsb(dst->data(), wmapro_packet_header_bits + bit_len - 1U, 0U);
  }
}

// Constructs a minimal valid silent 512-sample XMA/WMAPro frame (31-bit mono or 36-bit stereo,
// transmit_coefs = 0, more_frames = 0) to prime AV_CODEC_ID_WMAPRO's initial `skip_frame = 1`
// overlap-add state without consuming or shifting any guest frame window.
void BuildSilentWmaProPrimerFrame(bool is_stereo, std::array<std::uint8_t, 8>* out_bits,
                                  std::uint32_t* out_bit_len) noexcept {
  out_bits->fill(0U);
  std::uint32_t pos = 0U;
  const auto push_bits = [&](std::uint32_t value, std::uint32_t count) noexcept {
    for (std::uint32_t i = 0U; i < count; ++i) {
      WriteBitMsb(out_bits->data(), pos++, (value >> (count - 1U - i)) & 1U);
    }
  };
  if (!is_stereo) {
    push_bits(31U, 15U);  // 15-bit frame length prefix
    push_bits(1U, 1U);    // fixed_channel_layout = 1
    push_bits(0U, 1U);    // max_subframe_len_bit = 0 -> 1 x 512-sample subframe
    push_bits(0U, 8U);    // drc_gain = 0
    push_bits(0U, 1U);    // has_trim = 0
    push_bits(0U, 1U);    // ext_header = 0
    push_bits(0U, 1U);    // reserved = 0
    push_bits(0U, 1U);    // transmit_coefs[0] = 0
    push_bits(0U, 1U);    // 1-bit pad (len == consumed + 2)
    push_bits(0U, 1U);    // more_frames = 0
  } else {
    push_bits(36U, 15U);  // 15-bit frame length prefix
    push_bits(1U, 1U);    // fixed_channel_layout = 1
    push_bits(0U, 1U);    // max_subframe_len_bit = 0 -> 1 x 512-sample subframe
    push_bits(0U, 1U);    // postproc = 0
    push_bits(0U, 8U);    // drc_gain = 0
    push_bits(0U, 1U);    // has_trim = 0
    push_bits(0U, 1U);    // ext_header = 0
    push_bits(0U, 1U);    // reserved = 0
    push_bits(0U, 1U);    // channel_transform reserved = 0
    push_bits(1U, 1U);    // transform_type bit 0 = 1
    push_bits(0U, 1U);    // transform_type bit 1 = 0 (identity)
    push_bits(0U, 1U);    // transmit_coefs[0] = 0
    push_bits(0U, 1U);    // transmit_coefs[1] = 0
    push_bits(0U, 1U);    // 1-bit pad (len == consumed + 2)
    push_bits(0U, 1U);    // more_frames = 0
  }
  *out_bit_len = pos;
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
      const ParsedGuestPacketHeader hdr =
          ParseGuestPacketHeader(ReadValidatedGuestBe32(memory, pkt_addr), data.is_xma1);
      ++cursor->packets_crossed;

      if (hdr.is_eos) {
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
                     (static_cast<std::uint32_t>(loop_subframe_start & 0x07U) << 17U) |
                     (static_cast<std::uint32_t>(subframe_decode_count & 0x0FU) << 20U) |
                     (static_cast<std::uint32_t>(subframe_skip_count & 0x07U) << 24U) |
                     (static_cast<std::uint32_t>(sample_rate & 0x03U) << 27U) |
                     (static_cast<std::uint32_t>(is_stereo ? 1U : 0U) << 29U) |
                     (static_cast<std::uint32_t>(is_xma1 ? 1U : 0U) << 30U) |
                     (static_cast<std::uint32_t>(output_buffer_valid ? 1U : 0U) << 31U);

  (*out_words)[2U] = input_buffer_read_offset & 0x03FFFFFFU;
  (*out_words)[3U] = loop_start & 0x03FFFFFFU;
  (*out_words)[4U] =
      (loop_end & 0x03FFFFFFU) | (static_cast<std::uint32_t>(current_buffer & 0x01U) << 31U);
  (*out_words)[5U] = input_buffer_0_ptr;
  (*out_words)[6U] = input_buffer_1_ptr;
  (*out_words)[7U] = output_buffer_ptr;
  (*out_words)[8U] = work_buffer_ptr;
  (*out_words)[9U] = static_cast<std::uint32_t>(output_buffer_read_offset & 0x1FU) |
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
  d.loop_subframe_start = static_cast<std::uint8_t>((w1 >> 17U) & 0x07U);
  d.subframe_decode_count = static_cast<std::uint8_t>((w1 >> 20U) & 0x0FU);
  d.subframe_skip_count = static_cast<std::uint8_t>((w1 >> 24U) & 0x07U);
  d.sample_rate = static_cast<std::uint8_t>((w1 >> 27U) & 0x03U);
  d.is_stereo = ((w1 >> 29U) & 1U) != 0U;
  d.is_xma1 = ((w1 >> 30U) & 1U) != 0U;
  d.output_buffer_valid = ((w1 >> 31U) & 1U) != 0U;

  d.input_buffer_read_offset = words[2U] & 0x03FFFFFFU;
  d.loop_start = words[3U] & 0x03FFFFFFU;
  d.loop_end = words[4U] & 0x03FFFFFFU;
  d.current_buffer = static_cast<std::uint8_t>((words[4U] >> 31U) & 0x01U);
  d.input_buffer_0_ptr = words[5U];
  d.input_buffer_1_ptr = words[6U];
  d.output_buffer_ptr = words[7U];
  d.work_buffer_ptr = words[8U];

  const std::uint32_t w9 = words[9U];
  d.output_buffer_read_offset = static_cast<std::uint8_t>(w9 & 0x1FU);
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
    words[i] = ReadGuestWordAtomicAcquire(memory, guest_ptr + (i * 4U));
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
    WriteGuestWordAtomicRelease(memory, guest_ptr + (i * 4U), words[i]);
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

    // If positioned at packet header (bits 0..31), parse XMA1/XMA2 packet header and seek to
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
      const ParsedGuestPacketHeader hdr =
          ParseGuestPacketHeader(ReadValidatedGuestBe32(memory, pkt_addr), data->is_xma1);
      if (hdr.frame_offset_in_bits >= xma_packet_payload_bits) {
        // No new frame starts in this packet; advance by 1 + packet_skip_count packets.
        ++out_frame->packets_crossed;
        if (hdr.is_eos) {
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

    // Guard against 1..14 trailing padding/truncated-sentinel bits at the end of a packet merging
    // with the next packet's fresh frame header: when the immediately following valid packet has
    // frame_offset_in_bits == 0, zero bits continue across the boundary by XMA1/XMA2 spec.
    if ((xma_packet_size_bits - bit_in_pkt) < xma_frame_length_prefix_bits) {
      std::uint32_t cur_pkt_addr = 0U;
      if (ValidatePacketGuestAddr(memory, buf_ptr, pkt_idx, &cur_pkt_addr)) {
        const ParsedGuestPacketHeader cur_hdr =
            ParseGuestPacketHeader(ReadValidatedGuestBe32(memory, cur_pkt_addr), data->is_xma1);
        std::uint32_t next_pkt_addr = 0U;
        bool next_pkt_available = false;
        if (!cur_hdr.is_eos && (pkt_idx + 1U + cur_hdr.packet_skip_count) < pkt_count) {
          next_pkt_available = ValidatePacketGuestAddr(
              memory, buf_ptr, pkt_idx + 1U + cur_hdr.packet_skip_count, &next_pkt_addr);
        } else {
          const auto other = static_cast<std::uint8_t>(buf_idx ^ 1U);
          if (ActiveBufferValid(*data, other) && ActiveBufferPacketCount(*data, other) > 0U) {
            next_pkt_available =
                ValidatePacketGuestAddr(memory, ActiveBufferPtr(*data, other), 0U, &next_pkt_addr);
          }
        }
        if (next_pkt_available) {
          const ParsedGuestPacketHeader next_hdr =
              ParseGuestPacketHeader(ReadValidatedGuestBe32(memory, next_pkt_addr), data->is_xma1);
          if (next_hdr.frame_offset_in_bits == 0U) {
            ++out_frame->packets_crossed;
            if (cur_hdr.is_eos) {
              if (SwitchToOtherValidBuffer(data, buf_idx, loop_active, loop_buf_ptr)) {
                continue;
              }
              loop_buf_ptr->reset();
              SetActiveBufferValid(data, buf_idx, false);
              data->input_buffer_read_offset = 0U;
              out_frame->hit_end_of_stream = true;
              return false;
            }
            const std::uint32_t next_pkt = pkt_idx + 1U + cur_hdr.packet_skip_count;
            if (next_pkt >= pkt_count) {
              if (SwitchToOtherValidBuffer(data, buf_idx, loop_active, loop_buf_ptr)) {
                continue;
              }
              return false;
            }
            data->input_buffer_read_offset = next_pkt * xma_packet_size_bits;
            continue;
          }
        }
      }
    }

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
      const ParsedGuestPacketHeader hdr =
          ParseGuestPacketHeader(ReadValidatedGuestBe32(memory, pkt_addr), data->is_xma1);
      ++out_frame->packets_crossed;

      if (hdr.is_eos) {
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
            const ParsedGuestPacketHeader other_hdr = ParseGuestPacketHeader(
                ReadValidatedGuestBe32(memory, other_pkt0_addr), data->is_xma1);
            const std::uint32_t other_tail_end =
                xma_packet_header_bits + other_hdr.frame_offset_in_bits;
            const bool inside_other_tail = (effective_loop_end >= xma_packet_header_bits) &&
                                           (effective_loop_end < other_tail_end);
            const bool matches_other_tail_end_strictly_interior =
                (effective_loop_end == other_tail_end) && (start_bit_offset < effective_loop_end) &&
                (effective_loop_end < end_in_cursor_buf);
            if (other_hdr.frame_offset_in_bits > 0U &&
                other_hdr.frame_offset_in_bits < xma_packet_payload_bits &&
                (inside_other_tail || matches_other_tail_end_strictly_interior)) {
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
        bool end_matches_straddled_tail_loop = false;
        if (end_in_cursor_buf > xma_packet_header_bits &&
            loop_end_in_next_buf == end_in_cursor_buf) {
          if (read_cursor.hit_eos) {
            end_matches_straddled_tail_loop = true;
          } else {
            BitCursor next_peek = read_cursor;
            std::array<std::uint8_t, 2> next_len_bytes{};
            if (!ReadBitsAcrossPackets(memory, *data, &next_peek, xma_frame_length_prefix_bits,
                                       next_len_bytes.data(), 0U)) {
              end_matches_straddled_tail_loop = true;
            } else {
              const std::uint32_t next_len_bits =
                  ((static_cast<std::uint32_t>(next_len_bytes[0U]) << 7U) |
                   (static_cast<std::uint32_t>(next_len_bytes[1U]) >> 1U)) &
                  0x7FFFU;
              if (next_len_bits == xma_end_of_stream_sentinel ||
                  next_len_bits < min_valid_xma_frame_bits ||
                  next_len_bits > max_valid_xma_frame_bits) {
                end_matches_straddled_tail_loop = true;
              }
            }
          }
        }
        const bool crossed_in_next_buf =
            (end_in_cursor_buf > xma_packet_header_bits) &&
            (loop_end_in_next_buf >= xma_packet_header_bits) &&
            ((loop_end_in_next_buf < end_in_cursor_buf) || end_matches_straddled_tail_loop);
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
  memory_atomic_.store(nullptr, std::memory_order_release);
  guest_ptr_atomic_.store(0U, std::memory_order_release);
  scratch_ready_.store(false, std::memory_order_release);
  DestroyAllAvHandlesLocked();
  scratch_.reset();
}

void XmaContext::Initialize(std::uint32_t context_id, xello::memory::Memory* memory,
                            std::uint32_t guest_ptr) noexcept {
  EnsureAvLogQuiet();

  std::scoped_lock lock(mutex_);
  id_ = context_id;
  memory_ = memory;
  memory_atomic_.store(memory, std::memory_order_release);
  guest_ptr_ = guest_ptr;
  guest_ptr_atomic_.store(guest_ptr, std::memory_order_release);
  allocated_.store(guest_ptr != 0U, std::memory_order_release);
  enabled_.store(false, std::memory_order_release);
  muted_error_.store(false, std::memory_order_release);
  guest_locked_.store(false, std::memory_order_release);
  subframe_skip_remaining_ = 0U;
  frames_sent_since_flush_ = 0U;
  wmapro_seq_num_ = 0U;
  last_output_buffer_ptr_ = 0U;
  last_input_buffer_0_ptr_ = 0U;
  last_input_buffer_1_ptr_ = 0U;
  last_committed_read_offset_ = 0U;
  last_committed_current_buffer_ = 0U;
  has_committed_stream_state_ = false;
  loop_start_buffer_.reset();
  total_packets_decoded_.store(0U, std::memory_order_relaxed);
  total_frames_decoded_.store(0U, std::memory_order_relaxed);
  total_subframes_written_.store(0U, std::memory_order_relaxed);
  total_loops_taken_.store(0U, std::memory_order_relaxed);

  if (memory_ == nullptr) {
    DestroyAllAvHandlesLocked();
    scratch_ready_.store(false, std::memory_order_release);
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
  if (guest_ptr_ != guest_ptr) {
    last_output_buffer_ptr_ = 0U;
    last_input_buffer_0_ptr_ = 0U;
    last_input_buffer_1_ptr_ = 0U;
    last_committed_read_offset_ = 0U;
    last_committed_current_buffer_ = 0U;
    has_committed_stream_state_ = false;
  }
  guest_ptr_ = guest_ptr;
  guest_ptr_atomic_.store(guest_ptr, std::memory_order_release);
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
  // Lock-free fast path: when scratch & codec are already initialized with the exact same
  // (sample_rate, is_stereo, is_xma1) format as live guest Word 1, skip per-context mutex_.
  const std::uint32_t gptr = guest_ptr_atomic_.load(std::memory_order_acquire);
  const std::uint32_t cur_key = codec_format_key_.load(std::memory_order_acquire);
  xello::memory::Memory* mem = memory_atomic_.load(std::memory_order_acquire);
  if (mem != nullptr && gptr != 0U && cur_key != 0U &&
      scratch_ready_.load(std::memory_order_acquire) && mem->IsInitialized() &&
      IsGuestRangeValid(*mem, gptr + 4U, static_cast<std::uint32_t>(sizeof(std::uint32_t)),
                        /*require_write=*/false)) {
    const auto live_w1 = mem->Read<std::uint32_t>(gptr + 4U);
    if (EncodeCodecFormatKeyFromWord1(live_w1) == cur_key) {
      return;
    }
  }

  std::scoped_lock lock(mutex_);
  if (memory_ == nullptr || !memory_->IsInitialized() || guest_ptr_ == 0U ||
      !IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/false)) {
    return;
  }
  const XmaContextData data = XmaContextData::LoadFromGuest(*memory_, guest_ptr_);
  (void)EnsureScratchAllocatedLocked();
  (void)EnsureCodecInitializedLocked(data);
}

void XmaContext::PrepareAndEnable() noexcept {
  std::scoped_lock lock(mutex_);
  if (memory_ != nullptr && memory_->IsInitialized() && guest_ptr_ != 0U &&
      IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/false)) {
    const auto live_w1 = memory_->Read<std::uint32_t>(guest_ptr_ + 4U);
    const std::uint32_t desired_key = EncodeCodecFormatKeyFromWord1(live_w1);
    if (!scratch_ready_.load(std::memory_order_relaxed) ||
        codec_format_key_.load(std::memory_order_relaxed) != desired_key) {
      const XmaContextData data = XmaContextData::LoadFromGuest(*memory_, guest_ptr_);
      (void)EnsureScratchAllocatedLocked();
      (void)EnsureCodecInitializedLocked(data);
    }
  }
  enabled_.store(true, std::memory_order_release);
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
  wmapro_seq_num_ = 0U;
  last_output_buffer_ptr_ = 0U;
  last_input_buffer_0_ptr_ = 0U;
  last_input_buffer_1_ptr_ = 0U;
  last_committed_read_offset_ = 0U;
  last_committed_current_buffer_ = 0U;
  has_committed_stream_state_ = false;
  loop_start_buffer_.reset();
  if (av_ctx_ != nullptr) {
    // Flush and re-prime AV_CODEC_ID_WMAPRO cleanly (0 heap allocs; falls back to full reopen on
    // failure) so stale trim_start/trim_end, prev_block_len, saved bits, and overlap-add state
    // can never leak across voice reuse while keeping the codec warm.
    (void)FlushAndReprimeCodecLocked();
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
  wmapro_seq_num_ = 0U;
  last_output_buffer_ptr_ = 0U;
  last_input_buffer_0_ptr_ = 0U;
  last_input_buffer_1_ptr_ = 0U;
  last_committed_read_offset_ = 0U;
  last_committed_current_buffer_ = 0U;
  has_committed_stream_state_ = false;
  loop_start_buffer_.reset();
  if (av_ctx_ != nullptr) {
    (void)FlushAndReprimeCodecLocked();
  }
  if (av_packet_ != nullptr) {
    av_packet_unref(av_packet_);
  }
  if (av_frame_ != nullptr) {
    av_frame_unref(av_frame_);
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
  return guest_ptr_atomic_.load(std::memory_order_acquire);
}

bool XmaContext::is_enabled() const noexcept {
  // Retains mutex_ acquisition so kernel XMABlockWhileInUse synchronizes with in-flight Work().
  std::scoped_lock lock(mutex_);
  return enabled_.load(std::memory_order_acquire);
}

std::uint64_t XmaContext::total_packets_decoded() const noexcept {
  return total_packets_decoded_.load(std::memory_order_relaxed);
}

std::uint64_t XmaContext::total_frames_decoded() const noexcept {
  return total_frames_decoded_.load(std::memory_order_relaxed);
}

std::uint64_t XmaContext::total_subframes_written() const noexcept {
  return total_subframes_written_.load(std::memory_order_relaxed);
}

std::uint64_t XmaContext::total_loops_taken() const noexcept {
  return total_loops_taken_.load(std::memory_order_relaxed);
}

std::size_t XmaContext::pending_subframe_count() const noexcept {
  std::scoped_lock lock(mutex_);
  return (scratch_ != nullptr) ? scratch_->pending_count : 0U;
}

std::size_t XmaContext::pending_frame_window_count() const noexcept {
  std::scoped_lock lock(mutex_);
  return (scratch_ != nullptr) ? scratch_->window_count : 0U;
}

bool XmaContext::EnsureScratchAllocatedLocked() noexcept {
  if (scratch_ != nullptr) {
    scratch_ready_.store(true, std::memory_order_release);
    return true;
  }
  scratch_.reset(new (std::nothrow) ScratchStorage{});
  const bool ok = (scratch_ != nullptr);
  scratch_ready_.store(ok, std::memory_order_release);
  return ok;
}

void XmaContext::DestroyCodecContextLocked() noexcept {
  codec_ready_.store(false, std::memory_order_release);
  codec_format_key_.store(0U, std::memory_order_release);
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
  codec_sample_rate_code_ = 3U;
  codec_is_stereo_ = false;
  codec_is_xma1_ = false;
  frames_sent_since_flush_ = 0U;
  wmapro_seq_num_ = 0U;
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

bool XmaContext::PrimeWmaProOverlapLocked(bool is_stereo) noexcept {
  if (av_ctx_ == nullptr || av_packet_ == nullptr || av_frame_ == nullptr) {
    return false;
  }
  std::array<std::uint8_t, 8> primer_bits{};
  std::uint32_t primer_bit_len = 0U;
  BuildSilentWmaProPrimerFrame(is_stereo, &primer_bits, &primer_bit_len);

  std::array<std::uint8_t, xma_packet_size_bytes> primer_pkt{};
  PackWmaProSingleFramePacket(&primer_pkt, 0U, primer_bits.data(), primer_bit_len);

  av_packet_unref(av_packet_);
  av_packet_->data = primer_pkt.data();
  av_packet_->size = static_cast<int>(primer_pkt.size());

  const int send_ret = avcodec_send_packet(av_ctx_, av_packet_);
  av_packet_unref(av_packet_);
  if (send_ret < 0) {
    return false;
  }

  for (;;) {
    av_frame_unref(av_frame_);
    const int recv_ret = avcodec_receive_frame(av_ctx_, av_frame_);
    if (recv_ret == 0) {
      continue;
    }
    if (recv_ret == AVERROR(EAGAIN) || recv_ret == AVERROR_EOF) {
      break;
    }
    return false;
  }

  wmapro_seq_num_ = 1U;
  frames_sent_since_flush_ = 0U;
  return true;
}

bool XmaContext::ReopenAndPrimeCodecLocked(std::uint8_t sample_rate_code, bool is_stereo,
                                           bool is_xma1) noexcept {
  EnsureAvLogQuiet();
  DestroyCodecContextLocked();

  // Decode extracted single-stream 512-sample XMA1/XMA2 frames directly via AV_CODEC_ID_WMAPRO
  // with synthesized 18-byte WMAPro extradata (decode_flags = 0x10d6, block_align = 2048).
  // This bypasses FFmpeg's XMA1/XMA2 4,096-sample AVAudioFifo holdback and 64-sample skip_samples
  // strip, emitting every 512-sample frame immediately 1:1 after 1-frame silent overlap priming.
  const AVCodec* codec = avcodec_find_decoder(AV_CODEC_ID_WMAPRO);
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

  const std::uint32_t rate = XmaSampleRateHzFromCode(sample_rate_code);
  const int channels = is_stereo ? 2 : 1;
  av_channel_layout_default(&av_ctx_->ch_layout, channels);
  av_ctx_->sample_rate = static_cast<int>(rate);
  av_ctx_->pkt_timebase = AVRational{.num = 1, .den = static_cast<int>(rate)};
  av_ctx_->block_align = static_cast<int>(xma_packet_size_bytes);
  av_ctx_->bits_per_coded_sample = 16;

  // Synthesize exact 18-byte WMAPro extradata verified against wmaprodec.c:decode_init:
  //   [0..1]   LE uint16 bits_per_sample = 16
  //   [2..5]   LE uint32 channel_mask    = 0x01 (mono) or 0x03 (stereo)
  //   [14..15] LE uint16 decode_flags    = 0x10d6 (512 samples/frame, 15-bit len_prefix, DRC, 4 sf)
  auto* extra = static_cast<std::uint8_t*>(
      av_mallocz(wmapro_extradata_bytes + static_cast<std::size_t>(AV_INPUT_BUFFER_PADDING_SIZE)));
  if (extra == nullptr) {
    DestroyCodecContextLocked();
    return false;
  }
  extra[0U] = 16U;
  extra[1U] = 0U;
  const std::uint32_t ch_mask = is_stereo ? 0x03U : 0x01U;
  extra[2U] = static_cast<std::uint8_t>(ch_mask & 0xFFU);
  extra[3U] = static_cast<std::uint8_t>((ch_mask >> 8U) & 0xFFU);
  extra[4U] = static_cast<std::uint8_t>((ch_mask >> 16U) & 0xFFU);
  extra[5U] = static_cast<std::uint8_t>((ch_mask >> 24U) & 0xFFU);
  extra[14U] =
      static_cast<std::uint8_t>(static_cast<std::uint32_t>(wmapro_xma_decode_flags) & 0xFFU);
  extra[15U] = static_cast<std::uint8_t>(
      (static_cast<std::uint32_t>(wmapro_xma_decode_flags) >> 8U) & 0xFFU);
  av_ctx_->extradata = extra;
  av_ctx_->extradata_size = static_cast<int>(wmapro_extradata_bytes);
  av_ctx_->flags2 = static_cast<int>(static_cast<unsigned int>(av_ctx_->flags2) |
                                     static_cast<unsigned int>(AV_CODEC_FLAG2_SKIP_MANUAL));

  if (avcodec_open2(av_ctx_, codec, nullptr) < 0) {
    DestroyCodecContextLocked();
    return false;
  }

  if (!PrimeWmaProOverlapLocked(is_stereo)) {
    DestroyCodecContextLocked();
    return false;
  }

  codec_sample_rate_ = rate;
  codec_sample_rate_code_ = sample_rate_code & 0x03U;
  codec_is_stereo_ = is_stereo;
  codec_is_xma1_ = is_xma1;
  codec_format_key_.store(EncodeCodecFormatKey(sample_rate_code, is_stereo, is_xma1),
                          std::memory_order_release);
  codec_ready_.store(true, std::memory_order_release);
  return true;
}

bool XmaContext::FlushAndReprimeCodecLocked() noexcept {
  if (av_ctx_ == nullptr || av_frame_ == nullptr || av_packet_ == nullptr) {
    return false;
  }
  avcodec_flush_buffers(av_ctx_);
  frames_sent_since_flush_ = 0U;
  if (PrimeWmaProOverlapLocked(codec_is_stereo_)) {
    return true;
  }
  return ReopenAndPrimeCodecLocked(codec_sample_rate_code_, codec_is_stereo_, codec_is_xma1_);
}

bool XmaContext::EnsureCodecInitializedLocked(const XmaContextData& data) noexcept {
  EnsureAvLogQuiet();

  const std::uint32_t rate = data.SampleRateHz();
  if (av_ctx_ != nullptr && av_frame_ != nullptr && av_packet_ != nullptr &&
      codec_sample_rate_ == rate && codec_is_stereo_ == data.is_stereo) {
    if (codec_is_xma1_ == data.is_xma1) {
      return true;
    }
    // AV_CODEC_ID_WMAPRO decodes extracted XMA1 and XMA2 frames identically (packet framing is
    // stripped before libavcodec), so flipping XMA1 <-> XMA2 at the same rate/channels only
    // needs an in-place flush + silent overlap prime with zero AVCodecContext reallocation.
    if (!FlushAndReprimeCodecLocked()) {
      return false;
    }
    codec_is_xma1_ = data.is_xma1;
    codec_format_key_.store(EncodeCodecFormatKey(data.sample_rate, data.is_stereo, data.is_xma1),
                            std::memory_order_release);
  } else if (!ReopenAndPrimeCodecLocked(data.sample_rate, data.is_stereo, data.is_xma1)) {
    return false;
  }

  subframe_skip_remaining_ = 0U;
  loop_start_buffer_.reset();
  last_output_buffer_ptr_ = data.output_buffer_ptr;
  last_input_buffer_0_ptr_ = data.input_buffer_0_ptr;
  last_input_buffer_1_ptr_ = data.input_buffer_1_ptr;
  last_committed_read_offset_ = 0U;
  last_committed_current_buffer_ = 0U;
  has_committed_stream_state_ = false;
  if (scratch_ != nullptr) {
    // Full buffer + frame-window reset prevents stale PCM or trim windows from leaking across
    // XMA1 <-> XMA2 or mono <-> stereo cutscene context slot reuse.
    scratch_->ResetBuffers();
  }
  return true;
}

void XmaContext::AppendDecodedAvFrameLocked(const AVFrame* av_frame, bool is_stereo,
                                            FrameSubframeWindow window) noexcept {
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
  scratch_->partial_pcm_count = 0U;
  scratch_->subframe_in_frame = 0U;
  scratch_->active_window = window;

  const auto emit_subframe = [&](std::uint8_t sf_idx) noexcept {
    if (sf_idx >= window.skip_subframes && sf_idx < window.end_subframe) {
      if (!is_stereo) {
        DecodedSubframe blk{};
        blk.is_stereo = false;
        blk.ends_subframe = true;
        std::memcpy(blk.samples.data(), scratch_->partial_pcm_accum.data(),
                    xma_samples_per_subframe * sizeof(std::int16_t));
        scratch_->PushPendingSubframe(blk);
      } else {
        // Hardware XMA output blocks are always 256 bytes (64 interleaved stereo pairs = 128
        // int16 samples), so one 128-sample stereo subframe spans two consecutive 256-byte
        // blocks.
        DecodedSubframe blk0{};
        blk0.is_stereo = true;
        blk0.ends_subframe = false;
        std::memcpy(blk0.samples.data(), scratch_->partial_pcm_accum.data(),
                    xma_samples_per_subframe * sizeof(std::int16_t));
        scratch_->PushPendingSubframe(blk0);

        DecodedSubframe blk1{};
        blk1.is_stereo = true;
        blk1.ends_subframe = true;
        std::memcpy(blk1.samples.data(),
                    scratch_->partial_pcm_accum.data() + xma_samples_per_subframe,
                    xma_samples_per_subframe * sizeof(std::int16_t));
        scratch_->PushPendingSubframe(blk1);
      }
    }
  };

  for (std::uint32_t i = 0U; i < nb_samples; ++i) {
    scratch_->partial_pcm_accum[scratch_->partial_pcm_count++] = FloatToPcm16(ch0[i]);
    if (is_stereo) {
      scratch_->partial_pcm_accum[scratch_->partial_pcm_count++] = FloatToPcm16(ch1[i]);
    }
    if (scratch_->partial_pcm_count >= samples_per_sf) {
      const std::uint8_t sf_idx = scratch_->subframe_in_frame;
      emit_subframe(sf_idx);
      scratch_->subframe_in_frame =
          static_cast<std::uint8_t>((sf_idx + 1U) % xma_subframes_per_frame);
      scratch_->partial_pcm_count = 0U;
    }
  }

  // If bitstream-level has_trim shortened this frame to a non-multiple of 128 samples, zero-pad
  // and emit the trailing partial subframe within this exact frame so subsequent frames never
  // inherit a skewed subframe offset.
  if (scratch_->partial_pcm_count > 0U) {
    const std::size_t copy_count = std::min(scratch_->partial_pcm_count, samples_per_sf);
    if (copy_count < samples_per_sf) {
      std::memset(scratch_->partial_pcm_accum.data() + copy_count, 0,
                  (samples_per_sf - copy_count) * sizeof(std::int16_t));
    }
    emit_subframe(scratch_->subframe_in_frame);
    scratch_->partial_pcm_count = 0U;
    scratch_->subframe_in_frame = 0U;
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

  // Build a 2,048-byte single-frame AV_CODEC_ID_WMAPRO packet with rolling 4-bit sequence number.
  const std::uint8_t seq_num = wmapro_seq_num_;
  wmapro_seq_num_ = static_cast<std::uint8_t>((wmapro_seq_num_ + 1U) & 0x0FU);
  PackWmaProSingleFramePacket(&scratch_->av_packet_scratch, seq_num, frame.bits.data(),
                              frame.bit_length);

  av_packet_unref(av_packet_);
  av_packet_->data = scratch_->av_packet_scratch.data();
  av_packet_->size = static_cast<int>(xma_packet_size_bytes);

  const auto push_recovery_silence = [&]() noexcept {
    // Recreate and re-prime AV_CODEC_ID_WMAPRO cleanly so malformed frames can never leave dirty
    // trim_start/trim_end or packet_loss state behind.
    (void)ReopenAndPrimeCodecLocked(data.sample_rate, data.is_stereo, data.is_xma1);
    scratch_->ResetFrameWindows();
    const std::uint32_t sf_count =
        (window.end_subframe > window.skip_subframes)
            ? static_cast<std::uint32_t>(window.end_subframe - window.skip_subframes)
            : 0U;
    for (std::uint32_t i = 0U; i < sf_count; ++i) {
      if (!data.is_stereo) {
        DecodedSubframe silent_blk{};
        silent_blk.is_stereo = false;
        silent_blk.ends_subframe = true;
        scratch_->PushPendingSubframe(silent_blk);
      } else {
        DecodedSubframe silent_blk0{};
        silent_blk0.is_stereo = true;
        silent_blk0.ends_subframe = false;
        scratch_->PushPendingSubframe(silent_blk0);
        DecodedSubframe silent_blk1{};
        silent_blk1.is_stereo = true;
        silent_blk1.ends_subframe = true;
        scratch_->PushPendingSubframe(silent_blk1);
      }
    }
    if (out_recovered_silence != nullptr) {
      *out_recovered_silence = true;
    }
  };

  const int send_ret = avcodec_send_packet(av_ctx_, av_packet_);
  av_packet_unref(av_packet_);
  if (send_ret < 0) {
    // Clean silence recovery: reopen/re-prime libavcodec so malformed packets never mute context.
    push_recovery_silence();
    return false;
  }

  ++frames_sent_since_flush_;
  for (;;) {
    av_frame_unref(av_frame_);
    const int recv_ret = avcodec_receive_frame(av_ctx_, av_frame_);
    if (recv_ret == 0) {
      AppendDecodedAvFrameLocked(av_frame_, data.is_stereo, window);
      continue;
    }
    if (recv_ret == AVERROR(EAGAIN) || recv_ret == AVERROR_EOF) {
      break;
    }
    // Decode error during frame receive -> reopen/re-prime and recover cleanly with silence.
    push_recovery_silence();
    return false;
  }

  return true;
}

void XmaContext::FlushCodecLocked(const XmaContextData& data) noexcept {
  if (av_ctx_ == nullptr || frames_sent_since_flush_ == 0U || scratch_ == nullptr) {
    return;
  }

  // With AV_CODEC_ID_WMAPRO + 1-frame silent overlap priming, every guest frame is emitted 1:1
  // synchronously inside DecodeExtractedFrameLocked (0-sample holdback, no AVAudioFifo to drain).
  // Flush and re-prime cleanly at EOS/seek so trim_start/trim_end, prev_block_len, and overlap
  // state are spotless with zero heap reallocation (falling back to reopen if priming fails).
  if (codec_sample_rate_ == data.SampleRateHz() && codec_is_stereo_ == data.is_stereo) {
    (void)FlushAndReprimeCodecLocked();
  } else {
    (void)ReopenAndPrimeCodecLocked(data.sample_rate, data.is_stereo, data.is_xma1);
  }
  scratch_->ResetFrameWindows();
}

std::uint32_t XmaContext::DrainPendingSubframesToGuestLocked(
    XmaContextData* data, std::uint32_t max_blocks_to_write,
    std::uint32_t* out_blocks_written) noexcept {
  if (out_blocks_written != nullptr) {
    *out_blocks_written = 0U;
  }
  if (memory_ == nullptr || data == nullptr || scratch_ == nullptr || !data->output_buffer_valid ||
      data->output_buffer_ptr == 0U || data->output_buffer_block_count == 0U ||
      scratch_->PendingEmpty()) {
    return 0U;
  }

  const std::uint32_t out_base_va = ResolveXmaDmaGuestAddr(*memory_, data->output_buffer_ptr);
  if (out_base_va == 0U) {
    data->error_status = static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer);
    data->error_set |= data->error_status;
    data->output_buffer_valid = false;
    return 0U;
  }

  const std::uint8_t cap = data->output_buffer_block_count;
  std::uint32_t blocks_written = 0U;
  std::uint32_t subframes_completed = 0U;
  std::array<std::uint8_t, xma_output_block_bytes> be_block{};

  while (!scratch_->PendingEmpty() && data->output_buffer_valid &&
         blocks_written < max_blocks_to_write) {
    const DecodedSubframe& blk = scratch_->FrontPendingSubframe();
    if (blk.is_stereo != data->is_stereo) {
      // Defense-in-depth: discard any stale block whose channel layout mismatches the active
      // context format (e.g. direct guest reconfiguration without Reset/Clear).
      scratch_->PopPendingSubframe();
      continue;
    }

    const auto w = static_cast<std::uint8_t>(data->output_buffer_write_offset % cap);
    const auto r = static_cast<std::uint8_t>(data->output_buffer_read_offset % cap);

    const std::uint64_t dst_guest64 =
        static_cast<std::uint64_t>(out_base_va) +
        (static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(xma_output_block_bytes));
    if ((dst_guest64 + xma_output_block_bytes) > xello::memory::virtual_address_space_size ||
        !IsGuestRangeValid(*memory_, static_cast<std::uint32_t>(dst_guest64),
                           xma_output_block_bytes, /*require_write=*/true)) {
      data->error_status = static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer);
      data->error_set |= data->error_status;
      data->output_buffer_valid = false;
      break;
    }

    for (std::uint32_t i = 0U; i < xma_samples_per_subframe; ++i) {
      xello::base::StoreBigEndian<std::int16_t>(
          be_block.data() + (static_cast<std::size_t>(i) * sizeof(std::int16_t)), blk.samples[i]);
    }
    memory_->CopyToGuest(static_cast<std::uint32_t>(dst_guest64), be_block.data(),
                         xma_output_block_bytes);

    const bool completes_subframe = blk.ends_subframe;
    scratch_->PopPendingSubframe();
    const auto next_w = static_cast<std::uint8_t>((w + 1U) % cap);
    data->output_buffer_write_offset = next_w;
    ++blocks_written;
    if (completes_subframe) {
      ++subframes_completed;
      total_subframes_written_.fetch_add(1U, std::memory_order_relaxed);
    }

    if (next_w == r) {
      data->output_buffer_valid = false;
    }
  }

  if (out_blocks_written != nullptr) {
    *out_blocks_written = blocks_written;
  }
  return subframes_completed;
}

void XmaContext::CommitDecoderStateToGuestLocked(const XmaContextData& snapshot,
                                                 const XmaContextData& updated) noexcept {
  if (memory_ == nullptr || !memory_->IsInitialized() || guest_ptr_ == 0U ||
      !IsGuestRangeValid(*memory_, guest_ptr_, xma_context_guest_bytes, /*require_write=*/true)) {
    return;
  }

  // Word 0 (+0x00): update ONLY decoder-owned fields (loop_count [19:12], valid bit
  // clears/loop-rearms [20..21], output_buffer_write_offset [31:27]). Never overwrite concurrent
  // guest 0->1 valid transitions or guest-owned packet/block counts.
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

  // Word 1 (+0x04): update ONLY decoder-consumed subframe_skip_count [26:24] and
  // output_buffer_valid [31]. Re-read live guest Word 9 (+0x24) output_buffer_read_offset [4:0]
  // BOTH inside the Word 1 CAS loop and after clearing bit 31 (Dekker store-load ordering) so a
  // concurrent guest read advancing Word 9 can never lose its wakeup and stall the voice.
  const bool consumed_skip =
      (snapshot.subframe_skip_count != 0U && updated.subframe_skip_count == 0U);
  const bool want_clear_out_valid = snapshot.output_buffer_valid && !updated.output_buffer_valid;
  const bool check_live_ring_space =
      want_clear_out_valid &&
      updated.error_status != static_cast<std::uint8_t>(XmaErrorStatus::kInvalidBuffer) &&
      updated.output_buffer_block_count > 0U;
  const auto has_live_ring_space = [&]() noexcept -> bool {
    if (!check_live_ring_space) {
      return false;
    }
    const std::uint32_t live_w9 = ReadGuestWordAtomicAcquire(*memory_, guest_ptr_ + (9U * 4U));
    const auto live_read_offset = static_cast<std::uint8_t>(live_w9 & 0x1FU);
    const std::uint8_t cap = updated.output_buffer_block_count;
    return (live_read_offset % cap) != (updated.output_buffer_write_offset % cap);
  };

  bool cleared_out_valid = false;
  if (consumed_skip || want_clear_out_valid) {
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + (1U * 4U), [&](std::uint32_t cur) noexcept {
      std::uint32_t next = cur;
      if (consumed_skip && (((cur >> 24U) & 0x07U) == snapshot.subframe_skip_count)) {
        next &= ~(0x07U << 24U);
      }
      if (want_clear_out_valid && !has_live_ring_space()) {
        next &= ~(1U << 31U);
        cleared_out_valid = true;
      } else {
        cleared_out_valid = false;
      }
      return next;
    });
  }
  if (cleared_out_valid && check_live_ring_space) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (has_live_ring_space()) {
      AtomicUpdateGuestWord(*memory_, guest_ptr_ + (1U * 4U),
                            [](std::uint32_t cur) noexcept { return cur | (1U << 31U); });
    }
  }

  // Word 2 (+0x08): update ONLY input_buffer_read_offset [25:0] when changed, preserving [31:26].
  if (updated.input_buffer_read_offset != snapshot.input_buffer_read_offset) {
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + (2U * 4U), [&](std::uint32_t cur) noexcept {
      return (cur & ~0x03FFFFFFU) | (updated.input_buffer_read_offset & 0x03FFFFFFU);
    });
  }

  // Word 4 (+0x10): update ONLY current_buffer [31] when changed, preserving loop_end [25:0] and
  // [30:26].
  if (updated.current_buffer != snapshot.current_buffer) {
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + (4U * 4U), [&](std::uint32_t cur) noexcept {
      return (cur & ~(1U << 31U)) |
             (static_cast<std::uint32_t>(updated.current_buffer & 0x01U) << 31U);
    });
  }

  // Word 9 (+0x24): update ONLY error_status [9:5] and OR-in error_set [14:10], NEVER clobbering
  // guest-owned output_buffer_read_offset [4:0].
  const bool err_status_changed = (updated.error_status != snapshot.error_status);
  const auto new_err_bits =
      static_cast<std::uint8_t>((static_cast<std::uint32_t>(updated.error_set) &
                                 ~static_cast<std::uint32_t>(snapshot.error_set)) &
                                0x1FU);
  if (err_status_changed || new_err_bits != 0U) {
    AtomicUpdateGuestWord(*memory_, guest_ptr_ + (9U * 4U), [&](std::uint32_t cur) noexcept {
      std::uint32_t next = cur;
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
  // Words 3 (loop_start), 5-8 (buffer/work ptrs), and 10..15 are guest-owned and NEVER written by
  // Work().
}

XmaWorkResult XmaContext::Work(bool non_blocking, std::uint32_t max_frames_override) {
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

  // Detect un-reset voice slot reuse (XMA1 <-> XMA2, mono <-> stereo, sample-rate change,
  // rebound output/active-input ring address, or external guest seek on read_offset/current_buffer)
  // BEFORE draining pending_subframes so zero stale PCM leaks across transitions or seeks.
  const bool format_changed = (av_ctx_ != nullptr) && (codec_sample_rate_ != data.SampleRateHz() ||
                                                       codec_is_stereo_ != data.is_stereo ||
                                                       codec_is_xma1_ != data.is_xma1);
  const bool output_ring_rebound =
      (last_output_buffer_ptr_ != 0U) && (last_output_buffer_ptr_ != data.output_buffer_ptr);
  const bool active_in0_rebound = (data.current_buffer == 0U) && (last_input_buffer_0_ptr_ != 0U) &&
                                  (data.input_buffer_0_ptr != 0U) &&
                                  (last_input_buffer_0_ptr_ != data.input_buffer_0_ptr);
  const bool active_in1_rebound = (data.current_buffer == 1U) && (last_input_buffer_1_ptr_ != 0U) &&
                                  (data.input_buffer_1_ptr != 0U) &&
                                  (last_input_buffer_1_ptr_ != data.input_buffer_1_ptr);
  const bool external_seek = has_committed_stream_state_ &&
                             ((data.input_buffer_read_offset != last_committed_read_offset_) ||
                              (data.current_buffer != last_committed_current_buffer_));
  if (format_changed || output_ring_rebound || active_in0_rebound || active_in1_rebound ||
      external_seek) {
    scratch_->ResetBuffers();
    subframe_skip_remaining_ = 0U;
    loop_start_buffer_.reset();
    if (!format_changed && av_ctx_ != nullptr) {
      (void)ReopenAndPrimeCodecLocked(data.sample_rate, data.is_stereo, data.is_xma1);
    }
  }
  last_output_buffer_ptr_ = data.output_buffer_ptr;
  if (data.input_buffer_0_ptr != 0U) {
    last_input_buffer_0_ptr_ = data.input_buffer_0_ptr;
  }
  if (data.input_buffer_1_ptr != 0U) {
    last_input_buffer_1_ptr_ = data.input_buffer_1_ptr;
  }

  const std::uint32_t decode_budget_blocks =
      (data.subframe_decode_count > 0U)
          ? (static_cast<std::uint32_t>(data.subframe_decode_count) * data.ChannelCount())
          : static_cast<std::uint32_t>(data.output_buffer_block_count);

  if (data.subframe_skip_count > 0U) {
    subframe_skip_remaining_ += data.subframe_skip_count;
    data.subframe_skip_count = 0U;
  }

  // 1. Drain any leftover decoded 256-byte blocks from previous frames first (zero dropped data).
  std::uint32_t blocks_written_total = 0U;
  const std::uint32_t initial_sf =
      DrainPendingSubframesToGuestLocked(&data, decode_budget_blocks, &blocks_written_total);
  if (blocks_written_total > 0U) {
    result.did_work = true;
    result.subframes_written += initial_sf;
  }

  // 2. Decode new XMA1/XMA2 frames while the guest output ring has space and we have valid input.
  // Allow enough frames per tick to warm FFmpeg's 8-frame (4,096-sample) internal FIFO and still
  // fill a full 31-block guest ring even under aggressive loop subframe trimming.
  const std::uint32_t max_frames_per_tick =
      (max_frames_override > 0U) ? max_frames_override : xma_default_max_frames_per_tick;
  for (std::uint32_t iter = 0U; iter < max_frames_per_tick && data.output_buffer_valid &&
                                blocks_written_total < decode_budget_blocks;
       ++iter) {
    if (!data.input_buffer_0_valid && !data.input_buffer_1_valid) {
      // Input exhausted: flush any samples still buffered in FFmpeg's internal FIFO.
      if (frames_sent_since_flush_ > 0U) {
        FlushCodecLocked(data);
        std::uint32_t drained_blocks = 0U;
        const std::uint32_t drained_sf = DrainPendingSubframesToGuestLocked(
            &data, decode_budget_blocks - blocks_written_total, &drained_blocks);
        blocks_written_total += drained_blocks;
        result.subframes_written += drained_sf;
        if (drained_blocks > 0U) {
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
      total_packets_decoded_.fetch_add(extracted.packets_crossed, std::memory_order_relaxed);
    }

    if (!got_frame) {
      if (extracted.hit_end_of_stream ||
          (!data.input_buffer_0_valid && !data.input_buffer_1_valid)) {
        FlushCodecLocked(data);
        std::uint32_t drained_blocks = 0U;
        const std::uint32_t drained_sf = DrainPendingSubframesToGuestLocked(
            &data, decode_budget_blocks - blocks_written_total, &drained_blocks);
        blocks_written_total += drained_blocks;
        result.subframes_written += drained_sf;
        if (drained_blocks > 0U) {
          result.did_work = true;
        }
      }
      break;
    }

    result.did_work = true;
    ++result.frames_decoded;
    total_frames_decoded_.fetch_add(1U, std::memory_order_relaxed);

    const auto skip_for_frame = static_cast<std::uint8_t>(
        std::min<std::uint32_t>(subframe_skip_remaining_, xma_subframes_per_frame));
    subframe_skip_remaining_ -= skip_for_frame;

    auto end_for_frame = static_cast<std::uint8_t>(xma_subframes_per_frame);
    if (extracted.crossed_loop_end) {
      end_for_frame = static_cast<std::uint8_t>(std::min<std::uint32_t>(
          static_cast<std::uint32_t>(data.loop_subframe_end) + 1U, xma_subframes_per_frame));
      ++result.loops_taken;
      total_loops_taken_.fetch_add(1U, std::memory_order_relaxed);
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

    std::uint32_t drained_blocks = 0U;
    const std::uint32_t drained_sf = DrainPendingSubframesToGuestLocked(
        &data, decode_budget_blocks - blocks_written_total, &drained_blocks);
    blocks_written_total += drained_blocks;
    result.subframes_written += drained_sf;
  }

  CommitDecoderStateToGuestLocked(snapshot, data);
  last_committed_read_offset_ = data.input_buffer_read_offset;
  last_committed_current_buffer_ = data.current_buffer;
  has_committed_stream_state_ = true;
  return result;
}

}  // namespace xello::apu
