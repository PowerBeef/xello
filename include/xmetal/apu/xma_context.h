// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <span>
#include <vector>

struct AVCodecContext;
struct AVFrame;
struct AVPacket;

namespace xmetal::memory {
class Memory;
}  // namespace xmetal::memory

namespace xmetal::apu {

inline constexpr std::uint32_t max_xma_contexts = 320U;
inline constexpr std::uint32_t xma_context_guest_bytes = 64U;
inline constexpr std::uint32_t xma_context_word_count = 16U;

inline constexpr std::uint32_t xma_packet_size_bytes = 2048U;
inline constexpr std::uint32_t xma_packet_size_bits = xma_packet_size_bytes * 8U;  // 16,384 bits
inline constexpr std::uint32_t xma_packet_header_bits = 32U;
inline constexpr std::uint32_t xma_packet_payload_bits =
    xma_packet_size_bits - xma_packet_header_bits;  // 16,352 bits

inline constexpr std::uint32_t xma_samples_per_frame = 512U;
inline constexpr std::uint32_t xma_samples_per_subframe = 128U;
inline constexpr std::uint32_t xma_subframes_per_frame = 4U;
inline constexpr std::uint32_t xma_frame_length_prefix_bits = 15U;
inline constexpr std::uint32_t xma_end_of_stream_sentinel = 0x7FFFU;
inline constexpr std::uint8_t xma_packet_skip_eos = 0xFFU;
inline constexpr std::uint8_t xma_infinite_loop_count = 255U;

// Error status codes reported in XmaContextData::error_status.
enum class XmaErrorStatus : std::uint8_t {
  kNone = 0U,
  kInvalidPacket = 1U,
  kCodecInitFailed = 2U,
  kDecodeError = 3U,
  kInvalidBuffer = 4U,
};

// Decoded 32-bit big-endian XMA2 packet header (bits [31:0] MSB-first):
//   [31:26] frame_count          (6 bits)
//   [25:11] frame_offset_in_bits (15 bits — bits of previous frame continuing at start of packet)
//   [10:8]  packet_metadata      (3 bits)
//   [7:0]   packet_skip_count    (8 bits — 0xFF = end of stream)
struct XmaPacketHeader {
  std::uint8_t frame_count = 0U;
  std::uint16_t frame_offset_in_bits = 0U;
  std::uint8_t packet_metadata = 0U;
  std::uint8_t packet_skip_count = 0U;
};

[[nodiscard]] constexpr XmaPacketHeader ParseXmaPacketHeader(std::uint32_t word) noexcept {
  return XmaPacketHeader{
      .frame_count = static_cast<std::uint8_t>((word >> 26U) & 0x3FU),
      .frame_offset_in_bits = static_cast<std::uint16_t>((word >> 11U) & 0x7FFFU),
      .packet_metadata = static_cast<std::uint8_t>((word >> 8U) & 0x07U),
      .packet_skip_count = static_cast<std::uint8_t>(word & 0xFFU),
  };
}

[[nodiscard]] constexpr std::uint32_t PackXmaPacketHeader(const XmaPacketHeader& hdr) noexcept {
  return (static_cast<std::uint32_t>(hdr.frame_count & 0x3FU) << 26U) |
         (static_cast<std::uint32_t>(hdr.frame_offset_in_bits & 0x7FFFU) << 11U) |
         (static_cast<std::uint32_t>(hdr.packet_metadata & 0x07U) << 8U) |
         static_cast<std::uint32_t>(hdr.packet_skip_count);
}

[[nodiscard]] constexpr std::uint32_t XmaSampleRateHzFromCode(std::uint8_t code) noexcept {
  switch (code & 0x03U) {
    case 0U:
      return 24000U;
    case 1U:
      return 32000U;
    case 2U:
      return 44100U;
    case 3U:
    default:
      return 48000U;
  }
}

// Logical representation of the Xbox 360 64-byte (16 x uint32_t) hardware XMA context block in
// guest RAM. Packs/unpacks deterministically using explicit masks & shifts (zero ABI bitfield UB).
struct XmaContextData {
  // Word 0
  std::uint16_t input_buffer_0_packet_count = 0U;  // 12 bits [11:0]
  std::uint8_t loop_count = 0U;                    // 8 bits  [19:12] (255 = infinite)
  bool input_buffer_0_valid = false;               // 1 bit   [20]
  bool input_buffer_1_valid = false;               // 1 bit   [21]
  std::uint8_t output_buffer_block_count = 0U;     // 5 bits  [26:22] (128-sample blocks)
  std::uint8_t output_buffer_write_offset = 0U;    // 5 bits  [31:27]

  // Word 1
  std::uint16_t input_buffer_1_packet_count = 0U;  // 12 bits [11:0]
  std::uint8_t loop_subframe_end = 0U;             // 2 bits  [13:12] (0..3)
  std::uint8_t loop_subframe_start = 0U;           // 3 bits  [16:14] (0..4, subframes skipped)
  std::uint8_t subframe_decode_count = 0U;         // 4 bits  [20:17]
  std::uint8_t subframe_skip_count = 0U;           // 3 bits  [23:21]
  std::uint8_t sample_rate = 3U;                   // 2 bits  [25:24] (3 = 48 kHz)
  bool is_stereo = false;                          // 1 bit   [26]
  bool is_xma1 = false;                            // 1 bit   [27] (0 = XMA2, 1 = XMA1)
  bool output_buffer_valid = false;                // 1 bit   [28]

  // Words 2-3
  std::uint32_t input_buffer_0_ptr = 0U;
  std::uint32_t input_buffer_1_ptr = 0U;

  // Words 4-6 (26-bit bit offsets)
  std::uint32_t loop_start = 0U;                // 26 bits [25:0]
  std::uint32_t loop_end = 0U;                  // 26 bits [25:0]
  std::uint32_t input_buffer_read_offset = 0U;  // 26 bits [25:0]

  // Word 7
  std::uint32_t output_buffer_ptr = 0U;

  // Word 8
  std::uint8_t output_buffer_read_offset = 0U;  // 5 bits [4:0]

  // Word 9
  std::uint8_t current_buffer = 0U;  // 1 bit  [0] (0 or 1)
  std::uint8_t error_status = 0U;    // 5 bits [9:5]
  std::uint8_t error_set = 0U;       // 5 bits [14:10]

  [[nodiscard]] std::uint32_t SampleRateHz() const noexcept {
    return XmaSampleRateHzFromCode(sample_rate);
  }
  [[nodiscard]] std::uint32_t ChannelCount() const noexcept { return is_stereo ? 2U : 1U; }
  [[nodiscard]] std::uint32_t SubframeBytes() const noexcept {
    return xma_samples_per_subframe * ChannelCount() *
           static_cast<std::uint32_t>(sizeof(std::int16_t));
  }

  void PackWords(std::array<std::uint32_t, xma_context_word_count>* out_words) const noexcept;
  static XmaContextData UnpackWords(
      std::span<const std::uint32_t, xma_context_word_count> words) noexcept;

  [[nodiscard]] static XmaContextData LoadFromGuest(const xmetal::memory::Memory& memory,
                                                    std::uint32_t guest_ptr);
  void StoreToGuest(xmetal::memory::Memory& memory, std::uint32_t guest_ptr) const;
};

// Result summary from a single XmaContext::Work() pass.
struct XmaWorkResult {
  bool did_work = false;
  std::uint32_t packets_consumed = 0U;
  std::uint32_t frames_decoded = 0U;
  std::uint32_t subframes_written = 0U;
  std::uint32_t loops_taken = 0U;
  bool recovered_with_silence = false;
};

// Rewritten hardware XMA/XMA2 context state machine (Xenia Canary `use_new_decoder` design):
//  - Handles 2,048-byte XMA2 packet headers & packet_skip_count traversal.
//  - Extracts 15-bit-length-prefixed 512-sample frames straddling 2,048-byte packet & buffer
//    boundaries without corrupting decoder state.
//  - Implements bit-offset loop_start/loop_end with loop_subframe_start/loop_subframe_end &
//    subframe skip rules.
//  - Decodes real XMA1/XMA2 frames via embedded LGPL-2.1 libavcodec.dylib.
//  - Clean silence/reset recovery prevents permanent muted contexts on malformed streams.
class XmaContext {
 public:
  XmaContext() = default;
  ~XmaContext();

  XmaContext(const XmaContext&) = delete;
  XmaContext& operator=(const XmaContext&) = delete;
  XmaContext(XmaContext&&) = delete;
  XmaContext& operator=(XmaContext&&) = delete;

  void Initialize(std::uint32_t context_id, xmetal::memory::Memory* memory,
                  std::uint32_t guest_ptr) noexcept;
  void SetGuestPtr(std::uint32_t guest_ptr) noexcept;

  // Control operations matching Xbox 360 MMIO registers.
  void Enable() noexcept;
  void Disable() noexcept;
  void Clear() noexcept;
  void Reset() noexcept;

  // Execute one decode step on this context (reads/writes 64-byte guest RAM block).
  [[nodiscard]] XmaWorkResult Work();

  [[nodiscard]] std::uint32_t id() const noexcept { return id_; }
  [[nodiscard]] std::uint32_t guest_ptr() const noexcept;
  [[nodiscard]] bool is_enabled() const noexcept;
  [[nodiscard]] bool is_allocated() const noexcept;
  [[nodiscard]] bool is_muted_error() const noexcept;
  [[nodiscard]] std::uint64_t total_packets_decoded() const noexcept;
  [[nodiscard]] std::uint64_t total_frames_decoded() const noexcept;
  [[nodiscard]] std::uint64_t total_subframes_written() const noexcept;
  [[nodiscard]] std::uint64_t total_loops_taken() const noexcept;

  // Exposed bit-extraction helper for deterministic unit verification of packet-straddling frames.
  struct ExtractedFrame {
    std::vector<std::uint8_t> bits;  // MSB-first packed frame bits (starting with 15-bit length).
    std::uint32_t bit_length = 0U;
    std::uint32_t start_bit_offset = 0U;
    std::uint32_t end_bit_offset = 0U;
    bool straddled_packet_boundary = false;
    bool crossed_loop_end = false;
    bool hit_end_of_stream = false;
    std::uint32_t packets_crossed = 0U;
  };

  [[nodiscard]] static bool ExtractNextFrameFromGuest(const xmetal::memory::Memory& memory,
                                                      XmaContextData* data,
                                                      ExtractedFrame* out_frame);

 private:
  bool EnsureCodecInitializedLocked(const XmaContextData& data);
  void DestroyCodecLocked() noexcept;
  bool DecodeExtractedFrameLocked(const ExtractedFrame& frame, const XmaContextData& data,
                                  std::uint32_t max_subframes_for_frame,
                                  bool* out_recovered_silence);
  void FlushCodecLocked(const XmaContextData& data);
  void AppendDecodedAvFrameLocked(const AVFrame* av_frame, bool is_stereo,
                                  std::uint32_t max_subframes);
  std::uint32_t DrainPendingSubframesToGuestLocked(XmaContextData* data,
                                                   std::uint32_t max_subframes_to_write);

  std::uint32_t id_ = 0U;
  xmetal::memory::Memory* memory_ = nullptr;

  mutable std::mutex mutex_;
  std::uint32_t guest_ptr_ = 0U;
  bool allocated_ = false;
  bool enabled_ = false;
  bool muted_error_ = false;

  // Lazy-allocated FFmpeg XMA1/XMA2 decoder handles (freed on Clear/Reset/dtor).
  AVCodecContext* av_ctx_ = nullptr;
  AVFrame* av_frame_ = nullptr;
  AVPacket* av_packet_ = nullptr;
  std::uint32_t codec_sample_rate_ = 0U;
  bool codec_is_stereo_ = false;
  bool codec_is_xma1_ = false;
  std::uint32_t frames_sent_since_flush_ = 0U;
  std::uint8_t xma1_seq_num_ = 0U;

  // Pending decoded PCM16 samples buffered in 128-sample subframe units (host-endian).
  struct DecodedSubframe {
    std::array<std::int16_t, xma_samples_per_subframe * 2U> samples{};
    bool is_stereo = false;
  };
  std::deque<DecodedSubframe> pending_subframes_;
  std::vector<std::int16_t> partial_pcm_accum_;
  std::uint32_t subframe_skip_remaining_ = 0U;

  // Reusable 2,048-byte packet scratch for feeding extracted frames into libavcodec.
  std::array<std::uint8_t, xma_packet_size_bytes> av_packet_scratch_{};

  std::uint64_t total_packets_decoded_ = 0U;
  std::uint64_t total_frames_decoded_ = 0U;
  std::uint64_t total_subframes_written_ = 0U;
  std::uint64_t total_loops_taken_ = 0U;
};

}  // namespace xmetal::apu
