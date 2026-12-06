// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <span>

struct AVCodecContext;
struct AVFrame;
struct AVPacket;

namespace xello::memory {
class Memory;
}  // namespace xello::memory

namespace xello::apu {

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
inline constexpr std::uint32_t xma_output_block_bytes =
    256U;  // 128 int16 samples (128 mono / 64 stereo)
inline constexpr std::uint32_t xma_frame_length_prefix_bits = 15U;
inline constexpr std::uint32_t xma_end_of_stream_sentinel = 0x7FFFU;
inline constexpr std::uint8_t xma_packet_skip_eos = 0xFFU;
inline constexpr std::uint16_t xma1_packet_skip_eos = 0x7FFU;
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

// Decoded 32-bit big-endian legacy XMA1 packet header (bits [31:0] MSB-first):
//   [31:28] sequence_number (4 bits — rolling 0..15 packet sequence counter)
//   [27:26] unknown         (2 bits — typically 2 on Xbox 360 XMA1)
//   [25:11] bit_offset      (15 bits — bits of previous frame continuing at start of packet)
//   [10:0]  skip_count      (11 bits — packets to skip; 0x7FF = end of stream)
struct Xma1PacketHeader {
  std::uint8_t sequence_number = 0U;
  std::uint8_t unknown = 0U;
  std::uint16_t bit_offset = 0U;
  std::uint16_t skip_count = 0U;
};

[[nodiscard]] constexpr Xma1PacketHeader ParseXma1PacketHeader(std::uint32_t word) noexcept {
  return Xma1PacketHeader{
      .sequence_number = static_cast<std::uint8_t>((word >> 28U) & 0x0FU),
      .unknown = static_cast<std::uint8_t>((word >> 26U) & 0x03U),
      .bit_offset = static_cast<std::uint16_t>((word >> 11U) & 0x7FFFU),
      .skip_count = static_cast<std::uint16_t>(word & 0x07FFU),
  };
}

[[nodiscard]] constexpr std::uint32_t PackXma1PacketHeader(const Xma1PacketHeader& hdr) noexcept {
  return (static_cast<std::uint32_t>(hdr.sequence_number & 0x0FU) << 28U) |
         (static_cast<std::uint32_t>(hdr.unknown & 0x03U) << 26U) |
         (static_cast<std::uint32_t>(hdr.bit_offset & 0x7FFFU) << 11U) |
         static_cast<std::uint32_t>(hdr.skip_count & 0x07FFU);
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

// Logical representation of the authentic Xbox 360 64-byte (16 x uint32_t) hardware XMA context
// block in guest RAM. Packs/unpacks deterministically using explicit masks & shifts (zero ABI
// bitfield UB), matching Microsoft XDK `XMAPlayback*` bit layouts verbatim.
struct XmaContextData {
  // Word 0 (+0x00)
  std::uint16_t input_buffer_0_packet_count = 0U;  // 12 bits [11:0]
  std::uint8_t loop_count = 0U;                    // 8 bits  [19:12] (255 = infinite)
  bool input_buffer_0_valid = false;               // 1 bit   [20]
  bool input_buffer_1_valid = false;               // 1 bit   [21]
  std::uint8_t output_buffer_block_count = 0U;     // 5 bits  [26:22] (256-byte hardware blocks)
  std::uint8_t output_buffer_write_offset = 0U;    // 5 bits  [31:27] (256-byte hardware blocks)

  // Word 1 (+0x04)
  std::uint16_t input_buffer_1_packet_count = 0U;  // 12 bits [11:0]
  std::uint8_t loop_subframe_end = 0U;             // 2 bits  [13:12] (0..3)
  std::uint8_t loop_subframe_start = 0U;           // 3 bits  [19:17] (0..4, loop_subframe_skip)
  std::uint8_t subframe_decode_count = 0U;         // 4 bits  [23:20]
  std::uint8_t subframe_skip_count = 0U;           // 3 bits  [26:24]
  std::uint8_t sample_rate = 3U;                   // 2 bits  [28:27] (3 = 48 kHz)
  bool is_stereo = false;                          // 1 bit   [29]
  bool is_xma1 = false;                            // 1 bit   [30] (0 = XMA2, 1 = XMA1)
  bool output_buffer_valid = false;                // 1 bit   [31]

  // Word 2 (+0x08)
  std::uint32_t input_buffer_read_offset = 0U;  // 26 bits [25:0]

  // Word 3 (+0x0C)
  std::uint32_t loop_start = 0U;  // 26 bits [25:0]

  // Word 4 (+0x10)
  std::uint32_t loop_end = 0U;       // 26 bits [25:0]
  std::uint8_t current_buffer = 0U;  // 1 bit   [31] (0 or 1)

  // Words 5-8 (+0x14..+0x20): raw 29-bit physical RAM DMA addresses (or physical mirror VAs).
  std::uint32_t input_buffer_0_ptr = 0U;  // Word 5 (+0x14)
  std::uint32_t input_buffer_1_ptr = 0U;  // Word 6 (+0x18)
  std::uint32_t output_buffer_ptr = 0U;   // Word 7 (+0x1C)
  std::uint32_t work_buffer_ptr = 0U;     // Word 8 (+0x20, guest-owned)

  // Word 9 (+0x24)
  std::uint8_t output_buffer_read_offset = 0U;  // 5 bits [4:0] (256-byte hardware blocks)
  std::uint8_t error_status = 0U;               // 5 bits [9:5]
  std::uint8_t error_set = 0U;                  // 5 bits [14:10]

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

  [[nodiscard]] static XmaContextData LoadFromGuest(const xello::memory::Memory& memory,
                                                    std::uint32_t guest_ptr);
  void StoreToGuest(xello::memory::Memory& memory, std::uint32_t guest_ptr) const;
};

// Result summary from a single XmaContext::Work() pass.
struct XmaWorkResult {
  bool did_work = false;
  std::uint32_t packets_consumed = 0U;
  std::uint32_t frames_decoded = 0U;
  std::uint32_t subframes_written = 0U;
  std::uint32_t loops_taken = 0U;
  bool recovered_with_silence = false;
  bool lock_contended = false;
};

// Rewritten hardware XMA/XMA2 context state machine (Xenia Canary `use_new_decoder` design):
//  - Handles 2,048-byte XMA2 packet headers & packet_skip_count traversal.
//  - Extracts 15-bit-length-prefixed 512-sample frames straddling 2,048-byte packet & buffer
//    boundaries without corrupting decoder state.
//  - Implements bit-offset loop_start/loop_end with loop_subframe_start/loop_subframe_end &
//    subframe skip rules.
//  - Decodes real XMA1/XMA2 frames via embedded LGPL-2.1 libavcodec.dylib.
//  - Clean silence/reset recovery prevents permanent muted contexts on malformed streams.
// Aligned to Apple Silicon 128-byte cache lines to eliminate false sharing across 320 contexts.
class alignas(128) XmaContext {
 public:
  XmaContext() = default;
  ~XmaContext();

  XmaContext(const XmaContext&) = delete;
  XmaContext& operator=(const XmaContext&) = delete;
  XmaContext(XmaContext&&) = delete;
  XmaContext& operator=(XmaContext&&) = delete;

  void Initialize(std::uint32_t context_id, xello::memory::Memory* memory,
                  std::uint32_t guest_ptr) noexcept;
  void SetGuestPtr(std::uint32_t guest_ptr) noexcept;

  // Control operations matching Xbox 360 MMIO registers.
  void Enable() noexcept;
  void Disable() noexcept;
  void Clear() noexcept;
  void Reset() noexcept;
  void Lock() noexcept;
  [[nodiscard]] bool TryLock() noexcept;
  void Unlock() noexcept;

  // Pre-opens libavcodec context off the decode worker thread when format is known or changed.
  // Lock-free fast path returns immediately when codec is already open with matching format.
  void PrepareCodec() noexcept;
  // Fused codec preparation + context enable under a single per-context mutex acquisition.
  void PrepareAndEnable() noexcept;
  [[nodiscard]] bool is_codec_ready_atomic() const noexcept {
    return codec_ready_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool is_xma1_codec_active() const noexcept {
    const std::uint32_t key = codec_format_key_.load(std::memory_order_acquire);
    return (key != 0U) && (((key >> 3U) & 1U) != 0U);
  }

  // Execute one decode step on this context (atomically writes back only decoder-owned fields).
  // When `non_blocking` is true (RT worker thread), skips if the context mutex is contended.
  // Optional `max_frames_override` caps frames decoded in one pass (0 = default 64-frame cap).
  [[nodiscard]] XmaWorkResult Work(bool non_blocking = false,
                                   std::uint32_t max_frames_override = 0U);

  [[nodiscard]] std::uint32_t id() const noexcept { return id_; }
  [[nodiscard]] std::uint32_t guest_ptr() const noexcept;
  [[nodiscard]] bool is_enabled() const noexcept;
  [[nodiscard]] bool is_enabled_atomic() const noexcept {
    return enabled_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool is_allocated() const noexcept {
    return allocated_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool is_muted_error() const noexcept {
    return muted_error_.load(std::memory_order_acquire);
  }
  [[nodiscard]] bool is_locked() const noexcept {
    return guest_locked_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t total_packets_decoded() const noexcept;
  [[nodiscard]] std::uint64_t total_frames_decoded() const noexcept;
  [[nodiscard]] std::uint64_t total_subframes_written() const noexcept;
  [[nodiscard]] std::uint64_t total_loops_taken() const noexcept;
  [[nodiscard]] std::size_t pending_subframe_count() const noexcept;
  [[nodiscard]] std::size_t pending_frame_window_count() const noexcept;

  // Exposed bit-extraction helper for deterministic unit verification of packet-straddling frames.
  struct ExtractedFrame {
    std::array<std::uint8_t, xma_packet_size_bytes> bits{};  // MSB-first packed frame bits.
    std::uint32_t bit_length = 0U;
    std::uint32_t start_bit_offset = 0U;
    std::uint32_t end_bit_offset = 0U;
    bool straddled_packet_boundary = false;
    bool crossed_loop_end = false;
    bool hit_end_of_stream = false;
    bool invalid_buffer = false;
    std::uint32_t packets_crossed = 0U;
  };

  [[nodiscard]] static bool ExtractNextFrameFromGuest(
      const xello::memory::Memory& memory, XmaContextData* data, ExtractedFrame* out_frame,
      std::optional<std::uint8_t>* active_loop_buffer = nullptr);

 private:
  // Single 256-byte hardware XMA output ring block (128 mono int16 samples OR 64 stereo L/R pairs).
  struct DecodedSubframe {
    std::array<std::int16_t, xma_samples_per_subframe> samples{};
    bool is_stereo = false;
    bool ends_subframe = true;
  };

  struct FrameSubframeWindow {
    std::uint8_t skip_subframes = 0U;
    std::uint8_t end_subframe = static_cast<std::uint8_t>(xma_subframes_per_frame);
  };

  static constexpr std::size_t max_pending_subframes = 256U;
  static constexpr std::size_t max_pending_frame_windows = 128U;
  static constexpr std::size_t max_partial_pcm_samples = xma_samples_per_subframe * 2U;

  struct ScratchStorage {
    std::array<DecodedSubframe, max_pending_subframes> pending_subframes{};
    std::size_t pending_head = 0U;
    std::size_t pending_count = 0U;
    std::array<FrameSubframeWindow, max_pending_frame_windows> frame_windows{};
    std::size_t window_head = 0U;
    std::size_t window_count = 0U;
    FrameSubframeWindow active_window{};
    std::uint8_t subframe_in_frame = 0U;
    std::array<std::int16_t, max_partial_pcm_samples> partial_pcm_accum{};
    std::size_t partial_pcm_count = 0U;
    std::array<std::uint8_t, xma_packet_size_bytes> av_packet_scratch{};
    ExtractedFrame extracted_scratch{};

    void ResetBuffers() noexcept {
      pending_head = 0U;
      pending_count = 0U;
      ResetFrameWindows();
    }

    void ResetFrameWindows() noexcept {
      window_head = 0U;
      window_count = 0U;
      active_window = FrameSubframeWindow{};
      subframe_in_frame = 0U;
      partial_pcm_count = 0U;
    }

    void PushFrameWindow(FrameSubframeWindow win) noexcept {
      if (window_count >= max_pending_frame_windows) {
        window_head = (window_head + 1U) % max_pending_frame_windows;
        --window_count;
      }
      const std::size_t tail = (window_head + window_count) % max_pending_frame_windows;
      frame_windows[tail] = win;
      ++window_count;
    }

    [[nodiscard]] FrameSubframeWindow PopFrameWindowOrDefault() noexcept {
      if (window_count == 0U) {
        return FrameSubframeWindow{};
      }
      const FrameSubframeWindow win = frame_windows[window_head];
      window_head = (window_head + 1U) % max_pending_frame_windows;
      --window_count;
      return win;
    }

    [[nodiscard]] bool PendingEmpty() const noexcept { return pending_count == 0U; }

    void PushPendingSubframe(const DecodedSubframe& sf) noexcept {
      if (pending_count >= max_pending_subframes) {
        // Drop oldest unread subframe if ring saturates (never allocates).
        pending_head = (pending_head + 1U) % max_pending_subframes;
        --pending_count;
      }
      const std::size_t tail = (pending_head + pending_count) % max_pending_subframes;
      pending_subframes[tail] = sf;
      ++pending_count;
    }

    [[nodiscard]] const DecodedSubframe& FrontPendingSubframe() const noexcept {
      return pending_subframes[pending_head];
    }

    void PopPendingSubframe() noexcept {
      if (pending_count > 0U) {
        pending_head = (pending_head + 1U) % max_pending_subframes;
        --pending_count;
      }
    }
  };

  bool EnsureScratchAllocatedLocked() noexcept;
  bool EnsureCodecInitializedLocked(const XmaContextData& data) noexcept;
  bool ReopenAndPrimeCodecLocked(std::uint8_t sample_rate_code, bool is_stereo,
                                 bool is_xma1) noexcept;
  bool FlushAndReprimeCodecLocked() noexcept;
  bool PrimeWmaProOverlapLocked(bool is_stereo) noexcept;
  void DestroyCodecContextLocked() noexcept;
  void DestroyAllAvHandlesLocked() noexcept;
  bool DecodeExtractedFrameLocked(const ExtractedFrame& frame, const XmaContextData& data,
                                  FrameSubframeWindow window, bool* out_recovered_silence) noexcept;
  void FlushCodecLocked(const XmaContextData& data) noexcept;
  void AppendDecodedAvFrameLocked(const AVFrame* av_frame, bool is_stereo,
                                  FrameSubframeWindow window) noexcept;
  std::uint32_t DrainPendingSubframesToGuestLocked(XmaContextData* data,
                                                   std::uint32_t max_blocks_to_write,
                                                   std::uint32_t* out_blocks_written) noexcept;
  void CommitDecoderStateToGuestLocked(const XmaContextData& snapshot,
                                       const XmaContextData& updated) noexcept;

  std::uint32_t id_ = 0U;
  xello::memory::Memory* memory_ = nullptr;
  std::atomic<xello::memory::Memory*> memory_atomic_{nullptr};

  mutable std::mutex mutex_;
  std::uint32_t guest_ptr_ = 0U;
  std::atomic<std::uint32_t> guest_ptr_atomic_{0U};
  std::atomic<bool> allocated_{false};
  std::atomic<bool> enabled_{false};
  std::atomic<bool> muted_error_{false};
  std::atomic<bool> guest_locked_{false};
  std::atomic<bool> codec_ready_{false};
  std::atomic<bool> scratch_ready_{false};
  std::atomic<std::uint32_t> codec_format_key_{0U};

  // Pre-allocated FFmpeg AV_CODEC_ID_WMAPRO decoder handles (av_frame_/av_packet_ allocated at
  // Initialize, av_ctx_ pre-opened & overlap-primed off the decode worker thread on
  // Initialize/EnableContext/UnlockContext).
  AVCodecContext* av_ctx_ = nullptr;
  AVFrame* av_frame_ = nullptr;
  AVPacket* av_packet_ = nullptr;
  std::uint32_t codec_sample_rate_ = 0U;
  std::uint8_t codec_sample_rate_code_ = 3U;
  bool codec_is_stereo_ = false;
  bool codec_is_xma1_ = false;
  std::uint32_t frames_sent_since_flush_ = 0U;
  std::uint8_t wmapro_seq_num_ = 0U;
  std::uint32_t last_output_buffer_ptr_ = 0U;
  std::uint32_t last_input_buffer_0_ptr_ = 0U;
  std::uint32_t last_input_buffer_1_ptr_ = 0U;
  std::uint32_t last_committed_read_offset_ = 0U;
  std::uint8_t last_committed_current_buffer_ = 0U;
  bool has_committed_stream_state_ = false;

  // Fixed-capacity pre-allocated scratch buffers (allocated once in Initialize off the RT thread).
  std::unique_ptr<ScratchStorage> scratch_;
  std::uint32_t subframe_skip_remaining_ = 0U;
  std::optional<std::uint8_t> loop_start_buffer_;

  std::atomic<std::uint64_t> total_packets_decoded_{0U};
  std::atomic<std::uint64_t> total_frames_decoded_{0U};
  std::atomic<std::uint64_t> total_subframes_written_{0U};
  std::atomic<std::uint64_t> total_loops_taken_{0U};
};

}  // namespace xello::apu
