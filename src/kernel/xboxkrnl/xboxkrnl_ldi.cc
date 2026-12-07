// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/base/logging.h"
#include "xello/kernel/hle_abi.h"
#include "xello/kernel/kernel_state.h"
#include "xello/kernel/xboxkrnl.h"
#include "xello/kernel/xobject.h"
#include "xello/memory/memory.h"

#include "xboxkrnl_internal.h"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mspack/lzx.h>
#include <mspack/mspack.h>
#include <mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

namespace xello::kernel::xboxkrnl {

namespace {

// Authentic Xbox 360 / Microsoft LDI (LZX Decompression Interface) return codes.
inline constexpr std::uint32_t ldi_error_no_error = 0U;
inline constexpr std::uint32_t ldi_error_not_enough_memory = 1U;
inline constexpr std::uint32_t ldi_error_bad_parameters = 2U;
inline constexpr std::uint32_t ldi_error_failed = 4U;
inline constexpr std::uint32_t ldi_error_invalid_context = 5U;

inline constexpr std::uint32_t ldi_default_block_max = 0x8000U;  // 32 KiB LZX frame
inline constexpr std::uint32_t ldi_max_block_growth = 6144U;     // CB_MAX_GROWTH
inline constexpr std::uint32_t ldi_max_io_bytes = 64U * 1024U * 1024U;
inline constexpr std::uint32_t x_status_device_not_connected = 0xC000009DU;

// Sentinel key registered in KernelState::object_table() via RegisterGuestObject (disjoint from
// xam_state_anchor_key = 0xFFFFFFFCU and wsa_async_hub_anchor_key = 0xFFFFFFF8U) so all live
// LdiContext decoders are automatically freed on KernelState::Shutdown() without consuming a guest
// ObjectTable handle slot (keeping ActiveHandleCount() == 0).
inline constexpr std::uint32_t xboxkrnl_ldi_anchor_key = 0xFFFFFFF4U;

struct LdiMemoryStream {
  std::uint8_t* data = nullptr;
  std::size_t size = 0U;
  std::size_t pos = 0U;
  bool writable = false;
};

int LdiMspackRead(struct mspack_file* file, void* buffer, int bytes) {
  auto* stream = reinterpret_cast<LdiMemoryStream*>(file);
  if (stream == nullptr || buffer == nullptr || bytes < 0) {
    return -1;
  }
  if (bytes == 0 || stream->data == nullptr || stream->pos >= stream->size) {
    return 0;
  }
  const std::size_t avail = stream->size - stream->pos;
  const std::size_t count = std::min<std::size_t>(avail, static_cast<std::size_t>(bytes));
  std::memcpy(buffer, stream->data + stream->pos, count);
  stream->pos += count;
  return static_cast<int>(count);
}

int LdiMspackWrite(struct mspack_file* file, void* buffer, int bytes) {
  auto* stream = reinterpret_cast<LdiMemoryStream*>(file);
  if (stream == nullptr || !stream->writable || buffer == nullptr || bytes < 0) {
    return -1;
  }
  if (bytes == 0) {
    return 0;
  }
  if (stream->data == nullptr) {
    return -1;
  }
  const auto count = static_cast<std::size_t>(bytes);
  if (stream->pos > stream->size || count > (stream->size - stream->pos)) {
    return -1;
  }
  std::memcpy(stream->data + stream->pos, buffer, count);
  stream->pos += count;
  return bytes;
}

void* LdiMspackAlloc(struct mspack_system* self, std::size_t bytes) {
  (void)self;
  return std::calloc(1U, bytes == 0U ? 1U : bytes);
}

void LdiMspackFree(void* ptr) {
  std::free(ptr);
}

// Note: libmspack's mspack_system::copy puts src BEFORE dest (see mspack.h).
void LdiMspackCopy(void* src, void* dest, std::size_t bytes) {
  if (bytes > 0U) {
    std::memcpy(dest, src, bytes);
  }
}

// NOLINTNEXTLINE(modernize-avoid-variadic-functions)
void LdiMspackMessage(struct mspack_file* file, const char* format, ...) {
  (void)file;
  (void)format;
}

[[nodiscard]] int DeriveLzxWindowBits(std::uint32_t window_size) noexcept {
  if (window_size == 0U) {
    return 17;  // Default 128 KiB LZX window.
  }
  if (window_size >= 15U && window_size <= 21U) {
    return static_cast<int>(window_size);
  }
  const std::uint32_t clamped =
      (window_size > (1U << 21U)) ? (1U << 21U) : std::bit_ceil(window_size);
  return std::clamp(static_cast<int>(std::countr_zero(clamped)), 15, 21);
}

class LdiContext {
 public:
  LdiContext(int window_bits, std::uint32_t block_max) noexcept
      : window_bits_(window_bits), block_max_(block_max) {
    sys_.open = nullptr;
    sys_.close = nullptr;
    sys_.read = &LdiMspackRead;
    sys_.write = &LdiMspackWrite;
    sys_.seek = nullptr;
    sys_.tell = nullptr;
    sys_.message = &LdiMspackMessage;
    sys_.alloc = &LdiMspackAlloc;
    sys_.free = &LdiMspackFree;
    sys_.copy = &LdiMspackCopy;
    sys_.null_ptr = nullptr;
  }

  ~LdiContext() { DestroyStreamLocked(); }

  LdiContext(const LdiContext&) = delete;
  LdiContext& operator=(const LdiContext&) = delete;

  [[nodiscard]] bool Initialize() {
    std::scoped_lock lock(mutex_);
    return InitStreamLocked();
  }

  [[nodiscard]] bool Reset() {
    std::scoped_lock lock(mutex_);
    DestroyStreamLocked();
    return InitStreamLocked();
  }

  [[nodiscard]] std::uint32_t Decompress(std::span<const std::uint8_t> src,
                                         std::span<std::uint8_t> dst, std::uint32_t* out_written) {
    if (out_written != nullptr) {
      *out_written = 0U;
    }
    if (dst.empty()) {
      return ldi_error_no_error;
    }
    if (src.empty()) {
      return ldi_error_bad_parameters;
    }

    std::scoped_lock lock(mutex_);
    if (stream_ == nullptr || stream_->error != MSPACK_ERR_OK) {
      return ldi_error_failed;
    }

    in_stream_.data = const_cast<std::uint8_t*>(src.data());
    in_stream_.size = src.size();
    in_stream_.pos = 0U;
    in_stream_.writable = false;

    out_stream_.data = dst.data();
    out_stream_.size = dst.size();
    out_stream_.pos = 0U;
    out_stream_.writable = true;

    // Each LDIDecompress call supplies a discrete compressed chunk starting on a 16-bit word
    // boundary while preserving sliding-window history, LRU offsets (R0/R1/R2), Huffman lengths,
    // and block state across multi-call streams. Clear only the per-call read-ahead buffer so
    // libmspack's EOF zero-padding from the prior chunk never bleeds into the next chunk.
    stream_->i_ptr = stream_->inbuf;
    stream_->i_end = stream_->inbuf;
    stream_->bit_buffer = 0U;
    stream_->bits_left = 0U;
    stream_->input_end = 0U;
    if (stream_->block_remaining == 0U && stream_->block_type == LZX_BLOCKTYPE_UNCOMPRESSED) {
      stream_->block_length &= ~1U;
    }

    // Align libmspack's frame counter & output length so single-chunk, full-32 KiB multi-call,
    // multi-frame, and final short (<32 KiB) frames all decode the exact frame count without
    // triggering libmspack's off-by-one phantom frame iteration on exact 32 KiB multiples.
    const auto req_out = static_cast<off_t>(dst.size());
    const off_t target_offset = stream_->offset + req_out;
    const auto frames_needed =
        static_cast<unsigned int>((dst.size() + LZX_FRAME_SIZE - 1U) / LZX_FRAME_SIZE);
    const auto end_frame = static_cast<unsigned int>(target_offset / LZX_FRAME_SIZE) + 1U;
    stream_->frame = (end_frame >= frames_needed) ? (end_frame - frames_needed) : 0U;
    lzxd_set_output_length(stream_, target_offset);

    const int err = lzxd_decompress(stream_, req_out);
    const auto produced = static_cast<std::uint32_t>(out_stream_.pos);

    in_stream_.data = nullptr;
    in_stream_.size = 0U;
    in_stream_.pos = 0U;
    out_stream_.data = nullptr;
    out_stream_.size = 0U;
    out_stream_.pos = 0U;

    if (out_written != nullptr) {
      *out_written = produced;
    }
    if (err != MSPACK_ERR_OK || produced != static_cast<std::uint32_t>(dst.size())) {
      return ldi_error_failed;
    }
    return ldi_error_no_error;
  }

  [[nodiscard]] int window_bits() const noexcept { return window_bits_; }
  [[nodiscard]] std::uint32_t block_max() const noexcept { return block_max_; }

 private:
  [[nodiscard]] bool InitStreamLocked() {
    in_stream_ = LdiMemoryStream{};
    out_stream_ = LdiMemoryStream{};
    stream_ = lzxd_init(&sys_, reinterpret_cast<struct mspack_file*>(&in_stream_),
                        reinterpret_cast<struct mspack_file*>(&out_stream_), window_bits_,
                        /*reset_interval=*/0, /*input_buffer_size=*/0x8000, /*output_length=*/0,
                        /*is_delta=*/0);
    return stream_ != nullptr;
  }

  void DestroyStreamLocked() noexcept {
    if (stream_ != nullptr) {
      lzxd_free(stream_);
      stream_ = nullptr;
    }
  }

  std::mutex mutex_;
  int window_bits_ = 17;
  std::uint32_t block_max_ = ldi_default_block_max;
  struct mspack_system sys_{};
  LdiMemoryStream in_stream_{};
  LdiMemoryStream out_stream_{};
  struct lzxd_stream* stream_ = nullptr;
};

struct LdiKernelTable {
  std::mutex mutex;
  std::uint32_t next_handle = 0x4C444901U;  // 'LDI\x01'
  std::unordered_map<std::uint32_t, std::shared_ptr<LdiContext>> contexts;

  void Clear() {
    std::unordered_map<std::uint32_t, std::shared_ptr<LdiContext>> old;
    {
      std::scoped_lock lock(mutex);
      old.swap(contexts);
    }
    old.clear();
  }
};

std::mutex& GlobalLdiMutex() noexcept {
  static std::mutex m;
  return m;
}

std::unordered_map<const KernelState*, std::shared_ptr<LdiKernelTable>>&
GlobalLdiTables() noexcept {
  static std::unordered_map<const KernelState*, std::shared_ptr<LdiKernelTable>> map;
  return map;
}

class LdiLifetimeAnchor final : public XObject {
 public:
  LdiLifetimeAnchor(KernelState* ks, std::shared_ptr<LdiKernelTable> table) noexcept
      : XObject(ks, ObjectType::kUndefined), table_(std::move(table)) {}

  ~LdiLifetimeAnchor() override {
    if (table_ != nullptr) {
      table_->Clear();
    }
    if (kernel_state_ != nullptr) {
      std::scoped_lock lock(GlobalLdiMutex());
      if (const auto it = GlobalLdiTables().find(kernel_state_);
          it != GlobalLdiTables().end() && it->second == table_) {
        GlobalLdiTables().erase(it);
      }
    }
  }

  [[nodiscard]] bool IsWaitable() const noexcept override { return false; }

 private:
  std::shared_ptr<LdiKernelTable> table_;
};

[[nodiscard]] std::shared_ptr<LdiKernelTable> GetOrCreateLdiTable(KernelState& ks) {
  {
    std::scoped_lock lock(GlobalLdiMutex());
    if (const auto it = GlobalLdiTables().find(&ks);
        it != GlobalLdiTables().end() && it->second != nullptr) {
      return it->second;
    }
  }

  auto table = std::make_shared<LdiKernelTable>();
  bool inserted = false;
  {
    std::scoped_lock lock(GlobalLdiMutex());
    auto& slot = GlobalLdiTables()[&ks];
    if (slot != nullptr) {
      return slot;
    }
    slot = table;
    inserted = true;
  }
  if (inserted) {
    auto anchor = MakeObject<LdiLifetimeAnchor>(&ks, table);
    ks.object_table().RegisterGuestObject(xboxkrnl_ldi_anchor_key, anchor.Get());
  }
  return table;
}

[[nodiscard]] std::shared_ptr<LdiKernelTable> FindLdiTable(const KernelState& ks) {
  std::scoped_lock lock(GlobalLdiMutex());
  const auto it = GlobalLdiTables().find(&ks);
  return (it != GlobalLdiTables().end()) ? it->second : nullptr;
}

}  // namespace

void ResetXboxkrnlLdiState(KernelState& ks) {
  ShutdownXboxkrnlLdiState(ks);
}

void ShutdownXboxkrnlLdiState(KernelState& ks) {
  std::shared_ptr<LdiKernelTable> removed;
  {
    std::scoped_lock lock(GlobalLdiMutex());
    if (const auto it = GlobalLdiTables().find(&ks); it != GlobalLdiTables().end()) {
      removed = std::move(it->second);
      GlobalLdiTables().erase(it);
    }
  }
  ks.object_table().UnregisterGuestObject(xboxkrnl_ldi_anchor_key);
  if (removed != nullptr) {
    removed->Clear();
  }
}

// Ordinal 0x00B5 (181):
//   int LDIResetDecompression(LDI_HANDLE hmd)
void LDIResetDecompression(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::shared_ptr<LdiKernelTable> table = FindLdiTable(ks);
  if (table == nullptr || handle == 0U) {
    ReturnU32(ctx, ldi_error_invalid_context);
    return;
  }

  std::shared_ptr<LdiContext> ldi_ctx;
  {
    std::scoped_lock lock(table->mutex);
    if (const auto it = table->contexts.find(handle); it != table->contexts.end()) {
      ldi_ctx = it->second;
    }
  }
  if (ldi_ctx == nullptr) {
    ReturnU32(ctx, ldi_error_invalid_context);
    return;
  }
  if (!ldi_ctx->Reset()) {
    ReturnU32(ctx, ldi_error_not_enough_memory);
    return;
  }
  ReturnU32(ctx, ldi_error_no_error);
}

// Ordinal 0x00B6 (182):
//   int LDICreateDecompression(uint32_t* pcbDataBlockMax, void* pvConfiguration,
//                              PFNALLOC pfnalloc, PFNFREE pfnfree, void* pv,
//                              uint32_t* pcbSrcBufferMin, LDI_HANDLE* phmd)
void LDICreateDecompression(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t block_max_ptr = ArgGuestAddr(ctx, 0U);
  const std::uint32_t config_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t pfnalloc = ArgGuestAddr(ctx, 2U);
  const std::uint32_t pfnfree = ArgGuestAddr(ctx, 3U);
  const std::uint32_t pv = ArgGuestAddr(ctx, 4U);
  const std::uint32_t src_min_ptr = ArgGuestAddr(ctx, 5U);
  const std::uint32_t out_handle_ptr = ArgGuestAddr(ctx, 6U);
  (void)pfnalloc;
  (void)pfnfree;
  (void)pv;

  if (mem == nullptr || !mem->IsInitialized() || out_handle_ptr == 0U ||
      !IsGuestRangeWritable(*mem, out_handle_ptr, sizeof(std::uint32_t))) {
    ReturnU32(ctx, ldi_error_bad_parameters);
    return;
  }

  std::uint32_t block_max = ldi_default_block_max;
  if (block_max_ptr != 0U) {
    if (!IsGuestRangeWritable(*mem, block_max_ptr, sizeof(std::uint32_t))) {
      ReturnU32(ctx, ldi_error_bad_parameters);
      return;
    }
    const auto requested = mem->Read<std::uint32_t>(block_max_ptr);
    if (requested != 0U) {
      block_max = requested;
    } else {
      mem->Write<std::uint32_t>(block_max_ptr, block_max);
    }
  }

  std::uint32_t window_size = 0U;
  if (config_ptr != 0U) {
    if (!IsGuestRangeReadable(*mem, config_ptr, sizeof(std::uint32_t))) {
      ReturnU32(ctx, ldi_error_bad_parameters);
      return;
    }
    window_size = mem->Read<std::uint32_t>(config_ptr);
  }
  const int window_bits = DeriveLzxWindowBits(window_size);

  if (src_min_ptr != 0U && !IsGuestRangeWritable(*mem, src_min_ptr, sizeof(std::uint32_t))) {
    ReturnU32(ctx, ldi_error_bad_parameters);
    return;
  }

  auto ldi_ctx = std::make_shared<LdiContext>(window_bits, block_max);
  if (!ldi_ctx->Initialize()) {
    ReturnU32(ctx, ldi_error_not_enough_memory);
    return;
  }

  const std::shared_ptr<LdiKernelTable> table = GetOrCreateLdiTable(ks);
  std::uint32_t handle = 0U;
  {
    std::scoped_lock lock(table->mutex);
    do {
      handle = table->next_handle++;
    } while (handle == 0U || handle == x_invalid_handle_value || table->contexts.contains(handle));
    table->contexts.emplace(handle, std::move(ldi_ctx));
  }

  if (src_min_ptr != 0U) {
    const std::uint32_t src_min =
        std::max<std::uint32_t>(block_max, ldi_default_block_max) + ldi_max_block_growth;
    mem->Write<std::uint32_t>(src_min_ptr, src_min);
  }
  mem->Write<std::uint32_t>(out_handle_ptr, handle);

  XELLO_LOG_DEBUG(base::LogCategory::kKernel,
                  "LDICreateDecompression(block_max=0x{:X}, window_size=0x{:X} -> {}b) -> "
                  "hmd=0x{:08X}",
                  block_max, window_size, window_bits, handle);
  ReturnU32(ctx, ldi_error_no_error);
}

// Ordinal 0x00B7 (183):
//   int LDIDecompress(LDI_HANDLE hmd, const void* pbSrc, uint32_t cbSrc,
//                     void* pbDst, uint32_t* pcbDst)
void LDIDecompress(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  memory::Memory* mem = ks.memory();
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::uint32_t src_ptr = ArgGuestAddr(ctx, 1U);
  const std::uint32_t src_size = ArgU32(ctx, 2U);
  const std::uint32_t dst_ptr = ArgGuestAddr(ctx, 3U);
  const std::uint32_t dst_size_ptr = ArgGuestAddr(ctx, 4U);

  if (mem == nullptr || !mem->IsInitialized() || dst_size_ptr == 0U ||
      !IsGuestRangeWritable(*mem, dst_size_ptr, sizeof(std::uint32_t))) {
    ReturnU32(ctx, ldi_error_bad_parameters);
    return;
  }

  const std::shared_ptr<LdiKernelTable> table = FindLdiTable(ks);
  std::shared_ptr<LdiContext> ldi_ctx;
  if (table != nullptr && handle != 0U) {
    std::scoped_lock lock(table->mutex);
    if (const auto it = table->contexts.find(handle); it != table->contexts.end()) {
      ldi_ctx = it->second;
    }
  }
  if (ldi_ctx == nullptr) {
    ReturnU32(ctx, ldi_error_invalid_context);
    return;
  }

  const auto dst_size = mem->Read<std::uint32_t>(dst_size_ptr);
  if (dst_size == 0U) {
    mem->Write<std::uint32_t>(dst_size_ptr, 0U);
    ReturnU32(ctx, ldi_error_no_error);
    return;
  }
  if (src_ptr == 0U || src_size == 0U || dst_ptr == 0U || src_size > ldi_max_io_bytes ||
      dst_size > ldi_max_io_bytes || !IsGuestRangeReadable(*mem, src_ptr, src_size) ||
      !IsGuestRangeWritable(*mem, dst_ptr, dst_size)) {
    ReturnU32(ctx, ldi_error_bad_parameters);
    return;
  }

  std::vector<std::uint8_t> src_buf(src_size);
  mem->CopyFromGuest(src_buf.data(), src_ptr, src_size);
  std::vector<std::uint8_t> dst_buf(dst_size, 0U);

  std::uint32_t produced = 0U;
  const std::uint32_t err = ldi_ctx->Decompress(src_buf, dst_buf, &produced);
  if (produced > 0U) {
    mem->CopyToGuest(dst_ptr, dst_buf.data(), std::min(produced, dst_size));
  }
  mem->Write<std::uint32_t>(dst_size_ptr, produced);

  if (err != ldi_error_no_error) {
    XELLO_LOG_WARN(base::LogCategory::kKernel,
                   "LDIDecompress(hmd=0x{:08X}, cbSrc={}, cbDst={}) failed err={} produced={}",
                   handle, src_size, dst_size, err, produced);
  }
  ReturnU32(ctx, err);
}

// Ordinal 0x00B8 (184):
//   int LDIDestroyDecompression(LDI_HANDLE hmd)
void LDIDestroyDecompression(KernelState& ks, cpu::ppc::PPCContext& ctx) {
  const std::uint32_t handle = ArgU32(ctx, 0U);
  const std::shared_ptr<LdiKernelTable> table = FindLdiTable(ks);
  if (table == nullptr || handle == 0U) {
    ReturnU32(ctx, ldi_error_invalid_context);
    return;
  }

  std::shared_ptr<LdiContext> removed;
  {
    std::scoped_lock lock(table->mutex);
    if (const auto it = table->contexts.find(handle); it != table->contexts.end()) {
      removed = std::move(it->second);
      table->contexts.erase(it);
    }
  }
  if (removed == nullptr) {
    ReturnU32(ctx, ldi_error_invalid_context);
    return;
  }
  removed.reset();
  ReturnU32(ctx, ldi_error_no_error);
}

// Ordinal 0x030D (781):
//   NTSTATUS PsCamDeviceRequest(void* request)
// Offline/no-camera host: report STATUS_DEVICE_NOT_CONNECTED cleanly.
void PsCamDeviceRequest(KernelState& /*ks*/, cpu::ppc::PPCContext& ctx) {
  ReturnStatus(ctx, x_status_device_not_connected);
}

}  // namespace xello::kernel::xboxkrnl
