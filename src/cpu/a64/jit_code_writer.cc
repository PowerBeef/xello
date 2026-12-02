// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/jit_code_writer.h"

#include <array>
#include <atomic>
#include <cstring>
#include <libkern/OSCacheControl.h>
#include <pthread.h>

namespace xello::cpu::a64 {

namespace {

struct PendingFlushRange {
  std::uint8_t* begin = nullptr;
  std::uint8_t* end = nullptr;
};

constexpr std::size_t k_max_pending_flushes = 16U;
constexpr std::uintptr_t k_flush_merge_gap_bytes = 64U;

thread_local std::uint32_t tls_jit_write_depth = 0U;
thread_local std::array<PendingFlushRange, k_max_pending_flushes> tls_pending_flushes{};
thread_local std::size_t tls_pending_flush_count = 0U;

std::atomic<std::uint64_t> g_wx_toggle_count{0ULL};
std::atomic<std::uint64_t> g_icache_flush_count{0ULL};

#if defined(XELLO_USE_JIT_WRITE_ALLOWLIST)

thread_local bool tls_in_allowlist_callback = false;

struct AllowlistWriteBytesContext {
  void* dst = nullptr;
  const void* src = nullptr;
  std::size_t bytes = 0U;
};

struct AllowlistWriteInstructionContext {
  std::uint32_t* dst = nullptr;
  std::uint32_t word = 0U;
};

struct AllowlistWriteSpansContext {
  const JitCodeWriter::WriteSpan* spans = nullptr;
  std::size_t count = 0U;
};

struct ScopedAllowlistFlag {
  ScopedAllowlistFlag() noexcept { tls_in_allowlist_callback = true; }
  ~ScopedAllowlistFlag() noexcept { tls_in_allowlist_callback = false; }
  ScopedAllowlistFlag(const ScopedAllowlistFlag&) = delete;
  ScopedAllowlistFlag& operator=(const ScopedAllowlistFlag&) = delete;
};

int AllowlistWriteBytesCallback(void* raw_ctx) {
  const auto* ctx = static_cast<const AllowlistWriteBytesContext*>(raw_ctx);
  if (ctx == nullptr || ctx->dst == nullptr || ctx->src == nullptr || ctx->bytes == 0U) {
    return -1;
  }
  std::memcpy(ctx->dst, ctx->src, ctx->bytes);
  return 0;
}

int AllowlistWriteInstructionCallback(void* raw_ctx) {
  const auto* ctx = static_cast<const AllowlistWriteInstructionContext*>(raw_ctx);
  if (ctx == nullptr || ctx->dst == nullptr) {
    return -1;
  }
  __atomic_store_n(ctx->dst, ctx->word, __ATOMIC_RELEASE);
  return 0;
}

// [S6-CPU-06]: Concrete span-array memcpy allowlist callback — strictly copies pre-validated
// `(dst, src, bytes)` buffers with ZERO arbitrary function-pointer invocation!
int AllowlistWriteSpansCallback(void* raw_ctx) {
  const auto* ctx = static_cast<const AllowlistWriteSpansContext*>(raw_ctx);
  if (ctx == nullptr || (ctx->count > 0U && ctx->spans == nullptr)) {
    return -1;
  }
  for (std::size_t i = 0U; i < ctx->count; ++i) {
    const JitCodeWriter::WriteSpan& span = ctx->spans[i];
    if (span.bytes == 0U) {
      continue;
    }
    if (span.dst == nullptr || span.src == nullptr) {
      return -1;
    }
    std::memcpy(span.dst, span.src, span.bytes);
  }
  return 0;
}

PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP(AllowlistWriteBytesCallback, AllowlistWriteInstructionCallback,
                                     AllowlistWriteSpansCallback);

#endif  // defined(XELLO_USE_JIT_WRITE_ALLOWLIST)

}  // namespace

void JitCodeWriter::QueueOrMergeFlushRange(void* start, std::size_t bytes) noexcept {
  if (start == nullptr || bytes == 0U) {
    return;
  }
  auto* const begin_ptr = static_cast<std::uint8_t*>(start);
  auto* const end_ptr = begin_ptr + bytes;
  const auto begin_addr = reinterpret_cast<std::uintptr_t>(begin_ptr);
  const std::uintptr_t end_addr = begin_addr + bytes;
  for (std::size_t i = 0U; i < tls_pending_flush_count; ++i) {
    auto& range = tls_pending_flushes[i];
    const auto r_begin_addr = reinterpret_cast<std::uintptr_t>(range.begin);
    const auto r_end_addr = reinterpret_cast<std::uintptr_t>(range.end);
    if (begin_addr <= (r_end_addr + k_flush_merge_gap_bytes) &&
        (end_addr + k_flush_merge_gap_bytes) >= r_begin_addr) {
      if (begin_addr < r_begin_addr) {
        range.begin = begin_ptr;
      }
      if (end_addr > r_end_addr) {
        range.end = end_ptr;
      }
      return;
    }
  }
  if (tls_pending_flush_count < k_max_pending_flushes) {
    tls_pending_flushes[tls_pending_flush_count++] =
        PendingFlushRange{.begin = begin_ptr, .end = end_ptr};
  } else {
    FlushICache(start, bytes);
  }
}

void JitCodeWriter::DrainPendingFlushRanges() noexcept {
  for (std::size_t i = 0U; i < tls_pending_flush_count; ++i) {
    const auto& range = tls_pending_flushes[i];
    if (range.begin != nullptr && range.end != nullptr) {
      const auto r_begin_addr = reinterpret_cast<std::uintptr_t>(range.begin);
      const auto r_end_addr = reinterpret_cast<std::uintptr_t>(range.end);
      if (r_end_addr > r_begin_addr) {
        FlushICache(range.begin, static_cast<std::size_t>(r_end_addr - r_begin_addr));
      }
    }
  }
  tls_pending_flush_count = 0U;
}

JitCodeWriter::ScopedWriteSession::ScopedWriteSession() noexcept {
  if (!IsSupported()) {
    return;
  }
#if !defined(XELLO_USE_JIT_WRITE_ALLOWLIST)
  if (tls_jit_write_depth == 0U) {
    ::pthread_jit_write_protect_np(0);
    g_wx_toggle_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
#endif
  ++tls_jit_write_depth;
  active_ = true;
}

JitCodeWriter::ScopedWriteSession::~ScopedWriteSession() noexcept {
  if (active_) {
    if (flush_start_ != nullptr && flush_bytes_ > 0U) {
      QueueOrMergeFlushRange(flush_start_, flush_bytes_);
    }
    --tls_jit_write_depth;
    if (tls_jit_write_depth == 0U) {
      // [S7-CPU-06]: Flip W^X back to execute-only BEFORE flushing icache so the MAP_JIT page
      // is non-writable on this thread before sys_icache_invalidate publishes the code stream!
#if !defined(XELLO_USE_JIT_WRITE_ALLOWLIST)
      ::pthread_jit_write_protect_np(1);
#endif
      DrainPendingFlushRanges();
    }
  } else {
    if (flush_start_ != nullptr && flush_bytes_ > 0U) {
      QueueOrMergeFlushRange(flush_start_, flush_bytes_);
    }
    DrainPendingFlushRanges();
  }
}

void JitCodeWriter::ScopedWriteSession::RegisterFlushRange(void* start,
                                                           std::size_t bytes) noexcept {
  if (start == nullptr || bytes == 0U) {
    return;
  }
  // [S7-CPU-06]: Always queue/merge into tls_pending_flushes even when !active_ so multiple
  // RegisterFlushRange calls never overwrite and drop earlier flush ranges!
  QueueOrMergeFlushRange(start, bytes);
}

bool JitCodeWriter::IsSupported() noexcept {
  return ::pthread_jit_write_protect_supported_np() != 0;
}

void JitCodeWriter::EnsureExecuteMode() noexcept {
#if !defined(XELLO_USE_JIT_WRITE_ALLOWLIST)
  if (IsSupported() && tls_jit_write_depth == 0U) {
    ::pthread_jit_write_protect_np(1);
  }
#endif
}

bool JitCodeWriter::WriteBytes(void* dst, const void* src, std::size_t bytes,
                               bool flush_icache) noexcept {
  if (dst == nullptr || src == nullptr || bytes == 0U) {
    return false;
  }
#if defined(XELLO_USE_JIT_WRITE_ALLOWLIST)
  if (IsSupported() && !tls_in_allowlist_callback) {
    AllowlistWriteBytesContext ctx{.dst = dst, .src = src, .bytes = bytes};
    int rc = -1;
    {
      ScopedAllowlistFlag guard;
      rc = ::pthread_jit_write_with_callback_np(&AllowlistWriteBytesCallback, &ctx);
    }
    g_wx_toggle_count.fetch_add(1ULL, std::memory_order_relaxed);
    if (rc != 0) {
      return false;
    }
  } else {
    std::memcpy(dst, src, bytes);
  }
  if (flush_icache) {
    if (tls_jit_write_depth > 0U) {
      QueueOrMergeFlushRange(dst, bytes);
    } else {
      FlushICache(dst, bytes);
    }
  }
  return true;
#else
  ScopedWriteSession session;
  std::memcpy(dst, src, bytes);
  if (flush_icache) {
    session.RegisterFlushRange(dst, bytes);
  }
  return true;
#endif
}

bool JitCodeWriter::WriteSpans(std::span<const WriteSpan> spans, bool flush_icache,
                               void* flush_start, std::size_t flush_bytes) noexcept {
  if (spans.empty()) {
    return true;
  }
  bool has_non_empty = false;
  for (const WriteSpan& span : spans) {
    if (span.bytes == 0U) {
      continue;
    }
    if (span.dst == nullptr || span.src == nullptr) {
      return false;
    }
    has_non_empty = true;
  }
  if (!has_non_empty) {
    return true;
  }

#if defined(XELLO_USE_JIT_WRITE_ALLOWLIST)
  if (IsSupported() && !tls_in_allowlist_callback) {
    AllowlistWriteSpansContext ctx{.spans = spans.data(), .count = spans.size()};
    int rc = -1;
    {
      ScopedAllowlistFlag guard;
      rc = ::pthread_jit_write_with_callback_np(&AllowlistWriteSpansCallback, &ctx);
    }
    g_wx_toggle_count.fetch_add(1ULL, std::memory_order_relaxed);
    if (rc != 0) {
      return false;
    }
  } else {
    for (const WriteSpan& span : spans) {
      if (span.bytes > 0U) {
        std::memcpy(span.dst, span.src, span.bytes);
      }
    }
  }
  if (flush_icache) {
    auto flush_one = [](void* start, std::size_t len) noexcept {
      if (tls_jit_write_depth > 0U) {
        QueueOrMergeFlushRange(start, len);
      } else {
        FlushICache(start, len);
      }
    };
    if (flush_start != nullptr && flush_bytes > 0U) {
      flush_one(flush_start, flush_bytes);
    } else {
      for (const WriteSpan& span : spans) {
        if (span.bytes > 0U) {
          flush_one(span.dst, span.bytes);
        }
      }
    }
  }
  return true;
#else
  ScopedWriteSession session;
  for (const WriteSpan& span : spans) {
    if (span.bytes > 0U) {
      std::memcpy(span.dst, span.src, span.bytes);
    }
  }
  if (flush_icache) {
    if (flush_start != nullptr && flush_bytes > 0U) {
      session.RegisterFlushRange(flush_start, flush_bytes);
    } else {
      for (const WriteSpan& span : spans) {
        if (span.bytes > 0U) {
          session.RegisterFlushRange(span.dst, span.bytes);
        }
      }
    }
  }
  return true;
#endif
}

bool JitCodeWriter::WriteInstruction(std::uint32_t* dst, std::uint32_t word,
                                     bool flush_icache) noexcept {
  if (dst == nullptr) {
    return false;
  }
#if defined(XELLO_USE_JIT_WRITE_ALLOWLIST)
  if (IsSupported() && !tls_in_allowlist_callback) {
    AllowlistWriteInstructionContext ctx{.dst = dst, .word = word};
    int rc = -1;
    {
      ScopedAllowlistFlag guard;
      rc = ::pthread_jit_write_with_callback_np(&AllowlistWriteInstructionCallback, &ctx);
    }
    g_wx_toggle_count.fetch_add(1ULL, std::memory_order_relaxed);
    if (rc != 0) {
      return false;
    }
  } else {
    __atomic_store_n(dst, word, __ATOMIC_RELEASE);
  }
  if (flush_icache) {
    if (tls_jit_write_depth > 0U) {
      QueueOrMergeFlushRange(dst, sizeof(std::uint32_t));
    } else {
      FlushICache(dst, sizeof(std::uint32_t));
    }
  }
  return true;
#else
  ScopedWriteSession session;
  __atomic_store_n(dst, word, __ATOMIC_RELEASE);
  if (flush_icache) {
    session.RegisterFlushRange(dst, sizeof(std::uint32_t));
  }
  return true;
#endif
}

int JitCodeWriter::WriteWithRawCallback(RawWriteCallback callback, void* ctx, void* flush_start,
                                        std::size_t flush_bytes) noexcept {
  if (callback == nullptr) {
    return -1;
  }
#if defined(XELLO_USE_JIT_WRITE_ALLOWLIST)
  // [S6-CPU-06]: Arbitrary function-pointer callbacks are strictly forbidden under
  // `XELLO_USE_JIT_WRITE_ALLOWLIST`! Callers must use WriteBytes / WriteInstruction / WriteSpans.
  (void)ctx;
  (void)flush_start;
  (void)flush_bytes;
  return -1;
#else
  ScopedWriteSession session;
  const int rc = callback(ctx);
  if (flush_start != nullptr && flush_bytes > 0U) {
    session.RegisterFlushRange(flush_start, flush_bytes);
  }
  return rc;
#endif
}

void JitCodeWriter::FlushICache(void* start, std::size_t bytes) noexcept {
  if (start != nullptr && bytes > 0U) {
    ::sys_icache_invalidate(start, bytes);
    g_icache_flush_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
}

std::uint64_t JitCodeWriter::WxToggleCount() noexcept {
  return g_wx_toggle_count.load(std::memory_order_relaxed);
}

std::uint64_t JitCodeWriter::ICacheFlushCount() noexcept {
  return g_icache_flush_count.load(std::memory_order_relaxed);
}

}  // namespace xello::cpu::a64
