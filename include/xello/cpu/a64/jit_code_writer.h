// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <type_traits>
#include <utility>

namespace xello::cpu::a64 {

// Centralized Apple Silicon MAP_JIT W^X write gateway and instruction-cache coherency controller.
//
// Security contract:
//  - 100% of MAP_JIT write-protection transitions (`pthread_jit_write_protect_np` in default
//    `com.apple.security.cs.allow-jit` builds, or `pthread_jit_write_with_callback_np` +
//    `PTHREAD_JIT_WRITE_ALLOW_CALLBACKS_NP` when compiled with `XELLO_USE_JIT_WRITE_ALLOWLIST`)
//    and `sys_icache_invalidate` flushes flow exclusively through this class.
//  - Never emits direct `pthread_jit_write_protect_np` calls outside `jit_code_writer.cc`.
class JitCodeWriter {
 public:
  // Re-entrant RAII guard for batched MAP_JIT write windows.
  // Nested sessions coalesce contiguous icache flush ranges into a single `sys_icache_invalidate`
  // and (in default `allow-jit` mode) a single W^X write->execute transition on outermost exit.
  class ScopedWriteSession {
   public:
    ScopedWriteSession() noexcept;
    ~ScopedWriteSession() noexcept;

    ScopedWriteSession(const ScopedWriteSession&) = delete;
    ScopedWriteSession& operator=(const ScopedWriteSession&) = delete;
    ScopedWriteSession(ScopedWriteSession&&) = delete;
    ScopedWriteSession& operator=(ScopedWriteSession&&) = delete;

    // Registers a modified code range to be invalidated before returning to execute mode.
    void RegisterFlushRange(void* start, std::size_t bytes) noexcept;

    [[nodiscard]] bool active() const noexcept { return active_; }

   private:
    void* flush_start_ = nullptr;
    std::size_t flush_bytes_ = 0U;
    bool active_ = false;
  };

  struct WriteSpan {
    void* dst = nullptr;
    const void* src = nullptr;
    std::size_t bytes = 0U;
  };

  using RawWriteCallback = int (*)(void* ctx) noexcept;

  // Queries Apple Silicon hardware per-thread MAP_JIT W^X support.
  [[nodiscard]] static bool IsSupported() noexcept;

  // True when compiled with `XELLO_USE_JIT_WRITE_ALLOWLIST` (`jit-write-allowlist` callbacks).
  [[nodiscard]] static constexpr bool IsAllowlistCompiled() noexcept {
#if defined(XELLO_USE_JIT_WRITE_ALLOWLIST)
    return true;
#else
    return false;
#endif
  }

  // Ensures the calling thread is in execute mode (`pthread_jit_write_protect_np(1)` in default
  // `allow-jit` builds when no ScopedWriteSession is active; no-op in allowlist builds where
  // threads remain permanently in execute mode outside callbacks).
  static void EnsureExecuteMode() noexcept;

  // Copies `bytes` from `src` into `MAP_JIT` destination `dst`, optionally flushing icache.
  // When called inside an active ScopedWriteSession, participates in W^X and flush coalescing.
  static bool WriteBytes(void* dst, const void* src, std::size_t bytes,
                         bool flush_icache = true) noexcept;

  // Copies a batch of `(dst, src, bytes)` spans into `MAP_JIT` inside a SINGLE W^X transition
  // (using concrete `AllowlistWriteSpansCallback` under `XELLO_USE_JIT_WRITE_ALLOWLIST` with ZERO
  // arbitrary function-pointer invocation!). When `flush_start != nullptr && flush_bytes > 0`,
  // flushes that coalesced range; otherwise flushes each written span.
  static bool WriteSpans(std::span<const WriteSpan> spans, bool flush_icache = true,
                         void* flush_start = nullptr, std::size_t flush_bytes = 0U) noexcept;

  // Writes a single 32-bit ARM64 instruction word into `MAP_JIT` destination `dst`.
  static bool WriteInstruction(std::uint32_t* dst, std::uint32_t word,
                               bool flush_icache = true) noexcept;

  // Executes a noexcept C callback inside a writable MAP_JIT window (default `allow-jit` mode
  // only; refused with -1 under `XELLO_USE_JIT_WRITE_ALLOWLIST` so arbitrary callbacks can NEVER
  // execute while MAP_JIT is writable!). Use WriteBytes / WriteInstruction / WriteSpans instead.
  static int WriteWithRawCallback(RawWriteCallback callback, void* ctx, void* flush_start = nullptr,
                                  std::size_t flush_bytes = 0U) noexcept;

  // Executes callable `fn` inside a writable MAP_JIT window and optionally flushes
  // `[flush_start, flush_start + flush_bytes)`. `fn` must not throw or longjmp.
  template <typename Fn>
  static int WriteWithCallback(Fn&& fn, void* flush_start = nullptr,
                               std::size_t flush_bytes = 0U) noexcept {
    struct CallbackState {
      Fn& fn;
    } state{fn};
    const auto trampoline = [](void* raw) noexcept -> int {
      auto* st = static_cast<CallbackState*>(raw);
      if constexpr (std::is_void_v<std::invoke_result_t<Fn&>>) {
        st->fn();
        return 0;
      } else {
        return static_cast<int>(st->fn());
      }
    };
    return WriteWithRawCallback(trampoline, &state, flush_start, flush_bytes);
  }

  // Immediately flushes instruction caches for `[start, start + bytes)`.
  static void FlushICache(void* start, std::size_t bytes) noexcept;

  // Process-wide telemetry counters for MAP_JIT W^X transitions and icache invalidations.
  [[nodiscard]] static std::uint64_t WxToggleCount() noexcept;
  [[nodiscard]] static std::uint64_t ICacheFlushCount() noexcept;

 private:
  static void QueueOrMergeFlushRange(void* start, std::size_t bytes) noexcept;
  static void DrainPendingFlushRanges() noexcept;
};

}  // namespace xello::cpu::a64
