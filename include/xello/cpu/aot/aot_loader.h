// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_backend.h"
#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/jit_symbol_table.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/memory/dirty_tracker.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <shared_mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace xello::cpu::aot {

// Live runtime addresses used to resolve relocations inside the warm-boot MAP_JIT load window.
struct AotRuntimeSymbols {
  void* backend_ptr = nullptr;
  void* reservation_table = nullptr;
  void* guest_to_host_thunk = nullptr;
  void* resolve_function_thunk = nullptr;

  std::uint32_t (*mmio_read32_fn)(void* backend, std::uint32_t guest_addr) noexcept = nullptr;
  void (*mmio_write32_fn)(void* backend, std::uint32_t guest_addr,
                          std::uint32_t host_value) noexcept = nullptr;
  void (*trap_dispatch_fn)(void* backend, ppc::PPCContext* ctx,
                           std::uint32_t trap_code) noexcept = nullptr;

  // Builds a complete live runtime symbol table bound to `backend` (including relocatable MMIO,
  // reservation, clock, and VMX128 helpers).
  [[nodiscard]] static AotRuntimeSymbols FromBackend(a64::A64Backend& backend) noexcept;

  // Resolves a specific AotHelperId to its live 64-bit host pointer.
  [[nodiscard]] std::uintptr_t ResolveHelper(AotHelperId helper_id) const noexcept;
};

struct AotLoadResult {
  bool ok = false;
  AotFormatStatus format_status = AotFormatStatus::kOk;
  std::size_t loaded_function_count = 0U;
  std::size_t total_code_bytes = 0U;
  std::size_t relocations_applied = 0U;
  std::size_t veneer_count = 0U;
  std::uint64_t warm_boot_wx_toggles = 0U;
  std::uint64_t gameplay_wx_toggles = 0U;
  double warm_load_ms = 0.0;
  a64::CodeAuditReport audit_report;
  std::string error;
};

// AMFI / Hardened Runtime compliant warm-boot loader for Tier-2 .xlaot archives.
//
// Security contract:
//  - NEVER calls mmap(PROT_EXEC) on .xlaot cache files and NEVER dlopen()s unsigned binaries.
//  - Allocates a single anonymous MAP_JIT arena (<= 128 MiB), writes & flushes the relocated
//    audited ARM64 image in a single JitCodeWriter W^X shot (gameplay_wx_toggles == 0), and
//    publishes entries atomically into A64CodeCache's indirection table.
//  - 4 KiB SMC invalidation clears ONLY affected functions back to Tier-1 JIT resolve_thunk_
//    without ever toggling MAP_JIT permissions.
class AotLoader {
 public:
  AotLoader() = default;
  ~AotLoader();

  AotLoader(const AotLoader&) = delete;
  AotLoader& operator=(const AotLoader&) = delete;
  AotLoader(AotLoader&&) = delete;
  AotLoader& operator=(AotLoader&&) = delete;

  // Loads, verifies, relocates, audits, and installs a .xlaot file from disk in one W^X shot.
  [[nodiscard]] AotLoadResult LoadWarmCache(
      const std::filesystem::path& path, const std::array<std::uint8_t, 32>& expected_xex_sha256,
      std::uint64_t expected_cpu_mask, const AotRuntimeSymbols& symbols,
      a64::A64CodeCache& code_cache, memory::ShadowPageTable* shadow_table = nullptr,
      a64::JitSymbolTable* symbol_table = nullptr, bool verify_xex_sha256 = true,
      bool verify_cpu_mask = true);

  // Installs an in-memory AotArchive into a fresh MAP_JIT AOT arena in one W^X shot.
  [[nodiscard]] AotLoadResult LoadArchive(const AotArchive& archive,
                                          const AotRuntimeSymbols& symbols,
                                          a64::A64CodeCache& code_cache,
                                          memory::ShadowPageTable* shadow_table = nullptr,
                                          a64::JitSymbolTable* symbol_table = nullptr);

  // Unlinks all active AOT indirection slots back to Tier-1 JIT while retaining mapped MAP_JIT
  // arena pages in `retired_arenas_` until Unload() (after all guest threads stop — S7-CPU-05.1).
  void DeactivateDispatchOnly(a64::A64CodeCache* code_cache = nullptr);

  // Unmaps the active and all retired MAP_JIT AOT arenas and clears internal tracking tables.
  // Must only be called after all guest execution threads have stopped.
  void Unload();

  // 4 KiB SMC safety: atomically clears ONLY AOT functions covering any 4 KiB guest page in
  // [guest_addr, guest_addr + size) (plus any AOT caller with a patched direct branch into them)
  // back to Tier-1 JIT resolve_thunk_ with ZERO MAP_JIT W^X toggles.
  std::size_t InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size,
                                   a64::A64CodeCache& code_cache,
                                   memory::ShadowPageTable* shadow_table = nullptr,
                                   a64::JitSymbolTable* symbol_table = nullptr);

  [[nodiscard]] bool IsLoaded() const noexcept { return arena_base_ != nullptr; }
  [[nodiscard]] void* LookupAotEntry(std::uint32_t guest_addr) const;
  [[nodiscard]] bool ContainsHostPc(std::uintptr_t host_pc) const noexcept {
    return arena_base_ != nullptr && host_pc >= arena_start() && host_pc < arena_end();
  }

  [[nodiscard]] std::uintptr_t arena_start() const noexcept {
    return reinterpret_cast<std::uintptr_t>(arena_base_);
  }
  [[nodiscard]] std::uintptr_t arena_end() const noexcept {
    return reinterpret_cast<std::uintptr_t>(arena_base_) + arena_size_;
  }
  [[nodiscard]] std::size_t arena_capacity_bytes() const noexcept { return arena_size_; }
  [[nodiscard]] std::size_t active_function_count() const;
  [[nodiscard]] std::size_t retired_arena_count() const;
  [[nodiscard]] std::uint64_t warm_boot_wx_toggles() const noexcept {
    return warm_boot_wx_toggles_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t gameplay_wx_toggles() const noexcept {
    return gameplay_wx_toggles_.load(std::memory_order_acquire);
  }
  [[nodiscard]] std::uint64_t smc_invalidations() const noexcept {
    return smc_invalidations_.load(std::memory_order_acquire);
  }
  [[nodiscard]] double last_warm_load_ms() const noexcept { return last_warm_load_ms_; }

 private:
  struct LoadedFunctionInfo {
    std::uint32_t guest_addr = 0U;
    std::uint32_t guest_size = 0U;
    void* host_code = nullptr;
    std::size_t host_code_bytes = 0U;
    std::vector<std::uint32_t> covered_pages;
    bool active = true;
  };

  struct RetiredArena {
    std::uint8_t* base = nullptr;
    std::size_t size = 0U;
  };

  std::uint8_t* arena_base_ = nullptr;
  std::size_t arena_size_ = 0U;
  std::vector<RetiredArena> retired_arenas_;
  a64::A64CodeCache* bound_code_cache_ = nullptr;
  a64::A64Backend::SmcListenerGuard smc_listener_guard_;
  double last_warm_load_ms_ = 0.0;

  std::atomic<std::uint64_t> warm_boot_wx_toggles_{0U};
  std::atomic<std::uint64_t> gameplay_wx_toggles_{0U};
  std::atomic<std::uint64_t> smc_invalidations_{0U};

  mutable std::shared_mutex state_mutex_;
  std::unordered_map<std::uint32_t, LoadedFunctionInfo> loaded_functions_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> page_to_functions_;
  std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> direct_callers_of_;
};

}  // namespace xello::cpu::aot
