// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_code_cache.h"

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <libkern/OSCacheControl.h>
#include <pthread.h>
#include <sys/mman.h>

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

void QueueOrMergeFlushRange(void* start, std::size_t bytes) noexcept {
  if (start == nullptr || bytes == 0U) {
    return;
  }
  auto* const begin_ptr = static_cast<std::uint8_t*>(start);
  auto* const end_ptr = begin_ptr + bytes;
  const auto begin_addr = reinterpret_cast<std::uintptr_t>(begin_ptr);
  const std::uintptr_t end_addr = begin_addr + bytes;
  for (std::size_t i = 0U; i < tls_pending_flush_count; ++i) {
    auto& r = tls_pending_flushes[i];
    const auto r_begin_addr = reinterpret_cast<std::uintptr_t>(r.begin);
    const auto r_end_addr = reinterpret_cast<std::uintptr_t>(r.end);
    if (begin_addr <= (r_end_addr + k_flush_merge_gap_bytes) &&
        end_addr + k_flush_merge_gap_bytes >= r_begin_addr) {
      if (begin_addr < r_begin_addr) {
        r.begin = begin_ptr;
      }
      if (end_addr > r_end_addr) {
        r.end = end_ptr;
      }
      return;
    }
  }
  if (tls_pending_flush_count < k_max_pending_flushes) {
    tls_pending_flushes[tls_pending_flush_count++] =
        PendingFlushRange{.begin = begin_ptr, .end = end_ptr};
  } else {
    ScopedJitWriteLock::FlushICache(start, bytes);
  }
}

void DrainPendingFlushRanges() noexcept {
  for (std::size_t i = 0U; i < tls_pending_flush_count; ++i) {
    const auto& r = tls_pending_flushes[i];
    if (r.begin != nullptr && r.end != nullptr) {
      const auto r_begin_addr = reinterpret_cast<std::uintptr_t>(r.begin);
      const auto r_end_addr = reinterpret_cast<std::uintptr_t>(r.end);
      if (r_end_addr > r_begin_addr) {
        ScopedJitWriteLock::FlushICache(r.begin,
                                        static_cast<std::size_t>(r_end_addr - r_begin_addr));
      }
    }
  }
  tls_pending_flush_count = 0U;
}

// Checks whether an ARM64 32-bit instruction is a prohibited SME SMSTART/SMSTOP or MSR SVCR.
[[nodiscard]] bool IsSmeInstruction(std::uint32_t word) noexcept {
  // MSR SVCRSM / SVCRZA / SVCRSMZA, #imm (SMSTART / SMSTOP): 0xD5034*7F (CRm bits [11:8])
  if ((word & 0xFFFFF0FFU) == 0xD503407FU) {
    return true;
  }
  // MSR SVCR, Xt: 0xD51B4240 | Rt
  if ((word & 0xFFFFFFE0U) == 0xD51B4240U) {
    return true;
  }
  return false;
}

// Checks whether an ARM64 instruction reads or writes Apple Darwin's reserved x18 register.
[[nodiscard]] bool InstructionTouchesX18(std::uint32_t word) noexcept {
  constexpr std::uint32_t k_x18 = 18U;
  const std::uint32_t op0 = (word >> 25U) & 0xFU;
  const std::uint32_t rt = word & 0x1FU;
  const std::uint32_t rn = (word >> 5U) & 0x1FU;
  const std::uint32_t rt2 = (word >> 10U) & 0x1FU;
  const std::uint32_t rm = (word >> 16U) & 0x1FU;

  // 100x: Data Processing - Immediate
  if ((op0 & 0xEU) == 0x8U) {
    const std::uint32_t op_dp = (word >> 23U) & 0x7U;
    if (rt == k_x18) {
      return true;
    }
    // ADD/SUB imm (010, 011), LOGICAL imm (100), BITFIELD (110), EXTRACT (111) read Rn
    if (op_dp == 2U || op_dp == 3U || op_dp == 4U || op_dp == 6U || op_dp == 7U) {
      if (rn == k_x18) {
        return true;
      }
      if (op_dp == 7U && rm == k_x18) {
        return true;
      }
    }
    return false;
  }

  // 101x: Branches, Exception Generation, System Instructions
  if ((op0 & 0xEU) == 0xAU) {
    // Compare and branch (CBZ/CBNZ): op0=1010, bit 30:25 = x11010
    if ((word & 0x7E000000U) == 0x34000000U) {
      return rt == k_x18;
    }
    // Test and branch (TBZ/TBNZ): bit 30:25 = x11011
    if ((word & 0x7E000000U) == 0x36000000U) {
      return rt == k_x18;
    }
    // Unconditional branch (register): BR/BLR/RET: 1101011...
    if ((word & 0xFE000000U) == 0xD6000000U) {
      return rn == k_x18;
    }
    // System instructions (1101010100...): MRS/MSR(reg)/SYS take Rt (except HINT/BARRIER/PSTATE)
    if ((word & 0xFFC00000U) == 0xD5000000U) {
      // Hints / barriers / PSTATE MSR have bits [21:19] == 000 and [18:16] == 011
      const bool is_hint_or_barrier = (word & 0xFFFFF000U) == 0xD5032000U ||
                                      (word & 0xFFFFF000U) == 0xD5033000U ||
                                      (word & 0xFFF8F01FU) == 0xD500401FU;
      if (!is_hint_or_barrier) {
        return rt == k_x18;
      }
    }
    return false;
  }

  // x1x0: Loads and Stores
  if ((op0 & 0x5U) == 0x4U) {
    const bool is_simd_fp = ((word >> 26U) & 1U) != 0U;
    // Literal loads: bits [31:27] = xx011 -> no Rn
    const bool is_literal = (word & 0x3B000000U) == 0x18000000U;
    if (!is_simd_fp && rt == k_x18) {
      return true;
    }
    if (!is_literal && rn == k_x18) {
      return true;
    }
    // Load/store pair (LDP/STP): bits [29:27] == 101
    const bool is_pair = (word & 0x3A000000U) == 0x28000000U;
    if (is_pair && !is_simd_fp && rt2 == k_x18) {
      return true;
    }
    // Atomics / exclusives / register-offset load/store have Rm in bits [20:16]
    const bool is_reg_offset = (word & 0x3B200C00U) == 0x38200800U;
    const bool is_atomic_or_excl =
        (word & 0x3F000000U) == 0x08000000U || (word & 0x3B200C00U) == 0x38200000U;
    return (is_reg_offset || is_atomic_or_excl) && rm == k_x18;
  }

  // x101: Data Processing - Register
  if ((op0 & 0x7U) == 0x5U) {
    if (rt == k_x18 || rn == k_x18) {
      return true;
    }
    // 1-source instructions (RBIT/REV/CLZ/CSSC CNT/ABS): bits [29:21] == 101101011 (0x5AC/0xDAC)
    const bool is_one_src = (word & 0x7FE00000U) == 0x5AC00000U;
    if (!is_one_src && rm == k_x18) {
      return true;
    }
    // 3-source instructions (MADD/MSUB/SMADDL/UMADDL/SMULH/UMULH): bits [28:24] == 11011
    const bool is_three_src = (word & 0x1F000000U) == 0x1B000000U;
    return is_three_src && rt2 == k_x18;
  }

  // x111: Data Processing - Scalar FP and AdvSIMD
  if ((op0 & 0x7U) == 0x7U) {
    // Scalar FP <-> GPR conversion / FMOV: bits [28:24] == 11110 and bit 21 == 1 and bits [15:10]
    // == 000000
    if ((word & 0x5F20FC00U) == 0x1E200000U) {
      const std::uint32_t opcode = (word >> 16U) & 0x7U;
      const std::uint32_t rmode = (word >> 19U) & 0x3U;
      // rmode=0, opcode=2/3 (SCVTF/UCVTF) or opcode=7 (FMOV GPR->FP): Rn is GPR
      if (rmode == 0U && (opcode == 2U || opcode == 3U || opcode == 7U)) {
        return rn == k_x18;
      }
      // FCVT*S/U or FMOV FP->GPR: Rd is GPR
      return rt == k_x18;
    }
    // AdvSIMD copy DUP (general) / INS (general): 0Q001110000 imm5 000011/000111 Rn Rd
    if ((word & 0xBFE0F400U) == 0x0E000400U) {
      const std::uint32_t op_copy = (word >> 10U) & 0x3FU;
      if (op_copy == 0x03U || op_copy == 0x07U) {  // DUP/INS from general
        return rn == k_x18;
      }
      if (op_copy == 0x0FU || op_copy == 0x0BU) {  // UMOV/SMOV to general
        return rt == k_x18;
      }
    }
    return false;
  }

  return false;
}

}  // namespace

ScopedJitWriteLock::ScopedJitWriteLock() noexcept {
  if (::pthread_jit_write_protect_supported_np() != 0) {
    if (tls_jit_write_depth == 0U) {
      ::pthread_jit_write_protect_np(0);
      g_wx_toggle_count.fetch_add(1ULL, std::memory_order_relaxed);
    }
    ++tls_jit_write_depth;
    active_ = true;
  }
}

ScopedJitWriteLock::~ScopedJitWriteLock() noexcept {
  if (active_) {
    if (flush_start_ != nullptr && flush_bytes_ > 0U) {
      QueueOrMergeFlushRange(flush_start_, flush_bytes_);
    }
    --tls_jit_write_depth;
    if (tls_jit_write_depth == 0U) {
      DrainPendingFlushRanges();
      ::pthread_jit_write_protect_np(1);
    }
  } else if (flush_start_ != nullptr && flush_bytes_ > 0U) {
    FlushICache(flush_start_, flush_bytes_);
  }
}

void ScopedJitWriteLock::RegisterFlushRange(void* start, std::size_t bytes) noexcept {
  flush_start_ = start;
  flush_bytes_ = bytes;
}

void ScopedJitWriteLock::FlushICache(void* start, std::size_t bytes) noexcept {
  if (start != nullptr && bytes > 0U) {
    ::sys_icache_invalidate(start, bytes);
    g_icache_flush_count.fetch_add(1ULL, std::memory_order_relaxed);
  }
}

std::uint64_t ScopedJitWriteLock::WxToggleCount() noexcept {
  return g_wx_toggle_count.load(std::memory_order_relaxed);
}

std::uint64_t ScopedJitWriteLock::ICacheFlushCount() noexcept {
  return g_icache_flush_count.load(std::memory_order_relaxed);
}

CodeAuditReport AuditArm64Instructions(std::span<const std::uint32_t> instructions) noexcept {
  CodeAuditReport report{};
  report.total_instructions = instructions.size();

  for (std::size_t i = 0U; i < instructions.size(); ++i) {
    const std::uint32_t word = instructions[i];

    if (IsSmeInstruction(word)) {
      if (report.first_bad_instruction == 0U) {
        report.first_bad_instruction = word;
        report.first_bad_offset = i * sizeof(std::uint32_t);
      }
      ++report.sme_instruction_count;
    }

    if (InstructionTouchesX18(word)) {
      if (report.first_bad_instruction == 0U) {
        report.first_bad_instruction = word;
        report.first_bad_offset = i * sizeof(std::uint32_t);
      }
      ++report.x18_access_count;
    }

    // BTI c / j / jc: 0xD503245F, 0xD503249F, 0xD50324DF
    if (word == 0xD50324DFU || word == 0xD503245FU || word == 0xD503249FU) {
      ++report.bti_count;
    }
    // FEAT_FRINTTS: frint32z/x, frint64z/x (0x1E284000 / 0x1E684000 / etc.)
    if ((word & 0xFFBE7C00U) == 0x1E284000U) {
      ++report.frintts_count;
    }
    // FEAT_CSSC: scalar CNT (5AC01C00/DAC01C00), ABS (5AC02000/DAC02000), and
    // SMAX/UMAX/SMIN/UMIN (1AC06000..1AC06C00 / 9AC06000..9AC06C00).
    if ((word & 0x7FFFFC00U) == 0x5AC01C00U || (word & 0x7FFFFC00U) == 0x5AC02000U ||
        (word & 0x7FE0F000U) == 0x1AC06000U) {
      ++report.cssc_count;
    }
    // DC ZVA, Xt: 0xD50B7420 | Rt
    if ((word & 0xFFFFFFE0U) == 0xD50B7420U) {
      ++report.dc_zva_count;
    }
    // FEAT_LSE: CASAL (88E0FC00/C8E0FC00), LDADDAL/LDCLRAL/LDEORAL/LDSETAL (B8E00..3 / F8E00..3),
    // and SWPAL (B8E08000/F8E08000).
    if ((word & 0xBFE0FC00U) == 0x88E0FC00U || (word & 0xBFE0CC00U) == 0xB8E00000U ||
        (word & 0xBFE0FC00U) == 0xB8E08000U) {
      ++report.lse_atomic_count;
    }
  }

  return report;
}

A64CodeCache::~A64CodeCache() {
  Shutdown();
}

bool A64CodeCache::Initialize(const A64CodeCacheConfig& config) {
  if (initialized_) {
    return true;
  }

  if (::pthread_jit_write_protect_supported_np() != 1) {
    XELLO_LOG_ERROR(base::LogCategory::kJit,
                    "pthread_jit_write_protect_supported_np() returned 0; Apple Silicon MAP_JIT "
                    "W^X support is required");
    return false;
  }

  const std::size_t clamped_size =
      std::min(std::max<std::size_t>(config.pool_size_bytes, memory::host_page_size_16k),
               max_jit_pool_bytes);
  pool_size_ = base::AlignUp(clamped_size, static_cast<std::size_t>(memory::host_page_size_16k));

  void* jit_mem = ::mmap(nullptr, pool_size_, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
  if (jit_mem == MAP_FAILED) {
    XELLO_LOG_ERROR(base::LogCategory::kJit,
                    "mmap(MAP_JIT, {} bytes) failed; verify com.apple.security.cs.allow-jit",
                    pool_size_);
    pool_size_ = 0U;
    return false;
  }

  // Ensure execution mode (1) is active by default on the calling thread.
  ::pthread_jit_write_protect_np(1);

  guest_code_base_ = config.guest_code_base;
  guest_code_size_ = config.guest_code_size;
  const auto slot_count = static_cast<std::size_t>(guest_code_size_ >> 2U);
  indirection_table_bytes_ = base::AlignUp(slot_count * sizeof(std::atomic<void*>),
                                           static_cast<std::size_t>(memory::host_page_size_16k));

  void* table_mem = ::mmap(nullptr, indirection_table_bytes_, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
  if (table_mem == MAP_FAILED) {
    XELLO_LOG_ERROR(base::LogCategory::kJit, "mmap(indirection_table, {} bytes) failed",
                    indirection_table_bytes_);
    ::munmap(jit_mem, pool_size_);
    pool_size_ = 0U;
    indirection_table_bytes_ = 0U;
    return false;
  }

  pool_base_ = static_cast<std::uint8_t*>(jit_mem);
  indirection_table_ = static_cast<std::atomic<void*>*>(table_mem);
  write_offset_.store(0U, std::memory_order_relaxed);
  committed_blocks_.store(0U, std::memory_order_relaxed);
  resolve_thunk_ = nullptr;
  committed_spans_.clear();
  page_to_guest_entries_.clear();
  entry_page_ranges_.clear();
  fallback_entries_.clear();
  smc_generation_.store(0U, std::memory_order_relaxed);
  initialized_ = true;

  XELLO_LOG_INFO(base::LogCategory::kJit,
                 "Initialized A64CodeCache: MAP_JIT={} MiB at 0x{:x}, indirection=[0x{:08x}, "
                 "+0x{:08x})",
                 pool_size_ / (1024U * 1024U), reinterpret_cast<std::uintptr_t>(pool_base_),
                 guest_code_base_, guest_code_size_);
  return true;
}

void A64CodeCache::Shutdown() {
  if (!initialized_) {
    return;
  }

  {
    std::unique_lock lock(emit_mutex_);
    committed_spans_.clear();
  }
  {
    std::unique_lock lock(page_map_mutex_);
    page_to_guest_entries_.clear();
    entry_page_ranges_.clear();
    fallback_entries_.clear();
  }

  if (indirection_table_ != nullptr && indirection_table_bytes_ > 0U) {
    ::munmap(indirection_table_, indirection_table_bytes_);
    indirection_table_ = nullptr;
    indirection_table_bytes_ = 0U;
  }
  if (pool_base_ != nullptr && pool_size_ > 0U) {
    ::munmap(pool_base_, pool_size_);
    pool_base_ = nullptr;
    pool_size_ = 0U;
  }

  write_offset_.store(0U, std::memory_order_relaxed);
  committed_blocks_.store(0U, std::memory_order_relaxed);
  resolve_thunk_ = nullptr;
  initialized_ = false;
}

void* A64CodeCache::CommitCode(std::span<const std::uint32_t> code_words) {
  if (!initialized_ || code_words.empty()) {
    return nullptr;
  }

  const std::size_t code_bytes = code_words.size() * sizeof(std::uint32_t);
  std::unique_lock lock(emit_mutex_);

  const std::size_t aligned_offset =
      base::AlignUp(write_offset_.load(std::memory_order_relaxed), std::size_t{16});
  if (aligned_offset + code_bytes > pool_size_) {
    XELLO_LOG_ERROR(base::LogCategory::kJit,
                    "A64CodeCache exhausted: requested {} bytes at offset {} / {}", code_bytes,
                    aligned_offset, pool_size_);
    return nullptr;
  }

  std::uint8_t* dst = pool_base_ + aligned_offset;
  {
    ScopedJitWriteLock write_lock;
    std::memcpy(dst, code_words.data(), code_bytes);
    write_lock.RegisterFlushRange(dst, code_bytes);
  }

  committed_spans_.push_back(CommittedSpan{
      .byte_offset = aligned_offset,
      .word_count = code_words.size(),
  });
  write_offset_.store(aligned_offset + code_bytes, std::memory_order_release);
  committed_blocks_.fetch_add(1U, std::memory_order_release);
  return dst;
}

std::vector<void*> A64CodeCache::CommitCodeBatch(
    std::span<const std::span<const std::uint32_t>> code_blocks) {
  std::vector<void*> results;
  if (!initialized_ || code_blocks.empty()) {
    return results;
  }

  std::unique_lock lock(emit_mutex_);
  std::size_t cursor = write_offset_.load(std::memory_order_relaxed);
  const std::size_t first_offset = base::AlignUp(cursor, std::size_t{16});

  std::vector<std::size_t> offsets;
  offsets.reserve(code_blocks.size());
  std::size_t non_empty_count = 0U;

  for (const auto& block : code_blocks) {
    if (block.empty()) {
      offsets.push_back(std::size_t{0});
      continue;
    }
    const std::size_t aligned = base::AlignUp(cursor, std::size_t{16});
    const std::size_t bytes = block.size() * sizeof(std::uint32_t);
    if (bytes > pool_size_ || aligned > pool_size_ - bytes) {
      XELLO_LOG_ERROR(base::LogCategory::kJit,
                      "A64CodeCache exhausted during CommitCodeBatch ({} blocks, cursor={}/{})",
                      code_blocks.size(), aligned, pool_size_);
      return {};
    }
    offsets.push_back(aligned);
    cursor = aligned + bytes;
    ++non_empty_count;
  }

  results.resize(code_blocks.size(), nullptr);
  if (non_empty_count == 0U) {
    return results;
  }

  {
    ScopedJitWriteLock write_lock;
    for (std::size_t i = 0U; i < code_blocks.size(); ++i) {
      if (code_blocks[i].empty()) {
        continue;
      }
      std::uint8_t* dst = pool_base_ + offsets[i];
      std::memcpy(dst, code_blocks[i].data(), code_blocks[i].size() * sizeof(std::uint32_t));
      results[i] = dst;
    }
    write_lock.RegisterFlushRange(pool_base_ + first_offset, cursor - first_offset);
  }

  for (std::size_t i = 0U; i < code_blocks.size(); ++i) {
    if (!code_blocks[i].empty()) {
      committed_spans_.push_back(CommittedSpan{
          .byte_offset = offsets[i],
          .word_count = code_blocks[i].size(),
      });
    }
  }
  write_offset_.store(cursor, std::memory_order_release);
  committed_blocks_.fetch_add(non_empty_count, std::memory_order_release);
  return results;
}

void A64CodeCache::SetResolveThunk(void* thunk_ptr) noexcept {
  resolve_thunk_ = thunk_ptr;
}

void A64CodeCache::RegisterGuestEntryLocked(std::uint32_t guest_addr, std::uint32_t effective_size,
                                            std::uint32_t first_page, std::uint32_t last_page,
                                            void* host_code,
                                            memory::ShadowPageTable* shadow_table) {
  // If guest_addr was previously registered with a different page span, clean old sibling pages.
  if (const auto prev_it = entry_page_ranges_.find(guest_addr);
      prev_it != entry_page_ranges_.end()) {
    const GuestPageRange prev = prev_it->second;
    if (prev.first_page != first_page || prev.last_page != last_page) {
      for (std::uint32_t page = prev.first_page; page <= prev.last_page; ++page) {
        if (page >= first_page && page <= last_page) {
          continue;
        }
        if (const auto pit = page_to_guest_entries_.find(page);
            pit != page_to_guest_entries_.end()) {
          std::erase(pit->second, guest_addr);
          if (pit->second.empty()) {
            page_to_guest_entries_.erase(pit);
          }
        }
      }
    }
  }

  entry_page_ranges_[guest_addr] = GuestPageRange{.first_page = first_page, .last_page = last_page};
  for (std::uint32_t page = first_page; page <= last_page; ++page) {
    auto& entries = page_to_guest_entries_[page];
    if (std::ranges::find(entries, guest_addr) == entries.end()) {
      entries.push_back(guest_addr);
    }
  }

  if (IsInIndirectionRange(guest_addr)) {
    indirection_table_[IndirectionSlotIndex(guest_addr)].store(host_code,
                                                               std::memory_order_release);
  } else {
    fallback_entries_[guest_addr] = host_code;
  }

  if (shadow_table != nullptr) {
    shadow_table->MarkTranslatedCode(guest_addr, effective_size);
  }
}

void A64CodeCache::RegisterGuestEntry(std::uint32_t guest_addr, std::uint32_t guest_size,
                                      void* host_code, memory::ShadowPageTable* shadow_table) {
  if (!initialized_ || host_code == nullptr) {
    return;
  }

  const std::uint32_t effective_size = guest_size > 0U ? guest_size : 4U;
  const std::uint32_t first_page = guest_addr >> memory::guest_page_shift_4k;
  const std::uint64_t end_addr = std::min<std::uint64_t>(
      static_cast<std::uint64_t>(guest_addr) + effective_size, 0x1'0000'0000ULL);
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);

  // Hold page_map_mutex_ across BOTH page tracking and indirection-table publication so a
  // concurrent InvalidateGuestRange cannot miss the new function or have its resolve_thunk_
  // store overwritten by a racing host_code store (C-14).
  std::unique_lock lock(page_map_mutex_);
  RegisterGuestEntryLocked(guest_addr, effective_size, first_page, last_page, host_code,
                           shadow_table);
}

bool A64CodeCache::TryRegisterGuestEntry(std::uint32_t guest_addr, std::uint32_t guest_size,
                                         void* host_code, std::uint64_t expected_smc_generation,
                                         memory::ShadowPageTable* shadow_table) {
  if (!initialized_ || host_code == nullptr) {
    return false;
  }

  const std::uint32_t effective_size = guest_size > 0U ? guest_size : 4U;
  const std::uint32_t first_page = guest_addr >> memory::guest_page_shift_4k;
  const std::uint64_t end_addr = std::min<std::uint64_t>(
      static_cast<std::uint64_t>(guest_addr) + effective_size, 0x1'0000'0000ULL);
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);

  std::unique_lock lock(page_map_mutex_);
  if (smc_generation_.load(std::memory_order_acquire) != expected_smc_generation) {
    return false;
  }
  RegisterGuestEntryLocked(guest_addr, effective_size, first_page, last_page, host_code,
                           shadow_table);
  return true;
}

void* A64CodeCache::LookupCompiledEntry(std::uint32_t guest_addr) const noexcept {
  if (!initialized_) {
    return nullptr;
  }
  if (IsInIndirectionRange(guest_addr)) {
    void* entry =
        indirection_table_[IndirectionSlotIndex(guest_addr)].load(std::memory_order_acquire);
    return (entry != nullptr && entry != resolve_thunk_) ? entry : nullptr;
  }
  std::shared_lock lock(page_map_mutex_);
  const auto it = fallback_entries_.find(guest_addr);
  if (it != fallback_entries_.end() && it->second != resolve_thunk_) {
    return it->second;
  }
  return nullptr;
}

void* A64CodeCache::GetIndirectionEntry(std::uint32_t guest_addr) const noexcept {
  if (!initialized_) {
    return nullptr;
  }
  void* compiled = LookupCompiledEntry(guest_addr);
  return compiled != nullptr ? compiled : resolve_thunk_;
}

std::size_t A64CodeCache::InvalidateGuestRange(std::uint32_t guest_addr, std::uint32_t size,
                                               memory::ShadowPageTable* shadow_table) {
  if (!initialized_ || size == 0U) {
    return 0U;
  }

  const std::uint32_t first_page = guest_addr >> memory::guest_page_shift_4k;
  const std::uint64_t end_addr =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + size, 0x1'0000'0000ULL);
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);

  std::unordered_set<std::uint32_t> affected_entries;
  std::vector<std::uint32_t> emptied_sibling_pages;
  {
    std::unique_lock lock(page_map_mutex_);
    smc_generation_.fetch_add(1U, std::memory_order_acq_rel);
    for (std::uint32_t page = first_page; page <= last_page; ++page) {
      const auto it = page_to_guest_entries_.find(page);
      if (it == page_to_guest_entries_.end()) {
        continue;
      }
      for (const std::uint32_t entry_addr : it->second) {
        affected_entries.insert(entry_addr);
      }
      page_to_guest_entries_.erase(it);
    }

    for (const std::uint32_t entry_addr : affected_entries) {
      // Remove multi-page function from any sibling pages outside [first_page, last_page].
      if (const auto range_it = entry_page_ranges_.find(entry_addr);
          range_it != entry_page_ranges_.end()) {
        const GuestPageRange range = range_it->second;
        for (std::uint32_t page = range.first_page; page <= range.last_page; ++page) {
          if (page >= first_page && page <= last_page) {
            continue;
          }
          if (const auto pit = page_to_guest_entries_.find(page);
              pit != page_to_guest_entries_.end()) {
            std::erase(pit->second, entry_addr);
            if (pit->second.empty()) {
              page_to_guest_entries_.erase(pit);
              emptied_sibling_pages.push_back(page);
            }
          }
        }
        entry_page_ranges_.erase(range_it);
      }

      if (IsInIndirectionRange(entry_addr)) {
        indirection_table_[IndirectionSlotIndex(entry_addr)].store(resolve_thunk_,
                                                                   std::memory_order_release);
      } else {
        fallback_entries_.erase(entry_addr);
      }
    }

    if (shadow_table != nullptr) {
      const std::uint32_t aligned_base = first_page << memory::guest_page_shift_4k;
      const std::uint32_t aligned_size = (last_page - first_page + 1U)
                                         << memory::guest_page_shift_4k;
      shadow_table->ClearTranslatedCode(aligned_base, aligned_size);
      for (const std::uint32_t sibling_page : emptied_sibling_pages) {
        shadow_table->ClearTranslatedCode(sibling_page << memory::guest_page_shift_4k,
                                          memory::guest_page_size_4k);
      }
    }
  }

  return affected_entries.size();
}

std::size_t A64CodeCache::ResetHostRangeToResolve(std::uintptr_t host_begin,
                                                  std::uintptr_t host_end) noexcept {
  if (!initialized_ || host_begin >= host_end) {
    return 0U;
  }

  std::size_t reset_count = 0U;
  std::unique_lock lock(page_map_mutex_);
  for (auto it = entry_page_ranges_.begin(); it != entry_page_ranges_.end();) {
    const std::uint32_t guest_addr = it->first;
    const GuestPageRange range = it->second;
    bool matches = false;

    if (IsInIndirectionRange(guest_addr)) {
      const std::size_t slot = IndirectionSlotIndex(guest_addr);
      void* const cur = indirection_table_[slot].load(std::memory_order_acquire);
      const auto cur_pc = reinterpret_cast<std::uintptr_t>(cur);
      if (cur_pc >= host_begin && cur_pc < host_end) {
        indirection_table_[slot].store(resolve_thunk_, std::memory_order_release);
        matches = true;
      }
    } else {
      if (const auto fit = fallback_entries_.find(guest_addr); fit != fallback_entries_.end()) {
        const auto cur_pc = reinterpret_cast<std::uintptr_t>(fit->second);
        if (cur_pc >= host_begin && cur_pc < host_end) {
          fallback_entries_.erase(fit);
          matches = true;
        }
      }
    }

    if (matches) {
      for (std::uint32_t page = range.first_page; page <= range.last_page; ++page) {
        if (const auto pit = page_to_guest_entries_.find(page);
            pit != page_to_guest_entries_.end()) {
          std::erase(pit->second, guest_addr);
          if (pit->second.empty()) {
            page_to_guest_entries_.erase(pit);
          }
        }
      }
      it = entry_page_ranges_.erase(it);
      ++reset_count;
    } else {
      ++it;
    }
  }

  return reset_count;
}

CodeAuditReport A64CodeCache::AuditAllCommittedCode() const {
  CodeAuditReport total{};
  if (!initialized_) {
    return total;
  }

  std::unique_lock lock(emit_mutex_);
  for (const auto& span : committed_spans_) {
    const auto* words = reinterpret_cast<const std::uint32_t*>(pool_base_ + span.byte_offset);
    const CodeAuditReport part = AuditArm64Instructions(std::span{words, span.word_count});
    total.total_instructions += part.total_instructions;
    total.sme_instruction_count += part.sme_instruction_count;
    total.x18_access_count += part.x18_access_count;
    total.bti_count += part.bti_count;
    total.frintts_count += part.frintts_count;
    total.cssc_count += part.cssc_count;
    total.dc_zva_count += part.dc_zva_count;
    total.lse_atomic_count += part.lse_atomic_count;
    if (total.first_bad_instruction == 0U && part.first_bad_instruction != 0U) {
      total.first_bad_instruction = part.first_bad_instruction;
      total.first_bad_offset = span.byte_offset + part.first_bad_offset;
    }
  }
  return total;
}

}  // namespace xello::cpu::a64
