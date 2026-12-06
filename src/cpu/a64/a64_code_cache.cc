// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/a64/a64_code_cache.h"

#include "xello/base/bit_ops.h"
#include "xello/base/logging.h"
#include "xello/cpu/a64/jit_code_writer.h"

#include <algorithm>
#include <cstring>
#include <sys/mman.h>

namespace xello::cpu::a64 {

namespace {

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

void ScopedJitWriteLock::RegisterFlushRange(void* start, std::size_t bytes) noexcept {
  session_.RegisterFlushRange(start, bytes);
}

void ScopedJitWriteLock::FlushICache(void* start, std::size_t bytes) noexcept {
  JitCodeWriter::FlushICache(start, bytes);
}

std::uint64_t ScopedJitWriteLock::WxToggleCount() noexcept {
  return JitCodeWriter::WxToggleCount();
}

std::uint64_t ScopedJitWriteLock::ICacheFlushCount() noexcept {
  return JitCodeWriter::ICacheFlushCount();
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

  if (!JitCodeWriter::IsSupported()) {
    XELLO_LOG_ERROR(base::LogCategory::kJit,
                    "JitCodeWriter::IsSupported() returned false; Apple Silicon MAP_JIT "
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

  // Ensure execution mode is active by default on the calling thread.
  JitCodeWriter::EnsureExecuteMode();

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
  active_pool_base_ = pool_base_;
  indirection_table_ = static_cast<std::atomic<void*>*>(table_mem);
  stub_end_offset_ = 0U;
  stub_span_count_ = 0U;
  write_offset_.store(0U, std::memory_order_relaxed);
  committed_blocks_.store(0U, std::memory_order_relaxed);
  cache_epoch_.store(0U, std::memory_order_relaxed);
  flush_count_.store(0U, std::memory_order_relaxed);
  resolve_thunk_ = nullptr;
  committed_spans_.clear();
  overflow_slabs_.clear();
  for (AtomicSlabRange& slot : overflow_slab_ranges_) {
    slot.begin.store(0U, std::memory_order_relaxed);
    slot.end.store(0U, std::memory_order_relaxed);
  }
  page_to_guest_entries_.clear();
  entry_page_ranges_.clear();
  fallback_entries_.clear();
  smc_history_.assign(smc_history_capacity, SmcInvalidationRecord{});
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

  std::vector<OwnedOverflowSlab> slabs_to_unmap;
  {
    std::unique_lock lock(emit_mutex_);
    committed_spans_.clear();
    for (AtomicSlabRange& slot : overflow_slab_ranges_) {
      slot.begin.store(0U, std::memory_order_release);
      slot.end.store(0U, std::memory_order_release);
    }
    slabs_to_unmap.swap(overflow_slabs_);
  }
  {
    std::unique_lock lock(page_map_mutex_);
    page_to_guest_entries_.clear();
    entry_page_ranges_.clear();
    fallback_entries_.clear();
    smc_history_.clear();
  }

  for (const OwnedOverflowSlab& slab : slabs_to_unmap) {
    if (slab.base != nullptr && slab.size > 0U) {
      ::munmap(slab.base, slab.size);
    }
  }
  if (indirection_table_ != nullptr && indirection_table_bytes_ > 0U) {
    ::munmap(indirection_table_, indirection_table_bytes_);
    indirection_table_ = nullptr;
    indirection_table_bytes_ = 0U;
  }
  if (pool_base_ != nullptr && pool_size_ > 0U) {
    ::munmap(pool_base_, pool_size_);
    pool_base_ = nullptr;
    active_pool_base_ = nullptr;
    pool_size_ = 0U;
  }

  stub_end_offset_ = 0U;
  stub_span_count_ = 0U;
  write_offset_.store(0U, std::memory_order_relaxed);
  committed_blocks_.store(0U, std::memory_order_relaxed);
  cache_epoch_.store(0U, std::memory_order_relaxed);
  flush_count_.store(0U, std::memory_order_relaxed);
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
  if (code_bytes > pool_size_ || aligned_offset > pool_size_ - code_bytes) {
    XELLO_LOG_WARN(base::LogCategory::kJit,
                   "A64CodeCache exhausted: requested {} bytes at offset {} / {}", code_bytes,
                   aligned_offset, pool_size_);
    return nullptr;
  }

  std::uint8_t* const slab_base = active_pool_base_;
  std::uint8_t* dst = slab_base + aligned_offset;
  if (!JitCodeWriter::WriteBytes(dst, code_words.data(), code_bytes, /*flush_icache=*/true)) {
    return nullptr;
  }

  committed_spans_.push_back(CommittedSpan{
      .slab_base = slab_base,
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

  std::uint8_t* const slab_base = active_pool_base_;
  std::vector<JitCodeWriter::WriteSpan> write_spans;
  write_spans.reserve(non_empty_count);
  for (std::size_t i = 0U; i < code_blocks.size(); ++i) {
    if (code_blocks[i].empty()) {
      continue;
    }
    std::uint8_t* dst = slab_base + offsets[i];
    write_spans.push_back(JitCodeWriter::WriteSpan{
        .dst = dst,
        .src = code_blocks[i].data(),
        .bytes = code_blocks[i].size() * sizeof(std::uint32_t),
    });
    results[i] = dst;
  }
  if (!JitCodeWriter::WriteSpans(write_spans, /*flush_icache=*/true, slab_base + first_offset,
                                 cursor - first_offset)) {
    return {};
  }

  for (std::size_t i = 0U; i < code_blocks.size(); ++i) {
    if (!code_blocks[i].empty()) {
      committed_spans_.push_back(CommittedSpan{
          .slab_base = slab_base,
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

bool A64CodeCache::HasRangeBeenInvalidatedSinceLocked(
    std::uint32_t range_start, std::uint64_t range_end,
    std::uint64_t expected_smc_generation) const noexcept {
  const std::uint64_t cur_gen = smc_generation_.load(std::memory_order_acquire);
  if (cur_gen == expected_smc_generation) {
    return false;
  }
  if (cur_gen < expected_smc_generation || smc_history_.empty() ||
      (cur_gen - expected_smc_generation) > smc_history_capacity) {
    return true;
  }
  for (std::uint64_t g = expected_smc_generation + 1ULL; g <= cur_gen; ++g) {
    const SmcInvalidationRecord& rec =
        smc_history_[static_cast<std::size_t>(g & (smc_history_capacity - 1U))];
    if (rec.generation != g) {
      return true;
    }
    if (static_cast<std::uint64_t>(rec.guest_start) < range_end &&
        static_cast<std::uint64_t>(range_start) < rec.guest_end) {
      return true;
    }
  }
  return false;
}

bool A64CodeCache::HasRangeBeenInvalidatedSince(
    std::uint32_t guest_addr, std::uint32_t guest_size,
    std::uint64_t expected_smc_generation) const noexcept {
  if (!initialized_) {
    return true;
  }
  const std::uint32_t effective_size = guest_size > 0U ? guest_size : 4U;
  const std::uint64_t end_addr = std::min<std::uint64_t>(
      static_cast<std::uint64_t>(guest_addr) + effective_size, 0x1'0000'0000ULL);
  std::shared_lock lock(page_map_mutex_);
  return HasRangeBeenInvalidatedSinceLocked(guest_addr, end_addr, expected_smc_generation);
}

bool A64CodeCache::TryRegisterGuestEntry(std::uint32_t guest_addr, std::uint32_t guest_size,
                                         void* host_code, std::uint64_t expected_smc_generation,
                                         memory::ShadowPageTable* shadow_table) {
  return TryRegisterGuestEntrySpan(guest_addr, guest_addr, guest_size, host_code,
                                   expected_smc_generation, shadow_table);
}

bool A64CodeCache::TryRegisterGuestEntrySpan(std::uint32_t guest_addr, std::uint32_t span_start,
                                             std::uint32_t span_size, void* host_code,
                                             std::uint64_t expected_smc_generation,
                                             memory::ShadowPageTable* shadow_table) {
  if (!initialized_ || host_code == nullptr) {
    return false;
  }

  const std::uint32_t effective_start = std::min(guest_addr, span_start);
  const std::uint64_t raw_end =
      std::max<std::uint64_t>(static_cast<std::uint64_t>(guest_addr) + 4ULL,
                              static_cast<std::uint64_t>(span_start) +
                                  static_cast<std::uint64_t>(span_size > 0U ? span_size : 4U));
  const std::uint64_t end_addr = std::min<std::uint64_t>(raw_end, 0x1'0000'0000ULL);
  const auto effective_size = static_cast<std::uint32_t>(end_addr - effective_start);
  const std::uint32_t first_page = effective_start >> memory::guest_page_shift_4k;
  const auto last_page =
      static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);

  std::unique_lock lock(page_map_mutex_);
  if (HasRangeBeenInvalidatedSinceLocked(effective_start, end_addr, expected_smc_generation)) {
    return false;
  }
  RegisterGuestEntryLocked(guest_addr, effective_size, first_page, last_page, host_code,
                           shadow_table);
  if (shadow_table != nullptr && effective_start != guest_addr) {
    shadow_table->MarkTranslatedCode(effective_start, effective_size);
  }
  return true;
}

bool A64CodeCache::TryRegisterGuestEntryBatch(std::span<const GuestEntryRegistration> entries,
                                              std::uint64_t expected_smc_generation,
                                              memory::ShadowPageTable* shadow_table) {
  if (!initialized_ || entries.empty()) {
    return false;
  }

  struct PreparedEntry {
    std::uint32_t guest_addr = 0U;
    std::uint32_t effective_start = 0U;
    std::uint64_t end_addr = 0ULL;
    std::uint32_t effective_size = 0U;
    std::uint32_t first_page = 0U;
    std::uint32_t last_page = 0U;
    void* host_code = nullptr;
    std::span<const std::uint32_t> extra_covered_pages{};
  };

  std::vector<PreparedEntry> prepared;
  prepared.reserve(entries.size());
  for (const GuestEntryRegistration& e : entries) {
    if (e.host_code == nullptr) {
      return false;
    }
    const std::uint32_t span_start = (e.span_start != 0U) ? e.span_start : e.guest_addr;
    const std::uint32_t effective_start = std::min(e.guest_addr, span_start);
    const std::uint64_t raw_end = std::max<std::uint64_t>(
        static_cast<std::uint64_t>(e.guest_addr) + 4ULL,
        static_cast<std::uint64_t>(span_start) +
            static_cast<std::uint64_t>(e.span_size > 0U ? e.span_size : 4U));
    const std::uint64_t end_addr = std::min<std::uint64_t>(raw_end, 0x1'0000'0000ULL);
    const auto effective_size = static_cast<std::uint32_t>(end_addr - effective_start);
    const std::uint32_t first_page = effective_start >> memory::guest_page_shift_4k;
    const auto last_page =
        static_cast<std::uint32_t>((end_addr - 1ULL) >> memory::guest_page_shift_4k);
    prepared.push_back(PreparedEntry{
        .guest_addr = e.guest_addr,
        .effective_start = effective_start,
        .end_addr = end_addr,
        .effective_size = effective_size,
        .first_page = first_page,
        .last_page = last_page,
        .host_code = e.host_code,
        .extra_covered_pages = e.extra_covered_pages,
    });
  }

  // [P0-AOT-02]: Single page_map_mutex_ unique_lock for atomic all-or-nothing batch validation &
  // publication so a concurrent `icbi` can NEVER leave fn[0] live with a direct BL/B into a stale
  // unregistered fn[k].
  std::unique_lock lock(page_map_mutex_);
  for (const PreparedEntry& p : prepared) {
    if (HasRangeBeenInvalidatedSinceLocked(p.effective_start, p.end_addr,
                                           expected_smc_generation)) {
      return false;
    }
    for (const std::uint32_t page : p.extra_covered_pages) {
      const std::uint32_t page_start = page << memory::guest_page_shift_4k;
      const std::uint64_t page_end =
          static_cast<std::uint64_t>(page_start) + memory::guest_page_size_4k;
      if (HasRangeBeenInvalidatedSinceLocked(page_start, page_end, expected_smc_generation)) {
        return false;
      }
    }
  }

  for (const PreparedEntry& p : prepared) {
    RegisterGuestEntryLocked(p.guest_addr, p.effective_size, p.first_page, p.last_page, p.host_code,
                             shadow_table);
    if (shadow_table != nullptr && p.effective_start != p.guest_addr) {
      shadow_table->MarkTranslatedCode(p.effective_start, p.effective_size);
    }
  }
  return true;
}

void A64CodeCache::MarkStubRegionEnd() noexcept {
  std::unique_lock lock(emit_mutex_);
  stub_end_offset_ = write_offset_.load(std::memory_order_acquire);
  stub_span_count_ = committed_spans_.size();
}

bool A64CodeCache::ContainsHostPc(std::uintptr_t host_pc) const noexcept {
  if (!initialized_ || host_pc == 0U) {
    return false;
  }
  if (host_pc >= pool_start() && host_pc < pool_end()) {
    return true;
  }
  for (const AtomicSlabRange& slot : overflow_slab_ranges_) {
    const std::uintptr_t begin = slot.begin.load(std::memory_order_acquire);
    if (begin == 0U) {
      continue;
    }
    const std::uintptr_t end = slot.end.load(std::memory_order_acquire);
    if (host_pc >= begin && host_pc < end) {
      return true;
    }
  }
  return false;
}

std::size_t A64CodeCache::ResetHostRangesLocked(
    std::span<const std::pair<std::uintptr_t, std::uintptr_t>> tier1_ranges,
    memory::ShadowPageTable* shadow_table) noexcept {
  auto in_any_range = [&](std::uintptr_t pc) noexcept -> bool {
    for (const auto& [r_begin, r_end] : tier1_ranges) {
      if (pc >= r_begin && pc < r_end) {
        return true;
      }
    }
    return false;
  };

  std::size_t reset_count = 0U;
  for (auto it = entry_page_ranges_.begin(); it != entry_page_ranges_.end();) {
    const std::uint32_t guest_addr = it->first;
    const GuestPageRange range = it->second;
    bool matches = false;

    if (IsInIndirectionRange(guest_addr)) {
      const std::size_t slot = IndirectionSlotIndex(guest_addr);
      void* const cur = indirection_table_[slot].load(std::memory_order_acquire);
      const auto cur_pc = reinterpret_cast<std::uintptr_t>(cur);
      if (in_any_range(cur_pc)) {
        indirection_table_[slot].store(resolve_thunk_, std::memory_order_release);
        matches = true;
      }
    } else {
      if (const auto fit = fallback_entries_.find(guest_addr); fit != fallback_entries_.end()) {
        const auto cur_pc = reinterpret_cast<std::uintptr_t>(fit->second);
        if (in_any_range(cur_pc)) {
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
            if (shadow_table != nullptr) {
              shadow_table->ClearTranslatedCode(page << memory::guest_page_shift_4k,
                                                memory::guest_page_size_4k);
            }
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

std::size_t A64CodeCache::FlushTier1Epoch(
    memory::ShadowPageTable* shadow_table,
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>>* out_flushed_ranges) {
  if (!initialized_) {
    return 0U;
  }

  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
  std::vector<OwnedOverflowSlab> slabs_to_unmap;
  std::size_t reset_count = 0U;
  std::uint64_t new_epoch = 0U;

  {
    // Strict lock order: emit_mutex_ before page_map_mutex_.
    std::unique_lock emit_lock(emit_mutex_);
    ranges.reserve(1U + overflow_slabs_.size());
    if (pool_start() + stub_end_offset_ < pool_end()) {
      ranges.emplace_back(pool_start() + stub_end_offset_, pool_end());
    }
    for (const OwnedOverflowSlab& slab : overflow_slabs_) {
      const auto begin = reinterpret_cast<std::uintptr_t>(slab.base);
      ranges.emplace_back(begin, begin + slab.size);
    }

    {
      std::unique_lock page_lock(page_map_mutex_);
      reset_count = ResetHostRangesLocked(ranges, shadow_table);
    }

    for (AtomicSlabRange& slot : overflow_slab_ranges_) {
      slot.begin.store(0U, std::memory_order_release);
      slot.end.store(0U, std::memory_order_release);
    }
    slabs_to_unmap.swap(overflow_slabs_);

    active_pool_base_ = pool_base_;
    committed_spans_.resize(std::min(stub_span_count_, committed_spans_.size()));
    write_offset_.store(stub_end_offset_, std::memory_order_release);
    committed_blocks_.store(committed_spans_.size(), std::memory_order_release);
    new_epoch = cache_epoch_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
    flush_count_.fetch_add(1U, std::memory_order_relaxed);
  }

  for (const OwnedOverflowSlab& slab : slabs_to_unmap) {
    if (slab.base != nullptr && slab.size > 0U) {
      ::munmap(slab.base, slab.size);
    }
  }

  if (out_flushed_ranges != nullptr) {
    *out_flushed_ranges = std::move(ranges);
  }

  XELLO_LOG_INFO(base::LogCategory::kJit,
                 "Tier-1 safe-point cache flush (epoch={}): reset {} Tier-1 entries, rewound "
                 "write_offset to {} B (reclaimed {} overflow slabs)",
                 new_epoch, reset_count, stub_end_offset_, slabs_to_unmap.size());
  return reset_count;
}

bool A64CodeCache::RotateLiveTier1Epoch(
    memory::ShadowPageTable* shadow_table,
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>>* out_flushed_ranges) {
  if (!initialized_ || pool_size_ == 0U) {
    return false;
  }

  std::vector<std::pair<std::uintptr_t, std::uintptr_t>> ranges;
  std::size_t reset_count = 0U;
  std::uint64_t new_epoch = 0U;

  {
    std::unique_lock emit_lock(emit_mutex_);
    if (overflow_slabs_.size() >= k_max_overflow_slabs) {
      XELLO_LOG_ERROR(base::LogCategory::kJit, "Tier-1 live epoch rotation cap ({} slabs) reached",
                      k_max_overflow_slabs);
      return false;
    }

    void* new_slab = ::mmap(nullptr, pool_size_, PROT_READ | PROT_WRITE | PROT_EXEC,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_JIT, -1, 0);
    if (new_slab == MAP_FAILED) {
      XELLO_LOG_ERROR(base::LogCategory::kJit,
                      "mmap(MAP_JIT, {} bytes) failed during live Tier-1 epoch rotation",
                      pool_size_);
      return false;
    }
    JitCodeWriter::EnsureExecuteMode();

    ranges.reserve(1U + overflow_slabs_.size());
    if (pool_start() + stub_end_offset_ < pool_end()) {
      ranges.emplace_back(pool_start() + stub_end_offset_, pool_end());
    }
    for (const OwnedOverflowSlab& slab : overflow_slabs_) {
      const auto begin = reinterpret_cast<std::uintptr_t>(slab.base);
      ranges.emplace_back(begin, begin + slab.size);
    }

    {
      std::unique_lock page_lock(page_map_mutex_);
      reset_count = ResetHostRangesLocked(ranges, shadow_table);
    }

    auto* const slab_ptr = static_cast<std::uint8_t*>(new_slab);
    const std::size_t slot_idx = overflow_slabs_.size();
    const auto slab_begin = reinterpret_cast<std::uintptr_t>(slab_ptr);
    overflow_slab_ranges_[slot_idx].end.store(slab_begin + pool_size_, std::memory_order_release);
    overflow_slab_ranges_[slot_idx].begin.store(slab_begin, std::memory_order_release);
    overflow_slabs_.push_back(OwnedOverflowSlab{.base = slab_ptr, .size = pool_size_});

    active_pool_base_ = slab_ptr;
    committed_spans_.resize(std::min(stub_span_count_, committed_spans_.size()));
    write_offset_.store(0U, std::memory_order_release);
    committed_blocks_.store(committed_spans_.size(), std::memory_order_release);
    new_epoch = cache_epoch_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
    flush_count_.fetch_add(1U, std::memory_order_relaxed);
  }

  if (out_flushed_ranges != nullptr) {
    *out_flushed_ranges = std::move(ranges);
  }

  XELLO_LOG_INFO(base::LogCategory::kJit,
                 "Tier-1 live epoch rotation (epoch={}): reset {} Tier-1 entries onto fresh "
                 "{} MiB MAP_JIT slab (old slabs retained until safe point)",
                 new_epoch, reset_count, pool_size_ / (1024U * 1024U));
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
    const std::uint64_t new_gen = smc_generation_.fetch_add(1U, std::memory_order_acq_rel) + 1U;
    if (!smc_history_.empty()) {
      smc_history_[static_cast<std::size_t>(new_gen & (smc_history_capacity - 1U))] =
          SmcInvalidationRecord{
              .generation = new_gen,
              .guest_start = guest_addr,
              .guest_end = end_addr,
      };
    }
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
    const std::uint8_t* const base = (span.slab_base != nullptr) ? span.slab_base : pool_base_;
    const auto* words = reinterpret_cast<const std::uint32_t*>(base + span.byte_offset);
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
