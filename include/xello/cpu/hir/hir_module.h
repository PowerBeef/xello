// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/base/bit_ops.h"
#include "xello/cpu/hir/hir_block.h"
#include "xello/cpu/hir/hir_types.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace xello::cpu::hir {

// Fast bump-pointer pool allocator for trivially destructible HIR nodes.
// Reset() reuses the primary slab in O(1) with zero OS allocations so repeated
// JIT compilations stay hot in Apple Silicon L1D/L2 cache.
class HIRArena {
 public:
  static constexpr std::size_t default_chunk_size = 64U * 1024U;

  explicit HIRArena(std::size_t initial_chunk_size = default_chunk_size);
  ~HIRArena();

  HIRArena(const HIRArena&) = delete;
  HIRArena& operator=(const HIRArena&) = delete;
  HIRArena(HIRArena&& other) noexcept;
  HIRArena& operator=(HIRArena&& other) noexcept;

  // Resets allocation cursor to the start of the first chunk, retaining
  // allocated slabs for immediate reuse.
  void Reset() noexcept;

  // Releases overflow slabs beyond the primary slab.
  void ShrinkToFit() noexcept;

  [[nodiscard]] void* AllocateRaw(std::size_t bytes, std::size_t alignment) {
    const std::size_t align =
        alignment < alignof(std::max_align_t) ? alignof(std::max_align_t) : alignment;
    if (current_chunk_ < chunks_.size()) {
      auto& chunk = chunks_[current_chunk_];
      const std::size_t aligned_offset = xello::base::AlignUp(chunk.used, align);
      if (aligned_offset + bytes <= chunk.capacity) {
        chunk.used = aligned_offset + bytes;
        total_allocated_ += bytes;
        return chunk.data + aligned_offset;
      }
    }
    return AllocateSlow(bytes, align);
  }

  template <typename T, typename... Args>
    requires std::is_trivially_destructible_v<T>
  [[nodiscard]] T* Allocate(Args&&... args) {
    void* mem = AllocateRaw(sizeof(T), alignof(T));
    return ::new (mem) T(std::forward<Args>(args)...);
  }

  [[nodiscard]] const char* CopyString(std::string_view text) {
    if (text.empty()) {
      return "";
    }
    auto* buf = static_cast<char*>(AllocateRaw(text.size() + 1U, 1U));
    std::memcpy(buf, text.data(), text.size());
    buf[text.size()] = '\0';
    return buf;
  }

  [[nodiscard]] std::size_t TotalAllocatedBytes() const noexcept { return total_allocated_; }
  [[nodiscard]] std::size_t ChunkCount() const noexcept { return chunks_.size(); }

 private:
  struct Chunk {
    std::byte* data = nullptr;
    std::size_t capacity = 0U;
    std::size_t used = 0U;
    std::size_t alignment = alignof(std::max_align_t);
  };

  [[nodiscard]] void* AllocateSlow(std::size_t bytes, std::size_t alignment);
  void FreeAllChunks() noexcept;

  std::size_t default_size_ = default_chunk_size;
  std::size_t current_chunk_ = 0U;
  std::size_t total_allocated_ = 0U;
  std::vector<Chunk> chunks_;
};

// Recovered multi-way switch table metadata attached to an HIRModule (CPU-OPT-13).
// Allows Tier-1 and sparse switches to execute the O(log2 N) balanced binary search in HIR while
// Tier-2 AOT collapses dense switches into an O(1) PC-relative ARM64 jump table.
struct HIRSwitchCase {
  std::uint32_t case_value = 0U;
  HIRLabel* target_label = nullptr;
};

struct HIRSwitchTable {
  HIRInstr* root_cmp = nullptr;
  HIRLabel* default_label = nullptr;
  std::vector<HIRSwitchCase> cases;
  std::vector<HIRBlock*> interior_blocks;
};

// Self-contained SSA HIR module representing a compiled guest function or trace.
class HIRModule {
 public:
  explicit HIRModule(std::size_t arena_chunk_size = HIRArena::default_chunk_size);
  ~HIRModule() = default;

  HIRModule(const HIRModule&) = delete;
  HIRModule& operator=(const HIRModule&) = delete;
  HIRModule(HIRModule&&) noexcept = default;
  HIRModule& operator=(HIRModule&&) noexcept = default;

  void Reset() noexcept;

  [[nodiscard]] HIRArena& Arena() noexcept { return arena_; }
  [[nodiscard]] const HIRArena& Arena() const noexcept { return arena_; }

  // Arena-backed factories
  [[nodiscard]] HIRBlock* AllocBlock();
  [[nodiscard]] HIRLabel* AllocLabel(std::string_view name = {}, std::uint32_t guest_pc = 0U);
  [[nodiscard]] HIRValue* AllocValue(TypeName type);
  [[nodiscard]] HIRInstr* AllocInstr(Opcode opcode, std::uint16_t flags = 0U,
                                     std::uint32_t guest_pc = 0U);
  [[nodiscard]] HIREdge* AddEdge(HIRBlock* src, HIRBlock* dst, EdgeFlags flags);

  // Constant value factories (arena-allocated, flagged kIsConstant)
  [[nodiscard]] HIRValue* CreateConstantInt8(std::int8_t v);
  [[nodiscard]] HIRValue* CreateConstantUint8(std::uint8_t v);
  [[nodiscard]] HIRValue* CreateConstantInt16(std::int16_t v);
  [[nodiscard]] HIRValue* CreateConstantUint16(std::uint16_t v);
  [[nodiscard]] HIRValue* CreateConstantInt32(std::int32_t v);
  [[nodiscard]] HIRValue* CreateConstantUint32(std::uint32_t v);
  [[nodiscard]] HIRValue* CreateConstantInt64(std::int64_t v);
  [[nodiscard]] HIRValue* CreateConstantUint64(std::uint64_t v);
  [[nodiscard]] HIRValue* CreateConstantFloat32(float v);
  [[nodiscard]] HIRValue* CreateConstantFloat64(double v);
  [[nodiscard]] HIRValue* CreateConstantVec128(const Vec128& v);
  [[nodiscard]] HIRValue* CreateConstantZero(TypeName type);
  [[nodiscard]] HIRValue* CreateConstantInteger(TypeName type, std::uint64_t bits);

  // Block list management
  void AppendBlock(HIRBlock* block) noexcept;
  void RemoveBlock(HIRBlock* block) noexcept;
  void RenumberBlocks() noexcept;
  void ClearAllEdges() noexcept;

  // Cached CFG / RPO state maintained by ControlFlowAnalysisPass
  [[nodiscard]] bool IsCfgValid() const noexcept { return cfg_valid_; }
  void InvalidateCfg() noexcept { cfg_valid_ = false; }
  void MarkCfgValid() noexcept { cfg_valid_ = true; }
  [[nodiscard]] const std::vector<HIRBlock*>& RpoBlocks() const noexcept { return rpo_blocks_; }
  [[nodiscard]] std::vector<HIRBlock*>& MutableRpoBlocks() noexcept { return rpo_blocks_; }

  // Multi-way switch table descriptors (CPU-OPT-13)
  void AddSwitchTable(HIRSwitchTable table) { switch_tables_.push_back(std::move(table)); }
  [[nodiscard]] const std::vector<HIRSwitchTable>& SwitchTables() const noexcept {
    return switch_tables_;
  }
  [[nodiscard]] std::vector<HIRSwitchTable>& MutableSwitchTables() noexcept {
    return switch_tables_;
  }

  // Metadata accessors
  [[nodiscard]] HIRBlock* EntryBlock() const noexcept { return block_head_; }
  [[nodiscard]] HIRBlock* LastBlock() const noexcept { return block_tail_; }
  [[nodiscard]] std::uint32_t BlockCount() const noexcept { return block_count_; }
  [[nodiscard]] std::uint32_t ValueCount() const noexcept { return next_value_ordinal_; }
  [[nodiscard]] std::uint32_t LabelCount() const noexcept { return next_label_id_; }

  [[nodiscard]] std::uint32_t GuestStartPc() const noexcept { return guest_start_pc_; }
  [[nodiscard]] std::uint32_t GuestEndPc() const noexcept { return guest_end_pc_; }
  void SetGuestRange(std::uint32_t start_pc, std::uint32_t end_pc) noexcept {
    guest_start_pc_ = start_pc;
    guest_end_pc_ = end_pc;
  }

  [[nodiscard]] std::string_view Name() const noexcept { return name_ != nullptr ? name_ : ""; }
  void SetName(std::string_view name) { name_ = arena_.CopyString(name); }

  // Register allocation summary populated by RegisterAllocationPass
  [[nodiscard]] std::uint32_t SpillSlotCount() const noexcept { return spill_slot_count_; }
  [[nodiscard]] std::uint32_t UsedGprMask() const noexcept { return used_gpr_mask_; }
  [[nodiscard]] std::uint32_t UsedVecMask() const noexcept { return used_vec_mask_; }
  [[nodiscard]] bool HasRegisterAllocation() const noexcept { return has_regalloc_; }

  void SetRegisterAllocationInfo(std::uint32_t spill_slots, std::uint32_t gpr_mask,
                                 std::uint32_t vec_mask) noexcept {
    spill_slot_count_ = spill_slots;
    used_gpr_mask_ = gpr_mask;
    used_vec_mask_ = vec_mask;
    has_regalloc_ = true;
  }

  void ClearRegisterAllocationInfo() noexcept {
    spill_slot_count_ = 0U;
    used_gpr_mask_ = 0U;
    used_vec_mask_ = 0U;
    has_regalloc_ = false;
  }

  // Counts total live instructions across all blocks in the module.
  [[nodiscard]] std::size_t InstructionCount() const noexcept;

  // Produces a deterministic human-readable textual IR listing.
  [[nodiscard]] std::string Dump() const;

 private:
  HIRArena arena_;
  const char* name_ = nullptr;
  std::uint32_t guest_start_pc_ = 0U;
  std::uint32_t guest_end_pc_ = 0U;

  HIRBlock* block_head_ = nullptr;
  HIRBlock* block_tail_ = nullptr;
  std::uint32_t block_count_ = 0U;
  std::uint32_t next_value_ordinal_ = 0U;
  std::uint32_t next_label_id_ = 0U;

  std::uint32_t spill_slot_count_ = 0U;
  std::uint32_t used_gpr_mask_ = 0U;
  std::uint32_t used_vec_mask_ = 0U;
  bool has_regalloc_ = false;
  bool cfg_valid_ = false;
  std::vector<HIRBlock*> rpo_blocks_;
  std::vector<HIRSwitchTable> switch_tables_;
};

struct ValidationOptions {
  // When true, every reachable exit block with no successor must end in a
  // terminator instruction (kReturn, kBranch, kTrap, or kCall with kNoReturn).
  bool require_exit_terminator = true;
};

struct ValidationResult {
  bool valid = true;
  std::vector<std::string> errors;

  void AddError(std::string message) {
    valid = false;
    errors.push_back(std::move(message));
  }
};

// Structural SSA validator verifying list integrity, operand/result typing,
// terminator discipline, label ownership, use-def symmetry, and SSA dominance.
class HIRValidator {
 public:
  [[nodiscard]] static ValidationResult Validate(const HIRModule& module,
                                                 const ValidationOptions& options = {});
};

}  // namespace xello::cpu::hir
