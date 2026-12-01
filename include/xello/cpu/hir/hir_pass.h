// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/hir/hir_module.h"

#include <array>
#include <cstdint>
#include <memory>
#include <string_view>
#include <vector>

namespace xello::cpu::hir {

// Configuration for the HIR optimization & register allocation pipeline.
struct CompilerOptions {
  // Mirrors --store_all_context_values: when true, ContextPromotionPass is skipped
  // so every guest context store is materialized directly to guest context memory.
  bool store_all_context_values = false;

  bool enable_control_flow_simplification = true;
  bool enable_context_promotion = true;
  bool enable_constant_propagation = true;
  bool enable_simplification = true;
  bool enable_value_reduction = true;
  bool enable_cr_bit_folding = true;
  bool enable_dead_code_elimination = true;
  bool enable_memory_sequence_combination = true;
  bool enable_register_allocation = true;
  bool validate_after_each_pass = false;

  // Platform-agnostic context byte offsets guaranteed to hold virtual-low guest
  // addresses (< 0xA0000000), e.g., stack pointer or KPCR/TLS base offsets
  // configured by the frontend without introducing any PPC header dependency.
  static constexpr std::size_t max_virtual_low_context_offsets = 8U;
  std::array<std::uint32_t, max_virtual_low_context_offsets> known_virtual_low_context_offsets{};
  std::uint8_t known_virtual_low_context_offset_count = 0U;

  // Platform-agnostic 1-byte context offsets guaranteed to hold boolean {0, 1} values
  // (e.g., XER.SO / XER.OV / XER.CA) for CR-bit unpacking and branch folding.
  static constexpr std::size_t max_boolean_context_offsets = 8U;
  std::array<std::uint32_t, max_boolean_context_offsets> known_boolean_context_offsets{};
  std::uint8_t known_boolean_context_offset_count = 0U;

  // Configurable ARM64 GPR pool: default x0..x15 and x24..x28 (21 GPRs),
  // strictly excluding pinned x16..x23 (x18 platform, x19..x23 runtime bases),
  // x29 (FP), x30 (LR), and x31 (SP).
  std::uint32_t allocatable_gpr_mask = 0x1F00FFFFU;
  // Configurable NEON vector pool: full 32 registers v0..v31.
  std::uint32_t allocatable_vec_mask = 0xFFFFFFFFU;
  // Callee-saved preferences across guest/host calls.
  std::uint32_t callee_saved_gpr_mask = 0x1F000000U;  // x24..x28
  std::uint32_t callee_saved_vec_mask = 0x0000FF00U;  // v8..v15

  void AddKnownVirtualLowContextOffset(std::uint32_t byte_offset) noexcept {
    if (known_virtual_low_context_offset_count < max_virtual_low_context_offsets) {
      known_virtual_low_context_offsets[known_virtual_low_context_offset_count] = byte_offset;
      ++known_virtual_low_context_offset_count;
    }
  }

  [[nodiscard]] bool IsKnownVirtualLowContextOffset(std::uint32_t byte_offset) const noexcept {
    for (std::uint8_t i = 0U; i < known_virtual_low_context_offset_count; ++i) {
      if (known_virtual_low_context_offsets[i] == byte_offset) {
        return true;
      }
    }
    return false;
  }

  void AddKnownBooleanContextOffset(std::uint32_t byte_offset) noexcept {
    if (known_boolean_context_offset_count < max_boolean_context_offsets) {
      known_boolean_context_offsets[known_boolean_context_offset_count] = byte_offset;
      ++known_boolean_context_offset_count;
    }
  }

  [[nodiscard]] bool IsKnownBooleanContextOffset(std::uint32_t byte_offset) const noexcept {
    for (std::uint8_t i = 0U; i < known_boolean_context_offset_count; ++i) {
      if (known_boolean_context_offsets[i] == byte_offset) {
        return true;
      }
    }
    return false;
  }

  // Loads defaults and honors the `cpu.store_all_context_values` CVar if registered.
  [[nodiscard]] static CompilerOptions FromCVars();
};

// Registers optional HIR compiler CVars (`cpu.store_all_context_values`) in CVarRegistry.
void RegisterHirCVars();

// Abstract base class for every HIR analysis, transformation, or allocation pass.
class HIRPass {
 public:
  virtual ~HIRPass() = default;

  [[nodiscard]] virtual std::string_view Name() const noexcept = 0;

  // Runs the pass on `module`. Returns true if the module was modified.
  virtual bool Run(HIRModule& module, const CompilerOptions& options) = 0;
};

// 1. CFG edges, reachability, reverse post-order, immediate dominators, loop headers.
class ControlFlowAnalysisPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override { return "ControlFlowAnalysis"; }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 2. Constant branch folding, jump-to-next & trampoline removal, unreachable block pruning,
//    and single-predecessor fallthrough block merging.
class ControlFlowSimplificationPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override {
    return "ControlFlowSimplification";
  }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 3. Intra-block promotion of repeated kLoadContext/kStoreContext byte offsets to SSA values
//    and dead store elimination (skipped when options.store_all_context_values == true).
class ContextPromotionPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override { return "ContextPromotion"; }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 4. Constant folding across int/float/bitops/compares/selects/byteswaps/conversions/vectors.
class ConstantPropagationPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override { return "ConstantPropagation"; }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 5. Algebraic identities (x+0, x*1, x^x, ByteSwap(ByteSwap(x)), redundant casts/extensions).
class SimplificationPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override { return "Simplification"; }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 6. Redundant masks, truncations, chained shifts/extends, and comparison narrowing.
class ValueReductionPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override { return "ValueReduction"; }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 7. Linear-time CR-bit unpacking and boolean branch folding: traces ExtractBit(packed_cr, c)
//    back to originating 1-bit compares / SC flags, inverts single-use Xor(Compare*, 1), and
//    flips BranchTrue/False(Xor(bool_val, 1)) so DCE eliminates dead CR0 packing in Tier-1 & AOT.
class CrBitAndBranchFoldingPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override { return "CrBitAndBranchFolding"; }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 7. Iterated removal of unused side-effect-free SSA instructions.
class DeadCodeEliminationPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override { return "DeadCodeElimination"; }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 8. Late pass: fuses ByteSwap + Load/Store into kBigEndian accesses (eliding double-swaps),
//    annotates kKnownVirtualLow / kKnownPhysicalDirect address provenance, and recognizes
//    canonical short LL/SC RMW idioms into kAtomicAdd / kAtomicCompareExchange / kAtomicExchange
//    for ARM64 FEAT_LSE fast paths.
class MemorySequenceCombinationPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override {
    return "MemorySequenceCombination";
  }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

// 9. Fast linear-scan register allocator over configurable ARM64 GPR and 32-register NEON
//    pools with loop-interval extension, call-crossing preferences, vperm/TBL 2-register
//    adjacency hints, and recycled stack spill slots.
class RegisterAllocationPass final : public HIRPass {
 public:
  [[nodiscard]] std::string_view Name() const noexcept override { return "RegisterAllocation"; }
  bool Run(HIRModule& module, const CompilerOptions& options) override;
};

struct PassRunResult {
  bool ok = true;
  std::uint32_t passes_run = 0U;
  std::uint32_t passes_modified = 0U;
  std::string_view failed_pass{};
  ValidationResult validation_failure{};
};

// Configurable sequential pass pipeline runner.
class PassManager {
 public:
  PassManager() = default;

  void Clear() noexcept { passes_.clear(); }

  void AddPass(std::unique_ptr<HIRPass> pass) {
    if (pass != nullptr) {
      passes_.push_back(std::move(pass));
    }
  }

  template <typename PassT, typename... Args>
    requires std::derived_from<PassT, HIRPass>
  void AddPass(Args&&... args) {
    passes_.push_back(std::make_unique<PassT>(std::forward<Args>(args)...));
  }

  // Configures the canonical Xello Tier-1 HIR pass order respecting `options`.
  void AddDefaultPipeline(const CompilerOptions& options = {});

  [[nodiscard]] std::size_t PassCount() const noexcept { return passes_.size(); }

  [[nodiscard]] PassRunResult Run(HIRModule& module, const CompilerOptions& options = {}) const;

  // Convenience single-call helper running the default pipeline on `module`.
  [[nodiscard]] static PassRunResult RunDefaultPipeline(HIRModule& module,
                                                        const CompilerOptions& options = {});

 private:
  std::vector<std::unique_ptr<HIRPass>> passes_;
};

}  // namespace xello::cpu::hir
