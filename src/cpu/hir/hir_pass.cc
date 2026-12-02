// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/cpu/hir/hir_pass.h"

#include "xello/base/cvar.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <vector>

namespace xello::cpu::hir {

namespace {

// Lock-free cached handle for `cpu.store_all_context_values` (M-8).
// RegisterHirCVars() registers (or re-registers after ResetForTesting) and publishes
// the active handle pointer with release semantics; CompilerOptions::FromCVars() performs
// only an acquire pointer load + relaxed bool load (zero locks / zero allocations per JIT compile).
struct CachedHirCVars {
  std::mutex reg_mutex;
  std::vector<std::unique_ptr<xello::base::CVar<bool>>> owned_handles;
  std::atomic<const xello::base::CVar<bool>*> store_all_context{nullptr};
};

[[nodiscard]] CachedHirCVars& HirCVarCache() {
  static CachedHirCVars cache;
  return cache;
}

}  // namespace

void RegisterHirCVars() {
  auto handle = xello::base::CVarRegistry::Instance().Register<bool>(
      "cpu", "store_all_context_values", false,
      "Disable HIR ContextPromotionPass so every guest context store writes directly to memory.");
  auto& cache = HirCVarCache();
  std::scoped_lock lock(cache.reg_mutex);
  auto slot = std::make_unique<xello::base::CVar<bool>>(std::move(handle));
  const xello::base::CVar<bool>* ptr = slot.get();
  cache.owned_handles.push_back(std::move(slot));
  cache.store_all_context.store(ptr, std::memory_order_release);
}

CompilerOptions CompilerOptions::FromCVars() {
  CompilerOptions opts;
  const xello::base::CVar<bool>* handle =
      HirCVarCache().store_all_context.load(std::memory_order_acquire);
  if (handle == nullptr) {
    RegisterHirCVars();
    handle = HirCVarCache().store_all_context.load(std::memory_order_acquire);
  }
  if (handle != nullptr && handle->IsValid()) {
    opts.store_all_context_values = handle->Get();
  }
  return opts;
}

void PassManager::AddDefaultPipeline(const CompilerOptions& options) {
  Clear();
  AddPass<ControlFlowAnalysisPass>();
  if (options.enable_control_flow_simplification) {
    AddPass<ControlFlowSimplificationPass>();
  }
  if (options.enable_context_promotion && !options.store_all_context_values) {
    AddPass<ContextPromotionPass>();
  }
  if (options.enable_constant_propagation) {
    AddPass<ConstantPropagationPass>();
  }
  if (options.enable_simplification) {
    AddPass<SimplificationPass>();
  }
  if (options.enable_value_reduction) {
    AddPass<ValueReductionPass>();
  }
  if (options.enable_cr_bit_folding) {
    AddPass<CrBitAndBranchFoldingPass>();
  }
  if (options.enable_dead_code_elimination) {
    AddPass<DeadCodeEliminationPass>();
  }
  if (options.enable_control_flow_simplification) {
    // Second quick CFG pass folds branches whose conditions became constant above.
    AddPass<ControlFlowSimplificationPass>();
  }
  if (options.enable_memory_sequence_combination) {
    AddPass<MemorySequenceCombinationPass>();
    if (options.enable_dead_code_elimination) {
      AddPass<DeadCodeEliminationPass>();
    }
  }
  if (options.enable_register_allocation) {
    AddPass<RegisterAllocationPass>();
  }
}

PassRunResult PassManager::Run(HIRModule& module, const CompilerOptions& options) const {
  PassRunResult result;
  for (const auto& pass : passes_) {
    const bool modified = pass->Run(module, options);
    ++result.passes_run;
    if (modified) {
      ++result.passes_modified;
    }
    if (!module.IsCfgValid()) {
      ControlFlowAnalysisPass cfa;
      cfa.Run(module, options);
    }
    if (options.validate_after_each_pass) {
      auto vr = HIRValidator::Validate(module);
      if (!vr.valid) {
        result.ok = false;
        result.failed_pass = pass->Name();
        result.validation_failure = std::move(vr);
        return result;
      }
    }
  }
  return result;
}

PassRunResult PassManager::RunDefaultPipeline(HIRModule& module, const CompilerOptions& options) {
  PassManager pm;
  pm.AddDefaultPipeline(options);
  return pm.Run(module, options);
}

}  // namespace xello::cpu::hir
