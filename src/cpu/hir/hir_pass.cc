// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/cpu/hir/hir_pass.h"

#include "xmetal/base/cvar.h"

namespace xmetal::cpu::hir {

namespace {

constexpr std::string_view k_store_all_context_cvar = "cpu.store_all_context_values";

}  // namespace

void RegisterHirCVars() {
  auto& registry = xmetal::base::CVarRegistry::Instance();
  if (!registry.Find(k_store_all_context_cvar).has_value()) {
    (void)registry.Register<bool>(
        "cpu", "store_all_context_values", false,
        "Disable HIR ContextPromotionPass so every guest context store writes directly to memory.");
  }
}

CompilerOptions CompilerOptions::FromCVars() {
  CompilerOptions opts;
  const auto val = xmetal::base::CVarRegistry::Instance().Get<bool>(k_store_all_context_cvar);
  if (val.has_value()) {
    opts.store_all_context_values = *val;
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

}  // namespace xmetal::cpu::hir
