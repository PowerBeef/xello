// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/cpu/a64/a64_code_cache.h"
#include "xmetal/cpu/a64/a64_cpu_features.h"
#include "xmetal/cpu/aot/aot_format.h"
#include "xmetal/cpu/aot/cfg_profiler.h"
#include "xmetal/cpu/hir/hir_module.h"
#include "xmetal/memory/memory.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace xmetal::cpu::aot {

struct AotCompileOptions {
  // Run Tier-2 multi-pass HIR optimizations (cross-block context forwarding, dead CR/XER store
  // elimination, CR-bit folding, algebraic simplification, strength reduction, LICM).
  bool enable_tier2_hir_passes = true;
  // Promote hottest loop-carried/cross-block PPCContext GPR/FPR/VMX128 slots into dedicated
  // ARM64 registers (x24..x28, v8..v15, plus free leaf registers) across basic blocks.
  bool enable_context_register_promotion = true;
  // Fuse Compare + BranchTrue/BranchFalse into single cmp + b.<cc> / cbz / cbnz.
  bool enable_compare_branch_fusion = true;
  // Emit direct relocatable BL/B for kCall and inline-cached observed targets for kCallIndirect.
  bool devirtualize_direct_calls = true;
  // Emit hardware BRK trap instruction instead of runtime trap handler helper.
  bool use_hardware_trap_instruction = false;
  // Validate HIR after Tier-2 passes (diagnostic / test check).
  bool validate_hir = false;
  // Guest code window for indirection-table bounds checks emitted on indirect calls.
  std::uint32_t guest_code_base = a64::default_guest_code_base;
  std::uint32_t guest_code_size = a64::default_guest_code_size;
};

struct AotOptimizeStats {
  std::size_t dead_context_stores_eliminated = 0U;
  std::size_t cross_block_loads_forwarded = 0U;
  std::size_t cr_bits_folded = 0U;
  std::size_t algebraic_simplifications = 0U;
  std::size_t licm_hoisted_instructions = 0U;
  std::size_t promoted_gpr_slots = 0U;
  std::size_t promoted_vec_slots = 0U;
};

struct AotCompileResult {
  bool ok = false;
  AotCompiledFunction function;
  AotOptimizeStats optimize_stats;
  a64::CodeAuditReport audit_report;
  double compile_time_us = 0.0;
  std::string error;
};

// Tier-2 optimizing compiler lowering Xenon PPC64 + VMX128 (or pre-built HIRModule) into
// relocatable, audited ARM64 machine code with explicit relocation records.
// Completely thread-safe for concurrent execution on Apple Silicon Efficiency cores
// (QOS_CLASS_UTILITY) — never touches MAP_JIT permissions.
class AotCompiler {
 public:
  explicit AotCompiler(const a64::A64CpuFeatures& features = a64::A64CpuFeatures::DetectHost(),
                       AotCompileOptions options = {});
  ~AotCompiler() = default;

  AotCompiler(const AotCompiler&) = delete;
  AotCompiler& operator=(const AotCompiler&) = delete;

  [[nodiscard]] const a64::A64CpuFeatures& Features() const noexcept { return features_; }
  [[nodiscard]] const AotCompileOptions& Options() const noexcept { return options_; }
  void SetOptions(const AotCompileOptions& options) noexcept { options_ = options; }

  // Runs Tier-2 HIR optimizations + cross-block PPCContext promotion + relocatable ARM64
  // codegen + A64 binary audit on an HIRModule.
  [[nodiscard]] AotCompileResult CompileHIR(
      hir::HIRModule& module, std::uint32_t guest_addr, std::uint32_t guest_size = 0U,
      std::span<const ObservedIndirectSite> indirect_sites = {}) const;

  // Translates a guest PPC64/VMX128 function from guest RAM [start_addr, end_addr) and compiles
  // it with full Tier-2 optimizations into a relocatable AotCompiledFunction.
  [[nodiscard]] AotCompileResult CompileGuestFunction(
      const memory::Memory& memory, std::uint32_t start_addr, std::uint32_t end_addr = 0U,
      std::span<const ObservedIndirectSite> indirect_sites = {}) const;

  // Translates a contiguous host-order PPC instruction slice rooted at `base_pc` and compiles it
  // with full Tier-2 optimizations into a relocatable AotCompiledFunction.
  [[nodiscard]] AotCompileResult CompileInstructionSlice(
      std::span<const std::uint32_t> instructions, std::uint32_t base_pc,
      std::span<const ObservedIndirectSite> indirect_sites = {}) const;

 private:
  a64::A64CpuFeatures features_{};
  AotCompileOptions options_{};
};

}  // namespace xmetal::cpu::aot
