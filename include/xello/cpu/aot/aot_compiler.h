// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_code_cache.h"
#include "xello/cpu/a64/a64_cpu_features.h"
#include "xello/cpu/aot/aot_format.h"
#include "xello/cpu/aot/cfg_profiler.h"
#include "xello/cpu/hir/hir_module.h"
#include "xello/memory/memory.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace xello::cpu::aot {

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
  // Elide inline 0x7F MMIO branches and 656 B helper_save_area_ using VM_PROT_NONE fastmem traps.
  // Enabled automatically by AotCacheManager::Initialize when the fastmem guard & exception handler
  // are active (matching A64EmitEnv::fastmem_mmio_enabled's safe default of false).
  bool fastmem_mmio_enabled = false;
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
  std::size_t cross_call_flushes_elided = 0U;
  std::size_t cross_call_reloads_elided = 0U;
  std::size_t helper_d8_d15_saves_elided = 0U;
  std::size_t jump_tables_emitted = 0U;
  std::size_t far_stubs_emitted = 0U;
};

// Interprocedural PPCContext read/write & host-register clobber summary for a compiled Tier-2
// AOT function (CPU-OPT-8). Defaults conservatively to all-read / all-clobbered.
struct AotContextSummary {
  bool reads_all = true;
  bool clobbers_all = true;

  std::uint32_t gpr_read_mask = 0xFFFFFFFFU;
  std::uint32_t gpr_write_mask = 0xFFFFFFFFU;
  std::uint32_t fpr_read_mask = 0xFFFFFFFFU;
  std::uint32_t fpr_write_mask = 0xFFFFFFFFU;
  std::array<std::uint64_t, 2> vr_read_mask{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
  std::array<std::uint64_t, 2> vr_write_mask{0xFFFFFFFFFFFFFFFFULL, 0xFFFFFFFFFFFFFFFFULL};
  std::uint8_t cr_read_mask = 0xFFU;
  std::uint8_t cr_write_mask = 0xFFU;
  bool lr_read = true;
  bool lr_write = true;
  bool ctr_read = true;
  bool ctr_write = true;
  bool xer_read = true;
  bool xer_write = true;
  // True if this function (or any callee) may return with dynamic_blr_target_pc != 0
  // (e.g. longjmp, mtlr Target; blr, or unanalyzed callee).
  bool may_dynamic_blr = true;

  // Host NEON registers (v0..v31) potentially modified during execution of this callee:
  //   - host_q_clobber_mask: full 128-bit Q0..Q31 clobber mask
  //   - host_d_clobber_mask: low 64-bit D0..D31 clobber mask (AAPCS64 C++ helpers preserve D8..D15)
  std::uint32_t host_q_clobber_mask = 0xFFFFFFFFU;
  std::uint32_t host_d_clobber_mask = 0xFFFFFFFFU;

  [[nodiscard]] bool ReadsOffset(std::uint32_t offset, hir::TypeName type) const noexcept;
  [[nodiscard]] bool WritesOffset(std::uint32_t offset, hir::TypeName type) const noexcept;
};

struct AotCompileResult {
  bool ok = false;
  AotCompiledFunction function;
  AotOptimizeStats optimize_stats;
  a64::CodeAuditReport audit_report;
  double compile_time_us = 0.0;
  std::string error;
};

struct AotBatchFunctionInput {
  std::uint32_t start_addr = 0U;
  std::uint32_t end_addr = 0U;
  std::vector<ObservedIndirectSite> indirect_sites;
};

struct AotBatchCompileResult {
  std::vector<AotCompileResult> results;
  std::unordered_map<std::uint32_t, AotContextSummary> summaries;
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
  void SetFeatures(const a64::A64CpuFeatures& features) noexcept { features_ = features; }
  [[nodiscard]] const AotCompileOptions& Options() const noexcept { return options_; }
  void SetOptions(const AotCompileOptions& options) noexcept { options_ = options; }

  // Runs Tier-2 HIR optimizations + cross-block PPCContext promotion + relocatable ARM64
  // codegen + A64 binary audit on an HIRModule.
  [[nodiscard]] AotCompileResult CompileHIR(
      hir::HIRModule& module, std::uint32_t guest_addr, std::uint32_t guest_size = 0U,
      std::span<const ObservedIndirectSite> indirect_sites = {},
      const std::unordered_map<std::uint32_t, AotContextSummary>* callee_summaries = nullptr,
      AotContextSummary* out_summary = nullptr) const;

  // Translates a guest PPC64/VMX128 function from guest RAM [start_addr, end_addr) and compiles
  // it with full Tier-2 optimizations into a relocatable AotCompiledFunction.
  [[nodiscard]] AotCompileResult CompileGuestFunction(
      const memory::Memory& memory, std::uint32_t start_addr, std::uint32_t end_addr = 0U,
      std::span<const ObservedIndirectSite> indirect_sites = {},
      const std::unordered_map<std::uint32_t, AotContextSummary>* callee_summaries = nullptr,
      AotContextSummary* out_summary = nullptr) const;

  // Compiles a batch of guest functions with interprocedural Xbox 360 ABI PPCContext read/write
  // clobber summaries (CPU-OPT-8), skipping redundant promoted context flushes & reloads across
  // direct Tier-2 calls!
  [[nodiscard]] AotBatchCompileResult CompileGuestFunctionBatch(
      const memory::Memory& memory, std::span<const AotBatchFunctionInput> functions) const;

  // Translates a contiguous host-order PPC instruction slice rooted at `base_pc` and compiles it
  // with full Tier-2 optimizations into a relocatable AotCompiledFunction.
  [[nodiscard]] AotCompileResult CompileInstructionSlice(
      std::span<const std::uint32_t> instructions, std::uint32_t base_pc,
      std::span<const ObservedIndirectSite> indirect_sites = {}) const;

 private:
  a64::A64CpuFeatures features_{};
  AotCompileOptions options_{};
};

}  // namespace xello::cpu::aot
