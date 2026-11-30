// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/cpu/hir/hir_builder.h"
#include "xmetal/cpu/hir/hir_pass.h"
#include "xmetal/cpu/ppc/ppc_cfg.h"
#include "xmetal/memory/memory.h"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace xmetal::cpu::ppc {

// Configuration for Xenon PPC64 + VMX128 -> SSA HIR translation.
struct PpcFrontendOptions {
  // Run hir::PassManager::RunDefaultPipeline() after emission.
  bool optimize = true;
  // Run hir::HIRValidator::Validate() after emission (and after optimization when optimize=true).
  bool validate_hir = true;
  // Mirrors --store_all_context_values (disables ContextPromotionPass dead-store stripping).
  bool store_all_context_values = false;
  // Emit disassembled PPC instruction comments into HIR for debugging/tracing.
  bool enable_trace = false;
  // CFG scanner tuning for TranslateFunction().
  PpcScanOptions scan_options{};
};

// Result summary returned by PpcFrontend translation entry points.
struct PpcTranslateResult {
  bool ok = false;
  std::uint32_t entry_address = 0U;
  std::uint32_t instruction_count = 0U;
  std::uint32_t block_count = 0U;
  std::vector<std::uint32_t> unimplemented_opcodes;
  std::string error;
};

// Xenon PowerPC 64-bit + VMX128 -> SSA HIR frontend translator.
class PpcFrontend {
 public:
  // Scans the guest function at `[start_addr, end_addr)` via ScanFunction(), lowers every
  // reachable basic block and instruction into `builder`, validates the emitted SSA HIR (when
  // `options.validate_hir` is true), and optionally runs the default HIR optimization pipeline
  // with `r1`/`r2`/`r13` registered as known-low-VA context offsets.
  [[nodiscard]] static PpcTranslateResult TranslateFunction(const memory::Memory& memory,
                                                            std::uint32_t start_addr,
                                                            std::uint32_t end_addr,
                                                            hir::HIRBuilder& builder,
                                                            const PpcFrontendOptions& options = {});

  // Translates a contiguous slice of host-order 32-bit PowerPC instruction words (the same format
  // accepted by DecodeInstruction() and returned by Memory::Read<std::uint32_t>()) rooted at
  // `base_pc`. Builds an intra-slice CFG, lowers all reachable instructions into `builder`,
  // terminates fall-off-the-end slices cleanly, and validates/optimizes per `options`.
  [[nodiscard]] static PpcTranslateResult TranslateInstructionSlice(
      std::span<const std::uint32_t> be_instructions, std::uint32_t base_pc,
      hir::HIRBuilder& builder, const PpcFrontendOptions& options = {});

  // Builds canonical hir::CompilerOptions configured for Xenon PPC64 (registering `r1` SP,
  // `r2` TOC, and `r13` KPCR/TLS as known-virtual-low context offsets).
  [[nodiscard]] static hir::CompilerOptions MakeCompilerOptions(
      const PpcFrontendOptions& options = {}) noexcept;
};

}  // namespace xmetal::cpu::ppc
