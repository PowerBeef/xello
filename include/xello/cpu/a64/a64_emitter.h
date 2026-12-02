// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/cpu/a64/a64_hir_lowerer.h"

namespace xello::cpu::a64 {

// Reusable Apple Silicon Tier-1 ARM64 JIT emitter built over the unified
// A64HirInstructionLowerer<Tier1RelocPolicy>, writing into a pre-allocated scratch code buffer
// (zero per-function mmap/mprotect syscalls) prior to batched MAP_JIT commit.
class A64Emitter : public A64HirInstructionLowerer<Tier1RelocPolicy> {
 public:
  explicit A64Emitter(const A64CpuFeatures& features = A64CpuFeatures::DetectHost(),
                      std::size_t initial_buffer_bytes = default_buffer_bytes);
  ~A64Emitter() = default;

  A64Emitter(const A64Emitter&) = delete;
  A64Emitter& operator=(const A64Emitter&) = delete;

  void SetRuntimeEnv(const A64RuntimeEnv& env) noexcept;
  [[nodiscard]] const A64RuntimeEnv& RuntimeEnv() const noexcept { return Policy().RuntimeEnv(); }
  [[nodiscard]] bool CanUseFastmemMmio() const noexcept { return Policy().CanUseFastmemMmio(); }

  // Thunk generators (each emits into scratch buffer and commits into code_cache).
  [[nodiscard]] void* EmitHostToGuestThunk(A64CodeCache& cache);
  [[nodiscard]] void* EmitGuestToHostThunk(A64CodeCache& cache);
  [[nodiscard]] void* EmitResolveFunctionThunk(A64CodeCache& cache);

  // Lowers an entire HIRModule (with register allocation already populated) into ARM64 machine
  // words in the emitter's scratch buffer.
  [[nodiscard]] A64EmitOutput EmitModule(const hir::HIRModule& module);
};

}  // namespace xello::cpu::a64
