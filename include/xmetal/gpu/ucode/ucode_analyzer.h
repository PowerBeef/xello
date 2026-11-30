// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/gpu/ucode/ucode_decoder.h"
#include "xmetal/gpu/ucode/ucode_ir.h"

#include <string>
#include <vector>

namespace xmetal::gpu::ucode {

struct AnalyzeOptions {
  bool run_optimizations = true;
};

struct AnalyzeResult {
  bool ok = false;
  ShaderModule module{};
  std::vector<std::string> warnings;
  std::string error;
};

// Alias for static shader analysis metadata computed by AnalyzeAndLiftShader.
using ShaderAnalysis = ShaderMetadata;

// Recomputes ShaderMetadata from an existing structured ShaderModule.
[[nodiscard]] ShaderMetadata AnalyzeShaderMetadata(const ShaderModule& module);

// Lifts a DecodedShader (CF + ALU + VFetch/TFetch clauses) into structured SSA Shader IR,
// optionally runs constant folding and dead-channel elimination, and computes ShaderMetadata.
[[nodiscard]] AnalyzeResult AnalyzeAndLiftShader(const DecodedShader& decoded,
                                                 AnalyzeOptions options = {});

}  // namespace xmetal::gpu::ucode
