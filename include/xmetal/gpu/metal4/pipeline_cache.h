// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xmetal/gpu/common/xenos.h"
#include "xmetal/gpu/ucode/msl4_emitter.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xmetal::gpu::metal4 {

class Metal4Context;

// Result of compiling a single MSL 4.1 source string live via MTL4Compiler.
struct Msl4CompileReport {
  bool ok = false;
  double compile_ms = 0.0;
  std::vector<std::string> function_names;
  std::string error_message;
};

// Result of compiling a single Xenos shader (UCODE -> SSA IR -> MSL 4.1 -> MTL4Compiler).
struct ShaderCompileResult {
  bool ok = false;
  std::uint64_t ucode_hash = 0U;
  ShaderType shader_type = ShaderType::kVertex;
  bool cache_hit = false;
  double ucode_to_msl_ms = 0.0;
  double mtl4_compile_ms = 0.0;
  std::string entry_point_name;
  ucode::ShaderMetadata metadata{};
  std::vector<ucode::RgbVFetchBinding> rgb_vfetch_bindings;
  std::uint8_t programmable_blend_rt_mask = 0U;
  ucode::MemExportEmitInfo memexport_info{};
  bool uses_rov_edram = false;
  bool is_compute_memexport = false;
  bool is_tessellation_domain = false;
  std::string error_message;
};

// Concrete per-color-attachment specialization descriptor (pure C++23).
struct ColorAttachmentBlendKey {
  ColorRenderTargetFormat format = ColorRenderTargetFormat::k_8_8_8_8;
  ucode::EdramBlendMode edram_blend_mode = ucode::EdramBlendMode::kNone;
  bool blend_enabled = false;
  BlendFactor src_rgb = BlendFactor::kOne;
  BlendFactor dst_rgb = BlendFactor::kZero;
  BlendOp rgb_op = BlendOp::kAdd;
  BlendFactor src_alpha = BlendFactor::kOne;
  BlendFactor dst_alpha = BlendFactor::kZero;
  BlendOp alpha_op = BlendOp::kAdd;
  std::uint8_t write_mask = 0xFU;

  [[nodiscard]] constexpr bool operator==(const ColorAttachmentBlendKey&) const noexcept = default;
};

// Render pipeline lookup/specialization key (pure C++23).
struct RenderPipelineKey {
  std::uint64_t vs_hash = 0U;
  std::uint64_t ps_hash = 0U;
  std::uint8_t color_target_mask = 0x1U;
  std::uint8_t sample_count = 1U;
  bool rasterization_enabled = true;
  bool rov_edram_mode = false;
  std::array<ColorAttachmentBlendKey, 4U> attachments{};

  [[nodiscard]] constexpr bool operator==(const RenderPipelineKey&) const noexcept = default;
};

// Result returned for a render pipeline lookup/build.
struct RenderPipelineLookupResult {
  bool ok = false;
  bool cache_hit = false;
  bool is_specialized = false;
  bool specialization_scheduled = false;
  double cold_compile_ms = 0.0;
  std::uint64_t pipeline_handle = 0U;  // Opaque non-zero key identifying cached PSO
  std::string error_message;
};

// Result returned for a compute memexport pipeline lookup/build.
struct ComputePipelineLookupResult {
  bool ok = false;
  bool cache_hit = false;
  double compile_ms = 0.0;
  std::uint64_t pipeline_handle = 0U;  // Opaque non-zero key identifying cached compute PSO
  ucode::MemExportEmitInfo memexport_info{};
  std::string error_message;
};

struct PipelineCacheConfig {
  bool enable_async_specialization = true;
  bool enable_pipeline_serializer = true;
  bool enable_rgb_vfetch_texture_buffers = true;
  std::filesystem::path archive_lookup_path;
};

struct PipelineCacheStats {
  std::uint64_t compiled_shaders = 0U;
  std::uint64_t compiled_unspecialized_psos = 0U;
  std::uint64_t specialized_psos = 0U;
  std::uint64_t compiled_rov_psos = 0U;
  std::uint64_t compiled_compute_memexport_psos = 0U;
  std::uint64_t pending_specializations = 0U;
  std::uint64_t cache_hits = 0U;
  std::uint64_t compile_failures = 0U;
  double median_library_ms = 0.0;
  double p95_library_ms = 0.0;
  double median_cold_pso_ms = 0.0;
  double p95_cold_pso_ms = 0.0;
};

// Asynchronous MTL4Compiler pipeline cache implementing Metal 4.1's unspecialized-first
// flexible render pipeline strategy + background Efficiency-core specialization + MTL4Archive.
// Pure C++23 PIMPL header: zero Metal/Obj-C types leak to C++ callers.
class PipelineCache {
 public:
  struct Impl;

  PipelineCache();
  ~PipelineCache();

  PipelineCache(const PipelineCache&) = delete;
  PipelineCache& operator=(const PipelineCache&) = delete;
  PipelineCache(PipelineCache&&) = delete;
  PipelineCache& operator=(PipelineCache&&) = delete;

  [[nodiscard]] bool Initialize(Metal4Context* context, const PipelineCacheConfig& config = {});
  void Shutdown();

  [[nodiscard]] bool IsInitialized() const noexcept;

  // Compiles raw MSL 4.1 source directly through MTL4Compiler (MTLLanguageVersion4_1,
  // MTLMathModeSafe, MTLFloatingPointConversionRoundingModeToNearestEven, preserveInvariance=YES).
  [[nodiscard]] Msl4CompileReport CompileMsl4Source(std::string_view msl_source,
                                                    std::string_view label = {}) const;

  // Translates Xenos microcode -> SSA IR -> MSL 4.1 and compiles + caches the MTLLibrary via
  // MTL4Compiler. Deduplicates by ucode content hash.
  [[nodiscard]] ShaderCompileResult GetOrCompileShader(std::span<const std::uint32_t> ucode_words,
                                                       ShaderType type,
                                                       const ucode::EmitOptions& emit_options = {});

  // Registers an already-translated MSL 4.1 shader under a deterministic hash (useful for tests
  // and synthetic pipelines).
  [[nodiscard]] ShaderCompileResult RegisterMsl4Shader(std::uint64_t shader_hash, ShaderType type,
                                                       std::string_view msl_source,
                                                       std::string_view entry_point_name,
                                                       const ucode::ShaderMetadata& metadata = {});

  [[nodiscard]] bool HasShader(std::uint64_t shader_hash) const noexcept;
  [[nodiscard]] const ucode::ShaderMetadata* FindShaderMetadata(
      std::uint64_t shader_hash) const noexcept;
  [[nodiscard]] ucode::MemExportEmitInfo FindShaderMemExportInfo(
      std::uint64_t shader_hash) const noexcept;
  [[nodiscard]] std::vector<ucode::RgbVFetchBinding> FindRgbVFetchBindings(
      std::uint64_t shader_hash) const;

  // Retrieves a specialized PSO if ready, otherwise synchronously builds/returns the unspecialized
  // flexible PSO (MTLPixelFormatUnspecialized, MTL4BlendStateUnspecialized, Inherited mapping)
  // and triggers asynchronous background specialization on QOS_CLASS_UTILITY Efficiency cores.
  // Supports Tier-B Bit-Exact ROV render pipelines when key.rov_edram_mode == true.
  [[nodiscard]] RenderPipelineLookupResult GetOrCreateRenderPipeline(const RenderPipelineKey& key);

  // Builds and caches an MTLComputePipelineState for a vertex shader lowered with
  // compute_memexport_mode = true (rasterization-disabled vertex memexport via
  // MTL4ComputeCommandEncoder).
  [[nodiscard]] ComputePipelineLookupResult GetOrCreateComputeMemExportPipeline(
      std::uint64_t vs_hash);

  // Blocks until all queued background specialization tasks complete.
  void WaitForPendingSpecializations();

  // Monotonically incremented each time an async specialization finishes (allows O(1) lock-free
  // hot-path polling in Metal4GraphicsSystem::OnDraw).
  [[nodiscard]] std::uint64_t SpecializationGeneration() const noexcept;

  // Flushes captured pipeline binaries to an on-disk MTL4Archive (when serializer is enabled).
  [[nodiscard]] bool FlushArchiveToPath(const std::filesystem::path& output_path,
                                        std::string* error_out = nullptr) const;

  [[nodiscard]] PipelineCacheStats Stats() const noexcept;
  void ResetStats() noexcept;

  // Internal PIMPL accessor for sibling Obj-C++23 translation units in src/gpu/metal4/.
  [[nodiscard]] Impl* impl() noexcept { return impl_.get(); }
  [[nodiscard]] const Impl* impl() const noexcept { return impl_.get(); }

 private:
  std::unique_ptr<Impl> impl_;
};

}  // namespace xmetal::gpu::metal4
