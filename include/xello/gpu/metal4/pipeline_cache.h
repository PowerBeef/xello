// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "xello/gpu/common/xenos.h"
#include "xello/gpu/ucode/msl4_emitter.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace xello::gpu::metal4 {

class Metal4Context;
struct Metal4HardwareCapabilities;

// =============================================================================
// Phase 8 Wave 8A: Persistent Metal 4.1 Shader Archive Helpers & CVars (Pure C++23)
// =============================================================================

// Registers persistent shader cache & compiler CVars in CVarRegistry::Instance() (idempotent):
//   - gpu.shader_cache_enabled (bool, default true)
//   - gpu.shader_cache_dir     (string, default "" -> ~/Library/Caches/com.xello.emulator/shaders)
//   - gpu.compiler_threads     (uint64_t, default 2, clamped [1, 8])
void RegisterShaderCacheCVars();

// Returns true when `gpu.shader_cache_enabled` is enabled (defaults to true if unregistered).
[[nodiscard]] bool IsShaderCacheEnabled() noexcept;

// Returns the effective CVar-configured background MTL4Compiler worker thread count (clamped 1..8).
[[nodiscard]] std::uint32_t GetConfiguredCompilerThreads() noexcept;

// Returns the default macOS per-user shader cache directory:
//   ~/Library/Caches/com.xello.emulator/shaders
[[nodiscard]] std::filesystem::path DefaultShaderCacheDirectory();

// Resolves the effective shader cache directory with precedence:
//   explicit_override_dir > CVar `gpu.shader_cache_dir` > DefaultShaderCacheDirectory().
// Expands a leading "~/" segment when present.
[[nodiscard]] std::filesystem::path ResolveShaderCacheDirectory(
    const std::filesystem::path& explicit_override_dir = {});

// Maps probed Apple Silicon capabilities to a deterministic GPU-generation tag
// ("apple11" M6 / "apple10" M5 / "apple9" M3-M4 / "unknown") so persisted MTL4Archive binaries
// never collide across Apple Silicon GPU generations.
[[nodiscard]] std::string_view DetectGpuFamilyTag(const Metal4HardwareCapabilities& caps) noexcept;

// Probes the live default Metal device (when available) and returns its GPU family tag.
[[nodiscard]] std::string_view DetectRuntimeGpuFamilyTag() noexcept;

// Builds the deterministic per-TitleID shader archive path:
//   <cache_dir>/<TITLE_ID_HEX8>_<gpu_family_tag>.mtl4archive
[[nodiscard]] std::filesystem::path BuildShaderArchivePath(const std::filesystem::path& cache_dir,
                                                           std::uint32_t title_id,
                                                           std::string_view gpu_family_tag);

// Builds the companion integrity/environment sidecar manifest path:
//   <archive_path>.xmeta
[[nodiscard]] std::filesystem::path BuildShaderArchiveMetaPath(
    const std::filesystem::path& archive_path);

// Pre-flight inspection status for an on-disk `.mtl4archive` file.
enum class ShaderArchiveFileStatus : std::uint8_t {
  kNotFound = 0,
  kValidCandidate = 1,
  kNotRegularFile = 2,
  kTooSmall = 3,
  kInvalidHeader = 4,
  kIoError = 5,
};

struct ShaderArchiveInspection {
  ShaderArchiveFileStatus status = ShaderArchiveFileStatus::kNotFound;
  std::uint64_t file_size_bytes = 0U;
  std::string detail;
};

// Pure C++23 pre-flight validator for an on-disk `.mtl4archive` file.
// Catches missing files, directories, truncated (< 64 B) files, all-zero/all-0xFF headers, and
// non-Metal plain-text garbage before handing the file to MTLDevice::newArchiveWithURL:error:.
[[nodiscard]] ShaderArchiveInspection InspectShaderArchiveFile(
    const std::filesystem::path& archive_path) noexcept;

// Removes a corrupt/truncated/incompatible `.mtl4archive` regular file cleanly on disk (never
// deletes directories). Returns true if the corrupt file was removed.
[[nodiscard]] bool RemoveCorruptShaderArchiveFile(const std::filesystem::path& archive_path,
                                                  std::string_view reason = {}) noexcept;

// Result of compiling a single MSL 4.1 source string live via MTL4Compiler.
struct Msl4CompileReport {
  bool ok = false;
  double compile_ms = 0.0;
  std::vector<std::string> function_names;
  std::string error_message;
};

// Pure C++23 snapshot of the live MTLCompileOptions applied across all Metal 4.1 runtime shader
// compile paths (MTLLanguageVersion4_1, MTLMathModeSafe, TowardZero, preserveInvariance = YES).
struct Msl41CompileOptionsSummary {
  std::uint32_t language_version = 0U;
  std::int32_t math_mode = -1;
  std::int32_t fp_conversion_rounding_mode = -1;
  bool preserve_invariance = false;
  bool is_metal_4_1 = false;
  bool is_math_mode_safe = false;
  bool is_rounding_toward_zero = false;

  [[nodiscard]] constexpr bool operator==(const Msl41CompileOptionsSummary&) const noexcept =
      default;
};

// Inspects the exact MTLCompileOptions constructed by MakeMsl41CompileOptions() for runtime shader
// compilation (pure C++23 return type; safe to invoke headlessly in unit tests).
[[nodiscard]] Msl41CompileOptionsSummary InspectMsl41CompileOptions() noexcept;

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
  // EdramMode::kDepthOnly (RB_MODECONTROL == 5): rasterize depth/stencil with zero color targets.
  bool depth_only_pass = false;
  // RB_COLORCONTROL::alpha_test_enable: retains fragment discard on depth-only alpha-tested draws.
  bool alpha_test_enable = false;
  // D3D9-GAP-05: RB_COLORCONTROL::alpha_to_mask_enable -> MTL4AlphaToCoverageStateEnabled.
  bool alpha_to_coverage = false;
  // D3D9-GAP-03: Pixel shader VPOS/VFACE generation (SQ_PROGRAM_CNTL::param_gen /
  // SQ_CONTEXT_MISC::param_gen_pos) & GAP-07 point-sprite coordinate input.
  bool param_gen_enable = false;
  std::uint8_t param_gen_pos = 0U;
  bool ps_point_sprite_coord_input = false;
  // D3D9-GAP-10: PA_CL_CLIP_CNTL::ucp_ena != 0 && !clip_disable -> float clip_dist[6]
  // [[clip_distance]].
  bool emit_user_clip_planes = false;
  // SQ_INTERPOLATOR_CNTL + SQ_CONTEXT_MISC per-interpolator [[flat]] / [[centroid_perspective]].
  std::uint16_t interpolator_flat_mask = 0U;
  std::uint16_t interpolator_centroid_mask = 0U;
  // Tier-A Dual-Source SRC1 blending on RT0 (oC0 -> index(0), oC1 -> index(1)).
  bool dual_source_rt0 = false;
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
  // Optional per-TitleID persistent archive auto-open during Initialize() when
  // archive_lookup_path is empty and title_id != 0.
  std::uint32_t title_id = 0U;
  std::filesystem::path shader_cache_dir;
};

struct PipelineCacheStats {
  std::uint64_t compiled_shaders = 0U;
  std::uint64_t compiled_unspecialized_psos = 0U;
  std::uint64_t specialized_psos = 0U;
  std::uint64_t compiled_rov_psos = 0U;
  std::uint64_t compiled_compute_memexport_psos = 0U;
  std::uint64_t compiled_guest_mesh_psos = 0U;
  std::uint64_t compiled_guest_tess_psos = 0U;
  std::uint64_t compiled_guest_tess_compute_psos = 0U;
  std::uint64_t pending_specializations = 0U;
  std::uint64_t cache_hits = 0U;
  std::uint64_t compile_failures = 0U;
  double median_library_ms = 0.0;
  double p95_library_ms = 0.0;
  double median_cold_pso_ms = 0.0;
  double p95_cold_pso_ms = 0.0;

  // Phase 8 Wave 8A: Persistent MTL4Archive / MTL4PipelineDataSetSerializer telemetry.
  bool archive_enabled = false;
  bool archive_loaded = false;
  double archive_load_ms = 0.0;
  std::uint64_t archive_lookup_enabled_compiles = 0U;
  std::uint64_t archive_binary_hits = 0U;
  std::uint64_t archive_flush_count = 0U;
  std::uint64_t archive_bytes_on_disk = 0U;
  std::uint64_t archive_corrupt_recoveries = 0U;
  std::string archive_path;

  // Sprint #9 Warm-Cache Hitch Elimination & E-core specialization telemetry.
  double max_get_or_create_ms = 0.0;
  std::uint64_t hitches_gt_100ms = 0U;
  std::uint64_t async_specializations_completed = 0U;

  // Sprint #14 Wave 2: Fast synchronous specializations from cached unspecialized base PSOs
  // via MTL4Compiler::newRenderPipelineStateBySpecializationWithDescriptor:pipeline:error:.
  std::uint64_t fast_specializations = 0U;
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
  // MTLMathModeSafe, MTLFloatingPointConversionRoundingModeTowardZero, preserveInvariance=YES).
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
  [[nodiscard]] std::optional<ucode::ShaderMetadata> FindShaderMetadata(
      std::uint64_t shader_hash) const;
  [[nodiscard]] ucode::MemExportEmitInfo FindShaderMemExportInfo(
      std::uint64_t shader_hash) const noexcept;
  [[nodiscard]] std::vector<ucode::RgbVFetchBinding> FindRgbVFetchBindings(
      std::uint64_t shader_hash) const;

  // Retrieves a specialized PSO if ready. For opaque full-write-mask HW draws when async
  // specialization is enabled, synchronously builds/returns an unspecialized flexible PSO
  // (all 8 blend/write-mask states deferred via *Unspecialized, Inherited mapping) and triggers
  // asynchronous background specialization on QOS_CLASS_UTILITY Efficiency cores. When any active
  // attachment has blending enabled, programmable blending active, dual-source SRC1 blending, or a
  // partial write mask, synchronously produces the exact specialized PSO so Frame 1 (including
  // single-shot RTT passes) never renders with blending disabled — reusing cached unspecialized
  // base PSOs via
  // MTL4Compiler::newRenderPipelineStateBySpecializationWithDescriptor:pipeline:error:
  // (< 1-2 ms epilogue patch) whenever possible. Supports Tier-B Bit-Exact ROV when
  // key.rov_edram_mode == true.
  [[nodiscard]] RenderPipelineLookupResult GetOrCreateRenderPipeline(const RenderPipelineKey& key);

  // Builds and caches an MTLComputePipelineState for a vertex shader lowered with
  // compute_memexport_mode = true (rasterization-disabled vertex memexport via
  // MTL4ComputeCommandEncoder).
  [[nodiscard]] ComputePipelineLookupResult GetOrCreateComputeMemExportPipeline(
      std::uint64_t vs_hash);

  // D3D9-GAP-07: Builds and caches an MTL4MeshRenderPipelineDescriptor PSO executing the guest's
  // translated vertex shader (`xenos_vs_mesh_main` / `xenos_vs_eval_vertex`) and the guest's
  // translated fragment shader (`key.ps_hash`) for kRectangleList, kQuadList, and sized
  // kPointList draws.
  [[nodiscard]] RenderPipelineLookupResult GetOrCreateGuestMeshPipeline(
      const RenderPipelineKey& key);

  // Sprint #11: Builds and caches an MTL4MeshRenderPipelineDescriptor PSO executing the guest's
  // translated domain vertex shader (`xenos_tess_object_main` + `xenos_tess_{tri,line}_mesh_main`
  // calling `xenos_domain_eval`) and the guest's translated fragment shader (`key.ps_hash`, all 16
  // StageInOut interpolators, Tier-A and Tier-B ROV) for kTrianglePatch, kQuadPatch & kLinePatch.
  [[nodiscard]] RenderPipelineLookupResult GetOrCreateGuestTessPipeline(
      const RenderPipelineKey& key, bool is_line_patch);

  // Sprint #11: Builds and caches an MTLComputePipelineState executing the guest's translated
  // domain vertex shader (`xenos_domain_eval`) inside a 2D tessellation+memexport compute kernel
  // (`xenos_tess_memexport_main`) for EdramMode::kNop hardware tessellation draws.
  [[nodiscard]] ComputePipelineLookupResult GetOrCreateGuestTessComputePipeline(
      std::uint64_t vs_hash);

  // Blocks until all queued background specialization tasks complete.
  void WaitForPendingSpecializations();

  // Monotonically incremented each time an async specialization finishes (allows O(1) lock-free
  // hot-path polling in Metal4GraphicsSystem::OnDraw).
  [[nodiscard]] std::uint64_t SpecializationGeneration() const noexcept;

  // Opens (or prepares) the persistent per-TitleID MTL4Archive session:
  //   <resolved_cache_dir>/<TITLE_ID_HEX8>_<gpu_family_tag>.mtl4archive
  // Attaches MTL4PipelineDataSetSerializer (CaptureBinaries only — macOS 27 / Metal 4.1 Pitfall #1
  // prohibits CaptureDescriptors during archive serialization) to MTL4Compiler,
  // loads any existing archive via MTLDevice::newArchiveWithURL:error: into
  // MTL4CompilerTaskOptions.lookupArchives, and automatically logs + removes corrupt/incompatible
  // files before proceeding cleanly with cold compilation.
  [[nodiscard]] bool OpenTitleArchive(std::uint32_t title_id,
                                      const std::filesystem::path& optional_cache_dir = {});

  // Joins any pending background specializations/flushes, optionally flushes newly harvested
  // binaries atomically to disk, and releases the active title's MTL4Archive lookup state.
  void CloseTitleArchive(bool flush_before_close = true);

  // Synchronously flushes harvested binaries to the active title `.mtl4archive` via temp-file +
  // atomic POSIX rename(). Joins pending background specializations first so specialized PSOs are
  // included in the flushed archive.
  [[nodiscard]] bool FlushTitleArchiveSync(std::string* error_out = nullptr);

  // Dispatches an asynchronous atomic flush of harvested binaries onto a serial QOS_CLASS_UTILITY
  // Efficiency-core queue. Joined cleanly during CloseTitleArchive() and Shutdown().
  [[nodiscard]] bool FlushTitleArchiveAsync();

  // Blocks until all queued FlushTitleArchiveAsync() tasks complete.
  void WaitForPendingArchiveFlushes();

  // Active per-TitleID shader archive state accessors.
  [[nodiscard]] std::uint32_t ActiveTitleId() const noexcept;
  [[nodiscard]] std::filesystem::path ActiveArchivePath() const;
  [[nodiscard]] std::string_view ActiveGpuFamilyTag() const noexcept;
  [[nodiscard]] bool HasLoadedArchive() const noexcept;

  // Returns the live effective background MTL4Compiler worker thread cap (clamped 1..8).
  [[nodiscard]] std::uint32_t EffectiveCompilerThreads() const noexcept;

  // Returns the observed Darwin QoS class (`qos_class_self()`) of the last background
  // specialization worker execution (0 if none has executed yet).
  [[nodiscard]] std::uint32_t LastSpecializationWorkerQosClass() const noexcept;

  // Flushes captured pipeline binaries to an explicit on-disk MTL4Archive via atomic temp-file +
  // POSIX rename() (when serializer is enabled).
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

// Pure C++23 policy helper (single source of truth for PipelineCache::GetOrCreateRenderPipeline):
// returns true when the render pipeline MUST be compiled directly as a specialized PSO rather than
// returning an unspecialized MTL4BlendStateUnspecialized Frame-1 placeholder (e.g., when any
// active RT enables fixed-function blending, programmable blending, dual-source SRC1, a partial
// write mask, or when async specialization is disabled).
[[nodiscard]] bool RequiresDirectSpecializedRenderPipeline(
    const RenderPipelineKey& key, bool enable_async_specialization,
    std::uint8_t ps_prog_blend_rt_mask = 0U) noexcept;

// Pure C++23 canonicalizer (single source of truth for PipelineCache keys & MTL4Archive labels):
// strips non-semantic register noise (stale inactive color attachments, unused blend factors/ops
// when fixed-function blending is disabled or programmable blending handles blending dynamically,
// unmasked unused interpolator qualifier bits, redundant non-depth-only alpha_test_enable,
// depth-only skipped fragment shader state, and bit-identical eDRAM format aliases) so
// semantically identical Metal 4.1 pipelines always share one cache & archive entry.
[[nodiscard]] RenderPipelineKey CanonicalizeRenderPipelineKey(
    const RenderPipelineKey& key, const ucode::ShaderMetadata* ps_metadata = nullptr,
    std::uint8_t ps_prog_blend_rt_mask = 0U, bool ps_can_synthesize_prog_blend = true) noexcept;

}  // namespace xello::gpu::metal4
