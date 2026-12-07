// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause
//
// Private Objective-C++23 internal declarations shared ONLY across
// src/gpu/metal4/pipeline_cache.mm and src/gpu/metal4/pipeline_cache_*.mm.
// NEVER include this header from include/xello/** or pure C++23 modules.

#pragma once

#include "xello/gpu/metal4/pipeline_cache.h"

#include "metal4_internal.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace xello::gpu::metal4 {

inline constexpr std::string_view k_shader_cache_enabled_cvar = "gpu.shader_cache_enabled";
inline constexpr std::string_view k_shader_cache_dir_cvar = "gpu.shader_cache_dir";
inline constexpr std::uint64_t k_default_compiler_threads = 2ULL;
inline constexpr std::uint64_t k_min_compiler_threads = 1ULL;
inline constexpr std::uint64_t k_max_compiler_threads = 8ULL;
inline constexpr std::uint64_t k_min_shader_archive_bytes = 64U;
inline constexpr std::string_view k_archive_meta_magic = "XLM4META";
// Bumped 6 -> 7 for Sprint #14 Wave 2 canonical RenderPipelineKey archive labels & full 8-field
// *Unspecialized base PSO descriptors (blendingState + blend factors/ops + writeMask).
inline constexpr std::uint32_t k_archive_meta_schema = 7U;
inline constexpr std::size_t k_max_latency_samples = 256U;
inline constexpr std::uint32_t k_max_archive_shards = 64U;
inline constexpr std::uint64_t k_hitch_threshold_ns = 100'000'000ULL;  // 100.0 ms

[[nodiscard]] constexpr ucode::ShaderType ToUcodeShaderType(ShaderType type) noexcept {
  return (type == ShaderType::kVertex) ? ucode::ShaderType::kVertex : ucode::ShaderType::kPixel;
}

[[nodiscard]] constexpr ColorRenderTargetFormat CanonicalizeColorFormat(
    ColorRenderTargetFormat fmt) noexcept {
  if (fmt == ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16) {
    return ColorRenderTargetFormat::k_2_10_10_10;
  }
  if (fmt == ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16) {
    return ColorRenderTargetFormat::k_2_10_10_10_FLOAT;
  }
  return fmt;
}

[[nodiscard]] constexpr ucode::EdramBlendMode EffectiveAttachmentBlendMode(
    const ColorAttachmentBlendKey& att) noexcept {
  // When color writes are completely masked off (MTLColorWriteMaskNone, e.g. Z/stencil-only draw
  // continuing inside an open Tier-A color pass), skip programmable-blend PS synthesis.
  if ((att.write_mask & 0xFU) == 0U) {
    return ucode::EdramBlendMode::kNone;
  }
  if (att.edram_blend_mode != ucode::EdramBlendMode::kNone) {
    return att.edram_blend_mode;
  }
  return MapXenosColorFormatToEdramBlendMode(att.format);
}

[[nodiscard]] constexpr std::uint16_t PackBlendModesKey(
    const std::array<ucode::EdramBlendMode, 4U>& modes, std::uint8_t rt_mask) noexcept {
  std::uint16_t packed = 0U;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((rt_mask & (1U << i)) != 0U) {
      packed |=
          static_cast<std::uint16_t>((static_cast<std::uint32_t>(modes[i]) & 0x3U) << (i * 2U));
    }
  }
  return packed;
}

[[nodiscard]] constexpr std::uint32_t ClampCompilerThreads(std::uint64_t raw) noexcept {
  return static_cast<std::uint32_t>(
      std::clamp<std::uint64_t>(raw, k_min_compiler_threads, k_max_compiler_threads));
}

[[nodiscard]] constexpr std::uint64_t Fnv1aMix(std::uint64_t h, std::uint64_t value) noexcept {
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    h ^= (value >> (i * 8U)) & 0xFFU;
    h *= 0x100000001B3ULL;
  }
  return h;
}

[[nodiscard]] inline std::uint32_t ComputeShaderTextureMask(
    const ucode::ShaderMetadata& md) noexcept {
  std::uint32_t mask = 0U;
  for (const auto& tb : md.texture_bindings) {
    if (tb.fetch_slot < ucode::max_texture_bindings) {
      mask |= (1U << tb.fetch_slot);
    }
  }
  return mask;
}

struct MaskedInterpolatorQualifiers {
  std::uint16_t flat_mask = 0U;
  std::uint16_t centroid_mask = 0U;
};

[[nodiscard]] constexpr MaskedInterpolatorQualifiers MaskQualifiersForPixelShader(
    const ucode::ShaderMetadata& ps_metadata, bool param_gen_enable, std::uint8_t param_gen_pos,
    std::uint16_t raw_flat_mask, std::uint16_t raw_centroid_mask) noexcept {
  const std::uint32_t param_gen_excl =
      (param_gen_enable && param_gen_pos < ucode::max_interpolators)
          ? (~(1U << static_cast<std::uint32_t>(param_gen_pos)) & 0xFFFFU)
          : 0xFFFFU;
  const std::uint32_t active_ps_mask =
      static_cast<std::uint32_t>(ps_metadata.interpolator_mask) & param_gen_excl;
  const std::uint32_t flat = static_cast<std::uint32_t>(raw_flat_mask) & active_ps_mask;
  const std::uint32_t centroid =
      static_cast<std::uint32_t>(raw_centroid_mask) & active_ps_mask & (~flat & 0xFFFFU);
  return MaskedInterpolatorQualifiers{
      .flat_mask = static_cast<std::uint16_t>(flat),
      .centroid_mask = static_cast<std::uint16_t>(centroid),
  };
}

inline void PushLatencySample(std::vector<double>& ring, std::size_t& cursor, double ms) {
  if (ring.size() < k_max_latency_samples) {
    ring.push_back(ms);
  } else {
    ring[cursor % k_max_latency_samples] = ms;
  }
  ++cursor;
}

// =============================================================================
// Key Structs, Hashers & Blend Mappers (pipeline_cache_key_hash.mm)
// =============================================================================

[[nodiscard]] MTLBlendFactor MapBlendFactor(BlendFactor factor) noexcept;
[[nodiscard]] MTLBlendOperation MapBlendOp(BlendOp op) noexcept;
[[nodiscard]] MTLColorWriteMask MapWriteMask(std::uint8_t mask) noexcept;
[[nodiscard]] std::uint64_t ComputeDeterministicPipelineStateHash(const RenderPipelineKey& key,
                                                                  bool unspecialized) noexcept;

struct BasePipelineKey {
  std::uint64_t vs_hash = 0U;
  std::uint64_t ps_hash = 0U;
  std::uint8_t color_target_mask = 0x1U;
  std::uint8_t sample_count = 1U;
  bool rasterization_enabled = true;
  bool rov_edram_mode = false;
  bool depth_only_pass = false;
  bool alpha_test_enable = false;
  bool alpha_to_coverage = false;
  bool param_gen_enable = false;
  std::uint8_t param_gen_pos = 0U;
  bool ps_point_sprite_coord_input = false;
  bool emit_user_clip_planes = false;
  std::uint16_t interpolator_flat_mask = 0U;
  std::uint16_t interpolator_centroid_mask = 0U;
  bool dual_source_rt0 = false;
  std::uint16_t packed_blend_modes = 0U;
  std::array<ColorRenderTargetFormat, 4U> color_formats{
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
  };

  [[nodiscard]] constexpr bool operator==(const BasePipelineKey&) const noexcept = default;
};

struct BasePipelineKeyHash {
  [[nodiscard]] std::size_t operator()(const BasePipelineKey& k) const noexcept;
};

struct RenderPipelineKeyHash {
  [[nodiscard]] std::size_t operator()(const RenderPipelineKey& k) const noexcept;
};

struct PsVariantKey {
  std::uint64_t ps_hash = 0U;
  std::uint16_t packed_blend_modes = 0U;
  bool param_gen_enable = false;
  std::uint8_t param_gen_pos = 0U;
  bool ps_point_sprite_coord_input = false;
  std::uint16_t interpolator_flat_mask = 0U;
  std::uint16_t interpolator_centroid_mask = 0U;
  bool dual_source_rt0 = false;

  [[nodiscard]] constexpr bool operator==(const PsVariantKey&) const noexcept = default;
};

struct PsVariantKeyHash {
  [[nodiscard]] std::size_t operator()(const PsVariantKey& k) const noexcept;
};

struct ShaderVariantKey {
  std::uint64_t ucode_hash = 0U;
  std::string entry_point_name;
  bool use_rgb_texture_buffers_vfetch = false;
  bool enable_invariant_position = true;
  bool emit_all_interpolators = false;
  ucode::EdramBlendMode edram_blend_mode = ucode::EdramBlendMode::kNone;
  std::uint8_t edram_blend_rt_mask = 0xFU;
  std::array<ucode::EdramBlendMode, 4U> rt_blend_modes = {
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
  };
  bool enable_programmable_blend_read = true;
  bool enable_memexport = true;
  bool rov_edram_mode = false;
  bool compute_memexport_mode = false;
  bool tessellation_domain_mode = false;
  bool rasterization_disabled_memexport = false;
  bool emit_mesh_callable_vs = false;
  bool emit_tess_mesh_vs = false;
  bool param_gen_enable = false;
  std::uint8_t param_gen_pos = 0U;
  bool ps_point_sprite_coord_input = false;
  bool emit_alpha_test = true;
  bool emit_user_clip_planes = false;
  std::uint16_t interpolator_flat_mask = 0U;
  std::uint16_t interpolator_centroid_mask = 0U;
  bool dual_source_blend_rt0 = false;

  [[nodiscard]] bool operator==(const ShaderVariantKey&) const noexcept = default;
};

struct ShaderVariantKeyHash {
  [[nodiscard]] std::size_t operator()(const ShaderVariantKey& k) const noexcept;
};

[[nodiscard]] ShaderVariantKey MakeShaderVariantKey(std::uint64_t hash,
                                                    const ucode::EmitOptions& opts);
[[nodiscard]] bool IsCanonicalDefaultEmitOptions(const ucode::EmitOptions& opts,
                                                 bool default_rgb_vfetch) noexcept;
[[nodiscard]] BasePipelineKey MakeBasePipelineKey(const RenderPipelineKey& canonical_key,
                                                  std::uint16_t packed_modes) noexcept;

struct GuestTessPipelineKey {
  RenderPipelineKey render_key{};
  bool is_line_patch = false;

  [[nodiscard]] bool operator==(const GuestTessPipelineKey&) const noexcept = default;
};

struct GuestTessPipelineKeyHash {
  [[nodiscard]] std::size_t operator()(const GuestTessPipelineKey& k) const noexcept;
};

struct GuestTessBasePipelineKey {
  BasePipelineKey base_key{};
  bool is_line_patch = false;

  [[nodiscard]] constexpr bool operator==(const GuestTessBasePipelineKey&) const noexcept = default;
};

struct GuestTessBasePipelineKeyHash {
  [[nodiscard]] std::size_t operator()(const GuestTessBasePipelineKey& k) const noexcept;
};

// =============================================================================
// Concurrency Gate, Compiler Lease & Archive Helpers
// =============================================================================

struct CompilerConcurrencyGate {
  std::mutex mutex;
  std::condition_variable cv;
  std::uint32_t active_workers = 0U;
  std::atomic<std::uint32_t> peak_active_workers{0U};
};

class ScopedCompilerWorkerSlot {
 public:
  ScopedCompilerWorkerSlot(std::shared_ptr<CompilerConcurrencyGate> gate,
                           const std::atomic<bool>& shutting_down)
      : gate_(std::move(gate)) {
    if (!gate_) {
      acquired_ = !shutting_down.load(std::memory_order_acquire);
      return;
    }
    std::unique_lock lock(gate_->mutex);
    gate_->cv.wait(lock, [&]() noexcept {
      return shutting_down.load(std::memory_order_acquire) ||
             gate_->active_workers < GetConfiguredCompilerThreads();
    });
    if (!shutting_down.load(std::memory_order_acquire)) {
      ++gate_->active_workers;
      acquired_ = true;
      std::uint32_t prev = gate_->peak_active_workers.load(std::memory_order_relaxed);
      while (gate_->active_workers > prev &&
             !gate_->peak_active_workers.compare_exchange_weak(prev, gate_->active_workers,
                                                               std::memory_order_relaxed)) {
      }
    }
  }

  ~ScopedCompilerWorkerSlot() {
    if (acquired_ && gate_) {
      {
        std::scoped_lock lock(gate_->mutex);
        if (gate_->active_workers > 0U) {
          --gate_->active_workers;
        }
      }
      gate_->cv.notify_all();
    }
  }

  ScopedCompilerWorkerSlot(const ScopedCompilerWorkerSlot&) = delete;
  ScopedCompilerWorkerSlot& operator=(const ScopedCompilerWorkerSlot&) = delete;

  [[nodiscard]] bool acquired() const noexcept { return acquired_; }

 private:
  std::shared_ptr<CompilerConcurrencyGate> gate_;
  bool acquired_ = false;
};

// Non-blocking compiler lease for synchronous render-thread PSO builds: acquires a shared lock on
// `compiler_serializer_mutex` via try_to_lock so the primary serializer-attached compiler harvests
// binaries normally, and falls back immediately to the serializer-free `library_compiler` whenever
// a background `FlushTitleArchiveAsync()` holds the exclusive serializer lock (0 ms stall!).
struct NonBlockingCompilerLease {
  std::shared_lock<std::shared_mutex> serializer_lock;
  id<MTL4Compiler> compiler = nil;
  bool harvests_to_serializer = false;

  NonBlockingCompilerLease(std::shared_mutex& mtx, id<MTL4Compiler> primary_compiler,
                           id<MTL4Compiler> fallback_compiler)
      : serializer_lock(mtx, std::try_to_lock) {
    if (serializer_lock.owns_lock() || fallback_compiler == nil) {
      if (!serializer_lock.owns_lock()) {
        serializer_lock.lock();
      }
      compiler = primary_compiler;
      harvests_to_serializer = true;
    } else {
      compiler = fallback_compiler;
      harvests_to_serializer = false;
    }
  }
};

struct CompiledShaderEntry {
  std::uint64_t hash = 0U;
  ShaderType type = ShaderType::kVertex;
  std::string entry_point_name;
  ucode::ShaderMetadata metadata{};
  std::uint32_t texture_slot_mask = 0U;
  std::vector<ucode::RgbVFetchBinding> rgb_vfetch_bindings;
  std::uint8_t programmable_blend_rt_mask = 0U;
  ucode::MemExportEmitInfo memexport_info{};
  bool uses_rov_edram = false;
  bool is_compute_memexport = false;
  bool is_tessellation_domain = false;
  bool is_rasterization_disabled_memexport = false;
  std::vector<std::uint32_t> raw_dwords;
  id<MTLLibrary> library = nil;
};

struct CachedPipelineEntry {
  std::uint64_t handle = 0U;
  id<MTLRenderPipelineState> pso = nil;
  // Preserved compat VS library (when PS consumed interpolators absent from base VS) so subsequent
  // specializations sharing this unspecialized base PSO compile cleanly.
  id<MTLLibrary> vs_compat_library = nil;
  std::string vs_compat_entry_point;
  // True once this unspecialized base entry has been counted in `compiled_unspecialized_psos`
  // (entries seeded purely as specialization templates for Frame-1 blended draws start false).
  bool counted_as_unspecialized = false;
};

struct CachedComputePipelineEntry {
  std::uint64_t handle = 0U;
  ucode::MemExportEmitInfo memexport_info{};
  id<MTLComputePipelineState> pso = nil;
};

struct LoadedArchiveOutcome {
  NSArray<id<MTL4Archive>>* archives = nil;
  MTL4CompilerTaskOptions* task_options = nil;
  bool loaded = false;
  bool recovered_corrupt = false;
  double load_ms = 0.0;
  std::uint64_t bytes_on_disk = 0U;
};

// Archive & utility helpers (pipeline_cache_archive_io.mm & pipeline_cache.mm).
void RegisterCompilerGate(const std::shared_ptr<CompilerConcurrencyGate>& gate);
void DispatchDetachedUtilityBlock(dispatch_queue_t queue, dispatch_block_t body);
[[nodiscard]] std::string_view DetectDeviceGpuFamilyTag(id<MTLDevice> device) noexcept;
[[nodiscard]] std::string FormatNsError(NSError* error, std::string_view fallback);
[[nodiscard]] bool IsMetalShaderValidationEnabled() noexcept;
[[nodiscard]] id<MTLRenderPipelineState> LookupRenderPipelineInArchives(
    NSArray<id<MTL4Archive>>* archives, MTL4PipelineDescriptor* desc);
[[nodiscard]] id<MTLComputePipelineState> LookupComputePipelineInArchives(
    NSArray<id<MTL4Archive>>* archives, MTL4ComputePipelineDescriptor* desc);
[[nodiscard]] LoadedArchiveOutcome LoadLookupArchiveFromDisk(
    id<MTLDevice> device, const std::filesystem::path& archive_path,
    std::string_view expected_gpu_family);

// =============================================================================
// PipelineCache::Impl
// =============================================================================

struct PipelineCache::Impl {
  bool initialized = false;
  PipelineCacheConfig config{};
  Metal4Context* context = nullptr;

  id<MTL4Compiler> compiler = nil;
  // Serializer-free MTL4Compiler dedicated to MTLLibrary builds (which never touch
  // MTL4PipelineDataSetSerializer) and non-blocking render-thread fallback whenever
  // FlushTitleArchiveAsync() holds compiler_serializer_mutex exclusively.
  id<MTL4Compiler> library_compiler = nil;
  id<MTL4PipelineDataSetSerializer> serializer = nil;
  NSArray<id<MTL4Archive>>* lookup_archives = nil;
  MTL4CompilerTaskOptions* task_options = nil;

  // Efficiency-core QOS_CLASS_UTILITY queues + dispatch groups for deterministic shutdown.
  // `utility_queue` is concurrent and bounded dynamically by `gpu.compiler_threads` (1..8) via
  // `compiler_gate`; `flush_queue` stays serial to keep archive serialization ordered.
  dispatch_queue_t utility_queue = nil;
  dispatch_group_t spec_group = nil;
  std::shared_ptr<CompilerConcurrencyGate> compiler_gate;
  dispatch_queue_t flush_queue = nil;
  dispatch_group_t flush_group = nil;
  std::atomic<bool> shutting_down{false};
  std::atomic<bool> async_flush_in_flight{false};
  std::atomic<std::uint64_t> specialization_generation{0U};
  std::atomic<std::uint64_t> pending_specializations{0U};
  std::atomic<std::uint32_t> last_worker_qos_class{0U};
  mutable std::atomic<std::uint64_t> flush_tmp_seq{0U};
  std::uint64_t cache_generation = 0U;

  // Lock ordering invariant: flush_mutex -> compiler_serializer_mutex -> mutex.
  // Apple Metal 4.1's MTL4PipelineDataSetSerializer mutates internal _MTLBinaryArchive state
  // unsafely if serializeAsArchiveAndFlushToURL: runs concurrently with any MTL4Compiler call
  // harvesting into that serializer. Warm in-memory PSO/shader hits take ONLY shared_lock(mutex)
  // with atomic hit counters, and warm on-disk MTL4Archive binary hits resolve directly via
  // [MTL4Archive newRenderPipelineStateWithDescriptor:error:] with ZERO compiler_serializer_mutex
  // acquisition so render threads never stall behind E-core specialization or archive flushes.
  mutable std::mutex flush_mutex;
  mutable std::shared_mutex compiler_serializer_mutex;
  mutable std::shared_mutex mutex;
  std::unordered_map<std::uint64_t, CompiledShaderEntry> shaders;
  std::unordered_map<ShaderVariantKey, CompiledShaderEntry, ShaderVariantKeyHash> shader_variants;
  std::unordered_map<PsVariantKey, CompiledShaderEntry, PsVariantKeyHash> ps_blend_variants;
  std::unordered_map<BasePipelineKey, CachedPipelineEntry, BasePipelineKeyHash> unspecialized_psos;
  std::unordered_map<RenderPipelineKey, CachedPipelineEntry, RenderPipelineKeyHash>
      specialized_psos;
  std::unordered_map<BasePipelineKey, CachedPipelineEntry, BasePipelineKeyHash>
      unspecialized_guest_mesh_psos;
  std::unordered_map<RenderPipelineKey, CachedPipelineEntry, RenderPipelineKeyHash> guest_mesh_psos;
  std::unordered_map<GuestTessBasePipelineKey, CachedPipelineEntry, GuestTessBasePipelineKeyHash>
      unspecialized_guest_tess_psos;
  std::unordered_map<GuestTessPipelineKey, CachedPipelineEntry, GuestTessPipelineKeyHash>
      guest_tess_psos;
  std::unordered_set<RenderPipelineKey, RenderPipelineKeyHash> in_flight_specializations;
  std::unordered_map<std::uint64_t, CachedComputePipelineEntry> compute_memexport_psos;
  std::unordered_map<std::uint64_t, CachedComputePipelineEntry> guest_tess_compute_psos;

  // 1-indexed handle tables for O(1) lookup of PSOs from opaque handles.
  std::vector<id<MTLRenderPipelineState>> handle_table;
  std::vector<id<MTLComputePipelineState>> compute_handle_table;

  // Persistent per-TitleID shader archive state & telemetry.
  std::string_view gpu_family_tag = "unknown";
  std::uint32_t active_title_id = 0U;
  std::filesystem::path active_archive_path;
  bool archive_enabled = false;
  bool archive_loaded = false;
  double archive_load_ms = 0.0;
  mutable std::atomic<std::uint64_t> archive_lookup_enabled_compiles{0U};
  mutable std::atomic<std::uint64_t> archive_binary_hits{0U};
  mutable std::uint64_t archive_flush_count = 0U;
  mutable std::uint64_t archive_bytes_on_disk = 0U;
  std::uint64_t archive_corrupt_recoveries = 0U;
  std::string archive_path_str;
  std::uint64_t pipelines_harvested_in_serializer = 0U;
  mutable std::uint64_t pipelines_harvested_at_last_flush = 0U;

  // Compile & hitch telemetry (atomic hot-path counters so shared_lock warm hits stay lock-free).
  std::uint64_t compiled_shaders = 0U;
  std::uint64_t compiled_unspecialized_psos = 0U;
  std::uint64_t specialized_pso_count = 0U;
  std::uint64_t compiled_rov_psos = 0U;
  std::uint64_t compiled_compute_memexport_psos = 0U;
  std::uint64_t compiled_guest_mesh_psos = 0U;
  std::uint64_t compiled_guest_tess_psos = 0U;
  std::uint64_t compiled_guest_tess_compute_psos = 0U;
  mutable std::atomic<std::uint64_t> cache_hits{0U};
  std::uint64_t compile_failures = 0U;
  std::atomic<std::uint64_t> max_get_or_create_ns{0U};
  std::atomic<std::uint64_t> hitches_gt_100ms{0U};
  std::atomic<std::uint64_t> async_specializations_completed{0U};
  std::atomic<std::uint64_t> fast_specializations{0U};
  std::vector<double> library_compile_ms;
  std::size_t library_compile_cursor = 0U;
  std::vector<double> cold_pso_compile_ms;
  std::size_t cold_pso_compile_cursor = 0U;

  void RecordGetOrCreateLatencyNs(std::uint64_t elapsed_ns) noexcept {
    std::uint64_t prev = max_get_or_create_ns.load(std::memory_order_relaxed);
    while (elapsed_ns > prev &&
           !max_get_or_create_ns.compare_exchange_weak(prev, elapsed_ns, std::memory_order_relaxed,
                                                       std::memory_order_relaxed)) {
    }
    if (elapsed_ns > k_hitch_threshold_ns) {
      hitches_gt_100ms.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  struct CompilerBundle {
    id<MTL4Compiler> compiler = nil;
    id<MTL4PipelineDataSetSerializer> serializer = nil;
  };

  static CompilerBundle CreateCompilerBundle(id<MTLDevice> device, bool attach_serializer);

  std::uint64_t RegisterPipelineHandleLocked(id<MTLRenderPipelineState> pso) {
    handle_table.push_back(pso);
    return static_cast<std::uint64_t>(handle_table.size());  // 1-based handle
  }

  std::uint64_t RegisterComputePipelineHandleLocked(id<MTLComputePipelineState> pso) {
    compute_handle_table.push_back(pso);
    return static_cast<std::uint64_t>(compute_handle_table.size());  // 1-based handle
  }

  MTL4RenderPipelineDescriptor* BuildPipelineDescriptor(const CompiledShaderEntry& vs,
                                                        const CompiledShaderEntry* ps,
                                                        const RenderPipelineKey& key,
                                                        bool unspecialized) const;
};

struct ScopedPipelineLatencyGuard {
  PipelineCache::Impl* impl = nullptr;
  std::chrono::steady_clock::time_point t0{};
  bool armed = true;

  ScopedPipelineLatencyGuard(PipelineCache::Impl* impl_ptr,
                             std::chrono::steady_clock::time_point start) noexcept
      : impl(impl_ptr), t0(start) {}

  ~ScopedPipelineLatencyGuard() {
    if (armed && impl != nullptr) {
      const auto ns =
          static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                         std::chrono::steady_clock::now() - t0)
                                         .count());
      impl->RecordGetOrCreateLatencyNs(ns);
    }
  }

  ScopedPipelineLatencyGuard(const ScopedPipelineLatencyGuard&) = delete;
  ScopedPipelineLatencyGuard& operator=(const ScopedPipelineLatencyGuard&) = delete;
  ScopedPipelineLatencyGuard(ScopedPipelineLatencyGuard&&) = delete;
  ScopedPipelineLatencyGuard& operator=(ScopedPipelineLatencyGuard&&) = delete;
};

}  // namespace xello::gpu::metal4
