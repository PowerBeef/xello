// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/pipeline_cache.h"

#include "pipeline_cache_internal.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_context.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace xello::gpu::metal4 {

namespace {

[[nodiscard]] double ComputePercentile(std::vector<double> samples, double pct) noexcept {
  if (samples.empty()) {
    return 0.0;
  }
  std::ranges::sort(samples);
  if (samples.size() == 1U) {
    return samples.front();
  }
  const double pos = pct * static_cast<double>(samples.size() - 1U);
  const auto lo = static_cast<std::size_t>(std::floor(pos));
  const auto hi = static_cast<std::size_t>(std::ceil(pos));
  const double frac = pos - static_cast<double>(lo);
  return samples[lo] * (1.0 - frac) + samples[hi] * frac;
}

}  // namespace

void DispatchDetachedUtilityBlock(dispatch_queue_t queue, dispatch_block_t body) {
  dispatch_block_t qos_block =
      dispatch_block_create_with_qos_class(DISPATCH_BLOCK_DETACHED, QOS_CLASS_UTILITY, 0, body);
  if (qos_block != nullptr) {
    dispatch_async(queue, qos_block);
  } else {
    dispatch_async(queue, body);
  }
}

Msl41CompileOptionsSummary InspectMsl41CompileOptions() noexcept {
  Msl41CompileOptionsSummary summary{};
  @autoreleasepool {
    MTLCompileOptions* opts = MakeMsl41CompileOptions();
    if (opts == nil) {
      return summary;
    }
    summary.language_version = static_cast<std::uint32_t>(opts.languageVersion);
    summary.math_mode = static_cast<std::int32_t>(opts.mathMode);
    summary.fp_conversion_rounding_mode =
        static_cast<std::int32_t>(opts.floatingPointConversionRoundingMode);
    summary.preserve_invariance = (opts.preserveInvariance == YES);
    summary.is_metal_4_1 = (opts.languageVersion == MTLLanguageVersion4_1);
    summary.is_math_mode_safe = (opts.mathMode == MTLMathModeSafe);
    summary.is_rounding_toward_zero = (opts.floatingPointConversionRoundingMode ==
                                       MTLFloatingPointConversionRoundingModeTowardZero);
  }
  return summary;
}

PipelineCache::Impl::CompilerBundle PipelineCache::Impl::CreateCompilerBundle(
    id<MTLDevice> device, bool attach_serializer) {
  CompilerBundle bundle{};
  if (device == nil) {
    return bundle;
  }

  MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
  comp_desc.label = @"Xello-MTL4Compiler";

  if (attach_serializer) {
    MTL4PipelineDataSetSerializerDescriptor* ser_desc =
        [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
    // macOS 27.2.1 quirk: serializeAsArchiveAndFlushToURL: fails when CaptureDescriptors is
    // OR'd with CaptureBinaries; use CaptureBinaries only for binary MTL4Archive persistence.
    ser_desc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
    bundle.serializer = [device newPipelineDataSetSerializerWithDescriptor:ser_desc];
    if (bundle.serializer == nil) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "PipelineCache: newPipelineDataSetSerializerWithDescriptor returned nil");
    }
    comp_desc.pipelineDataSetSerializer = bundle.serializer;
  }

  NSError* error = nil;
  bundle.compiler = [device newCompilerWithDescriptor:comp_desc error:&error];
  if (bundle.compiler == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "PipelineCache: newCompilerWithDescriptor failed: {}",
                    FormatNsError(error, "unknown"));
    bundle.serializer = nil;
  }
  return bundle;
}

PipelineCache::PipelineCache() : impl_(std::make_unique<Impl>()) {}

PipelineCache::~PipelineCache() {
  try {
    Shutdown();
  } catch (const std::exception& err) {
    (void)std::fputs("PipelineCache::~PipelineCache suppressed exception: ", stderr);
    (void)std::fputs(err.what(), stderr);
    (void)std::fputc('\n', stderr);
  } catch (...) {
    (void)std::fputs("PipelineCache::~PipelineCache suppressed unknown exception\n", stderr);
  }
}

bool PipelineCache::Initialize(Metal4Context* context, const PipelineCacheConfig& config) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_pipeline_cache_init");

  RegisterShaderCacheCVars();

  if (impl_->initialized) {
    Shutdown();
  }

  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil) {
    XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                    "PipelineCache: valid initialized Metal4Context required");
    return false;
  }

  @autoreleasepool {
    id<MTLDevice> device = context->impl()->device;
    impl_->context = context;
    impl_->config = config;
    impl_->shutting_down.store(false, std::memory_order_release);
    impl_->async_flush_in_flight.store(false, std::memory_order_release);
    impl_->specialization_generation.store(0U, std::memory_order_relaxed);
    impl_->pending_specializations.store(0U, std::memory_order_relaxed);
    impl_->last_worker_qos_class.store(0U, std::memory_order_relaxed);
    impl_->gpu_family_tag = DetectDeviceGpuFamilyTag(device);

    const bool enable_serializer = config.enable_pipeline_serializer && IsShaderCacheEnabled();
    impl_->archive_enabled = enable_serializer;
    impl_->archive_loaded = false;
    impl_->archive_load_ms = 0.0;
    impl_->archive_bytes_on_disk = 0U;
    impl_->archive_lookup_enabled_compiles.store(0U, std::memory_order_relaxed);
    impl_->archive_binary_hits.store(0U, std::memory_order_relaxed);
    impl_->cache_hits.store(0U, std::memory_order_relaxed);
    impl_->max_get_or_create_ns.store(0U, std::memory_order_relaxed);
    impl_->hitches_gt_100ms.store(0U, std::memory_order_relaxed);
    impl_->async_specializations_completed.store(0U, std::memory_order_relaxed);
    impl_->fast_specializations.store(0U, std::memory_order_relaxed);
    impl_->archive_path_str.clear();
    impl_->active_title_id = 0U;
    impl_->active_archive_path.clear();
    impl_->pipelines_harvested_in_serializer = 0U;
    impl_->pipelines_harvested_at_last_flush = 0U;
    impl_->shaders.reserve(256U);
    impl_->shader_variants.reserve(128U);
    impl_->ps_blend_variants.reserve(128U);
    impl_->unspecialized_psos.reserve(256U);
    impl_->specialized_psos.reserve(512U);
    impl_->unspecialized_guest_mesh_psos.reserve(64U);
    impl_->guest_mesh_psos.reserve(128U);
    impl_->unspecialized_guest_tess_psos.reserve(16U);
    impl_->guest_tess_psos.reserve(32U);
    impl_->in_flight_specializations.reserve(64U);
    impl_->handle_table.reserve(512U);

    Impl::CompilerBundle bundle = Impl::CreateCompilerBundle(device, enable_serializer);
    if (bundle.compiler == nil) {
      Shutdown();
      return false;
    }
    impl_->compiler = bundle.compiler;
    impl_->serializer = bundle.serializer;
    // Dedicated serializer-free compiler for MTLLibrary builds & non-blocking render-thread
    // fallback during background archive serialization.
    impl_->library_compiler =
        enable_serializer ? Impl::CreateCompilerBundle(device, /*attach_serializer=*/false).compiler
                          : bundle.compiler;
    if (impl_->library_compiler == nil) {
      impl_->library_compiler = impl_->compiler;
    }

    // Concurrent QOS_CLASS_UTILITY queue for background MTL4Compiler specializations (bounded by
    // `gpu.compiler_threads` via `compiler_gate`) and a serial queue for atomic archive flushes.
    dispatch_queue_attr_t spec_attr =
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_CONCURRENT, QOS_CLASS_UTILITY, 0);
    dispatch_queue_attr_t flush_attr =
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
    impl_->utility_queue = dispatch_queue_create("com.xello.pipeline.specialize", spec_attr);
    impl_->spec_group = dispatch_group_create();
    impl_->compiler_gate = std::make_shared<CompilerConcurrencyGate>();
    RegisterCompilerGate(impl_->compiler_gate);
    impl_->flush_queue = dispatch_queue_create("com.xello.pipeline.archive_flush", flush_attr);
    impl_->flush_group = dispatch_group_create();

    if (!config.archive_lookup_path.empty()) {
      impl_->active_archive_path = config.archive_lookup_path;
      impl_->archive_path_str = config.archive_lookup_path.string();
      const LoadedArchiveOutcome loaded =
          LoadLookupArchiveFromDisk(device, config.archive_lookup_path, impl_->gpu_family_tag);
      impl_->lookup_archives = loaded.archives;
      impl_->task_options = loaded.task_options;
      impl_->archive_loaded = loaded.loaded;
      impl_->archive_load_ms = loaded.load_ms;
      impl_->archive_bytes_on_disk = loaded.bytes_on_disk;
      if (loaded.recovered_corrupt) {
        ++impl_->archive_corrupt_recoveries;
      }
    }

    impl_->initialized = true;

    if (config.archive_lookup_path.empty() && config.title_id != 0U && enable_serializer) {
      (void)OpenTitleArchive(config.title_id, config.shader_cache_dir);
    }

    return true;
  }
}

void PipelineCache::Shutdown() {
  if (!impl_) {
    return;
  }
  // Join in-flight specializations & async flushes BEFORE flipping `shutting_down` so any newly
  // learned PSOs finish harvesting into `serializer` and persist atomically to `.mtl4archive`.
  WaitForPendingSpecializations();
  WaitForPendingArchiveFlushes();
  if (!IsMetalShaderValidationEnabled()) {
    bool should_auto_flush = false;
    {
      std::scoped_lock lock(impl_->mutex);
      should_auto_flush =
          impl_->initialized && impl_->archive_enabled && !impl_->active_archive_path.empty() &&
          impl_->serializer != nil &&
          impl_->pipelines_harvested_in_serializer > impl_->pipelines_harvested_at_last_flush;
    }
    if (should_auto_flush) {
      (void)FlushTitleArchiveSync();
    }
  }
  {
    std::scoped_lock lock(impl_->mutex);
    impl_->shutting_down.store(true, std::memory_order_release);
    ++impl_->cache_generation;
    if (impl_->compiler_gate) {
      impl_->compiler_gate->cv.notify_all();
    }
  }
  WaitForPendingSpecializations();
  WaitForPendingArchiveFlushes();

  @autoreleasepool {
    // Enforce lock ordering invariant: flush_mutex -> compiler_serializer_mutex -> mutex.
    std::unique_lock flush_lock(impl_->flush_mutex);
    std::unique_lock serializer_lock(impl_->compiler_serializer_mutex);
    std::scoped_lock lock(impl_->mutex);
    impl_->shaders.clear();
    impl_->shader_variants.clear();
    impl_->ps_blend_variants.clear();
    impl_->unspecialized_psos.clear();
    impl_->specialized_psos.clear();
    impl_->unspecialized_guest_mesh_psos.clear();
    impl_->guest_mesh_psos.clear();
    impl_->unspecialized_guest_tess_psos.clear();
    impl_->guest_tess_psos.clear();
    impl_->in_flight_specializations.clear();
    impl_->compute_memexport_psos.clear();
    impl_->guest_tess_compute_psos.clear();
    impl_->handle_table.clear();
    impl_->compute_handle_table.clear();
    impl_->task_options = nil;
    impl_->lookup_archives = nil;
    impl_->serializer = nil;
    impl_->library_compiler = nil;
    impl_->compiler = nil;
    impl_->utility_queue = nil;
    impl_->spec_group = nil;
    impl_->compiler_gate.reset();
    impl_->flush_queue = nil;
    impl_->flush_group = nil;
    impl_->active_title_id = 0U;
    impl_->active_archive_path.clear();
    impl_->archive_path_str.clear();
    impl_->archive_enabled = false;
    impl_->archive_loaded = false;
    impl_->archive_load_ms = 0.0;
    impl_->archive_bytes_on_disk = 0U;
    impl_->async_flush_in_flight.store(false, std::memory_order_release);
    impl_->pipelines_harvested_in_serializer = 0U;
    impl_->pipelines_harvested_at_last_flush = 0U;
    impl_->shaders.reserve(256U);
    impl_->shader_variants.reserve(128U);
    impl_->ps_blend_variants.reserve(128U);
    impl_->unspecialized_psos.reserve(256U);
    impl_->specialized_psos.reserve(512U);
    impl_->unspecialized_guest_mesh_psos.reserve(64U);
    impl_->guest_mesh_psos.reserve(128U);
    impl_->unspecialized_guest_tess_psos.reserve(16U);
    impl_->guest_tess_psos.reserve(32U);
    impl_->in_flight_specializations.reserve(64U);
    impl_->handle_table.reserve(512U);
    impl_->context = nullptr;
    impl_->initialized = false;
  }
}

bool PipelineCache::IsInitialized() const noexcept { return impl_->initialized; }

Msl4CompileReport PipelineCache::CompileMsl4Source(std::string_view msl_source,
                                                   std::string_view label) const {
  Msl4CompileReport report{};
  id<MTL4Compiler> compiler = nil;
  {
    std::scoped_lock lock(impl_->mutex);
    if (!impl_->initialized || impl_->compiler == nil) {
      report.error_message = "PipelineCache is not initialized";
      return report;
    }
    compiler = (impl_->library_compiler != nil) ? impl_->library_compiler : impl_->compiler;
  }

  @autoreleasepool {
    const auto t0 = std::chrono::steady_clock::now();

    MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
    lib_desc.source = [[NSString alloc] initWithBytes:msl_source.data()
                                               length:msl_source.size()
                                             encoding:NSUTF8StringEncoding];
    lib_desc.options = MakeMsl41CompileOptions();
    if (!label.empty()) {
      lib_desc.name = [[NSString alloc] initWithBytes:label.data()
                                               length:label.size()
                                             encoding:NSUTF8StringEncoding];
    }

    NSError* error = nil;
    id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:lib_desc error:&error];
    const auto t1 = std::chrono::steady_clock::now();
    report.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (lib == nil) {
      report.ok = false;
      report.error_message = (error != nil && error.localizedDescription != nil)
                                 ? std::string([error.localizedDescription UTF8String])
                                 : std::string("MTL4Compiler newLibraryWithDescriptor failed");
      return report;
    }

    for (NSString* fn_name in lib.functionNames) {
      if (fn_name != nil) {
        report.function_names.emplace_back([fn_name UTF8String]);
      }
    }
    report.ok = true;
    return report;
  }
}

ShaderCompileResult PipelineCache::GetOrCompileShader(std::span<const std::uint32_t> ucode_words,
                                                      ShaderType type,
                                                      const ucode::EmitOptions& emit_options) {
  ShaderCompileResult res{};
  res.shader_type = type;

  const ucode::ShaderType ucode_type = ToUcodeShaderType(type);
  const std::uint64_t hash = ucode::ComputeUcodeHash(ucode_words, ucode_type);
  res.ucode_hash = hash;

  ucode::EmitOptions effective_opts = emit_options;
  const bool default_rgb_vfetch = (type == ShaderType::kVertex) &&
                                  impl_->config.enable_rgb_vfetch_texture_buffers &&
                                  !effective_opts.compute_memexport_mode;
  if (default_rgb_vfetch) {
    effective_opts.use_rgb_texture_buffers_vfetch = true;
  }
  const bool is_variant_mode = !IsCanonicalDefaultEmitOptions(effective_opts, default_rgb_vfetch);
  const ShaderVariantKey variant_key = MakeShaderVariantKey(hash, effective_opts);

  id<MTL4Compiler> compiler = nil;
  {
    std::shared_lock lock(impl_->mutex);
    if (!impl_->initialized || impl_->compiler == nil) {
      res.error_message = "PipelineCache is not initialized";
      return res;
    }
    compiler = (impl_->library_compiler != nil) ? impl_->library_compiler : impl_->compiler;

    const CompiledShaderEntry* cached_entry = nullptr;
    if (is_variant_mode) {
      if (const auto vit = impl_->shader_variants.find(variant_key);
          vit != impl_->shader_variants.end()) {
        cached_entry = &vit->second;
      }
    } else if (const auto it = impl_->shaders.find(hash); it != impl_->shaders.end()) {
      cached_entry = &it->second;
    }

    if (cached_entry != nullptr) {
      impl_->cache_hits.fetch_add(1U, std::memory_order_relaxed);
      res.ok = true;
      res.cache_hit = true;
      res.entry_point_name = cached_entry->entry_point_name;
      res.metadata = cached_entry->metadata;
      res.rgb_vfetch_bindings = cached_entry->rgb_vfetch_bindings;
      res.programmable_blend_rt_mask = cached_entry->programmable_blend_rt_mask;
      res.memexport_info = cached_entry->memexport_info;
      res.uses_rov_edram = cached_entry->uses_rov_edram;
      res.is_compute_memexport = cached_entry->is_compute_memexport;
      res.is_tessellation_domain = cached_entry->is_tessellation_domain;
      return res;
    }
  }

  const auto t_ucode_0 = std::chrono::steady_clock::now();
  const ucode::CompiledShader compiled =
      ucode::CompileUcodeToMsl4(ucode_words, ucode_type, effective_opts);
  const auto t_ucode_1 = std::chrono::steady_clock::now();
  res.ucode_to_msl_ms = std::chrono::duration<double, std::milli>(t_ucode_1 - t_ucode_0).count();

  if (!compiled.ok) {
    std::scoped_lock lock(impl_->mutex);
    ++impl_->compile_failures;
    res.error_message = compiled.error;
    return res;
  }

  @autoreleasepool {
    const auto t_mtl_0 = std::chrono::steady_clock::now();
    MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
    lib_desc.source = [NSString stringWithUTF8String:compiled.msl_source.c_str()];
    lib_desc.options = MakeMsl41CompileOptions();
    const char* stage_tag =
        compiled.is_compute_memexport
            ? "CSMemExp"
            : (compiled.is_rasterization_disabled_memexport
                   ? "VSMemExpVoid"
                   : (compiled.uses_rov_edram ? "PSRov"
                                              : (type == ShaderType::kVertex ? "VS" : "PS")));
    lib_desc.name = [NSString
        stringWithFormat:@"Xello-%s-%016llX", stage_tag, static_cast<unsigned long long>(hash)];
    NSError* error = nil;
    id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:lib_desc error:&error];
    const auto t_mtl_1 = std::chrono::steady_clock::now();
    res.mtl4_compile_ms = std::chrono::duration<double, std::milli>(t_mtl_1 - t_mtl_0).count();

    if (lib == nil) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      res.error_message = (error != nil && error.localizedDescription != nil)
                              ? std::string([error.localizedDescription UTF8String])
                              : std::string("MTL4Compiler failed to compile translated MSL 4.1");
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "PipelineCache: MTL4Compiler failed for shader 0x{:016X}: {}", hash,
                      res.error_message);
      return res;
    }

    CompiledShaderEntry entry{};
    entry.hash = hash;
    entry.type = type;
    entry.entry_point_name = compiled.entry_point_name;
    entry.metadata = compiled.ir_module.metadata;
    entry.texture_slot_mask = ComputeShaderTextureMask(entry.metadata);
    entry.rgb_vfetch_bindings = compiled.rgb_vfetch_bindings;
    entry.programmable_blend_rt_mask = compiled.programmable_blend_rt_mask;
    entry.memexport_info = compiled.memexport_info;
    entry.uses_rov_edram = compiled.uses_rov_edram;
    entry.is_compute_memexport = compiled.is_compute_memexport;
    entry.is_tessellation_domain = compiled.is_tessellation_domain;
    entry.is_rasterization_disabled_memexport = compiled.is_rasterization_disabled_memexport;
    entry.raw_dwords.assign(ucode_words.begin(), ucode_words.end());
    entry.library = lib;

    {
      std::scoped_lock lock(impl_->mutex);
      if (is_variant_mode) {
        impl_->shader_variants.emplace(variant_key, std::move(entry));
      } else {
        impl_->shaders.emplace(hash, std::move(entry));
      }
      ++impl_->compiled_shaders;
      PushLatencySample(impl_->library_compile_ms, impl_->library_compile_cursor,
                        res.mtl4_compile_ms);
    }

    res.ok = true;
    res.entry_point_name = compiled.entry_point_name;
    res.metadata = compiled.ir_module.metadata;
    res.rgb_vfetch_bindings = compiled.rgb_vfetch_bindings;
    res.programmable_blend_rt_mask = compiled.programmable_blend_rt_mask;
    res.memexport_info = compiled.memexport_info;
    res.uses_rov_edram = compiled.uses_rov_edram;
    res.is_compute_memexport = compiled.is_compute_memexport;
    res.is_tessellation_domain = compiled.is_tessellation_domain;
    return res;
  }
}

ShaderCompileResult PipelineCache::RegisterMsl4Shader(std::uint64_t shader_hash, ShaderType type,
                                                      std::string_view msl_source,
                                                      std::string_view entry_point_name,
                                                      const ucode::ShaderMetadata& metadata) {
  ShaderCompileResult res{};
  res.ucode_hash = shader_hash;
  res.shader_type = type;

  id<MTL4Compiler> compiler = nil;
  {
    std::shared_lock lock(impl_->mutex);
    if (!impl_->initialized || impl_->compiler == nil) {
      res.error_message = "PipelineCache is not initialized";
      return res;
    }
    compiler = (impl_->library_compiler != nil) ? impl_->library_compiler : impl_->compiler;
    if (const auto it = impl_->shaders.find(shader_hash); it != impl_->shaders.end()) {
      impl_->cache_hits.fetch_add(1U, std::memory_order_relaxed);
      res.ok = true;
      res.cache_hit = true;
      res.entry_point_name = it->second.entry_point_name;
      res.metadata = it->second.metadata;
      return res;
    }
  }

  @autoreleasepool {
    const auto t0 = std::chrono::steady_clock::now();
    MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
    lib_desc.source = [[NSString alloc] initWithBytes:msl_source.data()
                                               length:msl_source.size()
                                             encoding:NSUTF8StringEncoding];
    lib_desc.options = MakeMsl41CompileOptions();
    lib_desc.name = [NSString
        stringWithFormat:@"Xello-Custom-%016llX", static_cast<unsigned long long>(shader_hash)];
    NSError* error = nil;
    id<MTLLibrary> lib = [compiler newLibraryWithDescriptor:lib_desc error:&error];
    const auto t1 = std::chrono::steady_clock::now();
    res.mtl4_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (lib == nil) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      res.error_message = (error != nil && error.localizedDescription != nil)
                              ? std::string([error.localizedDescription UTF8String])
                              : std::string("MTL4Compiler failed to compile MSL 4.1");
      return res;
    }

    CompiledShaderEntry entry{};
    entry.hash = shader_hash;
    entry.type = type;
    entry.entry_point_name = std::string(entry_point_name);
    entry.metadata = metadata;
    entry.metadata.ucode_hash = shader_hash;
    entry.texture_slot_mask = ComputeShaderTextureMask(entry.metadata);
    entry.library = lib;

    {
      std::scoped_lock lock(impl_->mutex);
      impl_->shaders.emplace(shader_hash, std::move(entry));
      ++impl_->compiled_shaders;
      PushLatencySample(impl_->library_compile_ms, impl_->library_compile_cursor,
                        res.mtl4_compile_ms);
    }

    res.ok = true;
    res.entry_point_name = std::string(entry_point_name);
    res.metadata = metadata;
    return res;
  }
}

bool PipelineCache::HasShader(std::uint64_t shader_hash) const noexcept {
  std::shared_lock lock(impl_->mutex);
  return impl_->shaders.contains(shader_hash);
}

std::optional<ucode::ShaderMetadata> PipelineCache::FindShaderMetadata(
    std::uint64_t shader_hash) const {
  std::shared_lock lock(impl_->mutex);
  const auto it = impl_->shaders.find(shader_hash);
  if (it != impl_->shaders.end()) {
    return it->second.metadata;
  }
  return std::nullopt;
}

ucode::MemExportEmitInfo PipelineCache::FindShaderMemExportInfo(
    std::uint64_t shader_hash) const noexcept {
  std::shared_lock lock(impl_->mutex);
  if (const auto it = impl_->shaders.find(shader_hash); it != impl_->shaders.end()) {
    return it->second.memexport_info;
  }
  for (const auto& [vkey, entry] : impl_->shader_variants) {
    if (vkey.ucode_hash == shader_hash && entry.memexport_info.active) {
      return entry.memexport_info;
    }
  }
  return ucode::MemExportEmitInfo{};
}

std::vector<ucode::RgbVFetchBinding> PipelineCache::FindRgbVFetchBindings(
    std::uint64_t shader_hash) const {
  std::shared_lock lock(impl_->mutex);
  const auto it = impl_->shaders.find(shader_hash);
  return (it != impl_->shaders.end()) ? it->second.rgb_vfetch_bindings
                                      : std::vector<ucode::RgbVFetchBinding>{};
}

void PipelineCache::WaitForPendingSpecializations() {
  if (impl_ && impl_->spec_group != nil) {
    dispatch_group_wait(impl_->spec_group, DISPATCH_TIME_FOREVER);
  }
}

std::uint64_t PipelineCache::SpecializationGeneration() const noexcept {
  return impl_->specialization_generation.load(std::memory_order_acquire);
}

std::uint32_t PipelineCache::LastSpecializationWorkerQosClass() const noexcept {
  return impl_ ? impl_->last_worker_qos_class.load(std::memory_order_acquire) : 0U;
}

PipelineCacheStats PipelineCache::Stats() const noexcept {
  PipelineCacheStats stats{};
  try {
    std::shared_lock lock(impl_->mutex);
    stats.compiled_shaders = impl_->compiled_shaders;
    stats.compiled_unspecialized_psos = impl_->compiled_unspecialized_psos;
    stats.specialized_psos = impl_->specialized_pso_count;
    stats.compiled_rov_psos = impl_->compiled_rov_psos;
    stats.compiled_compute_memexport_psos = impl_->compiled_compute_memexport_psos;
    stats.compiled_guest_mesh_psos = impl_->compiled_guest_mesh_psos;
    stats.compiled_guest_tess_psos = impl_->compiled_guest_tess_psos;
    stats.compiled_guest_tess_compute_psos = impl_->compiled_guest_tess_compute_psos;
    stats.pending_specializations = impl_->pending_specializations.load(std::memory_order_acquire);
    stats.cache_hits = impl_->cache_hits.load(std::memory_order_relaxed);
    stats.compile_failures = impl_->compile_failures;
    stats.median_library_ms = ComputePercentile(impl_->library_compile_ms, 0.50);
    stats.p95_library_ms = ComputePercentile(impl_->library_compile_ms, 0.95);
    stats.median_cold_pso_ms = ComputePercentile(impl_->cold_pso_compile_ms, 0.50);
    stats.p95_cold_pso_ms = ComputePercentile(impl_->cold_pso_compile_ms, 0.95);
    stats.archive_enabled = impl_->archive_enabled;
    stats.archive_loaded = impl_->archive_loaded;
    stats.archive_load_ms = impl_->archive_load_ms;
    stats.archive_lookup_enabled_compiles =
        impl_->archive_lookup_enabled_compiles.load(std::memory_order_relaxed);
    stats.archive_binary_hits = impl_->archive_binary_hits.load(std::memory_order_relaxed);
    stats.archive_flush_count = impl_->archive_flush_count;
    stats.archive_bytes_on_disk = impl_->archive_bytes_on_disk;
    stats.archive_corrupt_recoveries = impl_->archive_corrupt_recoveries;
    stats.archive_path = impl_->archive_path_str;
    stats.max_get_or_create_ms =
        static_cast<double>(impl_->max_get_or_create_ns.load(std::memory_order_relaxed)) * 1.0e-6;
    stats.hitches_gt_100ms = impl_->hitches_gt_100ms.load(std::memory_order_relaxed);
    stats.async_specializations_completed =
        impl_->async_specializations_completed.load(std::memory_order_relaxed);
    stats.fast_specializations = impl_->fast_specializations.load(std::memory_order_relaxed);
  } catch (...) {
    return stats;
  }
  return stats;
}

void PipelineCache::ResetStats() noexcept {
  std::scoped_lock lock(impl_->mutex);
  impl_->compiled_shaders = 0U;
  impl_->compiled_unspecialized_psos = 0U;
  impl_->specialized_pso_count = 0U;
  impl_->compiled_rov_psos = 0U;
  impl_->compiled_compute_memexport_psos = 0U;
  impl_->compiled_guest_mesh_psos = 0U;
  impl_->compiled_guest_tess_psos = 0U;
  impl_->compiled_guest_tess_compute_psos = 0U;
  impl_->cache_hits.store(0U, std::memory_order_relaxed);
  impl_->compile_failures = 0U;
  impl_->library_compile_ms.clear();
  impl_->library_compile_cursor = 0U;
  impl_->cold_pso_compile_ms.clear();
  impl_->cold_pso_compile_cursor = 0U;
  impl_->archive_lookup_enabled_compiles.store(0U, std::memory_order_relaxed);
  impl_->archive_binary_hits.store(0U, std::memory_order_relaxed);
  impl_->archive_flush_count = 0U;
  impl_->archive_corrupt_recoveries = 0U;
  impl_->max_get_or_create_ns.store(0U, std::memory_order_relaxed);
  impl_->hitches_gt_100ms.store(0U, std::memory_order_relaxed);
  impl_->async_specializations_completed.store(0U, std::memory_order_relaxed);
  impl_->fast_specializations.store(0U, std::memory_order_relaxed);
}

id<MTLRenderPipelineState> LookupPipelineStateObject(const PipelineCache& cache,
                                                     std::uint64_t pipeline_handle) noexcept {
  const auto* impl = cache.impl();
  if (impl == nullptr || pipeline_handle == 0U) {
    return nil;
  }
  std::shared_lock lock(impl->mutex);
  const auto idx = static_cast<std::size_t>(pipeline_handle - 1U);
  if (idx >= impl->handle_table.size()) {
    return nil;
  }
  return impl->handle_table[idx];
}

id<MTLComputePipelineState> LookupComputePipelineStateObject(
    const PipelineCache& cache, std::uint64_t compute_handle) noexcept {
  const auto* impl = cache.impl();
  if (impl == nullptr || compute_handle == 0U) {
    return nil;
  }
  std::shared_lock lock(impl->mutex);
  const auto idx = static_cast<std::size_t>(compute_handle - 1U);
  if (idx >= impl->compute_handle_table.size()) {
    return nil;
  }
  return impl->compute_handle_table[idx];
}

bool TryLookupWarmShaderInternal(PipelineCache& cache, std::span<const std::uint32_t> ucode_words,
                                 ShaderType type, CachedShaderFastInfo* out_info) noexcept {
  if (out_info == nullptr || ucode_words.empty()) {
    return false;
  }
  auto* impl = cache.impl();
  if (impl == nullptr) {
    return false;
  }
  const std::uint64_t hash = ucode::ComputeUcodeHash(ucode_words, ToUcodeShaderType(type));
  std::shared_lock lock(impl->mutex);
  if (!impl->initialized || impl->compiler == nil) {
    return false;
  }
  const auto it = impl->shaders.find(hash);
  if (it == impl->shaders.end() || it->second.library == nil) {
    return false;
  }
  impl->cache_hits.fetch_add(1U, std::memory_order_relaxed);
  const CompiledShaderEntry& entry = it->second;
  out_info->ucode_hash = hash;
  out_info->texture_slot_mask = entry.texture_slot_mask;
  out_info->color_target_mask =
      (entry.metadata.color_target_mask != 0U) ? entry.metadata.color_target_mask : 0x1U;
  out_info->uses_memexport = entry.metadata.uses_memexport || entry.memexport_info.active;
  out_info->writes_point_size = entry.metadata.writes_point_size;
  out_info->memexport_info = entry.memexport_info;
  const auto count = static_cast<std::uint32_t>(std::min<std::size_t>(
      entry.rgb_vfetch_bindings.size(), out_info->rgb_vfetch_bindings.size()));
  out_info->rgb_vfetch_count = count;
  for (std::uint32_t i = 0U; i < count; ++i) {
    out_info->rgb_vfetch_bindings[i] = entry.rgb_vfetch_bindings[i];
  }
  return true;
}

ResolvedGuestFragmentFunction LookupGuestFragmentFunctionInternal(
    PipelineCache& cache, std::uint64_t ps_hash, bool param_gen_enable, std::uint8_t param_gen_pos,
    std::uint16_t interpolator_flat_mask, std::uint16_t interpolator_centroid_mask) {
  ResolvedGuestFragmentFunction out{};
  auto* impl = cache.impl();
  if (impl == nullptr || !impl->initialized || ps_hash == 0U) {
    return out;
  }

  id<MTL4Compiler> active_compiler = nil;
  CompiledShaderEntry ps_copy{};
  std::uint16_t eff_flat_mask = interpolator_flat_mask;
  std::uint16_t eff_centroid_mask = interpolator_centroid_mask;
  PsVariantKey pv_key{};
  bool need_variant = false;

  {
    std::shared_lock lock(impl->mutex);
    if (!impl->initialized || impl->compiler == nil) {
      return out;
    }
    active_compiler = (impl->library_compiler != nil) ? impl->library_compiler : impl->compiler;
    const auto it = impl->shaders.find(ps_hash);
    if (it == impl->shaders.end() || it->second.library == nil) {
      return out;
    }
    const CompiledShaderEntry* ps_ptr = &it->second;
    const MaskedInterpolatorQualifiers mq =
        MaskQualifiersForPixelShader(ps_ptr->metadata, param_gen_enable, param_gen_pos,
                                     interpolator_flat_mask, interpolator_centroid_mask);
    eff_flat_mask = mq.flat_mask;
    eff_centroid_mask = mq.centroid_mask;
    const bool wants_variant = param_gen_enable || eff_flat_mask != 0U || eff_centroid_mask != 0U;
    pv_key = PsVariantKey{
        .ps_hash = ps_hash,
        .packed_blend_modes = 0U,
        .param_gen_enable = param_gen_enable,
        .param_gen_pos = param_gen_enable ? param_gen_pos : static_cast<std::uint8_t>(0U),
        .ps_point_sprite_coord_input = false,
        .interpolator_flat_mask = eff_flat_mask,
        .interpolator_centroid_mask = eff_centroid_mask,
    };
    if (wants_variant && !ps_ptr->raw_dwords.empty()) {
      if (const auto pv_it = impl->ps_blend_variants.find(pv_key);
          pv_it != impl->ps_blend_variants.end() && pv_it->second.library != nil) {
        ps_ptr = &pv_it->second;
      } else {
        ps_copy = *ps_ptr;
        need_variant = true;
      }
    }
    if (!need_variant) {
      out.library = ps_ptr->library;
      (void)std::snprintf(out.entry_point_name.data(), out.entry_point_name.size(), "%s",
                          ps_ptr->entry_point_name.c_str());
      out.interpolator_mask = ps_ptr->metadata.interpolator_mask;
      out.valid = (out.library != nil && out.entry_point_name[0] != '\0');
      return out;
    }
  }

  if (need_variant) {
    ucode::EmitOptions ps_opts{};
    ps_opts.param_gen_enable = param_gen_enable;
    ps_opts.param_gen_pos = param_gen_enable ? param_gen_pos : static_cast<std::uint8_t>(0U);
    ps_opts.interpolator_flat_mask = eff_flat_mask;
    ps_opts.interpolator_centroid_mask = eff_centroid_mask;
    const ucode::CompiledShader rebuilt =
        ucode::CompileUcodeToMsl4(ps_copy.raw_dwords, ucode::ShaderType::kPixel, ps_opts);
    if (!rebuilt.ok) {
      std::scoped_lock lock(impl->mutex);
      ++impl->compile_failures;
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "PipelineCache: LookupGuestFragmentFunction variant emit failed "
                      "(PS={:016X}): {}",
                      ps_hash, rebuilt.error);
      return out;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString stringWithFormat:@"Xello-PSTessVar-%016llX-P%u-F%04X-C%04X",
                                                 static_cast<unsigned long long>(ps_hash),
                                                 static_cast<unsigned>(pv_key.param_gen_pos),
                                                 static_cast<unsigned>(eff_flat_mask),
                                                 static_cast<unsigned>(eff_centroid_mask)];
      NSError* err = nil;
      id<MTLLibrary> lib = [active_compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (lib == nil) {
        std::scoped_lock lock(impl->mutex);
        ++impl->compile_failures;
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: LookupGuestFragmentFunction variant compile failed "
                        "(PS={:016X}): {}",
                        ps_hash,
                        (err != nil && err.localizedDescription != nil)
                            ? [err.localizedDescription UTF8String]
                            : "MTL4Compiler returned nil library");
        return out;
      }
      ps_copy.library = lib;
      ps_copy.entry_point_name = rebuilt.entry_point_name;
      std::scoped_lock lock(impl->mutex);
      impl->ps_blend_variants.emplace(pv_key, ps_copy);
    }
  }

  out.library = ps_copy.library;
  (void)std::snprintf(out.entry_point_name.data(), out.entry_point_name.size(), "%s",
                      ps_copy.entry_point_name.c_str());
  out.interpolator_mask = ps_copy.metadata.interpolator_mask;
  out.valid = (out.library != nil && out.entry_point_name[0] != '\0');
  return out;
}

}  // namespace xello::gpu::metal4
