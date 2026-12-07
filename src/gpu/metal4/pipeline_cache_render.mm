// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "pipeline_cache_internal.h"
#include "xello/base/logging.h"

#include <pthread/qos.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

namespace xello::gpu::metal4 {

MTL4RenderPipelineDescriptor* PipelineCache::Impl::BuildPipelineDescriptor(
    const CompiledShaderEntry& vs, const CompiledShaderEntry* ps, const RenderPipelineKey& key,
    bool unspecialized) const {
  MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];

  MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
  vs_fn.library = vs.library;
  vs_fn.name = [NSString stringWithUTF8String:vs.entry_point_name.c_str()];
  desc.vertexFunctionDescriptor = vs_fn;

  const bool skip_ps_for_depth_only =
      key.depth_only_pass && !key.rov_edram_mode &&
      (ps == nullptr || (!ps->metadata.uses_kill && !ps->metadata.writes_depth &&
                         !ps->metadata.uses_memexport && !key.alpha_test_enable));
  if (key.rasterization_enabled && skip_ps_for_depth_only) {
    desc.fragmentFunctionDescriptor = nil;
    desc.rasterizationEnabled = YES;
  } else if (key.rasterization_enabled && ps != nullptr && ps->library != nil) {
    MTL4LibraryFunctionDescriptor* ps_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    ps_fn.library = ps->library;
    ps_fn.name = [NSString stringWithUTF8String:ps->entry_point_name.c_str()];
    desc.fragmentFunctionDescriptor = ps_fn;
    desc.rasterizationEnabled = YES;
  } else {
    desc.fragmentFunctionDescriptor = nil;
    desc.rasterizationEnabled = NO;
  }

  desc.rasterSampleCount = std::max<NSUInteger>(1U, key.sample_count);
  // D3D9-GAP-05: Xenos RB_COLORCONTROL::alpha_to_mask_enable (D3DRS_ALPHATOMASKENABLE) maps to
  // native Metal 4.1 alpha-to-coverage on the Tier-A hardware color path.
  desc.alphaToCoverageState = (!key.rov_edram_mode && !key.depth_only_pass &&
                               key.alpha_to_coverage && key.rasterization_enabled)
                                  ? MTL4AlphaToCoverageStateEnabled
                                  : MTL4AlphaToCoverageStateDisabled;

  if (key.rov_edram_mode) {
    // Tier-B ROV fragment shaders return void and write directly to 10 MiB raw eDRAM
    // [[buffer(5), raster_order_group(0)]] with no hardware color attachments.
    desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
  } else {
    desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
    if (key.rasterization_enabled && !key.depth_only_pass) {
      const std::uint8_t mask = (key.color_target_mask != 0U) ? key.color_target_mask : 0x1U;
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        if ((mask & (1U << i)) == 0U) {
          continue;
        }
        MTL4RenderPipelineColorAttachmentDescriptor* att = desc.colorAttachments[i];
        const ColorAttachmentBlendKey& cfg = key.attachments[i];
        att.pixelFormat = MapXenosColorRenderTargetFormat(cfg.format);
        const bool prog_blend =
            (ps != nullptr) && ((ps->programmable_blend_rt_mask & (1U << i)) != 0U);
        if (prog_blend) {
          // Programmable Blending ([[color(n)]]) executes Xenos 7e3 / PWL / 16_EXPAND blending
          // directly inside Apple Silicon Tile Memory; fixed-function hardware blend stays off.
          att.blendingState = MTL4BlendStateDisabled;
          att.writeMask = MapWriteMask(cfg.write_mask);
        } else if (unspecialized) {
          // Defer all 8 blend/write-mask states via Metal 4.1 *Unspecialized enums so a single
          // compiled base PSO can specialize ANY blend mode or write mask via
          // newRenderPipelineStateBySpecializationWithDescriptor:pipeline:error: in <1-2 ms!
          // Until specialized, Metal evaluates these as Disabled/One/Zero/Add/MaskAll (identical
          // to opaque full-write-mask rendering on Frame 1).
          att.blendingState = MTL4BlendStateUnspecialized;
          att.sourceRGBBlendFactor = MTLBlendFactorUnspecialized;
          att.destinationRGBBlendFactor = MTLBlendFactorUnspecialized;
          att.rgbBlendOperation = MTLBlendOperationUnspecialized;
          att.sourceAlphaBlendFactor = MTLBlendFactorUnspecialized;
          att.destinationAlphaBlendFactor = MTLBlendFactorUnspecialized;
          att.alphaBlendOperation = MTLBlendOperationUnspecialized;
          att.writeMask = MTLColorWriteMaskUnspecialized;
        } else {
          att.blendingState = cfg.blend_enabled ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
          att.sourceRGBBlendFactor = MapBlendFactor(cfg.src_rgb);
          att.destinationRGBBlendFactor = MapBlendFactor(cfg.dst_rgb);
          att.rgbBlendOperation = MapBlendOp(cfg.rgb_op);
          att.sourceAlphaBlendFactor = MapBlendFactor(cfg.src_alpha);
          att.destinationAlphaBlendFactor = MapBlendFactor(cfg.dst_alpha);
          att.alphaBlendOperation = MapBlendOp(cfg.alpha_op);
          att.writeMask = MapWriteMask(cfg.write_mask);
        }
      }
    }
  }

  const char* tag = key.rov_edram_mode ? "RovPSO" : (unspecialized ? "UnspecPSO" : "SpecPSO");
  const std::uint64_t state_hash = ComputeDeterministicPipelineStateHash(key, unspecialized);
  desc.label = [NSString stringWithFormat:@"Xello-%s-VS%016llX-PS%016llX-S%016llX", tag,
                                          static_cast<unsigned long long>(key.vs_hash),
                                          static_cast<unsigned long long>(key.ps_hash),
                                          static_cast<unsigned long long>(state_hash)];
  return desc;
}

RenderPipelineLookupResult PipelineCache::GetOrCreateRenderPipeline(
    const RenderPipelineKey& raw_key) {
  RenderPipelineLookupResult result{};
  if (!impl_->initialized || impl_->compiler == nil) {
    result.error_message = "PipelineCache is not initialized";
    return result;
  }

  const auto call_t0 = std::chrono::steady_clock::now();
  ScopedPipelineLatencyGuard latency_guard(impl_.get(), call_t0);

  RenderPipelineKey key{};
  BasePipelineKey base_key{};
  std::uint8_t active_mask = 0U;
  std::uint8_t prog_rt_mask = 0U;
  std::array<ucode::EdramBlendMode, 4U> effective_blend_modes = {
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
  };
  std::uint16_t packed_modes = 0U;
  std::uint16_t eff_flat_mask = 0U;
  std::uint16_t eff_centroid_mask = 0U;

  id<MTLRenderPipelineState> base_pso = nil;
  id<MTLRenderPipelineState> cached_base_pso = nil;
  std::uint64_t base_handle = 0U;
  CompiledShaderEntry vs_copy{};
  CompiledShaderEntry ps_copy{};
  bool has_ps = false;
  bool need_ps_blend_variant = false;
  bool need_ps_rov_variant = false;
  bool need_vs_void_memexport_variant = false;
  bool need_vs_custom_variant = false;
  bool need_schedule_spec = false;
  bool want_schedule_spec_on_base_hit = false;
  bool has_any_hw_blend_rt = false;
  bool has_any_prog_blend_rt = false;
  bool build_direct_specialized = false;
  bool can_use_unspecialized_base = false;
  bool ps_can_synthesize_prog_blend = false;
  id<MTLLibrary> vs_compat_library = nil;
  std::string vs_compat_entry_point;

  id<MTL4Compiler> active_compiler = nil;
  id<MTL4Compiler> active_lib_compiler = nil;
  NSArray<id<MTL4Archive>>* active_lookup_archives = nil;
  MTL4CompilerTaskOptions* active_task_options = nil;
  dispatch_queue_t spec_queue = nil;
  dispatch_group_t spec_group = nil;
  std::shared_ptr<CompilerConcurrencyGate> captured_spec_gate;
  std::uint64_t captured_gen = 0U;

  {
    std::shared_lock lock(impl_->mutex);
    if (!impl_->initialized || impl_->compiler == nil) {
      latency_guard.armed = false;
      result.error_message = "PipelineCache is not initialized";
      return result;
    }
    active_compiler = impl_->compiler;
    active_lib_compiler =
        (impl_->library_compiler != nil) ? impl_->library_compiler : impl_->compiler;
    active_lookup_archives = impl_->lookup_archives;
    active_task_options = impl_->task_options;
    captured_gen = impl_->cache_generation;

    // Resolve PS metadata early (single O(1) lookup, zero allocations) so we can canonicalize
    // `raw_key` BEFORE querying `specialized_psos`, `unspecialized_psos`, and `MTL4Archive`.
    const CompiledShaderEntry* base_ps_ptr = nullptr;
    if (raw_key.rasterization_enabled) {
      if (const auto base_ps_it = impl_->shaders.find(raw_key.ps_hash);
          base_ps_it != impl_->shaders.end()) {
        base_ps_ptr = &base_ps_it->second;
      }
    }
    const ucode::ShaderMetadata* ps_meta_ptr =
        (base_ps_ptr != nullptr) ? &base_ps_ptr->metadata : nullptr;
    const std::uint8_t base_ps_prog_mask =
        (base_ps_ptr != nullptr) ? base_ps_ptr->programmable_blend_rt_mask : 0U;
    ps_can_synthesize_prog_blend = (base_ps_ptr != nullptr) && !base_ps_ptr->raw_dwords.empty();

    key = CanonicalizeRenderPipelineKey(raw_key, ps_meta_ptr, base_ps_prog_mask,
                                        ps_can_synthesize_prog_blend);
    eff_flat_mask = key.interpolator_flat_mask;
    eff_centroid_mask = key.interpolator_centroid_mask;

    // Fast path 1: specialized PSO already compiled and ready (reader-only shared_lock + atomic!).
    if (const auto spec_it = impl_->specialized_psos.find(key);
        spec_it != impl_->specialized_psos.end()) {
      impl_->cache_hits.fetch_add(1U, std::memory_order_relaxed);
      result.ok = true;
      result.cache_hit = true;
      result.is_specialized = true;
      result.pipeline_handle = spec_it->second.handle;
      return result;
    }

    // Look up required shader libraries via const pointers first so warm unspecialized_psos hits
    // never deep-copy raw_dwords / metadata vectors!
    const CompiledShaderEntry* vs_ptr = nullptr;
    const CompiledShaderEntry* ps_ptr = nullptr;
    if (!key.rasterization_enabled) {
      ucode::EmitOptions void_opts{};
      void_opts.rasterization_disabled_memexport = true;
      void_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
      const ShaderVariantKey void_vs_key = MakeShaderVariantKey(key.vs_hash, void_opts);
      if (const auto vvit = impl_->shader_variants.find(void_vs_key);
          vvit != impl_->shader_variants.end()) {
        vs_ptr = &vvit->second;
      } else if (const auto vs_it = impl_->shaders.find(key.vs_hash);
                 vs_it != impl_->shaders.end()) {
        vs_ptr = &vs_it->second;
        need_vs_void_memexport_variant =
            !vs_ptr->is_rasterization_disabled_memexport && !vs_ptr->raw_dwords.empty();
      } else {
        result.error_message = "Vertex shader not compiled in PipelineCache";
        return result;
      }
    } else if (key.emit_user_clip_planes) {
      ucode::EmitOptions custom_vs_opts{};
      custom_vs_opts.use_rgb_texture_buffers_vfetch =
          impl_->config.enable_rgb_vfetch_texture_buffers;
      custom_vs_opts.emit_user_clip_planes = key.emit_user_clip_planes;
      const ShaderVariantKey custom_vs_key = MakeShaderVariantKey(key.vs_hash, custom_vs_opts);
      if (const auto vvit = impl_->shader_variants.find(custom_vs_key);
          vvit != impl_->shader_variants.end()) {
        vs_ptr = &vvit->second;
      } else if (const auto vs_it = impl_->shaders.find(key.vs_hash);
                 vs_it != impl_->shaders.end()) {
        vs_ptr = &vs_it->second;
        need_vs_custom_variant = !vs_ptr->raw_dwords.empty();
      } else {
        result.error_message = "Vertex shader not compiled in PipelineCache";
        return result;
      }
    } else {
      const auto vs_it = impl_->shaders.find(key.vs_hash);
      if (vs_it == impl_->shaders.end()) {
        result.error_message = "Vertex shader not compiled in PipelineCache";
        return result;
      }
      vs_ptr = &vs_it->second;
    }

    active_mask = (key.rasterization_enabled && !key.rov_edram_mode && !key.depth_only_pass)
                      ? ((key.color_target_mask != 0U)
                             ? static_cast<std::uint8_t>(key.color_target_mask & 0xFU)
                             : static_cast<std::uint8_t>(0x1U))
                      : static_cast<std::uint8_t>(0U);
    const std::uint8_t ps_rt_mask = (ps_meta_ptr != nullptr && ps_meta_ptr->color_target_mask != 0U)
                                        ? ps_meta_ptr->color_target_mask
                                        : static_cast<std::uint8_t>(0x1U);
    prog_rt_mask = static_cast<std::uint8_t>(active_mask & ps_rt_mask);
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      effective_blend_modes[i] = ((prog_rt_mask & (1U << i)) != 0U)
                                     ? EffectiveAttachmentBlendMode(key.attachments[i])
                                     : ucode::EdramBlendMode::kNone;
    }
    packed_modes = key.rov_edram_mode ? 0U : PackBlendModesKey(effective_blend_modes, prog_rt_mask);
    base_key = MakeBasePipelineKey(key, packed_modes);

    if (key.rasterization_enabled) {
      // `key.ps_hash == 0U` after canonicalization iff `skip_ps_for_depth_only` dropped the PS
      // (depth-only pass with no kill/writes_depth/memexport/alpha_test). Still validate raw PS
      // existence if the caller supplied an uncompiled non-zero `raw_key.ps_hash`.
      if (key.depth_only_pass && !key.rov_edram_mode && key.ps_hash == 0U) {
        if (raw_key.ps_hash != 0U && base_ps_ptr == nullptr) {
          result.error_message = "Pixel shader not compiled in PipelineCache";
          return result;
        }
        has_ps = false;
      } else if (key.rov_edram_mode) {
        ucode::EmitOptions rov_opts{};
        rov_opts.rov_edram_mode = true;
        rov_opts.param_gen_enable = key.param_gen_enable;
        rov_opts.param_gen_pos =
            key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U);
        rov_opts.ps_point_sprite_coord_input = key.ps_point_sprite_coord_input;
        rov_opts.interpolator_flat_mask = eff_flat_mask;
        rov_opts.interpolator_centroid_mask = eff_centroid_mask;
        const ShaderVariantKey rov_vkey = MakeShaderVariantKey(key.ps_hash, rov_opts);
        if (const auto rvit = impl_->shader_variants.find(rov_vkey);
            rvit != impl_->shader_variants.end()) {
          ps_ptr = &rvit->second;
          has_ps = true;
        } else if (base_ps_ptr != nullptr) {
          ps_ptr = base_ps_ptr;
          has_ps = true;
          need_ps_rov_variant =
              (!ps_ptr->uses_rov_edram || key.param_gen_enable || key.ps_point_sprite_coord_input ||
               eff_flat_mask != 0U || eff_centroid_mask != 0U) &&
              !ps_ptr->raw_dwords.empty();
        } else {
          result.error_message = "Pixel shader not compiled in PipelineCache";
          return result;
        }
      } else {
        if (base_ps_ptr == nullptr) {
          result.error_message = "Pixel shader not compiled in PipelineCache";
          return result;
        }
        ps_ptr = base_ps_ptr;
        has_ps = true;

        const bool needs_custom_ps_variant =
            (packed_modes != 0U || key.param_gen_enable || key.ps_point_sprite_coord_input ||
             eff_flat_mask != 0U || eff_centroid_mask != 0U || key.dual_source_rt0);
        if (needs_custom_ps_variant && !ps_ptr->raw_dwords.empty()) {
          const PsVariantKey pv_key{
              .ps_hash = key.ps_hash,
              .packed_blend_modes = packed_modes,
              .param_gen_enable = key.param_gen_enable,
              .param_gen_pos =
                  key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U),
              .ps_point_sprite_coord_input = key.ps_point_sprite_coord_input,
              .interpolator_flat_mask = eff_flat_mask,
              .interpolator_centroid_mask = eff_centroid_mask,
              .dual_source_rt0 = key.dual_source_rt0,
          };
          if (const auto pv_it = impl_->ps_blend_variants.find(pv_key);
              pv_it != impl_->ps_blend_variants.end()) {
            ps_ptr = &pv_it->second;
          } else {
            need_ps_blend_variant = true;
          }
        }
      }
    }

    const std::uint8_t ps_prog_mask = (ps_ptr != nullptr) ? ps_ptr->programmable_blend_rt_mask : 0U;
    if (!key.rov_edram_mode && !key.depth_only_pass) {
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        if ((active_mask & (1U << i)) == 0U) {
          continue;
        }
        const bool is_prog = ((ps_prog_mask & (1U << i)) != 0U) ||
                             (ps_can_synthesize_prog_blend &&
                              (effective_blend_modes[i] != ucode::EdramBlendMode::kNone));
        if (is_prog) {
          has_any_prog_blend_rt = true;
        } else {
          has_any_hw_blend_rt = true;
        }
      }
    }

    // [P1-GPU-08] Force synchronous specialized PSO linking whenever fixed-function blending,
    // programmable blending, dual-source SRC1, or partial write masks are active (or async
    // specialization is disabled) so single-shot RTT passes never bake opaque unblended frames.
    // Keep async specialization on QOS_CLASS_UTILITY for opaque full-write-mask HW draws.
    build_direct_specialized = RequiresDirectSpecializedRenderPipeline(
        key, impl_->config.enable_async_specialization, ps_prog_mask);
    can_use_unspecialized_base = key.rasterization_enabled && !key.rov_edram_mode &&
                                 !key.depth_only_pass && has_any_hw_blend_rt &&
                                 !has_any_prog_blend_rt && !key.dual_source_rt0;

    // Fast path 2: unspecialized base PSO already cached!
    // - Opaque full-write-mask / ROV / depth-only draws reuse `base_pso` directly and schedule
    //   async specialization on QOS_CLASS_UTILITY if applicable.
    // - Blended / partial-write-mask HW draws (`build_direct_specialized &&
    //   can_use_unspecialized_base`) reuse `base_pso` for <1-2 ms synchronous specialization via
    //   `newRenderPipelineStateBySpecializationWithDescriptor:pipeline:error:` (preserving 100%
    //   Frame-1 blend & write-mask accuracy without a 100-480 ms full AGX recompile!).
    if (!build_direct_specialized) {
      if (const auto base_it = impl_->unspecialized_psos.find(base_key);
          base_it != impl_->unspecialized_psos.end()) {
        impl_->cache_hits.fetch_add(1U, std::memory_order_relaxed);
        base_pso = base_it->second.pso;
        base_handle = base_it->second.handle;
        result.cache_hit = true;
        const bool can_schedule = impl_->config.enable_async_specialization &&
                                  key.rasterization_enabled && !key.rov_edram_mode &&
                                  has_any_hw_blend_rt &&
                                  !impl_->in_flight_specializations.contains(key) &&
                                  !impl_->shutting_down.load(std::memory_order_acquire) &&
                                  impl_->utility_queue != nil && impl_->spec_group != nil;
        const bool need_count_unspec = !base_it->second.counted_as_unspecialized;
        if (!can_schedule && !need_count_unspec) {
          result.ok = true;
          result.is_specialized = !has_any_hw_blend_rt;
          result.pipeline_handle = base_handle;
          return result;
        }
        want_schedule_spec_on_base_hit = true;
        vs_copy = *vs_ptr;
        if (has_ps && ps_ptr != nullptr) {
          ps_copy = *ps_ptr;
        }
        if (base_it->second.vs_compat_library != nil) {
          vs_copy.library = base_it->second.vs_compat_library;
          vs_copy.entry_point_name = base_it->second.vs_compat_entry_point;
          vs_copy.metadata.interpolator_mask = 0xFFFFU;
          vs_compat_library = base_it->second.vs_compat_library;
          vs_compat_entry_point = base_it->second.vs_compat_entry_point;
        }
      }
    } else if (can_use_unspecialized_base && !need_vs_void_memexport_variant &&
               !need_vs_custom_variant && !need_ps_rov_variant && !need_ps_blend_variant) {
      if (const auto base_it = impl_->unspecialized_psos.find(base_key);
          base_it != impl_->unspecialized_psos.end() && base_it->second.pso != nil) {
        cached_base_pso = base_it->second.pso;
        vs_copy = *vs_ptr;
        if (has_ps && ps_ptr != nullptr) {
          ps_copy = *ps_ptr;
        }
        if (base_it->second.vs_compat_library != nil) {
          vs_copy.library = base_it->second.vs_compat_library;
          vs_copy.entry_point_name = base_it->second.vs_compat_entry_point;
          vs_copy.metadata.interpolator_mask = 0xFFFFU;
          vs_compat_library = base_it->second.vs_compat_library;
          vs_compat_entry_point = base_it->second.vs_compat_entry_point;
        }
      }
    }

    if (base_pso == nil && cached_base_pso == nil) {
      vs_copy = *vs_ptr;
      if (has_ps && ps_ptr != nullptr) {
        ps_copy = *ps_ptr;
      }
    }
  }

  if (want_schedule_spec_on_base_hit) {
    std::unique_lock lock(impl_->mutex);
    if (const auto base_mut_it = impl_->unspecialized_psos.find(base_key);
        base_mut_it != impl_->unspecialized_psos.end() &&
        !base_mut_it->second.counted_as_unspecialized) {
      base_mut_it->second.counted_as_unspecialized = true;
      ++impl_->compiled_unspecialized_psos;
    }
    if (const auto spec_it = impl_->specialized_psos.find(key);
        spec_it != impl_->specialized_psos.end()) {
      result.ok = true;
      result.is_specialized = true;
      result.pipeline_handle = spec_it->second.handle;
      return result;
    }
    if (impl_->initialized && impl_->config.enable_async_specialization &&
        key.rasterization_enabled && !key.rov_edram_mode && has_any_hw_blend_rt &&
        !impl_->shutting_down.load(std::memory_order_acquire) &&
        impl_->cache_generation == captured_gen &&
        !impl_->in_flight_specializations.contains(key) && impl_->utility_queue != nil &&
        impl_->spec_group != nil) {
      impl_->in_flight_specializations.insert(key);
      spec_queue = impl_->utility_queue;
      spec_group = impl_->spec_group;
      captured_spec_gate = impl_->compiler_gate;
      dispatch_group_enter(spec_group);
      need_schedule_spec = true;
    }
  }

  // Fast Path 2B: Synchronous specialization from an ALREADY-CACHED unspecialized base PSO!
  // Patches only the blend/write-mask epilogue (<1-2 ms) while delivering 100% exact Frame-1
  // blending and write masks ([P1-GPU-08]).
  if (base_pso == nil && cached_base_pso != nil) {
    @autoreleasepool {
      const auto t0 = std::chrono::steady_clock::now();
      MTL4RenderPipelineDescriptor* spec_desc = impl_->BuildPipelineDescriptor(
          vs_copy, has_ps ? &ps_copy : nullptr, key, /*unspecialized=*/false);
      const bool used_lookup_archive =
          (active_lookup_archives != nil) || (active_task_options != nil);
      bool hit_warm_archive_binary = false;
      bool used_fast_spec = false;
      bool harvested = false;
      NSError* spec_err = nil;
      id<MTLRenderPipelineState> spec_pso = nil;
      if (active_lookup_archives != nil) {
        spec_pso = LookupRenderPipelineInArchives(active_lookup_archives, spec_desc);
        if (spec_pso != nil) {
          hit_warm_archive_binary = true;
        }
      }
      if (spec_pso == nil) {
        NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                       active_lib_compiler);
        spec_pso =
            [lease.compiler newRenderPipelineStateBySpecializationWithDescriptor:spec_desc
                                                                        pipeline:cached_base_pso
                                                                           error:&spec_err];
        if (spec_pso != nil) {
          used_fast_spec = true;
        } else {
          spec_err = nil;
          spec_pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                                      compilerTaskOptions:active_task_options
                                                                    error:&spec_err];
          harvested = (spec_pso != nil && lease.harvests_to_serializer);
        }
      }
      const auto t1 = std::chrono::steady_clock::now();
      result.cold_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      if (used_lookup_archive) {
        impl_->archive_lookup_enabled_compiles.fetch_add(1U, std::memory_order_relaxed);
      }
      if (hit_warm_archive_binary) {
        impl_->archive_binary_hits.fetch_add(1U, std::memory_order_relaxed);
      }

      if (spec_pso == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (spec_err != nil && spec_err.localizedDescription != nil)
                ? std::string([spec_err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to specialize render pipeline");
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: fast PSO specialization failed (VS={:016X} PS={:016X}): {}",
                        key.vs_hash, key.ps_hash, result.error_message);
        return result;
      }

      if (used_fast_spec) {
        impl_->fast_specializations.fetch_add(1U, std::memory_order_relaxed);
      }

      std::scoped_lock lock(impl_->mutex);
      if (!hit_warm_archive_binary && harvested && active_compiler == impl_->compiler) {
        ++impl_->pipelines_harvested_in_serializer;
      }
      const auto [it, inserted] = impl_->specialized_psos.try_emplace(key);
      if (inserted) {
        const std::uint64_t handle = impl_->RegisterPipelineHandleLocked(spec_pso);
        it->second = CachedPipelineEntry{
            .handle = handle,
            .pso = spec_pso,
            .vs_compat_library = vs_compat_library,
            .vs_compat_entry_point = vs_compat_entry_point,
            .counted_as_unspecialized = false,
        };
        ++impl_->specialized_pso_count;
        PushLatencySample(impl_->cold_pso_compile_ms, impl_->cold_pso_compile_cursor,
                          result.cold_compile_ms);
      }
      result.ok = true;
      result.is_specialized = true;
      result.pipeline_handle = it->second.handle;
      return result;
    }
  }

  // Synthesize & cache `vertex void xenos_vs_memexport_main` when rasterization is disabled
  // (e.g. Xenos EdramMode::kNop memexport draws) so Apple Silicon Metal 4.1 accepts
  // rasterizationEnabled = NO with 0 "writable resources in non-void vertex function" warnings.
  if (base_pso == nil && !key.rasterization_enabled && need_vs_void_memexport_variant) {
    ucode::EmitOptions void_opts{};
    void_opts.rasterization_disabled_memexport = true;
    void_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    const ucode::CompiledShader rebuilt_vs =
        ucode::CompileUcodeToMsl4(vs_copy.raw_dwords, ucode::ShaderType::kVertex, void_opts);
    if (!rebuilt_vs.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message =
          "Failed to emit rasterization-disabled void VS variant: " + rebuilt_vs.error;
      return result;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_vs.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString stringWithFormat:@"Xello-VSMemExpVoid-%016llX",
                                                 static_cast<unsigned long long>(key.vs_hash)];
      NSError* err = nil;
      id<MTLLibrary> void_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (void_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (err != nil && err.localizedDescription != nil)
                ? std::string([err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to compile rasterization-disabled void VS");
        return result;
      }
      vs_copy.library = void_lib;
      vs_copy.entry_point_name = rebuilt_vs.entry_point_name;
      vs_copy.memexport_info = rebuilt_vs.memexport_info;
      vs_copy.is_rasterization_disabled_memexport = true;
      std::scoped_lock lock(impl_->mutex);
      impl_->shader_variants.emplace(MakeShaderVariantKey(key.vs_hash, void_opts), vs_copy);
    }
  }

  // Synthesize & cache custom VS variant when User Clip Planes are active.
  if (base_pso == nil && key.rasterization_enabled && need_vs_custom_variant) {
    ucode::EmitOptions custom_vs_opts{};
    custom_vs_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    custom_vs_opts.emit_user_clip_planes = key.emit_user_clip_planes;
    const ucode::CompiledShader rebuilt_vs =
        ucode::CompileUcodeToMsl4(vs_copy.raw_dwords, ucode::ShaderType::kVertex, custom_vs_opts);
    if (!rebuilt_vs.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit custom VS variant: " + rebuilt_vs.error;
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "PipelineCache: custom VS variant emit failed (VS={:016X}): {}", key.vs_hash,
                      result.error_message);
      return result;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_vs.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-VSCustom-%016llX", static_cast<unsigned long long>(key.vs_hash)];
      NSError* err = nil;
      id<MTLLibrary> custom_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc
                                                                          error:&err];
      if (custom_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (err != nil && err.localizedDescription != nil)
                ? std::string([err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to compile custom VS variant");
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: custom VS variant compile failed (VS={:016X}): {}",
                        key.vs_hash, result.error_message);
        return result;
      }
      vs_copy.library = custom_lib;
      vs_copy.entry_point_name = rebuilt_vs.entry_point_name;
      vs_copy.metadata = rebuilt_vs.ir_module.metadata;
      vs_copy.rgb_vfetch_bindings = rebuilt_vs.rgb_vfetch_bindings;
      vs_copy.memexport_info = rebuilt_vs.memexport_info;
      std::scoped_lock lock(impl_->mutex);
      impl_->shader_variants.emplace(MakeShaderVariantKey(key.vs_hash, custom_vs_opts), vs_copy);
    }
  }

  // Synthesize & cache Tier-B Bit-Exact ROV PS variant when key.rov_edram_mode == true.
  if (base_pso == nil && has_ps && need_ps_rov_variant) {
    ucode::EmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    rov_opts.param_gen_enable = key.param_gen_enable;
    rov_opts.param_gen_pos =
        key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U);
    rov_opts.ps_point_sprite_coord_input = key.ps_point_sprite_coord_input;
    rov_opts.interpolator_flat_mask = eff_flat_mask;
    rov_opts.interpolator_centroid_mask = eff_centroid_mask;
    const ucode::CompiledShader rebuilt_ps =
        ucode::CompileUcodeToMsl4(ps_copy.raw_dwords, ucode::ShaderType::kPixel, rov_opts);
    if (!rebuilt_ps.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit Tier-B ROV PS variant: " + rebuilt_ps.error;
      return result;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_ps.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-PSRov-%016llX", static_cast<unsigned long long>(key.ps_hash)];
      NSError* err = nil;
      id<MTLLibrary> rov_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (rov_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message = (err != nil && err.localizedDescription != nil)
                                   ? std::string([err.localizedDescription UTF8String])
                                   : std::string("MTL4Compiler failed to compile Tier-B ROV PS");
        return result;
      }
      ps_copy.library = rov_lib;
      ps_copy.entry_point_name = rebuilt_ps.entry_point_name;
      ps_copy.programmable_blend_rt_mask = 0U;
      ps_copy.uses_rov_edram = true;
      ps_copy.memexport_info = rebuilt_ps.memexport_info;
      std::scoped_lock lock(impl_->mutex);
      impl_->shader_variants.emplace(MakeShaderVariantKey(key.ps_hash, rov_opts), ps_copy);
    }
  }

  // Synthesize & cache Programmable Blending / param_gen / point-sprite PS variant.
  if (base_pso == nil && has_ps && need_ps_blend_variant) {
    ucode::EmitOptions prog_opts{};
    prog_opts.rt_blend_modes = effective_blend_modes;
    prog_opts.edram_blend_rt_mask = prog_rt_mask;
    prog_opts.enable_programmable_blend_read = true;
    prog_opts.param_gen_enable = key.param_gen_enable;
    prog_opts.param_gen_pos =
        key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U);
    prog_opts.ps_point_sprite_coord_input = key.ps_point_sprite_coord_input;
    prog_opts.interpolator_flat_mask = eff_flat_mask;
    prog_opts.interpolator_centroid_mask = eff_centroid_mask;
    prog_opts.dual_source_blend_rt0 = key.dual_source_rt0;
    const ucode::CompiledShader rebuilt_ps =
        ucode::CompileUcodeToMsl4(ps_copy.raw_dwords, ucode::ShaderType::kPixel, prog_opts);
    if (!rebuilt_ps.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit PS variant: " + rebuilt_ps.error;
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "PipelineCache: PS variant emit failed (PS={:016X}): {}", key.ps_hash,
                      result.error_message);
      return result;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_ps.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-PSVariant-%016llX-%04X-P%u%s",
                           static_cast<unsigned long long>(key.ps_hash), packed_modes,
                           key.param_gen_enable ? static_cast<unsigned>(key.param_gen_pos) : 0U,
                           key.dual_source_rt0 ? "-DS1" : ""];
      NSError* err = nil;
      id<MTLLibrary> prog_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (prog_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message = (err != nil && err.localizedDescription != nil)
                                   ? std::string([err.localizedDescription UTF8String])
                                   : std::string("MTL4Compiler failed to compile PS variant");
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: PS variant compile failed (PS={:016X}): {}", key.ps_hash,
                        result.error_message);
        return result;
      }
      ps_copy.library = prog_lib;
      ps_copy.entry_point_name = rebuilt_ps.entry_point_name;
      ps_copy.programmable_blend_rt_mask = rebuilt_ps.programmable_blend_rt_mask;
      std::scoped_lock lock(impl_->mutex);
      impl_->ps_blend_variants.emplace(
          PsVariantKey{
              .ps_hash = key.ps_hash,
              .packed_blend_modes = packed_modes,
              .param_gen_enable = key.param_gen_enable,
              .param_gen_pos =
                  key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U),
              .ps_point_sprite_coord_input = key.ps_point_sprite_coord_input,
              .interpolator_flat_mask = eff_flat_mask,
              .interpolator_centroid_mask = eff_centroid_mask,
              .dual_source_rt0 = key.dual_source_rt0,
          },
          ps_copy);
    }
    has_any_hw_blend_rt = false;
    has_any_prog_blend_rt = false;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((active_mask & (1U << i)) == 0U) {
        continue;
      }
      if ((ps_copy.programmable_blend_rt_mask & (1U << i)) != 0U) {
        has_any_prog_blend_rt = true;
      } else {
        has_any_hw_blend_rt = true;
      }
    }
    build_direct_specialized = RequiresDirectSpecializedRenderPipeline(
        key, impl_->config.enable_async_specialization, ps_copy.programmable_blend_rt_mask);
    can_use_unspecialized_base = key.rasterization_enabled && !key.rov_edram_mode &&
                                 !key.depth_only_pass && has_any_hw_blend_rt &&
                                 !has_any_prog_blend_rt && !key.dual_source_rt0;
  }

  // Cold miss: if PS expects interpolators absent from VS, re-emit VS with all interpolators
  // declared so arbitrary VS/PS pairings link cleanly under Metal 4.1 (cached in shader_variants
  // and attached to unspecialized_psos so subsequent blend variants share the compat VS library).
  if (base_pso == nil && has_ps &&
      ((static_cast<std::uint32_t>(ps_copy.metadata.interpolator_mask) &
        ~static_cast<std::uint32_t>(vs_copy.metadata.interpolator_mask)) != 0U) &&
      !vs_copy.raw_dwords.empty()) {
    ucode::EmitOptions compat_opts{};
    compat_opts.emit_all_interpolators = true;
    compat_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    compat_opts.emit_user_clip_planes = key.emit_user_clip_planes;
    const ShaderVariantKey compat_key = MakeShaderVariantKey(key.vs_hash, compat_opts);
    bool found_cached_compat = false;
    {
      std::shared_lock lock(impl_->mutex);
      if (const auto cit = impl_->shader_variants.find(compat_key);
          cit != impl_->shader_variants.end()) {
        vs_copy = cit->second;
        vs_compat_library = cit->second.library;
        vs_compat_entry_point = cit->second.entry_point_name;
        found_cached_compat = true;
      }
    }
    if (!found_cached_compat) {
      const ucode::CompiledShader rebuilt =
          ucode::CompileUcodeToMsl4(vs_copy.raw_dwords, ucode::ShaderType::kVertex, compat_opts);
      if (!rebuilt.ok) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message = "Failed to emit VS interpolator-compat variant: " + rebuilt.error;
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: VS compat variant emit failed (VS={:016X}): {}",
                        key.vs_hash, result.error_message);
        return result;
      }
      @autoreleasepool {
        MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
        lib_desc.source = [NSString stringWithUTF8String:rebuilt.msl_source.c_str()];
        lib_desc.options = MakeMsl41CompileOptions();
        lib_desc.name = [NSString stringWithFormat:@"Xello-VSCompat-%016llX",
                                                   static_cast<unsigned long long>(key.vs_hash)];
        NSError* err = nil;
        id<MTLLibrary> compat_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc
                                                                            error:&err];
        if (compat_lib == nil) {
          std::scoped_lock lock(impl_->mutex);
          ++impl_->compile_failures;
          result.error_message =
              (err != nil && err.localizedDescription != nil)
                  ? std::string([err.localizedDescription UTF8String])
                  : std::string("MTL4Compiler failed to compile VS interpolator-compat variant");
          XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                          "PipelineCache: VS compat variant compile failed (VS={:016X}): {}",
                          key.vs_hash, result.error_message);
          return result;
        }
        vs_copy.library = compat_lib;
        vs_copy.entry_point_name = rebuilt.entry_point_name;
        vs_copy.metadata.interpolator_mask = 0xFFFFU;
        vs_compat_library = compat_lib;
        vs_compat_entry_point = rebuilt.entry_point_name;
        std::scoped_lock lock(impl_->mutex);
        impl_->shader_variants.emplace(compat_key, vs_copy);
      }
    }
  }

  // Cold miss: build render pipeline synchronously via MTL4Compiler.
  // For HW-blended / partial-write-mask pipelines (`build_direct_specialized &&
  // can_use_unspecialized_base`), first check warm `active_lookup_archive` for `spec_desc`; on a
  // cold miss, compile and cache the reusable unspecialized `base_pso` ONCE and immediately
  // specialize `spec_pso` from it so Encounter #1 delivers 100% Frame-1 blend accuracy AND
  // Encounters #2..#N for any other blend/write-mask state hit the <1-2 ms specialization path!
  if (base_pso == nil) {
    @autoreleasepool {
      const auto t0 = std::chrono::steady_clock::now();
      const bool used_lookup_archive =
          (active_lookup_archives != nil) || (active_task_options != nil);

      if (build_direct_specialized) {
        MTL4RenderPipelineDescriptor* spec_desc = impl_->BuildPipelineDescriptor(
            vs_copy, has_ps ? &ps_copy : nullptr, key, /*unspecialized=*/false);
        bool hit_warm_archive_binary = false;
        bool hit_base_archive_binary = false;
        bool used_fast_spec_from_archive = false;
        bool seeded_base_harvested = false;
        bool spec_harvested = false;
        NSError* error = nil;
        id<MTLRenderPipelineState> spec_pso = nil;
        id<MTLRenderPipelineState> seeded_base_pso = nil;

        if (active_lookup_archives != nil) {
          // Resolve directly from the thread-safe read-only MTL4Archives FIRST with zero
          // compiler_serializer_mutex lock so warm archive binary hits never block behind E-core
          // specialization or FlushTitleArchiveAsync().
          spec_pso = LookupRenderPipelineInArchives(active_lookup_archives, spec_desc);
          if (spec_pso != nil) {
            hit_warm_archive_binary = true;
          }
        }

        if (spec_pso == nil && can_use_unspecialized_base) {
          MTL4RenderPipelineDescriptor* base_desc = impl_->BuildPipelineDescriptor(
              vs_copy, has_ps ? &ps_copy : nullptr, key, /*unspecialized=*/true);
          if (active_lookup_archives != nil) {
            seeded_base_pso = LookupRenderPipelineInArchives(active_lookup_archives, base_desc);
            if (seeded_base_pso != nil) {
              hit_base_archive_binary = true;
            }
          }
          NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                         active_lib_compiler);
          if (seeded_base_pso == nil) {
            NSError* base_err = nil;
            seeded_base_pso =
                [lease.compiler newRenderPipelineStateWithDescriptor:base_desc
                                                 compilerTaskOptions:active_task_options
                                                               error:&base_err];
            seeded_base_harvested = (seeded_base_pso != nil && lease.harvests_to_serializer);
          }
          if (seeded_base_pso != nil) {
            NSError* spec_err = nil;
            spec_pso =
                [lease.compiler newRenderPipelineStateBySpecializationWithDescriptor:spec_desc
                                                                            pipeline:seeded_base_pso
                                                                               error:&spec_err];
            if (spec_pso != nil) {
              if (hit_base_archive_binary) {
                used_fast_spec_from_archive = true;
              }
            }
          }
          if (spec_pso == nil) {
            spec_pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                                        compilerTaskOptions:active_task_options
                                                                      error:&error];
            spec_harvested = (spec_pso != nil && lease.harvests_to_serializer);
          }
        } else if (spec_pso == nil) {
          NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                         active_lib_compiler);
          spec_pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                                      compilerTaskOptions:active_task_options
                                                                    error:&error];
          spec_harvested = (spec_pso != nil && lease.harvests_to_serializer);
        }

        const auto t1 = std::chrono::steady_clock::now();
        result.cold_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        if (used_lookup_archive) {
          impl_->archive_lookup_enabled_compiles.fetch_add(1U, std::memory_order_relaxed);
        }
        if (hit_warm_archive_binary || hit_base_archive_binary) {
          impl_->archive_binary_hits.fetch_add(1U, std::memory_order_relaxed);
        }

        if (spec_pso == nil) {
          std::scoped_lock lock(impl_->mutex);
          ++impl_->compile_failures;
          result.error_message = (error != nil && error.localizedDescription != nil)
                                     ? std::string([error.localizedDescription UTF8String])
                                     : std::string("MTL4Compiler failed to build render pipeline");
          XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                          "PipelineCache: PSO compile failed (VS={:016X} PS={:016X}): {}",
                          key.vs_hash, key.ps_hash, result.error_message);
          return result;
        }

        if (used_fast_spec_from_archive) {
          impl_->fast_specializations.fetch_add(1U, std::memory_order_relaxed);
        }

        std::scoped_lock lock(impl_->mutex);
        if (seeded_base_pso != nil) {
          if (seeded_base_harvested && active_compiler == impl_->compiler) {
            ++impl_->pipelines_harvested_in_serializer;
          }
          const auto [base_it, base_inserted] = impl_->unspecialized_psos.try_emplace(base_key);
          if (base_inserted) {
            const std::uint64_t template_handle =
                impl_->RegisterPipelineHandleLocked(seeded_base_pso);
            base_it->second = CachedPipelineEntry{
                .handle = template_handle,
                .pso = seeded_base_pso,
                .vs_compat_library = vs_compat_library,
                .vs_compat_entry_point = vs_compat_entry_point,
                .counted_as_unspecialized = false,
            };
          }
        }
        if (!hit_warm_archive_binary && spec_harvested && active_compiler == impl_->compiler) {
          ++impl_->pipelines_harvested_in_serializer;
        }
        const auto [it, inserted] = impl_->specialized_psos.try_emplace(key);
        if (inserted) {
          base_handle = impl_->RegisterPipelineHandleLocked(spec_pso);
          it->second = CachedPipelineEntry{
              .handle = base_handle,
              .pso = spec_pso,
              .vs_compat_library = vs_compat_library,
              .vs_compat_entry_point = vs_compat_entry_point,
              .counted_as_unspecialized = false,
          };
          ++impl_->specialized_pso_count;
          PushLatencySample(impl_->cold_pso_compile_ms, impl_->cold_pso_compile_cursor,
                            result.cold_compile_ms);
        } else {
          base_handle = it->second.handle;
        }
        result.ok = true;
        result.is_specialized = true;
        result.pipeline_handle = base_handle;
        return result;
      }

      const bool compile_unspecialized = has_any_hw_blend_rt;
      MTL4RenderPipelineDescriptor* desc =
          impl_->BuildPipelineDescriptor(vs_copy, has_ps ? &ps_copy : nullptr, key,
                                         /*unspecialized=*/compile_unspecialized);
      bool hit_warm_archive_binary = false;
      bool harvested = false;
      NSError* error = nil;
      if (active_lookup_archives != nil) {
        base_pso = LookupRenderPipelineInArchives(active_lookup_archives, desc);
        if (base_pso != nil) {
          hit_warm_archive_binary = true;
        }
      }
      if (base_pso == nil) {
        NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                       active_lib_compiler);
        base_pso = [lease.compiler newRenderPipelineStateWithDescriptor:desc
                                                    compilerTaskOptions:active_task_options
                                                                  error:&error];
        harvested = (base_pso != nil && lease.harvests_to_serializer);
      }
      const auto t1 = std::chrono::steady_clock::now();
      result.cold_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      if (used_lookup_archive) {
        impl_->archive_lookup_enabled_compiles.fetch_add(1U, std::memory_order_relaxed);
      }
      if (hit_warm_archive_binary) {
        impl_->archive_binary_hits.fetch_add(1U, std::memory_order_relaxed);
      }

      if (base_pso == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message = (error != nil && error.localizedDescription != nil)
                                   ? std::string([error.localizedDescription UTF8String])
                                   : std::string("MTL4Compiler failed to build render pipeline");
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: PSO compile failed (VS={:016X} PS={:016X}): {}",
                        key.vs_hash, key.ps_hash, result.error_message);
        return result;
      }

      std::scoped_lock lock(impl_->mutex);
      if (!hit_warm_archive_binary && harvested && active_compiler == impl_->compiler) {
        ++impl_->pipelines_harvested_in_serializer;
      }

      const auto [it, inserted] = impl_->unspecialized_psos.try_emplace(base_key);
      if (inserted) {
        base_handle = impl_->RegisterPipelineHandleLocked(base_pso);
        it->second = CachedPipelineEntry{
            .handle = base_handle,
            .pso = base_pso,
            .vs_compat_library = vs_compat_library,
            .vs_compat_entry_point = vs_compat_entry_point,
            .counted_as_unspecialized = true,
        };
        ++impl_->compiled_unspecialized_psos;
        if (key.rov_edram_mode) {
          ++impl_->compiled_rov_psos;
        }
        PushLatencySample(impl_->cold_pso_compile_ms, impl_->cold_pso_compile_cursor,
                          result.cold_compile_ms);
      } else {
        base_pso = it->second.pso;
        base_handle = it->second.handle;
        if (!it->second.counted_as_unspecialized) {
          it->second.counted_as_unspecialized = true;
          ++impl_->compiled_unspecialized_psos;
        }
        if (it->second.vs_compat_library != nil) {
          vs_copy.library = it->second.vs_compat_library;
          vs_copy.entry_point_name = it->second.vs_compat_entry_point;
          vs_copy.metadata.interpolator_mask = 0xFFFFU;
        }
      }

      if (impl_->config.enable_async_specialization && key.rasterization_enabled &&
          !key.rov_edram_mode && has_any_hw_blend_rt &&
          !impl_->in_flight_specializations.contains(key) &&
          !impl_->shutting_down.load(std::memory_order_acquire) && impl_->utility_queue != nil &&
          impl_->spec_group != nil) {
        impl_->in_flight_specializations.insert(key);
        spec_queue = impl_->utility_queue;
        spec_group = impl_->spec_group;
        captured_spec_gate = impl_->compiler_gate;
        dispatch_group_enter(spec_group);
        need_schedule_spec = true;
      }
    }
  }

  // Trigger asynchronous background specialization on Efficiency cores (QOS_CLASS_UTILITY).
  // `dispatch_group_enter(spec_group)` was already paired under `impl_->mutex` above so
  // Shutdown() / CloseTitleArchive() cannot miss an in-flight dispatch.
  if (need_schedule_spec) {
    result.specialization_scheduled = true;
    impl_->pending_specializations.fetch_add(1U, std::memory_order_acq_rel);

    Impl* raw_impl = impl_.get();
    id<MTLRenderPipelineState> captured_base = base_pso;
    id<MTL4Compiler> captured_compiler = active_compiler;
    NSArray<id<MTL4Archive>>* captured_lookup_archives = active_lookup_archives;
    MTL4CompilerTaskOptions* captured_task_options = active_task_options;
    dispatch_group_t captured_group = spec_group;
    std::shared_ptr<CompilerConcurrencyGate> captured_gate = std::move(captured_spec_gate);
    RenderPipelineKey captured_key = key;
    CompiledShaderEntry captured_vs = std::move(vs_copy);
    CompiledShaderEntry captured_ps = std::move(ps_copy);
    const bool captured_has_ps = has_ps;

    DispatchDetachedUtilityBlock(spec_queue, ^{
      @autoreleasepool {
        raw_impl->last_worker_qos_class.store(static_cast<std::uint32_t>(::qos_class_self()),
                                              std::memory_order_relaxed);
        ScopedCompilerWorkerSlot worker_slot(captured_gate, raw_impl->shutting_down);
        if (worker_slot.acquired() && !raw_impl->shutting_down.load(std::memory_order_acquire)) {
          MTL4RenderPipelineDescriptor* spec_desc = raw_impl->BuildPipelineDescriptor(
              captured_vs, captured_has_ps ? &captured_ps : nullptr, captured_key,
              /*unspecialized=*/false);
          NSError* spec_err = nil;
          id<MTLRenderPipelineState> spec_pso = nil;
          const bool used_archive_lookup =
              (captured_lookup_archives != nil) || (captured_task_options != nil);
          bool hit_warm_archive_binary = false;
          if (captured_lookup_archives != nil) {
            spec_pso = LookupRenderPipelineInArchives(captured_lookup_archives, spec_desc);
            if (spec_pso != nil) {
              hit_warm_archive_binary = true;
            }
          }
          bool async_harvested = false;
          if (spec_pso == nil) {
            std::shared_lock compiler_lock(raw_impl->compiler_serializer_mutex);
            // Always prefer fast specialization from `captured_base` (already checked
            // `captured_lookup_archives` above!) before falling back to a full compile.
            spec_pso = [captured_compiler
                newRenderPipelineStateBySpecializationWithDescriptor:spec_desc
                                                            pipeline:captured_base
                                                               error:&spec_err];
            if (spec_pso == nil) {
              spec_err = nil;
              spec_pso =
                  [captured_compiler newRenderPipelineStateWithDescriptor:spec_desc
                                                      compilerTaskOptions:captured_task_options
                                                                    error:&spec_err];
              async_harvested = (spec_pso != nil && captured_compiler == raw_impl->compiler);
            }
          }
          if (used_archive_lookup) {
            raw_impl->archive_lookup_enabled_compiles.fetch_add(1U, std::memory_order_relaxed);
          }
          if (hit_warm_archive_binary) {
            raw_impl->archive_binary_hits.fetch_add(1U, std::memory_order_relaxed);
          }
          std::scoped_lock lock(raw_impl->mutex);
          raw_impl->in_flight_specializations.erase(captured_key);
          if (raw_impl->cache_generation == captured_gen) {
            if (spec_pso != nil) {
              if (!hit_warm_archive_binary && async_harvested) {
                ++raw_impl->pipelines_harvested_in_serializer;
              }
              const auto [it, inserted] = raw_impl->specialized_psos.try_emplace(captured_key);
              if (inserted) {
                const std::uint64_t handle = raw_impl->RegisterPipelineHandleLocked(spec_pso);
                it->second = CachedPipelineEntry{
                    .handle = handle,
                    .pso = spec_pso,
                    .vs_compat_library = nil,
                    .vs_compat_entry_point = {},
                    .counted_as_unspecialized = false,
                };
                ++raw_impl->specialized_pso_count;
              }
              raw_impl->async_specializations_completed.fetch_add(1U, std::memory_order_relaxed);
              raw_impl->specialization_generation.fetch_add(1U, std::memory_order_release);
            } else {
              ++raw_impl->compile_failures;
              XELLO_LOG_WARN(
                  xello::base::LogCategory::kGpu,
                  "PipelineCache: async PSO specialization failed (VS={:016X} PS={:016X}): {}",
                  captured_key.vs_hash, captured_key.ps_hash,
                  (spec_err != nil && spec_err.localizedDescription != nil)
                      ? [spec_err.localizedDescription UTF8String]
                      : "unknown");
            }
          }
        } else {
          std::scoped_lock lock(raw_impl->mutex);
          raw_impl->in_flight_specializations.erase(captured_key);
        }
        raw_impl->pending_specializations.fetch_sub(1U, std::memory_order_acq_rel);
        dispatch_group_leave(captured_group);
      }
    });
  }

  result.ok = true;
  result.is_specialized = !has_any_hw_blend_rt;
  result.pipeline_handle = base_handle;
  return result;
}

ComputePipelineLookupResult PipelineCache::GetOrCreateComputeMemExportPipeline(
    std::uint64_t vs_hash) {
  ComputePipelineLookupResult result{};
  if (!impl_->initialized || impl_->compiler == nil) {
    result.error_message = "PipelineCache is not initialized";
    return result;
  }

  const auto call_t0 = std::chrono::steady_clock::now();
  ScopedPipelineLatencyGuard latency_guard(impl_.get(), call_t0);

  CompiledShaderEntry cs_entry{};
  bool have_cs_library = false;
  std::vector<std::uint32_t> raw_dwords;
  ucode::EmitOptions cs_key_opts{};
  cs_key_opts.compute_memexport_mode = true;
  const ShaderVariantKey cs_vkey = MakeShaderVariantKey(vs_hash, cs_key_opts);

  id<MTL4Compiler> active_compiler = nil;
  id<MTL4Compiler> active_lib_compiler = nil;
  NSArray<id<MTL4Archive>>* active_lookup_archives = nil;
  MTL4CompilerTaskOptions* active_task_options = nil;
  {
    std::shared_lock lock(impl_->mutex);
    if (!impl_->initialized || impl_->compiler == nil) {
      latency_guard.armed = false;
      result.error_message = "PipelineCache is not initialized";
      return result;
    }
    active_compiler = impl_->compiler;
    active_lib_compiler =
        (impl_->library_compiler != nil) ? impl_->library_compiler : impl_->compiler;
    active_lookup_archives = impl_->lookup_archives;
    active_task_options = impl_->task_options;

    if (const auto pit = impl_->compute_memexport_psos.find(vs_hash);
        pit != impl_->compute_memexport_psos.end()) {
      impl_->cache_hits.fetch_add(1U, std::memory_order_relaxed);
      result.ok = true;
      result.cache_hit = true;
      result.pipeline_handle = pit->second.handle;
      result.memexport_info = pit->second.memexport_info;
      return result;
    }

    if (const auto vit = impl_->shader_variants.find(cs_vkey);
        vit != impl_->shader_variants.end() && vit->second.library != nil) {
      cs_entry = vit->second;
      have_cs_library = true;
    } else if (const auto sit = impl_->shaders.find(vs_hash);
               sit != impl_->shaders.end() && !sit->second.raw_dwords.empty()) {
      raw_dwords = sit->second.raw_dwords;
    } else {
      result.error_message = "Vertex shader not compiled in PipelineCache";
      return result;
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  if (!have_cs_library) {
    ucode::EmitOptions cs_opts{};
    cs_opts.compute_memexport_mode = true;
    cs_opts.enable_memexport = true;
    const ucode::CompiledShader compiled =
        ucode::CompileUcodeToMsl4(raw_dwords, ucode::ShaderType::kVertex, cs_opts);
    if (!compiled.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit compute_memexport_mode shader: " + compiled.error;
      return result;
    }

    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:compiled.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-CSMemExp-%016llX", static_cast<unsigned long long>(vs_hash)];
      NSError* lib_err = nil;
      id<MTLLibrary> lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&lib_err];
      if (lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (lib_err != nil && lib_err.localizedDescription != nil)
                ? std::string([lib_err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to compile compute_memexport_mode library");
        return result;
      }

      cs_entry.hash = vs_hash;
      cs_entry.type = ShaderType::kVertex;
      cs_entry.entry_point_name = compiled.entry_point_name;
      cs_entry.metadata = compiled.ir_module.metadata;
      cs_entry.memexport_info = compiled.memexport_info;
      cs_entry.is_compute_memexport = true;
      cs_entry.raw_dwords = std::move(raw_dwords);
      cs_entry.library = lib;

      std::scoped_lock lock(impl_->mutex);
      impl_->shader_variants.emplace(cs_vkey, cs_entry);
    }
  }

  @autoreleasepool {
    MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = cs_entry.library;
    fn_desc.name = [NSString stringWithUTF8String:cs_entry.entry_point_name.c_str()];

    MTL4ComputePipelineDescriptor* comp_desc = [[MTL4ComputePipelineDescriptor alloc] init];
    comp_desc.computeFunctionDescriptor = fn_desc;
    comp_desc.label = [NSString
        stringWithFormat:@"Xello-CSMemExpPSO-%016llX", static_cast<unsigned long long>(vs_hash)];

    const bool used_lookup_archive =
        (active_lookup_archives != nil) || (active_task_options != nil);
    bool hit_warm_archive_binary = false;
    bool harvested = false;
    NSError* pso_err = nil;
    id<MTLComputePipelineState> pso = nil;
    if (active_lookup_archives != nil) {
      pso = LookupComputePipelineInArchives(active_lookup_archives, comp_desc);
      if (pso != nil) {
        hit_warm_archive_binary = true;
      }
    }
    if (pso == nil) {
      NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                     active_lib_compiler);
      pso = [lease.compiler newComputePipelineStateWithDescriptor:comp_desc
                                              compilerTaskOptions:active_task_options
                                                            error:&pso_err];
      harvested = (pso != nil && lease.harvests_to_serializer);
    }
    const auto t1 = std::chrono::steady_clock::now();
    result.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (used_lookup_archive) {
      impl_->archive_lookup_enabled_compiles.fetch_add(1U, std::memory_order_relaxed);
    }
    if (hit_warm_archive_binary) {
      impl_->archive_binary_hits.fetch_add(1U, std::memory_order_relaxed);
    }

    if (pso == nil) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message =
          (pso_err != nil && pso_err.localizedDescription != nil)
              ? std::string([pso_err.localizedDescription UTF8String])
              : std::string("MTL4Compiler failed to build compute memexport PSO");
      return result;
    }

    std::scoped_lock lock(impl_->mutex);
    if (!hit_warm_archive_binary && harvested && active_compiler == impl_->compiler) {
      ++impl_->pipelines_harvested_in_serializer;
    }
    const auto [it, inserted] = impl_->compute_memexport_psos.try_emplace(vs_hash);
    if (inserted) {
      const std::uint64_t handle = impl_->RegisterComputePipelineHandleLocked(pso);
      it->second = CachedComputePipelineEntry{
          .handle = handle,
          .memexport_info = cs_entry.memexport_info,
          .pso = pso,
      };
      ++impl_->compiled_compute_memexport_psos;
    }
    result.ok = true;
    result.pipeline_handle = it->second.handle;
    result.memexport_info = it->second.memexport_info;
    return result;
  }
}

}  // namespace xello::gpu::metal4
