// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "pipeline_cache_internal.h"
#include "xello/base/logging.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <utility>
#include <vector>

namespace xello::gpu::metal4 {

namespace {

void ConfigureMeshColorAttachments(MTL4MeshRenderPipelineDescriptor* desc,
                                   const RenderPipelineKey& key, std::uint8_t active_mask,
                                   std::uint8_t prog_blend_mask, bool unspecialized) {
  if (key.rov_edram_mode) {
    // Tier-B ROV guest mesh/tess shaders return void and write directly to 10 MiB raw eDRAM
    // [[buffer(5), raster_order_group(0)]] with no hardware color attachments.
    desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
    return;
  }
  desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
  if (!key.rasterization_enabled || key.depth_only_pass) {
    return;
  }
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((active_mask & (1U << i)) == 0U) {
      continue;
    }
    MTL4RenderPipelineColorAttachmentDescriptor* att = desc.colorAttachments[i];
    const ColorAttachmentBlendKey& cfg = key.attachments[i];
    att.pixelFormat = MapXenosColorRenderTargetFormat(cfg.format);
    const bool prog_blend = ((prog_blend_mask & (1U << i)) != 0U);
    if (prog_blend) {
      att.blendingState = MTL4BlendStateDisabled;
      att.writeMask = MapWriteMask(cfg.write_mask);
    } else if (unspecialized) {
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

}  // namespace

RenderPipelineLookupResult PipelineCache::GetOrCreateGuestMeshPipeline(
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
  ucode::EmitOptions mesh_vs_opts{};
  mesh_vs_opts.emit_mesh_callable_vs = true;
  mesh_vs_opts.emit_all_interpolators = true;
  ShaderVariantKey mesh_vs_vkey{};

  id<MTL4Compiler> active_compiler = nil;
  id<MTL4Compiler> active_lib_compiler = nil;
  NSArray<id<MTL4Archive>>* active_lookup_archives = nil;
  MTL4CompilerTaskOptions* active_task_options = nil;
  id<MTLRenderPipelineState> cached_base_pso = nil;
  CompiledShaderEntry vs_mesh{};
  CompiledShaderEntry ps_copy{};
  std::vector<std::uint32_t> vs_raw_dwords;
  std::uint16_t eff_flat_mask = 0U;
  std::uint16_t eff_centroid_mask = 0U;
  bool have_vs_mesh = false;
  bool has_ps = false;
  bool need_ps_variant = false;
  bool need_ps_rov_variant = false;
  bool has_any_hw_blend_rt = false;
  bool has_any_prog_blend_rt = false;
  bool can_use_unspecialized_base = false;
  bool ps_can_synthesize_prog_blend = false;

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

    if (const auto pit = impl_->guest_mesh_psos.find(key); pit != impl_->guest_mesh_psos.end()) {
      impl_->cache_hits.fetch_add(1U, std::memory_order_relaxed);
      result.ok = true;
      result.cache_hit = true;
      result.is_specialized = true;
      result.pipeline_handle = pit->second.handle;
      return result;
    }

    mesh_vs_opts.emit_user_clip_planes = key.emit_user_clip_planes;
    mesh_vs_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    mesh_vs_vkey = MakeShaderVariantKey(key.vs_hash, mesh_vs_opts);

    if (const auto vit = impl_->shader_variants.find(mesh_vs_vkey);
        vit != impl_->shader_variants.end() && vit->second.library != nil) {
      vs_mesh = vit->second;
      have_vs_mesh = true;
    } else if (const auto vs_it = impl_->shaders.find(key.vs_hash);
               vs_it != impl_->shaders.end() && !vs_it->second.raw_dwords.empty()) {
      vs_raw_dwords = vs_it->second.raw_dwords;
    } else {
      result.error_message = "Guest vertex shader microcode not available for mesh PSO";
      return result;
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
      if (key.depth_only_pass && !key.rov_edram_mode && key.ps_hash == 0U) {
        if (raw_key.ps_hash != 0U && base_ps_ptr == nullptr) {
          result.error_message = "Guest pixel shader not compiled in PipelineCache";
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
          ps_copy = rvit->second;
          has_ps = true;
        } else if (base_ps_ptr != nullptr) {
          ps_copy = *base_ps_ptr;
          has_ps = true;
          need_ps_rov_variant =
              (!ps_copy.uses_rov_edram || key.param_gen_enable || key.ps_point_sprite_coord_input ||
               eff_flat_mask != 0U || eff_centroid_mask != 0U) &&
              !ps_copy.raw_dwords.empty();
        } else {
          result.error_message = "Guest pixel shader not compiled in PipelineCache";
          return result;
        }
      } else {
        if (base_ps_ptr == nullptr) {
          result.error_message = "Guest pixel shader not compiled in PipelineCache";
          return result;
        }
        ps_copy = *base_ps_ptr;
        has_ps = true;

        const bool wants_ps_variant =
            (packed_modes != 0U || key.param_gen_enable || key.ps_point_sprite_coord_input ||
             eff_flat_mask != 0U || eff_centroid_mask != 0U || key.dual_source_rt0);
        if (wants_ps_variant && !ps_copy.raw_dwords.empty()) {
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
            ps_copy = pv_it->second;
          } else {
            need_ps_variant = true;
          }
        }
      }
    }

    const std::uint8_t ps_prog_mask = has_ps ? ps_copy.programmable_blend_rt_mask : 0U;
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
    can_use_unspecialized_base = key.rasterization_enabled && !key.rov_edram_mode &&
                                 !key.depth_only_pass && has_any_hw_blend_rt &&
                                 !has_any_prog_blend_rt && !key.dual_source_rt0;
    if (can_use_unspecialized_base && have_vs_mesh && !need_ps_variant && !need_ps_rov_variant) {
      if (const auto bit = impl_->unspecialized_guest_mesh_psos.find(base_key);
          bit != impl_->unspecialized_guest_mesh_psos.end() && bit->second.pso != nil) {
        cached_base_pso = bit->second.pso;
      }
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  if (!have_vs_mesh) {
    const ucode::CompiledShader rebuilt_vs =
        ucode::CompileUcodeToMsl4(vs_raw_dwords, ucode::ShaderType::kVertex, mesh_vs_opts);
    if (!rebuilt_vs.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit emit_mesh_callable_vs shader: " + rebuilt_vs.error;
      return result;
    }

    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_vs.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-VSMesh-%016llX", static_cast<unsigned long long>(key.vs_hash)];
      NSError* lib_err = nil;
      id<MTLLibrary> mesh_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc
                                                                        error:&lib_err];
      if (mesh_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (lib_err != nil && lib_err.localizedDescription != nil)
                ? std::string([lib_err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to compile guest mesh VS library");
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: guest mesh VS compile failed (VS={:016X}): {}", key.vs_hash,
                        result.error_message);
        return result;
      }

      vs_mesh.hash = key.vs_hash;
      vs_mesh.type = ShaderType::kVertex;
      vs_mesh.entry_point_name = rebuilt_vs.entry_point_name;
      vs_mesh.metadata = rebuilt_vs.ir_module.metadata;
      vs_mesh.metadata.interpolator_mask = 0xFFFFU;
      vs_mesh.rgb_vfetch_bindings = rebuilt_vs.rgb_vfetch_bindings;
      vs_mesh.memexport_info = rebuilt_vs.memexport_info;
      vs_mesh.raw_dwords = std::move(vs_raw_dwords);
      vs_mesh.library = mesh_lib;

      std::scoped_lock lock(impl_->mutex);
      impl_->shader_variants.emplace(mesh_vs_vkey, vs_mesh);
    }
  }

  if (has_ps && need_ps_rov_variant) {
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
      result.error_message = "Failed to emit Tier-B ROV PS mesh variant: " + rebuilt_ps.error;
      return result;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_ps.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString stringWithFormat:@"Xello-PSMeshRov-%016llX",
                                                 static_cast<unsigned long long>(key.ps_hash)];
      NSError* err = nil;
      id<MTLLibrary> rov_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (rov_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (err != nil && err.localizedDescription != nil)
                ? std::string([err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to compile Tier-B ROV mesh PS");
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
  } else if (has_ps && need_ps_variant) {
    ucode::EmitOptions ps_opts{};
    ps_opts.rt_blend_modes = effective_blend_modes;
    ps_opts.edram_blend_rt_mask = prog_rt_mask;
    ps_opts.enable_programmable_blend_read = true;
    ps_opts.param_gen_enable = key.param_gen_enable;
    ps_opts.param_gen_pos =
        key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U);
    ps_opts.ps_point_sprite_coord_input = key.ps_point_sprite_coord_input;
    ps_opts.interpolator_flat_mask = eff_flat_mask;
    ps_opts.interpolator_centroid_mask = eff_centroid_mask;
    ps_opts.dual_source_blend_rt0 = key.dual_source_rt0;
    const ucode::CompiledShader rebuilt_ps =
        ucode::CompileUcodeToMsl4(ps_copy.raw_dwords, ucode::ShaderType::kPixel, ps_opts);
    if (!rebuilt_ps.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit mesh PS variant: " + rebuilt_ps.error;
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "PipelineCache: mesh PS variant emit failed (PS={:016X}): {}", key.ps_hash,
                      result.error_message);
      return result;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_ps.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-PSMeshVar-%016llX-%04X-P%u%s",
                           static_cast<unsigned long long>(key.ps_hash), packed_modes,
                           key.param_gen_enable ? static_cast<unsigned>(key.param_gen_pos) : 0U,
                           key.dual_source_rt0 ? "-DS1" : ""];
      NSError* err = nil;
      id<MTLLibrary> ps_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (ps_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message = (err != nil && err.localizedDescription != nil)
                                   ? std::string([err.localizedDescription UTF8String])
                                   : std::string("MTL4Compiler failed to compile mesh PS variant");
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: mesh PS variant compile failed (PS={:016X}): {}",
                        key.ps_hash, result.error_message);
        return result;
      }
      ps_copy.library = ps_lib;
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
    can_use_unspecialized_base = key.rasterization_enabled && !key.rov_edram_mode &&
                                 !key.depth_only_pass && has_any_hw_blend_rt &&
                                 !has_any_prog_blend_rt && !key.dual_source_rt0;
  }

  @autoreleasepool {
    const auto build_mesh_desc = [&](bool unspecialized) -> MTL4MeshRenderPipelineDescriptor* {
      MTL4MeshRenderPipelineDescriptor* desc = [[MTL4MeshRenderPipelineDescriptor alloc] init];

      MTL4LibraryFunctionDescriptor* mesh_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      mesh_fn.library = vs_mesh.library;
      mesh_fn.name = [NSString stringWithUTF8String:vs_mesh.entry_point_name.c_str()];
      desc.objectFunctionDescriptor = nil;
      desc.meshFunctionDescriptor = mesh_fn;
      desc.maxTotalThreadsPerMeshThreadgroup = ucode::mesh_threads_per_threadgroup;

      const bool skip_ps_for_depth_only =
          key.depth_only_pass && !key.rov_edram_mode &&
          (!has_ps || (!ps_copy.metadata.uses_kill && !ps_copy.metadata.writes_depth &&
                       !ps_copy.metadata.uses_memexport && !key.alpha_test_enable));
      if (key.rasterization_enabled && skip_ps_for_depth_only) {
        desc.fragmentFunctionDescriptor = nil;
        desc.rasterizationEnabled = YES;
      } else if (key.rasterization_enabled && has_ps && ps_copy.library != nil) {
        MTL4LibraryFunctionDescriptor* ps_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
        ps_fn.library = ps_copy.library;
        ps_fn.name = [NSString stringWithUTF8String:ps_copy.entry_point_name.c_str()];
        desc.fragmentFunctionDescriptor = ps_fn;
        desc.rasterizationEnabled = YES;
      } else {
        desc.fragmentFunctionDescriptor = nil;
        desc.rasterizationEnabled = NO;
      }

      desc.rasterSampleCount = std::max<NSUInteger>(1U, key.sample_count);
      desc.alphaToCoverageState = (!key.rov_edram_mode && !key.depth_only_pass &&
                                   key.alpha_to_coverage && key.rasterization_enabled)
                                      ? MTL4AlphaToCoverageStateEnabled
                                      : MTL4AlphaToCoverageStateDisabled;
      ConfigureMeshColorAttachments(
          desc, key, active_mask, has_ps ? ps_copy.programmable_blend_rt_mask : 0U, unspecialized);

      const std::uint64_t state_hash = ComputeDeterministicPipelineStateHash(key, unspecialized);
      const char* mesh_tag = key.rov_edram_mode
                                 ? "GuestMeshRovPSO"
                                 : (unspecialized ? "GuestMeshUnspecPSO" : "GuestMeshPSO");
      desc.label = [NSString stringWithFormat:@"Xello-%s-VS%016llX-PS%016llX-S%016llX", mesh_tag,
                                              static_cast<unsigned long long>(key.vs_hash),
                                              static_cast<unsigned long long>(key.ps_hash),
                                              static_cast<unsigned long long>(state_hash)];
      return desc;
    };

    MTL4MeshRenderPipelineDescriptor* spec_desc = build_mesh_desc(/*unspecialized=*/false);
    const bool used_lookup_archive =
        (active_lookup_archives != nil) || (active_task_options != nil);
    bool hit_warm_archive_binary = false;
    bool hit_base_archive_binary = false;
    bool used_fast_spec = false;
    bool seeded_base_harvested = false;
    bool spec_harvested = false;
    NSError* pso_err = nil;
    id<MTLRenderPipelineState> pso = nil;
    id<MTLRenderPipelineState> seeded_base_pso = nil;

    if (active_lookup_archives != nil) {
      pso = LookupRenderPipelineInArchives(active_lookup_archives, spec_desc);
      if (pso != nil) {
        hit_warm_archive_binary = true;
      }
    }
    if (pso == nil && can_use_unspecialized_base) {
      id<MTLRenderPipelineState> base_template = cached_base_pso;
      const bool base_was_ready = (base_template != nil);
      if (base_template == nil) {
        MTL4MeshRenderPipelineDescriptor* base_desc = build_mesh_desc(/*unspecialized=*/true);
        if (active_lookup_archives != nil) {
          seeded_base_pso = LookupRenderPipelineInArchives(active_lookup_archives, base_desc);
          if (seeded_base_pso != nil) {
            hit_base_archive_binary = true;
            base_template = seeded_base_pso;
          }
        }
        NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                       active_lib_compiler);
        if (base_template == nil) {
          NSError* base_err = nil;
          seeded_base_pso = [lease.compiler newRenderPipelineStateWithDescriptor:base_desc
                                                             compilerTaskOptions:active_task_options
                                                                           error:&base_err];
          seeded_base_harvested = (seeded_base_pso != nil && lease.harvests_to_serializer);
          base_template = seeded_base_pso;
        }
        if (base_template != nil) {
          NSError* spec_err = nil;
          pso = [lease.compiler newRenderPipelineStateBySpecializationWithDescriptor:spec_desc
                                                                            pipeline:base_template
                                                                               error:&spec_err];
          if (pso != nil) {
            if (hit_base_archive_binary) {
              used_fast_spec = true;
            }
          }
        }
        if (pso == nil) {
          pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                                 compilerTaskOptions:active_task_options
                                                               error:&pso_err];
          spec_harvested = (pso != nil && lease.harvests_to_serializer);
        }
      } else {
        NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                       active_lib_compiler);
        NSError* spec_err = nil;
        pso = [lease.compiler newRenderPipelineStateBySpecializationWithDescriptor:spec_desc
                                                                          pipeline:base_template
                                                                             error:&spec_err];
        if (pso != nil) {
          used_fast_spec = base_was_ready;
        } else {
          pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                                 compilerTaskOptions:active_task_options
                                                               error:&pso_err];
          spec_harvested = (pso != nil && lease.harvests_to_serializer);
        }
      }
    } else if (pso == nil) {
      NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                     active_lib_compiler);
      pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                             compilerTaskOptions:active_task_options
                                                           error:&pso_err];
      spec_harvested = (pso != nil && lease.harvests_to_serializer);
    }
    const auto t1 = std::chrono::steady_clock::now();
    result.cold_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (used_lookup_archive) {
      impl_->archive_lookup_enabled_compiles.fetch_add(1U, std::memory_order_relaxed);
    }
    if (hit_warm_archive_binary || hit_base_archive_binary) {
      impl_->archive_binary_hits.fetch_add(1U, std::memory_order_relaxed);
    }

    if (pso == nil) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message =
          (pso_err != nil && pso_err.localizedDescription != nil)
              ? std::string([pso_err.localizedDescription UTF8String])
              : std::string("MTL4Compiler failed to build guest mesh render pipeline");
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "PipelineCache: guest mesh PSO failed (VS={:016X} PS={:016X}): {}",
                      key.vs_hash, key.ps_hash, result.error_message);
      return result;
    }

    if (used_fast_spec) {
      impl_->fast_specializations.fetch_add(1U, std::memory_order_relaxed);
    }

    std::scoped_lock lock(impl_->mutex);
    if (seeded_base_pso != nil) {
      if (seeded_base_harvested && active_compiler == impl_->compiler) {
        ++impl_->pipelines_harvested_in_serializer;
      }
      const auto [bit, binserted] = impl_->unspecialized_guest_mesh_psos.try_emplace(base_key);
      if (binserted) {
        bit->second = CachedPipelineEntry{
            .handle = 0U,
            .pso = seeded_base_pso,
            .vs_compat_library = nil,
            .vs_compat_entry_point = {},
            .counted_as_unspecialized = false,
        };
      }
    }
    if (!hit_warm_archive_binary && spec_harvested && active_compiler == impl_->compiler) {
      ++impl_->pipelines_harvested_in_serializer;
    }
    const auto [it, inserted] = impl_->guest_mesh_psos.try_emplace(key);
    if (inserted) {
      const std::uint64_t handle = impl_->RegisterPipelineHandleLocked(pso);
      it->second = CachedPipelineEntry{
          .handle = handle,
          .pso = pso,
          .vs_compat_library = nil,
          .vs_compat_entry_point = {},
          .counted_as_unspecialized = false,
      };
      ++impl_->compiled_guest_mesh_psos;
      if (key.rov_edram_mode) {
        ++impl_->compiled_rov_psos;
      }
      PushLatencySample(impl_->cold_pso_compile_ms, impl_->cold_pso_compile_cursor,
                        result.cold_compile_ms);
    }
    result.ok = true;
    result.is_specialized = true;
    result.pipeline_handle = it->second.handle;
    return result;
  }
}

RenderPipelineLookupResult PipelineCache::GetOrCreateGuestTessPipeline(
    const RenderPipelineKey& raw_key, bool is_line_patch) {
  RenderPipelineLookupResult result{};
  if (!impl_->initialized || impl_->compiler == nil) {
    result.error_message = "PipelineCache is not initialized";
    return result;
  }

  const auto call_t0 = std::chrono::steady_clock::now();
  ScopedPipelineLatencyGuard latency_guard(impl_.get(), call_t0);

  RenderPipelineKey key{};
  GuestTessPipelineKey tess_key{};
  GuestTessBasePipelineKey tess_base_key{};
  std::uint8_t active_mask = 0U;
  std::uint8_t prog_rt_mask = 0U;
  std::array<ucode::EdramBlendMode, 4U> effective_blend_modes = {
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
      ucode::EdramBlendMode::kNone,
  };
  std::uint16_t packed_modes = 0U;

  ucode::EmitOptions tess_vs_opts{};
  tess_vs_opts.tessellation_domain_mode = true;
  tess_vs_opts.emit_tess_mesh_vs = true;
  tess_vs_opts.emit_all_interpolators = true;
  ShaderVariantKey tess_vs_vkey{};

  id<MTL4Compiler> active_compiler = nil;
  id<MTL4Compiler> active_lib_compiler = nil;
  NSArray<id<MTL4Archive>>* active_lookup_archives = nil;
  MTL4CompilerTaskOptions* active_task_options = nil;
  id<MTLRenderPipelineState> cached_base_pso = nil;
  CompiledShaderEntry vs_tess{};
  CompiledShaderEntry ps_copy{};
  std::vector<std::uint32_t> vs_raw_dwords;
  std::uint16_t eff_flat_mask = 0U;
  std::uint16_t eff_centroid_mask = 0U;
  bool have_vs_tess = false;
  bool has_ps = false;
  bool need_ps_variant = false;
  bool need_ps_rov_variant = false;
  bool has_any_hw_blend_rt = false;
  bool has_any_prog_blend_rt = false;
  bool can_use_unspecialized_base = false;
  bool ps_can_synthesize_prog_blend = false;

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

    const CompiledShaderEntry* base_ps_ptr = nullptr;
    if (raw_key.rasterization_enabled && raw_key.ps_hash != 0U) {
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

    RenderPipelineKey raw_tess_key = raw_key;
    raw_tess_key.ps_point_sprite_coord_input = false;
    key = CanonicalizeRenderPipelineKey(raw_tess_key, ps_meta_ptr, base_ps_prog_mask,
                                        ps_can_synthesize_prog_blend);
    eff_flat_mask = key.interpolator_flat_mask;
    eff_centroid_mask = key.interpolator_centroid_mask;
    tess_key = GuestTessPipelineKey{.render_key = key, .is_line_patch = is_line_patch};

    if (const auto pit = impl_->guest_tess_psos.find(tess_key);
        pit != impl_->guest_tess_psos.end()) {
      impl_->cache_hits.fetch_add(1U, std::memory_order_relaxed);
      result.ok = true;
      result.cache_hit = true;
      result.is_specialized = true;
      result.pipeline_handle = pit->second.handle;
      return result;
    }

    tess_vs_opts.emit_user_clip_planes = key.emit_user_clip_planes;
    tess_vs_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    tess_vs_vkey = MakeShaderVariantKey(key.vs_hash, tess_vs_opts);

    if (const auto vit = impl_->shader_variants.find(tess_vs_vkey);
        vit != impl_->shader_variants.end() && vit->second.library != nil) {
      vs_tess = vit->second;
      have_vs_tess = true;
    } else if (const auto vs_it = impl_->shaders.find(key.vs_hash);
               vs_it != impl_->shaders.end() && !vs_it->second.raw_dwords.empty()) {
      vs_raw_dwords = vs_it->second.raw_dwords;
    } else {
      result.error_message = "Guest vertex shader microcode not available for tessellation PSO";
      return result;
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
    tess_base_key = GuestTessBasePipelineKey{
        .base_key = MakeBasePipelineKey(key, packed_modes),
        .is_line_patch = is_line_patch,
    };

    if (key.rasterization_enabled && key.ps_hash != 0U) {
      if (key.rov_edram_mode) {
        ucode::EmitOptions rov_opts{};
        rov_opts.rov_edram_mode = true;
        rov_opts.param_gen_enable = key.param_gen_enable;
        rov_opts.param_gen_pos =
            key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U);
        rov_opts.interpolator_flat_mask = eff_flat_mask;
        rov_opts.interpolator_centroid_mask = eff_centroid_mask;
        const ShaderVariantKey rov_vkey = MakeShaderVariantKey(key.ps_hash, rov_opts);
        if (const auto rvit = impl_->shader_variants.find(rov_vkey);
            rvit != impl_->shader_variants.end()) {
          ps_copy = rvit->second;
          has_ps = true;
        } else if (base_ps_ptr != nullptr) {
          ps_copy = *base_ps_ptr;
          has_ps = true;
          need_ps_rov_variant = (!ps_copy.uses_rov_edram || key.param_gen_enable ||
                                 eff_flat_mask != 0U || eff_centroid_mask != 0U) &&
                                !ps_copy.raw_dwords.empty();
        } else {
          result.error_message = "Guest pixel shader not compiled in PipelineCache";
          return result;
        }
      } else {
        if (base_ps_ptr == nullptr) {
          if (!key.depth_only_pass) {
            result.error_message = "Guest pixel shader not compiled in PipelineCache";
            return result;
          }
        } else {
          ps_copy = *base_ps_ptr;
          has_ps = true;
          const bool wants_ps_variant =
              (packed_modes != 0U || key.param_gen_enable || eff_flat_mask != 0U ||
               eff_centroid_mask != 0U || key.dual_source_rt0);
          if (wants_ps_variant && !ps_copy.raw_dwords.empty()) {
            const PsVariantKey pv_key{
                .ps_hash = key.ps_hash,
                .packed_blend_modes = packed_modes,
                .param_gen_enable = key.param_gen_enable,
                .param_gen_pos =
                    key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U),
                .ps_point_sprite_coord_input = false,
                .interpolator_flat_mask = eff_flat_mask,
                .interpolator_centroid_mask = eff_centroid_mask,
                .dual_source_rt0 = key.dual_source_rt0,
            };
            if (const auto pv_it = impl_->ps_blend_variants.find(pv_key);
                pv_it != impl_->ps_blend_variants.end()) {
              ps_copy = pv_it->second;
            } else {
              need_ps_variant = true;
            }
          }
        }
      }
    }

    const std::uint8_t ps_prog_mask = has_ps ? ps_copy.programmable_blend_rt_mask : 0U;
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
    can_use_unspecialized_base = key.rasterization_enabled && !key.rov_edram_mode &&
                                 !key.depth_only_pass && has_any_hw_blend_rt &&
                                 !has_any_prog_blend_rt && !key.dual_source_rt0;
    if (can_use_unspecialized_base && have_vs_tess && !need_ps_variant && !need_ps_rov_variant) {
      if (const auto bit = impl_->unspecialized_guest_tess_psos.find(tess_base_key);
          bit != impl_->unspecialized_guest_tess_psos.end() && bit->second.pso != nil) {
        cached_base_pso = bit->second.pso;
      }
    }
  }

  const auto t0 = std::chrono::steady_clock::now();
  if (!have_vs_tess) {
    const ucode::CompiledShader rebuilt_vs =
        ucode::CompileUcodeToMsl4(vs_raw_dwords, ucode::ShaderType::kVertex, tess_vs_opts);
    if (!rebuilt_vs.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit emit_tess_mesh_vs shader: " + rebuilt_vs.error;
      return result;
    }

    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_vs.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-VSTess-%016llX", static_cast<unsigned long long>(key.vs_hash)];
      NSError* lib_err = nil;
      id<MTLLibrary> tess_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc
                                                                        error:&lib_err];
      if (tess_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (lib_err != nil && lib_err.localizedDescription != nil)
                ? std::string([lib_err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to compile guest tessellation VS library");
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: guest tess VS compile failed (VS={:016X}): {}", key.vs_hash,
                        result.error_message);
        return result;
      }

      vs_tess.hash = key.vs_hash;
      vs_tess.type = ShaderType::kVertex;
      vs_tess.entry_point_name = rebuilt_vs.entry_point_name;
      vs_tess.metadata = rebuilt_vs.ir_module.metadata;
      vs_tess.metadata.interpolator_mask = 0xFFFFU;
      vs_tess.rgb_vfetch_bindings = rebuilt_vs.rgb_vfetch_bindings;
      vs_tess.memexport_info = rebuilt_vs.memexport_info;
      vs_tess.is_tessellation_domain = true;
      vs_tess.raw_dwords = std::move(vs_raw_dwords);
      vs_tess.library = tess_lib;

      std::scoped_lock lock(impl_->mutex);
      impl_->shader_variants.emplace(tess_vs_vkey, vs_tess);
    }
  }

  if (has_ps && need_ps_rov_variant) {
    ucode::EmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
    rov_opts.param_gen_enable = key.param_gen_enable;
    rov_opts.param_gen_pos =
        key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U);
    rov_opts.interpolator_flat_mask = eff_flat_mask;
    rov_opts.interpolator_centroid_mask = eff_centroid_mask;
    const ucode::CompiledShader rebuilt_ps =
        ucode::CompileUcodeToMsl4(ps_copy.raw_dwords, ucode::ShaderType::kPixel, rov_opts);
    if (!rebuilt_ps.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit Tier-B ROV PS tess variant: " + rebuilt_ps.error;
      return result;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_ps.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString stringWithFormat:@"Xello-PSTessRov-%016llX",
                                                 static_cast<unsigned long long>(key.ps_hash)];
      NSError* err = nil;
      id<MTLLibrary> rov_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (rov_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (err != nil && err.localizedDescription != nil)
                ? std::string([err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to compile Tier-B ROV tess PS");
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
  } else if (has_ps && need_ps_variant) {
    ucode::EmitOptions ps_opts{};
    ps_opts.rt_blend_modes = effective_blend_modes;
    ps_opts.edram_blend_rt_mask = prog_rt_mask;
    ps_opts.enable_programmable_blend_read = true;
    ps_opts.param_gen_enable = key.param_gen_enable;
    ps_opts.param_gen_pos =
        key.param_gen_enable ? key.param_gen_pos : static_cast<std::uint8_t>(0U);
    ps_opts.interpolator_flat_mask = eff_flat_mask;
    ps_opts.interpolator_centroid_mask = eff_centroid_mask;
    ps_opts.dual_source_blend_rt0 = key.dual_source_rt0;
    const ucode::CompiledShader rebuilt_ps =
        ucode::CompileUcodeToMsl4(ps_copy.raw_dwords, ucode::ShaderType::kPixel, ps_opts);
    if (!rebuilt_ps.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit tess PS variant: " + rebuilt_ps.error;
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "PipelineCache: tess PS variant emit failed (PS={:016X}): {}", key.ps_hash,
                      result.error_message);
      return result;
    }
    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:rebuilt_ps.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-PSTessVar-%016llX-%04X-P%u%s",
                           static_cast<unsigned long long>(key.ps_hash), packed_modes,
                           key.param_gen_enable ? static_cast<unsigned>(key.param_gen_pos) : 0U,
                           key.dual_source_rt0 ? "-DS1" : ""];
      NSError* err = nil;
      id<MTLLibrary> ps_lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&err];
      if (ps_lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message = (err != nil && err.localizedDescription != nil)
                                   ? std::string([err.localizedDescription UTF8String])
                                   : std::string("MTL4Compiler failed to compile tess PS variant");
        XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                        "PipelineCache: tess PS variant compile failed (PS={:016X}): {}",
                        key.ps_hash, result.error_message);
        return result;
      }
      ps_copy.library = ps_lib;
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
              .ps_point_sprite_coord_input = false,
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
    can_use_unspecialized_base = key.rasterization_enabled && !key.rov_edram_mode &&
                                 !key.depth_only_pass && has_any_hw_blend_rt &&
                                 !has_any_prog_blend_rt && !key.dual_source_rt0;
  }

  @autoreleasepool {
    const auto build_tess_desc = [&](bool unspecialized) -> MTL4MeshRenderPipelineDescriptor* {
      MTL4MeshRenderPipelineDescriptor* desc = [[MTL4MeshRenderPipelineDescriptor alloc] init];

      MTL4LibraryFunctionDescriptor* obj_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      obj_fn.library = vs_tess.library;
      obj_fn.name = [NSString stringWithUTF8String:ucode::tess_object_entry_point_name.data()];

      MTL4LibraryFunctionDescriptor* mesh_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
      mesh_fn.library = vs_tess.library;
      mesh_fn.name = [NSString
          stringWithUTF8String:is_line_patch ? ucode::tess_line_mesh_entry_point_name.data()
                                             : ucode::tess_tri_mesh_entry_point_name.data()];

      desc.objectFunctionDescriptor = obj_fn;
      desc.meshFunctionDescriptor = mesh_fn;
      desc.payloadMemoryLength = sizeof(ucode::XelloTessObjectPayloadLayout);
      desc.maxTotalThreadsPerObjectThreadgroup = ucode::tess_object_threads_per_threadgroup;
      desc.maxTotalThreadsPerMeshThreadgroup = ucode::tess_mesh_threads_per_threadgroup;
      desc.maxTotalThreadgroupsPerMeshGrid = is_line_patch ? 1U : ucode::tess_max_mesh_grid_tgs;

      const bool skip_ps_for_depth_only =
          key.depth_only_pass && !key.rov_edram_mode &&
          (!has_ps || (!ps_copy.metadata.uses_kill && !ps_copy.metadata.writes_depth &&
                       !ps_copy.metadata.uses_memexport && !key.alpha_test_enable));
      if (key.rasterization_enabled && skip_ps_for_depth_only) {
        desc.fragmentFunctionDescriptor = nil;
        desc.rasterizationEnabled = YES;
      } else if (key.rasterization_enabled && has_ps && ps_copy.library != nil) {
        MTL4LibraryFunctionDescriptor* ps_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
        ps_fn.library = ps_copy.library;
        ps_fn.name = [NSString stringWithUTF8String:ps_copy.entry_point_name.c_str()];
        desc.fragmentFunctionDescriptor = ps_fn;
        desc.rasterizationEnabled = YES;
      } else {
        desc.fragmentFunctionDescriptor = nil;
        desc.rasterizationEnabled = NO;
      }

      desc.rasterSampleCount = std::max<NSUInteger>(1U, key.sample_count);
      desc.alphaToCoverageState = (!key.rov_edram_mode && !key.depth_only_pass &&
                                   key.alpha_to_coverage && key.rasterization_enabled)
                                      ? MTL4AlphaToCoverageStateEnabled
                                      : MTL4AlphaToCoverageStateDisabled;
      ConfigureMeshColorAttachments(
          desc, key, active_mask, has_ps ? ps_copy.programmable_blend_rt_mask : 0U, unspecialized);

      const std::uint64_t state_hash = ComputeDeterministicPipelineStateHash(key, unspecialized);
      const char* tess_tag =
          key.rov_edram_mode
              ? (is_line_patch ? "GuestTessLineRovPSO" : "GuestTessTriRovPSO")
              : (unspecialized
                     ? (is_line_patch ? "GuestTessLineUnspecPSO" : "GuestTessTriUnspecPSO")
                     : (is_line_patch ? "GuestTessLinePSO" : "GuestTessTriPSO"));
      desc.label = [NSString stringWithFormat:@"Xello-%s-VS%016llX-PS%016llX-S%016llX", tess_tag,
                                              static_cast<unsigned long long>(key.vs_hash),
                                              static_cast<unsigned long long>(key.ps_hash),
                                              static_cast<unsigned long long>(state_hash)];
      return desc;
    };

    MTL4MeshRenderPipelineDescriptor* spec_desc = build_tess_desc(/*unspecialized=*/false);
    const bool used_lookup_archive =
        (active_lookup_archives != nil) || (active_task_options != nil);
    bool hit_warm_archive_binary = false;
    bool hit_base_archive_binary = false;
    bool used_fast_spec = false;
    bool seeded_base_harvested = false;
    bool spec_harvested = false;
    NSError* pso_err = nil;
    id<MTLRenderPipelineState> pso = nil;
    id<MTLRenderPipelineState> seeded_base_pso = nil;

    if (active_lookup_archives != nil) {
      pso = LookupRenderPipelineInArchives(active_lookup_archives, spec_desc);
      if (pso != nil) {
        hit_warm_archive_binary = true;
      }
    }
    if (pso == nil && can_use_unspecialized_base) {
      id<MTLRenderPipelineState> base_template = cached_base_pso;
      const bool base_was_ready = (base_template != nil);
      if (base_template == nil) {
        MTL4MeshRenderPipelineDescriptor* base_desc = build_tess_desc(/*unspecialized=*/true);
        if (active_lookup_archives != nil) {
          seeded_base_pso = LookupRenderPipelineInArchives(active_lookup_archives, base_desc);
          if (seeded_base_pso != nil) {
            hit_base_archive_binary = true;
            base_template = seeded_base_pso;
          }
        }
        NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                       active_lib_compiler);
        if (base_template == nil) {
          NSError* base_err = nil;
          seeded_base_pso = [lease.compiler newRenderPipelineStateWithDescriptor:base_desc
                                                             compilerTaskOptions:active_task_options
                                                                           error:&base_err];
          seeded_base_harvested = (seeded_base_pso != nil && lease.harvests_to_serializer);
          base_template = seeded_base_pso;
        }
        if (base_template != nil) {
          NSError* spec_err = nil;
          pso = [lease.compiler newRenderPipelineStateBySpecializationWithDescriptor:spec_desc
                                                                            pipeline:base_template
                                                                               error:&spec_err];
          if (pso != nil) {
            if (hit_base_archive_binary) {
              used_fast_spec = true;
            }
          }
        }
        if (pso == nil) {
          pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                                 compilerTaskOptions:active_task_options
                                                               error:&pso_err];
          spec_harvested = (pso != nil && lease.harvests_to_serializer);
        }
      } else {
        NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                       active_lib_compiler);
        NSError* spec_err = nil;
        pso = [lease.compiler newRenderPipelineStateBySpecializationWithDescriptor:spec_desc
                                                                          pipeline:base_template
                                                                             error:&spec_err];
        if (pso != nil) {
          used_fast_spec = base_was_ready;
        } else {
          pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                                 compilerTaskOptions:active_task_options
                                                               error:&pso_err];
          spec_harvested = (pso != nil && lease.harvests_to_serializer);
        }
      }
    } else if (pso == nil) {
      NonBlockingCompilerLease lease(impl_->compiler_serializer_mutex, active_compiler,
                                     active_lib_compiler);
      pso = [lease.compiler newRenderPipelineStateWithDescriptor:spec_desc
                                             compilerTaskOptions:active_task_options
                                                           error:&pso_err];
      spec_harvested = (pso != nil && lease.harvests_to_serializer);
    }
    const auto t1 = std::chrono::steady_clock::now();
    result.cold_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (used_lookup_archive) {
      impl_->archive_lookup_enabled_compiles.fetch_add(1U, std::memory_order_relaxed);
    }
    if (hit_warm_archive_binary || hit_base_archive_binary) {
      impl_->archive_binary_hits.fetch_add(1U, std::memory_order_relaxed);
    }

    if (pso == nil) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message =
          (pso_err != nil && pso_err.localizedDescription != nil)
              ? std::string([pso_err.localizedDescription UTF8String])
              : std::string("MTL4Compiler failed to build guest tessellation render pipeline");
      XELLO_LOG_ERROR(xello::base::LogCategory::kGpu,
                      "PipelineCache: guest tess PSO failed (VS={:016X} PS={:016X}): {}",
                      key.vs_hash, key.ps_hash, result.error_message);
      return result;
    }

    if (used_fast_spec) {
      impl_->fast_specializations.fetch_add(1U, std::memory_order_relaxed);
    }

    std::scoped_lock lock(impl_->mutex);
    if (seeded_base_pso != nil) {
      if (seeded_base_harvested && active_compiler == impl_->compiler) {
        ++impl_->pipelines_harvested_in_serializer;
      }
      const auto [bit, binserted] = impl_->unspecialized_guest_tess_psos.try_emplace(tess_base_key);
      if (binserted) {
        bit->second = CachedPipelineEntry{
            .handle = 0U,
            .pso = seeded_base_pso,
            .vs_compat_library = nil,
            .vs_compat_entry_point = {},
            .counted_as_unspecialized = false,
        };
      }
    }
    if (!hit_warm_archive_binary && spec_harvested && active_compiler == impl_->compiler) {
      ++impl_->pipelines_harvested_in_serializer;
    }
    const auto [it, inserted] = impl_->guest_tess_psos.try_emplace(tess_key);
    if (inserted) {
      const std::uint64_t handle = impl_->RegisterPipelineHandleLocked(pso);
      it->second = CachedPipelineEntry{
          .handle = handle,
          .pso = pso,
          .vs_compat_library = nil,
          .vs_compat_entry_point = {},
          .counted_as_unspecialized = false,
      };
      ++impl_->compiled_guest_tess_psos;
      if (key.rov_edram_mode) {
        ++impl_->compiled_rov_psos;
      }
      PushLatencySample(impl_->cold_pso_compile_ms, impl_->cold_pso_compile_cursor,
                        result.cold_compile_ms);
    }
    result.ok = true;
    result.is_specialized = true;
    result.pipeline_handle = it->second.handle;
    return result;
  }
}

ComputePipelineLookupResult PipelineCache::GetOrCreateGuestTessComputePipeline(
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
  ucode::EmitOptions cs_opts{};
  cs_opts.tessellation_domain_mode = true;
  cs_opts.compute_memexport_mode = true;
  cs_opts.enable_memexport = true;
  ShaderVariantKey cs_vkey{};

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
    cs_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    cs_vkey = MakeShaderVariantKey(vs_hash, cs_opts);
    active_compiler = impl_->compiler;
    active_lib_compiler =
        (impl_->library_compiler != nil) ? impl_->library_compiler : impl_->compiler;
    active_lookup_archives = impl_->lookup_archives;
    active_task_options = impl_->task_options;

    if (const auto pit = impl_->guest_tess_compute_psos.find(vs_hash);
        pit != impl_->guest_tess_compute_psos.end()) {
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
    const ucode::CompiledShader compiled =
        ucode::CompileUcodeToMsl4(raw_dwords, ucode::ShaderType::kVertex, cs_opts);
    if (!compiled.ok) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      result.error_message = "Failed to emit guest tess compute shader: " + compiled.error;
      return result;
    }

    @autoreleasepool {
      MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
      lib_desc.source = [NSString stringWithUTF8String:compiled.msl_source.c_str()];
      lib_desc.options = MakeMsl41CompileOptions();
      lib_desc.name = [NSString
          stringWithFormat:@"Xello-CSTessMemExp-%016llX", static_cast<unsigned long long>(vs_hash)];
      NSError* lib_err = nil;
      id<MTLLibrary> lib = [active_lib_compiler newLibraryWithDescriptor:lib_desc error:&lib_err];
      if (lib == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (lib_err != nil && lib_err.localizedDescription != nil)
                ? std::string([lib_err.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to compile guest tess compute library");
        return result;
      }

      cs_entry.hash = vs_hash;
      cs_entry.type = ShaderType::kVertex;
      cs_entry.entry_point_name = compiled.entry_point_name;
      cs_entry.metadata = compiled.ir_module.metadata;
      cs_entry.rgb_vfetch_bindings = compiled.rgb_vfetch_bindings;
      cs_entry.memexport_info = compiled.memexport_info;
      cs_entry.is_compute_memexport = true;
      cs_entry.is_tessellation_domain = true;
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
    comp_desc.label = [NSString stringWithFormat:@"Xello-CSTessMemExpPSO-%016llX",
                                                 static_cast<unsigned long long>(vs_hash)];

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
              : std::string("MTL4Compiler failed to build guest tess compute PSO");
      return result;
    }

    std::scoped_lock lock(impl_->mutex);
    if (!hit_warm_archive_binary && harvested && active_compiler == impl_->compiler) {
      ++impl_->pipelines_harvested_in_serializer;
    }
    const auto [it, inserted] = impl_->guest_tess_compute_psos.try_emplace(vs_hash);
    if (inserted) {
      const std::uint64_t handle = impl_->RegisterComputePipelineHandleLocked(pso);
      it->second = CachedComputePipelineEntry{
          .handle = handle,
          .memexport_info = cs_entry.memexport_info,
          .pso = pso,
      };
      ++impl_->compiled_guest_tess_compute_psos;
      ++impl_->compiled_compute_memexport_psos;
    }
    result.ok = true;
    result.pipeline_handle = it->second.handle;
    result.memexport_info = it->second.memexport_info;
    return result;
  }
}

}  // namespace xello::gpu::metal4
