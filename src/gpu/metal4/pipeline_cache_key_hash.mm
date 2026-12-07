// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "pipeline_cache_internal.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace xello::gpu::metal4 {

MTLBlendFactor MapBlendFactor(BlendFactor factor) noexcept {
  switch (factor) {
    case BlendFactor::kZero:
      return MTLBlendFactorZero;
    case BlendFactor::kOne:
      return MTLBlendFactorOne;
    case BlendFactor::kSrcColor:
      return MTLBlendFactorSourceColor;
    case BlendFactor::kOneMinusSrcColor:
      return MTLBlendFactorOneMinusSourceColor;
    case BlendFactor::kSrcAlpha:
      return MTLBlendFactorSourceAlpha;
    case BlendFactor::kOneMinusSrcAlpha:
      return MTLBlendFactorOneMinusSourceAlpha;
    case BlendFactor::kDstColor:
      return MTLBlendFactorDestinationColor;
    case BlendFactor::kOneMinusDstColor:
      return MTLBlendFactorOneMinusDestinationColor;
    case BlendFactor::kDstAlpha:
      return MTLBlendFactorDestinationAlpha;
    case BlendFactor::kOneMinusDstAlpha:
      return MTLBlendFactorOneMinusDestinationAlpha;
    case BlendFactor::kConstantColor:
      return MTLBlendFactorBlendColor;
    case BlendFactor::kOneMinusConstantColor:
      return MTLBlendFactorOneMinusBlendColor;
    case BlendFactor::kConstantAlpha:
      return MTLBlendFactorBlendAlpha;
    case BlendFactor::kOneMinusConstantAlpha:
      return MTLBlendFactorOneMinusBlendAlpha;
    case BlendFactor::kSrcAlphaSaturate:
      return MTLBlendFactorSourceAlphaSaturated;
    case BlendFactor::kSrc1Color:
      return MTLBlendFactorSource1Color;
    case BlendFactor::kOneMinusSrc1Color:
      return MTLBlendFactorOneMinusSource1Color;
    case BlendFactor::kSrc1Alpha:
      return MTLBlendFactorSource1Alpha;
    case BlendFactor::kOneMinusSrc1Alpha:
      return MTLBlendFactorOneMinusSource1Alpha;
  }
  return MTLBlendFactorOne;
}

MTLBlendOperation MapBlendOp(BlendOp op) noexcept {
  switch (op) {
    case BlendOp::kAdd:
      return MTLBlendOperationAdd;
    case BlendOp::kSubtract:
      return MTLBlendOperationSubtract;
    case BlendOp::kMin:
      return MTLBlendOperationMin;
    case BlendOp::kMax:
      return MTLBlendOperationMax;
    case BlendOp::kReverseSubtract:
      return MTLBlendOperationReverseSubtract;
  }
  return MTLBlendOperationAdd;
}

MTLColorWriteMask MapWriteMask(std::uint8_t mask) noexcept {
  MTLColorWriteMask out = MTLColorWriteMaskNone;
  if ((mask & 0x1U) != 0U) {
    out |= MTLColorWriteMaskRed;
  }
  if ((mask & 0x2U) != 0U) {
    out |= MTLColorWriteMaskGreen;
  }
  if ((mask & 0x4U) != 0U) {
    out |= MTLColorWriteMaskBlue;
  }
  if ((mask & 0x8U) != 0U) {
    out |= MTLColorWriteMaskAlpha;
  }
  return out;
}

std::uint64_t ComputeDeterministicPipelineStateHash(const RenderPipelineKey& key,
                                                    bool unspecialized) noexcept {
  std::uint64_t h = 0xCBF29CE484222325ULL;
  const std::uint64_t top =
      static_cast<std::uint64_t>(key.color_target_mask) |
      (static_cast<std::uint64_t>(key.sample_count) << 8U) |
      (key.rasterization_enabled ? (1ULL << 16U) : 0ULL) |
      (key.rov_edram_mode ? (1ULL << 17U) : 0ULL) | (unspecialized ? (1ULL << 18U) : 0ULL) |
      (key.alpha_to_coverage ? (1ULL << 19U) : 0ULL) |
      (key.param_gen_enable ? (1ULL << 20U) : 0ULL) |
      (key.ps_point_sprite_coord_input ? (1ULL << 21U) : 0ULL) |
      (key.emit_user_clip_planes ? (1ULL << 22U) : 0ULL) |
      (key.depth_only_pass ? (1ULL << 23U) : 0ULL) |
      (static_cast<std::uint64_t>(key.param_gen_enable ? key.param_gen_pos : 0U) << 24U) |
      (key.dual_source_rt0 ? (1ULL << 30U) : 0ULL) |
      (key.alpha_test_enable ? (1ULL << 31U) : 0ULL) |
      (static_cast<std::uint64_t>(key.interpolator_flat_mask) << 32U) |
      (static_cast<std::uint64_t>(key.interpolator_centroid_mask) << 48U);
  h = Fnv1aMix(h, top);
  const std::uint8_t mask = (key.rasterization_enabled && !key.depth_only_pass)
                                ? ((key.color_target_mask != 0U) ? key.color_target_mask : 0x1U)
                                : 0U;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((mask & (1U << i)) == 0U) {
      continue;
    }
    const ColorAttachmentBlendKey& att = key.attachments[i];
    std::uint64_t bits = static_cast<std::uint64_t>(att.format) |
                         (static_cast<std::uint64_t>(att.edram_blend_mode) << 8U);
    if (!unspecialized) {
      bits |= (att.blend_enabled ? (1ULL << 16U) : 0ULL) |
              (static_cast<std::uint64_t>(att.src_rgb) << 17U) |
              (static_cast<std::uint64_t>(att.dst_rgb) << 23U) |
              (static_cast<std::uint64_t>(att.rgb_op) << 29U) |
              (static_cast<std::uint64_t>(att.src_alpha) << 33U) |
              (static_cast<std::uint64_t>(att.dst_alpha) << 39U) |
              (static_cast<std::uint64_t>(att.alpha_op) << 45U) |
              (static_cast<std::uint64_t>(att.write_mask) << 49U);
    }
    h = Fnv1aMix(h, bits);
  }
  return h;
}

std::size_t BasePipelineKeyHash::operator()(const BasePipelineKey& k) const noexcept {
  std::size_t h = std::hash<std::uint64_t>{}(k.vs_hash);
  h ^= std::hash<std::uint64_t>{}(k.ps_hash) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
  const std::uint32_t packed = static_cast<std::uint32_t>(k.color_target_mask) |
                               (static_cast<std::uint32_t>(k.sample_count) << 8U) |
                               (k.rasterization_enabled ? (1U << 16U) : 0U) |
                               (static_cast<std::uint32_t>(k.color_formats[0]) << 17U) |
                               (static_cast<std::uint32_t>(k.color_formats[1]) << 21U) |
                               (static_cast<std::uint32_t>(k.color_formats[2]) << 25U) |
                               (static_cast<std::uint32_t>(k.color_formats[3]) << 29U);
  h ^= std::hash<std::uint32_t>{}(packed) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
  h ^= (static_cast<std::size_t>(k.packed_blend_modes) | (k.rov_edram_mode ? (1ULL << 16U) : 0U) |
        (k.alpha_to_coverage ? (1ULL << 17U) : 0U) | (k.param_gen_enable ? (1ULL << 18U) : 0U) |
        (k.ps_point_sprite_coord_input ? (1ULL << 19U) : 0U) |
        (k.emit_user_clip_planes ? (1ULL << 20U) : 0U) | (k.depth_only_pass ? (1ULL << 21U) : 0U) |
        (k.alpha_test_enable ? (1ULL << 22U) : 0U) | (k.dual_source_rt0 ? (1ULL << 23U) : 0U) |
        (static_cast<std::size_t>(k.param_gen_enable ? k.param_gen_pos : 0U) << 24U) |
        (static_cast<std::size_t>(k.interpolator_flat_mask) << 32U) |
        (static_cast<std::size_t>(k.interpolator_centroid_mask) << 48U)) *
       0x9E3779B97F4A7C15ULL;
  return h;
}

std::size_t RenderPipelineKeyHash::operator()(const RenderPipelineKey& k) const noexcept {
  std::size_t h = std::hash<std::uint64_t>{}(k.vs_hash);
  h ^= std::hash<std::uint64_t>{}(k.ps_hash) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
  h ^= (static_cast<std::size_t>(k.color_target_mask) << 1U) ^
       (static_cast<std::size_t>(k.sample_count) << 9U) ^ (k.rasterization_enabled ? 1U : 0U) ^
       (k.rov_edram_mode ? (1ULL << 17U) : 0ULL) ^ (k.alpha_to_coverage ? (1ULL << 18U) : 0ULL) ^
       (k.param_gen_enable ? (1ULL << 19U) : 0ULL) ^
       (k.ps_point_sprite_coord_input ? (1ULL << 20U) : 0ULL) ^
       (k.emit_user_clip_planes ? (1ULL << 21U) : 0ULL) ^
       (k.depth_only_pass ? (1ULL << 22U) : 0ULL) ^ (k.alpha_test_enable ? (1ULL << 23U) : 0ULL) ^
       (static_cast<std::size_t>(k.param_gen_enable ? k.param_gen_pos : 0U) << 24U) ^
       (k.dual_source_rt0 ? (1ULL << 31U) : 0ULL) ^
       (static_cast<std::size_t>(k.interpolator_flat_mask) << 32U) ^
       (static_cast<std::size_t>(k.interpolator_centroid_mask) << 48U);
  for (const auto& att : k.attachments) {
    const std::uint64_t bits = static_cast<std::uint64_t>(att.format) |
                               (static_cast<std::uint64_t>(att.edram_blend_mode) << 5U) |
                               (att.blend_enabled ? (1ULL << 8U) : 0ULL) |
                               (static_cast<std::uint64_t>(att.src_rgb) << 9U) |
                               (static_cast<std::uint64_t>(att.dst_rgb) << 15U) |
                               (static_cast<std::uint64_t>(att.rgb_op) << 21U) |
                               (static_cast<std::uint64_t>(att.src_alpha) << 25U) |
                               (static_cast<std::uint64_t>(att.dst_alpha) << 31U) |
                               (static_cast<std::uint64_t>(att.alpha_op) << 37U) |
                               (static_cast<std::uint64_t>(att.write_mask) << 41U);
    h ^= std::hash<std::uint64_t>{}(bits) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
  }
  return h;
}

std::size_t PsVariantKeyHash::operator()(const PsVariantKey& k) const noexcept {
  const std::uint64_t extra =
      static_cast<std::uint64_t>(k.packed_blend_modes) |
      (k.param_gen_enable ? (1ULL << 16U) : 0ULL) |
      (k.ps_point_sprite_coord_input ? (1ULL << 17U) : 0ULL) |
      (k.dual_source_rt0 ? (1ULL << 18U) : 0ULL) |
      (static_cast<std::uint64_t>(k.param_gen_enable ? k.param_gen_pos : 0U) << 24U) |
      (static_cast<std::uint64_t>(k.interpolator_flat_mask) << 32U) |
      (static_cast<std::uint64_t>(k.interpolator_centroid_mask) << 48U);
  return std::hash<std::uint64_t>{}(k.ps_hash ^ (extra * 0x9E3779B97F4A7C15ULL));
}

ShaderVariantKey MakeShaderVariantKey(std::uint64_t hash, const ucode::EmitOptions& opts) {
  return ShaderVariantKey{
      .ucode_hash = hash,
      .entry_point_name = opts.entry_point_name,
      .use_rgb_texture_buffers_vfetch = opts.use_rgb_texture_buffers_vfetch,
      .enable_invariant_position = opts.enable_invariant_position,
      .emit_all_interpolators = opts.emit_all_interpolators,
      .edram_blend_mode = opts.edram_blend_mode,
      .edram_blend_rt_mask = opts.edram_blend_rt_mask,
      .rt_blend_modes = opts.rt_blend_modes,
      .enable_programmable_blend_read = opts.enable_programmable_blend_read,
      .enable_memexport = opts.enable_memexport,
      .rov_edram_mode = opts.rov_edram_mode,
      .compute_memexport_mode = opts.compute_memexport_mode,
      .tessellation_domain_mode = opts.tessellation_domain_mode,
      .rasterization_disabled_memexport = opts.rasterization_disabled_memexport,
      .emit_mesh_callable_vs = opts.emit_mesh_callable_vs,
      .emit_tess_mesh_vs = opts.emit_tess_mesh_vs,
      .param_gen_enable = opts.param_gen_enable,
      .param_gen_pos = opts.param_gen_enable ? opts.param_gen_pos : static_cast<std::uint8_t>(0U),
      .ps_point_sprite_coord_input = opts.ps_point_sprite_coord_input,
      .emit_alpha_test = opts.emit_alpha_test,
      .emit_user_clip_planes = opts.emit_user_clip_planes,
      .interpolator_flat_mask = opts.interpolator_flat_mask,
      .interpolator_centroid_mask = opts.interpolator_centroid_mask,
      .dual_source_blend_rt0 = opts.dual_source_blend_rt0,
  };
}

bool IsCanonicalDefaultEmitOptions(const ucode::EmitOptions& opts,
                                   bool default_rgb_vfetch) noexcept {
  return opts.entry_point_name.empty() &&
         opts.use_rgb_texture_buffers_vfetch == default_rgb_vfetch &&
         opts.enable_invariant_position && !opts.emit_all_interpolators &&
         opts.edram_blend_mode == ucode::EdramBlendMode::kNone &&
         opts.edram_blend_rt_mask == 0xFU &&
         opts.rt_blend_modes[0] == ucode::EdramBlendMode::kNone &&
         opts.rt_blend_modes[1] == ucode::EdramBlendMode::kNone &&
         opts.rt_blend_modes[2] == ucode::EdramBlendMode::kNone &&
         opts.rt_blend_modes[3] == ucode::EdramBlendMode::kNone &&
         opts.enable_programmable_blend_read && opts.enable_memexport && !opts.rov_edram_mode &&
         !opts.compute_memexport_mode && !opts.tessellation_domain_mode &&
         !opts.rasterization_disabled_memexport && !opts.emit_mesh_callable_vs &&
         !opts.emit_tess_mesh_vs && !opts.param_gen_enable && !opts.ps_point_sprite_coord_input &&
         opts.emit_alpha_test && !opts.emit_user_clip_planes && opts.interpolator_flat_mask == 0U &&
         opts.interpolator_centroid_mask == 0U && !opts.dual_source_blend_rt0;
}

BasePipelineKey MakeBasePipelineKey(const RenderPipelineKey& canonical_key,
                                    std::uint16_t packed_modes) noexcept {
  const std::uint8_t active_mask =
      (canonical_key.rasterization_enabled && !canonical_key.rov_edram_mode &&
       !canonical_key.depth_only_pass)
          ? ((canonical_key.color_target_mask != 0U)
                 ? static_cast<std::uint8_t>(canonical_key.color_target_mask & 0xFU)
                 : static_cast<std::uint8_t>(0x1U))
          : static_cast<std::uint8_t>(0U);
  return BasePipelineKey{
      .vs_hash = canonical_key.vs_hash,
      .ps_hash = canonical_key.rasterization_enabled ? canonical_key.ps_hash : 0U,
      .color_target_mask = active_mask,
      .sample_count = std::max<std::uint8_t>(1U, canonical_key.sample_count),
      .rasterization_enabled = canonical_key.rasterization_enabled,
      .rov_edram_mode = canonical_key.rov_edram_mode,
      .depth_only_pass = canonical_key.depth_only_pass,
      .alpha_test_enable = canonical_key.alpha_test_enable,
      .alpha_to_coverage = canonical_key.alpha_to_coverage,
      .param_gen_enable = canonical_key.param_gen_enable,
      .param_gen_pos = canonical_key.param_gen_enable ? canonical_key.param_gen_pos
                                                      : static_cast<std::uint8_t>(0U),
      .ps_point_sprite_coord_input = canonical_key.ps_point_sprite_coord_input,
      .emit_user_clip_planes = canonical_key.emit_user_clip_planes,
      .interpolator_flat_mask = canonical_key.interpolator_flat_mask,
      .interpolator_centroid_mask = canonical_key.interpolator_centroid_mask,
      .dual_source_rt0 = canonical_key.dual_source_rt0,
      .packed_blend_modes = packed_modes,
      .color_formats =
          {
              ((active_mask & 0x1U) != 0U) ? canonical_key.attachments[0].format
                                           : ColorRenderTargetFormat::k_8_8_8_8,
              ((active_mask & 0x2U) != 0U) ? canonical_key.attachments[1].format
                                           : ColorRenderTargetFormat::k_8_8_8_8,
              ((active_mask & 0x4U) != 0U) ? canonical_key.attachments[2].format
                                           : ColorRenderTargetFormat::k_8_8_8_8,
              ((active_mask & 0x8U) != 0U) ? canonical_key.attachments[3].format
                                           : ColorRenderTargetFormat::k_8_8_8_8,
          },
  };
}

std::size_t GuestTessPipelineKeyHash::operator()(const GuestTessPipelineKey& k) const noexcept {
  const std::size_t h = RenderPipelineKeyHash{}(k.render_key);
  return k.is_line_patch ? (h ^ 0x517CC1B727220A95ULL) : h;
}

std::size_t GuestTessBasePipelineKeyHash::operator()(
    const GuestTessBasePipelineKey& k) const noexcept {
  const std::size_t h = BasePipelineKeyHash{}(k.base_key);
  return k.is_line_patch ? (h ^ 0x517CC1B727220A95ULL) : h;
}

std::size_t ShaderVariantKeyHash::operator()(const ShaderVariantKey& k) const noexcept {
  std::uint64_t h = Fnv1aMix(14695981039346656037ULL, k.ucode_hash);
  const std::uint64_t flags = (k.use_rgb_texture_buffers_vfetch ? (1ULL << 0U) : 0ULL) |
                              (k.enable_invariant_position ? (1ULL << 1U) : 0ULL) |
                              (k.emit_all_interpolators ? (1ULL << 2U) : 0ULL) |
                              (k.enable_programmable_blend_read ? (1ULL << 3U) : 0ULL) |
                              (k.enable_memexport ? (1ULL << 4U) : 0ULL) |
                              (k.rov_edram_mode ? (1ULL << 5U) : 0ULL) |
                              (k.compute_memexport_mode ? (1ULL << 6U) : 0ULL) |
                              (k.tessellation_domain_mode ? (1ULL << 7U) : 0ULL) |
                              (k.rasterization_disabled_memexport ? (1ULL << 8U) : 0ULL) |
                              (k.emit_mesh_callable_vs ? (1ULL << 9U) : 0ULL) |
                              (k.param_gen_enable ? (1ULL << 10U) : 0ULL) |
                              (k.ps_point_sprite_coord_input ? (1ULL << 11U) : 0ULL) |
                              (static_cast<std::uint64_t>(k.edram_blend_mode) << 12U) |
                              (static_cast<std::uint64_t>(k.edram_blend_rt_mask) << 16U) |
                              (static_cast<std::uint64_t>(k.rt_blend_modes[0]) << 24U) |
                              (static_cast<std::uint64_t>(k.rt_blend_modes[1]) << 28U) |
                              (static_cast<std::uint64_t>(k.rt_blend_modes[2]) << 32U) |
                              (static_cast<std::uint64_t>(k.rt_blend_modes[3]) << 36U) |
                              (k.emit_alpha_test ? (1ULL << 40U) : 0ULL) |
                              (k.emit_user_clip_planes ? (1ULL << 41U) : 0ULL) |
                              (k.dual_source_blend_rt0 ? (1ULL << 42U) : 0ULL) |
                              (k.emit_tess_mesh_vs ? (1ULL << 43U) : 0ULL) |
                              (static_cast<std::uint64_t>(k.param_gen_pos) << 48U);
  h = Fnv1aMix(h, flags);
  const std::uint64_t interp_masks =
      static_cast<std::uint64_t>(k.interpolator_flat_mask) |
      (static_cast<std::uint64_t>(k.interpolator_centroid_mask) << 16U);
  if (interp_masks != 0U) {
    h = Fnv1aMix(h, interp_masks);
  }
  if (!k.entry_point_name.empty()) {
    h = Fnv1aMix(h, std::hash<std::string>{}(k.entry_point_name));
  }
  return static_cast<std::size_t>(h);
}

bool RequiresDirectSpecializedRenderPipeline(const RenderPipelineKey& key,
                                             bool enable_async_specialization,
                                             std::uint8_t ps_prog_blend_rt_mask) noexcept {
  if (!key.rasterization_enabled || key.rov_edram_mode || key.depth_only_pass) {
    return false;
  }
  const std::uint8_t active_mask =
      (key.color_target_mask != 0U) ? key.color_target_mask : static_cast<std::uint8_t>(0x1U);
  bool has_any_hw_blend_rt = false;
  bool has_any_prog_blend_rt = false;
  bool any_hw_blend_enabled = false;
  bool all_hw_blend_write_masks_full = true;
  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((active_mask & (1U << i)) == 0U) {
      continue;
    }
    const bool is_prog =
        (EffectiveAttachmentBlendMode(key.attachments[i]) != ucode::EdramBlendMode::kNone) ||
        ((ps_prog_blend_rt_mask & (1U << i)) != 0U);
    if (is_prog) {
      has_any_prog_blend_rt = true;
    } else {
      has_any_hw_blend_rt = true;
      if ((key.attachments[i].write_mask & 0xFU) != 0xFU) {
        all_hw_blend_write_masks_full = false;
      }
      if (key.attachments[i].blend_enabled) {
        any_hw_blend_enabled = true;
      }
    }
  }
  return has_any_prog_blend_rt ||
         (has_any_hw_blend_rt && (!enable_async_specialization || !all_hw_blend_write_masks_full ||
                                  any_hw_blend_enabled || key.dual_source_rt0));
}

RenderPipelineKey CanonicalizeRenderPipelineKey(const RenderPipelineKey& raw,
                                                const ucode::ShaderMetadata* ps_metadata,
                                                std::uint8_t ps_prog_blend_rt_mask,
                                                bool ps_can_synthesize_prog_blend) noexcept {
  RenderPipelineKey out{};
  out.vs_hash = raw.vs_hash;
  out.sample_count = std::max<std::uint8_t>(1U, raw.sample_count);
  out.rasterization_enabled = raw.rasterization_enabled;
  if (!raw.rasterization_enabled) {
    out.color_target_mask = 0U;
    return out;
  }

  out.emit_user_clip_planes = raw.emit_user_clip_planes;
  out.rov_edram_mode = raw.rov_edram_mode;
  out.depth_only_pass = !raw.rov_edram_mode && raw.depth_only_pass;

  const bool skip_ps_for_depth_only =
      out.depth_only_pass && !out.rov_edram_mode &&
      (ps_metadata == nullptr || (!ps_metadata->uses_kill && !ps_metadata->writes_depth &&
                                  !ps_metadata->uses_memexport && !raw.alpha_test_enable));
  if (skip_ps_for_depth_only) {
    out.ps_hash = 0U;
    out.color_target_mask = 0U;
    return out;
  }

  out.ps_hash = raw.ps_hash;
  // On color passes (and depth-only passes whose PS already kills/writes depth/memexports), alpha
  // test is evaluated dynamically via `sys.alpha_test` / `sys.alpha_test_ref` and does not alter
  // the Metal pipeline state. Preserve `alpha_test_enable = true` ONLY on depth-only passes where
  // it is the sole reason the pixel shader is retained (so BuildPipelineDescriptor keeps the PS!).
  out.alpha_test_enable = out.depth_only_pass && !out.rov_edram_mode && raw.alpha_test_enable &&
                          ps_metadata != nullptr && !ps_metadata->uses_kill &&
                          !ps_metadata->writes_depth && !ps_metadata->uses_memexport;
  if (out.ps_hash != 0U) {
    out.param_gen_enable = raw.param_gen_enable;
    out.param_gen_pos = raw.param_gen_enable ? raw.param_gen_pos : static_cast<std::uint8_t>(0U);
    out.ps_point_sprite_coord_input = raw.ps_point_sprite_coord_input;
    if (ps_metadata != nullptr) {
      const MaskedInterpolatorQualifiers mq =
          MaskQualifiersForPixelShader(*ps_metadata, out.param_gen_enable, out.param_gen_pos,
                                       raw.interpolator_flat_mask, raw.interpolator_centroid_mask);
      out.interpolator_flat_mask = mq.flat_mask;
      out.interpolator_centroid_mask = mq.centroid_mask;
    } else {
      const std::uint32_t param_gen_excl =
          (out.param_gen_enable && out.param_gen_pos < ucode::max_interpolators)
              ? (~(1U << static_cast<std::uint32_t>(out.param_gen_pos)) & 0xFFFFU)
              : 0xFFFFU;
      const std::uint32_t flat =
          static_cast<std::uint32_t>(raw.interpolator_flat_mask) & param_gen_excl;
      const std::uint32_t centroid = static_cast<std::uint32_t>(raw.interpolator_centroid_mask) &
                                     param_gen_excl & (~flat & 0xFFFFU);
      out.interpolator_flat_mask = static_cast<std::uint16_t>(flat);
      out.interpolator_centroid_mask = static_cast<std::uint16_t>(centroid);
    }
  }

  if (out.rov_edram_mode || out.depth_only_pass) {
    out.color_target_mask = 0U;
    out.alpha_to_coverage = false;
    out.dual_source_rt0 = false;
    return out;
  }

  out.alpha_to_coverage = raw.alpha_to_coverage;
  out.dual_source_rt0 = raw.dual_source_rt0;
  const std::uint8_t active_mask = (raw.color_target_mask != 0U)
                                       ? static_cast<std::uint8_t>(raw.color_target_mask & 0xFU)
                                       : static_cast<std::uint8_t>(0x1U);
  out.color_target_mask = active_mask;

  const std::uint8_t ps_rt_mask = (ps_metadata != nullptr && ps_metadata->color_target_mask != 0U)
                                      ? ps_metadata->color_target_mask
                                      : static_cast<std::uint8_t>(0x1U);

  for (std::uint32_t i = 0U; i < 4U; ++i) {
    if ((active_mask & (1U << i)) == 0U) {
      out.attachments[i] = ColorAttachmentBlendKey{};
      continue;
    }
    const ColorAttachmentBlendKey& src = raw.attachments[i];
    const ColorRenderTargetFormat canon_fmt = CanonicalizeColorFormat(src.format);
    const ucode::EdramBlendMode eff_mode = EffectiveAttachmentBlendMode(src);
    const bool ps_emits_prog = ((ps_prog_blend_rt_mask & (1U << i)) != 0U) ||
                               (ps_can_synthesize_prog_blend && ((ps_rt_mask & (1U << i)) != 0U) &&
                                (eff_mode != ucode::EdramBlendMode::kNone));
    ColorAttachmentBlendKey dst{};
    dst.format = canon_fmt;
    dst.edram_blend_mode = eff_mode;
    dst.write_mask = static_cast<std::uint8_t>(src.write_mask & 0xFU);
    if (!ps_emits_prog && src.blend_enabled) {
      dst.blend_enabled = true;
      dst.src_rgb = src.src_rgb;
      dst.dst_rgb = src.dst_rgb;
      dst.rgb_op = src.rgb_op;
      dst.src_alpha = src.src_alpha;
      dst.dst_alpha = src.dst_alpha;
      dst.alpha_op = src.alpha_op;
    }
    out.attachments[i] = dst;
  }
  return out;
}

}  // namespace xello::gpu::metal4
