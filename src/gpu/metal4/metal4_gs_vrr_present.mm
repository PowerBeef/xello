// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "metal4_gs_internal.h"

#include "presentation/present_types.h"
#include "xello/base/bit_ops.h"
#include "xello/base/clock.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/memory/memory.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace xello::gpu::metal4 {

namespace {

constexpr std::uint32_t k_reg_dc_lut_pwl_data = 0x1925U;
constexpr std::uint32_t k_identity_swizzle_word = 0x688U;
constexpr std::uint32_t k_swap_rb_swizzle_word = 0x60AU;

[[nodiscard]] constexpr bool IsSrgbDrawablePixelFormat(MTLPixelFormat fmt) noexcept {
  return fmt == MTLPixelFormatBGRA8Unorm_sRGB || fmt == MTLPixelFormatRGBA8Unorm_sRGB;
}

[[nodiscard]] constexpr bool IsFloatLinearPresentPixelFormat(MTLPixelFormat fmt) noexcept {
  return fmt == MTLPixelFormatRGBA16Float || fmt == MTLPixelFormatBGR10_XR ||
         fmt == MTLPixelFormatBGRA10_XR;
}

[[nodiscard]] PresentPixelFormat MapMtlToPresentPixelFormat(MTLPixelFormat fmt) noexcept {
  switch (fmt) {
    case MTLPixelFormatBGRA8Unorm:
      return PresentPixelFormat::kBgra8Unorm;
    case MTLPixelFormatRGBA8Unorm:
      return PresentPixelFormat::kRgba8Unorm;
    case MTLPixelFormatRGBA16Float:
      return PresentPixelFormat::kRgba16Float;
    case MTLPixelFormatBGR10_XR:
      return PresentPixelFormat::kBgr10Xr;
    case MTLPixelFormatBGRA10_XR:
      return PresentPixelFormat::kBgra10Xr;
    case MTLPixelFormatRGB10A2Unorm:
      return PresentPixelFormat::kRgb10A2Unorm;
    default:
      return PresentPixelFormat::kRgba8Unorm;
  }
}

[[nodiscard]] TextureFormat ColorFormatToTextureFormat(ColorFormat fmt) noexcept {
  return static_cast<TextureFormat>(static_cast<std::uint8_t>(fmt) & 0x3FU);
}

[[nodiscard]] TextureFetchConstant BuildSyntheticFrontbufferFetch(
    std::uint32_t phys_addr, std::uint32_t width, std::uint32_t height, TextureFormat fmt,
    Endian endian, bool tiled, std::uint32_t pitch_pixels, bool swap_rb) noexcept {
  TextureFetchConstant tfc{};
  const std::uint32_t w = std::clamp(width, 1U, 8192U);
  const std::uint32_t h = std::clamp(height, 1U, 8192U);
  const std::uint32_t pitch_tiles =
      (pitch_pixels != 0U) ? std::min<std::uint32_t>((pitch_pixels + 31U) / 32U, 0x1FFU) : 0U;
  // word 0: type=2, pitch_tiles [30:22], tiled [31]
  tfc.words[0] = 2U | ((pitch_tiles & 0x1FFU) << 22U) | (tiled ? (1U << 31U) : 0U);
  // word 1: format [5:0], endian [7:6], base_address [31:12]
  tfc.words[1] = (static_cast<std::uint32_t>(fmt) & 0x3FU) |
                 ((static_cast<std::uint32_t>(endian) & 0x3U) << 6U) | (phys_addr & 0xFFFFF000U);
  // word 2: width-1 [12:0], height-1 [25:13]
  tfc.words[2] = ((w - 1U) & 0x1FFFU) | (((h - 1U) & 0x1FFFU) << 13U);
  // word 3: swizzle packed in SQ_TEX_3 bits [12:1]
  tfc.words[3] =
      PackTextureFetchSwizzle(swap_rb ? k_swap_rb_swizzle_word : k_identity_swizzle_word);
  // word 4: mip min/max = 0
  tfc.words[4] = 0U;
  // word 5: dimension = k2D (1) at [10:9]
  tfc.words[5] = static_cast<std::uint32_t>(TextureDimension::k2D) << 9U;
  return tfc;
}

}  // namespace

bool Metal4GraphicsSystem::Impl::EnsureReadbackBufferForSlotLocked(std::uint32_t slot,
                                                                   std::uint32_t width,
                                                                   std::uint32_t height,
                                                                   std::size_t* out_bpr) {
  if (slot >= Metal4Context::max_frames_in_flight || context.impl()->device == nil) {
    return false;
  }
  const std::size_t bpr =
      xello::base::AlignUp(static_cast<std::size_t>(width) * 4U, k_readback_row_alignment);
  const std::size_t needed = bpr * static_cast<std::size_t>(height);
  if (readback_buffers[slot] == nil || readback_buffers[slot].length < needed) {
    @autoreleasepool {
      if (readback_buffers[slot] != nil) {
        context.impl()->RetireAllocation(readback_buffers[slot]);
        readback_buffers[slot] = nil;
      }
      const MTLResourceOptions rb_opts =
          MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
      id<MTLBuffer> buf = [context.impl()->device newBufferWithLength:needed options:rb_opts];
      if (buf == nil) {
        return false;
      }
      buf.label = [NSString stringWithFormat:@"Xello-Readback-%u", slot];
      context.impl()->AddResidentAllocation(buf);
      readback_buffers[slot] = buf;
    }
  }
  readback_slot_bytes_per_row[slot] = bpr;
  readback_bytes_per_row = bpr;
  if (out_bpr != nullptr) {
    *out_bpr = bpr;
  }
  return true;
}

id<MTLTexture> Metal4GraphicsSystem::Impl::EnsurePrivate2DTextureLocked(
    __strong id<MTLTexture>& cache_slot, std::uint32_t width, std::uint32_t height,
    MTLPixelFormat format, MTLTextureUsage usage, NSString* label) {
  if (cache_slot != nil && cache_slot.width == width && cache_slot.height == height &&
      cache_slot.pixelFormat == format && (cache_slot.usage & usage) == usage) {
    return cache_slot;
  }
  if (context.impl()->device == nil) {
    return nil;
  }
  @autoreleasepool {
    if (cache_slot != nil) {
      context.impl()->RetireAllocation(cache_slot);
      cache_slot = nil;
    }
    MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                    width:width
                                                                                   height:height
                                                                                mipmapped:NO];
    desc.storageMode = MTLStorageModePrivate;
    if ((usage & MTLTextureUsageShaderWrite) == 0U) {
      desc.compressionType = MTLTextureCompressionTypeLossless;
    }
    desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    desc.usage = usage;
    id<MTLTexture> tex = [context.impl()->device newTextureWithDescriptor:desc];
    if (tex == nil) {
      return nil;
    }
    tex.label = label;
    context.impl()->AddResidentAllocation(tex);
    cache_slot = tex;
    return tex;
  }
}

id<MTLTexture> Metal4GraphicsSystem::Impl::ResolveMsaaTo1xLocked(id<MTLTexture> src_msaa,
                                                                 id<MTL4CommandBuffer> cmd_buf) {
  if (src_msaa == nil || src_msaa.sampleCount <= 1U) {
    return src_msaa;
  }
  id<MTLTexture> dst_1x = EnsurePrivate2DTextureLocked(
      msaa_resolve_tex, static_cast<std::uint32_t>(src_msaa.width),
      static_cast<std::uint32_t>(src_msaa.height), src_msaa.pixelFormat,
      MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"Xello-Present-MsaaResolve1x");
  if (dst_1x == nil) {
    return nil;
  }
  @autoreleasepool {
    if (msaa_resolve_pass_desc == nil) {
      msaa_resolve_pass_desc = [[MTL4RenderPassDescriptor alloc] init];
    }
    MTL4RenderPassDescriptor* rpd = msaa_resolve_pass_desc;
    rpd.colorAttachments[0].texture = src_msaa;
    rpd.colorAttachments[0].loadAction = MTLLoadActionLoad;
    rpd.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rpd.colorAttachments[0].resolveTexture = dst_1x;
    id<MTL4RenderCommandEncoder> enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
    rpd.colorAttachments[0].texture = nil;
    rpd.colorAttachments[0].resolveTexture = nil;
    if (enc == nil) {
      return nil;
    }
    enc.label = @"Xello-Present-MsaaResolve";
    barrier_tracker.BeginEncoder(EncoderDomain::kRender);
    (void)EmitReadBarriersOnEncoder(enc, &barrier_tracker, ResourceDomain::kRenderTarget,
                                    GpuStage::kFragment, /*aliased_read=*/false);
    barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
    [enc endEncoding];
    barrier_tracker.EndEncoder();
  }
  return dst_1x;
}

bool Metal4GraphicsSystem::Impl::HasGuestNonZeroFrontbufferDataLocked(
    std::uint32_t phys_addr, std::uint32_t width, std::uint32_t height) const noexcept {
  if (memory == nullptr || !memory->IsInitialized() || phys_addr < 0x1000U ||
      phys_addr >= xello::memory::physical_ram_size) {
    return false;
  }
  const std::uint64_t avail = xello::memory::physical_ram_size - phys_addr;
  const std::uint64_t surface_bytes =
      std::min<std::uint64_t>(static_cast<std::uint64_t>(width) * height * 4ULL, avail);
  if (surface_bytes < 4ULL) {
    return false;
  }
  const auto* base = memory->TranslatePhysical(phys_addr);
  // Sample up to 64 evenly-spaced dwords across the surface (O(1), catches single-pixel & corner
  // writes without scanning 4 MiB on CPU).
  constexpr std::uint64_t k_probes = 64ULL;
  const std::uint64_t total_dwords = surface_bytes / 4ULL;
  const std::uint64_t step = std::max<std::uint64_t>(1ULL, total_dwords / k_probes);
  for (std::uint64_t i = 0ULL; i < total_dwords; i += step) {
    std::uint32_t w = 0U;
    std::memcpy(&w, base + (i * 4ULL), sizeof(w));
    if (w != 0U) {
      return true;
    }
  }
  return false;
}

// D3D9-GAP-01: Resolves the guest frontbuffer surface (from SwapSurfaceInfo fetch constant,
// last OnResolve guest surface record, or direct guest RAM surface) via TextureCache into an
// MTLTexture, falling back cleanly to active Tier-A RT0 when no guest surface exists.
ResolvedFrontbufferTexture Metal4GraphicsSystem::Impl::ResolveSwapSourceTextureLocked(
    const SwapSurfaceInfo* swap_surface, id<MTL4CommandBuffer> cmd_buf,
    bool* out_used_frontbuffer) {
  if (out_used_frontbuffer != nullptr) {
    *out_used_frontbuffer = false;
  }
  ResolvedFrontbufferTexture out{};
  const std::uint64_t next_fence = context.LastSubmittedFenceValue() + 1U;
  const bool dc_lut_pwl_written =
      (command_processor != nullptr &&
       command_processor->register_file().Read(k_reg_dc_lut_pwl_data) != 0U);
  const bool explicit_pwl_ramp =
      (swap_surface != nullptr && swap_surface->pwl_gamma_ramp) || dc_lut_pwl_written;

  const auto mark_unlinearized_pwl_if_needed = [&](ResolvedFrontbufferTexture& resolved,
                                                   std::uint32_t phys, std::uint32_t aligned_phys) {
    if (resolved.is_hdr || resolved.is_linear_sdr) {
      return;
    }
    bool surface_was_pwl = explicit_pwl_ramp;
    if (!surface_was_pwl) {
      auto it = last_resolved_surfaces.find(phys);
      if (it == last_resolved_surfaces.end()) {
        it = last_resolved_surfaces.find(aligned_phys);
      }
      if (it != last_resolved_surfaces.end()) {
        surface_was_pwl =
            (it->second.format == ColorFormat::k_8_8_8_8_GAMMA || it->second.src_is_pwl_gamma);
      }
    }
    resolved.is_pwl_gamma = surface_was_pwl;
  };

  if (swap_surface != nullptr && texture_cache.IsInitialized() && context.HasGuestRamBuffer()) {
    if (swap_surface->has_fetch) {
      TextureFetchConstant tfc{};
      tfc.words = swap_surface->fetch_words;
      std::uint32_t phys = 0U;
      const std::uint32_t raw_addr =
          (tfc.base_address() != 0U) ? tfc.base_address() : swap_surface->frontbuffer_ptr;
      if (raw_addr != 0U) {
        if (!CommandProcessor::NormalizePhysicalAddress(raw_addr, &phys)) {
          phys = raw_addr & xello::memory::physical_address_mask;
        }
        const std::uint32_t aligned_phys = phys & 0xFFFFF000U;
        // Ensure type = kTexture (2), 2D dimension, and normalized physical base address.
        tfc.words[0] = (tfc.words[0] & ~0x3U) | 2U;
        tfc.words[1] = (tfc.words[1] & 0x00000FFFU) | aligned_phys;
        if (tfc.width_2d() <= 1U && swap_surface->width > 1U) {
          const std::uint32_t w = std::clamp(swap_surface->width, 1U, 8192U);
          const std::uint32_t h = std::clamp(
              (swap_surface->height != 0U) ? swap_surface->height : rt_height, 1U, 8192U);
          tfc.words[2] = ((w - 1U) & 0x1FFFU) | (((h - 1U) & 0x1FFFU) << 13U);
        }
        tfc.words[5] = (tfc.words[5] & ~(0x3U << 9U)) |
                       (static_cast<std::uint32_t>(TextureDimension::k2D) << 9U);
        if (phys < xello::memory::physical_ram_size) {
          out = ResolveFrontbufferTextureInternal(texture_cache, tfc, cmd_buf, &barrier_tracker,
                                                  next_fence);
          if (out.valid) {
            mark_unlinearized_pwl_if_needed(out, phys, aligned_phys);
            if (out_used_frontbuffer != nullptr) {
              *out_used_frontbuffer = true;
            }
            return out;
          }
        }
      }
    } else if (swap_surface->frontbuffer_ptr != 0U) {
      std::uint32_t phys = 0U;
      if (!CommandProcessor::NormalizePhysicalAddress(swap_surface->frontbuffer_ptr, &phys)) {
        phys = swap_surface->frontbuffer_ptr & xello::memory::physical_address_mask;
      }
      const std::uint32_t aligned_phys = phys & 0xFFFFF000U;
      auto it = last_resolved_surfaces.find(phys);
      if (it == last_resolved_surfaces.end()) {
        it = last_resolved_surfaces.find(aligned_phys);
      }
      if (it != last_resolved_surfaces.end()) {
        const auto& rec = it->second;
        const std::uint32_t w = (swap_surface->width != 0U) ? swap_surface->width : rec.width;
        const std::uint32_t h = (swap_surface->height != 0U) ? swap_surface->height : rec.height;
        const TextureFetchConstant tfc = BuildSyntheticFrontbufferFetch(
            rec.phys_base, w, h, ColorFormatToTextureFormat(rec.format), rec.endian, rec.tiled,
            rec.pitch_pixels, rec.swap_rb);
        out = ResolveFrontbufferTextureInternal(texture_cache, tfc, cmd_buf, &barrier_tracker,
                                                next_fence);
        if (out.valid) {
          mark_unlinearized_pwl_if_needed(out, phys, aligned_phys);
          if (out_used_frontbuffer != nullptr) {
            *out_used_frontbuffer = true;
          }
          return out;
        }
      } else if (phys >= 0x1000U && phys < xello::memory::physical_ram_size) {
        const std::uint32_t w = (swap_surface->width != 0U) ? swap_surface->width : rt_width;
        const std::uint32_t h = (swap_surface->height != 0U) ? swap_surface->height : rt_height;
        // Only adopt an unregistered guest frontbuffer address if it contains real pixel data
        // (or no Tier-A RT0 frame is pending) so bogus pointers never black out active RT0.
        if (!color_dirty_for_readback || HasGuestNonZeroFrontbufferDataLocked(phys, w, h)) {
          const TextureFetchConstant tfc = BuildSyntheticFrontbufferFetch(
              aligned_phys, w, h, TextureFormat::k_8_8_8_8, Endian::k8in32, /*tiled=*/true, w,
              /*swap_rb=*/false);
          out = ResolveFrontbufferTextureInternal(texture_cache, tfc, cmd_buf, &barrier_tracker,
                                                  next_fence);
          if (out.valid) {
            mark_unlinearized_pwl_if_needed(out, phys, aligned_phys);
            if (out_used_frontbuffer != nullptr) {
              *out_used_frontbuffer = true;
            }
            return out;
          }
        }
      }
    } else if (!color_dirty_for_readback && last_resolved_color_phys != 0U) {
      if (const auto it = last_resolved_surfaces.find(last_resolved_color_phys);
          it != last_resolved_surfaces.end()) {
        const auto& rec = it->second;
        const TextureFetchConstant tfc = BuildSyntheticFrontbufferFetch(
            rec.phys_base, rec.width, rec.height, ColorFormatToTextureFormat(rec.format),
            rec.endian, rec.tiled, rec.pitch_pixels, rec.swap_rb);
        out = ResolveFrontbufferTextureInternal(texture_cache, tfc, cmd_buf, &barrier_tracker,
                                                next_fence);
        if (out.valid) {
          mark_unlinearized_pwl_if_needed(out, rec.phys_base, rec.phys_base & 0xFFFFF000U);
          if (out_used_frontbuffer != nullptr) {
            *out_used_frontbuffer = true;
          }
          return out;
        }
      }
    }
  }

  // Fallback: active Tier-A color target (RT0).
  if (color_texture != nil && color_texture.storageMode != MTLStorageModeMemoryless) {
    out.texture = color_texture;
    out.width = static_cast<std::uint32_t>(color_texture.width);
    out.height = static_cast<std::uint32_t>(color_texture.height);
    out.is_hdr = (color_texture.pixelFormat == MTLPixelFormatRGBA16Float);
    if (!out.is_hdr && command_processor != nullptr &&
        command_processor->register_file().rb_color_info(0U).color_format() ==
            ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
      out.is_pwl_gamma = true;
    }
    out.valid = true;
  }
  return out;
}

void Metal4GraphicsSystem::Impl::SyncLayerDrawableSize(std::uint32_t override_base_w,
                                                       std::uint32_t override_base_h) {
  std::uint32_t base_w = 0U;
  std::uint32_t base_h = 0U;
  std::uint32_t eff_scale = 1U;
  {
    std::scoped_lock slock(state_mutex);
    base_w = (override_base_w > 0U) ? override_base_w : base_rt_width;
    base_h = (override_base_h > 0U) ? override_base_h : base_rt_height;
    eff_scale = resolution_scale;
  }
  const std::uint32_t target_w = std::clamp(base_w * eff_scale, k_min_rt_dim, k_max_rt_dim);
  const std::uint32_t target_h = std::clamp(base_h * eff_scale, k_min_rt_dim, k_max_rt_dim);
  display_link.UpdateDrawableSize(target_w, target_h,
                                  /*keep_layer_backing_at_1x=*/(eff_scale <= 1U));
}

id<MTLTexture> Metal4GraphicsSystem::Impl::EnsureClearedDepth32FloatLocked(
    id<MTL4CommandBuffer> cmd_buf, __strong id<MTLTexture>& depth_slot, std::uint32_t width,
    std::uint32_t height, Metal4BarrierTracker& tracker) {
  const bool needs_clear =
      (depth_slot == nil || depth_slot.width != width || depth_slot.height != height ||
       depth_slot.pixelFormat != MTLPixelFormatDepth32Float);
  id<MTLTexture> depth_tex = EnsurePrivate2DTextureLocked(
      depth_slot, width, height, MTLPixelFormatDepth32Float,
      MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, @"Xello-MetalFX-NeutralDepth32F");
  if (depth_tex == nil) {
    return nil;
  }
  if (needs_clear && cmd_buf != nil) {
    @autoreleasepool {
      MTL4RenderPassDescriptor* rpd = [[MTL4RenderPassDescriptor alloc] init];
      rpd.depthAttachment.texture = depth_tex;
      rpd.depthAttachment.loadAction = MTLLoadActionClear;
      rpd.depthAttachment.clearDepth = 0.5;
      rpd.depthAttachment.storeAction = MTLStoreActionStore;
      id<MTL4RenderCommandEncoder> clear_enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
      if (clear_enc != nil) {
        clear_enc.label = @"Xello-MetalFX-ClearNeutralDepth";
        tracker.BeginEncoder(EncoderDomain::kRender);
        tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
        [clear_enc endEncoding];
        tracker.EndEncoder();
      }
    }
  }
  return depth_tex;
}

id<MTLTexture> Metal4GraphicsSystem::Impl::EnsureClearedZeroMotionLocked(
    id<MTL4CommandBuffer> cmd_buf, __strong id<MTLTexture>& motion_slot, std::uint32_t width,
    std::uint32_t height, Metal4BarrierTracker& tracker) {
  const bool needs_clear =
      (motion_slot == nil || motion_slot.width != width || motion_slot.height != height ||
       motion_slot.pixelFormat != MTLPixelFormatRG16Float);
  id<MTLTexture> motion_tex = EnsurePrivate2DTextureLocked(
      motion_slot, width, height, MTLPixelFormatRG16Float,
      MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget, @"Xello-MetalFX-ZeroMotionRG16F");
  if (motion_tex == nil) {
    return nil;
  }
  if (needs_clear && cmd_buf != nil) {
    @autoreleasepool {
      MTL4RenderPassDescriptor* rpd = [[MTL4RenderPassDescriptor alloc] init];
      rpd.colorAttachments[0].texture = motion_tex;
      rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
      rpd.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
      rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
      id<MTL4RenderCommandEncoder> clear_enc = [cmd_buf renderCommandEncoderWithDescriptor:rpd];
      if (clear_enc != nil) {
        clear_enc.label = @"Xello-MetalFX-ClearZeroMotion";
        tracker.BeginEncoder(EncoderDomain::kRender);
        tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
        [clear_enc endEncoding];
        tracker.EndEncoder();
      }
    }
  }
  return motion_tex;
}

void Metal4GraphicsSystem::Impl::EnsureNeuralOpticalFlowInitialized() {
  if (!context.IsInitialized() || neural_optical_flow.IsInitialized()) {
    return;
  }
  NeuralOpticalFlowConfig flow_cfg{};
  (void)neural_optical_flow.Initialize(&context, flow_cfg);
}

id<MTLTexture> Metal4GraphicsSystem::Impl::UpscaleSourceTextureLocked(
    id<MTL4CommandBuffer> cmd_buf, id<MTLTexture> src_1x, PresentSourceMeta& eff_meta,
    std::uint32_t scale_w, std::uint32_t scale_h, bool edr_output, Metal4BarrierTracker& tracker,
    __strong id<MTLTexture>& bake_tex_slot, __strong id<MTLTexture>& upscale_tex_slot,
    UpscalerMode upscaler_mode_override, bool use_neural_temporal,
    __strong id<MTLTexture>* depth_tex_slot, NeuralOpticalFlowEncodeResult* out_flow_result) {
  if (cmd_buf == nil || src_1x == nil || !metalfx_presenter.IsInitialized()) {
    return src_1x;
  }
  const auto src_w = static_cast<std::uint32_t>(src_1x.width);
  const auto src_h = static_cast<std::uint32_t>(src_1x.height);
  if (scale_w < src_w || scale_h < src_h || (scale_w == src_w && scale_h == src_h)) {
    return src_1x;
  }

  const MTLPixelFormat upscale_fmt =
      (eff_meta.is_hdr || edr_output) ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
  const PresentSourceMeta initial_meta = eff_meta;

  // MTL4FXSpatialScaler / MTL4FXTemporalScaler expect an identity-swizzle Private color texture,
  // and perceptual SDR scaling expects perceptual sRGB input rather than raw Xenos PWL or linear
  // SDR RGBA16Float.
  id<MTLTexture> scaler_in = src_1x;
  const MTLTextureSwizzleChannels swz = src_1x.swizzle;
  const bool non_id_swz =
      (swz.red != MTLTextureSwizzleRed || swz.green != MTLTextureSwizzleGreen ||
       swz.blue != MTLTextureSwizzleBlue || swz.alpha != MTLTextureSwizzleAlpha);
  const bool need_pre_bake = non_id_swz || eff_meta.is_pwl_gamma ||
                             (eff_meta.is_linear_sdr && upscale_fmt == MTLPixelFormatRGBA8Unorm) ||
                             (eff_meta.is_hdr && src_1x.pixelFormat != MTLPixelFormatRGBA16Float);
  if (need_pre_bake) {
    const MTLPixelFormat bake_fmt =
        (eff_meta.is_hdr || edr_output) ? MTLPixelFormatRGBA16Float : MTLPixelFormatRGBA8Unorm;
    id<MTLTexture> baked = EnsurePrivate2DTextureLocked(
        bake_tex_slot, src_w, src_h, bake_fmt,
        MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"Xello-Present-SwizzleBake");
    if (baked != nil) {
      shaders::PresentBlitParams bake_params{};
      // S7-GPU-03: Preserve unclamped linear HDR (> 1.0) values during RGBA16Float pre-bake.
      bake_params.output_mode = (bake_fmt == MTLPixelFormatRGBA16Float)
                                    ? shaders::k_present_output_linear_hdr_passthrough
                                    : shaders::k_present_output_sdr_passthrough;
      bake_params.flags = shaders::k_present_flag_force_opaque_alpha;
      if (eff_meta.is_pwl_gamma) {
        bake_params.flags |= shaders::k_present_flag_src_pwl_to_linear;
      } else if (eff_meta.has_pwl_dither_floor) {
        bake_params.flags |= shaders::k_present_flag_clamp_sub_lsb_black;
      }
      if ((eff_meta.is_linear_sdr || eff_meta.is_pwl_gamma) &&
          bake_fmt == MTLPixelFormatRGBA8Unorm) {
        bake_params.flags |= shaders::k_present_flag_dst_srgb_encode;
      }
      bake_params.exposure = 1.0F;
      bake_params.src_width = src_w;
      bake_params.src_height = src_h;
      bake_params.dst_width = src_w;
      bake_params.dst_height = src_h;
      if (metalfx_presenter.EncodePresentBlit(
              (__bridge void*)cmd_buf, (__bridge void*)src_1x, (__bridge void*)baked,
              MapMtlToPresentPixelFormat(bake_fmt), bake_params, &tracker)) {
        scaler_in = baked;
        eff_meta.is_pwl_gamma = false;
        eff_meta.has_pwl_dither_floor = false;
        eff_meta.is_linear_sdr = (!eff_meta.is_hdr && bake_fmt == MTLPixelFormatRGBA16Float &&
                                  (initial_meta.is_linear_sdr || initial_meta.is_pwl_gamma));
      }
    }
  }

  id<MTLTexture> upscaled_tex = EnsurePrivate2DTextureLocked(
      upscale_tex_slot, scale_w, scale_h, upscale_fmt,
      MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget,
      @"Xello-MetalFX-UpscaleOut");
  if (upscaled_tex == nil) {
    return scaler_in;
  }

  // Sprint #12: When gpu.upscaler == "temporal" AND gpu.neural_optical_flow == true on Apple10+,
  // execute NeuralOpticalFlowEstimator inline on the MTL4CommandBuffer and feed dense
  // motionTexture + reactiveMaskTexture + depthTexture directly into MTL4FXTemporalScaler.
  if (upscaler_mode_override == UpscalerMode::kTemporal && use_neural_temporal &&
      depth_tex_slot != nullptr && metalfx_presenter.Capabilities().supports_temporal_mtl4fx) {
    EnsureNeuralOpticalFlowInitialized();
    if (neural_optical_flow.IsActive()) {
      const NeuralOpticalFlowEncodeResult flow_res =
          neural_optical_flow.Encode((__bridge void*)cmd_buf, (__bridge void*)scaler_in,
                                     /*force_reset_history=*/false, &tracker);
      if (out_flow_result != nullptr) {
        *out_flow_result = flow_res;
      }
      if (flow_res.ok && !flow_res.bypassed && flow_res.motion_texture != nullptr &&
          flow_res.reactive_mask_texture != nullptr) {
        metalfx_presenter.RecordOpticalFlowPass(neural_optical_flow.Stats().last_gpu_ms);
        id<MTLTexture> depth_tex =
            EnsureClearedDepth32FloatLocked(cmd_buf, *depth_tex_slot, src_w, src_h, tracker);
        if (depth_tex != nil) {
          const float req_scale_x = static_cast<float>(scale_w) / static_cast<float>(src_w);
          const float req_scale_y = static_cast<float>(scale_h) / static_cast<float>(src_h);
          const float req_scale = std::max(req_scale_x, req_scale_y);
          TemporalScalerDesc tdesc{};
          tdesc.input_width = src_w;
          tdesc.input_height = src_h;
          tdesc.output_width = scale_w;
          tdesc.output_height = scale_h;
          tdesc.color_format = MapMtlToPresentPixelFormat(scaler_in.pixelFormat);
          tdesc.depth_format = PresentPixelFormat::kDepth32Float;
          tdesc.motion_format = PresentPixelFormat::kRg16Float;
          tdesc.output_format = MapMtlToPresentPixelFormat(upscale_fmt);
          tdesc.reactive_mask_format = PresentPixelFormat::kR8Unorm;
          tdesc.auto_exposure_enabled = true;
          tdesc.input_content_properties_enabled = true;
          tdesc.input_content_min_scale = 1.0F;
          tdesc.input_content_max_scale = std::max(req_scale, 3.0F);
          tdesc.reactive_mask_enabled = true;

          TemporalFrameParams tparams{};
          tparams.input_content_width = src_w;
          tparams.input_content_height = src_h;
          tparams.motion_vector_scale_x = 1.0F;
          tparams.motion_vector_scale_y = 1.0F;
          tparams.depth_reversed = true;
          tparams.reset = flow_res.should_reset_history;

          if (metalfx_presenter.EnsureTemporalScaler(tdesc) &&
              metalfx_presenter.EncodeTemporalUpscale(
                  (__bridge void*)cmd_buf, (__bridge void*)scaler_in, (__bridge void*)depth_tex,
                  flow_res.motion_texture, flow_res.reactive_mask_texture,
                  (__bridge void*)upscaled_tex, tparams, &tracker)) {
            eff_meta.is_pwl_gamma = false;
            eff_meta.has_pwl_dither_floor = false;
            eff_meta.is_linear_sdr =
                (!eff_meta.is_hdr && upscale_fmt == MTLPixelFormatRGBA16Float &&
                 eff_meta.is_linear_sdr);
            return upscaled_tex;
          }
        }
      }
    }
  }

  if (metalfx_presenter.Capabilities().supports_spatial_mtl4fx) {
    SpatialScalerDesc sdesc{};
    sdesc.input_width = src_w;
    sdesc.input_height = src_h;
    sdesc.output_width = scale_w;
    sdesc.output_height = scale_h;
    sdesc.color_format = MapMtlToPresentPixelFormat(scaler_in.pixelFormat);
    sdesc.output_format = MapMtlToPresentPixelFormat(upscale_fmt);
    sdesc.color_processing_mode =
        eff_meta.is_hdr ? SpatialColorProcessingMode::kHdr
                        : (eff_meta.is_linear_sdr ? SpatialColorProcessingMode::kLinear
                                                  : SpatialColorProcessingMode::kPerceptual);
    if (metalfx_presenter.EnsureSpatialScaler(sdesc) &&
        metalfx_presenter.EncodeSpatialUpscale((__bridge void*)cmd_buf, (__bridge void*)scaler_in,
                                               (__bridge void*)upscaled_tex, src_w, src_h,
                                               &tracker)) {
      eff_meta.is_pwl_gamma = false;
      eff_meta.has_pwl_dither_floor = false;
      eff_meta.is_linear_sdr =
          (!eff_meta.is_hdr && upscale_fmt == MTLPixelFormatRGBA16Float && eff_meta.is_linear_sdr);
      return upscaled_tex;
    }
  }

  // Fallback linear scale blit if MetalFX spatial scaler is unavailable.
  shaders::PresentBlitParams scale_params{};
  scale_params.output_mode = (upscale_fmt == MTLPixelFormatRGBA16Float)
                                 ? shaders::k_present_output_linear_hdr_passthrough
                                 : shaders::k_present_output_sdr_passthrough;
  scale_params.flags = shaders::k_present_flag_force_opaque_alpha;
  if (eff_meta.is_pwl_gamma) {
    scale_params.flags |= shaders::k_present_flag_src_pwl_to_linear;
  } else if (eff_meta.has_pwl_dither_floor) {
    scale_params.flags |= shaders::k_present_flag_clamp_sub_lsb_black;
  }
  if ((eff_meta.is_linear_sdr || eff_meta.is_pwl_gamma) &&
      upscale_fmt == MTLPixelFormatRGBA8Unorm) {
    scale_params.flags |= shaders::k_present_flag_dst_srgb_encode;
  }
  scale_params.exposure = 1.0F;
  scale_params.src_width = src_w;
  scale_params.src_height = src_h;
  scale_params.dst_width = scale_w;
  scale_params.dst_height = scale_h;
  if (metalfx_presenter.EncodePresentBlit(
          (__bridge void*)cmd_buf, (__bridge void*)scaler_in, (__bridge void*)upscaled_tex,
          MapMtlToPresentPixelFormat(upscale_fmt), scale_params, &tracker)) {
    eff_meta.is_pwl_gamma = false;
    eff_meta.has_pwl_dither_floor = false;
    eff_meta.is_linear_sdr = (!eff_meta.is_hdr && upscale_fmt == MTLPixelFormatRGBA16Float &&
                              (initial_meta.is_linear_sdr || initial_meta.is_pwl_gamma));
    return upscaled_tex;
  }
  return scaler_in;
}

bool Metal4GraphicsSystem::Impl::EncodePresentToDrawableLocked(
    id<MTL4CommandBuffer> cmd_buf, id<MTLTexture> src_1x, PresentSourceMeta src_meta,
    id<CAMetalDrawable> drawable, Metal4BarrierTracker& tracker,
    __strong id<MTLTexture>& bake_tex_slot, __strong id<MTLTexture>& upscale_tex_slot,
    __strong id<MTLTexture>& interp_tex_slot, __strong id<MTLTexture>& depth_tex_slot,
    __strong id<MTLTexture>& zero_motion_slot, bool is_new_guest_frame, float frame_delta_time_s,
    bool is_paused) {
  if (cmd_buf == nil || src_1x == nil || drawable == nil || !metalfx_presenter.IsInitialized()) {
    return false;
  }
  id<MTLTexture> dst_tex = drawable.texture;
  if (dst_tex == nil) {
    return false;
  }
  const auto src_w = static_cast<std::uint32_t>(src_1x.width);
  const auto src_h = static_cast<std::uint32_t>(src_1x.height);
  const auto dst_w = static_cast<std::uint32_t>(dst_tex.width);
  const auto dst_h = static_cast<std::uint32_t>(dst_tex.height);
  id<MTLTexture> present_src = src_1x;
  PresentSourceMeta eff_meta = src_meta;

  UpscalerMode eff_upscaler = UpscalerMode::kNone;
  bool eff_frame_interp = false;
  bool eff_neural_flow = false;
  bool eff_hdr_edr = true;
  std::uint32_t eff_scale = 1U;
  {
    std::scoped_lock slock(state_mutex);
    eff_upscaler = upscaler_mode;
    eff_frame_interp = frame_interpolation_enabled;
    eff_neural_flow = neural_optical_flow_enabled;
    eff_hdr_edr = hdr_edr_enabled;
    eff_scale = resolution_scale;
  }
  const ResolvedDisplayLayerConfig layer_cfg = display_link.LayerConfig();
  const bool edr_output = (layer_cfg.edr_active && eff_hdr_edr);

  // S6-GPU-03, S7-GPU-02 & Sprint #12: Honor gpu.resolution_scale (2x/3x) across kSpatial,
  // kTemporal, and kNone, and upscale 1x -> drawableSize when MetalFX upscaling is enabled.
  // Fast path preserves exact behavior with 0 overhead when neural_optical_flow &
  // frame_interpolation are both false.
  NeuralOpticalFlowEncodeResult cached_flow_res{};
  bool ran_flow_this_frame = false;

  const std::uint32_t scaled_w = std::clamp(src_w * eff_scale, src_w, k_max_rt_dim);
  const std::uint32_t scaled_h = std::clamp(src_h * eff_scale, src_h, k_max_rt_dim);
  const std::uint32_t scale_w =
      (eff_scale > 1U) ? scaled_w : ((eff_upscaler != UpscalerMode::kNone) ? dst_w : src_w);
  const std::uint32_t scale_h =
      (eff_scale > 1U) ? scaled_h : ((eff_upscaler != UpscalerMode::kNone) ? dst_h : src_h);
  if (scale_w >= src_w && scale_h >= src_h && (scale_w > src_w || scale_h > src_h)) {
    const bool use_neural_temporal = (eff_upscaler == UpscalerMode::kTemporal) && eff_neural_flow &&
                                     is_new_guest_frame && !is_paused;
    present_src = UpscaleSourceTextureLocked(cmd_buf, src_1x, eff_meta, scale_w, scale_h,
                                             edr_output, tracker, bake_tex_slot, upscale_tex_slot,
                                             eff_upscaler, use_neural_temporal, &depth_tex_slot,
                                             use_neural_temporal ? &cached_flow_res : nullptr);
    ran_flow_this_frame = use_neural_temporal && cached_flow_res.ok && !cached_flow_res.bypassed;
  }

  // Sprint #12: Opt-in ProMotion VRR mid-frame insertion via MTL4FXFrameInterpolator
  // (requiresPrevColorTexture = NO, Apple10+ neural motionTexture or Apple9 zero/camera fallback,
  // clean direct-presentation fallback on pause/resize/scene-cut).
  if (eff_frame_interp && metalfx_presenter.Capabilities().supports_frame_interpolator_mtl4fx) {
    if (is_paused) {
      interp_history_reset_needed = true;
      interp_frames_since_reset = 0U;
      real_frame_pending_after_interp = false;
      neural_optical_flow.ResetHistory();
    } else if (!is_new_guest_frame) {
      if (real_frame_pending_after_interp) {
        // Second ProMotion VRR tick for this guest frame: present the real frame directly.
        real_frame_pending_after_interp = false;
      } else {
        ++stalled_vrr_ticks_on_same_gen;
        if (stalled_vrr_ticks_on_same_gen >= 2U) {
          interp_history_reset_needed = true;
          interp_frames_since_reset = 0U;
          neural_optical_flow.ResetHistory();
        }
      }
    } else {
      stalled_vrr_ticks_on_same_gen = 0U;
      const auto interp_out_w = static_cast<std::uint32_t>(present_src.width);
      const auto interp_out_h = static_cast<std::uint32_t>(present_src.height);
      const bool dim_changed = (src_w != last_interp_width || src_h != last_interp_height);
      const bool force_flow_reset =
          interp_history_reset_needed || dim_changed || (interp_frames_since_reset == 0U);

      // Reuse dense neural optical flow if already run for temporal scaling; otherwise run now
      // on Apple10+ when gpu.neural_optical_flow == true (zero-cost bypass on Apple9).
      if (!ran_flow_this_frame && eff_neural_flow) {
        EnsureNeuralOpticalFlowInitialized();
        if (neural_optical_flow.IsActive()) {
          cached_flow_res = neural_optical_flow.Encode(
              (__bridge void*)cmd_buf, (__bridge void*)src_1x, force_flow_reset, &tracker);
          if (cached_flow_res.ok && !cached_flow_res.bypassed) {
            ran_flow_this_frame = true;
            metalfx_presenter.RecordOpticalFlowPass(neural_optical_flow.Stats().last_gpu_ms);
          }
        }
      }

      id<MTLTexture> depth_tex =
          EnsureClearedDepth32FloatLocked(cmd_buf, depth_tex_slot, src_w, src_h, tracker);
      void* motion_tex_handle = nullptr;
      if (ran_flow_this_frame && cached_flow_res.motion_texture != nullptr) {
        motion_tex_handle = cached_flow_res.motion_texture;
      } else {
        id<MTLTexture> zero_mv =
            EnsureClearedZeroMotionLocked(cmd_buf, zero_motion_slot, src_w, src_h, tracker);
        motion_tex_handle = (__bridge void*)zero_mv;
      }

      // Ensure color texture format/swizzle is compatible with MTL4FXFrameInterpolator.
      id<MTLTexture> interp_color_in = present_src;
      const MTLPixelFormat interp_fmt = (present_src.pixelFormat == MTLPixelFormatRGBA16Float)
                                            ? MTLPixelFormatRGBA16Float
                                            : MTLPixelFormatRGBA8Unorm;
      const MTLTextureSwizzleChannels pswz = present_src.swizzle;
      const bool p_non_id_swz =
          (pswz.red != MTLTextureSwizzleRed || pswz.green != MTLTextureSwizzleGreen ||
           pswz.blue != MTLTextureSwizzleBlue || pswz.alpha != MTLTextureSwizzleAlpha);
      if (p_non_id_swz || present_src.pixelFormat != interp_fmt) {
        id<MTLTexture> baked =
            EnsurePrivate2DTextureLocked(bake_tex_slot, interp_out_w, interp_out_h, interp_fmt,
                                         MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead,
                                         @"Xello-FrameInterp-ColorBake");
        if (baked != nil) {
          shaders::PresentBlitParams bp{};
          bp.output_mode = (interp_fmt == MTLPixelFormatRGBA16Float)
                               ? shaders::k_present_output_linear_hdr_passthrough
                               : shaders::k_present_output_sdr_passthrough;
          bp.flags = shaders::k_present_flag_force_opaque_alpha;
          bp.exposure = 1.0F;
          bp.src_width = interp_out_w;
          bp.src_height = interp_out_h;
          bp.dst_width = interp_out_w;
          bp.dst_height = interp_out_h;
          if (metalfx_presenter.EncodePresentBlit(
                  (__bridge void*)cmd_buf, (__bridge void*)present_src, (__bridge void*)baked,
                  MapMtlToPresentPixelFormat(interp_fmt), bp, &tracker)) {
            interp_color_in = baked;
          }
        }
      }

      id<MTLTexture> interp_out = EnsurePrivate2DTextureLocked(
          interp_tex_slot, interp_out_w, interp_out_h, interp_fmt,
          MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite | MTLTextureUsageRenderTarget,
          @"Xello-MetalFX-FrameInterpOut");

      if (depth_tex != nil && motion_tex_handle != nullptr && interp_out != nil) {
        FrameInterpolatorDesc idesc{};
        idesc.input_width = src_w;
        idesc.input_height = src_h;
        idesc.output_width = interp_out_w;
        idesc.output_height = interp_out_h;
        idesc.color_format = MapMtlToPresentPixelFormat(interp_color_in.pixelFormat);
        idesc.output_format = MapMtlToPresentPixelFormat(interp_fmt);
        idesc.depth_format = PresentPixelFormat::kDepth32Float;
        idesc.motion_format = PresentPixelFormat::kRg16Float;
        idesc.requires_prev_color_texture = false;

        const bool scene_cut_or_reset =
            force_flow_reset || (ran_flow_this_frame && cached_flow_res.should_reset_history);

        FrameInterpolatorParams iparams{};
        iparams.content_width = src_w;
        iparams.content_height = src_h;
        iparams.motion_vector_scale_x = 1.0F;
        iparams.motion_vector_scale_y = 1.0F;
        iparams.delta_time_s = std::clamp(frame_delta_time_s, 1.0F / 120.0F, 1.0F / 15.0F);
        iparams.aspect_ratio =
            static_cast<float>(interp_out_w) / static_cast<float>(std::max(interp_out_h, 1U));
        iparams.should_reset_history = scene_cut_or_reset;
        iparams.depth_reversed = true;

        if (metalfx_presenter.EnsureFrameInterpolator(idesc) &&
            metalfx_presenter.EncodeFrameInterpolation(
                (__bridge void*)cmd_buf, (__bridge void*)interp_color_in,
                /*prev_color_texture_nullable=*/nullptr, (__bridge void*)depth_tex,
                motion_tex_handle, /*src_ui_texture_nullable=*/nullptr,
                /*src_distortion_texture_nullable=*/nullptr, (__bridge void*)interp_out, iparams,
                &tracker)) {
          last_interp_width = src_w;
          last_interp_height = src_h;
          interp_history_reset_needed = false;
          if (scene_cut_or_reset) {
            // Frame 0 (reset/scene cut/resize/unpause): seeds F0; present real frame directly.
            interp_frames_since_reset = 1U;
            real_frame_pending_after_interp = false;
          } else if (interp_frames_since_reset < 2U) {
            // Frame 1 (2-frame warmup with requiresPrevColorTexture == NO): primes internal
            // history while outputting F1 passthrough; present real frame directly (no
            // duplicate).
            interp_frames_since_reset = 2U;
            real_frame_pending_after_interp = false;
          } else {
            // Frame 2+: true synthesized midpoint ready; present mid-frame now, real frame next.
            present_src = interp_out;
            real_frame_pending_after_interp = true;
          }
        }
      }
    }
  }

  shaders::PresentBlitParams blit_params{};
  blit_params.src_width = static_cast<std::uint32_t>(present_src.width);
  blit_params.src_height = static_cast<std::uint32_t>(present_src.height);
  blit_params.dst_width = dst_w;
  blit_params.dst_height = dst_h;
  blit_params.exposure = 1.0F;
  blit_params.edr_headroom = layer_cfg.effective_max_edr_headroom;
  if (eff_meta.is_pwl_gamma) {
    blit_params.flags |= shaders::k_present_flag_src_pwl_to_linear;
  } else if (eff_meta.has_pwl_dither_floor) {
    blit_params.flags |= shaders::k_present_flag_clamp_sub_lsb_black;
  }
  if (edr_output) {
    blit_params.output_mode = shaders::k_present_output_edr_linear;
    blit_params.flags |= shaders::k_present_flag_edr_soft_clip;
    // S6-GPU-04: Linearize gamma-encoded sRGB SDR frontbuffers and convert Rec.709 primaries
    // into Extended Linear Display P3 when presenting onto an Apple XDR / EDR layer.
    if (!eff_meta.is_hdr && !eff_meta.is_linear_sdr && !eff_meta.is_pwl_gamma) {
      blit_params.flags |= shaders::k_present_flag_src_srgb_to_linear;
    }
    if (layer_cfg.color_space == EdrColorSpace::kExtendedLinearDisplayP3) {
      blit_params.flags |= shaders::k_present_flag_src_rec709_to_p3;
    }
    if (dst_tex.pixelFormat == MTLPixelFormatBGR10_XR ||
        dst_tex.pixelFormat == MTLPixelFormatBGRA10_XR) {
      blit_params.flags |= shaders::k_present_flag_bgr10_xr_range;
    }
  } else if (eff_meta.is_hdr) {
    blit_params.output_mode = shaders::k_present_output_sdr_aces;
    if (!IsSrgbDrawablePixelFormat(dst_tex.pixelFormat) &&
        !IsFloatLinearPresentPixelFormat(dst_tex.pixelFormat)) {
      blit_params.flags |= shaders::k_present_flag_dst_srgb_encode;
    }
  } else {
    blit_params.output_mode = shaders::k_present_output_sdr_passthrough;
    if ((eff_meta.is_linear_sdr || eff_meta.is_pwl_gamma) &&
        !IsSrgbDrawablePixelFormat(dst_tex.pixelFormat) &&
        !IsFloatLinearPresentPixelFormat(dst_tex.pixelFormat)) {
      blit_params.flags |= shaders::k_present_flag_dst_srgb_encode;
    }
  }
  // Xbox 360 display scanout (X8R8G8B8 / A8R8G8B8) is always opaque on TV/display output.
  blit_params.flags |= shaders::k_present_flag_force_opaque_alpha;

  return metalfx_presenter.EncodePresentBlit(
      (__bridge void*)cmd_buf, (__bridge void*)present_src, (__bridge void*)dst_tex,
      MapMtlToPresentPixelFormat(dst_tex.pixelFormat), blit_params, &tracker);
}

void Metal4GraphicsSystem::Impl::SnapshotFrontbufferForVrrLocked(id<MTL4CommandBuffer> cmd_buf,
                                                                 id<MTLTexture> src_1x,
                                                                 PresentSourceMeta src_meta,
                                                                 bool used_frontbuffer) {
  if (cmd_buf == nil || src_1x == nil) {
    return;
  }
  const auto w = static_cast<std::uint32_t>(src_1x.width);
  const auto h = static_cast<std::uint32_t>(src_1x.height);
  // S6-GPU-02 & S7-GPU-04: Select a triple-buffered snapshot slot not currently read by an
  // in-flight VRR command buffer (reading VRR reader fences under short vrr_present_mutex and
  // releasing it before any WaitForFence so main-thread DisplayLink never stalls on us).
  const std::uint64_t completed = context.CompletedFenceValue();
  std::uint32_t idx = present_snapshot_write_idx % k_present_snapshot_count;
  std::uint64_t wait_fence = 0U;
  {
    std::scoped_lock vlock(vrr_present_mutex);
    auto dl_vrr_lock = display_link.LockVrrPresentState();
    bool found_free = false;
    for (std::uint32_t probe = 0U; probe < k_present_snapshot_count; ++probe) {
      const std::uint32_t cand = (idx + probe) % k_present_snapshot_count;
      if (has_present_snapshot && cand == last_snapshot_slot) {
        continue;
      }
      if (snapshot_vrr_read_fence[cand] <= completed) {
        idx = cand;
        found_free = true;
        break;
      }
    }
    if (!found_free) {
      // Pick the non-active snapshot slot with the earliest VRR reader fence to minimize wait time.
      std::uint32_t best_slot = idx;
      std::uint64_t best_fence = 0U;
      bool have_best = false;
      for (std::uint32_t probe = 0U; probe < k_present_snapshot_count; ++probe) {
        const std::uint32_t cand = (idx + probe) % k_present_snapshot_count;
        if (has_present_snapshot && cand == last_snapshot_slot) {
          continue;
        }
        if (!have_best || snapshot_vrr_read_fence[cand] < best_fence) {
          best_slot = cand;
          best_fence = snapshot_vrr_read_fence[cand];
          have_best = true;
        }
      }
      idx = best_slot;
      if (snapshot_vrr_read_fence[idx] > completed) {
        wait_fence = snapshot_vrr_read_fence[idx];
      }
    }
  }
  if (wait_fence > completed) {
    (void)context.WaitForFence(wait_fence, 5000U);
  }

  // S7-GPU-03: Preserve 10-bit RGB10A2Unorm precision alongside RGBA16Float in VRR snapshots.
  const MTLPixelFormat snap_fmt =
      (src_1x.pixelFormat == MTLPixelFormatRGBA16Float)
          ? MTLPixelFormatRGBA16Float
          : ((src_1x.pixelFormat == MTLPixelFormatRGB10A2Unorm) ? MTLPixelFormatRGB10A2Unorm
                                                                : MTLPixelFormatRGBA8Unorm);
  NSString* snap_label =
      (idx == 0U) ? @"Xello-PresentSnapshot-0"
                  : (idx == 1U ? @"Xello-PresentSnapshot-1" : @"Xello-PresentSnapshot-2");
  id<MTLTexture> snap_tex = EnsurePrivate2DTextureLocked(
      present_snapshot_tex[idx], w, h, snap_fmt,
      MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, snap_label);
  if (snap_tex == nil) {
    return;
  }

  const MTLTextureSwizzleChannels swz = src_1x.swizzle;
  const bool non_id_swz =
      (swz.red != MTLTextureSwizzleRed || swz.green != MTLTextureSwizzleGreen ||
       swz.blue != MTLTextureSwizzleBlue || swz.alpha != MTLTextureSwizzleAlpha);
  bool copied = false;
  if (!non_id_swz && src_1x.pixelFormat == snap_fmt) {
    id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
    if (comp_enc != nil) {
      comp_enc.label = @"Xello-PresentSnapshot-Copy";
      barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
      const ResourceDomain src_domain =
          used_frontbuffer ? ResourceDomain::kTextureCache : ResourceDomain::kRenderTarget;
      (void)EmitReadBarriersOnEncoder(comp_enc, &barrier_tracker, src_domain, GpuStage::kBlit);
      [comp_enc copyFromTexture:src_1x
                    sourceSlice:0
                    sourceLevel:0
                   sourceOrigin:MTLOriginMake(0, 0, 0)
                     sourceSize:MTLSizeMake(w, h, 1)
                      toTexture:snap_tex
               destinationSlice:0
               destinationLevel:0
              destinationOrigin:MTLOriginMake(0, 0, 0)];
      barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
      [comp_enc endEncoding];
      barrier_tracker.EndEncoder();
      copied = true;
    }
  } else if (metalfx_presenter.IsInitialized()) {
    shaders::PresentBlitParams snap_params{};
    // S7-GPU-03: Preserve unclamped linear HDR (> 1.0) values across RGBA16Float VRR snapshots.
    snap_params.output_mode = (snap_fmt == MTLPixelFormatRGBA16Float)
                                  ? shaders::k_present_output_linear_hdr_passthrough
                                  : shaders::k_present_output_sdr_passthrough;
    snap_params.flags = shaders::k_present_flag_force_opaque_alpha;
    snap_params.exposure = 1.0F;
    snap_params.src_width = w;
    snap_params.src_height = h;
    snap_params.dst_width = w;
    snap_params.dst_height = h;
    copied = metalfx_presenter.EncodePresentBlit(
        (__bridge void*)cmd_buf, (__bridge void*)src_1x, (__bridge void*)snap_tex,
        MapMtlToPresentPixelFormat(snap_fmt), snap_params, &barrier_tracker);
  }

  if (copied) {
    present_snapshot_meta[idx] = src_meta;
    pending_snapshot_slot = idx;
    present_snapshot_write_idx = (idx + 1U) % k_present_snapshot_count;
  }
}

void Metal4GraphicsSystem::Impl::HandleDisplayLinkUpdate(const DisplayLinkUpdate& update) {
  if (update.drawable_handle == nullptr || !initialized.load(std::memory_order_acquire) ||
      !presentation_layer_attached.load(std::memory_order_acquire)) {
    return;
  }
  // S7-GPU-04 & [P1-GPU-09]: NEVER acquire render_mutex or call WaitForFence on
  // NSRunLoop.mainRunLoop! Acquire short-hold vrr_present_mutex -> display_link.LockVrrPresentState
  // (strict lock order matching FlushAndPresentLocked), pick a free triple-buffered VRR slot, and
  // skip cleanly if all 3 VRR command buffers are still in flight on the GPU.
  std::scoped_lock vlock(vrr_present_mutex);
  auto dl_vrr_lock = display_link.LockVrrPresentState();
  if (!context.IsInitialized() || !presentation_layer_attached.load(std::memory_order_acquire)) {
    return;
  }
  const bool using_snapshot = has_present_snapshot && (last_snapshot_tex != nil);
  const std::uint32_t snap_slot = last_snapshot_slot;
  id<MTLTexture> src_tex = using_snapshot ? last_snapshot_tex : vrr_fallback_tex;
  PresentSourceMeta meta = using_snapshot ? last_snapshot_meta : vrr_fallback_meta;
  if (src_tex == nil || src_tex.sampleCount > 1U) {
    return;
  }
  const std::uint64_t completed = context.CompletedFenceValue();
  std::uint32_t vrr_slot = k_vrr_present_slots;
  for (std::uint32_t probe = 0U; probe < k_vrr_present_slots; ++probe) {
    const std::uint32_t cand = (vrr_present_next_slot + probe) % k_vrr_present_slots;
    if (vrr_present_allocators[cand] != nil && vrr_present_cmd_bufs[cand] != nil &&
        vrr_present_fences[cand] <= completed) {
      vrr_slot = cand;
      break;
    }
  }
  if (vrr_slot >= k_vrr_present_slots) {
    vrr_ticks_skipped_busy.fetch_add(1U, std::memory_order_relaxed);
    return;
  }
  vrr_present_next_slot = (vrr_slot + 1U) % k_vrr_present_slots;

  id<MTL4CommandAllocator> alloc = vrr_present_allocators[vrr_slot];
  id<MTL4CommandBuffer> vrr_cb = vrr_present_cmd_bufs[vrr_slot];
  [alloc reset];
  [vrr_cb beginCommandBufferWithAllocator:alloc];
  Metal4BarrierTracker vrr_tracker;
  vrr_tracker.BeginCommandBuffer();
  // S6-GPU-02: Seed cross-command-buffer producer state so the first MetalFX/PresentBlit pass
  // emits an explicit device cache-invalidation barrier before sampling the snapshot texture.
  vrr_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment | GpuStage::kBlit);
  auto drawable = (__bridge id<CAMetalDrawable>)update.drawable_handle;
  const bool is_new_guest_frame =
      !using_snapshot || (snapshot_generation != last_presented_snapshot_gen);
  float guest_dt_s = 1.0F / 30.0F;
  if (is_new_guest_frame && update.target_timestamp_s > 0.0) {
    if (last_vrr_guest_timestamp_s > 0.0 &&
        update.target_timestamp_s > last_vrr_guest_timestamp_s) {
      guest_dt_s = static_cast<float>(update.target_timestamp_s - last_vrr_guest_timestamp_s);
    }
    last_vrr_guest_timestamp_s = update.target_timestamp_s;
  }
  const bool encoded = EncodePresentToDrawableLocked(
      vrr_cb, src_tex, meta, drawable, vrr_tracker, vrr_swizzle_bake_tex[vrr_slot],
      vrr_metalfx_upscale_tex[vrr_slot], vrr_frame_interp_tex[vrr_slot], vrr_neutral_depth_tex,
      vrr_zero_motion_tex, is_new_guest_frame, guest_dt_s, display_link.IsPaused());
  if (encoded && using_snapshot) {
    last_presented_snapshot_gen = snapshot_generation;
  }
  vrr_tracker.EndCommandBuffer();
  [vrr_cb endCommandBuffer];
  if (encoded) {
    if (using_snapshot && snap_slot < k_present_snapshot_count) {
      const std::uint64_t ready_fence = snapshot_ready_fence[snap_slot];
      if (ready_fence > completed && context.impl() != nullptr) {
        context.impl()->WaitForFenceOnQueue(ready_fence);
      }
    }
    const PresentResult pres = display_link.PresentFrame(
        (__bridge void*)vrr_cb, update.drawable_handle, update.target_presentation_timestamp_s);
    if (pres.ok) {
      const std::uint64_t submitted =
          (pres.submitted_fence > 0U) ? pres.submitted_fence : context.LastSubmittedFenceValue();
      vrr_present_fences[vrr_slot] = submitted;
      if (using_snapshot && snap_slot < k_present_snapshot_count) {
        snapshot_vrr_read_fence[snap_slot] =
            std::max(snapshot_vrr_read_fence[snap_slot], submitted);
      }
    }
  }
}

std::uint64_t Metal4GraphicsSystem::Impl::FlushAndPresentLocked(const SwapSurfaceInfo* swap_surface,
                                                                bool perform_readback,
                                                                bool wait_for_gpu) {
  EndRenderEncoderLocked();

  const bool wants_swap_present = (swap_surface != nullptr);
  const bool has_explicit_fb =
      wants_swap_present && (swap_surface->has_fetch || swap_surface->frontbuffer_ptr != 0U);
  const bool has_layer = wants_swap_present && display_link.HasAttachedLayer();
  const bool may_need_work =
      context.IsFrameActive() || !pending_deferred_mem_writes.empty() || has_explicit_fb ||
      has_layer ||
      (perform_readback && config.enable_readback_capture &&
       (color_dirty_for_readback || (wants_swap_present && last_resolved_color_phys != 0U)));

  if (!may_need_work) {
    // BUG-10: When wait_for_gpu is requested (e.g. OnFlushPendingWork / OnMemoryWrite before
    // PM4_WAIT_REG_MEM / COND_EXEC), ALWAYS await the last already-submitted GPU fence even if
    // no new frame is currently open so async GPU resolves/memexports are CPU-coherent!
    const std::uint64_t last_fence = context.LastSubmittedFenceValue();
    if (wait_for_gpu && last_fence > 0U) {
      (void)context.WaitForFence(last_fence, 5000U);
      HarvestCompletedZpdSlotLocked();
    }
    return last_fence;
  }

  if (!context.IsFrameActive()) {
    if (!context.BeginFrame()) {
      return 0U;
    }
    rgb_vfetch_overflow_offset = 0U;
    barrier_tracker.BeginCommandBuffer();
  }

  const std::uint32_t slot = context.CurrentFrameSlot();
  id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();

  bool used_frontbuffer = false;
  ResolvedFrontbufferTexture src{};
  if (wants_swap_present ||
      (perform_readback && config.enable_readback_capture && color_dirty_for_readback)) {
    src = ResolveSwapSourceTextureLocked(swap_surface, cmd_buf, &used_frontbuffer);
  }

  id<MTLTexture> src_1x = src.valid ? ResolveMsaaTo1xLocked(src.texture, cmd_buf) : nil;
  const PresentSourceMeta src_meta{
      .is_hdr = src.is_hdr,
      .is_linear_sdr = src.is_linear_sdr,
      .is_pwl_gamma = src.is_pwl_gamma,
      .has_pwl_dither_floor = src.has_pwl_dither_floor,
  };
  if (src_1x != nil) {
    last_presented_tex = src_1x;
    last_presented_meta = src_meta;
    {
      std::scoped_lock vlock(vrr_present_mutex);
      auto dl_vrr_lock = display_link.LockVrrPresentState();
      vrr_fallback_tex = src_1x;
      vrr_fallback_meta = src_meta;
    }
    if (has_layer) {
      SnapshotFrontbufferForVrrLocked(cmd_buf, src_1x, src_meta, used_frontbuffer);
    }
  }
  const std::uint32_t src_w = (src_1x != nil) ? static_cast<std::uint32_t>(src_1x.width) : rt_width;
  const std::uint32_t src_h =
      (src_1x != nil) ? static_cast<std::uint32_t>(src_1x.height) : rt_height;

  // 1. Optional live CAMetalLayer presentation (direct when no CAMetalDisplayLink owns
  //    drawable vending; when CAMetalDisplayLink is active, HandleDisplayLinkUpdate presents
  //    triple-buffered `last_snapshot_tex` on each VRR tick with targetPresentationTimestamp).
  id<CAMetalDrawable> drawable = nil;
  double target_present_ts = 0.0;
  if (has_layer && src_1x != nil && metalfx_presenter.IsInitialized()) {
    drawable = AcquireNextDrawableInternal(display_link, &target_present_ts);
    if (drawable != nil) {
      // [P1-GPU-09] Guard all shared VRR / frame-interpolation state touched concurrently by
      // FlushAndPresentLocked and CAMetalDisplayLink ticks (lock order:
      // render_mutex -> vrr_present_mutex -> display_link.LockVrrPresentState()).
      std::scoped_lock vlock(vrr_present_mutex);
      auto dl_vrr_lock = display_link.LockVrrPresentState();
      if (!EncodePresentToDrawableLocked(
              cmd_buf, src_1x, src_meta, drawable, barrier_tracker, swizzle_bake_tex,
              metalfx_upscale_tex, frame_interp_tex, neutral_depth_tex, zero_motion_tex,
              /*is_new_guest_frame=*/true, 1.0F / 30.0F, display_link.IsPaused())) {
        drawable = nil;
      }
    }
  }

  // 2. Universal RGBA8 readback capture (supports RGBA8Unorm, BGRA8Unorm, RGB10A2Unorm,
  //    RGBA16Float, 7e3 HDR with ACES+sRGB tone-map, Xenos PWL gamma, 2x/3x resolution_scale
  //    via MetalFX, and MSAA cleanly with ZERO black-frame fallback!).
  const bool need_readback = perform_readback && config.enable_readback_capture && src_1x != nil &&
                             (used_frontbuffer || color_dirty_for_readback);
  bool encoded_readback = false;
  std::uint32_t rb_w = src_w;
  std::uint32_t rb_h = src_h;
  if (need_readback) {
    std::uint32_t eff_scale = 1U;
    {
      std::scoped_lock slock(state_mutex);
      eff_scale = resolution_scale;
    }
    if (eff_scale > 1U) {
      rb_w = std::clamp(src_w * eff_scale, src_w, k_max_rt_dim);
      rb_h = std::clamp(src_h * eff_scale, src_h, k_max_rt_dim);
    }

    id<MTLTexture> rb_src = src_1x;
    PresentSourceMeta rb_meta = src_meta;
    // S7-GPU-02: Apply gpu.resolution_scale (2x/3x) via MetalFX / bilinear upscale on Step 2
    // PNG readbacks so headless playtest captures match live presentation scale.
    if (eff_scale > 1U && metalfx_presenter.IsInitialized() && (rb_w > src_w || rb_h > src_h)) {
      rb_src = UpscaleSourceTextureLocked(cmd_buf, src_1x, rb_meta, rb_w, rb_h,
                                          /*edr_output=*/false, barrier_tracker, readback_bake_tex,
                                          readback_upscale_tex);
    }

    const MTLTextureSwizzleChannels rb_swz = rb_src.swizzle;
    const bool rb_non_identity_swizzle =
        (rb_swz.red != MTLTextureSwizzleRed || rb_swz.green != MTLTextureSwizzleGreen ||
         rb_swz.blue != MTLTextureSwizzleBlue || rb_swz.alpha != MTLTextureSwizzleAlpha);
    const bool rb_dim_mismatch = (static_cast<std::uint32_t>(rb_src.width) != rb_w) ||
                                 (static_cast<std::uint32_t>(rb_src.height) != rb_h);
    // copyFromTexture:toBuffer: is a raw bit copy and ignores MTLTextureSwizzleChannels,
    // Xenos PWL/sRGB transfer functions, and HDR tone-mapping! Route non-RGBA8,
    // non-identity-swizzled, PWL-encoded, linear SDR, HDR, or size-mismatched surfaces through
    // the sampling present blit into an RGBA8Unorm texture before readback.
    if ((rb_src.pixelFormat != MTLPixelFormatRGBA8Unorm || rb_non_identity_swizzle ||
         rb_meta.is_pwl_gamma || rb_meta.is_hdr || rb_meta.is_linear_sdr || rb_dim_mismatch) &&
        metalfx_presenter.IsInitialized()) {
      id<MTLTexture> conv_tex = EnsurePrivate2DTextureLocked(
          readback_convert_tex, rb_w, rb_h, MTLPixelFormatRGBA8Unorm,
          MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"Xello-Readback-Rgba8Convert");
      if (conv_tex != nil) {
        shaders::PresentBlitParams rb_params{};
        rb_params.flags = shaders::k_present_flag_force_opaque_alpha;
        if (rb_meta.is_hdr) {
          // S7-GPU-03: Tone-map linear HDR (7e3 / FP16) readbacks with ACES Filmic + sRGB
          // encoding (matching SDR presentation instead of clipping linear > 1.0).
          rb_params.output_mode = shaders::k_present_output_sdr_aces;
          rb_params.flags |= shaders::k_present_flag_dst_srgb_encode;
        } else {
          rb_params.output_mode = shaders::k_present_output_sdr_passthrough;
          if (rb_meta.is_pwl_gamma) {
            rb_params.flags |=
                shaders::k_present_flag_src_pwl_to_linear | shaders::k_present_flag_dst_srgb_encode;
          } else if (rb_meta.is_linear_sdr) {
            rb_params.flags |= shaders::k_present_flag_dst_srgb_encode;
            if (rb_meta.has_pwl_dither_floor) {
              rb_params.flags |= shaders::k_present_flag_clamp_sub_lsb_black;
            }
          }
        }
        rb_params.exposure = 1.0F;
        rb_params.src_width = static_cast<std::uint32_t>(rb_src.width);
        rb_params.src_height = static_cast<std::uint32_t>(rb_src.height);
        rb_params.dst_width = rb_w;
        rb_params.dst_height = rb_h;
        if (metalfx_presenter.EncodePresentBlit(
                (__bridge void*)cmd_buf, (__bridge void*)rb_src, (__bridge void*)conv_tex,
                PresentPixelFormat::kRgba8Unorm, rb_params, &barrier_tracker)) {
          rb_src = conv_tex;
        }
      }
    }

    const auto final_rb_w = static_cast<std::uint32_t>(rb_src.width);
    const auto final_rb_h = static_cast<std::uint32_t>(rb_src.height);
    std::size_t slot_bpr = 0U;
    if (rb_src != nil && rb_src.pixelFormat == MTLPixelFormatRGBA8Unorm &&
        EnsureReadbackBufferForSlotLocked(slot, final_rb_w, final_rb_h, &slot_bpr) &&
        readback_buffers[slot] != nil) {
      id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
      if (comp_enc != nil) {
        comp_enc.label = @"Xello-Readback-Copy";
        barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
        const ResourceDomain src_domain = (used_frontbuffer && rb_src == src_1x)
                                              ? ResourceDomain::kTextureCache
                                              : ResourceDomain::kRenderTarget;
        (void)EmitReadBarriersOnEncoder(comp_enc, &barrier_tracker, src_domain, GpuStage::kBlit);

        [comp_enc copyFromTexture:rb_src
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(final_rb_w, final_rb_h, 1)
                            toBuffer:readback_buffers[slot]
                   destinationOffset:0
              destinationBytesPerRow:slot_bpr
            destinationBytesPerImage:0];
        barrier_tracker.RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
        const BarrierRecord war_barrier = barrier_tracker.PlanProducerBarrier(
            src_domain, GpuStage::kBlit, GpuStage::kFragment, BarrierVisibility::kNone);
        EmitBarrierOnEncoder(comp_enc, war_barrier);
        [comp_enc endEncoding];
        barrier_tracker.EndEncoder();
        rb_w = final_rb_w;
        rb_h = final_rb_h;
        encoded_readback = true;
      }
    }
  }

  // 2.5. Coalesce and encode GPU-timeline deferred memory writes right before commit so fence
  //      dwords land in zero-copy guestRAMBuffer strictly after all prior GPU work in this batch.
  std::vector<DeferredMemWriteEntry> cpu_fallback_writes;
  std::vector<std::uint32_t> cpu_fallback_words;
  bool had_deferred_mem_writes = false;
  if (!pending_deferred_mem_writes.empty()) {
    if (EncodeDeferredMemoryWritesLocked(cmd_buf)) {
      had_deferred_mem_writes = true;
    } else {
      cpu_fallback_writes = std::move(pending_deferred_mem_writes);
      cpu_fallback_words = std::move(pending_deferred_mem_words);
      pending_deferred_mem_writes.clear();
      pending_deferred_mem_words.clear();
    }
  }

  // 3. Commit command buffer (either via Metal4DisplayLink::PresentFrame or headless commit).
  barrier_tracker.EndCommandBuffer();
  std::uint64_t fence = 0U;
  if (drawable != nil) {
    [cmd_buf endCommandBuffer];
    const PresentResult pres = display_link.PresentFrame(
        (__bridge void*)cmd_buf, (__bridge void*)drawable, target_present_ts);
    if (pres.ok) {
      fence =
          (pres.submitted_fence > 0U) ? pres.submitted_fence : context.LastSubmittedFenceValue();
    } else {
      // Fallback commit if drawable presentation failed cleanly.
      fence = context.EndAndCommitFrame();
    }
  } else {
    fence = context.EndAndCommitFrame();
  }

  if (pending_snapshot_slot < k_present_snapshot_count) {
    if (fence > 0U && present_snapshot_tex[pending_snapshot_slot] != nil) {
      std::scoped_lock vlock(vrr_present_mutex);
      auto dl_vrr_lock = display_link.LockVrrPresentState();
      snapshot_ready_fence[pending_snapshot_slot] = fence;
      last_snapshot_slot = pending_snapshot_slot;
      last_snapshot_tex = present_snapshot_tex[pending_snapshot_slot];
      last_snapshot_meta = present_snapshot_meta[pending_snapshot_slot];
      has_present_snapshot = true;
      ++snapshot_generation;
    }
    pending_snapshot_slot = k_present_snapshot_count;
  }

  frame_has_draws = false;
  viz_slots_used_this_frame = 0U;
  if ((frame_has_gpu_memory_writes || frame_has_memexport || had_deferred_mem_writes) &&
      fence > 0U) {
    last_gpu_memory_write_fence = fence;
    frame_has_gpu_memory_writes = false;
  }
  if (had_deferred_mem_writes && fence > 0U) {
    last_deferred_mem_write_fence = fence;
  }
  if (frame_has_memexport && fence > 0U) {
    memexport_shared_events.fetch_add(1U, std::memory_order_relaxed);
    frame_has_memexport = false;
  }
  if (used_frontbuffer && fence > 0U) {
    frontbuffer_swaps_presented.fetch_add(1U, std::memory_order_relaxed);
  }

  if (encoded_readback && fence > 0U) {
    last_readback_slot = slot;
    last_readback_fence = fence;
    last_readback_width = rb_w;
    last_readback_height = rb_h;
    has_completed_readback = true;
    color_dirty_for_readback = false;
  }

  if (!cpu_fallback_writes.empty()) {
    if (fence > 0U) {
      (void)context.WaitForFence(fence, 5000U);
      HarvestCompletedZpdSlotLocked();
    }
    if (memory != nullptr && memory->IsInitialized()) {
      for (const DeferredMemWriteEntry& entry : cpu_fallback_writes) {
        const std::size_t byte_len =
            static_cast<std::size_t>(entry.word_count) * sizeof(std::uint32_t);
        if (static_cast<std::uint64_t>(entry.phys_addr) + byte_len <=
            xello::memory::physical_ram_size) {
          std::uint8_t* dst = memory->TranslatePhysical(entry.phys_addr);
          const std::uint32_t* src = cpu_fallback_words.data() + entry.word_offset;
          if ((entry.phys_addr & 3U) == 0U) {
            auto* aligned_dst = reinterpret_cast<std::uint32_t*>(dst);
            for (std::uint32_t wi = 0U; wi < entry.word_count; ++wi) {
              std::atomic_ref<std::uint32_t>(aligned_dst[wi])
                  .store(src[wi], std::memory_order_release);
            }
          } else {
            std::memcpy(dst, src, byte_len);
          }
          NotifyGpuMemoryWriteLocked(entry.phys_addr, static_cast<std::uint32_t>(byte_len));
        }
      }
    }
  } else if (wait_for_gpu && fence > 0U) {
    (void)context.WaitForFence(fence, 5000U);
    HarvestCompletedZpdSlotLocked();
  }
  return fence;
}

std::uint64_t Metal4GraphicsSystem::Impl::FlushFrameLocked(bool perform_readback,
                                                           bool wait_for_gpu) {
  return FlushAndPresentLocked(/*swap_surface=*/nullptr, perform_readback, wait_for_gpu);
}

SwapEventInfo Metal4GraphicsSystem::Swap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                                         std::uint32_t height) {
  return SwapSurface(SwapSurfaceInfo{
      .frontbuffer_ptr = frontbuffer_ptr,
      .width = width,
      .height = height,
      .has_fetch = false,
  });
}

SwapEventInfo Metal4GraphicsSystem::SwapSurface(const SwapSurfaceInfo& surface) {
  const std::uint64_t commits_before_drain = impl_->swaps_committed.load(std::memory_order_acquire);

  // Drain any pending ring-buffer commands submitted prior to VdSwap (only when guest RAM is
  // bound).
  if (impl_->command_processor != nullptr && impl_->memory != nullptr) {
    if (impl_->command_processor->IsWorkerRunning()) {
      (void)impl_->command_processor->WaitUntilIdle(5000U);
    } else {
      (void)impl_->command_processor->ProcessRingBufferOnce();
    }
  }

  // If PM4_XE_SWAP inside the ring buffer already executed OnSwapSurface during drain and this
  // call carries no explicit frontbuffer override, return the recorded SwapEventInfo without
  // overwriting readback or double-counting the swap.
  const std::uint64_t commits_after_drain = impl_->swaps_committed.load(std::memory_order_acquire);
  if (commits_after_drain > commits_before_drain && !surface.has_fetch &&
      surface.frontbuffer_ptr == 0U) {
    return LastSwapInfo();
  }

  std::uint32_t eff_w = surface.width;
  std::uint32_t eff_h = surface.height;
  bool did_present = false;
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    const bool explicit_fb = (surface.has_fetch || surface.frontbuffer_ptr != 0U);
    const bool needs_flush = explicit_fb || impl_->context.IsFrameActive() ||
                             !impl_->pending_deferred_mem_writes.empty() ||
                             impl_->color_dirty_for_readback || !impl_->swapped_since_last_draw ||
                             impl_->display_link.HasAttachedLayer();
    if (needs_flush) {
      (void)impl_->FlushAndPresentLocked(&surface, /*perform_readback=*/true,
                                         /*wait_for_gpu=*/false);
      // Xbox 360 VdSwap never clears eDRAM; only reset frame-start clear flags for synthetic
      // no-frontbuffer Swap(0, w, h) harnesses that never execute guest resolves.
      if (!explicit_fb && !impl_->has_seen_guest_resolve) {
        impl_->frame_cleared_color = false;
        impl_->frame_cleared_depth = false;
      }
      impl_->swapped_since_last_draw = true;
      impl_->swaps_committed.fetch_add(1U, std::memory_order_relaxed);
      did_present = true;
    }
    if (eff_w == 0U) {
      eff_w = (impl_->has_completed_readback && impl_->last_readback_width > 0U)
                  ? impl_->last_readback_width
                  : impl_->rt_width;
    }
    if (eff_h == 0U) {
      eff_h = (impl_->has_completed_readback && impl_->last_readback_height > 0U)
                  ? impl_->last_readback_height
                  : impl_->rt_height;
    }
  }

  if (!did_present && impl_->swap_count.load(std::memory_order_acquire) > 0U &&
      !surface.has_fetch && surface.frontbuffer_ptr == 0U) {
    // Legacy pattern: caller invoked OnSwap(0, w, h) immediately followed by Swap(0, w, h).
    return LastSwapInfo();
  }

  const std::uint64_t next_count = impl_->swap_count.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  const SwapEventInfo info{
      .frontbuffer_ptr = surface.frontbuffer_ptr,
      .frontbuffer_width = eff_w,
      .frontbuffer_height = eff_h,
      .swap_count = next_count,
      .timestamp_ns = xello::base::QueryHostUptimeNs(),
  };

  SwapSurfaceInfo recorded_surface = surface;
  recorded_surface.width = eff_w;
  recorded_surface.height = eff_h;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->last_swap_info = info;
    impl_->last_swap_surface_info = recorded_surface;
  }

  FramePresentCallback present_cb;
  {
    std::scoped_lock lock(impl_->callback_mutex);
    present_cb = impl_->present_callback;
  }
  if (present_cb) {
    present_cb(eff_w, eff_h, next_count);
  }
  return info;
}

void Metal4GraphicsSystem::OnSwap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                                  std::uint32_t height) {
  OnSwapSurface(SwapSurfaceInfo{
      .frontbuffer_ptr = frontbuffer_ptr,
      .width = width,
      .height = height,
      .has_fetch = false,
  });
}

void Metal4GraphicsSystem::OnSwapSurface(const SwapSurfaceInfo& surface) {
  std::uint32_t eff_w = surface.width;
  std::uint32_t eff_h = surface.height;
  @autoreleasepool {
    std::scoped_lock lock(impl_->render_mutex);
    (void)impl_->FlushAndPresentLocked(&surface, /*perform_readback=*/true,
                                       /*wait_for_gpu=*/false);
    // Xbox 360 VdSwap never clears eDRAM; only reset frame-start clear flags for synthetic
    // no-frontbuffer Swap(0, w, h) harnesses that never execute guest resolves.
    if (!surface.has_fetch && surface.frontbuffer_ptr == 0U && !impl_->has_seen_guest_resolve) {
      impl_->frame_cleared_color = false;
      impl_->frame_cleared_depth = false;
    }
    impl_->swapped_since_last_draw = true;
    impl_->swaps_committed.fetch_add(1U, std::memory_order_relaxed);
    if (eff_w == 0U) {
      eff_w = (impl_->has_completed_readback && impl_->last_readback_width > 0U)
                  ? impl_->last_readback_width
                  : impl_->rt_width;
    }
    if (eff_h == 0U) {
      eff_h = (impl_->has_completed_readback && impl_->last_readback_height > 0U)
                  ? impl_->last_readback_height
                  : impl_->rt_height;
    }
  }

  const std::uint64_t next_count = impl_->swap_count.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  const SwapEventInfo info{
      .frontbuffer_ptr = surface.frontbuffer_ptr,
      .frontbuffer_width = eff_w,
      .frontbuffer_height = eff_h,
      .swap_count = next_count,
      .timestamp_ns = xello::base::QueryHostUptimeNs(),
  };

  SwapSurfaceInfo recorded_surface = surface;
  recorded_surface.width = eff_w;
  recorded_surface.height = eff_h;
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->last_swap_info = info;
    impl_->last_swap_surface_info = recorded_surface;
  }

  FramePresentCallback present_cb;
  {
    std::scoped_lock lock(impl_->callback_mutex);
    present_cb = impl_->present_callback;
  }
  if (present_cb) {
    present_cb(eff_w, eff_h, next_count);
  }
}

bool Metal4GraphicsSystem::AttachPresentationLayer(void* ca_metal_layer) {
  DisplayLinkConfig link_cfg{};
  DisplayLayerConfig layer_cfg{};
  {
    std::scoped_lock lock(impl_->state_mutex);
    link_cfg = impl_->config.display_link_config;
    link_cfg.frame_rate_range = FrameRateRangeConfig::ForFrameInterpolation(
        impl_->target_fps, impl_->frame_interpolation_enabled);
    layer_cfg = impl_->active_layer_config;
    layer_cfg.request_hdr_edr = impl_->hdr_edr_enabled;
    layer_cfg.display_max_edr_headroom = QuerySystemMaxEdrHeadroom();
    impl_->active_layer_config = layer_cfg;
  }
  Metal4Context* ctx = impl_->context.IsInitialized() ? &impl_->context : nullptr;
  impl_->SyncLayerDrawableSize();
  const bool ok = impl_->display_link.AttachToMetalLayer(ca_metal_layer, ctx, link_cfg, layer_cfg);
  if (ok && ca_metal_layer != nullptr) {
    impl_->SyncLayerDrawableSize();
    impl_->presentation_layer_attached.store(true, std::memory_order_release);
    Impl* raw_impl = impl_.get();
    impl_->display_link.SetCallback(
        [raw_impl](const DisplayLinkUpdate& upd) { raw_impl->HandleDisplayLinkUpdate(upd); });
  } else {
    impl_->presentation_layer_attached.store(false, std::memory_order_release);
    impl_->display_link.SetCallback(nullptr);
  }
  return ok;
}

void Metal4GraphicsSystem::DetachPresentationLayer() {
  impl_->presentation_layer_attached.store(false, std::memory_order_release);
  impl_->display_link.SetCallback(nullptr);
  StopDisplayLinkRunLoopInternal(impl_->display_link);
  std::array<std::uint64_t, Impl::k_vrr_present_slots> pending_fences{};
  {
    std::scoped_lock vlock(impl_->vrr_present_mutex);
    auto dl_vrr_lock = impl_->display_link.LockVrrPresentState();
    pending_fences = impl_->vrr_present_fences;
  }
  if (impl_->context.IsInitialized()) {
    for (const std::uint64_t fence : pending_fences) {
      if (fence > 0U) {
        (void)impl_->context.WaitForFence(fence, 5000U);
      }
    }
  }
  std::scoped_lock lock(impl_->render_mutex);
  {
    std::scoped_lock vlock(impl_->vrr_present_mutex);
    auto dl_vrr_lock = impl_->display_link.LockVrrPresentState();
    impl_->vrr_present_fences.fill(0U);
    impl_->snapshot_vrr_read_fence.fill(0U);
    impl_->has_present_snapshot = false;
    impl_->last_snapshot_tex = nil;
    impl_->last_snapshot_meta = Impl::PresentSourceMeta{};
    impl_->vrr_fallback_tex = nil;
    impl_->vrr_fallback_meta = Impl::PresentSourceMeta{};
    impl_->interp_history_reset_needed = true;
    impl_->interp_frames_since_reset = 0U;
    impl_->real_frame_pending_after_interp = false;
    impl_->stalled_vrr_ticks_on_same_gen = 0U;
    impl_->neural_optical_flow.ResetHistory();
  }
  impl_->display_link.Detach();
}

bool Metal4GraphicsSystem::HasAttachedPresentationLayer() const noexcept {
  return impl_->display_link.HasAttachedLayer();
}

void Metal4GraphicsSystem::SetUpscalerMode(UpscalerMode mode) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->upscaler_mode = mode;
  }
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.upscaler_mode = mode;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
}

UpscalerMode Metal4GraphicsSystem::GetUpscalerMode() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->upscaler_mode;
}

void Metal4GraphicsSystem::SetFrameInterpolationEnabled(bool enabled) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->frame_interpolation_enabled = enabled;
  }
  {
    std::scoped_lock vlock(impl_->vrr_present_mutex);
    auto dl_vrr_lock = impl_->display_link.LockVrrPresentState();
    impl_->interp_history_reset_needed = true;
    impl_->interp_frames_since_reset = 0U;
    impl_->real_frame_pending_after_interp = false;
    impl_->neural_optical_flow.ResetHistory();
  }
  impl_->display_link.SetFrameInterpolationPacing(enabled);
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.enable_frame_interpolation = enabled;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
}

bool Metal4GraphicsSystem::IsFrameInterpolationEnabled() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->frame_interpolation_enabled;
}

void Metal4GraphicsSystem::SetNeuralOpticalFlowEnabled(bool enabled) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->neural_optical_flow_enabled = enabled;
  }
  {
    std::scoped_lock vlock(impl_->vrr_present_mutex);
    auto dl_vrr_lock = impl_->display_link.LockVrrPresentState();
    if (enabled) {
      impl_->EnsureNeuralOpticalFlowInitialized();
    }
    impl_->neural_optical_flow.ResetHistory();
    impl_->interp_history_reset_needed = true;
    impl_->interp_frames_since_reset = 0U;
    impl_->real_frame_pending_after_interp = false;
  }
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.enable_neural_optical_flow = enabled;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
}

bool Metal4GraphicsSystem::IsNeuralOpticalFlowEnabled() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->neural_optical_flow_enabled;
}

bool Metal4GraphicsSystem::IsNeuralOpticalFlowActive() const noexcept {
  bool enabled = false;
  {
    std::scoped_lock lock(impl_->state_mutex);
    enabled = impl_->neural_optical_flow_enabled;
  }
  return enabled && impl_->neural_optical_flow.IsActive();
}

void Metal4GraphicsSystem::SetHdrEdrEnabled(bool enabled) {
  DisplayLayerConfig layer_cfg{};
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->hdr_edr_enabled = enabled;
    impl_->active_layer_config.request_hdr_edr = enabled;
    impl_->active_layer_config.display_max_edr_headroom = QuerySystemMaxEdrHeadroom();
    layer_cfg = impl_->active_layer_config;
  }
  MetalFxPresenterConfig fx_cfg = impl_->metalfx_presenter.Config();
  fx_cfg.enable_hdr_edr = enabled;
  impl_->metalfx_presenter.SetConfig(fx_cfg);
  if (impl_->display_link.HasAttachedLayer()) {
    (void)impl_->display_link.ReconfigureLayer(layer_cfg);
  }
}

bool Metal4GraphicsSystem::IsHdrEdrEnabled() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->hdr_edr_enabled;
}

void Metal4GraphicsSystem::SetTargetFps(std::uint32_t target_fps) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->target_fps = target_fps;
  }
  impl_->display_link.SetTargetFps(target_fps);
}

std::uint32_t Metal4GraphicsSystem::GetTargetFps() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->target_fps;
}

}  // namespace xello::gpu::metal4
