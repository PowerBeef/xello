// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/metal4/edram_manager.h"

#include "edram/edram_resolve_types.h"
#include "metal4_internal.h"
#include "xmetal/base/bit_ops.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/profiling.h"
#include "xmetal/gpu/metal4/edram_rov.h"
#include "xmetal/gpu/metal4/metal4_context.h"
#include "xmetal/memory/memory.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <string>
#include <unordered_map>

namespace xmetal::gpu::metal4 {

namespace {

constexpr std::uint32_t k_min_edram_dim = 1U;
constexpr std::uint32_t k_max_edram_dim = 4096U;
constexpr std::uint32_t k_depth_staging_pitch_align = 64U;

struct SurfaceCacheKey {
  std::uint32_t edram_base = 0U;
  std::uint32_t width = 0U;
  std::uint32_t height = 0U;
  std::uint8_t sample_count = 1U;
  std::uint16_t pixel_format = 0U;
  bool is_depth = false;
  bool memoryless = false;

  [[nodiscard]] constexpr bool operator==(const SurfaceCacheKey&) const noexcept = default;
};

struct SurfaceCacheKeyHash {
  [[nodiscard]] std::size_t operator()(const SurfaceCacheKey& k) const noexcept {
    std::size_t h = std::hash<std::uint32_t>{}(k.edram_base);
    h ^= (static_cast<std::size_t>(k.width) << 16U) | static_cast<std::size_t>(k.height);
    const std::uint32_t meta = static_cast<std::uint32_t>(k.pixel_format) |
                               (static_cast<std::uint32_t>(k.sample_count) << 16U) |
                               (k.is_depth ? (1U << 24U) : 0U) | (k.memoryless ? (1U << 25U) : 0U);
    h ^= std::hash<std::uint32_t>{}(meta) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    return h;
  }
};

struct TilePsoKey {
  std::uint8_t rt_index = 0U;
  std::uint8_t sample_count = 1U;
  std::array<std::uint16_t, 4U> color_formats{};

  [[nodiscard]] constexpr bool operator==(const TilePsoKey&) const noexcept = default;
};

struct TilePsoKeyHash {
  [[nodiscard]] std::size_t operator()(const TilePsoKey& k) const noexcept {
    std::uint64_t packed = static_cast<std::uint64_t>(k.rt_index) |
                           (static_cast<std::uint64_t>(k.sample_count) << 8U) |
                           (static_cast<std::uint64_t>(k.color_formats[0]) << 16U) |
                           (static_cast<std::uint64_t>(k.color_formats[1]) << 32U) |
                           (static_cast<std::uint64_t>(k.color_formats[2]) << 48U);
    packed ^= std::hash<std::uint16_t>{}(k.color_formats[3]) + 0x9E3779B97F4A7C15ULL;
    return std::hash<std::uint64_t>{}(packed);
  }
};

struct CachedEdramSurface {
  id<MTLTexture> texture = nil;
  id<MTLTexture> stencil_view = nil;  // X32_Stencil8 view for MSAA depth compute reads
  std::uint64_t allocated_bytes = 0U;
  std::uint64_t last_used_seq = 0U;
  bool memoryless = false;
  bool is_depth = false;
};

[[nodiscard]] NSString* TileResolveEntryNameForRt(std::uint32_t rt_index) noexcept {
  switch (rt_index) {
    case 0U:
      return @"edram_tile_resolve_color";
    case 1U:
      return @"edram_tile_resolve_color_rt1";
    case 2U:
      return @"edram_tile_resolve_color_rt2";
    case 3U:
      return @"edram_tile_resolve_color_rt3";
    default:
      return @"edram_tile_resolve_color";
  }
}

[[nodiscard]] std::uint32_t ColorFormatBytesPerPixel(ColorFormat fmt) noexcept {
  switch (fmt) {
    case ColorFormat::k_8:
    case ColorFormat::k_8_A:
    case ColorFormat::k_8_B:
      return 1U;
    case ColorFormat::k_1_5_5_5:
    case ColorFormat::k_5_6_5:
    case ColorFormat::k_6_5_5:
    case ColorFormat::k_8_8:
    case ColorFormat::k_4_4_4_4:
    case ColorFormat::k_16:
    case ColorFormat::k_16_EXPAND:
    case ColorFormat::k_16_FLOAT:
      return 2U;
    case ColorFormat::k_16_16_16_16:
    case ColorFormat::k_16_16_16_16_EXPAND:
    case ColorFormat::k_16_16_16_16_FLOAT:
    case ColorFormat::k_32_32_FLOAT:
      return 8U;
    case ColorFormat::k_32_32_32_32_FLOAT:
      return 16U;
    default:
      return 4U;
  }
}

[[nodiscard]] std::array<float, 4U> UnpackRgba8Clear(std::uint32_t rb_clear_color) noexcept {
  return {
      static_cast<float>((rb_clear_color >> 0U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 8U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 16U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 24U) & 0xFFU) / 255.0F,
  };
}

}  // namespace

struct EdramManager::Impl {
  bool initialized = false;
  EdramManagerConfig config{};
  Metal4Context* context = nullptr;
  xmetal::memory::Memory* memory = nullptr;

  EdramTileTracker tile_tracker;
  EdramActivePassInfo active_pass{};
  EdramPassDesc active_pass_desc{};
  EdramManagerStats stats{};

  id<MTL4Compiler> compiler = nil;
  id<MTLLibrary> resolve_library = nil;
  id<MTLComputePipelineState> depth_resolve_1x_pso = nil;
  id<MTLComputePipelineState> depth_resolve_msaa_pso = nil;
  id<MTLComputePipelineState> depth_resolve_buf_pso = nil;
  id<MTLComputePipelineState> depth_upload_pso = nil;

  std::unordered_map<TilePsoKey, id<MTLRenderPipelineState>, TilePsoKeyHash> tile_psos;
  std::unordered_map<SurfaceCacheKey, CachedEdramSurface, SurfaceCacheKeyHash> surface_cache;
  std::uint64_t use_seq = 0U;

  // Pre-allocated MTL4RenderPassDescriptor updated in place (zero steady-state Obj-C allocs).
  MTL4RenderPassDescriptor* render_pass_desc = nil;
  std::array<id<MTLTexture>, 4U> active_color_textures{};
  std::array<id<MTLTexture>, 4U> active_resolve_textures{};
  std::array<MTLPixelFormat, 4U> active_color_pixel_formats = {
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
      MTLPixelFormatInvalid,
  };
  id<MTLTexture> active_depth_texture = nil;
  id<MTLTexture> active_depth_stencil_view = nil;

  // Reusable staging buffers for unified compute depth resolve/upload (zero per-transfer alloc).
  id<MTLBuffer> depth_staging_buf = nil;
  id<MTLBuffer> stencil_staging_buf = nil;
  std::size_t depth_staging_pixels = 0U;

  void RecomputeResidentBytesLocked() noexcept {
    std::uint64_t memless_bytes = 0U;
    std::uint64_t priv_bytes = 0U;
    for (const auto& [key, surf] : surface_cache) {
      (void)key;
      if (surf.memoryless) {
        memless_bytes += surf.allocated_bytes;
      } else {
        priv_bytes += surf.allocated_bytes;
      }
    }
    stats.memoryless_resident_bytes = memless_bytes;
    stats.private_resident_bytes = priv_bytes;
  }

  void EvictSurfacesIfNeeded() {
    const std::uint32_t cap = std::max<std::uint32_t>(config.max_cached_surfaces, 8U);
    while (surface_cache.size() >= cap) {
      auto oldest = surface_cache.end();
      for (auto it = surface_cache.begin(); it != surface_cache.end(); ++it) {
        bool in_use = (it->second.texture == active_depth_texture);
        for (std::uint32_t i = 0U; i < 4U && !in_use; ++i) {
          if (it->second.texture == active_color_textures[i] ||
              it->second.texture == active_resolve_textures[i]) {
            in_use = true;
          }
        }
        if (in_use) {
          continue;
        }
        if (oldest == surface_cache.end() ||
            it->second.last_used_seq < oldest->second.last_used_seq) {
          oldest = it;
        }
      }
      if (oldest == surface_cache.end()) {
        break;
      }
      if (!oldest->second.memoryless && oldest->second.texture != nil) {
        context->impl()->RemoveResidentAllocation(oldest->second.texture);
      }
      if (oldest->second.stencil_view != nil) {
        context->impl()->RemoveResidentAllocation(oldest->second.stencil_view);
      }
      surface_cache.erase(oldest);
    }
  }

  CachedEdramSurface* GetOrCreateSurface(std::uint32_t edram_base, std::uint32_t width,
                                         std::uint32_t height, std::uint8_t sample_count,
                                         MTLPixelFormat pixel_format, bool is_depth,
                                         bool memoryless, std::uint32_t attachment_slot = 0U) {
    const std::uint32_t w = std::clamp(width, k_min_edram_dim, k_max_edram_dim);
    const std::uint32_t h = std::clamp(height, k_min_edram_dim, k_max_edram_dim);
    const std::uint8_t sc = (sample_count == 4U || sample_count == 2U) ? sample_count : 1U;
    const SurfaceCacheKey key{
        .edram_base = memoryless ? attachment_slot : (edram_base & (edram_tile_count - 1U)),
        .width = w,
        .height = h,
        .sample_count = sc,
        .pixel_format = static_cast<std::uint16_t>(pixel_format),
        .is_depth = is_depth,
        .memoryless = memoryless,
    };

    if (const auto it = surface_cache.find(key); it != surface_cache.end()) {
      it->second.last_used_seq = ++use_seq;
      return &it->second;
    }

    EvictSurfacesIfNeeded();

    @autoreleasepool {
      id<MTLDevice> device = context->impl()->device;
      MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
      desc.textureType = (sc > 1U) ? MTLTextureType2DMultisample : MTLTextureType2D;
      desc.pixelFormat = pixel_format;
      desc.width = w;
      desc.height = h;
      desc.depth = 1U;
      desc.mipmapLevelCount = 1U;
      desc.arrayLength = 1U;
      desc.sampleCount = sc;
      desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;

      if (memoryless) {
        desc.storageMode = MTLStorageModeMemoryless;
        desc.usage = MTLTextureUsageRenderTarget;
      } else {
        desc.storageMode = MTLStorageModePrivate;
        desc.compressionType = MTLTextureCompressionTypeLossless;
        desc.allowGPUOptimizedContents = YES;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        if (is_depth) {
          desc.usage |= MTLTextureUsagePixelFormatView;
        }
      }

      id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
      if (tex == nil) {
        XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                         "EdramManager: failed to allocate {} {}x{} {}x surface (fmt={})",
                         memoryless ? "memoryless" : "private", w, h, sc,
                         static_cast<std::uint32_t>(pixel_format));
        return nullptr;
      }

      tex.label = [NSString
          stringWithFormat:@"XMetal-eDRAM-%s-%s-%ux%u-%ux-b%u", is_depth ? "Depth" : "Color",
                           memoryless ? "Memoryless" : "PrivateLossless", w, h, sc, edram_base];

      const std::uint64_t alloc_bytes = static_cast<std::uint64_t>([tex allocatedSize]);
      id<MTLTexture> stencil_view = nil;
      if (!memoryless) {
        context->impl()->AddResidentAllocation(tex);
        if (is_depth && pixel_format == MTLPixelFormatDepth32Float_Stencil8) {
          stencil_view = [tex newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
          if (stencil_view != nil) {
            stencil_view.label = @"XMetal-eDRAM-X32Stencil8View";
            context->impl()->AddResidentAllocation(stencil_view);
          }
        }
      }

      if (memoryless) {
        if (is_depth) {
          ++stats.memoryless_depth_allocations;
        } else {
          ++stats.memoryless_color_allocations;
        }
      } else {
        if (is_depth) {
          ++stats.private_depth_allocations;
        } else {
          ++stats.private_color_allocations;
        }
      }

      CachedEdramSurface entry{
          .texture = tex,
          .stencil_view = stencil_view,
          .allocated_bytes = alloc_bytes,
          .last_used_seq = ++use_seq,
          .memoryless = memoryless,
          .is_depth = is_depth,
      };
      const auto [ins_it, inserted] = surface_cache.emplace(key, std::move(entry));
      (void)inserted;
      RecomputeResidentBytesLocked();
      return &ins_it->second;
    }
  }

  id<MTLRenderPipelineState> GetOrCreateTileResolvePso(std::uint32_t rt_index) {
    if (rt_index >= 4U || resolve_library == nil || compiler == nil) {
      return nil;
    }
    const TilePsoKey key{
        .rt_index = static_cast<std::uint8_t>(rt_index),
        .sample_count = active_pass.sample_count,
        .color_formats =
            {
                static_cast<std::uint16_t>(active_color_pixel_formats[0]),
                static_cast<std::uint16_t>(active_color_pixel_formats[1]),
                static_cast<std::uint16_t>(active_color_pixel_formats[2]),
                static_cast<std::uint16_t>(active_color_pixel_formats[3]),
            },
    };
    if (const auto it = tile_psos.find(key); it != tile_psos.end()) {
      return it->second;
    }

    @autoreleasepool {
      MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
      fn_desc.library = resolve_library;
      fn_desc.name = TileResolveEntryNameForRt(rt_index);

      MTL4TileRenderPipelineDescriptor* tile_desc = [[MTL4TileRenderPipelineDescriptor alloc] init];
      tile_desc.tileFunctionDescriptor = fn_desc;
      tile_desc.rasterSampleCount = std::max<NSUInteger>(1U, active_pass.sample_count);
      tile_desc.threadgroupSizeMatchesTileSize = YES;
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        if (active_color_pixel_formats[i] != MTLPixelFormatInvalid) {
          tile_desc.colorAttachments[i].pixelFormat = active_color_pixel_formats[i];
        }
      }
      tile_desc.label = [NSString
          stringWithFormat:@"XMetal-EdramTileResolve-RT%u-%ux", rt_index, active_pass.sample_count];

      NSError* err = nil;
      id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:tile_desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
      if (pso == nil) {
        XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                         "EdramManager: tile resolve PSO build failed (RT{} {}x): {}", rt_index,
                         active_pass.sample_count,
                         (err != nil && err.localizedDescription != nil)
                             ? [err.localizedDescription UTF8String]
                             : "unknown");
        return nil;
      }

      tile_psos.emplace(key, pso);
      ++stats.tile_pso_compilations;
      return pso;
    }
  }

  id<MTLComputePipelineState> BuildComputePso(NSString* fn_name, NSString* label) {
    if (resolve_library == nil || compiler == nil) {
      return nil;
    }
    MTL4LibraryFunctionDescriptor* fn_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
    fn_desc.library = resolve_library;
    fn_desc.name = fn_name;

    MTL4ComputePipelineDescriptor* desc = [[MTL4ComputePipelineDescriptor alloc] init];
    desc.computeFunctionDescriptor = fn_desc;
    desc.label = label;

    NSError* err = nil;
    id<MTLComputePipelineState> pso = [compiler newComputePipelineStateWithDescriptor:desc
                                                                  compilerTaskOptions:nil
                                                                                error:&err];
    if (pso == nil) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu, "EdramManager: compute PSO '{}' failed: {}",
                       [fn_name UTF8String],
                       (err != nil&& err.localizedDescription != nil)
                           ? [err.localizedDescription UTF8String]
                           : "unknown");
      return nil;
    }
    ++stats.compute_pso_compilations;
    return pso;
  }

  bool EnsureDepthStagingBuffers(std::size_t pixel_count) {
    if (pixel_count <= depth_staging_pixels && depth_staging_buf != nil &&
        stencil_staging_buf != nil) {
      return true;
    }
    @autoreleasepool {
      id<MTLDevice> device = context->impl()->device;
      if (depth_staging_buf != nil) {
        context->impl()->RemoveResidentAllocation(depth_staging_buf);
        depth_staging_buf = nil;
      }
      if (stencil_staging_buf != nil) {
        context->impl()->RemoveResidentAllocation(stencil_staging_buf);
        stencil_staging_buf = nil;
      }

      const std::size_t alloc_pixels = std::max<std::size_t>(pixel_count, 65536U);
      const MTLResourceOptions opts =
          MTLResourceStorageModePrivate | MTLResourceHazardTrackingModeUntracked;
      depth_staging_buf = [device newBufferWithLength:alloc_pixels * sizeof(float) options:opts];
      stencil_staging_buf = [device newBufferWithLength:alloc_pixels options:opts];
      if (depth_staging_buf == nil || stencil_staging_buf == nil) {
        depth_staging_buf = nil;
        stencil_staging_buf = nil;
        depth_staging_pixels = 0U;
        return false;
      }
      depth_staging_buf.label = @"XMetal-eDRAM-DepthStaging";
      stencil_staging_buf.label = @"XMetal-eDRAM-StencilStaging";
      context->impl()->AddResidentAllocation(depth_staging_buf);
      context->impl()->AddResidentAllocation(stencil_staging_buf);
      depth_staging_pixels = alloc_pixels;
      return true;
    }
  }
};

EdramManager::EdramManager() : impl_(std::make_unique<Impl>()) {}

EdramManager::~EdramManager() { Shutdown(); }

bool EdramManager::Initialize(Metal4Context* context, xmetal::memory::Memory* memory,
                              const EdramManagerConfig& config) {
  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kGpu, "metal4_edram_manager_init");

  RegisterEdramModeCVar();

  if (impl_->initialized) {
    Shutdown();
  }

  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil) {
    XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                     "EdramManager: valid initialized Metal4Context required");
    return false;
  }

  @autoreleasepool {
    impl_->context = context;
    impl_->memory = memory;
    impl_->config = config;
    impl_->tile_tracker.Reset();
    impl_->stats = EdramManagerStats{};

    id<MTLDevice> device = context->impl()->device;
    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"XMetal-EdramShaderCompiler";
    NSError* comp_err = nil;
    impl_->compiler = [device newCompilerWithDescriptor:comp_desc error:&comp_err];
    if (impl_->compiler == nil) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "EdramManager: newCompilerWithDescriptor failed: {}",
                       (comp_err != nil && comp_err.localizedDescription != nil)
                           ? [comp_err.localizedDescription UTF8String]
                           : "unknown");
      Shutdown();
      return false;
    }

    NSArray<NSString*>* required_fns = @[
      @"edram_tile_resolve_color",
      @"edram_tile_resolve_color_rt1",
      @"edram_tile_resolve_color_rt2",
      @"edram_tile_resolve_color_rt3",
      @"edram_resolve_depth_compute",
      @"edram_resolve_depth_msaa_compute",
      @"edram_resolve_depth_buffer_compute",
      @"edram_upload_depth_compute",
    ];
    std::string load_err;
    impl_->resolve_library = LoadBuiltinMetalLibrary(
        device, impl_->compiler, "edram/edram_tile_resolve.metal", required_fns, &load_err);
    if (impl_->resolve_library == nil) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "EdramManager: failed to load edram_tile_resolve.metal: {}", load_err);
      Shutdown();
      return false;
    }

    impl_->depth_resolve_1x_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_compute", @"XMetal-DepthResolve1x");
    impl_->depth_resolve_msaa_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_msaa_compute", @"XMetal-DepthResolveMSAA");
    impl_->depth_resolve_buf_pso =
        impl_->BuildComputePso(@"edram_resolve_depth_buffer_compute", @"XMetal-DepthResolveBuf");
    impl_->depth_upload_pso =
        impl_->BuildComputePso(@"edram_upload_depth_compute", @"XMetal-DepthUpload");
    if (impl_->depth_resolve_1x_pso == nil || impl_->depth_resolve_msaa_pso == nil ||
        impl_->depth_resolve_buf_pso == nil || impl_->depth_upload_pso == nil) {
      Shutdown();
      return false;
    }

    impl_->render_pass_desc = [[MTL4RenderPassDescriptor alloc] init];
    impl_->render_pass_desc.supportColorAttachmentMapping = YES;
    impl_->initialized = true;
    return true;
  }
}

void EdramManager::Shutdown() {
  if (!impl_) {
    return;
  }
  @autoreleasepool {
    if (impl_->context != nullptr && impl_->context->IsInitialized()) {
      impl_->context->WaitForIdle(5000U);
      for (auto& [key, surf] : impl_->surface_cache) {
        (void)key;
        if (!surf.memoryless && surf.texture != nil) {
          impl_->context->impl()->RemoveResidentAllocation(surf.texture);
        }
        if (surf.stencil_view != nil) {
          impl_->context->impl()->RemoveResidentAllocation(surf.stencil_view);
        }
      }
      if (impl_->depth_staging_buf != nil) {
        impl_->context->impl()->RemoveResidentAllocation(impl_->depth_staging_buf);
      }
      if (impl_->stencil_staging_buf != nil) {
        impl_->context->impl()->RemoveResidentAllocation(impl_->stencil_staging_buf);
      }
    }
    impl_->surface_cache.clear();
    impl_->tile_psos.clear();
    impl_->active_color_textures.fill(nil);
    impl_->active_resolve_textures.fill(nil);
    impl_->active_color_pixel_formats.fill(MTLPixelFormatInvalid);
    impl_->active_depth_texture = nil;
    impl_->active_depth_stencil_view = nil;
    impl_->depth_staging_buf = nil;
    impl_->stencil_staging_buf = nil;
    impl_->depth_staging_pixels = 0U;
    impl_->render_pass_desc = nil;
    impl_->depth_resolve_1x_pso = nil;
    impl_->depth_resolve_msaa_pso = nil;
    impl_->depth_resolve_buf_pso = nil;
    impl_->depth_upload_pso = nil;
    impl_->resolve_library = nil;
    impl_->compiler = nil;
    impl_->context = nullptr;
    impl_->memory = nullptr;
    impl_->initialized = false;
  }
}

bool EdramManager::IsInitialized() const noexcept { return impl_->initialized; }

bool EdramManager::PrepareRenderPass(const EdramRenderPassRequest& request,
                                     EdramActivePassInfo* out_info) {
  if (!impl_->initialized || impl_->context == nullptr || impl_->render_pass_desc == nil) {
    return false;
  }

  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kGpu, "edram_prepare_render_pass");

  EdramPassDesc eval_desc = request.pass_desc;
  if (impl_->config.force_tier_b_telemetry) {
    eval_desc.force_tier_b = true;
  }

  // Ensure at least RT0 is marked active if no color or depth surface was explicitly active.
  bool any_color = false;
  for (const auto& ct : eval_desc.color_targets) {
    if (ct.active) {
      any_color = true;
      break;
    }
  }
  if (!any_color && !eval_desc.depth_target.active) {
    eval_desc.color_targets[0].active = true;
    eval_desc.color_targets[0].edram_base = 0U;
    eval_desc.color_targets[0].pitch_pixels = request.width;
    eval_desc.color_targets[0].height_pixels = request.height;
    eval_desc.color_targets[0].msaa_samples = request.msaa_samples;
    eval_desc.color_targets[0].cleared_before_load = request.clear_color[0];
  }

  EdramEscalationReason reason = EdramEscalationReason::kNone;
  const EdramTier evaluated_tier = impl_->tile_tracker.BeginRenderPass(eval_desc, &reason);
  if (evaluated_tier == EdramTier::kTierB_BitExactROV) {
    ++impl_->stats.tier_b_escalation_candidates;
    impl_->stats.seen_escalation_reasons_mask |= static_cast<std::uint32_t>(reason);
    XMETAL_LOG_DEBUG(xmetal::base::LogCategory::kGpu,
                     "EdramManager: Tier-B ROV escalation candidate logged (reason_mask=0x{:03X}); "
                     "executing on Tier-A Native TBDR in Phase 5",
                     static_cast<std::uint32_t>(reason));
  }

  const std::uint32_t width = std::clamp(request.width, k_min_edram_dim, k_max_edram_dim);
  const std::uint32_t height = std::clamp(request.height, k_min_edram_dim, k_max_edram_dim);
  const std::uint8_t sample_count = MsaaSampleCount(request.msaa_samples);
  const bool use_memoryless_color =
      request.transient_color && impl_->config.prefer_memoryless_transient;
  const bool use_memoryless_depth =
      request.transient_depth && impl_->config.prefer_memoryless_transient;

  impl_->active_color_textures.fill(nil);
  impl_->active_resolve_textures.fill(nil);
  impl_->active_color_pixel_formats.fill(MTLPixelFormatInvalid);
  impl_->active_depth_texture = nil;
  impl_->active_depth_stencil_view = nil;

  MTL4RenderPassDescriptor* rp = impl_->render_pass_desc;
  rp.renderTargetWidth = width;
  rp.renderTargetHeight = height;
  rp.tileWidth = 16U;
  rp.tileHeight = 16U;
  rp.supportColorAttachmentMapping = YES;

  std::uint8_t color_mask = 0U;
  std::uint64_t pass_memoryless_bytes = 0U;
  std::array<ColorRenderTargetFormat, 4U> active_fmts = {
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
      ColorRenderTargetFormat::k_8_8_8_8,
  };

  for (std::uint32_t i = 0U; i < 4U; ++i) {
    MTLRenderPassColorAttachmentDescriptor* att = rp.colorAttachments[i];
    const EdramSurfaceDesc& surf_desc = eval_desc.color_targets[i];
    if (!surf_desc.active) {
      att.texture = nil;
      att.resolveTexture = nil;
      att.loadAction = MTLLoadActionDontCare;
      att.storeAction = MTLStoreActionDontCare;
      continue;
    }

    const MTLPixelFormat mtl_fmt = MapXenosColorRenderTargetFormat(surf_desc.color_format);
    CachedEdramSurface* surf =
        impl_->GetOrCreateSurface(surf_desc.edram_base, width, height, sample_count, mtl_fmt,
                                  /*is_depth=*/false, use_memoryless_color, /*attachment_slot=*/i);
    if (surf == nullptr || surf->texture == nil) {
      return false;
    }
    // Metal forbids binding the exact same MTLTexture to multiple color attachments in one pass.
    if (!use_memoryless_color) {
      for (std::uint32_t prev = 0U; prev < i; ++prev) {
        if (impl_->active_color_textures[prev] == surf->texture) {
          surf = impl_->GetOrCreateSurface(
              (surf_desc.edram_base + 512U * (i + 1U)) & (edram_tile_count - 1U), width, height,
              sample_count, mtl_fmt,
              /*is_depth=*/false, /*memoryless=*/false,
              /*attachment_slot=*/i);
          if (surf == nullptr || surf->texture == nil) {
            return false;
          }
          break;
        }
      }
    }

    impl_->active_color_textures[i] = surf->texture;
    impl_->active_color_pixel_formats[i] = mtl_fmt;
    active_fmts[i] = surf_desc.color_format;
    color_mask |= static_cast<std::uint8_t>(1U << i);
    if (surf->memoryless) {
      pass_memoryless_bytes += surf->allocated_bytes;
    }

    att.texture = surf->texture;
    if (use_memoryless_color) {
      att.loadAction = request.clear_color[i] ? MTLLoadActionClear : MTLLoadActionDontCare;
      if (request.enable_multisample_resolve_target && sample_count > 1U) {
        CachedEdramSurface* res_surf = impl_->GetOrCreateSurface(
            surf_desc.edram_base, width, height, /*sample_count=*/1U, mtl_fmt,
            /*is_depth=*/false, /*memoryless=*/false);
        if (res_surf != nullptr && res_surf->texture != nil) {
          impl_->active_resolve_textures[i] = res_surf->texture;
          att.resolveTexture = res_surf->texture;
          att.storeAction = MTLStoreActionMultisampleResolve;
        } else {
          att.resolveTexture = nil;
          att.storeAction = MTLStoreActionDontCare;
        }
      } else {
        att.resolveTexture = nil;
        att.storeAction = MTLStoreActionDontCare;
      }
    } else {
      att.loadAction = request.clear_color[i] ? MTLLoadActionClear : MTLLoadActionLoad;
      att.resolveTexture = nil;
      att.storeAction = MTLStoreActionStore;
    }

    const auto& c = request.clear_color_values[i];
    att.clearColor = MTLClearColorMake(static_cast<double>(c[0]), static_cast<double>(c[1]),
                                       static_cast<double>(c[2]), static_cast<double>(c[3]));
  }

  // Depth/stencil attachment: strictly Apple Silicon MTLPixelFormatDepth32Float_Stencil8.
  if (request.enable_depth_stencil) {
    const std::uint32_t depth_base =
        eval_desc.depth_target.active ? eval_desc.depth_target.edram_base : 0U;
    CachedEdramSurface* ds = impl_->GetOrCreateSurface(depth_base, width, height, sample_count,
                                                       MTLPixelFormatDepth32Float_Stencil8,
                                                       /*is_depth=*/true, use_memoryless_depth);
    if (ds == nullptr || ds->texture == nil) {
      return false;
    }

    impl_->active_depth_texture = ds->texture;
    impl_->active_depth_stencil_view = ds->stencil_view;
    if (ds->memoryless) {
      pass_memoryless_bytes += ds->allocated_bytes;
    }

    rp.depthAttachment.texture = ds->texture;
    rp.depthAttachment.clearDepth = static_cast<double>(request.clear_depth_value);
    rp.stencilAttachment.texture = ds->texture;
    rp.stencilAttachment.clearStencil = request.clear_stencil_value;
    if (use_memoryless_depth) {
      rp.depthAttachment.loadAction =
          request.clear_depth ? MTLLoadActionClear : MTLLoadActionDontCare;
      rp.depthAttachment.storeAction = MTLStoreActionDontCare;
      rp.stencilAttachment.loadAction =
          request.clear_stencil ? MTLLoadActionClear : MTLLoadActionDontCare;
      rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
    } else {
      rp.depthAttachment.loadAction = request.clear_depth ? MTLLoadActionClear : MTLLoadActionLoad;
      rp.depthAttachment.storeAction = MTLStoreActionStore;
      rp.stencilAttachment.loadAction =
          request.clear_stencil ? MTLLoadActionClear : MTLLoadActionLoad;
      rp.stencilAttachment.storeAction = MTLStoreActionStore;
    }
  } else {
    rp.depthAttachment.texture = nil;
    rp.depthAttachment.loadAction = MTLLoadActionDontCare;
    rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    rp.stencilAttachment.texture = nil;
    rp.stencilAttachment.loadAction = MTLLoadActionDontCare;
    rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
  }

  // Configure exact Xenos 2x/4x MSAA sample positions via setSamplePositions:count:.
  // Metal mandates count in {0, 2, 4, 8}; 1x MSAA uses count = 0 (default pixel center (0.5, 0.5)).
  const auto positions = GetXenosMsaaSamplePositions(request.msaa_samples);
  if (positions.size() >= 2U && positions.size() <= 4U &&
      impl_->context->impl()->device.areProgrammableSamplePositionsSupported) {
    std::array<MTLSamplePosition, 4U> mtl_positions{};
    for (std::size_t i = 0U; i < positions.size(); ++i) {
      mtl_positions[i] = MTLSamplePositionMake(positions[i].x, positions[i].y);
    }
    [rp setSamplePositions:mtl_positions.data() count:positions.size()];
    ++impl_->stats.msaa_custom_position_passes;
  } else {
    [rp setSamplePositions:nullptr count:0U];
  }

  impl_->active_pass_desc = eval_desc;
  impl_->active_pass = EdramActivePassInfo{
      .evaluated_tier = evaluated_tier,
      .executed_tier = EdramTier::kTierA_NativeTBDR,
      .escalation_reason = reason,
      .width = width,
      .height = height,
      .sample_count = sample_count,
      .color_target_mask = color_mask,
      .color_formats = active_fmts,
      .depth_format = eval_desc.depth_target.depth_format,
      .color_is_memoryless = use_memoryless_color,
      .depth_is_memoryless = use_memoryless_depth,
      .memoryless_allocated_bytes = pass_memoryless_bytes,
  };
  impl_->stats.tracker = impl_->tile_tracker.stats();

  if (out_info != nullptr) {
    *out_info = impl_->active_pass;
  }
  return true;
}

EdramActivePassInfo EdramManager::ActivePassInfo() const noexcept { return impl_->active_pass; }

void EdramManager::ClearSurface(const EdramSurfaceDesc& surface) noexcept {
  impl_->tile_tracker.ClearSurface(surface);
  impl_->stats.tracker = impl_->tile_tracker.stats();
}

void EdramManager::ClearTiles(std::uint32_t tile_begin, std::uint32_t tile_count) noexcept {
  impl_->tile_tracker.ClearTiles(tile_begin, tile_count);
  impl_->stats.tracker = impl_->tile_tracker.stats();
}

void EdramManager::ResetTileTracker() noexcept {
  impl_->tile_tracker.Reset();
  impl_->stats.tracker = impl_->tile_tracker.stats();
}

bool EdramManager::ResolveDepthToGuestRam(const EdramDepthTransferRequest& request,
                                          Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  const std::uint8_t sample_count = MsaaSampleCount(request.msaa_samples);
  id<MTLTexture> depth_tex = impl_->active_depth_texture;
  id<MTLTexture> stencil_view = impl_->active_depth_stencil_view;

  // If the active depth texture is memoryless or nil, look up the matching persistent private
  // depth surface for this edram_base so compute/blit can read it safely.
  if (depth_tex == nil || depth_tex.storageMode == MTLStorageModeMemoryless) {
    const std::uint32_t req_w =
        std::max(request.rect_x + request.rect_width, impl_->active_pass.width);
    const std::uint32_t req_h =
        std::max(request.rect_y + request.rect_height, impl_->active_pass.height);
    CachedEdramSurface* surf = impl_->GetOrCreateSurface(
        request.edram_base, req_w, req_h, sample_count, MTLPixelFormatDepth32Float_Stencil8,
        /*is_depth=*/true, /*memoryless=*/false);
    if (surf == nullptr || surf->texture == nil) {
      return false;
    }
    depth_tex = surf->texture;
    stencil_view = surf->stencil_view;
  }

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
  }

  const std::uint32_t pitch_pixels =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;
  const std::uint32_t buf_pitch =
      xmetal::base::AlignUp(request.rect_width, k_depth_staging_pitch_align);

  shaders::EdramDepthResolveParams params{};
  params.guest_base_bytes = request.guest_base_bytes & xmetal::memory::physical_address_mask;
  params.guest_pitch_pixels = pitch_pixels;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.is_d24fs8 = (request.depth_format == DepthRenderTargetFormat::kD24FS8) ? 1U : 0U;
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.flags = (request.guest_tiled ? shaders::k_edram_depth_flag_guest_tiled : 0U) |
                 (request.include_stencil ? shaders::k_edram_depth_flag_has_stencil : 0U);
  params.buffer_pitch_pixels = buf_pitch;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramDepthResolveParams), 16U);
  if (!param_slice.valid()) {
    [comp_enc endEncoding];
    if (barrier_tracker != nullptr) {
      barrier_tracker->EndEncoder();
    }
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  const bool is_msaa = (depth_tex.sampleCount > 1U);

  if (!is_msaa) {
    // 1x path: unified MTL4ComputeCommandEncoder blit extraction using
    // MTLBlitOptionDepthFromDepthStencil / MTLBlitOptionStencilFromDepthStencil -> intra-pass
    // barrier -> edram_resolve_depth_buffer_compute straight into guestRAMBuffer!
    const std::size_t staging_pixels =
        static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(request.rect_height);
    if (!impl_->EnsureDepthStagingBuffers(staging_pixels)) {
      [comp_enc endEncoding];
      if (barrier_tracker != nullptr) {
        barrier_tracker->EndEncoder();
      }
      return false;
    }

    if (barrier_tracker != nullptr) {
      const BarrierRecord read_rt =
          barrier_tracker->PlanReadBarrier(ResourceDomain::kRenderTarget, GpuStage::kBlit);
      EmitBarrierOnEncoder(comp_enc, read_rt);
    }

    const MTLOrigin origin = MTLOriginMake(request.rect_x, request.rect_y, 0);
    const MTLSize size = MTLSizeMake(request.rect_width, request.rect_height, 1);

    [comp_enc copyFromTexture:depth_tex
                     sourceSlice:0
                     sourceLevel:0
                    sourceOrigin:origin
                      sourceSize:size
                        toBuffer:impl_->depth_staging_buf
               destinationOffset:0
          destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
        destinationBytesPerImage:0
                         options:MTLBlitOptionDepthFromDepthStencil];

    if (request.include_stencil) {
      [comp_enc copyFromTexture:depth_tex
                       sourceSlice:0
                       sourceLevel:0
                      sourceOrigin:origin
                        sourceSize:size
                          toBuffer:impl_->stencil_staging_buf
                 destinationOffset:0
            destinationBytesPerRow:static_cast<NSUInteger>(buf_pitch)
          destinationBytesPerImage:0
                           options:MTLBlitOptionStencilFromDepthStencil];
    }

    if (barrier_tracker != nullptr) {
      barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
      const BarrierRecord intra =
          barrier_tracker->PlanReadBarrier(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
      EmitBarrierOnEncoder(comp_enc, intra);
    } else {
      [comp_enc barrierAfterEncoderStages:MTLStageBlit
                      beforeEncoderStages:MTLStageDispatch
                        visibilityOptions:MTL4VisibilityOptionDevice];
    }

    [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
    [comp_tbl setAddress:impl_->depth_staging_buf.gpuAddress atIndex:1];
    [comp_tbl setAddress:impl_->stencil_staging_buf.gpuAddress atIndex:2];
    [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:3];

    [comp_enc setArgumentTable:comp_tbl];
    [comp_enc setComputePipelineState:impl_->depth_resolve_buf_pso];
    [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
  } else {
    // 2x / 4x MSAA depth path: read texture2d_ms<float> + X32_Stencil8 view via MTLTextureViewPool.
    if (barrier_tracker != nullptr) {
      const BarrierRecord read_rt =
          barrier_tracker->PlanReadBarrier(ResourceDomain::kRenderTarget, GpuStage::kDispatch);
      EmitBarrierOnEncoder(comp_enc, read_rt);
    }

    const std::uint32_t d_slot = impl_->context->impl()->AllocateTransientViewSlot();
    const std::uint32_t s_slot = impl_->context->impl()->AllocateTransientViewSlot();
    if (d_slot == 0U || s_slot == 0U) {
      [comp_enc endEncoding];
      if (barrier_tracker != nullptr) {
        barrier_tracker->EndEncoder();
      }
      return false;
    }

    id<MTLTextureViewPool> pool = impl_->context->impl()->texture_view_pool;
    const MTLResourceID depth_id = [pool setTextureView:depth_tex atIndex:d_slot];
    const MTLResourceID stencil_id = (stencil_view != nil)
                                         ? [pool setTextureView:stencil_view atIndex:s_slot]
                                         : impl_->context->impl()->fallback_texture_view_id;

    [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
    [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:1];
    [comp_tbl setTexture:depth_id atIndex:0];
    [comp_tbl setTexture:stencil_id atIndex:1];

    [comp_enc setArgumentTable:comp_tbl];
    [comp_enc setComputePipelineState:impl_->depth_resolve_msaa_pso];
    [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
        threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kDispatch,
                                 /*resource_aliased=*/true);
  }
  [comp_enc endEncoding];
  if (barrier_tracker != nullptr) {
    barrier_tracker->EndEncoder();
  }

  // Mark resolved guest RAM range dirty so TextureCache sees updated depth textures automatically.
  if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
    const std::uint32_t aligned_h =
        request.guest_tiled
            ? xmetal::base::AlignUp(request.guest_offset_y + request.rect_height, 32U)
            : (request.guest_offset_y + request.rect_height);
    const std::uint32_t aligned_p =
        request.guest_tiled ? xmetal::base::AlignUp(pitch_pixels, 32U) : pitch_pixels;
    const std::uint32_t byte_len = aligned_p * aligned_h * 4U;
    impl_->memory->dirty_tracker().MarkRangeDirty(params.guest_base_bytes, byte_len);
  }

  if (request.clear_after_resolve && impl_->active_pass_desc.depth_target.active) {
    ClearSurface(impl_->active_pass_desc.depth_target);
  }

  ++impl_->stats.depth_resolves_dispatched;
  return true;
}

bool EdramManager::UploadDepthFromGuestRam(const EdramDepthTransferRequest& request,
                                           std::uint32_t target_width, std::uint32_t target_height,
                                           Metal4BarrierTracker* barrier_tracker) {
  if (!impl_->initialized || impl_->context == nullptr || !impl_->context->IsFrameActive() ||
      !impl_->context->HasGuestRamBuffer() || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  const std::uint32_t dst_w = std::max(target_width, request.rect_x + request.rect_width);
  const std::uint32_t dst_h = std::max(target_height, request.rect_y + request.rect_height);
  CachedEdramSurface* surf = impl_->GetOrCreateSurface(
      request.edram_base, dst_w, dst_h, /*sample_count=*/1U, MTLPixelFormatDepth32Float_Stencil8,
      /*is_depth=*/true, /*memoryless=*/false);
  if (surf == nullptr || surf->texture == nil) {
    return false;
  }

  const std::uint32_t buf_pitch =
      xmetal::base::AlignUp(request.rect_width, k_depth_staging_pitch_align);
  const std::size_t staging_pixels =
      static_cast<std::size_t>(buf_pitch) * static_cast<std::size_t>(request.rect_height);
  if (!impl_->EnsureDepthStagingBuffers(staging_pixels)) {
    return false;
  }

  const std::uint32_t guest_pitch =
      (request.guest_pitch_pixels != 0U) ? request.guest_pitch_pixels : request.rect_width;

  shaders::EdramDepthResolveParams params{};
  params.guest_base_bytes = request.guest_base_bytes & xmetal::memory::physical_address_mask;
  params.guest_pitch_pixels = guest_pitch;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.guest_offset_x = request.guest_offset_x;
  params.guest_offset_y = request.guest_offset_y;
  params.is_d24fs8 = (request.depth_format == DepthRenderTargetFormat::kD24FS8) ? 1U : 0U;
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.flags = (request.guest_tiled ? shaders::k_edram_depth_flag_guest_tiled : 0U) |
                 (request.include_stencil ? shaders::k_edram_depth_flag_has_stencil : 0U);
  params.buffer_pitch_pixels = buf_pitch;

  const ConstantRingSlice param_slice =
      impl_->context->AllocateConstants(sizeof(shaders::EdramDepthResolveParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4CommandBuffer> cmd_buf = impl_->context->impl()->ActiveCommandBuffer();
  id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
  if (comp_enc == nil) {
    return false;
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->BeginEncoder(EncoderDomain::kCompute);
    const BarrierRecord ram_barrier =
        barrier_tracker->PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kDispatch);
    EmitBarrierOnEncoder(comp_enc, ram_barrier);
  }

  id<MTL4ArgumentTable> comp_tbl = impl_->context->impl()->compute_argument_table;
  [comp_tbl setAddress:param_slice.gpu_address atIndex:0];
  [comp_tbl setAddress:impl_->context->GuestRamGpuAddress() atIndex:1];
  [comp_tbl setAddress:impl_->depth_staging_buf.gpuAddress atIndex:2];
  [comp_tbl setAddress:impl_->stencil_staging_buf.gpuAddress atIndex:3];

  [comp_enc setArgumentTable:comp_tbl];
  [comp_enc setComputePipelineState:impl_->depth_upload_pso];
  [comp_enc dispatchThreads:MTLSizeMake(request.rect_width, request.rect_height, 1)
      threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kDispatch);
    const BarrierRecord intra =
        barrier_tracker->PlanReadBarrier(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
    EmitBarrierOnEncoder(comp_enc, intra);
  } else {
    [comp_enc barrierAfterEncoderStages:MTLStageDispatch
                    beforeEncoderStages:MTLStageBlit
                      visibilityOptions:MTL4VisibilityOptionDevice];
  }

  const MTLOrigin dst_origin = MTLOriginMake(request.rect_x, request.rect_y, 0);
  const MTLSize copy_size = MTLSizeMake(request.rect_width, request.rect_height, 1);

  [comp_enc copyFromBuffer:impl_->depth_staging_buf
              sourceOffset:0
         sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch) * sizeof(float)
       sourceBytesPerImage:0
                sourceSize:copy_size
                 toTexture:surf->texture
          destinationSlice:0
          destinationLevel:0
         destinationOrigin:dst_origin
                   options:MTLBlitOptionDepthFromDepthStencil];

  if (request.include_stencil) {
    [comp_enc copyFromBuffer:impl_->stencil_staging_buf
                sourceOffset:0
           sourceBytesPerRow:static_cast<NSUInteger>(buf_pitch)
         sourceBytesPerImage:0
                  sourceSize:copy_size
                   toTexture:surf->texture
            destinationSlice:0
            destinationLevel:0
           destinationOrigin:dst_origin
                     options:MTLBlitOptionStencilFromDepthStencil];
  }

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kBlit);
  }
  [comp_enc endEncoding];
  if (barrier_tracker != nullptr) {
    barrier_tracker->EndEncoder();
  }

  impl_->active_depth_texture = surf->texture;
  impl_->active_depth_stencil_view = surf->stencil_view;
  ++impl_->stats.depth_uploads_dispatched;
  return true;
}

EdramColorResolveRequest EdramManager::BuildColorResolveRequest(const ResolveInfo& info,
                                                                std::uint32_t rt_width,
                                                                std::uint32_t rt_height) noexcept {
  EdramColorResolveRequest req{};
  req.rt_index = std::min<std::uint32_t>(info.copy_control.copy_src_select(), 3U);
  req.dest_base_bytes = info.copy_dest_base_phys & xmetal::memory::physical_address_mask;

  const std::uint32_t pitch = info.copy_dest_pitch.copy_dest_pitch();
  const std::uint32_t dst_h = info.copy_dest_pitch.copy_dest_height();
  req.dest_pitch_pixels = (pitch != 0U) ? pitch : rt_width;

  const bool has_scissor = (info.window_scissor.right > info.window_scissor.left) &&
                           (info.window_scissor.bottom > info.window_scissor.top);
  req.rect_x = has_scissor ? std::min(info.window_scissor.left, rt_width) : 0U;
  req.rect_y = has_scissor ? std::min(info.window_scissor.top, rt_height) : 0U;
  const std::uint32_t sc_w =
      has_scissor ? (info.window_scissor.right - info.window_scissor.left) : rt_width;
  const std::uint32_t sc_h =
      has_scissor ? (info.window_scissor.bottom - info.window_scissor.top) : rt_height;
  req.rect_width = std::min(sc_w, (rt_width > req.rect_x) ? (rt_width - req.rect_x) : 0U);
  req.rect_height = std::min(sc_h, (rt_height > req.rect_y) ? (rt_height - req.rect_y) : 0U);
  if (dst_h != 0U && req.rect_height > dst_h) {
    req.rect_height = dst_h;
  }

  req.dest_offset_x = xmetal::base::ExtractBits(info.copy_dest_pixel_offset, 0U, 16U);
  req.dest_offset_y = xmetal::base::ExtractBits(info.copy_dest_pixel_offset, 16U, 16U);
  req.dest_format = info.copy_dest_info.copy_dest_format();
  req.src_rt_format = info.source_color_info.color_format();
  req.endian = info.copy_dest_info.copy_dest_endian();
  req.sample_select = info.copy_control.copy_sample_select();
  req.exp_bias = info.copy_dest_info.copy_dest_exp_bias();
  req.dest_tiled = info.copy_dest_info.copy_dest_array();
  req.dest_swap_rb = info.copy_dest_info.copy_dest_swap();
  req.src_pwl_gamma = (req.src_rt_format == ColorRenderTargetFormat::k_8_8_8_8_GAMMA);
  req.dst_pwl_gamma = (req.dest_format == ColorFormat::k_8_8_8_8_GAMMA);
  req.signed_dest = (info.copy_dest_info.copy_dest_number() == 1U);
  req.edram_expand_32 = (req.src_rt_format == ColorRenderTargetFormat::k_16_16 ||
                         req.src_rt_format == ColorRenderTargetFormat::k_16_16_16_16);
  req.clear_edram_after_resolve = info.copy_control.color_clear_enable();
  const std::uint32_t clear_mask = info.copy_control.clear_mask();
  req.clear_write_mask = (clear_mask != 0U) ? static_cast<std::uint8_t>(clear_mask) : 0xFU;
  req.clear_color = UnpackRgba8Clear(info.clear_color);
  return req;
}

EdramDepthTransferRequest EdramManager::BuildDepthResolveRequest(const ResolveInfo& info,
                                                                 std::uint32_t rt_width,
                                                                 std::uint32_t rt_height) noexcept {
  EdramDepthTransferRequest req{};
  req.edram_base = info.source_depth_info.depth_base();
  req.guest_base_bytes = info.copy_dest_base_phys & xmetal::memory::physical_address_mask;
  const std::uint32_t pitch = info.copy_dest_pitch.copy_dest_pitch();
  req.guest_pitch_pixels = (pitch != 0U) ? pitch : rt_width;

  const bool has_scissor = (info.window_scissor.right > info.window_scissor.left) &&
                           (info.window_scissor.bottom > info.window_scissor.top);
  req.rect_x = has_scissor ? std::min(info.window_scissor.left, rt_width) : 0U;
  req.rect_y = has_scissor ? std::min(info.window_scissor.top, rt_height) : 0U;
  const std::uint32_t sc_w =
      has_scissor ? (info.window_scissor.right - info.window_scissor.left) : rt_width;
  const std::uint32_t sc_h =
      has_scissor ? (info.window_scissor.bottom - info.window_scissor.top) : rt_height;
  req.rect_width = std::min(sc_w, (rt_width > req.rect_x) ? (rt_width - req.rect_x) : 0U);
  req.rect_height = std::min(sc_h, (rt_height > req.rect_y) ? (rt_height - req.rect_y) : 0U);
  req.guest_offset_x = xmetal::base::ExtractBits(info.copy_dest_pixel_offset, 0U, 16U);
  req.guest_offset_y = xmetal::base::ExtractBits(info.copy_dest_pixel_offset, 16U, 16U);
  req.msaa_samples = info.surface_info.msaa_samples();
  req.depth_format = info.source_depth_info.depth_format();
  req.endian = info.copy_dest_info.copy_dest_endian();
  req.sample_select = info.copy_control.copy_sample_select();
  req.guest_tiled = info.copy_dest_info.copy_dest_array();
  req.include_stencil = true;
  req.clear_after_resolve = info.copy_control.depth_clear_enable();
  return req;
}

EdramTileTracker& EdramManager::tile_tracker() noexcept { return impl_->tile_tracker; }

const EdramTileTracker& EdramManager::tile_tracker() const noexcept { return impl_->tile_tracker; }

std::uint64_t EdramManager::MemorylessResidentBytes() const noexcept {
  return impl_->stats.memoryless_resident_bytes;
}

EdramManagerStats EdramManager::Stats() const noexcept {
  EdramManagerStats out = impl_->stats;
  out.tracker = impl_->tile_tracker.stats();
  return out;
}

void EdramManager::ResetStats() noexcept {
  const std::uint64_t memless_bytes = impl_->stats.memoryless_resident_bytes;
  const std::uint64_t priv_bytes = impl_->stats.private_resident_bytes;
  impl_->stats = EdramManagerStats{};
  impl_->stats.memoryless_resident_bytes = memless_bytes;
  impl_->stats.private_resident_bytes = priv_bytes;
  impl_->stats.tracker = impl_->tile_tracker.stats();
}

MTL4RenderPassDescriptor* GetEdramRenderPassDescriptor(const EdramManager& mgr) noexcept {
  return (mgr.impl() != nullptr) ? mgr.impl()->render_pass_desc : nil;
}

id<MTLTexture> GetEdramActiveColorTexture(const EdramManager& mgr,
                                          std::uint32_t rt_index) noexcept {
  if (mgr.impl() == nullptr || rt_index >= 4U) {
    return nil;
  }
  return mgr.impl()->active_color_textures[rt_index];
}

id<MTLTexture> GetEdramActiveDepthTexture(const EdramManager& mgr) noexcept {
  return (mgr.impl() != nullptr) ? mgr.impl()->active_depth_texture : nil;
}

bool DispatchEdramTileColorResolve(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                                   const EdramColorResolveRequest& request,
                                   Metal4BarrierTracker* barrier_tracker) {
  auto* impl = mgr.impl();
  if (impl == nullptr || !impl->initialized || render_enc == nil || impl->context == nullptr ||
      !impl->context->HasGuestRamBuffer() || request.rt_index >= 4U || request.rect_width == 0U ||
      request.rect_height == 0U) {
    return false;
  }

  if (impl->active_color_pixel_formats[request.rt_index] == MTLPixelFormatInvalid) {
    return false;
  }

  id<MTLRenderPipelineState> tile_pso = impl->GetOrCreateTileResolvePso(request.rt_index);
  if (tile_pso == nil) {
    return false;
  }

  const std::uint32_t pitch_pixels =
      (request.dest_pitch_pixels != 0U) ? request.dest_pitch_pixels : request.rect_width;

  shaders::EdramTileResolveParams params{};
  params.dest_base_bytes = request.dest_base_bytes & xmetal::memory::physical_address_mask;
  params.dest_pitch_pixels = pitch_pixels;
  params.rect_x = request.rect_x;
  params.rect_y = request.rect_y;
  params.rect_width = request.rect_width;
  params.rect_height = request.rect_height;
  params.dest_offset_x = request.dest_offset_x;
  params.dest_offset_y = request.dest_offset_y;
  params.dest_format = static_cast<std::uint32_t>(request.dest_format);
  params.endian = static_cast<std::uint32_t>(request.endian);
  params.sample_select = static_cast<std::uint32_t>(request.sample_select);
  params.exp_bias = request.exp_bias;
  params.flags =
      (request.dest_tiled ? shaders::k_edram_resolve_flag_dest_tiled : 0U) |
      (request.dest_swap_rb ? shaders::k_edram_resolve_flag_dest_swap_rb : 0U) |
      (request.src_pwl_gamma ? shaders::k_edram_resolve_flag_src_pwl_gamma : 0U) |
      (request.dst_pwl_gamma ? shaders::k_edram_resolve_flag_dst_pwl_gamma : 0U) |
      (request.clear_edram_after_resolve ? shaders::k_edram_resolve_flag_clear_edram : 0U) |
      (request.signed_dest ? shaders::k_edram_resolve_flag_signed_dest : 0U) |
      (request.edram_expand_32 ? shaders::k_edram_resolve_flag_edram_expand_32 : 0U);
  params.src_rt_format = static_cast<std::uint32_t>(request.src_rt_format);
  params.clear_write_mask = request.clear_write_mask & 0xFU;
  params.reserved = 0U;
  params.clear_color = request.clear_color;

  const ConstantRingSlice param_slice =
      impl->context->AllocateConstants(sizeof(shaders::EdramTileResolveParams), 16U);
  if (!param_slice.valid()) {
    return false;
  }
  std::memcpy(param_slice.cpu_ptr, &params, sizeof(params));

  id<MTL4ArgumentTable> tile_tbl = impl->context->impl()->tile_argument_table;
  [tile_tbl setAddress:param_slice.gpu_address atIndex:0];
  [tile_tbl setAddress:impl->context->GuestRamGpuAddress() atIndex:1];

  [render_enc setArgumentTable:tile_tbl atStages:MTLRenderStageTile];
  [render_enc setRenderPipelineState:tile_pso];

  const NSUInteger tw = std::max<NSUInteger>(1U, render_enc.tileWidth);
  const NSUInteger th = std::max<NSUInteger>(1U, render_enc.tileHeight);
  [render_enc dispatchThreadsPerTile:MTLSizeMake(tw, th, 1)];

  if (barrier_tracker != nullptr) {
    barrier_tracker->RecordWrite(ResourceDomain::kGuestRam, GpuStage::kTile,
                                 /*resource_aliased=*/true);
    const BarrierRecord prod = barrier_tracker->PlanProducerBarrier(
        ResourceDomain::kGuestRam, GpuStage::kTile | GpuStage::kFragment,
        GpuStage::kFragment | GpuStage::kDispatch | GpuStage::kVertex,
        BarrierVisibility::kDeviceAndAlias);
    EmitBarrierOnEncoder(render_enc, prod);
  }

  // Mark resolved guest RAM region dirty so TextureCache sees updated render targets automatically.
  if (impl->memory != nullptr && impl->memory->IsInitialized()) {
    const std::uint32_t bpp = ColorFormatBytesPerPixel(request.dest_format);
    const std::uint32_t eff_p =
        request.dest_tiled ? xmetal::base::AlignUp(pitch_pixels, 32U) : pitch_pixels;
    const std::uint32_t eff_h =
        request.dest_tiled ? xmetal::base::AlignUp(request.dest_offset_y + request.rect_height, 32U)
                           : (request.dest_offset_y + request.rect_height);
    impl->memory->dirty_tracker().MarkRangeDirty(params.dest_base_bytes, eff_p * eff_h * bpp);
  }

  if (request.clear_edram_after_resolve &&
      impl->active_pass_desc.color_targets[request.rt_index].active) {
    mgr.ClearSurface(impl->active_pass_desc.color_targets[request.rt_index]);
  }

  ++impl->stats.tile_resolves_dispatched;
  return true;
}

void ApplyEdramDepthBounds(EdramManager& mgr, id<MTL4RenderCommandEncoder> render_enc,
                           float min_bound, float max_bound) noexcept {
  if (render_enc == nil) {
    return;
  }
  const float lo = std::clamp(min_bound, 0.0F, 1.0F);
  const float hi = std::clamp(std::max(lo, max_bound), 0.0F, 1.0F);
  [render_enc setDepthTestMinBound:lo maxBound:hi];
  if (mgr.impl() != nullptr) {
    ++mgr.impl()->stats.depth_bounds_applications;
  }
}

}  // namespace xmetal::gpu::metal4
