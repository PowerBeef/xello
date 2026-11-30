// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/metal4/metal4_graphics_system.h"

#include "metal4_internal.h"
#include "xmetal/base/bit_ops.h"
#include "xmetal/base/clock.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/profiling.h"
#include "xmetal/base/threading.h"
#include "xmetal/gpu/common/edram_math.h"
#include "xmetal/gpu/common/primitive_processor.h"
#include "xmetal/gpu/common/registers.h"
#include "xmetal/gpu/ucode/module_info.h"
#include "xmetal/gpu/ucode/msl4_emitter.h"
#include "xmetal/memory/memory.h"
#include "xmetal/memory/mmio.h"
#include "xmetal/memory/module_info.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <system_error>
#include <thread>
#include <unordered_map>

namespace xmetal::gpu::metal4 {

namespace {

constexpr std::uint32_t k_min_vblank_interval_us = 100U;
constexpr std::uint32_t k_min_rt_dim = 1U;
constexpr std::uint32_t k_max_rt_dim = 4096U;
constexpr std::size_t k_readback_row_alignment = 256U;

[[nodiscard]] MTLCompareFunction MapCompareFunction(CompareFunction fn) noexcept {
  switch (fn) {
    case CompareFunction::kNever:
      return MTLCompareFunctionNever;
    case CompareFunction::kLess:
      return MTLCompareFunctionLess;
    case CompareFunction::kEqual:
      return MTLCompareFunctionEqual;
    case CompareFunction::kLessEqual:
      return MTLCompareFunctionLessEqual;
    case CompareFunction::kGreater:
      return MTLCompareFunctionGreater;
    case CompareFunction::kNotEqual:
      return MTLCompareFunctionNotEqual;
    case CompareFunction::kGreaterEqual:
      return MTLCompareFunctionGreaterEqual;
    case CompareFunction::kAlways:
      return MTLCompareFunctionAlways;
  }
  return MTLCompareFunctionAlways;
}

[[nodiscard]] MTLCullMode MapCullMode(CullMode mode) noexcept {
  switch (mode) {
    case CullMode::kNone:
      return MTLCullModeNone;
    case CullMode::kFront:
      return MTLCullModeFront;
    case CullMode::kBack:
      return MTLCullModeBack;
    case CullMode::kFrontAndBack:
      return MTLCullModeBack;
  }
  return MTLCullModeNone;
}

[[nodiscard]] MTLPrimitiveType MapPrimitiveType(PrimitiveType type, bool* supported) noexcept {
  *supported = true;
  switch (type) {
    case PrimitiveType::kPointList:
      return MTLPrimitiveTypePoint;
    case PrimitiveType::kLineList:
      return MTLPrimitiveTypeLine;
    case PrimitiveType::kLineStrip:
    case PrimitiveType::k2DLineStrip:
      return MTLPrimitiveTypeLineStrip;
    case PrimitiveType::kTriangleList:
    case PrimitiveType::kTriangleWithWFlags:
      return MTLPrimitiveTypeTriangle;
    case PrimitiveType::kTriangleStrip:
    case PrimitiveType::k2DTriStrip:
      return MTLPrimitiveTypeTriangleStrip;
    default:
      *supported = false;
      return MTLPrimitiveTypeTriangle;
  }
}

[[nodiscard]] std::array<float, 4U> UnpackClearColorArray(std::uint32_t rb_clear_color) noexcept {
  return {
      static_cast<float>((rb_clear_color >> 0U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 8U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 16U) & 0xFFU) / 255.0F,
      static_cast<float>((rb_clear_color >> 24U) & 0xFFU) / 255.0F,
  };
}

[[nodiscard]] std::uint32_t PackBlendColorRgba8(const BlendColor& bc) noexcept {
  const auto to_u8 = [](float v) noexcept -> std::uint32_t {
    const float clamped = std::clamp(v, 0.0F, 1.0F);
    return static_cast<std::uint32_t>(std::lround(clamped * 255.0F)) & 0xFFU;
  };
  return to_u8(bc.red) | (to_u8(bc.green) << 8U) | (to_u8(bc.blue) << 16U) |
         (to_u8(bc.alpha) << 24U);
}

[[nodiscard]] std::uint32_t BuildTextureSlotMask(const ucode::ShaderMetadata& md) noexcept {
  std::uint32_t mask = 0U;
  for (const auto& tb : md.texture_bindings) {
    if (tb.fetch_slot < ucode::max_texture_bindings) {
      mask |= (1U << tb.fetch_slot);
    }
  }
  return mask;
}

[[nodiscard]] MTLPixelFormat MapRgbVFetchPixelFormat(const ucode::RgbVFetchBinding& binding,
                                                     std::uint32_t* out_elem_bytes) noexcept {
  switch (binding.format) {
    case ucode::VertexFormat::k32_32_32Float:
      *out_elem_bytes = 12U;
      return MTLPixelFormatRGB32Float;
    default:
      *out_elem_bytes = 12U;
      return MTLPixelFormatRGB32Float;
  }
}

void PackFetchConstants(const RegisterFile& regs,
                        ucode::XMetalFetchConstantsLayout* out_layout) noexcept {
  for (std::uint32_t i = 0U; i < ucode::max_vertex_fetch_slots; ++i) {
    const VertexFetchConstant vfc = regs.GetVertexFetchConstant(i);
    std::uint32_t phys = 0U;
    if (!CommandProcessor::NormalizePhysicalAddress(vfc.address(), &phys)) {
      phys = vfc.address() & xmetal::memory::physical_address_mask;
    }
    out_layout->vertex_fetch[i][0] = phys;
    out_layout->vertex_fetch[i][1] =
        (vfc.size_dwords() & 0x3FFFFFFFU) | (static_cast<std::uint32_t>(vfc.endian()) << 30U);
  }
  for (std::uint32_t i = 0U; i < ucode::max_texture_fetch_slots; ++i) {
    const TextureFetchConstant tfc = regs.GetTextureFetchConstant(i);
    out_layout->texture_fetch[i][0] =
        (tfc.width_2d() & 0xFFFFU) | ((tfc.height_2d() & 0xFFFFU) << 16U);
    out_layout->texture_fetch[i][1] =
        (tfc.depth_3d() & 0xFFFFU) | ((tfc.mip_max_level() & 0xFFFFU) << 16U);
    out_layout->texture_fetch[i][2] =
        static_cast<std::uint32_t>(tfc.format()) | (static_cast<std::uint32_t>(tfc.endian()) << 8U);
    out_layout->texture_fetch[i][3] = tfc.swizzle();
  }
}

void PopulateSystemConstants(const RegisterFile& regs, std::int32_t base_vertex,
                             std::uint32_t rt_width, std::uint32_t rt_height,
                             ucode::XMetalSystemConstantsLayout* out) noexcept {
  const ViewportState vp = regs.GetViewport();
  const bool has_vp = (vp.x_scale != 0.0F || vp.y_scale != 0.0F);
  out->viewport_scale =
      has_vp ? std::array<float, 4U>{vp.x_scale, vp.y_scale, vp.z_scale, 1.0F}
             : std::array<float, 4U>{static_cast<float>(rt_width) * 0.5F,
                                     -static_cast<float>(rt_height) * 0.5F, 1.0F, 1.0F};
  out->viewport_offset =
      has_vp ? std::array<float, 4U>{vp.x_offset, vp.y_offset, vp.z_offset, 0.0F}
             : std::array<float, 4U>{static_cast<float>(rt_width) * 0.5F,
                                     static_cast<float>(rt_height) * 0.5F, 0.0F, 0.0F};
  // Xenos D3D9 clip Z maps directly to Metal [0, 1] NDC by default.
  out->ndc_z_scale = 1.0F;
  out->ndc_z_offset = 0.0F;
  out->vfetch_base_vertex = base_vertex;
  out->alpha_test_ref = regs.rb_alpha_ref();
  const PaScWindowOffset win_off = regs.pa_sc_window_offset();
  out->pixel_pos_offset = {static_cast<float>(win_off.window_x_offset()),
                           static_cast<float>(win_off.window_y_offset())};
  const ColorRenderTargetFormat rt0_fmt = regs.rb_color_info(0U).color_format();
  if (MapXenosColorFormatToEdramBlendMode(rt0_fmt) != ucode::EdramBlendMode::kNone) {
    const RbBlendControl bc = regs.rb_blend_control(0U);
    const bool has_explicit = (bc.raw != 0U);
    const bool blend_en = has_explicit && bc.IsBlendEnabled();
    out->edram_format_flags = ucode::PackEdramBlendControl(
        blend_en,
        static_cast<std::uint8_t>(has_explicit ? bc.color_src_blend() : BlendFactor::kOne),
        static_cast<std::uint8_t>(has_explicit ? bc.color_comb_fcn() : BlendOp::kAdd),
        static_cast<std::uint8_t>(has_explicit ? bc.color_dest_blend() : BlendFactor::kZero),
        static_cast<std::uint8_t>(has_explicit ? bc.alpha_src_blend() : BlendFactor::kOne),
        static_cast<std::uint8_t>(has_explicit ? bc.alpha_comb_fcn() : BlendOp::kAdd),
        static_cast<std::uint8_t>(has_explicit ? bc.alpha_dest_blend() : BlendFactor::kZero));
    out->padding_0 = PackBlendColorRgba8(regs.GetBlendColor());
  } else {
    out->edram_format_flags = static_cast<std::uint32_t>(rt0_fmt);
    out->padding_0 = 0U;
  }

  const auto bools = regs.BoolWordsRaw();
  std::memcpy(out->bool_constants.data(), bools.data(), sizeof(out->bool_constants));
  const auto loops = regs.LoopConstantsRaw();
  std::memcpy(out->loop_constants.data(), loops.data(), sizeof(out->loop_constants));
}

}  // namespace

struct Metal4GraphicsSystem::Impl {
  Metal4GraphicsConfig config{};
  xmetal::memory::Memory* memory = nullptr;
  std::atomic<bool> initialized{false};
  bool mmio_registered = false;

  Metal4Context context;
  Metal4BarrierTracker barrier_tracker;
  PipelineCache pipeline_cache;
  EdramManager edram_manager;
  TextureCache texture_cache;
  std::unique_ptr<CommandProcessor> command_processor;

  // Protected render-thread / backend command execution mutex (guards OnDraw/OnSwap/Resize).
  mutable std::mutex render_mutex;

  // Offscreen render target dimensions & active EdramManager pass metadata.
  std::uint32_t rt_width = 1280U;
  std::uint32_t rt_height = 720U;
  id<MTLTexture> color_texture = nil;
  EdramActivePassInfo active_edram_pass{};

  // Triple-buffered shared readback buffers (zero stall on OnSwap; coherent on ReadbackLastFrame).
  std::array<id<MTLBuffer>, Metal4Context::max_frames_in_flight> readback_buffers{};
  std::size_t readback_bytes_per_row = 0U;
  std::uint32_t last_readback_slot = 0U;
  std::uint64_t last_readback_fence = 0U;
  std::uint32_t last_readback_width = 0U;
  std::uint32_t last_readback_height = 0U;
  bool has_completed_readback = false;

  // Pre-allocated Metal 4.1 descriptors & state objects (zero steady-state draw allocations!).
  MTLLogicalToPhysicalColorAttachmentMap* color_attachment_map = nil;
  MTLTextureDescriptor* rgb_vfetch_desc = nil;
  NSUInteger rgb32f_buf_align = 16U;
  std::unordered_map<std::uint32_t, id<MTLDepthStencilState>> depth_stencil_cache;

  // Active encoder & frame state.
  id<MTL4RenderCommandEncoder> active_render_encoder = nil;
  bool frame_cleared_color = false;
  bool frame_has_draws = false;
  bool color_dirty_for_readback = false;
  bool swapped_since_last_draw = false;
  float depth_bounds_min = 0.0F;
  float depth_bounds_max = 1.0F;
  bool depth_bounds_dirty = false;

  // Active shader & hot-path cached pipeline/constant state (minimizes per-draw CPU cost).
  std::uint64_t active_vs_hash = 0U;
  std::uint64_t active_ps_hash = 0U;
  bool active_vs_uses_memexport = false;
  bool active_ps_uses_memexport = false;
  std::uint8_t active_ps_color_mask = 0x1U;
  std::uint32_t active_vs_texture_mask = 0U;
  std::uint32_t active_ps_texture_mask = 0U;
  std::vector<ucode::RgbVFetchBinding> active_vs_rgb_vfetch_bindings;

  // Reusable scratch buffers for PrimitiveProcessor (zero steady-state heap churn).
  std::vector<std::uint32_t> converted_indices_scratch;
  std::vector<RectListSynthesisRecord> rect_records_scratch;

  bool state_force_rebind = true;
  bool pipeline_dirty = true;
  std::uint64_t last_seen_spec_gen = 0U;
  RenderPipelineKey last_pipeline_key{};
  std::uint64_t last_pipeline_handle = 0U;
  id<MTLRenderPipelineState> last_bound_pso = nil;
  id<MTLDepthStencilState> last_bound_dss = nil;
  std::uint32_t last_dss_key = 0xFFFFFFFFU;

  std::int32_t cached_base_vertex = 0;
  std::uint64_t cached_sys_gpu_addr = 0U;
  std::uint64_t cached_vs_const_gpu_addr = 0U;
  std::uint64_t cached_ps_const_gpu_addr = 0U;
  std::uint64_t cached_fetch_gpu_addr = 0U;
  ucode::XMetalSystemConstantsLayout cached_sys_layout{};
  ucode::XMetalFetchConstantsLayout cached_fetch_layout{};

  // Display mode, swap & VBlank state.
  mutable std::mutex state_mutex;
  DisplayMode display_mode{};
  SwapEventInfo last_swap_info{};
  std::atomic<std::uint64_t> swap_count{0U};
  std::atomic<std::uint64_t> vblank_count{0U};
  std::uint32_t gpu_write_back_ptr = 0U;

  mutable std::mutex callback_mutex;
  VBlankCallback interrupt_callback;
  FramePresentCallback present_callback;

  mutable std::mutex vblank_mutex;
  std::condition_variable vblank_cv;
  bool vblank_stop_requested = false;
  bool vblank_running = false;
  std::thread vblank_thread;

  // Counters.
  std::atomic<std::uint64_t> draws_executed{0U};
  std::atomic<std::uint64_t> indexed_draws_zero_copy{0U};
  std::atomic<std::uint64_t> indexed_draws_staged{0U};
  std::atomic<std::uint64_t> non_indexed_draws{0U};
  std::atomic<std::uint64_t> converted_primitive_draws{0U};
  std::atomic<std::uint64_t> rgb_vfetch_views_stamped{0U};
  std::atomic<std::uint64_t> resolves_executed{0U};
  std::atomic<std::uint64_t> swaps_committed{0U};
  std::atomic<std::uint64_t> memory_writes{0U};
  std::atomic<std::uint64_t> event_writes{0U};
  std::atomic<std::uint64_t> shader_loads{0U};

  bool AllocateRenderTargetsLocked(std::uint32_t width, std::uint32_t height) {
    id<MTLDevice> device = context.impl()->device;
    if (device == nil) {
      return false;
    }

    const std::uint32_t w = std::clamp(width, k_min_rt_dim, k_max_rt_dim);
    const std::uint32_t h = std::clamp(height, k_min_rt_dim, k_max_rt_dim);

    @autoreleasepool {
      color_texture = nil;
      for (auto& rb : readback_buffers) {
        if (rb != nil) {
          context.impl()->RemoveResidentAllocation(rb);
          rb = nil;
        }
      }

      // Triple-buffered readback staging buffers (StorageModeShared | Untracked).
      readback_bytes_per_row =
          xmetal::base::AlignUp(static_cast<std::size_t>(w) * 4U, k_readback_row_alignment);
      if (config.enable_readback_capture) {
        const std::size_t total_rb_bytes = readback_bytes_per_row * static_cast<std::size_t>(h);
        const MTLResourceOptions rb_opts =
            MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
        for (std::uint32_t i = 0U; i < Metal4Context::max_frames_in_flight; ++i) {
          readback_buffers[i] = [device newBufferWithLength:total_rb_bytes options:rb_opts];
          if (readback_buffers[i] == nil) {
            return false;
          }
          readback_buffers[i].label = [NSString stringWithFormat:@"XMetal-Readback-%u", i];
          context.impl()->AddResidentAllocation(readback_buffers[i]);
        }
      }

      rt_width = w;
      rt_height = h;
      has_completed_readback = false;
      last_readback_fence = 0U;

      // Pre-warm default EdramManager pass surfaces (Private Lossless color + Memoryless depth).
      EdramRenderPassRequest warmup{};
      warmup.width = w;
      warmup.height = h;
      warmup.msaa_samples = MsaaSamples::k1X;
      warmup.transient_color = !config.enable_readback_capture;
      warmup.transient_depth = true;
      warmup.pass_desc.color_targets[0] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = true,
          .edram_base = 0U,
          .pitch_pixels = w,
          .height_pixels = h,
          .msaa_samples = MsaaSamples::k1X,
          .color_format = ColorRenderTargetFormat::k_8_8_8_8,
      };
      warmup.pass_desc.depth_target = EdramSurfaceDesc{
          .active = true,
          .is_depth = true,
          .cleared_before_load = true,
          .edram_base = 1024U,
          .pitch_pixels = w,
          .height_pixels = h,
          .msaa_samples = MsaaSamples::k1X,
          .depth_format = DepthRenderTargetFormat::kD24S8,
      };
      if (edram_manager.IsInitialized()) {
        if (!edram_manager.PrepareRenderPass(warmup, &active_edram_pass)) {
          return false;
        }
        edram_manager.ResetTileTracker();
        edram_manager.ResetStats();
        color_texture = GetEdramActiveColorTexture(edram_manager, 0U);
      }
      return true;
    }
  }

  id<MTLDepthStencilState> GetOrCreateDepthStencilStateLocked(const RbDepthControl& dc) {
    const std::uint32_t key = (dc.z_enable() ? 1U : 0U) | (dc.z_write_enable() ? 2U : 0U) |
                              (static_cast<std::uint32_t>(dc.z_func()) << 2U);
    if (key == last_dss_key && last_bound_dss != nil) {
      return last_bound_dss;
    }
    if (const auto it = depth_stencil_cache.find(key); it != depth_stencil_cache.end()) {
      return it->second;
    }
    @autoreleasepool {
      MTLDepthStencilDescriptor* desc = [[MTLDepthStencilDescriptor alloc] init];
      desc.depthCompareFunction =
          dc.z_enable() ? MapCompareFunction(dc.z_func()) : MTLCompareFunctionAlways;
      desc.depthWriteEnabled = (dc.z_enable() && dc.z_write_enable()) ? YES : NO;
      id<MTLDepthStencilState> dss =
          [context.impl()->device newDepthStencilStateWithDescriptor:desc];
      depth_stencil_cache.emplace(key, dss);
      return dss;
    }
  }

  void EndRenderEncoderLocked() {
    if (active_render_encoder == nil) {
      return;
    }
    if (active_vs_uses_memexport || active_ps_uses_memexport) {
      const BarrierRecord prod = barrier_tracker.PlanProducerBarrier(
          ResourceDomain::kGuestRam, GpuStage::kVertex | GpuStage::kFragment,
          GpuStage::kVertex | GpuStage::kDispatch | GpuStage::kBlit,
          BarrierVisibility::kDeviceAndAlias);
      EmitBarrierOnEncoder(active_render_encoder, prod);
    }
    [active_render_encoder endEncoding];
    active_render_encoder = nil;
    barrier_tracker.EndEncoder();
  }

  bool EnsureFrameActiveLocked() {
    if (context.IsFrameActive()) {
      return true;
    }
    if (!context.BeginFrame()) {
      return false;
    }
    barrier_tracker.BeginCommandBuffer();
    state_force_rebind = true;
    cached_sys_gpu_addr = 0U;
    cached_vs_const_gpu_addr = 0U;
    cached_ps_const_gpu_addr = 0U;
    cached_fetch_gpu_addr = 0U;
    return true;
  }

  void BindTexturesBeforeRenderPassLocked(const RegisterFile& regs) {
    const std::uint32_t combined_mask = active_vs_texture_mask | active_ps_texture_mask;
    if (combined_mask == 0U || !texture_cache.IsInitialized()) {
      return;
    }

    // Fast path probe: check whether any bound texture slot requires compute untiling.
    bool any_needs_compute = false;
    std::array<BoundTextureHandle, ucode::max_texture_bindings> bound{};
    std::array<bool, ucode::max_texture_bindings> slot_needs_compute{};
    const std::uint64_t next_fence = context.LastSubmittedFenceValue() + 1U;

    for (std::uint32_t slot = 0U; slot < ucode::max_texture_bindings; ++slot) {
      if ((combined_mask & (1U << slot)) == 0U) {
        continue;
      }
      const TextureFetchConstant tfc = regs.GetTextureFetchConstant(slot);
      if (tfc.type() != 2U) {
        continue;
      }
      bool needs_comp = false;
      bound[slot] = ResolveTextureBindingInternal(texture_cache, tfc, nil, &barrier_tracker,
                                                  next_fence, &needs_comp);
      if (needs_comp) {
        slot_needs_compute[slot] = true;
        any_needs_compute = true;
      }
    }

    // Batched compute untile path: only breaks the active render pass on cache miss / mutation!
    if (any_needs_compute) {
      EndRenderEncoderLocked();
      if (!EnsureFrameActiveLocked()) {
        return;
      }
      id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
      id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
      if (comp_enc != nil) {
        barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
        const BarrierRecord ram_barrier =
            barrier_tracker.PlanReadBarrier(ResourceDomain::kGuestRam, GpuStage::kDispatch);
        EmitBarrierOnEncoder(comp_enc, ram_barrier);

        for (std::uint32_t slot = 0U; slot < ucode::max_texture_bindings; ++slot) {
          if (!slot_needs_compute[slot]) {
            continue;
          }
          const TextureFetchConstant tfc = regs.GetTextureFetchConstant(slot);
          bound[slot] = ResolveTextureBindingInternal(texture_cache, tfc, comp_enc,
                                                      &barrier_tracker, next_fence, nullptr);
        }

        [comp_enc endEncoding];
        barrier_tracker.EndEncoder();
      }
    }

    id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
    id<MTL4ArgumentTable> fs_tbl = context.impl()->fragment_argument_table;
    for (std::uint32_t slot = 0U; slot < ucode::max_texture_bindings; ++slot) {
      if (!bound[slot].valid) {
        continue;
      }
      const NSUInteger smp_slot = slot & (ucode::max_sampler_bindings - 1U);
      if ((active_vs_texture_mask & (1U << slot)) != 0U) {
        [vs_tbl setTexture:bound[slot].texture_id atIndex:slot];
        [vs_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
      }
      if ((active_ps_texture_mask & (1U << slot)) != 0U) {
        [fs_tbl setTexture:bound[slot].texture_id atIndex:slot];
        [fs_tbl setSamplerState:bound[slot].sampler_id atIndex:smp_slot];
      }
    }
  }

  void BindRgbVFetchTextureBuffersLocked(const RegisterFile& regs) {
    if (active_vs_rgb_vfetch_bindings.empty() || rgb_vfetch_desc == nil) {
      return;
    }

    id<MTLTextureViewPool> pool = context.impl()->texture_view_pool;
    id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
    const NSUInteger align = std::max<NSUInteger>(rgb32f_buf_align, 16U);

    for (const auto& binding : active_vs_rgb_vfetch_bindings) {
      const VertexFetchConstant vfc = regs.GetVertexFetchConstant(binding.fetch_slot);
      std::uint32_t phys = 0U;
      if (!CommandProcessor::NormalizePhysicalAddress(vfc.address(), &phys)) {
        phys = vfc.address() & xmetal::memory::physical_address_mask;
      }

      std::uint32_t elem_bytes = 12U;
      const MTLPixelFormat fmt = MapRgbVFetchPixelFormat(binding, &elem_bytes);
      const std::uint32_t size_dwords = std::max<std::uint32_t>(vfc.size_dwords(), 3U);
      const std::uint32_t elem_count = std::max<std::uint32_t>(size_dwords / 3U, 1U);
      const std::size_t raw_bytes = static_cast<std::size_t>(elem_count) * elem_bytes;
      const std::size_t aligned_bytes = xmetal::base::AlignUp(raw_bytes, align);

      const std::uint32_t view_slot = context.impl()->AllocateTransientViewSlot();
      if (view_slot == 0U) {
        continue;
      }

      rgb_vfetch_desc.textureType = MTLTextureTypeTextureBuffer;
      rgb_vfetch_desc.pixelFormat = fmt;
      rgb_vfetch_desc.width = elem_count;
      rgb_vfetch_desc.height = 1U;
      rgb_vfetch_desc.depth = 1U;
      rgb_vfetch_desc.mipmapLevelCount = 1U;
      rgb_vfetch_desc.storageMode = MTLStorageModeShared;
      rgb_vfetch_desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
      // Strictly read-only: macOS 27 Metal 4.1 forbids MTLTextureUsageShaderWrite on RGB* formats.
      rgb_vfetch_desc.usage = MTLTextureUsageShaderRead;

      MTLResourceID view_id{};
      if (vfc.endian() == Endian::kNone && (phys % align) == 0U && context.HasGuestRamBuffer() &&
          static_cast<std::uint64_t>(phys) + aligned_bytes <= context.GuestRamSizeBytes()) {
        // Zero-copy read-only RGB* texture buffer view straight over 512 MiB guestRAMBuffer!
        view_id = [pool setTextureViewFromBuffer:context.impl()->guest_ram_buffer
                                      descriptor:rgb_vfetch_desc
                                          offset:phys
                                     bytesPerRow:aligned_bytes
                                         atIndex:view_slot];
      } else if (memory != nullptr && memory->IsInitialized()) {
        // Endian-swapped (k8in32) or unaligned vertex stream: stage aligned slice in constant ring.
        const ConstantRingSlice slice = context.AllocateConstants(aligned_bytes, align);
        if (!slice.valid()) {
          continue;
        }
        const std::uint32_t dwords_to_copy = elem_count * 3U;
        const std::uint8_t* src = memory->TranslatePhysical(phys);
        auto* dst = static_cast<std::uint32_t*>(slice.cpu_ptr);
        for (std::uint32_t w = 0U; w < dwords_to_copy; ++w) {
          std::uint32_t raw = 0U;
          std::memcpy(&raw, src + (static_cast<std::size_t>(w) * 4U), sizeof(raw));
          dst[w] = GpuEndianSwap32(raw, vfc.endian());
        }
        view_id = [pool setTextureViewFromBuffer:context.impl()->constant_ring_buffer
                                      descriptor:rgb_vfetch_desc
                                          offset:slice.buffer_offset
                                     bytesPerRow:aligned_bytes
                                         atIndex:view_slot];
      } else {
        continue;
      }

      [vs_tbl setTexture:view_id atIndex:binding.texture_index];
      rgb_vfetch_views_stamped.fetch_add(1U, std::memory_order_relaxed);
    }
  }

  bool RenderPassConfigMatchesActive(const RegisterFile& regs) const noexcept {
    if (active_render_encoder == nil) {
      return false;
    }
    const std::uint8_t req_samples =
        EdramManager::MsaaSampleCount(regs.rb_surface_info().msaa_samples());
    if (req_samples != active_edram_pass.sample_count) {
      return false;
    }
    const std::uint8_t mask = (active_ps_color_mask != 0U) ? active_ps_color_mask : 0x1U;
    if ((mask & ~active_edram_pass.color_target_mask) != 0U) {
      return false;
    }
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((mask & (1U << i)) != 0U &&
          regs.rb_color_info(i).color_format() != active_edram_pass.color_formats[i]) {
        return false;
      }
    }
    return true;
  }

  bool EnsureRenderEncoderLocked(const RegisterFile& regs) {
    if (!EnsureFrameActiveLocked()) {
      return false;
    }

    if (active_render_encoder != nil) {
      if (RenderPassConfigMatchesActive(regs)) {
        return true;
      }
      EndRenderEncoderLocked();
    }

    const RbSurfaceInfo surf_info = regs.rb_surface_info();
    const MsaaSamples msaa = surf_info.msaa_samples();
    const std::uint32_t pitch_px =
        (surf_info.surface_pitch() != 0U) ? surf_info.surface_pitch() : rt_width;
    const std::uint8_t color_mask = (active_ps_color_mask != 0U) ? active_ps_color_mask : 0x1U;

    EdramRenderPassRequest pass_req{};
    pass_req.width = rt_width;
    pass_req.height = rt_height;
    pass_req.msaa_samples = msaa;
    pass_req.transient_color = (msaa != MsaaSamples::k1X) || !config.enable_readback_capture;
    pass_req.transient_depth = true;
    pass_req.enable_depth_stencil = true;
    pass_req.clear_depth = true;
    const RbDepthInfo di = regs.rb_depth_info();
    const RbDepthControl dc = regs.rb_depth_control();
    const RbDepthClearValue dcv = regs.rb_depth_clear_value();
    if (dcv.raw != 0U) {
      pass_req.clear_depth_value = (di.depth_format() == DepthRenderTargetFormat::kD24FS8)
                                       ? Float20e4To32(dcv.depth_clear())
                                       : (static_cast<float>(dcv.depth_clear()) / 16777215.0F);
      pass_req.clear_stencil_value = dcv.stencil_clear();
    } else {
      const bool reversed_z = (dc.z_func() == CompareFunction::kGreater ||
                               dc.z_func() == CompareFunction::kGreaterEqual);
      pass_req.clear_depth_value = reversed_z ? 0.0F : 1.0F;
      pass_req.clear_stencil_value = 0U;
    }

    const auto clear_rgba = UnpackClearColorArray(regs.rb_clear_color());
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const bool active = (color_mask & (1U << i)) != 0U;
      if (!active) {
        continue;
      }
      const RbColorInfo ci = regs.rb_color_info(i);
      const bool should_clear = !frame_cleared_color || pass_req.transient_color;
      pass_req.clear_color[i] = should_clear;
      pass_req.clear_color_values[i] = clear_rgba;
      pass_req.pass_desc.color_targets[i] = EdramSurfaceDesc{
          .active = true,
          .is_depth = false,
          .cleared_before_load = should_clear,
          .edram_base = ci.color_base(),
          .pitch_pixels = pitch_px,
          .height_pixels = rt_height,
          .msaa_samples = msaa,
          .color_format = ci.color_format(),
      };
    }

    pass_req.pass_desc.depth_target = EdramSurfaceDesc{
        .active = true,
        .is_depth = true,
        .cleared_before_load = pass_req.clear_depth,
        .edram_base = (di.depth_base() != 0U) ? di.depth_base() : 1024U,
        .pitch_pixels = pitch_px,
        .height_pixels = rt_height,
        .msaa_samples = msaa,
        .depth_format = di.depth_format(),
    };

    if (!edram_manager.PrepareRenderPass(pass_req, &active_edram_pass)) {
      return false;
    }
    frame_cleared_color = true;
    color_texture = GetEdramActiveColorTexture(edram_manager, 0U);

    id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
    MTL4RenderPassDescriptor* rp_desc = GetEdramRenderPassDescriptor(edram_manager);
    active_render_encoder = [cmd_buf renderCommandEncoderWithDescriptor:rp_desc];
    if (active_render_encoder == nil) {
      return false;
    }

    barrier_tracker.BeginEncoder(EncoderDomain::kRender);

    // Emit any pending consumer barrier if prior compute/blit wrote to guest RAM or textures.
    const BarrierRecord ram_barrier = barrier_tracker.PlanReadBarrier(
        ResourceDomain::kGuestRam, GpuStage::kVertex | GpuStage::kFragment);
    EmitBarrierOnEncoder(active_render_encoder, ram_barrier);

    const BarrierRecord tex_barrier = barrier_tracker.PlanReadBarrier(
        ResourceDomain::kTextureCache, GpuStage::kVertex | GpuStage::kFragment);
    EmitBarrierOnEncoder(active_render_encoder, tex_barrier);

    // Bind reusable argument tables & identity color attachment map once per render pass.
    [active_render_encoder setArgumentTable:context.impl()->vertex_argument_table
                                   atStages:MTLRenderStageVertex];
    [active_render_encoder setArgumentTable:context.impl()->fragment_argument_table
                                   atStages:MTLRenderStageFragment];
    [active_render_encoder setColorAttachmentMap:color_attachment_map];

    if (depth_bounds_min > 0.0F || depth_bounds_max < 1.0F) {
      ApplyEdramDepthBounds(edram_manager, active_render_encoder, depth_bounds_min,
                            depth_bounds_max);
    }

    last_bound_pso = nil;
    last_bound_dss = nil;
    last_dss_key = 0xFFFFFFFFU;
    state_force_rebind = true;
    depth_bounds_dirty = false;
    return true;
  }

  void ApplyDynamicRenderStateLocked(const RegisterFile& regs, std::uint32_t dirty_flags) {
    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kViewport)) != 0U) {
      const ViewportState vp = regs.GetViewport();
      MTLViewport mtl_vp{};
      if (vp.x_scale != 0.0F || vp.y_scale != 0.0F) {
        const double abs_xs = std::abs(static_cast<double>(vp.x_scale));
        const double abs_ys = std::abs(static_cast<double>(vp.y_scale));
        mtl_vp.originX = static_cast<double>(vp.x_offset) - abs_xs;
        mtl_vp.originY = static_cast<double>(vp.y_offset) - abs_ys;
        mtl_vp.width = std::max(1.0, abs_xs * 2.0);
        mtl_vp.height = std::max(1.0, abs_ys * 2.0);
        const double z0 = std::clamp(static_cast<double>(vp.z_offset), 0.0, 1.0);
        const double z1 = std::clamp(static_cast<double>(vp.z_offset + vp.z_scale), 0.0, 1.0);
        mtl_vp.znear = std::min(z0, z1);
        mtl_vp.zfar = (std::abs(z1 - z0) > 1e-6) ? std::max(z0, z1) : 1.0;
      } else {
        mtl_vp.originX = 0.0;
        mtl_vp.originY = 0.0;
        mtl_vp.width = static_cast<double>(rt_width);
        mtl_vp.height = static_cast<double>(rt_height);
        mtl_vp.znear = 0.0;
        mtl_vp.zfar = 1.0;
      }
      [active_render_encoder setViewport:mtl_vp];
    }

    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kScissor)) != 0U) {
      const ScissorRect sc = regs.GetWindowScissor();
      MTLScissorRect mtl_sc{};
      if (sc.right > sc.left && sc.bottom > sc.top) {
        const std::uint32_t x = std::min(sc.left, rt_width - 1U);
        const std::uint32_t y = std::min(sc.top, rt_height - 1U);
        const std::uint32_t r = std::clamp(sc.right, x + 1U, rt_width);
        const std::uint32_t b = std::clamp(sc.bottom, y + 1U, rt_height);
        mtl_sc.x = x;
        mtl_sc.y = y;
        mtl_sc.width = r - x;
        mtl_sc.height = b - y;
      } else {
        mtl_sc.x = 0U;
        mtl_sc.y = 0U;
        mtl_sc.width = rt_width;
        mtl_sc.height = rt_height;
      }
      [active_render_encoder setScissorRect:mtl_sc];
    }

    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kRasterizer)) != 0U) {
      const PaSuScModeCntl mode = regs.pa_su_sc_mode_cntl();
      [active_render_encoder setCullMode:MapCullMode(mode.cull_mode())];
      [active_render_encoder
          setFrontFacingWinding:mode.face_cw() ? MTLWindingClockwise : MTLWindingCounterClockwise];
      [active_render_encoder setTriangleFillMode:(mode.polymode_front_ptype() == FillMode::kLine)
                                                     ? MTLTriangleFillModeLines
                                                     : MTLTriangleFillModeFill];
    }

    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kDepthStencil)) != 0U) {
      const RbDepthControl dc = regs.rb_depth_control();
      id<MTLDepthStencilState> dss = GetOrCreateDepthStencilStateLocked(dc);
      if (dss != nil && dss != last_bound_dss) {
        [active_render_encoder setDepthStencilState:dss];
        last_bound_dss = dss;
        last_dss_key = (dc.z_enable() ? 1U : 0U) | (dc.z_write_enable() ? 2U : 0U) |
                       (static_cast<std::uint32_t>(dc.z_func()) << 2U);
      }
    }

    if (state_force_rebind ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend)) != 0U) {
      const BlendColor bc = regs.GetBlendColor();
      [active_render_encoder setBlendColorRed:bc.red green:bc.green blue:bc.blue alpha:bc.alpha];
    }

    if (depth_bounds_dirty) {
      ApplyEdramDepthBounds(edram_manager, active_render_encoder, depth_bounds_min,
                            depth_bounds_max);
      depth_bounds_dirty = false;
    }
  }

  bool UploadDirtyConstantsLocked(const RegisterFile& regs, std::uint32_t dirty_flags,
                                  std::int32_t base_vertex) {
    id<MTL4ArgumentTable> vs_tbl = context.impl()->vertex_argument_table;
    id<MTL4ArgumentTable> fs_tbl = context.impl()->fragment_argument_table;

    const bool sys_dirty =
        state_force_rebind || cached_sys_gpu_addr == 0U || base_vertex != cached_base_vertex ||
        (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kViewport) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kBoolConstants) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kLoopConstants) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend) |
                        static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets))) != 0U;

    if (sys_dirty) {
      PopulateSystemConstants(regs, base_vertex, rt_width, rt_height, &cached_sys_layout);
      const ConstantRingSlice slice =
          context.AllocateConstants(sizeof(ucode::XMetalSystemConstantsLayout), 256U);
      if (!slice.valid()) {
        return false;
      }
      std::memcpy(slice.cpu_ptr, &cached_sys_layout, sizeof(ucode::XMetalSystemConstantsLayout));
      cached_sys_gpu_addr = slice.gpu_address;
      cached_base_vertex = base_vertex;
      [vs_tbl setAddress:cached_sys_gpu_addr atIndex:ucode::system_constants_buffer_index];
      [fs_tbl setAddress:cached_sys_gpu_addr atIndex:ucode::system_constants_buffer_index];
    }

    const bool alu_dirty =
        state_force_rebind || cached_vs_const_gpu_addr == 0U || cached_ps_const_gpu_addr == 0U ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kAluConstants)) != 0U;
    if (alu_dirty) {
      const auto vs_raw = regs.VsConstantsRaw();
      const std::size_t vs_bytes = vs_raw.size_bytes();
      const ConstantRingSlice vs_slice = context.AllocateConstants(vs_bytes, 256U);
      if (!vs_slice.valid()) {
        return false;
      }
      std::memcpy(vs_slice.cpu_ptr, vs_raw.data(), vs_bytes);
      cached_vs_const_gpu_addr = vs_slice.gpu_address;
      [vs_tbl setAddress:cached_vs_const_gpu_addr atIndex:ucode::float_constants_buffer_index];

      const auto ps_raw = regs.PsConstantsRaw();
      const std::size_t ps_bytes = ps_raw.size_bytes();
      const ConstantRingSlice ps_slice = context.AllocateConstants(ps_bytes, 256U);
      if (!ps_slice.valid()) {
        return false;
      }
      std::memcpy(ps_slice.cpu_ptr, ps_raw.data(), ps_bytes);
      cached_ps_const_gpu_addr = ps_slice.gpu_address;
      [fs_tbl setAddress:cached_ps_const_gpu_addr atIndex:ucode::float_constants_buffer_index];
    }

    const bool fetch_dirty =
        state_force_rebind || cached_fetch_gpu_addr == 0U ||
        (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kFetchConstants)) != 0U;
    if (fetch_dirty) {
      PackFetchConstants(regs, &cached_fetch_layout);
      const ConstantRingSlice fetch_slice =
          context.AllocateConstants(sizeof(ucode::XMetalFetchConstantsLayout), 256U);
      if (!fetch_slice.valid()) {
        return false;
      }
      std::memcpy(fetch_slice.cpu_ptr, &cached_fetch_layout,
                  sizeof(ucode::XMetalFetchConstantsLayout));
      cached_fetch_gpu_addr = fetch_slice.gpu_address;
      [vs_tbl setAddress:cached_fetch_gpu_addr atIndex:ucode::fetch_constants_buffer_index];
      [fs_tbl setAddress:cached_fetch_gpu_addr atIndex:ucode::fetch_constants_buffer_index];
    }

    return true;
  }

  std::uint64_t FlushFrameLocked(bool perform_readback, bool wait_for_gpu) {
    EndRenderEncoderLocked();

    const bool can_readback_color =
        (color_texture != nil && color_texture.storageMode != MTLStorageModeMemoryless &&
         color_texture.sampleCount == 1U && color_texture.pixelFormat == MTLPixelFormatRGBA8Unorm);
    const bool need_readback = perform_readback && config.enable_readback_capture &&
                               can_readback_color && color_dirty_for_readback;

    if (!context.IsFrameActive() && !need_readback) {
      return context.LastSubmittedFenceValue();
    }

    if (!context.IsFrameActive() && need_readback) {
      if (!context.BeginFrame()) {
        return 0U;
      }
      barrier_tracker.BeginCommandBuffer();
    }

    const std::uint32_t slot = context.CurrentFrameSlot();
    if (need_readback && readback_buffers[slot] != nil) {
      id<MTL4CommandBuffer> cmd_buf = context.impl()->ActiveCommandBuffer();
      id<MTL4ComputeCommandEncoder> comp_enc = [cmd_buf computeCommandEncoder];
      if (comp_enc != nil) {
        barrier_tracker.BeginEncoder(EncoderDomain::kCompute);
        const BarrierRecord rb_barrier =
            barrier_tracker.PlanReadBarrier(ResourceDomain::kRenderTarget, GpuStage::kBlit);
        EmitBarrierOnEncoder(comp_enc, rb_barrier);

        [comp_enc copyFromTexture:color_texture
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(rt_width, rt_height, 1)
                            toBuffer:readback_buffers[slot]
                   destinationOffset:0
              destinationBytesPerRow:readback_bytes_per_row
            destinationBytesPerImage:0];
        barrier_tracker.RecordWrite(ResourceDomain::kStagingBuffer, GpuStage::kBlit);
        // Prevent write-after-read overlap if the next triple-buffered frame clears/renders into
        // color_texture before this readback blit retires on the GPU timeline.
        const BarrierRecord war_barrier =
            barrier_tracker.PlanProducerBarrier(ResourceDomain::kRenderTarget, GpuStage::kBlit,
                                                GpuStage::kFragment, BarrierVisibility::kNone);
        EmitBarrierOnEncoder(comp_enc, war_barrier);
        [comp_enc endEncoding];
        barrier_tracker.EndEncoder();
      }
    }

    barrier_tracker.EndCommandBuffer();
    const std::uint64_t fence = context.EndAndCommitFrame();
    frame_has_draws = false;

    if (need_readback && fence > 0U) {
      last_readback_slot = slot;
      last_readback_fence = fence;
      last_readback_width = rt_width;
      last_readback_height = rt_height;
      has_completed_readback = true;
      color_dirty_for_readback = false;
    }

    if (wait_for_gpu && fence > 0U) {
      (void)context.WaitForFence(fence, 5000U);
    }
    return fence;
  }

  void StartVBlankThread() {
    std::scoped_lock lock(vblank_mutex);
    if (vblank_running) {
      return;
    }
    vblank_stop_requested = false;
    vblank_running = true;
    vblank_thread =
        xmetal::base::SpawnThread(xmetal::base::ThreadRole::kBackgroundIo, "xmetal-metal4-vblank",
                                  [this]() { VBlankThreadMain(); });
  }

  void StopVBlankThread() noexcept {
    std::thread to_join;
    {
      std::scoped_lock lock(vblank_mutex);
      if (!vblank_running && !vblank_thread.joinable()) {
        return;
      }
      vblank_stop_requested = true;
      to_join = std::move(vblank_thread);
      vblank_running = false;
    }
    vblank_cv.notify_all();
    if (to_join.joinable()) {
      try {
        to_join.join();
      } catch (const std::system_error& err) {
        XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                         "Metal4GraphicsSystem: failed to join VBlank thread: {}", err.what());
      }
    }
  }

  void VBlankThreadMain() {
    const std::uint32_t interval_us = std::max(config.vblank_interval_us, k_min_vblank_interval_us);
    const auto interval = std::chrono::microseconds(interval_us);
    auto next_tick = std::chrono::steady_clock::now() + interval;

    for (;;) {
      {
        std::unique_lock lock(vblank_mutex);
        if (vblank_cv.wait_until(lock, next_tick, [this]() { return vblank_stop_requested; })) {
          return;
        }
      }

      vblank_count.fetch_add(1U, std::memory_order_acq_rel);
      VBlankCallback cb;
      {
        std::scoped_lock lock(callback_mutex);
        cb = interrupt_callback;
      }
      if (cb) {
        cb(vblank_interrupt_source, 0U);
      }

      const auto now = std::chrono::steady_clock::now();
      next_tick += interval;
      if (next_tick < now) {
        next_tick = now + interval;
      }
    }
  }
};

Metal4GraphicsSystem::Metal4GraphicsSystem(Metal4GraphicsConfig config)
    : impl_(std::make_unique<Impl>()) {
  impl_->config = std::move(config);
  impl_->rt_width = std::clamp(impl_->config.default_width, k_min_rt_dim, k_max_rt_dim);
  impl_->rt_height = std::clamp(impl_->config.default_height, k_min_rt_dim, k_max_rt_dim);
  impl_->display_mode.width = impl_->rt_width;
  impl_->display_mode.height = impl_->rt_height;
}

Metal4GraphicsSystem::~Metal4GraphicsSystem() { Shutdown(); }

bool Metal4GraphicsSystem::Initialize(xmetal::memory::Memory* memory) {
  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kGpu, "metal4_graphics_initialize");

  if (impl_->initialized.load(std::memory_order_acquire)) {
    Shutdown();
  }

  Metal4ContextConfig ctx_cfg{};
  ctx_cfg.capture_frame = impl_->config.capture_frame;
  ctx_cfg.capture_output_path = impl_->config.capture_output_path;
  if (!impl_->context.Initialize(memory, ctx_cfg)) {
    return false;
  }

  PipelineCacheConfig cache_cfg{};
  // macOS 27 MTLCaptureManager does not support capturing render pipeline specialization; when
  // GPU trace capture is active, keep unspecialized/direct PSOs so .gputrace capture succeeds.
  const char* capture_env = std::getenv("METAL_CAPTURE_ENABLED");
  const bool gpu_capture_enabled =
      impl_->config.capture_frame.has_value() || (capture_env != nullptr && capture_env[0] == '1');
  cache_cfg.enable_async_specialization =
      impl_->config.enable_async_specialization && !gpu_capture_enabled;
  cache_cfg.enable_rgb_vfetch_texture_buffers = impl_->config.enable_rgb_vfetch_texture_buffers;
  if (!impl_->pipeline_cache.Initialize(&impl_->context, cache_cfg)) {
    impl_->context.Shutdown();
    return false;
  }

  if (!impl_->edram_manager.Initialize(&impl_->context, memory, impl_->config.edram_config)) {
    impl_->pipeline_cache.Shutdown();
    impl_->context.Shutdown();
    return false;
  }

  if (!impl_->texture_cache.Initialize(&impl_->context, memory,
                                       impl_->config.texture_cache_config)) {
    impl_->edram_manager.Shutdown();
    impl_->pipeline_cache.Shutdown();
    impl_->context.Shutdown();
    return false;
  }

  @autoreleasepool {
    impl_->color_attachment_map = [[MTLLogicalToPhysicalColorAttachmentMap alloc] init];
    for (NSUInteger i = 0U; i < 4U; ++i) {
      [impl_->color_attachment_map setPhysicalIndex:i forLogicalIndex:i];
    }

    impl_->rgb_vfetch_desc = [[MTLTextureDescriptor alloc] init];
    impl_->rgb32f_buf_align = std::max<NSUInteger>(
        [impl_->context.impl()->device
            minimumTextureBufferAlignmentForPixelFormat:MTLPixelFormatRGB32Float],
        16U);

    if (!impl_->AllocateRenderTargetsLocked(impl_->rt_width, impl_->rt_height)) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "Metal4GraphicsSystem: failed to allocate offscreen render targets");
      Shutdown();
      return false;
    }

    // Pre-warm default disabled depth-stencil state to guarantee zero first-draw allocation.
    (void)impl_->GetOrCreateDepthStencilStateLocked(RbDepthControl{});
  }

  impl_->memory = memory;
  impl_->barrier_tracker.Reset();
  impl_->command_processor = std::make_unique<CommandProcessor>(memory, this);

  // Hook Xenos GPU MMIO register window (0x7FC80000, 128 KiB) so guest PPC stores to CP_RB_WPTR
  // (0x7FC80714) wake the PM4 CommandProcessor natively.
  if (impl_->config.enable_mmio_hooks && memory != nullptr && memory->IsInitialized()) {
    auto* self = this;
    const bool ok = memory->mmio_registry().RegisterRange(
        xmetal::memory::xenos_gpu_mmio_base, xmetal::memory::xenos_gpu_mmio_size,
        [self](std::uint32_t guest_addr) -> std::uint32_t {
          const std::uint32_t reg_idx = (guest_addr - xmetal::memory::xenos_gpu_mmio_base) >> 2U;
          CommandProcessor* cp = self->impl_->command_processor.get();
          if (cp == nullptr) {
            return 0U;
          }
          if (reg_idx == RegIndex(Register::kCpRbRptr)) {
            return cp->read_pointer();
          }
          if (reg_idx == RegIndex(Register::kCpRbWptr)) {
            return cp->write_pointer();
          }
          return cp->register_file().Read(reg_idx);
        },
        [self](std::uint32_t guest_addr, std::uint32_t value) {
          const std::uint32_t reg_idx = (guest_addr - xmetal::memory::xenos_gpu_mmio_base) >> 2U;
          CommandProcessor* cp = self->impl_->command_processor.get();
          if (cp == nullptr) {
            return;
          }
          cp->register_file().Write(reg_idx, value);
          if (reg_idx == RegIndex(Register::kCpRbWptr)) {
            cp->UpdateWritePointer(value);
          }
        },
        "xenos-gpu-mmio");
    impl_->mmio_registered = ok;
  }

  if (impl_->config.start_command_processor_thread) {
    impl_->command_processor->StartWorkerThread();
  }
  if (impl_->config.enable_vblank_thread) {
    impl_->StartVBlankThread();
  }

  impl_->initialized.store(true, std::memory_order_release);
  return true;
}

void Metal4GraphicsSystem::Shutdown() {
  if (!impl_) {
    return;
  }

  impl_->StopVBlankThread();

  if (impl_->mmio_registered && impl_->memory != nullptr && impl_->memory->IsInitialized()) {
    (void)impl_->memory->mmio_registry().UnregisterRange(xmetal::memory::xenos_gpu_mmio_base);
    impl_->mmio_registered = false;
  }

  if (impl_->command_processor != nullptr) {
    impl_->command_processor->StopWorkerThread();
  }

  {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->context.IsInitialized()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
      impl_->context.WaitForIdle(5000U);
    }

    @autoreleasepool {
      impl_->depth_stencil_cache.clear();
      impl_->last_bound_pso = nil;
      impl_->last_bound_dss = nil;
      impl_->active_render_encoder = nil;
      impl_->rgb_vfetch_desc = nil;
      impl_->color_attachment_map = nil;
      impl_->color_texture = nil;
      for (auto& rb : impl_->readback_buffers) {
        if (rb != nil) {
          impl_->context.impl()->RemoveResidentAllocation(rb);
          rb = nil;
        }
      }
    }
  }

  impl_->command_processor.reset();
  impl_->texture_cache.Shutdown();
  impl_->edram_manager.Shutdown();
  impl_->pipeline_cache.Shutdown();
  impl_->context.Shutdown();

  {
    std::scoped_lock cb_lock(impl_->callback_mutex);
    impl_->interrupt_callback = {};
    impl_->present_callback = {};
  }

  impl_->memory = nullptr;
  impl_->initialized.store(false, std::memory_order_release);
}

bool Metal4GraphicsSystem::InitializeEngines(std::uint32_t gpu_write_back_ptr,
                                             std::uint32_t rb_base, std::uint32_t rb_log2_size) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->gpu_write_back_ptr = gpu_write_back_ptr;
  }
  return InitializeRingBuffer(rb_base, rb_log2_size);
}

bool Metal4GraphicsSystem::InitializeRingBuffer(std::uint32_t rb_base, std::uint32_t rb_log2_size) {
  if (impl_->command_processor == nullptr) {
    return false;
  }
  return impl_->command_processor->InitializeRingBuffer(rb_base, rb_log2_size);
}

void Metal4GraphicsSystem::EnableReadPointerWriteBack(std::uint32_t ptr,
                                                      std::uint32_t block_size_log2) {
  if (impl_->command_processor != nullptr) {
    impl_->command_processor->EnableReadPointerWriteBack(ptr, block_size_log2);
  }
}

void Metal4GraphicsSystem::UpdateWritePointer(std::uint32_t wptr) {
  if (impl_->command_processor != nullptr) {
    impl_->command_processor->UpdateWritePointer(wptr);
  }
}

std::uint32_t Metal4GraphicsSystem::GetReadPointer() const noexcept {
  return (impl_->command_processor != nullptr) ? impl_->command_processor->read_pointer() : 0U;
}

SwapEventInfo Metal4GraphicsSystem::Swap(std::uint32_t frontbuffer_ptr, std::uint32_t width,
                                         std::uint32_t height) {
  // Drain any pending ring-buffer commands submitted prior to VdSwap (only when guest RAM is
  // bound).
  if (impl_->command_processor != nullptr && impl_->memory != nullptr) {
    if (impl_->command_processor->IsWorkerRunning()) {
      (void)impl_->command_processor->WaitUntilIdle(5000U);
    } else {
      (void)impl_->command_processor->ProcessRingBufferOnce();
    }
  }

  // If PM4_XE_SWAP did not already flush the pending draws, flush them now.
  {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->context.IsFrameActive() || impl_->color_dirty_for_readback ||
        !impl_->swapped_since_last_draw) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/true, /*wait_for_gpu=*/false);
      impl_->frame_cleared_color = false;
      impl_->swapped_since_last_draw = true;
    }
  }

  const std::uint64_t next_count = impl_->swap_count.fetch_add(1U, std::memory_order_acq_rel) + 1U;
  const std::uint32_t eff_w = (width > 0U) ? width : impl_->rt_width;
  const std::uint32_t eff_h = (height > 0U) ? height : impl_->rt_height;
  const SwapEventInfo info{
      .frontbuffer_ptr = frontbuffer_ptr,
      .frontbuffer_width = eff_w,
      .frontbuffer_height = eff_h,
      .swap_count = next_count,
      .timestamp_ns = xmetal::base::QueryHostUptimeNs(),
  };

  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->last_swap_info = info;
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

SwapEventInfo Metal4GraphicsSystem::LastSwapInfo() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->last_swap_info;
}

DisplayMode Metal4GraphicsSystem::GetCurrentDisplayMode() const noexcept {
  std::scoped_lock lock(impl_->state_mutex);
  return impl_->display_mode;
}

void Metal4GraphicsSystem::SetDisplayMode(const DisplayMode& mode) {
  {
    std::scoped_lock lock(impl_->state_mutex);
    impl_->display_mode = mode;
  }
  if (mode.width > 0U && mode.height > 0U) {
    (void)ResizeRenderTarget(mode.width, mode.height);
  }
}

void Metal4GraphicsSystem::SetInterruptCallback(VBlankCallback cb) {
  std::scoped_lock lock(impl_->callback_mutex);
  impl_->interrupt_callback = std::move(cb);
}

std::uint64_t Metal4GraphicsSystem::swap_count() const noexcept {
  return impl_->swap_count.load(std::memory_order_acquire);
}

std::uint64_t Metal4GraphicsSystem::vblank_count() const noexcept {
  return impl_->vblank_count.load(std::memory_order_acquire);
}

std::string_view Metal4GraphicsSystem::BackendName() const noexcept { return "metal4"; }

void Metal4GraphicsSystem::OnShaderLoad(ShaderType type, std::uint32_t /*guest_addr*/,
                                        std::span<const std::uint32_t> ucode_words) {
  if (!impl_->initialized.load(std::memory_order_acquire) || ucode_words.empty()) {
    return;
  }

  impl_->shader_loads.fetch_add(1U, std::memory_order_relaxed);
  ucode::EmitOptions emit_opts{};
  if (type == ShaderType::kVertex) {
    emit_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
  }
  const ShaderCompileResult compiled =
      impl_->pipeline_cache.GetOrCompileShader(ucode_words, type, emit_opts);
  if (!compiled.ok) {
    XMETAL_LOG_WARN(xmetal::base::LogCategory::kGpu,
                    "Metal4GraphicsSystem::OnShaderLoad failed for {} shader: {}",
                    type == ShaderType::kVertex ? "vertex" : "pixel", compiled.error_message);
    return;
  }

  std::scoped_lock lock(impl_->render_mutex);
  if (type == ShaderType::kVertex) {
    if (impl_->active_vs_hash != compiled.ucode_hash) {
      impl_->active_vs_hash = compiled.ucode_hash;
      impl_->active_vs_uses_memexport = compiled.metadata.uses_memexport;
      impl_->active_vs_texture_mask = BuildTextureSlotMask(compiled.metadata);
      impl_->active_vs_rgb_vfetch_bindings = compiled.rgb_vfetch_bindings;
      impl_->pipeline_dirty = true;
      impl_->state_force_rebind = true;
    }
  } else {
    if (impl_->active_ps_hash != compiled.ucode_hash) {
      impl_->active_ps_hash = compiled.ucode_hash;
      impl_->active_ps_uses_memexport = compiled.metadata.uses_memexport;
      impl_->active_ps_texture_mask = BuildTextureSlotMask(compiled.metadata);
      impl_->active_ps_color_mask =
          (compiled.metadata.color_target_mask != 0U) ? compiled.metadata.color_target_mask : 0x1U;
      impl_->pipeline_dirty = true;
      impl_->state_force_rebind = true;
    }
  }
}

void Metal4GraphicsSystem::OnDraw(const DrawCallInfo& info) {
  if (!impl_->initialized.load(std::memory_order_acquire) || info.index_count == 0U ||
      impl_->command_processor == nullptr) {
    return;
  }

  const bool needs_prim_conv = PrimitiveNeedsConversion(info.primitive_type);
  const PrimitiveType target_prim_type =
      needs_prim_conv ? ConvertedPrimitiveType(info.primitive_type) : info.primitive_type;
  bool prim_supported = false;
  const MTLPrimitiveType mtl_prim = MapPrimitiveType(target_prim_type, &prim_supported);
  if (!prim_supported) {
    return;
  }

  std::scoped_lock lock(impl_->render_mutex);
  if (impl_->active_vs_hash == 0U) {
    return;
  }

  RegisterFile& regs = impl_->command_processor->register_file();
  const EdramMode edram_mode = regs.rb_mode_control().edram_mode();
  const bool raster_enabled = (edram_mode != EdramMode::kNop) && (impl_->active_ps_hash != 0U);
  if (raster_enabled && impl_->active_ps_hash == 0U) {
    return;
  }

  // Resolve and GPU-untile any dirty texture cache bindings BEFORE opening/continuing render pass.
  if ((impl_->active_vs_texture_mask | impl_->active_ps_texture_mask) != 0U) {
    impl_->BindTexturesBeforeRenderPassLocked(regs);
  }

  if (!impl_->EnsureRenderEncoderLocked(regs)) {
    return;
  }

  const std::uint32_t dirty_flags = regs.ConsumeDirtyFlags();

  // Check if pipeline lookup is needed (skipped entirely on steady-state draw hot path!).
  const std::uint64_t spec_gen = impl_->pipeline_cache.SpecializationGeneration();
  const bool blend_or_rt_dirty =
      (dirty_flags & (static_cast<std::uint32_t>(RegisterDirtyFlag::kBlend) |
                      static_cast<std::uint32_t>(RegisterDirtyFlag::kRenderTargets))) != 0U;

  if (impl_->pipeline_dirty || impl_->last_bound_pso == nil || blend_or_rt_dirty ||
      spec_gen != impl_->last_seen_spec_gen) {
    RenderPipelineKey key{};
    key.vs_hash = impl_->active_vs_hash;
    key.ps_hash = raster_enabled ? impl_->active_ps_hash : 0U;
    key.color_target_mask = raster_enabled ? impl_->active_ps_color_mask : 0U;
    key.sample_count = impl_->active_edram_pass.sample_count;
    key.rasterization_enabled = raster_enabled;

    const RbColorMask cmask = regs.rb_color_mask();
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      const RbColorInfo ci = regs.rb_color_info(i);
      const RbBlendControl bc = regs.rb_blend_control(i);
      const std::uint8_t wm = cmask.write_mask(i);
      // Xenos reset default for RB_BLENDCONTROL is blend-disabled (src=One, dst=Zero, op=Add).
      // RegisterFile zeroes registers on reset (raw == 0), which decodes as Zero/Zero unless
      // treated as default disabled blend.
      const bool has_explicit_blend = (bc.raw != 0U);
      key.attachments[i] = ColorAttachmentBlendKey{
          .format = ci.color_format(),
          .edram_blend_mode = MapXenosColorFormatToEdramBlendMode(ci.color_format()),
          .blend_enabled = has_explicit_blend ? bc.IsBlendEnabled() : false,
          .src_rgb = has_explicit_blend ? bc.color_src_blend() : BlendFactor::kOne,
          .dst_rgb = has_explicit_blend ? bc.color_dest_blend() : BlendFactor::kZero,
          .rgb_op = has_explicit_blend ? bc.color_comb_fcn() : BlendOp::kAdd,
          .src_alpha = has_explicit_blend ? bc.alpha_src_blend() : BlendFactor::kOne,
          .dst_alpha = has_explicit_blend ? bc.alpha_dest_blend() : BlendFactor::kZero,
          .alpha_op = has_explicit_blend ? bc.alpha_comb_fcn() : BlendOp::kAdd,
          .write_mask = (wm != 0U) ? wm : static_cast<std::uint8_t>(0xFU),
      };
    }

    const RenderPipelineLookupResult pso_res = impl_->pipeline_cache.GetOrCreateRenderPipeline(key);
    if (!pso_res.ok) {
      return;
    }

    if (pso_res.pipeline_handle != impl_->last_pipeline_handle || impl_->last_bound_pso == nil) {
      id<MTLRenderPipelineState> pso =
          LookupPipelineStateObject(impl_->pipeline_cache, pso_res.pipeline_handle);
      if (pso == nil) {
        return;
      }
      [impl_->active_render_encoder setRenderPipelineState:pso];
      impl_->last_bound_pso = pso;
      impl_->last_pipeline_handle = pso_res.pipeline_handle;
    }

    impl_->last_pipeline_key = key;
    impl_->last_seen_spec_gen = spec_gen;
    impl_->pipeline_dirty = false;
  }

  // Stamp read-only Metal 4.1 RGB* texture buffers for eligible 3-component vfetch streams.
  if (!impl_->active_vs_rgb_vfetch_bindings.empty() &&
      (impl_->state_force_rebind ||
       (dirty_flags & static_cast<std::uint32_t>(RegisterDirtyFlag::kFetchConstants)) != 0U)) {
    impl_->BindRgbVFetchTextureBuffersLocked(regs);
  }

  // Upload dirty constant banks into the shared ring buffer (zero Obj-C allocations).
  if (!impl_->UploadDirtyConstantsLocked(regs, dirty_flags, info.base_vertex)) {
    // Ring slice exhausted mid-frame: flush and retry in the next frame slot cleanly.
    (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/false);
    if (!impl_->EnsureRenderEncoderLocked(regs)) {
      return;
    }
    regs.MarkAllDirty();
    const std::uint32_t retry_dirty = regs.ConsumeDirtyFlags();
    if (!impl_->active_vs_rgb_vfetch_bindings.empty()) {
      impl_->BindRgbVFetchTextureBuffersLocked(regs);
    }
    if (!impl_->UploadDirtyConstantsLocked(regs, retry_dirty, info.base_vertex)) {
      return;
    }
    id<MTLRenderPipelineState> pso =
        LookupPipelineStateObject(impl_->pipeline_cache, impl_->last_pipeline_handle);
    if (pso == nil) {
      return;
    }
    [impl_->active_render_encoder setRenderPipelineState:pso];
    impl_->last_bound_pso = pso;
    impl_->ApplyDynamicRenderStateLocked(regs, retry_dirty);
  } else if (impl_->state_force_rebind || dirty_flags != 0U || impl_->depth_bounds_dirty) {
    impl_->ApplyDynamicRenderStateLocked(regs, dirty_flags);
  }
  impl_->state_force_rebind = false;

  // Check whether PrimitiveProcessor index rewriting is required (non-Metal topologies or custom
  // primitive restart index).
  const bool reset_enabled = (regs.pa_su_sc_mode_cntl().raw & (1U << 21U)) != 0U;
  const std::uint32_t reset_index = regs.Read(Register::kVgtMultiPrimIbResetIndx);
  const bool needs_custom_reset_rewrite =
      reset_enabled && info.is_indexed() &&
      ((info.index_format == IndexFormat::kInt16 && (reset_index & 0xFFFFU) != 0xFFFFU) ||
       (info.index_format == IndexFormat::kInt32 &&
        reset_index != metal_primitive_restart_index_32));

  if (needs_prim_conv || needs_custom_reset_rewrite) {
    PrimitiveType converted_dst = target_prim_type;
    PrimitiveConversionResult conv{};
    if (info.is_indexed()) {
      const std::size_t elem_bytes = (info.index_format == IndexFormat::kInt32) ? 4U : 2U;
      const std::size_t raw_bytes = static_cast<std::size_t>(info.index_count) * elem_bytes;
      std::span<const std::uint8_t> raw_span{};
      if (info.index_source == IndexSource::kImmediate) {
        raw_span = std::span<const std::uint8_t>(
            reinterpret_cast<const std::uint8_t*>(info.inline_indices.data()),
            std::min(raw_bytes, info.inline_indices.size_bytes()));
      } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
        const std::uint64_t avail =
            xmetal::memory::physical_ram_size -
            static_cast<std::uint64_t>(info.index_buffer_phys_addr &
                                       xmetal::memory::physical_address_mask);
        raw_span = std::span<const std::uint8_t>(
            impl_->memory->TranslatePhysical(info.index_buffer_phys_addr),
            static_cast<std::size_t>(std::min<std::uint64_t>(raw_bytes, avail)));
      }
      conv = ConvertPrimitiveIndices(info.primitive_type, info.index_format, info.index_endian,
                                     raw_span, info.index_count, reset_enabled, reset_index,
                                     impl_->converted_indices_scratch, &converted_dst,
                                     &impl_->rect_records_scratch);
    } else {
      conv = ConvertPrimitiveIndices(
          info.primitive_type, info.index_count, impl_->converted_indices_scratch, &converted_dst,
          static_cast<std::uint32_t>(std::max<std::int32_t>(0, info.base_vertex)),
          &impl_->rect_records_scratch);
    }

    if (conv.output_index_count == 0U || impl_->converted_indices_scratch.empty()) {
      return;
    }

    bool conv_supported = false;
    const MTLPrimitiveType conv_mtl_prim = MapPrimitiveType(converted_dst, &conv_supported);
    if (!conv_supported) {
      return;
    }

    const std::size_t out_bytes = impl_->converted_indices_scratch.size() * sizeof(std::uint32_t);
    const ConstantRingSlice idx_slice = impl_->context.AllocateConstants(out_bytes, 16U);
    if (!idx_slice.valid()) {
      return;
    }
    std::memcpy(idx_slice.cpu_ptr, impl_->converted_indices_scratch.data(), out_bytes);

    [impl_->active_render_encoder
        drawIndexedPrimitives:conv_mtl_prim
                   indexCount:static_cast<NSUInteger>(conv.output_index_count)
                    indexType:MTLIndexTypeUInt32
                  indexBuffer:idx_slice.gpu_address
            indexBufferLength:static_cast<NSUInteger>(out_bytes)
                instanceCount:1
                   baseVertex:info.is_indexed() ? info.base_vertex : 0
                 baseInstance:0];
    impl_->converted_primitive_draws.fetch_add(1U, std::memory_order_relaxed);
    impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
  } else if (info.is_indexed()) {
    const bool is_u32 = (info.index_format == IndexFormat::kInt32);
    const MTLIndexType mtl_idx_type = is_u32 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16;
    const std::size_t elem_bytes = is_u32 ? 4U : 2U;
    const std::size_t total_idx_bytes = static_cast<std::size_t>(info.index_count) * elem_bytes;

    MTLGPUAddress index_gpu_addr = 0U;
    NSUInteger index_buf_len = static_cast<NSUInteger>(total_idx_bytes);

    if (info.index_source == IndexSource::kDma && info.index_endian == Endian::kNone &&
        impl_->context.HasGuestRamBuffer() &&
        static_cast<std::uint64_t>(info.index_buffer_phys_addr) + total_idx_bytes <=
            impl_->context.GuestRamSizeBytes()) {
      // Zero-copy direct GPU address inside 512 MiB UMA guestRAMBuffer!
      index_gpu_addr = impl_->context.GuestRamGpuAddress() + info.index_buffer_phys_addr;
      impl_->indexed_draws_zero_copy.fetch_add(1U, std::memory_order_relaxed);
    } else {
      // Endian-swapped DMA indices or inline immediate indices: stage in constant ring (0 allocs).
      const ConstantRingSlice idx_slice = impl_->context.AllocateConstants(total_idx_bytes, 16U);
      if (!idx_slice.valid()) {
        return;
      }
      if (info.index_source == IndexSource::kImmediate) {
        if (is_u32) {
          auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            const std::uint32_t raw =
                (i < info.inline_indices.size()) ? info.inline_indices[i] : 0U;
            dst[i] = GpuEndianSwap32(raw, info.index_endian);
          }
        } else {
          auto* dst = static_cast<std::uint16_t*>(idx_slice.cpu_ptr);
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            const std::uint32_t word_idx = i / 2U;
            const std::uint32_t raw_word =
                (word_idx < info.inline_indices.size()) ? info.inline_indices[word_idx] : 0U;
            const auto raw16 = static_cast<std::uint16_t>((i & 1U) == 0U ? (raw_word & 0xFFFFU)
                                                                         : (raw_word >> 16U));
            dst[i] = GpuEndianSwap16(raw16, info.index_endian);
          }
        }
      } else if (impl_->memory != nullptr && impl_->memory->IsInitialized()) {
        const std::uint8_t* src = impl_->memory->TranslatePhysical(info.index_buffer_phys_addr);
        if (is_u32) {
          auto* dst = static_cast<std::uint32_t*>(idx_slice.cpu_ptr);
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            std::uint32_t raw = 0U;
            std::memcpy(&raw, src + (static_cast<std::size_t>(i) * 4U), sizeof(raw));
            dst[i] = GpuEndianSwap32(raw, info.index_endian);
          }
        } else {
          auto* dst = static_cast<std::uint16_t*>(idx_slice.cpu_ptr);
          for (std::uint32_t i = 0U; i < info.index_count; ++i) {
            std::uint16_t raw = 0U;
            std::memcpy(&raw, src + (static_cast<std::size_t>(i) * 2U), sizeof(raw));
            dst[i] = GpuEndianSwap16(raw, info.index_endian);
          }
        }
      }
      index_gpu_addr = idx_slice.gpu_address;
      impl_->indexed_draws_staged.fetch_add(1U, std::memory_order_relaxed);
    }

    [impl_->active_render_encoder drawIndexedPrimitives:mtl_prim
                                             indexCount:info.index_count
                                              indexType:mtl_idx_type
                                            indexBuffer:index_gpu_addr
                                      indexBufferLength:index_buf_len
                                          instanceCount:1
                                             baseVertex:info.base_vertex
                                           baseInstance:0];
  } else {
    [impl_->active_render_encoder
        drawPrimitives:mtl_prim
           vertexStart:static_cast<NSUInteger>(std::max<std::int32_t>(0, info.base_vertex))
           vertexCount:info.index_count];
    impl_->non_indexed_draws.fetch_add(1U, std::memory_order_relaxed);
  }

  impl_->barrier_tracker.RecordWrite(ResourceDomain::kRenderTarget, GpuStage::kFragment);
  if (impl_->active_vs_uses_memexport || impl_->active_ps_uses_memexport) {
    impl_->barrier_tracker.RecordWrite(ResourceDomain::kGuestRam,
                                       GpuStage::kVertex | GpuStage::kFragment,
                                       /*resource_aliased=*/true);
  }
  impl_->frame_has_draws = true;
  impl_->color_dirty_for_readback = true;
  impl_->swapped_since_last_draw = false;
  impl_->draws_executed.fetch_add(1U, std::memory_order_relaxed);
}

void Metal4GraphicsSystem::OnResolve(const ResolveInfo& info) {
  impl_->resolves_executed.fetch_add(1U, std::memory_order_relaxed);
  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->initialized.load(std::memory_order_acquire) ||
      !impl_->edram_manager.IsInitialized()) {
    return;
  }

  if (info.is_depth_source()) {
    // Compute depth resolve (Depth32Float_Stencil8 -> D24FS8 20e4 / D24S8 in guestRAMBuffer).
    impl_->EndRenderEncoderLocked();
    if (impl_->context.HasGuestRamBuffer() &&
        info.copy_control.copy_command() != CopyCommand::kNull &&
        impl_->EnsureFrameActiveLocked()) {
      const EdramDepthTransferRequest dreq =
          EdramManager::BuildDepthResolveRequest(info, impl_->rt_width, impl_->rt_height);
      (void)impl_->edram_manager.ResolveDepthToGuestRam(dreq, &impl_->barrier_tracker);
    }
    return;
  }

  // On-chip Tile Shader color resolve straight from Apple Silicon Tile Memory into guestRAMBuffer.
  bool resolved_in_tile = false;
  if (impl_->active_render_encoder != nil && impl_->context.HasGuestRamBuffer() &&
      info.copy_control.copy_command() != CopyCommand::kNull) {
    const EdramColorResolveRequest creq =
        EdramManager::BuildColorResolveRequest(info, impl_->rt_width, impl_->rt_height);
    if (DispatchEdramTileColorResolve(impl_->edram_manager, impl_->active_render_encoder, creq,
                                      &impl_->barrier_tracker)) {
      resolved_in_tile = true;
      // Tile shader replaced the bound render pipeline on the active encoder.
      impl_->last_bound_pso = nil;
    }
  }

  if (info.copy_control.color_clear_enable()) {
    if (!resolved_in_tile) {
      impl_->EndRenderEncoderLocked();
      impl_->frame_cleared_color = false;
    }
  }
}

void Metal4GraphicsSystem::OnMemoryWrite(std::uint32_t /*physical_addr*/, std::uint64_t /*value*/,
                                         bool /*is_64bit*/, Endian /*endian*/) {
  impl_->memory_writes.fetch_add(1U, std::memory_order_relaxed);
  std::scoped_lock lock(impl_->render_mutex);
  // Ensure GPU draws encoded before a PM4_MEM_WRITE / PM4_EVENT_WRITE_EXT fence retire on the GPU
  // before CommandProcessor commits the fence dword into guest physical RAM.
  if (impl_->frame_has_draws || impl_->context.IsFrameActive()) {
    (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
  }
}

void Metal4GraphicsSystem::OnEventWrite(std::uint32_t /*event_type*/) {
  impl_->event_writes.fetch_add(1U, std::memory_order_relaxed);
  std::scoped_lock lock(impl_->render_mutex);
  if (impl_->context.IsInitialized() && !impl_->context.IsFrameActive()) {
    (void)impl_->context.SignalFence();
  }
}

void Metal4GraphicsSystem::OnSwap(std::uint32_t /*frontbuffer_ptr*/, std::uint32_t /*width*/,
                                  std::uint32_t /*height*/) {
  std::scoped_lock lock(impl_->render_mutex);
  (void)impl_->FlushFrameLocked(/*perform_readback=*/true, /*wait_for_gpu=*/false);
  impl_->frame_cleared_color = false;
  impl_->swapped_since_last_draw = true;
  impl_->swaps_committed.fetch_add(1U, std::memory_order_relaxed);
}

void Metal4GraphicsSystem::OnFlushPendingWork() {
  std::scoped_lock lock(impl_->render_mutex);
  (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
}

bool Metal4GraphicsSystem::WaitForFence(std::uint64_t fence_value, std::uint64_t timeout_ns) {
  const std::uint64_t timeout_ms =
      (timeout_ns == 0U) ? 5000U : std::max<std::uint64_t>(1U, timeout_ns / 1000000ULL);
  return impl_->context.WaitForFence(fence_value, timeout_ms);
}

void Metal4GraphicsSystem::OnInterrupt(std::uint32_t cpu_mask) {
  VBlankCallback cb;
  {
    std::scoped_lock lock(impl_->callback_mutex);
    cb = impl_->interrupt_callback;
  }
  if (cb) {
    cb(swap_interrupt_source, cpu_mask);
  }
}

void Metal4GraphicsSystem::OnInvalidateState(std::uint32_t /*state_mask*/) {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->state_force_rebind = true;
  impl_->pipeline_dirty = true;
}

bool Metal4GraphicsSystem::IsInitialized() const noexcept {
  return impl_->initialized.load(std::memory_order_acquire);
}

CommandProcessor* Metal4GraphicsSystem::command_processor() noexcept {
  return impl_->command_processor.get();
}

const CommandProcessor* Metal4GraphicsSystem::command_processor() const noexcept {
  return impl_->command_processor.get();
}

Metal4Context* Metal4GraphicsSystem::context() noexcept { return &impl_->context; }

const Metal4Context* Metal4GraphicsSystem::context() const noexcept { return &impl_->context; }

Metal4BarrierTracker* Metal4GraphicsSystem::barrier_tracker() noexcept {
  return &impl_->barrier_tracker;
}

const Metal4BarrierTracker* Metal4GraphicsSystem::barrier_tracker() const noexcept {
  return &impl_->barrier_tracker;
}

PipelineCache* Metal4GraphicsSystem::pipeline_cache() noexcept { return &impl_->pipeline_cache; }

const PipelineCache* Metal4GraphicsSystem::pipeline_cache() const noexcept {
  return &impl_->pipeline_cache;
}

EdramManager* Metal4GraphicsSystem::edram_manager() noexcept { return &impl_->edram_manager; }

const EdramManager* Metal4GraphicsSystem::edram_manager() const noexcept {
  return &impl_->edram_manager;
}

TextureCache* Metal4GraphicsSystem::texture_cache() noexcept { return &impl_->texture_cache; }

const TextureCache* Metal4GraphicsSystem::texture_cache() const noexcept {
  return &impl_->texture_cache;
}

void Metal4GraphicsSystem::SetDepthBounds(float min_bound, float max_bound) noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->depth_bounds_min = std::clamp(min_bound, 0.0F, 1.0F);
  impl_->depth_bounds_max = std::clamp(std::max(impl_->depth_bounds_min, max_bound), 0.0F, 1.0F);
  impl_->depth_bounds_dirty = true;
}

bool Metal4GraphicsSystem::ResizeRenderTarget(std::uint32_t width, std::uint32_t height) {
  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->context.IsInitialized()) {
    return false;
  }
  if (width == impl_->rt_width && height == impl_->rt_height) {
    return true;
  }
  (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
  impl_->frame_cleared_color = false;
  impl_->color_dirty_for_readback = false;
  return impl_->AllocateRenderTargetsLocked(width, height);
}

std::uint32_t Metal4GraphicsSystem::RenderTargetWidth() const noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  return impl_->rt_width;
}

std::uint32_t Metal4GraphicsSystem::RenderTargetHeight() const noexcept {
  std::scoped_lock lock(impl_->render_mutex);
  return impl_->rt_height;
}

bool Metal4GraphicsSystem::ReadbackLastFrameRGBA8(std::vector<std::uint8_t>* out_rgba,
                                                  std::uint32_t* out_width,
                                                  std::uint32_t* out_height) const {
  if (out_rgba == nullptr) {
    return false;
  }

  std::scoped_lock lock(impl_->render_mutex);
  if (!impl_->has_completed_readback) {
    return false;
  }

  if (!impl_->context.WaitForFence(impl_->last_readback_fence, 5000U)) {
    return false;
  }

  id<MTLBuffer> rb = impl_->readback_buffers[impl_->last_readback_slot];
  if (rb == nil) {
    return false;
  }

  const std::uint32_t w = impl_->last_readback_width;
  const std::uint32_t h = impl_->last_readback_height;
  const std::size_t row_bytes = static_cast<std::size_t>(w) * 4U;
  out_rgba->resize(row_bytes * static_cast<std::size_t>(h));

  const auto* src = static_cast<const std::uint8_t*>([rb contents]);
  for (std::uint32_t y = 0U; y < h; ++y) {
    std::memcpy(out_rgba->data() + (static_cast<std::size_t>(y) * row_bytes),
                src + (static_cast<std::size_t>(y) * impl_->readback_bytes_per_row), row_bytes);
  }

  if (out_width != nullptr) {
    *out_width = w;
  }
  if (out_height != nullptr) {
    *out_height = h;
  }
  return true;
}

void Metal4GraphicsSystem::SetFramePresentCallback(FramePresentCallback callback) {
  std::scoped_lock lock(impl_->callback_mutex);
  impl_->present_callback = std::move(callback);
}

void Metal4GraphicsSystem::ConfigureFrameCapture(std::optional<std::uint64_t> frame_index,
                                                 const std::filesystem::path& output_path) {
  std::scoped_lock lock(impl_->render_mutex);
  impl_->config.capture_frame = frame_index;
  impl_->config.capture_output_path = output_path;
  impl_->context.ConfigureFrameCapture(frame_index, output_path);
}

bool Metal4GraphicsSystem::WaitUntilIdle(std::uint64_t timeout_ms) {
  bool cp_idle = true;
  if (impl_->command_processor != nullptr) {
    if (impl_->command_processor->IsWorkerRunning()) {
      cp_idle = impl_->command_processor->WaitUntilIdle(timeout_ms);
    } else {
      (void)impl_->command_processor->ProcessRingBufferOnce();
    }
  }
  {
    std::scoped_lock lock(impl_->render_mutex);
    if (impl_->context.IsFrameActive()) {
      (void)impl_->FlushFrameLocked(/*perform_readback=*/false, /*wait_for_gpu=*/true);
    } else {
      impl_->context.WaitForIdle(timeout_ms);
    }
  }
  return cp_idle;
}

Metal4GraphicsStats Metal4GraphicsSystem::Stats() const noexcept {
  Metal4GraphicsStats stats{};
  stats.draws_executed = impl_->draws_executed.load(std::memory_order_relaxed);
  stats.indexed_draws_zero_copy = impl_->indexed_draws_zero_copy.load(std::memory_order_relaxed);
  stats.indexed_draws_staged = impl_->indexed_draws_staged.load(std::memory_order_relaxed);
  stats.non_indexed_draws = impl_->non_indexed_draws.load(std::memory_order_relaxed);
  stats.converted_primitive_draws =
      impl_->converted_primitive_draws.load(std::memory_order_relaxed);
  stats.rgb_vfetch_views_stamped = impl_->rgb_vfetch_views_stamped.load(std::memory_order_relaxed);
  stats.resolves_executed = impl_->resolves_executed.load(std::memory_order_relaxed);
  stats.swaps_committed = impl_->swaps_committed.load(std::memory_order_relaxed);
  stats.memory_writes = impl_->memory_writes.load(std::memory_order_relaxed);
  stats.event_writes = impl_->event_writes.load(std::memory_order_relaxed);
  stats.shader_loads = impl_->shader_loads.load(std::memory_order_relaxed);
  stats.context = impl_->context.Stats();
  stats.barriers = impl_->barrier_tracker.Stats();
  stats.pipelines = impl_->pipeline_cache.Stats();
  stats.edram = impl_->edram_manager.Stats();
  stats.textures = impl_->texture_cache.Stats();
  return stats;
}

std::string_view ModuleName() noexcept {
  (void)xmetal::memory::ModuleName();
  (void)xmetal::gpu::ucode::ModuleName();
  return "xmetal-gpu-metal4";
}

}  // namespace xmetal::gpu::metal4
