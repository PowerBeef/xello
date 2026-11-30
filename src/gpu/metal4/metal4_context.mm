// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/metal4/metal4_context.h"

#include "metal4_internal.h"
#include "xmetal/base/bit_ops.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/profiling.h"
#include "xmetal/memory/memory.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <system_error>

namespace xmetal::gpu::metal4 {

namespace {

constexpr std::size_t k_min_constant_ring_bytes = 3ULL * 256ULL * 1024ULL;
constexpr std::size_t k_constant_ring_alignment = 256U;

[[nodiscard]] bool LibraryContainsAllFunctions(id<MTLLibrary> lib,
                                               NSArray<NSString*>* required_functions) {
  if (lib == nil) {
    return false;
  }
  if (required_functions == nil || required_functions.count == 0) {
    return true;
  }
  NSSet<NSString*>* available = [NSSet setWithArray:lib.functionNames];
  for (NSString* name in required_functions) {
    if (![available containsObject:name]) {
      return false;
    }
  }
  return true;
}

[[nodiscard]] std::filesystem::path LocateBuiltinMetalShaderPath(
    std::string_view relative_metal_path) {
  namespace fs = std::filesystem;
  std::error_code ec;
  const fs::path rel(relative_metal_path);

  const fs::path direct = fs::path("shaders") / rel;
  if (fs::is_regular_file(direct, ec)) {
    return direct;
  }

#if defined(XMETAL_SHADERS_DIR)
  const fs::path build_dir = fs::path(XMETAL_SHADERS_DIR) / rel;
  if (fs::is_regular_file(build_dir, ec)) {
    return build_dir;
  }
#endif

  fs::path cursor = fs::current_path(ec);
  for (int depth = 0; !ec && depth < 6 && !cursor.empty(); ++depth) {
    const fs::path candidate = cursor / "shaders" / rel;
    if (fs::is_regular_file(candidate, ec)) {
      return candidate;
    }
    const fs::path parent = cursor.parent_path();
    if (parent == cursor) {
      break;
    }
    cursor = parent;
  }
  return {};
}

}  // namespace

MTLCompileOptions* MakeMsl41CompileOptions() {
  MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
  opts.languageVersion = MTLLanguageVersion4_1;
  opts.mathMode = MTLMathModeSafe;
  opts.floatingPointConversionRoundingMode = MTLFloatingPointConversionRoundingModeToNearestEven;
  opts.preserveInvariance = YES;
  return opts;
}

MTLPixelFormat MapXenosColorRenderTargetFormat(ColorRenderTargetFormat fmt) noexcept {
  switch (fmt) {
    case ColorRenderTargetFormat::k_8_8_8_8:
      return MTLPixelFormatRGBA8Unorm;
    case ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
      return MTLPixelFormatRGBA16Float;
    case ColorRenderTargetFormat::k_2_10_10_10:
      return MTLPixelFormatRGB10A2Unorm;
    case ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
    case ColorRenderTargetFormat::k_16_16_16_16:
    case ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
    case ColorRenderTargetFormat::k_2_10_10_10_AS_16_16_16_16:
    case ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
      return MTLPixelFormatRGBA16Float;
    case ColorRenderTargetFormat::k_16_16:
    case ColorRenderTargetFormat::k_16_16_FLOAT:
      return MTLPixelFormatRG16Float;
    case ColorRenderTargetFormat::k_32_FLOAT:
      return MTLPixelFormatR32Float;
    case ColorRenderTargetFormat::k_32_32_FLOAT:
      return MTLPixelFormatRG32Float;
  }
  return MTLPixelFormatRGBA8Unorm;
}

ucode::EdramBlendMode MapXenosColorFormatToEdramBlendMode(ColorRenderTargetFormat fmt) noexcept {
  switch (fmt) {
    case ColorRenderTargetFormat::k_2_10_10_10_FLOAT:
    case ColorRenderTargetFormat::k_2_10_10_10_FLOAT_AS_16_16_16_16:
      return ucode::EdramBlendMode::k7e3ClampQuantize;
    case ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
      return ucode::EdramBlendMode::kPwlGamma;
    case ColorRenderTargetFormat::k_16_16:
    case ColorRenderTargetFormat::k_16_16_16_16:
      return ucode::EdramBlendMode::k16Expand;
    default:
      return ucode::EdramBlendMode::kNone;
  }
}

id<MTLLibrary> LoadBuiltinMetalLibrary(id<MTLDevice> device, id<MTL4Compiler> compiler,
                                       std::string_view relative_metal_path,
                                       NSArray<NSString*>* required_functions,
                                       std::string* error_out) {
  if (device == nil) {
    if (error_out != nullptr) {
      *error_out = "MTLDevice is nil";
    }
    return nil;
  }

  @autoreleasepool {
    // 1. Prefer precompiled XMetalShaders.metallib when bundled in X-Metal.app / XMetalAppTests.
    NSBundle* main_bundle = [NSBundle mainBundle];
    if (main_bundle != nil) {
      NSURL* metallib_url = [main_bundle URLForResource:@"XMetalShaders" withExtension:@"metallib"];
      if (metallib_url != nil) {
        NSError* lib_err = nil;
        id<MTLLibrary> bundled = [device newLibraryWithURL:metallib_url error:&lib_err];
        if (LibraryContainsAllFunctions(bundled, required_functions)) {
          return bundled;
        }
      }
    }

    id<MTLLibrary> default_lib = [device newDefaultLibrary];
    if (LibraryContainsAllFunctions(default_lib, required_functions)) {
      return default_lib;
    }

    // 2. Runtime MTL4Compiler fallback for headless xmetal-cli / xmetal-tests.
    if (compiler == nil) {
      if (error_out != nullptr) {
        *error_out = "MTL4Compiler is nil and XMetalShaders.metallib was not found";
      }
      return nil;
    }

    const std::filesystem::path shader_path = LocateBuiltinMetalShaderPath(relative_metal_path);
    if (shader_path.empty()) {
      if (error_out != nullptr) {
        *error_out = "Could not locate built-in shader source: " + std::string(relative_metal_path);
      }
      return nil;
    }

    std::ifstream in(shader_path, std::ios::in | std::ios::binary);
    if (!in.is_open()) {
      if (error_out != nullptr) {
        *error_out = "Failed to open shader source: " + shader_path.string();
      }
      return nil;
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string source = ss.str();

    MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
    lib_desc.source = [[NSString alloc] initWithBytes:source.data()
                                               length:source.size()
                                             encoding:NSUTF8StringEncoding];
    lib_desc.options = MakeMsl41CompileOptions();
    lib_desc.name = [[NSString alloc] initWithBytes:relative_metal_path.data()
                                             length:relative_metal_path.size()
                                           encoding:NSUTF8StringEncoding];
    NSError* compile_err = nil;
    id<MTLLibrary> compiled = [compiler newLibraryWithDescriptor:lib_desc error:&compile_err];
    if (compiled == nil) {
      if (error_out != nullptr) {
        *error_out = (compile_err != nil && compile_err.localizedDescription != nil)
                         ? std::string([compile_err.localizedDescription UTF8String])
                         : ("MTL4Compiler failed for " + shader_path.string());
      }
      return nil;
    }

    if (!LibraryContainsAllFunctions(compiled, required_functions)) {
      if (error_out != nullptr) {
        *error_out = "Compiled library is missing required entry points: " + shader_path.string();
      }
      return nil;
    }
    return compiled;
  }
}

std::uint32_t Metal4Context::Impl::AllocatePersistentViewSlot() {
  std::scoped_lock lock(view_pool_mutex);
  if (!persistent_view_free_list.empty()) {
    const std::uint32_t slot = persistent_view_free_list.back();
    persistent_view_free_list.pop_back();
    return slot;
  }
  if (persistent_view_next < persistent_view_limit) {
    return persistent_view_next++;
  }
  return 0U;
}

void Metal4Context::Impl::FreePersistentViewSlot(std::uint32_t slot) {
  if (slot < persistent_view_base || slot >= persistent_view_limit) {
    return;
  }
  std::scoped_lock lock(view_pool_mutex);
  persistent_view_free_list.push_back(slot);
}

std::uint32_t Metal4Context::Impl::AllocateTransientViewSlot() noexcept {
  if (transient_view_slot_capacity == 0U ||
      transient_view_slot_offset >= transient_view_slot_capacity) {
    return 0U;
  }
  const std::uint32_t slot = transient_view_base +
                             (current_frame_slot * transient_view_slot_capacity) +
                             transient_view_slot_offset;
  ++transient_view_slot_offset;
  return slot;
}

bool Metal4Context::Impl::AddResidentAllocation(id<MTLAllocation> allocation) {
  if (residency_set == nil || allocation == nil) {
    return false;
  }
  std::scoped_lock lock(residency_mutex);
  [residency_set addAllocation:allocation];
  [residency_set commit];
  stats.resident_allocations = static_cast<std::uint64_t>(residency_set.allocationCount);
  return true;
}

void Metal4Context::Impl::RemoveResidentAllocation(id<MTLAllocation> allocation) {
  if (residency_set == nil || allocation == nil) {
    return;
  }
  std::scoped_lock lock(residency_mutex);
  if ([residency_set containsAllocation:allocation]) {
    [residency_set removeAllocation:allocation];
    [residency_set commit];
    stats.resident_allocations = static_cast<std::uint64_t>(residency_set.allocationCount);
  }
}

id<MTL4CommandBuffer> Metal4Context::Impl::ActiveCommandBuffer() const noexcept {
  return frame_active ? command_buffers[current_frame_slot] : nil;
}

id<MTL4CommandAllocator> Metal4Context::Impl::ActiveAllocator() const noexcept {
  return frame_active ? allocators[current_frame_slot] : nil;
}

Metal4HardwareCapabilities ProbeMetal4Capabilities() noexcept {
  Metal4HardwareCapabilities caps{};
  @autoreleasepool {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device != nil) {
      caps.has_device = true;
      caps.supports_apple9 = [device supportsFamily:MTLGPUFamilyApple9] == YES;
      caps.supports_apple10 = [device supportsFamily:MTLGPUFamilyApple10] == YES;
      caps.supports_apple11 = [device supportsFamily:MTLGPUFamilyApple11] == YES;
      caps.supports_metal4 = [device supportsFamily:MTLGPUFamilyMetal4] == YES;
      caps.supports_metalfx4 = [MTLFXSpatialScalerDescriptor supportsMetal4FX:device] == YES;
      caps.supports_bc_compression = [device supportsBCTextureCompression] == YES;
      caps.recommended_max_working_set_bytes =
          static_cast<std::uint64_t>(device.recommendedMaxWorkingSetSize);
      const char* utf8_name = [[device name] UTF8String];
      if (utf8_name != nullptr) {
        caps.device_name = utf8_name;
      }
    }
  }
  return caps;
}

Metal4Context::Metal4Context() : impl_(std::make_unique<Impl>()) {}

Metal4Context::~Metal4Context() { Shutdown(); }

bool Metal4Context::Initialize(xmetal::memory::Memory* memory, const Metal4ContextConfig& config) {
  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kGpu, "metal4_context_initialize");

  if (impl_->initialized) {
    Shutdown();
  }

  @autoreleasepool {
    impl_->config = config;
    impl_->capabilities = ProbeMetal4Capabilities();

    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (device == nil) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "Metal4Context: MTLCreateSystemDefaultDevice() returned nil");
      return false;
    }

    // ADR-3 hard hardware floor: Apple M3+ (MTLGPUFamilyApple9) + Metal 4 (MTLGPUFamilyMetal4).
    const bool supports_apple9 = [device supportsFamily:MTLGPUFamilyApple9] == YES;
    const bool supports_metal4 = [device supportsFamily:MTLGPUFamilyMetal4] == YES;
    if (!supports_apple9 || !supports_metal4) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "Metal4Context: GPU '{}' violates hard floor (Apple9={}, Metal4={})",
                       impl_->capabilities.device_name, supports_apple9, supports_metal4);
      return false;
    }

    device.shouldMaximizeConcurrentCompilation = YES;
    impl_->device = device;

    const auto fail_init = [&](std::string_view step, NSError* err) -> bool {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu, "Metal4Context: {} failed: {}", step,
                       err != nil ? [[err localizedDescription] UTF8String] : "nil");
      Shutdown();
      return false;
    };

    NSError* error = nil;

    // 1. Create MTL4CommandQueue.
    MTL4CommandQueueDescriptor* queue_desc = [[MTL4CommandQueueDescriptor alloc] init];
    queue_desc.label = @"XMetal-MTL4CommandQueue";
    impl_->command_queue = [device newMTL4CommandQueueWithDescriptor:queue_desc error:&error];
    if (impl_->command_queue == nil) {
      return fail_init("newMTL4CommandQueueWithDescriptor", error);
    }

    // 2. Create triple-buffered MTL4CommandAllocator ring and reusable MTL4CommandBuffers.
    for (std::uint32_t i = 0U; i < max_frames_in_flight; ++i) {
      MTL4CommandAllocatorDescriptor* alloc_desc = [[MTL4CommandAllocatorDescriptor alloc] init];
      alloc_desc.label = [NSString stringWithFormat:@"XMetal-Allocator-%u", i];
      error = nil;
      impl_->allocators[i] = [device newCommandAllocatorWithDescriptor:alloc_desc error:&error];
      if (impl_->allocators[i] == nil) {
        return fail_init("newCommandAllocatorWithDescriptor", error);
      }
      impl_->command_buffers[i] = [device newCommandBuffer];
      if (impl_->command_buffers[i] == nil) {
        return fail_init("newCommandBuffer", nil);
      }
      impl_->command_buffers[i].label = [NSString stringWithFormat:@"XMetal-CmdBuf-%u", i];
      impl_->slot_fences[i] = 0U;
    }

    // 3. Create MTLSharedEvent for frame allocator retirement & GPU->CPU fences.
    impl_->shared_event = [device newSharedEvent];
    if (impl_->shared_event == nil) {
      return fail_init("newSharedEvent", nil);
    }
    impl_->shared_event.label = @"XMetal-GPUFenceEvent";
    impl_->shared_event.signaledValue = 0U;
    impl_->next_fence_value.store(1U, std::memory_order_relaxed);
    impl_->last_submitted_fence.store(0U, std::memory_order_relaxed);

    // 4. Zero-Copy Guest RAM Bridge: wrap permanently-RW 512 MiB physical RAM in ONE MTLBuffer.
    if (memory != nullptr && memory->IsInitialized()) {
      void* backing = memory->physical_ram_backing_rw();
      if (backing == nullptr) {
        return fail_init("physical_ram_backing_rw", nil);
      }
      const MTLResourceOptions ram_opts =
          MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
      impl_->guest_ram_buffer = [device newBufferWithBytesNoCopy:backing
                                                          length:xmetal::memory::physical_ram_size
                                                         options:ram_opts
                                                     deallocator:nil];
      if (impl_->guest_ram_buffer == nil) {
        return fail_init("newBufferWithBytesNoCopy(512MiB)", nil);
      }
      impl_->guest_ram_buffer.label = @"XMetal-GuestPhysicalRAM-512MiB";
      impl_->guest_ram_gpu_address = static_cast<std::uint64_t>(impl_->guest_ram_buffer.gpuAddress);
      impl_->guest_ram_size_bytes = xmetal::memory::physical_ram_size;
      impl_->guest_ram_cpu_ptr = backing;
    }

    // 5. Shared constant/index staging ring buffer (default 16 MiB, sliced across 3 frame slots).
    const std::size_t total_ring_bytes = xmetal::base::AlignUp(
        std::max(config.constant_ring_bytes, k_min_constant_ring_bytes),
        static_cast<std::size_t>(max_frames_in_flight) * k_constant_ring_alignment);
    const MTLResourceOptions ring_opts =
        MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked;
    impl_->constant_ring_buffer = [device newBufferWithLength:total_ring_bytes options:ring_opts];
    if (impl_->constant_ring_buffer == nil) {
      return fail_init("newBufferWithLength(constantRing)", nil);
    }
    impl_->constant_ring_buffer.label = @"XMetal-ConstantRingBuffer";
    impl_->constant_ring_cpu_base =
        static_cast<std::uint8_t*>([impl_->constant_ring_buffer contents]);
    impl_->constant_ring_gpu_base =
        static_cast<std::uint64_t>(impl_->constant_ring_buffer.gpuAddress);
    impl_->constant_ring_slot_size =
        (total_ring_bytes / max_frames_in_flight) & ~(k_constant_ring_alignment - 1U);
    impl_->constant_ring_slot_offset = 0U;

    // 6. Create MTLTextureViewPool + fallback 1x1 white texture + argument-buffer sampler.
    const std::uint32_t pool_capacity =
        std::max<std::uint32_t>(config.texture_view_pool_capacity, 256U);
    MTLResourceViewPoolDescriptor* pool_desc = [[MTLResourceViewPoolDescriptor alloc] init];
    pool_desc.resourceViewCount = pool_capacity;
    pool_desc.label = @"XMetal-TextureViewPool";
    error = nil;
    impl_->texture_view_pool = [device newTextureViewPoolWithDescriptor:pool_desc error:&error];
    if (impl_->texture_view_pool == nil) {
      return fail_init("newTextureViewPoolWithDescriptor", error);
    }
    impl_->texture_view_pool_capacity = pool_capacity;
    impl_->texture_view_pool_base_id = impl_->texture_view_pool.baseResourceID;

    // Partition view pool: slot 0 = fallback, half = persistent cache, half = 3x transient frames.
    const std::uint32_t usable_slots = pool_capacity - 1U;
    const std::uint32_t persistent_count = std::max<std::uint32_t>(usable_slots / 2U, 64U);
    impl_->persistent_view_base = 1U;
    impl_->persistent_view_limit = std::min(pool_capacity, 1U + persistent_count);
    impl_->persistent_view_next = impl_->persistent_view_base;
    impl_->persistent_view_free_list.clear();
    impl_->transient_view_base = impl_->persistent_view_limit;
    const std::uint32_t transient_total = (pool_capacity > impl_->transient_view_base)
                                              ? (pool_capacity - impl_->transient_view_base)
                                              : 0U;
    impl_->transient_view_slot_capacity = transient_total / max_frames_in_flight;
    impl_->transient_view_slot_offset = 0U;

    MTLTextureDescriptor* fb_tex_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:1
                                                          height:1
                                                       mipmapped:NO];
    fb_tex_desc.storageMode = MTLStorageModeShared;
    fb_tex_desc.hazardTrackingMode = MTLHazardTrackingModeUntracked;
    fb_tex_desc.usage = MTLTextureUsageShaderRead;
    impl_->fallback_texture = [device newTextureWithDescriptor:fb_tex_desc];
    if (impl_->fallback_texture == nil) {
      return fail_init("newTextureWithDescriptor(fallback)", nil);
    }
    impl_->fallback_texture.label = @"XMetal-Fallback1x1Texture";
    const std::uint8_t white_pixel[4] = {0xFFU, 0xFFU, 0xFFU, 0xFFU};
    [impl_->fallback_texture replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                               mipmapLevel:0
                                 withBytes:white_pixel
                               bytesPerRow:4];
    impl_->fallback_texture_view_id =
        [impl_->texture_view_pool setTextureView:impl_->fallback_texture atIndex:0];

    MTLSamplerDescriptor* smp_desc = [[MTLSamplerDescriptor alloc] init];
    smp_desc.minFilter = MTLSamplerMinMagFilterLinear;
    smp_desc.magFilter = MTLSamplerMinMagFilterLinear;
    smp_desc.mipFilter = MTLSamplerMipFilterNotMipmapped;
    smp_desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    smp_desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    smp_desc.rAddressMode = MTLSamplerAddressModeClampToEdge;
    smp_desc.supportArgumentBuffers = YES;
    smp_desc.label = @"XMetal-DefaultSampler";
    impl_->default_sampler = [device newSamplerStateWithDescriptor:smp_desc];
    if (impl_->default_sampler == nil) {
      return fail_init("newSamplerStateWithDescriptor", nil);
    }
    impl_->default_sampler_id = impl_->default_sampler.gpuResourceID;

    // 7. Create persistent MTLResidencySet and attach ONCE to MTL4CommandQueue.
    MTLResidencySetDescriptor* rs_desc = [[MTLResidencySetDescriptor alloc] init];
    rs_desc.label = @"XMetal-PersistentResidencySet";
    rs_desc.initialCapacity = 256;
    error = nil;
    impl_->residency_set = [device newResidencySetWithDescriptor:rs_desc error:&error];
    if (impl_->residency_set == nil) {
      return fail_init("newResidencySetWithDescriptor", error);
    }
    if (impl_->guest_ram_buffer != nil) {
      [impl_->residency_set addAllocation:impl_->guest_ram_buffer];
    }
    [impl_->residency_set addAllocation:impl_->constant_ring_buffer];
    [impl_->residency_set addAllocation:impl_->fallback_texture];
    [impl_->residency_set commit];
    [impl_->residency_set requestResidency];
    [impl_->command_queue addResidencySet:impl_->residency_set];
    impl_->stats.resident_allocations =
        static_cast<std::uint64_t>(impl_->residency_set.allocationCount);

    // 8. Create reusable MTL4ArgumentTables (vertex, fragment, compute).
    const auto make_arg_table = [&](NSString* label) -> id<MTL4ArgumentTable> {
      MTL4ArgumentTableDescriptor* td = [[MTL4ArgumentTableDescriptor alloc] init];
      td.maxBufferBindCount = std::min<NSUInteger>(config.max_buffer_bindings, 31U);
      td.maxTextureBindCount = std::min<NSUInteger>(config.max_texture_bindings, 128U);
      td.maxSamplerStateBindCount = std::min<NSUInteger>(config.max_sampler_bindings, 16U);
      td.initializeBindings = YES;
      td.supportAttributeStrides = YES;
      td.label = label;
      NSError* td_err = nil;
      id<MTL4ArgumentTable> table = [device newArgumentTableWithDescriptor:td error:&td_err];
      if (table == nil) {
        return nil;
      }
      if (impl_->guest_ram_gpu_address != 0U) {
        [table setAddress:impl_->guest_ram_gpu_address atIndex:3];
      }
      const NSUInteger tex_init = std::min<NSUInteger>(td.maxTextureBindCount, 32U);
      for (NSUInteger t = 0U; t < tex_init; ++t) {
        [table setTexture:impl_->fallback_texture_view_id atIndex:t];
      }
      for (NSUInteger s = 0U; s < td.maxSamplerStateBindCount; ++s) {
        [table setSamplerState:impl_->default_sampler_id atIndex:s];
      }
      return table;
    };

    impl_->vertex_argument_table = make_arg_table(@"XMetal-VertexArgTable");
    impl_->fragment_argument_table = make_arg_table(@"XMetal-FragmentArgTable");
    impl_->compute_argument_table = make_arg_table(@"XMetal-ComputeArgTable");

    MTL4ArgumentTableDescriptor* tile_td = [[MTL4ArgumentTableDescriptor alloc] init];
    tile_td.maxBufferBindCount = 8U;
    tile_td.maxTextureBindCount = 0U;
    tile_td.maxSamplerStateBindCount = 0U;
    tile_td.initializeBindings = YES;
    tile_td.label = @"XMetal-TileArgTable";
    error = nil;
    impl_->tile_argument_table = [device newArgumentTableWithDescriptor:tile_td error:&error];
    if (impl_->tile_argument_table != nil && impl_->guest_ram_gpu_address != 0U) {
      [impl_->tile_argument_table setAddress:impl_->guest_ram_gpu_address atIndex:1];
    }

    if (impl_->vertex_argument_table == nil || impl_->fragment_argument_table == nil ||
        impl_->compute_argument_table == nil || impl_->tile_argument_table == nil) {
      return fail_init("newArgumentTableWithDescriptor", error);
    }

    // 9. Create optional MTLCaptureScope label for Xcode GPU Frame Capture discovery.
    MTLCaptureManager* cap_mgr = [MTLCaptureManager sharedCaptureManager];
    if (cap_mgr != nil) {
      impl_->capture_scope = [cap_mgr newCaptureScopeWithDevice:device];
      impl_->capture_scope.label = @"XMetal-FrameCaptureScope";
    }

    impl_->current_frame_slot = 0U;
    impl_->frame_active = false;
    impl_->frame_counter = 0U;
    impl_->capture_active = false;
    impl_->capture_triggered_for_current_frame = false;
    impl_->initialized = true;

    XMETAL_LOG_INFO(xmetal::base::LogCategory::kGpu,
                    "Metal4Context initialized on '{}' (Apple9={} Apple10={} Apple11={} Metal4={} "
                    "guestRAM={} MiB constRing={} MiB viewPool={} residency={})",
                    impl_->capabilities.device_name, impl_->capabilities.supports_apple9,
                    impl_->capabilities.supports_apple10, impl_->capabilities.supports_apple11,
                    impl_->capabilities.supports_metal4,
                    impl_->guest_ram_size_bytes / (1024ULL * 1024ULL),
                    total_ring_bytes / (1024ULL * 1024ULL), impl_->texture_view_pool_capacity,
                    impl_->stats.resident_allocations);
    return true;
  }
}

void Metal4Context::Shutdown() {
  if (!impl_) {
    return;
  }

  @autoreleasepool {
    if (impl_->capture_active) {
      EndGpuTraceCapture();
    }

    if (impl_->frame_active && impl_->command_buffers[impl_->current_frame_slot] != nil) {
      [impl_->command_buffers[impl_->current_frame_slot] endCommandBuffer];
      impl_->frame_active = false;
    }

    if (impl_->initialized) {
      WaitForIdle(5000U);
    }

    if (impl_->command_queue != nil && impl_->residency_set != nil) {
      [impl_->command_queue removeResidencySet:impl_->residency_set];
    }
    if (impl_->residency_set != nil) {
      [impl_->residency_set endResidency];
      [impl_->residency_set removeAllAllocations];
      [impl_->residency_set commit];
      impl_->residency_set = nil;
    }

    impl_->capture_scope = nil;
    impl_->vertex_argument_table = nil;
    impl_->fragment_argument_table = nil;
    impl_->compute_argument_table = nil;
    impl_->tile_argument_table = nil;
    impl_->default_sampler = nil;
    impl_->fallback_texture = nil;
    impl_->texture_view_pool = nil;
    impl_->persistent_view_free_list.clear();
    impl_->persistent_view_base = 1U;
    impl_->persistent_view_limit = 1U;
    impl_->persistent_view_next = 1U;
    impl_->transient_view_base = 1U;
    impl_->transient_view_slot_capacity = 0U;
    impl_->transient_view_slot_offset = 0U;
    impl_->constant_ring_buffer = nil;
    impl_->constant_ring_cpu_base = nullptr;
    impl_->constant_ring_gpu_base = 0U;
    impl_->constant_ring_slot_size = 0U;
    impl_->constant_ring_slot_offset = 0U;
    impl_->guest_ram_buffer = nil;
    impl_->guest_ram_gpu_address = 0U;
    impl_->guest_ram_size_bytes = 0U;
    impl_->guest_ram_cpu_ptr = nullptr;
    impl_->shared_event = nil;
    for (std::uint32_t i = 0U; i < max_frames_in_flight; ++i) {
      impl_->command_buffers[i] = nil;
      impl_->allocators[i] = nil;
      impl_->slot_fences[i] = 0U;
    }
    impl_->command_queue = nil;
    impl_->device = nil;
    impl_->initialized = false;
    impl_->frame_active = false;
    impl_->current_frame_slot = 0U;
    impl_->texture_view_pool_capacity = 0U;
  }
}

bool Metal4Context::IsInitialized() const noexcept { return impl_->initialized; }

const Metal4HardwareCapabilities& Metal4Context::Capabilities() const noexcept {
  return impl_->capabilities;
}

const Metal4ContextConfig& Metal4Context::Config() const noexcept { return impl_->config; }

bool Metal4Context::HasGuestRamBuffer() const noexcept { return impl_->guest_ram_buffer != nil; }

std::uint64_t Metal4Context::GuestRamGpuAddress() const noexcept {
  return impl_->guest_ram_gpu_address;
}

std::size_t Metal4Context::GuestRamSizeBytes() const noexcept {
  return impl_->guest_ram_size_bytes;
}

const void* Metal4Context::GuestRamCpuPointer() const noexcept { return impl_->guest_ram_cpu_ptr; }

bool Metal4Context::BeginFrame(std::uint64_t wait_timeout_ms) {
  if (!impl_->initialized || impl_->frame_active) {
    return false;
  }

  const std::uint32_t slot = impl_->current_frame_slot;
  const std::uint64_t prev_fence = impl_->slot_fences[slot];
  if (prev_fence > 0U) {
    if (!WaitForFence(prev_fence, wait_timeout_ms)) {
      XMETAL_LOG_WARN(xmetal::base::LogCategory::kGpu,
                      "Metal4Context::BeginFrame timed out waiting for slot {} fence {}", slot,
                      prev_fence);
      return false;
    }
    [impl_->allocators[slot] reset];
    ++impl_->stats.allocator_resets;
  }

  // Trigger programmatic GPU frame capture before beginning the command buffer for target frame.
  impl_->capture_triggered_for_current_frame = false;
  if (impl_->config.capture_frame.has_value() &&
      impl_->frame_counter == *impl_->config.capture_frame && !impl_->capture_active) {
    const std::filesystem::path target_path =
        impl_->config.capture_output_path.empty()
            ? (std::filesystem::path(".local-baselines") /
               ("xmetal_frame_" + std::to_string(impl_->frame_counter) + ".gputrace"))
            : impl_->config.capture_output_path;
    if (BeginGpuTraceCapture(target_path)) {
      impl_->capture_triggered_for_current_frame = true;
    }
  }

  impl_->constant_ring_slot_offset = 0U;
  impl_->transient_view_slot_offset = 0U;
  [impl_->command_buffers[slot] beginCommandBufferWithAllocator:impl_->allocators[slot]];
  impl_->frame_active = true;
  ++impl_->stats.frames_begun;
  return true;
}

std::uint64_t Metal4Context::EndAndCommitFrame() {
  if (!impl_->initialized || !impl_->frame_active) {
    return 0U;
  }

  const std::uint32_t slot = impl_->current_frame_slot;
  id<MTL4CommandBuffer> cmd_buf = impl_->command_buffers[slot];
  [cmd_buf endCommandBuffer];

  id<MTL4CommandBuffer> batch[1] = {cmd_buf};
  [impl_->command_queue commit:batch count:1];
  ++impl_->stats.command_buffers_committed;

  const std::uint64_t fence = SignalFence();
  impl_->slot_fences[slot] = fence;
  impl_->frame_active = false;

  if (impl_->capture_triggered_for_current_frame) {
    EndGpuTraceCapture();
    impl_->capture_triggered_for_current_frame = false;
  }

  impl_->current_frame_slot = (slot + 1U) % max_frames_in_flight;
  ++impl_->frame_counter;
  return fence;
}

bool Metal4Context::IsFrameActive() const noexcept { return impl_->frame_active; }

std::uint32_t Metal4Context::CurrentFrameSlot() const noexcept { return impl_->current_frame_slot; }

ConstantRingSlice Metal4Context::AllocateConstants(std::size_t size_bytes,
                                                   std::size_t alignment) noexcept {
  if (!impl_->initialized || impl_->constant_ring_cpu_base == nullptr || size_bytes == 0U) {
    return ConstantRingSlice{};
  }
  const std::size_t eff_align = std::max<std::size_t>(alignment, 16U);
  const std::size_t aligned_offset =
      xmetal::base::AlignUp(impl_->constant_ring_slot_offset, eff_align);
  if (aligned_offset + size_bytes > impl_->constant_ring_slot_size) {
    return ConstantRingSlice{};
  }

  const std::size_t global_offset =
      (static_cast<std::size_t>(impl_->current_frame_slot) * impl_->constant_ring_slot_size) +
      aligned_offset;
  impl_->constant_ring_slot_offset = aligned_offset + size_bytes;
  ++impl_->stats.constant_ring_allocations;
  impl_->stats.constant_ring_bytes_written += size_bytes;

  return ConstantRingSlice{
      .cpu_ptr = impl_->constant_ring_cpu_base + global_offset,
      .gpu_address = impl_->constant_ring_gpu_base + global_offset,
      .buffer_offset = global_offset,
      .size_bytes = size_bytes,
  };
}

std::size_t Metal4Context::ConstantRingSlotCapacityBytes() const noexcept {
  return impl_->constant_ring_slot_size;
}

std::size_t Metal4Context::ConstantRingSlotUsedBytes() const noexcept {
  return impl_->constant_ring_slot_offset;
}

std::uint64_t Metal4Context::SignalFence() {
  if (!impl_->initialized || impl_->command_queue == nil || impl_->shared_event == nil) {
    return 0U;
  }
  const std::uint64_t fence = impl_->next_fence_value.fetch_add(1U, std::memory_order_acq_rel);
  [impl_->command_queue signalEvent:impl_->shared_event value:fence];
  impl_->last_submitted_fence.store(fence, std::memory_order_release);
  ++impl_->stats.fence_signals;
  return fence;
}

bool Metal4Context::WaitForFence(std::uint64_t fence_value, std::uint64_t timeout_ms) const {
  if (fence_value == 0U) {
    return true;
  }
  if (!impl_->initialized || impl_->shared_event == nil) {
    return false;
  }
  if (impl_->shared_event.signaledValue >= fence_value) {
    return true;
  }
  ++impl_->stats.fence_waits;
  return [impl_->shared_event waitUntilSignaledValue:fence_value timeoutMS:timeout_ms] == YES;
}

std::uint64_t Metal4Context::CompletedFenceValue() const noexcept {
  if (!impl_->initialized || impl_->shared_event == nil) {
    return 0U;
  }
  return static_cast<std::uint64_t>(impl_->shared_event.signaledValue);
}

std::uint64_t Metal4Context::LastSubmittedFenceValue() const noexcept {
  return impl_->last_submitted_fence.load(std::memory_order_acquire);
}

void Metal4Context::WaitForIdle(std::uint64_t timeout_ms) const {
  const std::uint64_t last = LastSubmittedFenceValue();
  if (last > 0U) {
    (void)WaitForFence(last, timeout_ms);
  }
}

void Metal4Context::ConfigureFrameCapture(std::optional<std::uint64_t> frame_index,
                                          const std::filesystem::path& output_path) {
  impl_->config.capture_frame = frame_index;
  impl_->config.capture_output_path = output_path;
}

bool Metal4Context::SupportsGpuTraceCapture() const noexcept {
  @autoreleasepool {
    MTLCaptureManager* mgr = [MTLCaptureManager sharedCaptureManager];
    return mgr != nil && [mgr supportsDestination:MTLCaptureDestinationGPUTraceDocument] == YES;
  }
}

bool Metal4Context::IsCaptureActive() const noexcept { return impl_->capture_active; }

bool Metal4Context::BeginGpuTraceCapture(const std::filesystem::path& output_path) {
  if (!impl_->initialized || impl_->capture_active || output_path.empty()) {
    return false;
  }
  @autoreleasepool {
    MTLCaptureManager* mgr = [MTLCaptureManager sharedCaptureManager];
    if (mgr == nil || [mgr supportsDestination:MTLCaptureDestinationGPUTraceDocument] == NO) {
      XMETAL_LOG_WARN(
          xmetal::base::LogCategory::kGpu,
          "Metal4Context: GPU trace capture unavailable (launch with METAL_CAPTURE_ENABLED=1)");
      return false;
    }

    std::error_code ec;
    if (output_path.has_parent_path()) {
      std::filesystem::create_directories(output_path.parent_path(), ec);
    }
    if (std::filesystem::exists(output_path, ec)) {
      std::filesystem::remove_all(output_path, ec);
    }

    NSString* ns_path = [NSString stringWithUTF8String:output_path.string().c_str()];
    NSURL* url = [NSURL fileURLWithPath:ns_path];

    MTLCaptureDescriptor* desc = [[MTLCaptureDescriptor alloc] init];
    // Capture directly on MTLDevice so macOS 27 GPUToolsCapture captures MTL4CommandQueue cleanly.
    desc.captureObject = impl_->device;
    desc.destination = MTLCaptureDestinationGPUTraceDocument;
    desc.outputURL = url;

    NSError* error = nil;
    if ([mgr startCaptureWithDescriptor:desc error:&error] == NO) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "Metal4Context: startCaptureWithDescriptor failed: {}",
                       error != nil ? [[error localizedDescription] UTF8String] : "unknown");
      return false;
    }

    impl_->capture_active = true;
    XMETAL_LOG_INFO(xmetal::base::LogCategory::kGpu,
                    "Metal4Context: started GPU trace capture -> {}", output_path.string());
    return true;
  }
}

void Metal4Context::EndGpuTraceCapture() {
  if (!impl_->capture_active) {
    return;
  }
  @autoreleasepool {
    MTLCaptureManager* mgr = [MTLCaptureManager sharedCaptureManager];
    if (mgr != nil && mgr.isCapturing) {
      [mgr stopCapture];
    }
    impl_->capture_active = false;
    ++impl_->stats.gputrace_captures_completed;
  }
}

std::uint32_t Metal4Context::TextureViewPoolCapacity() const noexcept {
  return impl_->texture_view_pool_capacity;
}

std::uint64_t Metal4Context::TextureViewPoolBaseResourceId() const noexcept {
  return impl_->texture_view_pool_base_id._impl;
}

std::uint64_t Metal4Context::ResidencySetAllocationCount() const noexcept {
  return impl_->stats.resident_allocations;
}

Metal4ContextStats Metal4Context::Stats() const noexcept { return impl_->stats; }

}  // namespace xmetal::gpu::metal4
