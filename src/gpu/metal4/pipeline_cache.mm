// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/gpu/metal4/pipeline_cache.h"

#include "metal4_internal.h"
#include "xmetal/base/logging.h"
#include "xmetal/base/profiling.h"
#include "xmetal/gpu/metal4/metal4_context.h"

#include <dispatch/dispatch.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <mutex>
#include <unordered_map>
#include <unordered_set>

namespace xmetal::gpu::metal4 {

namespace {

[[nodiscard]] constexpr ucode::ShaderType ToUcodeShaderType(ShaderType type) noexcept {
  return (type == ShaderType::kVertex) ? ucode::ShaderType::kVertex : ucode::ShaderType::kPixel;
}

[[nodiscard]] constexpr ucode::EdramBlendMode EffectiveAttachmentBlendMode(
    const ColorAttachmentBlendKey& att) noexcept {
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

[[nodiscard]] MTLBlendFactor MapBlendFactor(BlendFactor factor) noexcept {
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
  }
  return MTLBlendFactorOne;
}

[[nodiscard]] MTLBlendOperation MapBlendOp(BlendOp op) noexcept {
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

[[nodiscard]] MTLColorWriteMask MapWriteMask(std::uint8_t mask) noexcept {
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

[[nodiscard]] bool LooksLikeValidMetalArchive(const std::filesystem::path& path) noexcept {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    return false;
  }
  const std::uintmax_t sz = std::filesystem::file_size(path, ec);
  if (ec || sz < 64U) {
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  std::array<std::uint8_t, 4U> magic{};
  if (!in.read(reinterpret_cast<char*>(magic.data()), static_cast<std::streamsize>(magic.size()))) {
    return false;
  }
  const bool is_mtlb = (magic[0] == 'M' && magic[1] == 'T' && magic[2] == 'L' && magic[3] == 'B');
  const bool is_fat_metal =
      (magic[0] == 0xCBU && magic[1] == 0xFEU && magic[2] == 0xBAU && magic[3] == 0xBEU) ||
      (magic[0] == 0xCAU && magic[1] == 0xFEU && magic[2] == 0xBAU && magic[3] == 0xBEU);
  return is_mtlb || is_fat_metal;
}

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

struct BasePipelineKey {
  std::uint64_t vs_hash = 0U;
  std::uint64_t ps_hash = 0U;
  std::uint8_t color_target_mask = 0x1U;
  std::uint8_t sample_count = 1U;
  bool rasterization_enabled = true;
  bool rov_edram_mode = false;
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
  [[nodiscard]] std::size_t operator()(const BasePipelineKey& k) const noexcept {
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
    h ^=
        (static_cast<std::size_t>(k.packed_blend_modes) | (k.rov_edram_mode ? (1ULL << 16U) : 0U)) *
        0x9E3779B97F4A7C15ULL;
    return h;
  }
};

struct RenderPipelineKeyHash {
  [[nodiscard]] std::size_t operator()(const RenderPipelineKey& k) const noexcept {
    std::size_t h = std::hash<std::uint64_t>{}(k.vs_hash);
    h ^= std::hash<std::uint64_t>{}(k.ps_hash) + 0x9E3779B97F4A7C15ULL + (h << 6U) + (h >> 2U);
    h ^= (static_cast<std::size_t>(k.color_target_mask) << 1U) ^
         (static_cast<std::size_t>(k.sample_count) << 9U) ^ (k.rasterization_enabled ? 1U : 0U) ^
         (k.rov_edram_mode ? (1ULL << 17U) : 0ULL);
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
};

struct PsVariantKey {
  std::uint64_t ps_hash = 0U;
  std::uint16_t packed_blend_modes = 0U;

  [[nodiscard]] constexpr bool operator==(const PsVariantKey&) const noexcept = default;
};

struct PsVariantKeyHash {
  [[nodiscard]] std::size_t operator()(const PsVariantKey& k) const noexcept {
    return std::hash<std::uint64_t>{}(
        k.ps_hash ^ (static_cast<std::uint64_t>(k.packed_blend_modes) * 0x9E3779B97F4A7C15ULL));
  }
};

struct ShaderVariantKey {
  std::uint64_t ucode_hash = 0U;
  bool rov_edram_mode = false;
  bool compute_memexport_mode = false;
  bool tessellation_domain_mode = false;
  bool rasterization_disabled_memexport = false;

  [[nodiscard]] constexpr bool operator==(const ShaderVariantKey&) const noexcept = default;
};

struct ShaderVariantKeyHash {
  [[nodiscard]] std::size_t operator()(const ShaderVariantKey& k) const noexcept {
    const std::uint64_t flags = (k.rov_edram_mode ? 1ULL : 0ULL) |
                                (k.compute_memexport_mode ? 2ULL : 0ULL) |
                                (k.tessellation_domain_mode ? 4ULL : 0ULL) |
                                (k.rasterization_disabled_memexport ? 8ULL : 0ULL);
    return std::hash<std::uint64_t>{}(k.ucode_hash ^ (flags * 0x9E3779B97F4A7C15ULL));
  }
};

struct CompiledShaderEntry {
  std::uint64_t hash = 0U;
  ShaderType type = ShaderType::kVertex;
  std::string entry_point_name;
  ucode::ShaderMetadata metadata{};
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
};

struct CachedComputePipelineEntry {
  std::uint64_t handle = 0U;
  ucode::MemExportEmitInfo memexport_info{};
  id<MTLComputePipelineState> pso = nil;
};

}  // namespace

struct PipelineCache::Impl {
  bool initialized = false;
  PipelineCacheConfig config{};
  Metal4Context* context = nullptr;

  id<MTL4Compiler> compiler = nil;
  id<MTL4PipelineDataSetSerializer> serializer = nil;
  id<MTL4Archive> lookup_archive = nil;
  MTL4CompilerTaskOptions* task_options = nil;

  // Efficiency-core QOS_CLASS_UTILITY queue + dispatch group for deterministic shutdown.
  dispatch_queue_t utility_queue = nil;
  dispatch_group_t spec_group = nil;
  std::atomic<bool> shutting_down{false};
  std::atomic<std::uint64_t> specialization_generation{0U};
  std::atomic<std::uint64_t> pending_specializations{0U};

  mutable std::mutex mutex;
  std::unordered_map<std::uint64_t, CompiledShaderEntry> shaders;
  std::unordered_map<ShaderVariantKey, CompiledShaderEntry, ShaderVariantKeyHash> shader_variants;
  std::unordered_map<PsVariantKey, CompiledShaderEntry, PsVariantKeyHash> ps_blend_variants;
  std::unordered_map<BasePipelineKey, CachedPipelineEntry, BasePipelineKeyHash> unspecialized_psos;
  std::unordered_map<RenderPipelineKey, CachedPipelineEntry, RenderPipelineKeyHash>
      specialized_psos;
  std::unordered_set<RenderPipelineKey, RenderPipelineKeyHash> in_flight_specializations;
  std::unordered_map<std::uint64_t, CachedComputePipelineEntry> compute_memexport_psos;

  // 1-indexed handle tables for O(1) lookup of PSOs from opaque handles.
  std::vector<id<MTLRenderPipelineState>> handle_table;
  std::vector<id<MTLComputePipelineState>> compute_handle_table;

  // Compile telemetry.
  std::uint64_t compiled_shaders = 0U;
  std::uint64_t compiled_unspecialized_psos = 0U;
  std::uint64_t specialized_pso_count = 0U;
  std::uint64_t compiled_rov_psos = 0U;
  std::uint64_t compiled_compute_memexport_psos = 0U;
  std::uint64_t cache_hits = 0U;
  std::uint64_t compile_failures = 0U;
  std::vector<double> library_compile_ms;
  std::vector<double> cold_pso_compile_ms;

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
                                                        bool unspecialized) const {
    MTL4RenderPipelineDescriptor* desc = [[MTL4RenderPipelineDescriptor alloc] init];

    MTL4LibraryFunctionDescriptor* vs_fn = [[MTL4LibraryFunctionDescriptor alloc] init];
    vs_fn.library = vs.library;
    vs_fn.name = [NSString stringWithUTF8String:vs.entry_point_name.c_str()];
    desc.vertexFunctionDescriptor = vs_fn;

    if (key.rasterization_enabled && ps != nullptr && ps->library != nil) {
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

    if (key.rov_edram_mode) {
      // Tier-B ROV fragment shaders return void and write directly to 10 MiB raw eDRAM
      // [[buffer(5), raster_order_group(0)]] with no hardware color attachments.
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateIdentity;
    } else {
      desc.colorAttachmentMappingState = MTL4LogicalToPhysicalColorAttachmentMappingStateInherited;
      if (key.rasterization_enabled) {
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
            // MTL4BlendStateUnspecialized renders immediately (behaving as disabled blend) on
            // frame 1 while background Efficiency-core specialization compiles exact blend states.
            att.blendingState = MTL4BlendStateUnspecialized;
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
    desc.label = [NSString stringWithFormat:@"XMetal-%s-VS%016llX-PS%016llX", tag,
                                            static_cast<unsigned long long>(key.vs_hash),
                                            static_cast<unsigned long long>(key.ps_hash)];
    return desc;
  }
};

PipelineCache::PipelineCache() : impl_(std::make_unique<Impl>()) {}

PipelineCache::~PipelineCache() { Shutdown(); }

bool PipelineCache::Initialize(Metal4Context* context, const PipelineCacheConfig& config) {
  XMETAL_SIGNPOST_SCOPE(xmetal::base::LogCategory::kGpu, "metal4_pipeline_cache_init");

  if (impl_->initialized) {
    Shutdown();
  }

  if (context == nullptr || !context->IsInitialized() || context->impl() == nullptr ||
      context->impl()->device == nil) {
    XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                     "PipelineCache: valid initialized Metal4Context required");
    return false;
  }

  @autoreleasepool {
    id<MTLDevice> device = context->impl()->device;
    impl_->context = context;
    impl_->config = config;
    impl_->shutting_down.store(false, std::memory_order_release);
    impl_->specialization_generation.store(0U, std::memory_order_relaxed);
    impl_->pending_specializations.store(0U, std::memory_order_relaxed);

    MTL4CompilerDescriptor* comp_desc = [[MTL4CompilerDescriptor alloc] init];
    comp_desc.label = @"XMetal-MTL4Compiler";

    if (config.enable_pipeline_serializer) {
      MTL4PipelineDataSetSerializerDescriptor* ser_desc =
          [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
      ser_desc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
      impl_->serializer = [device newPipelineDataSetSerializerWithDescriptor:ser_desc];
      comp_desc.pipelineDataSetSerializer = impl_->serializer;
    }

    NSError* error = nil;
    impl_->compiler = [device newCompilerWithDescriptor:comp_desc error:&error];
    if (impl_->compiler == nil) {
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "PipelineCache: newCompilerWithDescriptor failed: {}",
                       error != nil ? [[error localizedDescription] UTF8String] : "unknown");
      Shutdown();
      return false;
    }

    if (!config.archive_lookup_path.empty() &&
        std::filesystem::exists(config.archive_lookup_path)) {
      if (!LooksLikeValidMetalArchive(config.archive_lookup_path)) {
        XMETAL_LOG_WARN(xmetal::base::LogCategory::kGpu,
                        "PipelineCache: ignoring invalid/corrupt MTL4Archive '{}'",
                        config.archive_lookup_path.string());
      } else {
        NSString* ns_path =
            [NSString stringWithUTF8String:config.archive_lookup_path.string().c_str()];
        NSURL* url = [NSURL fileURLWithPath:ns_path];
        NSError* arch_err = nil;
        impl_->lookup_archive = [device newArchiveWithURL:url error:&arch_err];
        if (impl_->lookup_archive != nil) {
          impl_->task_options = [[MTL4CompilerTaskOptions alloc] init];
          impl_->task_options.lookupArchives = @[ impl_->lookup_archive ];
        } else {
          XMETAL_LOG_WARN(
              xmetal::base::LogCategory::kGpu, "PipelineCache: could not load MTL4Archive '{}': {}",
              config.archive_lookup_path.string(),
              arch_err != nil ? [[arch_err localizedDescription] UTF8String] : "unknown");
        }
      }
    }

    // Serial QOS_CLASS_UTILITY queue so background specializations execute politely on Efficiency
    // cores without starving foreground synchronous cold unspecialized PSO builds.
    dispatch_queue_attr_t attr =
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0);
    impl_->utility_queue = dispatch_queue_create("com.xmetal.pipeline.specialize", attr);
    impl_->spec_group = dispatch_group_create();

    impl_->initialized = true;
    return true;
  }
}

void PipelineCache::Shutdown() {
  if (!impl_) {
    return;
  }
  impl_->shutting_down.store(true, std::memory_order_release);
  WaitForPendingSpecializations();

  @autoreleasepool {
    std::scoped_lock lock(impl_->mutex);
    impl_->shaders.clear();
    impl_->shader_variants.clear();
    impl_->ps_blend_variants.clear();
    impl_->unspecialized_psos.clear();
    impl_->specialized_psos.clear();
    impl_->in_flight_specializations.clear();
    impl_->compute_memexport_psos.clear();
    impl_->handle_table.clear();
    impl_->compute_handle_table.clear();
    impl_->task_options = nil;
    impl_->lookup_archive = nil;
    impl_->serializer = nil;
    impl_->compiler = nil;
    impl_->utility_queue = nil;
    impl_->spec_group = nil;
    impl_->context = nullptr;
    impl_->initialized = false;
  }
}

bool PipelineCache::IsInitialized() const noexcept { return impl_->initialized; }

Msl4CompileReport PipelineCache::CompileMsl4Source(std::string_view msl_source,
                                                   std::string_view label) const {
  Msl4CompileReport report{};
  if (!impl_->initialized || impl_->compiler == nil) {
    report.error_message = "PipelineCache is not initialized";
    return report;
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
    id<MTLLibrary> lib = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&error];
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
  if (!impl_->initialized || impl_->compiler == nil) {
    res.error_message = "PipelineCache is not initialized";
    return res;
  }

  const ucode::ShaderType ucode_type = ToUcodeShaderType(type);
  const std::uint64_t hash = ucode::ComputeUcodeHash(ucode_words, ucode_type);
  res.ucode_hash = hash;

  const bool is_variant_mode = emit_options.rov_edram_mode || emit_options.compute_memexport_mode ||
                               emit_options.tessellation_domain_mode ||
                               emit_options.rasterization_disabled_memexport;
  const ShaderVariantKey variant_key{
      .ucode_hash = hash,
      .rov_edram_mode = emit_options.rov_edram_mode,
      .compute_memexport_mode = emit_options.compute_memexport_mode,
      .tessellation_domain_mode = emit_options.tessellation_domain_mode,
      .rasterization_disabled_memexport = emit_options.rasterization_disabled_memexport,
  };

  {
    std::scoped_lock lock(impl_->mutex);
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
      ++impl_->cache_hits;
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

  ucode::EmitOptions effective_opts = emit_options;
  if (type == ShaderType::kVertex && impl_->config.enable_rgb_vfetch_texture_buffers &&
      !effective_opts.compute_memexport_mode) {
    effective_opts.use_rgb_texture_buffers_vfetch = true;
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
        stringWithFormat:@"XMetal-%s-%016llX", stage_tag, static_cast<unsigned long long>(hash)];
    NSError* error = nil;
    id<MTLLibrary> lib = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&error];
    const auto t_mtl_1 = std::chrono::steady_clock::now();
    res.mtl4_compile_ms = std::chrono::duration<double, std::milli>(t_mtl_1 - t_mtl_0).count();

    if (lib == nil) {
      std::scoped_lock lock(impl_->mutex);
      ++impl_->compile_failures;
      res.error_message = (error != nil && error.localizedDescription != nil)
                              ? std::string([error.localizedDescription UTF8String])
                              : std::string("MTL4Compiler failed to compile translated MSL 4.1");
      XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                       "PipelineCache: MTL4Compiler failed for shader 0x{:016X}: {}", hash,
                       res.error_message);
      return res;
    }

    CompiledShaderEntry entry{};
    entry.hash = hash;
    entry.type = type;
    entry.entry_point_name = compiled.entry_point_name;
    entry.metadata = compiled.ir_module.metadata;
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
      impl_->library_compile_ms.push_back(res.mtl4_compile_ms);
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
  if (!impl_->initialized || impl_->compiler == nil) {
    res.error_message = "PipelineCache is not initialized";
    return res;
  }

  {
    std::scoped_lock lock(impl_->mutex);
    if (const auto it = impl_->shaders.find(shader_hash); it != impl_->shaders.end()) {
      ++impl_->cache_hits;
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
        stringWithFormat:@"XMetal-Custom-%016llX", static_cast<unsigned long long>(shader_hash)];
    NSError* error = nil;
    id<MTLLibrary> lib = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&error];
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
    entry.library = lib;

    {
      std::scoped_lock lock(impl_->mutex);
      impl_->shaders.emplace(shader_hash, std::move(entry));
      ++impl_->compiled_shaders;
      impl_->library_compile_ms.push_back(res.mtl4_compile_ms);
    }

    res.ok = true;
    res.entry_point_name = std::string(entry_point_name);
    res.metadata = metadata;
    return res;
  }
}

bool PipelineCache::HasShader(std::uint64_t shader_hash) const noexcept {
  std::scoped_lock lock(impl_->mutex);
  return impl_->shaders.contains(shader_hash);
}

const ucode::ShaderMetadata* PipelineCache::FindShaderMetadata(
    std::uint64_t shader_hash) const noexcept {
  std::scoped_lock lock(impl_->mutex);
  const auto it = impl_->shaders.find(shader_hash);
  return (it != impl_->shaders.end()) ? &it->second.metadata : nullptr;
}

ucode::MemExportEmitInfo PipelineCache::FindShaderMemExportInfo(
    std::uint64_t shader_hash) const noexcept {
  std::scoped_lock lock(impl_->mutex);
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
  std::scoped_lock lock(impl_->mutex);
  const auto it = impl_->shaders.find(shader_hash);
  return (it != impl_->shaders.end()) ? it->second.rgb_vfetch_bindings
                                      : std::vector<ucode::RgbVFetchBinding>{};
}

RenderPipelineLookupResult PipelineCache::GetOrCreateRenderPipeline(const RenderPipelineKey& key) {
  RenderPipelineLookupResult result{};
  if (!impl_->initialized || impl_->compiler == nil) {
    result.error_message = "PipelineCache is not initialized";
    return result;
  }

  const std::uint8_t active_mask =
      key.rasterization_enabled ? ((key.color_target_mask != 0U) ? key.color_target_mask : 0x1U)
                                : 0U;
  std::array<ucode::EdramBlendMode, 4U> effective_blend_modes = {
      EffectiveAttachmentBlendMode(key.attachments[0]),
      EffectiveAttachmentBlendMode(key.attachments[1]),
      EffectiveAttachmentBlendMode(key.attachments[2]),
      EffectiveAttachmentBlendMode(key.attachments[3]),
  };
  const std::uint16_t packed_modes =
      key.rov_edram_mode ? 0U : PackBlendModesKey(effective_blend_modes, active_mask);

  const BasePipelineKey base_key{
      .vs_hash = key.vs_hash,
      .ps_hash = key.rasterization_enabled ? key.ps_hash : 0U,
      .color_target_mask = key.color_target_mask,
      .sample_count = key.sample_count,
      .rasterization_enabled = key.rasterization_enabled,
      .rov_edram_mode = key.rov_edram_mode,
      .packed_blend_modes = packed_modes,
      .color_formats =
          {
              key.attachments[0].format,
              key.attachments[1].format,
              key.attachments[2].format,
              key.attachments[3].format,
          },
  };

  id<MTLRenderPipelineState> base_pso = nil;
  std::uint64_t base_handle = 0U;
  CompiledShaderEntry vs_copy{};
  CompiledShaderEntry ps_copy{};
  bool has_ps = false;
  bool need_ps_blend_variant = false;
  bool need_ps_rov_variant = false;
  bool need_vs_void_memexport_variant = false;
  bool need_schedule_spec = false;
  bool has_any_hw_blend_rt = false;

  {
    std::scoped_lock lock(impl_->mutex);

    // Fast path 1: specialized PSO already compiled and ready.
    if (const auto spec_it = impl_->specialized_psos.find(key);
        spec_it != impl_->specialized_psos.end()) {
      ++impl_->cache_hits;
      result.ok = true;
      result.cache_hit = true;
      result.is_specialized = true;
      result.pipeline_handle = spec_it->second.handle;
      return result;
    }

    // Look up required shader libraries.
    if (!key.rasterization_enabled) {
      const ShaderVariantKey void_vs_key{
          .ucode_hash = key.vs_hash,
          .rov_edram_mode = false,
          .compute_memexport_mode = false,
          .tessellation_domain_mode = false,
          .rasterization_disabled_memexport = true,
      };
      if (const auto vvit = impl_->shader_variants.find(void_vs_key);
          vvit != impl_->shader_variants.end()) {
        vs_copy = vvit->second;
      } else if (const auto vs_it = impl_->shaders.find(key.vs_hash);
                 vs_it != impl_->shaders.end()) {
        vs_copy = vs_it->second;
        need_vs_void_memexport_variant =
            !vs_copy.is_rasterization_disabled_memexport && !vs_copy.raw_dwords.empty();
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
      vs_copy = vs_it->second;
    }

    if (key.rasterization_enabled) {
      if (key.rov_edram_mode) {
        const ShaderVariantKey rov_vkey{
            .ucode_hash = key.ps_hash,
            .rov_edram_mode = true,
            .compute_memexport_mode = false,
            .tessellation_domain_mode = false,
            .rasterization_disabled_memexport = false,
        };
        if (const auto rvit = impl_->shader_variants.find(rov_vkey);
            rvit != impl_->shader_variants.end()) {
          ps_copy = rvit->second;
          has_ps = true;
        } else if (const auto ps_it = impl_->shaders.find(key.ps_hash);
                   ps_it != impl_->shaders.end()) {
          ps_copy = ps_it->second;
          has_ps = true;
          need_ps_rov_variant = !ps_copy.uses_rov_edram && !ps_copy.raw_dwords.empty();
        } else {
          result.error_message = "Pixel shader not compiled in PipelineCache";
          return result;
        }
      } else {
        const auto ps_it = impl_->shaders.find(key.ps_hash);
        if (ps_it == impl_->shaders.end()) {
          result.error_message = "Pixel shader not compiled in PipelineCache";
          return result;
        }
        ps_copy = ps_it->second;
        has_ps = true;

        if (packed_modes != 0U && !ps_copy.raw_dwords.empty()) {
          const PsVariantKey pv_key{.ps_hash = key.ps_hash, .packed_blend_modes = packed_modes};
          if (const auto pv_it = impl_->ps_blend_variants.find(pv_key);
              pv_it != impl_->ps_blend_variants.end()) {
            ps_copy = pv_it->second;
          } else {
            need_ps_blend_variant = true;
          }
        }
      }
    }

    if (!key.rov_edram_mode) {
      for (std::uint32_t i = 0U; i < 4U; ++i) {
        if ((active_mask & (1U << i)) != 0U &&
            effective_blend_modes[i] == ucode::EdramBlendMode::kNone &&
            ((ps_copy.programmable_blend_rt_mask & (1U << i)) == 0U)) {
          has_any_hw_blend_rt = true;
        }
      }
    }

    // Fast path 2: unspecialized base PSO already cached.
    if (const auto base_it = impl_->unspecialized_psos.find(base_key);
        base_it != impl_->unspecialized_psos.end()) {
      ++impl_->cache_hits;
      base_pso = base_it->second.pso;
      base_handle = base_it->second.handle;
      result.cache_hit = true;
      if (impl_->config.enable_async_specialization && key.rasterization_enabled &&
          !key.rov_edram_mode && has_any_hw_blend_rt &&
          !impl_->in_flight_specializations.contains(key)) {
        impl_->in_flight_specializations.insert(key);
        need_schedule_spec = true;
      }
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
      lib_desc.name = [NSString stringWithFormat:@"XMetal-VSMemExpVoid-%016llX",
                                                 static_cast<unsigned long long>(key.vs_hash)];
      NSError* err = nil;
      id<MTLLibrary> void_lib = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&err];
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
      impl_->shader_variants.emplace(
          ShaderVariantKey{
              .ucode_hash = key.vs_hash,
              .rov_edram_mode = false,
              .compute_memexport_mode = false,
              .tessellation_domain_mode = false,
              .rasterization_disabled_memexport = true,
          },
          vs_copy);
    }
  }

  // Synthesize & cache Tier-B Bit-Exact ROV PS variant when key.rov_edram_mode == true.
  if (base_pso == nil && has_ps && need_ps_rov_variant) {
    ucode::EmitOptions rov_opts{};
    rov_opts.rov_edram_mode = true;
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
          stringWithFormat:@"XMetal-PSRov-%016llX", static_cast<unsigned long long>(key.ps_hash)];
      NSError* err = nil;
      id<MTLLibrary> rov_lib = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&err];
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
      impl_->shader_variants.emplace(
          ShaderVariantKey{
              .ucode_hash = key.ps_hash,
              .rov_edram_mode = true,
              .compute_memexport_mode = false,
              .tessellation_domain_mode = false,
              .rasterization_disabled_memexport = false,
          },
          ps_copy);
    }
  }

  // Synthesize & cache Programmable Blending PS variant when RT uses 7e3 / PWL / 16_EXPAND.
  if (base_pso == nil && has_ps && need_ps_blend_variant) {
    ucode::EmitOptions prog_opts{};
    prog_opts.rt_blend_modes = effective_blend_modes;
    prog_opts.edram_blend_rt_mask = active_mask;
    prog_opts.enable_programmable_blend_read = true;
    const ucode::CompiledShader rebuilt_ps =
        ucode::CompileUcodeToMsl4(ps_copy.raw_dwords, ucode::ShaderType::kPixel, prog_opts);
    if (rebuilt_ps.ok) {
      @autoreleasepool {
        MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
        lib_desc.source = [NSString stringWithUTF8String:rebuilt_ps.msl_source.c_str()];
        lib_desc.options = MakeMsl41CompileOptions();
        lib_desc.name =
            [NSString stringWithFormat:@"XMetal-PSProgBlend-%016llX-%04X",
                                       static_cast<unsigned long long>(key.ps_hash), packed_modes];
        NSError* err = nil;
        id<MTLLibrary> prog_lib = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&err];
        if (prog_lib != nil) {
          ps_copy.library = prog_lib;
          ps_copy.entry_point_name = rebuilt_ps.entry_point_name;
          ps_copy.programmable_blend_rt_mask = rebuilt_ps.programmable_blend_rt_mask;
          std::scoped_lock lock(impl_->mutex);
          impl_->ps_blend_variants.emplace(
              PsVariantKey{.ps_hash = key.ps_hash, .packed_blend_modes = packed_modes}, ps_copy);
        }
      }
    }
    has_any_hw_blend_rt = false;
    for (std::uint32_t i = 0U; i < 4U; ++i) {
      if ((active_mask & (1U << i)) != 0U &&
          ((ps_copy.programmable_blend_rt_mask & (1U << i)) == 0U)) {
        has_any_hw_blend_rt = true;
      }
    }
  }

  // Cold miss: if PS expects interpolators absent from VS, re-emit VS with all interpolators
  // declared so arbitrary VS/PS pairings link cleanly under Metal 4.1.
  if (base_pso == nil && has_ps &&
      ((ps_copy.metadata.interpolator_mask & ~vs_copy.metadata.interpolator_mask) != 0U) &&
      !vs_copy.raw_dwords.empty()) {
    ucode::EmitOptions compat_opts{};
    compat_opts.emit_all_interpolators = true;
    compat_opts.use_rgb_texture_buffers_vfetch = impl_->config.enable_rgb_vfetch_texture_buffers;
    const ucode::CompiledShader rebuilt =
        ucode::CompileUcodeToMsl4(vs_copy.raw_dwords, ucode::ShaderType::kVertex, compat_opts);
    if (rebuilt.ok) {
      @autoreleasepool {
        MTL4LibraryDescriptor* lib_desc = [[MTL4LibraryDescriptor alloc] init];
        lib_desc.source = [NSString stringWithUTF8String:rebuilt.msl_source.c_str()];
        lib_desc.options = MakeMsl41CompileOptions();
        NSError* err = nil;
        id<MTLLibrary> compat_lib = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&err];
        if (compat_lib != nil) {
          vs_copy.library = compat_lib;
          vs_copy.entry_point_name = rebuilt.entry_point_name;
          vs_copy.metadata.interpolator_mask = 0xFFFFU;
        }
      }
    }
  }

  // Cold miss: build unspecialized flexible render pipeline synchronously via MTL4Compiler.
  if (base_pso == nil) {
    @autoreleasepool {
      const auto t0 = std::chrono::steady_clock::now();
      MTL4RenderPipelineDescriptor* desc =
          impl_->BuildPipelineDescriptor(vs_copy, has_ps ? &ps_copy : nullptr, key,
                                         /*unspecialized=*/has_any_hw_blend_rt);
      NSError* error = nil;
      base_pso = [impl_->compiler newRenderPipelineStateWithDescriptor:desc
                                                   compilerTaskOptions:impl_->task_options
                                                                 error:&error];
      const auto t1 = std::chrono::steady_clock::now();
      result.cold_compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

      if (base_pso == nil) {
        std::scoped_lock lock(impl_->mutex);
        ++impl_->compile_failures;
        result.error_message =
            (error != nil && error.localizedDescription != nil)
                ? std::string([error.localizedDescription UTF8String])
                : std::string("MTL4Compiler failed to build unspecialized render pipeline");
        XMETAL_LOG_ERROR(xmetal::base::LogCategory::kGpu,
                         "PipelineCache: unspecialized PSO failed (VS={:016X} PS={:016X}): {}",
                         key.vs_hash, key.ps_hash, result.error_message);
        return result;
      }

      std::scoped_lock lock(impl_->mutex);
      const auto [it, inserted] = impl_->unspecialized_psos.try_emplace(base_key);
      if (inserted) {
        base_handle = impl_->RegisterPipelineHandleLocked(base_pso);
        it->second = CachedPipelineEntry{.handle = base_handle, .pso = base_pso};
        ++impl_->compiled_unspecialized_psos;
        if (key.rov_edram_mode) {
          ++impl_->compiled_rov_psos;
        }
        impl_->cold_pso_compile_ms.push_back(result.cold_compile_ms);
      } else {
        base_pso = it->second.pso;
        base_handle = it->second.handle;
      }

      if (impl_->config.enable_async_specialization && key.rasterization_enabled &&
          !key.rov_edram_mode && has_any_hw_blend_rt &&
          !impl_->in_flight_specializations.contains(key)) {
        impl_->in_flight_specializations.insert(key);
        need_schedule_spec = true;
      }
    }
  }

  // Trigger asynchronous background specialization on Efficiency cores (QOS_CLASS_UTILITY).
  if (need_schedule_spec && !impl_->shutting_down.load(std::memory_order_acquire) &&
      impl_->utility_queue != nil && impl_->spec_group != nil) {
    result.specialization_scheduled = true;
    impl_->pending_specializations.fetch_add(1U, std::memory_order_acq_rel);

    Impl* raw_impl = impl_.get();
    id<MTLRenderPipelineState> captured_base = base_pso;
    id<MTL4Compiler> captured_compiler = impl_->compiler;
    RenderPipelineKey captured_key = key;
    CompiledShaderEntry captured_vs = vs_copy;
    CompiledShaderEntry captured_ps = ps_copy;
    const bool captured_has_ps = has_ps;

    dispatch_group_async(impl_->spec_group, impl_->utility_queue, ^{
      @autoreleasepool {
        if (!raw_impl->shutting_down.load(std::memory_order_acquire)) {
          MTL4RenderPipelineDescriptor* spec_desc = raw_impl->BuildPipelineDescriptor(
              captured_vs, captured_has_ps ? &captured_ps : nullptr, captured_key,
              /*unspecialized=*/false);
          NSError* spec_err = nil;
          id<MTLRenderPipelineState> spec_pso =
              [captured_compiler newRenderPipelineStateBySpecializationWithDescriptor:spec_desc
                                                                             pipeline:captured_base
                                                                                error:&spec_err];
          std::scoped_lock lock(raw_impl->mutex);
          raw_impl->in_flight_specializations.erase(captured_key);
          if (spec_pso != nil) {
            const std::uint64_t handle = raw_impl->RegisterPipelineHandleLocked(spec_pso);
            raw_impl->specialized_psos.emplace(
                captured_key, CachedPipelineEntry{.handle = handle, .pso = spec_pso});
            ++raw_impl->specialized_pso_count;
            raw_impl->specialization_generation.fetch_add(1U, std::memory_order_release);
          } else {
            ++raw_impl->compile_failures;
            XMETAL_LOG_WARN(
                xmetal::base::LogCategory::kGpu,
                "PipelineCache: async PSO specialization failed (VS={:016X} PS={:016X}): {}",
                captured_key.vs_hash, captured_key.ps_hash,
                (spec_err != nil && spec_err.localizedDescription != nil)
                    ? [spec_err.localizedDescription UTF8String]
                    : "unknown");
          }
        } else {
          std::scoped_lock lock(raw_impl->mutex);
          raw_impl->in_flight_specializations.erase(captured_key);
        }
        raw_impl->pending_specializations.fetch_sub(1U, std::memory_order_acq_rel);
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

  CompiledShaderEntry cs_entry{};
  bool have_cs_library = false;
  std::vector<std::uint32_t> raw_dwords;
  const ShaderVariantKey cs_vkey{
      .ucode_hash = vs_hash,
      .rov_edram_mode = false,
      .compute_memexport_mode = true,
      .tessellation_domain_mode = false,
      .rasterization_disabled_memexport = false,
  };

  {
    std::scoped_lock lock(impl_->mutex);
    if (const auto pit = impl_->compute_memexport_psos.find(vs_hash);
        pit != impl_->compute_memexport_psos.end()) {
      ++impl_->cache_hits;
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
          stringWithFormat:@"XMetal-CSMemExp-%016llX", static_cast<unsigned long long>(vs_hash)];
      NSError* lib_err = nil;
      id<MTLLibrary> lib = [impl_->compiler newLibraryWithDescriptor:lib_desc error:&lib_err];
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
        stringWithFormat:@"XMetal-CSMemExpPSO-%016llX", static_cast<unsigned long long>(vs_hash)];

    NSError* pso_err = nil;
    id<MTLComputePipelineState> pso =
        [impl_->compiler newComputePipelineStateWithDescriptor:comp_desc
                                           compilerTaskOptions:impl_->task_options
                                                         error:&pso_err];
    const auto t1 = std::chrono::steady_clock::now();
    result.compile_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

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

void PipelineCache::WaitForPendingSpecializations() {
  if (impl_ && impl_->spec_group != nil) {
    dispatch_group_wait(impl_->spec_group, DISPATCH_TIME_FOREVER);
  }
}

std::uint64_t PipelineCache::SpecializationGeneration() const noexcept {
  return impl_->specialization_generation.load(std::memory_order_acquire);
}

bool PipelineCache::FlushArchiveToPath(const std::filesystem::path& output_path,
                                       std::string* error_out) const {
  if (!impl_->initialized || impl_->serializer == nil || output_path.empty()) {
    if (error_out != nullptr) {
      *error_out = "PipelineCache not initialized or serializer disabled";
    }
    return false;
  }
  @autoreleasepool {
    std::error_code ec;
    if (output_path.has_parent_path()) {
      std::filesystem::create_directories(output_path.parent_path(), ec);
    }
    NSString* ns_path = [NSString stringWithUTF8String:output_path.string().c_str()];
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    NSError* error = nil;
    if ([impl_->serializer serializeAsArchiveAndFlushToURL:url error:&error] == NO) {
      std::string err_str = "unknown";
      if (error != nil) {
        NSString* desc =
            [NSString stringWithFormat:@"%@ (%ld): %@", error.domain, static_cast<long>(error.code),
                                       error.localizedDescription ?: @"(no description)"];
        err_str = std::string([desc UTF8String]);
      }
      if (error_out != nullptr) {
        *error_out = err_str;
      }
      XMETAL_LOG_WARN(xmetal::base::LogCategory::kGpu,
                      "PipelineCache: serializeAsArchiveAndFlushToURL('{}') failed: {}",
                      output_path.string(), err_str);
      return false;
    }
    return true;
  }
}

PipelineCacheStats PipelineCache::Stats() const noexcept {
  PipelineCacheStats stats{};
  std::scoped_lock lock(impl_->mutex);
  stats.compiled_shaders = impl_->compiled_shaders;
  stats.compiled_unspecialized_psos = impl_->compiled_unspecialized_psos;
  stats.specialized_psos = impl_->specialized_pso_count;
  stats.compiled_rov_psos = impl_->compiled_rov_psos;
  stats.compiled_compute_memexport_psos = impl_->compiled_compute_memexport_psos;
  stats.pending_specializations = impl_->pending_specializations.load(std::memory_order_acquire);
  stats.cache_hits = impl_->cache_hits;
  stats.compile_failures = impl_->compile_failures;
  stats.median_library_ms = ComputePercentile(impl_->library_compile_ms, 0.50);
  stats.p95_library_ms = ComputePercentile(impl_->library_compile_ms, 0.95);
  stats.median_cold_pso_ms = ComputePercentile(impl_->cold_pso_compile_ms, 0.50);
  stats.p95_cold_pso_ms = ComputePercentile(impl_->cold_pso_compile_ms, 0.95);
  return stats;
}

void PipelineCache::ResetStats() noexcept {
  std::scoped_lock lock(impl_->mutex);
  impl_->compiled_shaders = 0U;
  impl_->compiled_unspecialized_psos = 0U;
  impl_->specialized_pso_count = 0U;
  impl_->compiled_rov_psos = 0U;
  impl_->compiled_compute_memexport_psos = 0U;
  impl_->cache_hits = 0U;
  impl_->compile_failures = 0U;
  impl_->library_compile_ms.clear();
  impl_->cold_pso_compile_ms.clear();
}

id<MTLRenderPipelineState> LookupPipelineStateObject(const PipelineCache& cache,
                                                     std::uint64_t pipeline_handle) noexcept {
  const auto* impl = cache.impl();
  if (impl == nullptr || pipeline_handle == 0U) {
    return nil;
  }
  std::scoped_lock lock(impl->mutex);
  const std::size_t idx = static_cast<std::size_t>(pipeline_handle - 1U);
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
  std::scoped_lock lock(impl->mutex);
  const std::size_t idx = static_cast<std::size_t>(compute_handle - 1U);
  if (idx >= impl->compute_handle_table.size()) {
    return nil;
  }
  return impl->compute_handle_table[idx];
}

}  // namespace xmetal::gpu::metal4
