// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xello/gpu/metal4/pipeline_cache.h"

#include "metal4_internal.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_context.h"

#include <CommonCrypto/CommonDigest.h>
#include <dispatch/dispatch.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <system_error>
#include <unordered_map>
#include <unordered_set>

namespace xello::gpu::metal4 {

namespace {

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

constexpr std::string_view k_shader_cache_enabled_cvar = "gpu.shader_cache_enabled";
constexpr std::string_view k_shader_cache_dir_cvar = "gpu.shader_cache_dir";
constexpr std::uint64_t k_default_compiler_threads = 2ULL;
constexpr std::uint64_t k_min_compiler_threads = 1ULL;
constexpr std::uint64_t k_max_compiler_threads = 8ULL;
constexpr std::uint64_t k_min_shader_archive_bytes = 64U;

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

std::mutex g_compiler_cvar_mutex;
std::atomic<bool> g_compiler_cvar_callback_registered{false};
std::atomic<std::uint32_t> g_cached_compiler_threads{
    static_cast<std::uint32_t>(k_default_compiler_threads)};
std::vector<std::weak_ptr<CompilerConcurrencyGate>> g_registered_compiler_gates;

[[nodiscard]] constexpr std::uint32_t ClampCompilerThreads(std::uint64_t raw) noexcept {
  return static_cast<std::uint32_t>(
      std::clamp<std::uint64_t>(raw, k_min_compiler_threads, k_max_compiler_threads));
}

void NotifyAllCompilerGates() {
  std::vector<std::shared_ptr<CompilerConcurrencyGate>> live_gates;
  {
    std::scoped_lock lock(g_compiler_cvar_mutex);
    std::erase_if(g_registered_compiler_gates, [](const auto& wp) { return wp.expired(); });
    live_gates.reserve(g_registered_compiler_gates.size());
    for (const auto& wp : g_registered_compiler_gates) {
      if (auto sp = wp.lock()) {
        live_gates.push_back(std::move(sp));
      }
    }
  }
  for (const auto& gate : live_gates) {
    gate->cv.notify_all();
  }
}

[[nodiscard]] std::filesystem::path ResolveUserHomeDirectory() {
  if (const char* env_home = std::getenv("HOME"); env_home != nullptr && env_home[0] != '\0') {
    return {env_home};
  }
  @autoreleasepool {
    NSString* ns_home = NSHomeDirectory();
    if (ns_home != nil && ns_home.length > 0) {
      const char* utf8 = [ns_home UTF8String];
      if (utf8 != nullptr && utf8[0] != '\0') {
        return {utf8};
      }
    }
  }
  std::error_code ec;
  return std::filesystem::temp_directory_path(ec);
}

[[nodiscard]] std::filesystem::path ExpandHomePrefix(const std::filesystem::path& path) {
  const std::string raw = path.string();
  if (raw == "~") {
    return ResolveUserHomeDirectory();
  }
  if (raw.size() >= 2U && raw[0] == '~' && raw[1] == '/') {
    return ResolveUserHomeDirectory() / raw.substr(2U);
  }
  return path;
}

[[nodiscard]] std::string_view DetectDeviceGpuFamilyTag(id<MTLDevice> device) noexcept {
  if (device == nil) {
    return "unknown";
  }
  if ([device supportsFamily:MTLGPUFamilyApple11] == YES) {
    return "apple11";
  }
  if ([device supportsFamily:MTLGPUFamilyApple10] == YES) {
    return "apple10";
  }
  if ([device supportsFamily:MTLGPUFamilyApple9] == YES) {
    return "apple9";
  }
  return "unknown";
}

[[nodiscard]] std::string FormatNsError(NSError* error, std::string_view fallback) {
  if (error == nil) {
    return std::string(fallback);
  }
  NSString* desc = [NSString stringWithFormat:@"%@ (%ld): %@", error.domain ?: @"NSError",
                                              static_cast<long>(error.code),
                                              error.localizedDescription ?: @"(no description)"];
  const char* utf8 = [desc UTF8String];
  return (utf8 != nullptr) ? std::string(utf8) : std::string(fallback);
}

[[nodiscard]] constexpr std::uint64_t Fnv1aMix(std::uint64_t h, std::uint64_t value) noexcept {
  for (std::uint32_t i = 0U; i < 8U; ++i) {
    h ^= (value >> (i * 8U)) & 0xFFU;
    h *= 0x100000001B3ULL;
  }
  return h;
}

[[nodiscard]] constexpr std::uint64_t ComputeDeterministicPipelineStateHash(
    const RenderPipelineKey& key, bool unspecialized) noexcept {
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

constexpr std::string_view k_archive_meta_magic = "XLM4META";
// Bumped 6 -> 7 for Sprint #14 Wave 2 canonical RenderPipelineKey archive labels & full 8-field
// *Unspecialized base PSO descriptors (blendingState + blend factors/ops + writeMask).
constexpr std::uint32_t k_archive_meta_schema = 7U;
constexpr std::size_t k_max_latency_samples = 256U;

[[nodiscard]] std::string QueryMacOsBuildVersion() {
  char buf[128] = {};
  std::size_t len = sizeof(buf) - 1U;
  if (::sysctlbyname("kern.osversion", buf, &len, nullptr, 0U) == 0 && len > 0U) {
    buf[std::min(len, sizeof(buf) - 1U)] = '\0';
    return {buf};
  }
  return "unknown";
}

[[nodiscard]] bool ComputeFileSha256Hex(const std::filesystem::path& file_path,
                                        std::uint64_t* out_size_bytes, std::string* out_hex) {
  std::ifstream in(file_path, std::ios::binary);
  if (!in.is_open()) {
    return false;
  }
  CC_SHA256_CTX ctx{};
  CC_SHA256_Init(&ctx);
  std::array<char, 16384U> chunk{};
  std::uint64_t total_bytes = 0U;
  while (in) {
    in.read(chunk.data(), static_cast<std::streamsize>(chunk.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) {
      CC_SHA256_Update(&ctx, chunk.data(), static_cast<CC_LONG>(got));
      total_bytes += static_cast<std::uint64_t>(got);
    }
  }
  if (!in.eof() && in.fail()) {
    return false;
  }
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
  CC_SHA256_Final(digest.data(), &ctx);

  static constexpr char k_hex[] = "0123456789abcdef";
  std::string hex;
  hex.reserve(digest.size() * 2U);
  for (const unsigned char b : digest) {
    const std::uint32_t ub = b;
    hex.push_back(k_hex[(ub >> 4U) & 0xFU]);
    hex.push_back(k_hex[ub & 0xFU]);
  }
  if (out_size_bytes != nullptr) {
    *out_size_bytes = total_bytes;
  }
  if (out_hex != nullptr) {
    *out_hex = std::move(hex);
  }
  return true;
}

[[nodiscard]] bool WriteShaderArchiveSidecarAtomic(const std::filesystem::path& archive_path,
                                                   std::uint64_t file_size_bytes,
                                                   std::string_view sha256_hex,
                                                   std::string_view gpu_family_tag,
                                                   std::atomic<std::uint64_t>& tmp_seq) {
  const std::filesystem::path meta_path = BuildShaderArchiveMetaPath(archive_path);
  const std::uint64_t seq = tmp_seq.fetch_add(1U, std::memory_order_relaxed);
  const std::string tmp_name = meta_path.filename().string() + ".tmp." +
                               std::to_string(static_cast<long long>(::getpid())) + "." +
                               std::to_string(seq);
  const std::filesystem::path tmp_path = meta_path.has_parent_path()
                                             ? (meta_path.parent_path() / tmp_name)
                                             : std::filesystem::path(tmp_name);

  {
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      return false;
    }
    out << "magic=" << k_archive_meta_magic << '\n'
        << "schema=" << k_archive_meta_schema << '\n'
        << "size=" << file_size_bytes << '\n'
        << "sha256=" << sha256_hex << '\n'
        << "gpu_family=" << (gpu_family_tag.empty() ? std::string_view("unknown") : gpu_family_tag)
        << '\n'
        << "macos_build=" << QueryMacOsBuildVersion() << '\n';
    out.flush();
    if (!out.good()) {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      return false;
    }
  }
  if (::rename(tmp_path.c_str(), meta_path.c_str()) != 0) {
    std::error_code rm_ec;
    std::filesystem::remove(tmp_path, rm_ec);
    return false;
  }
  return true;
}

[[nodiscard]] bool VerifyShaderArchiveSidecar(const std::filesystem::path& archive_path,
                                              std::uint64_t actual_size_bytes,
                                              std::string_view expected_gpu_family,
                                              std::string* out_reason) {
  const std::filesystem::path meta_path = BuildShaderArchiveMetaPath(archive_path);
  std::error_code ec;
  if (!std::filesystem::is_regular_file(meta_path, ec) || ec) {
    if (out_reason != nullptr) {
      *out_reason = "missing companion .xmeta integrity manifest";
    }
    return false;
  }

  std::ifstream in(meta_path, std::ios::binary);
  if (!in.is_open()) {
    if (out_reason != nullptr) {
      *out_reason = "unable to open companion .xmeta manifest";
    }
    return false;
  }

  std::string magic;
  std::string schema_str;
  std::string size_str;
  std::string expected_sha256;
  std::string gpu_family;
  std::string macos_build;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') {
      line.pop_back();
    }
    const std::size_t eq = line.find('=');
    if (eq == std::string::npos) {
      continue;
    }
    const std::string_view key(line.data(), eq);
    const std::string val = line.substr(eq + 1U);
    if (key == "magic") {
      magic = val;
    } else if (key == "schema") {
      schema_str = val;
    } else if (key == "size") {
      size_str = val;
    } else if (key == "sha256") {
      expected_sha256 = val;
    } else if (key == "gpu_family") {
      gpu_family = val;
    } else if (key == "macos_build") {
      macos_build = val;
    }
  }

  if (magic != k_archive_meta_magic || schema_str != std::to_string(k_archive_meta_schema)) {
    if (out_reason != nullptr) {
      *out_reason = "invalid or incompatible .xmeta manifest schema";
    }
    return false;
  }

  std::uint64_t expected_size = 0U;
  try {
    expected_size = std::stoull(size_str);
  } catch (...) {
    if (out_reason != nullptr) {
      *out_reason = "malformed size field in .xmeta manifest";
    }
    return false;
  }
  if (expected_size != actual_size_bytes) {
    if (out_reason != nullptr) {
      *out_reason = "archive file size mismatch against .xmeta manifest";
    }
    return false;
  }

  if (!expected_gpu_family.empty() && gpu_family != expected_gpu_family) {
    if (out_reason != nullptr) {
      *out_reason = "archive GPU family mismatch ('" + gpu_family + "' != '" +
                    std::string(expected_gpu_family) + "')";
    }
    return false;
  }

  const std::string current_build = QueryMacOsBuildVersion();
  if (macos_build != current_build) {
    if (out_reason != nullptr) {
      *out_reason =
          "archive macOS build mismatch ('" + macos_build + "' != '" + current_build + "')";
    }
    return false;
  }

  std::uint64_t hashed_size = 0U;
  std::string actual_sha256;
  if (!ComputeFileSha256Hex(archive_path, &hashed_size, &actual_sha256) ||
      hashed_size != actual_size_bytes || actual_sha256 != expected_sha256) {
    if (out_reason != nullptr) {
      *out_reason = "archive SHA-256 checksum mismatch (corrupted payload)";
    }
    return false;
  }

  return true;
}

void PushLatencySample(std::vector<double>& ring, std::size_t& cursor, double ms) {
  if (ring.size() < k_max_latency_samples) {
    ring.push_back(ms);
  } else {
    ring[cursor % k_max_latency_samples] = ms;
  }
  ++cursor;
}

[[nodiscard]] bool FlushSerializerToPathAtomic(
    id<MTL4PipelineDataSetSerializer> serializer, std::shared_mutex* serializer_mutex,
    const std::filesystem::path& output_path, std::string_view gpu_family_tag,
    std::atomic<std::uint64_t>& tmp_seq, std::uint64_t* out_bytes_written, std::string* error_out,
    bool allow_empty_noop = false) {
  if (serializer == nil || output_path.empty()) {
    if (error_out != nullptr) {
      *error_out = "Serializer is nil or archive output path is empty";
    }
    return false;
  }

  @autoreleasepool {
    std::error_code dir_ec;
    if (output_path.has_parent_path()) {
      std::filesystem::create_directories(output_path.parent_path(), dir_ec);
      if (dir_ec) {
        const std::string msg = "Failed to create shader cache directory '" +
                                output_path.parent_path().string() + "': " + dir_ec.message();
        if (error_out != nullptr) {
          *error_out = msg;
        }
        XELLO_LOG_WARN(xello::base::LogCategory::kGpu, "PipelineCache: {}", msg);
        return false;
      }
    }

    const std::uint64_t seq = tmp_seq.fetch_add(1U, std::memory_order_relaxed);
    const std::string tmp_filename = output_path.filename().string() + ".tmp." +
                                     std::to_string(static_cast<long long>(::getpid())) + "." +
                                     std::to_string(seq);
    const std::filesystem::path tmp_path = output_path.has_parent_path()
                                               ? (output_path.parent_path() / tmp_filename)
                                               : std::filesystem::path(tmp_filename);

    NSString* ns_tmp_path = [NSString stringWithUTF8String:tmp_path.string().c_str()];
    NSURL* tmp_url = [NSURL fileURLWithPath:ns_tmp_path];
    NSError* error = nil;
    BOOL serialized = NO;
    // Hold exclusive serializer lock ONLY across the in-memory serializer harvest snapshot —
    // never across directory creation, SHA-256 disk readback, POSIX rename, or .xmeta sidecar I/O.
    if (serializer_mutex != nullptr) {
      std::unique_lock serializer_lock(*serializer_mutex);
      serialized = [serializer serializeAsArchiveAndFlushToURL:tmp_url error:&error];
    } else {
      serialized = [serializer serializeAsArchiveAndFlushToURL:tmp_url error:&error];
    }
    if (serialized == NO) {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      // When all compiled PSOs were already resolved from a warm on-disk MTL4Archive (or drained
      // by an earlier shard flush), Apple's serializer reports MTLBinaryArchiveDomain code 3
      // ("Nothing to serialize"); keep existing verified on-disk archives intact cleanly.
      std::error_code exist_ec;
      if (error != nil && error.code == 3 &&
          [error.domain isEqualToString:@"MTLBinaryArchiveDomain"]) {
        if (allow_empty_noop) {
          if (out_bytes_written != nullptr) {
            *out_bytes_written = 0U;
          }
          return true;
        }
        if (std::filesystem::is_regular_file(output_path, exist_ec) && !exist_ec) {
          const std::uintmax_t existing_sz = std::filesystem::file_size(output_path, exist_ec);
          if (!exist_ec && existing_sz > 0U) {
            if (out_bytes_written != nullptr) {
              *out_bytes_written = static_cast<std::uint64_t>(existing_sz);
            }
            return true;
          }
        }
      }
      const std::string err_str = FormatNsError(error, "serializeAsArchiveAndFlushToURL failed");
      if (error_out != nullptr) {
        *error_out = err_str;
      }
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "PipelineCache: serializeAsArchiveAndFlushToURL('{}') failed: {}",
                     tmp_path.string(), err_str);
      return false;
    }

    std::error_code sz_ec;
    const bool is_reg = std::filesystem::is_regular_file(tmp_path, sz_ec);
    const std::uintmax_t file_sz =
        (!sz_ec && is_reg) ? std::filesystem::file_size(tmp_path, sz_ec) : 0U;
    if (sz_ec || !is_reg || file_sz == 0U) {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      const std::string msg =
          "serializeAsArchiveAndFlushToURL produced an empty or missing archive file";
      if (error_out != nullptr) {
        *error_out = msg;
      }
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu, "PipelineCache: {} ('{}')", msg,
                     output_path.string());
      return false;
    }

    // Compute SHA-256 over the staged archive BEFORE atomic rename so the companion .xmeta
    // integrity manifest matches the published file byte-for-byte.
    std::uint64_t hashed_size = 0U;
    std::string sha256_hex;
    if (!ComputeFileSha256Hex(tmp_path, &hashed_size, &sha256_hex) || hashed_size != file_sz) {
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      const std::string msg = "Failed to compute SHA-256 checksum for serialized MTL4Archive";
      if (error_out != nullptr) {
        *error_out = msg;
      }
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu, "PipelineCache: {} ('{}')", msg,
                     output_path.string());
      return false;
    }

    // Atomic POSIX rename() inside the same parent directory guarantees crash-safe updates and
    // preserves any existing open mmap/inode held by a loaded MTL4Archive until release.
    if (::rename(tmp_path.c_str(), output_path.c_str()) != 0) {
      const int saved_errno = errno;
      std::error_code rm_ec;
      std::filesystem::remove(tmp_path, rm_ec);
      const std::string msg = "Atomic rename('" + tmp_path.string() + "' -> '" +
                              output_path.string() + "') failed: " + std::strerror(saved_errno);
      if (error_out != nullptr) {
        *error_out = msg;
      }
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu, "PipelineCache: {}", msg);
      return false;
    }

    if (!WriteShaderArchiveSidecarAtomic(output_path, static_cast<std::uint64_t>(file_sz),
                                         sha256_hex, gpu_family_tag, tmp_seq)) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "PipelineCache: failed to write .xmeta integrity manifest for '{}'",
                     output_path.string());
    }

    if (out_bytes_written != nullptr) {
      *out_bytes_written = static_cast<std::uint64_t>(file_sz);
    }
    return true;
  }
}

constexpr std::uint32_t k_max_archive_shards = 64U;

[[nodiscard]] std::filesystem::path BuildShaderArchiveShardPath(
    const std::filesystem::path& primary_path, std::uint32_t shard_index) {
  if (shard_index == 0U || primary_path.empty()) {
    return primary_path;
  }
  const std::string ext = primary_path.extension().string();
  const std::string stem = primary_path.stem().string();
  char suffix[16]{};
  (void)std::snprintf(suffix, sizeof(suffix), ".s%03u", static_cast<unsigned>(shard_index));
  const std::string filename = stem + suffix + ext;
  return primary_path.has_parent_path() ? (primary_path.parent_path() / filename)
                                        : std::filesystem::path(filename);
}

// macOS 27.2.1 / Metal 4.1 pitfall (#44):
// `MTL4PipelineDataSetSerializer::serializeAsArchiveAndFlushToURL:` drains the serializer on flush.
// Writing repeated mid-session or cross-session flushes back over the same primary `.mtl4archive`
// file silently destroys earlier harvested binaries. Keep the primary file intact once populated
// and persist subsequent drained delta batches as additive
// `.s001..s064.mtl4archive` shards loaded together in `MTL4CompilerTaskOptions.lookupArchives`.
[[nodiscard]] std::filesystem::path ResolveNextFlushArchivePath(
    const std::filesystem::path& primary_path) {
  std::error_code ec;
  if (!std::filesystem::is_regular_file(primary_path, ec) || ec) {
    return primary_path;
  }
  for (std::uint32_t idx = 1U; idx <= k_max_archive_shards; ++idx) {
    const std::filesystem::path candidate = BuildShaderArchiveShardPath(primary_path, idx);
    ec.clear();
    if (!std::filesystem::is_regular_file(candidate, ec) || ec) {
      return candidate;
    }
  }
  return BuildShaderArchiveShardPath(primary_path, k_max_archive_shards);
}

void RemoveArchiveShards(const std::filesystem::path& primary_path, std::string_view reason) {
  for (std::uint32_t idx = 1U; idx <= k_max_archive_shards; ++idx) {
    const std::filesystem::path shard_path = BuildShaderArchiveShardPath(primary_path, idx);
    std::error_code ec;
    if (std::filesystem::exists(shard_path, ec) && !ec) {
      (void)RemoveCorruptShaderArchiveFile(shard_path, reason);
    }
  }
}

[[nodiscard]] id<MTLRenderPipelineState> LookupRenderPipelineInArchives(
    NSArray<id<MTL4Archive>>* archives, MTL4PipelineDescriptor* desc) {
  if (archives == nil || desc == nil) {
    return nil;
  }
  for (id<MTL4Archive> arch in archives) {
    id<MTLRenderPipelineState> pso = [arch newRenderPipelineStateWithDescriptor:desc error:nullptr];
    if (pso != nil) {
      return pso;
    }
  }
  return nil;
}

[[nodiscard]] id<MTLComputePipelineState> LookupComputePipelineInArchives(
    NSArray<id<MTL4Archive>>* archives, MTL4ComputePipelineDescriptor* desc) {
  if (archives == nil || desc == nil) {
    return nil;
  }
  for (id<MTL4Archive> arch in archives) {
    id<MTLComputePipelineState> pso = [arch newComputePipelineStateWithDescriptor:desc
                                                                            error:nullptr];
    if (pso != nil) {
      return pso;
    }
  }
  return nil;
}

struct LoadedArchiveOutcome {
  NSArray<id<MTL4Archive>>* archives = nil;
  MTL4CompilerTaskOptions* task_options = nil;
  bool loaded = false;
  bool recovered_corrupt = false;
  double load_ms = 0.0;
  std::uint64_t bytes_on_disk = 0U;
};

[[nodiscard]] bool IsMetalShaderValidationEnabled() noexcept {
  const char* env = std::getenv("MTL_SHADER_VALIDATION");
  return env != nullptr && std::strcmp(env, "1") == 0;
}

[[nodiscard]] LoadedArchiveOutcome LoadLookupArchiveFromDisk(
    id<MTLDevice> device, const std::filesystem::path& archive_path,
    std::string_view expected_gpu_family) {
  LoadedArchiveOutcome out{};
  if (device == nil || archive_path.empty()) {
    return out;
  }

  const auto try_load_one = [&](const std::filesystem::path& path, bool is_primary,
                                NSMutableArray<id<MTL4Archive>>* loaded_list) -> bool {
    const ShaderArchiveInspection inspection = InspectShaderArchiveFile(path);
    if (inspection.status == ShaderArchiveFileStatus::kNotFound) {
      return false;
    }

    if (inspection.status != ShaderArchiveFileStatus::kValidCandidate) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "PipelineCache: corrupt/invalid MTL4Archive '{}' ({}); removing and falling "
                     "back to cold compile",
                     path.string(), inspection.detail);
      if (inspection.status != ShaderArchiveFileStatus::kNotRegularFile) {
        (void)RemoveCorruptShaderArchiveFile(path, inspection.detail);
      }
      if (is_primary) {
        RemoveArchiveShards(archive_path, inspection.detail);
      }
      out.recovered_corrupt = true;
      return false;
    }

    std::string sidecar_err;
    if (!VerifyShaderArchiveSidecar(path, inspection.file_size_bytes, expected_gpu_family,
                                    &sidecar_err)) {
      XELLO_LOG_WARN(
          xello::base::LogCategory::kGpu,
          "PipelineCache: MTL4Archive '{}' failed .xmeta verification ({}); quarantining "
          "and rebuilding cleanly",
          path.string(), sidecar_err);
      (void)RemoveCorruptShaderArchiveFile(path, sidecar_err);
      if (is_primary) {
        RemoveArchiveShards(archive_path, sidecar_err);
      }
      out.recovered_corrupt = true;
      return false;
    }

    // Pitfall #2: [MTLDevice newArchiveWithURL:error:] fails under MTL_SHADER_VALIDATION=1 on
    // macOS 27.2.1. Fall back cleanly to live MTL4Compiler without deleting the valid archive!
    if (IsMetalShaderValidationEnabled()) {
      if (is_primary) {
        XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
                       "PipelineCache: skipping MTL4Archive reload for '{}' under "
                       "MTL_SHADER_VALIDATION=1 (preserving on-disk archive)",
                       path.string());
      }
      out.bytes_on_disk += inspection.file_size_bytes;
      return false;
    }

    const auto t0 = std::chrono::steady_clock::now();
    NSString* ns_path = [NSString stringWithUTF8String:path.string().c_str()];
    NSURL* url = [NSURL fileURLWithPath:ns_path];
    NSError* arch_err = nil;
    id<MTL4Archive> loaded = [device newArchiveWithURL:url error:&arch_err];
    const auto t1 = std::chrono::steady_clock::now();
    out.load_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    if (loaded == nil) {
      const std::string err_str = FormatNsError(arch_err, "MTLDevice newArchiveWithURL failed");
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "PipelineCache: could not load MTL4Archive '{}' ({}); removing corrupt/"
                     "incompatible archive and falling back to cold compile",
                     path.string(), err_str);
      (void)RemoveCorruptShaderArchiveFile(path, err_str);
      if (is_primary) {
        RemoveArchiveShards(archive_path, err_str);
      }
      out.recovered_corrupt = true;
      return false;
    }

    loaded.label = [NSString stringWithUTF8String:path.filename().string().c_str()];
    [loaded_list addObject:loaded];
    out.bytes_on_disk += inspection.file_size_bytes;
    return true;
  };

  @autoreleasepool {
    NSMutableArray<id<MTL4Archive>>* loaded_list = [[NSMutableArray alloc] init];
    (void)try_load_one(archive_path, /*is_primary=*/true, loaded_list);
    if (!out.recovered_corrupt) {
      for (std::uint32_t idx = 1U; idx <= k_max_archive_shards; ++idx) {
        const std::filesystem::path shard_path = BuildShaderArchiveShardPath(archive_path, idx);
        std::error_code ec;
        if (!std::filesystem::exists(shard_path, ec) || ec) {
          continue;
        }
        (void)try_load_one(shard_path, /*is_primary=*/false, loaded_list);
      }
    }

    if (loaded_list.count == 0U) {
      return out;
    }

    NSArray<id<MTL4Archive>>* immutable_archives = [loaded_list copy];
    MTL4CompilerTaskOptions* opts = [[MTL4CompilerTaskOptions alloc] init];
    opts.lookupArchives = immutable_archives;
    out.archives = immutable_archives;
    out.task_options = opts;
    out.loaded = true;

    XELLO_LOG_INFO(xello::base::LogCategory::kGpu,
                   "PipelineCache: loaded persistent MTL4Archive '{}' ({} shard(s), {} bytes in "
                   "{:.2f} ms)",
                   archive_path.string(), static_cast<std::size_t>(immutable_archives.count),
                   out.bytes_on_disk, out.load_ms);
    return out;
  }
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
        (static_cast<std::size_t>(k.packed_blend_modes) | (k.rov_edram_mode ? (1ULL << 16U) : 0U) |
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
};

struct RenderPipelineKeyHash {
  [[nodiscard]] std::size_t operator()(const RenderPipelineKey& k) const noexcept {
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
  [[nodiscard]] std::size_t operator()(const PsVariantKey& k) const noexcept {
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

[[nodiscard]] ShaderVariantKey MakeShaderVariantKey(std::uint64_t hash,
                                                    const ucode::EmitOptions& opts) {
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

[[nodiscard]] bool IsCanonicalDefaultEmitOptions(const ucode::EmitOptions& opts,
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

[[nodiscard]] constexpr BasePipelineKey MakeBasePipelineKey(const RenderPipelineKey& canonical_key,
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

struct GuestTessPipelineKey {
  RenderPipelineKey render_key{};
  bool is_line_patch = false;

  [[nodiscard]] bool operator==(const GuestTessPipelineKey&) const noexcept = default;
};

struct GuestTessPipelineKeyHash {
  [[nodiscard]] std::size_t operator()(const GuestTessPipelineKey& k) const noexcept {
    const std::size_t h = RenderPipelineKeyHash{}(k.render_key);
    return k.is_line_patch ? (h ^ 0x517CC1B727220A95ULL) : h;
  }
};

struct GuestTessBasePipelineKey {
  BasePipelineKey base_key{};
  bool is_line_patch = false;

  [[nodiscard]] constexpr bool operator==(const GuestTessBasePipelineKey&) const noexcept = default;
};

struct GuestTessBasePipelineKeyHash {
  [[nodiscard]] std::size_t operator()(const GuestTessBasePipelineKey& k) const noexcept {
    const std::size_t h = BasePipelineKeyHash{}(k.base_key);
    return k.is_line_patch ? (h ^ 0x517CC1B727220A95ULL) : h;
  }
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

struct ShaderVariantKeyHash {
  [[nodiscard]] std::size_t operator()(const ShaderVariantKey& k) const noexcept {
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
};

[[nodiscard]] std::uint32_t ComputeShaderTextureMask(const ucode::ShaderMetadata& md) noexcept {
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

constexpr std::uint64_t k_hitch_threshold_ns = 100'000'000ULL;  // 100.0 ms

void DispatchDetachedUtilityBlock(dispatch_queue_t queue, dispatch_block_t body) {
  dispatch_block_t qos_block =
      dispatch_block_create_with_qos_class(DISPATCH_BLOCK_DETACHED, QOS_CLASS_UTILITY, 0, body);
  if (qos_block != nullptr) {
    dispatch_async(queue, qos_block);
  } else {
    dispatch_async(queue, body);
  }
}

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

}  // namespace

// =============================================================================
// Phase 8 Wave 8A: Persistent Metal 4.1 Shader Archive Helpers & CVars
// =============================================================================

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

void RegisterShaderCacheCVars() {
  auto& reg = xello::base::CVarRegistry::Instance();
  (void)reg.Register<bool>("gpu", "shader_cache_enabled", true,
                           "Enable persistent per-TitleID Metal 4.1 MTL4Archive shader cache");
  (void)reg.Register<std::string>("gpu", "shader_cache_dir", std::string{},
                                  "Override directory for per-TitleID .mtl4archive caches "
                                  "(empty => ~/Library/Caches/com.xello.emulator/shaders)");
  std::scoped_lock lock(g_compiler_cvar_mutex);
  const bool already_present = reg.Find("gpu.compiler_threads").has_value();
  auto threads_cvar = reg.Register<std::uint64_t>(
      "gpu", "compiler_threads", k_default_compiler_threads,
      "Maximum concurrent background MTL4Compiler worker threads (1-8)");
  g_cached_compiler_threads.store(ClampCompilerThreads(threads_cvar.Get()),
                                  std::memory_order_relaxed);
  if (!already_present || !g_compiler_cvar_callback_registered.load(std::memory_order_acquire)) {
    threads_cvar.AddChangeCallback([](const xello::base::CVarSnapshot& snap) {
      if (const auto* val = std::get_if<std::uint64_t>(&snap.value)) {
        g_cached_compiler_threads.store(ClampCompilerThreads(*val), std::memory_order_relaxed);
        NotifyAllCompilerGates();
      }
    });
    g_compiler_cvar_callback_registered.store(true, std::memory_order_release);
  }
}

bool IsShaderCacheEnabled() noexcept {
  try {
    const auto val = xello::base::CVarRegistry::Instance().Get<bool>(k_shader_cache_enabled_cvar);
    return val.value_or(true);
  } catch (...) {
    return true;
  }
}

std::uint32_t GetConfiguredCompilerThreads() noexcept {
  try {
    const auto val =
        xello::base::CVarRegistry::Instance().Get<std::uint64_t>("gpu.compiler_threads");
    if (val.has_value()) {
      const std::uint32_t clamped = ClampCompilerThreads(*val);
      g_cached_compiler_threads.store(clamped, std::memory_order_relaxed);
      return clamped;
    }
    RegisterShaderCacheCVars();
  } catch (...) {
    return ClampCompilerThreads(g_cached_compiler_threads.load(std::memory_order_relaxed));
  }
  return ClampCompilerThreads(g_cached_compiler_threads.load(std::memory_order_relaxed));
}

std::filesystem::path DefaultShaderCacheDirectory() {
  return ResolveUserHomeDirectory() / "Library" / "Caches" / "com.xello.emulator" / "shaders";
}

std::filesystem::path ResolveShaderCacheDirectory(
    const std::filesystem::path& explicit_override_dir) {
  if (!explicit_override_dir.empty()) {
    return ExpandHomePrefix(explicit_override_dir);
  }
  const auto cvar_dir =
      xello::base::CVarRegistry::Instance().Get<std::string>(k_shader_cache_dir_cvar);
  if (cvar_dir.has_value() && !cvar_dir->empty()) {
    return ExpandHomePrefix(std::filesystem::path(*cvar_dir));
  }
  return DefaultShaderCacheDirectory();
}

std::string_view DetectGpuFamilyTag(const Metal4HardwareCapabilities& caps) noexcept {
  if (caps.supports_apple11) {
    return "apple11";
  }
  if (caps.supports_apple10) {
    return "apple10";
  }
  if (caps.supports_apple9) {
    return "apple9";
  }
  return "unknown";
}

std::string_view DetectRuntimeGpuFamilyTag() noexcept {
  return DetectGpuFamilyTag(ProbeMetal4Capabilities());
}

std::filesystem::path BuildShaderArchivePath(const std::filesystem::path& cache_dir,
                                             std::uint32_t title_id,
                                             std::string_view gpu_family_tag) {
  std::array<char, 16U> hex_buf{};
  (void)std::snprintf(hex_buf.data(), hex_buf.size(), "%08X", title_id);

  std::string sanitized_tag;
  sanitized_tag.reserve(gpu_family_tag.size());
  for (const char ch : gpu_family_tag) {
    const auto uch = static_cast<unsigned char>(ch);
    if (std::isalnum(uch) != 0 || ch == '-' || ch == '_') {
      sanitized_tag.push_back(static_cast<char>(std::tolower(uch)));
    }
  }
  if (sanitized_tag.empty()) {
    sanitized_tag = "unknown";
  }

  std::string filename = std::string(hex_buf.data()) + "_" + sanitized_tag + ".mtl4archive";
  if (cache_dir.empty()) {
    return {std::move(filename)};
  }
  return cache_dir / filename;
}

std::filesystem::path BuildShaderArchiveMetaPath(const std::filesystem::path& archive_path) {
  if (archive_path.empty()) {
    return {};
  }
  return {archive_path.string() + ".xmeta"};
}

ShaderArchiveInspection InspectShaderArchiveFile(
    const std::filesystem::path& archive_path) noexcept {
  try {
    ShaderArchiveInspection out{};
    if (archive_path.empty()) {
      out.status = ShaderArchiveFileStatus::kNotFound;
      out.detail = "empty path";
      return out;
    }

    std::error_code ec;
    const bool exists = std::filesystem::exists(archive_path, ec);
    if (ec) {
      out.status = ShaderArchiveFileStatus::kIoError;
      out.detail = "filesystem exists check failed: " + ec.message();
      return out;
    }
    if (!exists) {
      out.status = ShaderArchiveFileStatus::kNotFound;
      return out;
    }

    const bool is_reg = std::filesystem::is_regular_file(archive_path, ec);
    if (ec) {
      out.status = ShaderArchiveFileStatus::kIoError;
      out.detail = "filesystem regular-file check failed: " + ec.message();
      return out;
    }
    if (!is_reg) {
      out.status = ShaderArchiveFileStatus::kNotRegularFile;
      out.detail = "path is not a regular file";
      return out;
    }

    const std::uintmax_t sz = std::filesystem::file_size(archive_path, ec);
    if (ec) {
      out.status = ShaderArchiveFileStatus::kIoError;
      out.detail = "filesystem file_size failed: " + ec.message();
      return out;
    }
    out.file_size_bytes = static_cast<std::uint64_t>(sz);
    if (out.file_size_bytes < k_min_shader_archive_bytes) {
      out.status = ShaderArchiveFileStatus::kTooSmall;
      out.detail = "file truncated (< 64 bytes)";
      return out;
    }

    std::ifstream in(archive_path, std::ios::binary);
    if (!in.is_open()) {
      out.status = ShaderArchiveFileStatus::kIoError;
      out.detail = "unable to open archive for reading";
      return out;
    }

    std::array<std::uint8_t, 16U> header{};
    if (!in.read(reinterpret_cast<char*>(header.data()),
                 static_cast<std::streamsize>(header.size()))) {
      out.status = ShaderArchiveFileStatus::kIoError;
      out.detail = "unable to read archive header bytes";
      return out;
    }

    const bool all_zero_magic =
        (header[0] == 0x00U && header[1] == 0x00U && header[2] == 0x00U && header[3] == 0x00U);
    const bool all_ff_magic =
        (header[0] == 0xFFU && header[1] == 0xFFU && header[2] == 0xFFU && header[3] == 0xFFU);
    if (all_zero_magic || all_ff_magic) {
      out.status = ShaderArchiveFileStatus::kInvalidHeader;
      out.detail = "archive header is all-zero or all-0xFF";
      return out;
    }

    // Strict magic-header allowlist: ONLY genuine Apple Metal / MTL4Archive / Mach-O binary headers
    // are eligible. Arbitrary binary payloads (e.g. 0xDEADBEEF) MUST be rejected pre-flight so
    // malformed offsets are never handed to [MTLDevice newArchiveWithURL:error:] (CRIT-01).
    const bool is_mtl_magic =
        (header[0] == 'M' && header[1] == 'T' && header[2] == 'L' &&
         ((header[3] >= 'A' && header[3] <= 'Z') || (header[3] >= '0' && header[3] <= '9')));
    const bool is_known_binary_magic =
        (header[0] == 0xCBU && header[1] == 0xFEU && header[2] == 0xBAU && header[3] == 0xBEU) ||
        (header[0] == 0xBEU && header[1] == 0xBAU && header[2] == 0xFEU && header[3] == 0xCBU) ||
        (header[0] == 0xCAU && header[1] == 0xFEU && header[2] == 0xBAU && header[3] == 0xBEU) ||
        (header[0] == 0xBEU && header[1] == 0xBAU && header[2] == 0xFEU && header[3] == 0xCAU) ||
        (header[0] == 0xCFU && header[1] == 0xFAU && header[2] == 0xEDU && header[3] == 0xFEU) ||
        (header[0] == 0xFEU && header[1] == 0xEDU && header[2] == 0xFAU && header[3] == 0xCFU);
    if (is_mtl_magic || is_known_binary_magic) {
      out.status = ShaderArchiveFileStatus::kValidCandidate;
      return out;
    }

    bool all_printable_ascii = true;
    for (const std::uint8_t b : header) {
      const bool is_ascii_text =
          (b == '\t' || b == '\n' || b == '\r' || (b >= 0x20U && b <= 0x7EU));
      if (!is_ascii_text) {
        all_printable_ascii = false;
        break;
      }
    }
    out.status = ShaderArchiveFileStatus::kInvalidHeader;
    out.detail = all_printable_ascii ? "plain-text file is not a binary MTL4Archive"
                                     : "unrecognized binary magic header (not a valid MTL4Archive)";
    return out;
  } catch (...) {
    return ShaderArchiveInspection{
        .status = ShaderArchiveFileStatus::kIoError,
        .file_size_bytes = 0U,
        .detail = {},
    };
  }
}

bool RemoveCorruptShaderArchiveFile(const std::filesystem::path& archive_path,
                                    std::string_view reason) noexcept {
  try {
    if (archive_path.empty()) {
      return false;
    }
    std::error_code ec;
    if (!std::filesystem::is_regular_file(archive_path, ec) || ec) {
      return false;
    }
    const bool removed = std::filesystem::remove(archive_path, ec);
    if (ec || !removed) {
      XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                     "PipelineCache: failed to remove corrupt MTL4Archive '{}' ({}): {}",
                     archive_path.string(), reason.empty() ? "corrupt" : reason, ec.message());
      return false;
    }
    // Remove companion .xmeta integrity manifest if present so stale metadata never lingers.
    const std::filesystem::path meta_path = BuildShaderArchiveMetaPath(archive_path);
    std::error_code meta_ec;
    if (std::filesystem::is_regular_file(meta_path, meta_ec) && !meta_ec) {
      (void)std::filesystem::remove(meta_path, meta_ec);
    }
    XELLO_LOG_WARN(xello::base::LogCategory::kGpu,
                   "PipelineCache: removed corrupt MTL4Archive '{}' ({})", archive_path.string(),
                   reason.empty() ? "corrupt" : reason);
    return true;
  } catch (...) {
    return false;
  }
}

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

  static CompilerBundle CreateCompilerBundle(id<MTLDevice> device, bool attach_serializer) {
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
};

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
    {
      std::scoped_lock gate_lock(g_compiler_cvar_mutex);
      std::erase_if(g_registered_compiler_gates, [](const auto& wp) { return wp.expired(); });
      g_registered_compiler_gates.push_back(impl_->compiler_gate);
    }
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

RenderPipelineLookupResult PipelineCache::GetOrCreateRenderPipeline(
    const RenderPipelineKey& raw_key) {
  RenderPipelineLookupResult result{};
  if (!impl_->initialized || impl_->compiler == nil) {
    result.error_message = "PipelineCache is not initialized";
    return result;
  }

  const auto call_t0 = std::chrono::steady_clock::now();
  struct ScopedLatencyGuard {
    Impl* impl = nullptr;
    std::chrono::steady_clock::time_point t0{};
    bool armed = false;
    ~ScopedLatencyGuard() {
      if (armed && impl != nullptr) {
        const auto ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count());
        impl->RecordGetOrCreateLatencyNs(ns);
      }
    }
  } latency_guard{.impl = impl_.get(), .t0 = call_t0, .armed = true};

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
  struct ScopedLatencyGuard {
    Impl* impl = nullptr;
    std::chrono::steady_clock::time_point t0{};
    bool armed = false;
    ~ScopedLatencyGuard() {
      if (armed && impl != nullptr) {
        const auto ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count());
        impl->RecordGetOrCreateLatencyNs(ns);
      }
    }
  } latency_guard{.impl = impl_.get(), .t0 = call_t0, .armed = true};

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

RenderPipelineLookupResult PipelineCache::GetOrCreateGuestMeshPipeline(
    const RenderPipelineKey& raw_key) {
  RenderPipelineLookupResult result{};
  if (!impl_->initialized || impl_->compiler == nil) {
    result.error_message = "PipelineCache is not initialized";
    return result;
  }

  const auto call_t0 = std::chrono::steady_clock::now();
  struct ScopedLatencyGuard {
    Impl* impl = nullptr;
    std::chrono::steady_clock::time_point t0{};
    bool armed = false;
    ~ScopedLatencyGuard() {
      if (armed && impl != nullptr) {
        const auto ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count());
        impl->RecordGetOrCreateLatencyNs(ns);
      }
    }
  } latency_guard{.impl = impl_.get(), .t0 = call_t0, .armed = true};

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
  struct ScopedLatencyGuard {
    Impl* impl = nullptr;
    std::chrono::steady_clock::time_point t0{};
    bool armed = false;
    ~ScopedLatencyGuard() {
      if (armed && impl != nullptr) {
        const auto ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count());
        impl->RecordGetOrCreateLatencyNs(ns);
      }
    }
  } latency_guard{.impl = impl_.get(), .t0 = call_t0, .armed = true};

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
  struct ScopedLatencyGuard {
    Impl* impl = nullptr;
    std::chrono::steady_clock::time_point t0{};
    bool armed = false;
    ~ScopedLatencyGuard() {
      if (armed && impl != nullptr) {
        const auto ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           std::chrono::steady_clock::now() - t0)
                                           .count());
        impl->RecordGetOrCreateLatencyNs(ns);
      }
    }
  } latency_guard{.impl = impl_.get(), .t0 = call_t0, .armed = true};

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

void PipelineCache::WaitForPendingSpecializations() {
  if (impl_ && impl_->spec_group != nil) {
    dispatch_group_wait(impl_->spec_group, DISPATCH_TIME_FOREVER);
  }
}

std::uint64_t PipelineCache::SpecializationGeneration() const noexcept {
  return impl_->specialization_generation.load(std::memory_order_acquire);
}

bool PipelineCache::OpenTitleArchive(std::uint32_t title_id,
                                     const std::filesystem::path& optional_cache_dir) {
  XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu, "metal4_pipeline_cache_open_title_archive");

  RegisterShaderCacheCVars();

  id<MTLDevice> device = nil;
  std::uint32_t prev_title_id = 0U;
  bool config_serializer_enabled = false;
  std::string_view family_tag = "unknown";
  {
    std::scoped_lock lock(impl_->mutex);
    if (!impl_->initialized || impl_->context == nullptr || impl_->context->impl() == nullptr ||
        impl_->context->impl()->device == nil) {
      return false;
    }
    device = impl_->context->impl()->device;
    prev_title_id = impl_->active_title_id;
    config_serializer_enabled = impl_->config.enable_pipeline_serializer;
    family_tag = impl_->gpu_family_tag;
  }

  WaitForPendingSpecializations();
  WaitForPendingArchiveFlushes();

  const bool effective_enabled = config_serializer_enabled && IsShaderCacheEnabled();
  if (!effective_enabled) {
    CloseTitleArchive(/*flush_before_close=*/false);
    std::scoped_lock lock(impl_->mutex);
    impl_->archive_enabled = false;
    return false;
  }

  if (prev_title_id != 0U && prev_title_id != title_id) {
    CloseTitleArchive(/*flush_before_close=*/true);
  }

  const std::filesystem::path cache_dir = ResolveShaderCacheDirectory(optional_cache_dir);
  const std::filesystem::path target_path = BuildShaderArchivePath(cache_dir, title_id, family_tag);

  @autoreleasepool {
    bool need_fresh_compiler = false;
    {
      std::scoped_lock lock(impl_->mutex);
      need_fresh_compiler =
          (impl_->serializer == nil) || (impl_->pipelines_harvested_in_serializer > 0U);
    }

    Impl::CompilerBundle fresh_bundle{};
    id<MTL4Compiler> fresh_lib_compiler = nil;
    if (need_fresh_compiler) {
      fresh_bundle = Impl::CreateCompilerBundle(device, /*attach_serializer=*/true);
      if (fresh_bundle.compiler == nil) {
        return false;
      }
      {
        std::shared_lock lock(impl_->mutex);
        if (impl_->library_compiler == nil || impl_->library_compiler == impl_->compiler) {
          fresh_lib_compiler =
              Impl::CreateCompilerBundle(device, /*attach_serializer=*/false).compiler;
        }
      }
    }

    const LoadedArchiveOutcome loaded = LoadLookupArchiveFromDisk(device, target_path, family_tag);

    // Enforce lock ordering invariant: flush_mutex -> compiler_serializer_mutex -> mutex.
    std::unique_lock flush_lock(impl_->flush_mutex);
    std::unique_lock serializer_lock(impl_->compiler_serializer_mutex);
    std::scoped_lock lock(impl_->mutex);
    if (need_fresh_compiler) {
      impl_->compiler = fresh_bundle.compiler;
      impl_->serializer = fresh_bundle.serializer;
      if (fresh_lib_compiler != nil) {
        impl_->library_compiler = fresh_lib_compiler;
      } else if (impl_->library_compiler == nil || impl_->library_compiler == impl_->compiler) {
        impl_->library_compiler = impl_->compiler;
      }
      impl_->pipelines_harvested_in_serializer = 0U;
      impl_->pipelines_harvested_at_last_flush = 0U;
    }
    impl_->active_title_id = title_id;
    impl_->active_archive_path = target_path;
    impl_->archive_path_str = target_path.string();
    impl_->archive_enabled = (impl_->serializer != nil);
    impl_->lookup_archives = loaded.archives;
    impl_->task_options = loaded.task_options;
    impl_->archive_loaded = loaded.loaded;
    impl_->archive_load_ms = loaded.load_ms;
    impl_->archive_bytes_on_disk = loaded.bytes_on_disk;
    if (loaded.recovered_corrupt) {
      ++impl_->archive_corrupt_recoveries;
    }
    return true;
  }
}

void PipelineCache::CloseTitleArchive(bool flush_before_close) {
  if (!impl_ || !impl_->initialized) {
    return;
  }

  WaitForPendingSpecializations();
  WaitForPendingArchiveFlushes();

  if (flush_before_close && !IsMetalShaderValidationEnabled()) {
    bool should_flush = false;
    {
      std::scoped_lock lock(impl_->mutex);
      should_flush =
          impl_->archive_enabled && !impl_->active_archive_path.empty() &&
          impl_->serializer != nil &&
          impl_->pipelines_harvested_in_serializer > impl_->pipelines_harvested_at_last_flush;
    }
    if (should_flush) {
      (void)FlushTitleArchiveSync();
    }
  }

  @autoreleasepool {
    // Enforce lock ordering invariant: flush_mutex -> compiler_serializer_mutex -> mutex.
    std::unique_lock flush_lock(impl_->flush_mutex);
    std::unique_lock serializer_lock(impl_->compiler_serializer_mutex);
    std::scoped_lock lock(impl_->mutex);
    ++impl_->cache_generation;
    impl_->async_flush_in_flight.store(false, std::memory_order_release);
    if (impl_->context != nullptr && impl_->context->impl() != nullptr) {
      auto* ctx_impl = impl_->context->impl();
      for (id<MTLRenderPipelineState> pso : impl_->handle_table) {
        if (pso != nil) {
          ctx_impl->RetireObject(pso);
        }
      }
      for (const auto& [bkey, bentry] : impl_->unspecialized_guest_mesh_psos) {
        (void)bkey;
        if (bentry.pso != nil) {
          ctx_impl->RetireObject(bentry.pso);
        }
      }
      for (const auto& [tkey, tentry] : impl_->unspecialized_guest_tess_psos) {
        (void)tkey;
        if (tentry.pso != nil) {
          ctx_impl->RetireObject(tentry.pso);
        }
      }
      for (id<MTLComputePipelineState> cpso : impl_->compute_handle_table) {
        if (cpso != nil) {
          ctx_impl->RetireObject(cpso);
        }
      }
    }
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
    impl_->active_title_id = 0U;
    impl_->active_archive_path.clear();
    impl_->archive_path_str.clear();
    impl_->lookup_archives = nil;
    impl_->task_options = nil;
    impl_->archive_loaded = false;
    impl_->archive_load_ms = 0.0;
    impl_->archive_bytes_on_disk = 0U;
  }
}

bool PipelineCache::FlushTitleArchiveSync(std::string* error_out) {
  if (!impl_) {
    if (error_out != nullptr) {
      *error_out = "PipelineCache is not initialized";
    }
    return false;
  }

  WaitForPendingSpecializations();

  std::scoped_lock flush_lock(impl_->flush_mutex);

  id<MTL4PipelineDataSetSerializer> ser = nil;
  std::filesystem::path target_path;
  std::string_view family_tag = "unknown";
  std::uint64_t harvested_count = 0U;
  std::uint64_t last_flushed_count = 0U;
  bool already_loaded = false;
  {
    std::shared_lock lock(impl_->mutex);
    if (!impl_->initialized || !impl_->archive_enabled || impl_->serializer == nil ||
        impl_->active_archive_path.empty()) {
      if (error_out != nullptr) {
        *error_out = "Title shader archive is not open or serializer is disabled";
      }
      return false;
    }
    ser = impl_->serializer;
    target_path = impl_->active_archive_path;
    family_tag = impl_->gpu_family_tag;
    harvested_count = impl_->pipelines_harvested_in_serializer;
    last_flushed_count = impl_->pipelines_harvested_at_last_flush;
    already_loaded = impl_->archive_loaded;
  }

  if (harvested_count == 0U) {
    std::error_code ec;
    if (already_loaded && std::filesystem::is_regular_file(target_path, ec) && !ec) {
      return true;
    }
    if (error_out != nullptr) {
      *error_out = "No pipelines harvested to serialize into MTL4Archive";
    }
    return false;
  }

  {
    std::error_code ec;
    if (harvested_count <= last_flushed_count &&
        std::filesystem::is_regular_file(target_path, ec) && !ec) {
      return true;
    }
  }

  const std::filesystem::path write_path = ResolveNextFlushArchivePath(target_path);
  const bool wrote_primary = (write_path == target_path);
  std::uint64_t bytes_written = 0U;
  if (!FlushSerializerToPathAtomic(ser, &impl_->compiler_serializer_mutex, write_path, family_tag,
                                   impl_->flush_tmp_seq, &bytes_written, error_out,
                                   /*allow_empty_noop=*/!wrote_primary)) {
    return false;
  }

  {
    std::scoped_lock lock(impl_->mutex);
    ++impl_->archive_flush_count;
    if (impl_->active_archive_path == target_path) {
      impl_->archive_bytes_on_disk =
          wrote_primary ? bytes_written : (impl_->archive_bytes_on_disk + bytes_written);
      impl_->pipelines_harvested_at_last_flush =
          std::max(impl_->pipelines_harvested_at_last_flush, harvested_count);
    }
  }
  return true;
}

bool PipelineCache::FlushTitleArchiveAsync() {
  if (!impl_) {
    return false;
  }

  id<MTL4PipelineDataSetSerializer> captured_ser = nil;
  std::filesystem::path captured_path;
  std::string_view captured_family = "unknown";
  std::uint64_t captured_harvested = 0U;
  std::uint64_t captured_gen = 0U;
  dispatch_queue_t q = nil;
  dispatch_group_t g = nil;
  {
    std::shared_lock lock(impl_->mutex);
    if (impl_->shutting_down.load(std::memory_order_acquire) || !impl_->initialized ||
        !impl_->archive_enabled || impl_->serializer == nil || impl_->active_archive_path.empty() ||
        impl_->flush_queue == nil || impl_->flush_group == nil ||
        impl_->pipelines_harvested_in_serializer == 0U) {
      return false;
    }
    // Skip redundant archive disk writes when zero new binaries were harvested since the last
    // successful flush and the verified archive file is already present on disk.
    if (impl_->pipelines_harvested_in_serializer <= impl_->pipelines_harvested_at_last_flush) {
      std::error_code ec;
      if (std::filesystem::is_regular_file(impl_->active_archive_path, ec) && !ec) {
        return true;
      }
    }
    if (impl_->async_flush_in_flight.exchange(true, std::memory_order_acq_rel)) {
      return true;
    }
    captured_ser = impl_->serializer;
    captured_path = impl_->active_archive_path;
    captured_family = impl_->gpu_family_tag;
    captured_harvested = impl_->pipelines_harvested_in_serializer;
    captured_gen = impl_->cache_generation;
    q = impl_->flush_queue;
    g = impl_->flush_group;
    dispatch_group_enter(g);
  }

  Impl* raw_impl = impl_.get();
  DispatchDetachedUtilityBlock(q, ^{
    @autoreleasepool {
      XELLO_SIGNPOST_SCOPE(xello::base::LogCategory::kGpu,
                           "metal4_pipeline_cache_async_archive_flush");
      std::scoped_lock flush_lock(raw_impl->flush_mutex);
      raw_impl->async_flush_in_flight.store(false, std::memory_order_release);
      bool should_flush = false;
      std::uint64_t flush_harvested = captured_harvested;
      {
        std::shared_lock lock(raw_impl->mutex);
        if (!raw_impl->shutting_down.load(std::memory_order_acquire) &&
            raw_impl->cache_generation == captured_gen &&
            raw_impl->active_archive_path == captured_path) {
          if (raw_impl->pipelines_harvested_in_serializer >
              raw_impl->pipelines_harvested_at_last_flush) {
            should_flush = true;
            flush_harvested = raw_impl->pipelines_harvested_in_serializer;
          } else {
            std::error_code ec;
            should_flush = !std::filesystem::is_regular_file(captured_path, ec) || ec;
          }
        }
      }
      if (should_flush) {
        const std::filesystem::path write_path = ResolveNextFlushArchivePath(captured_path);
        const bool wrote_primary = (write_path == captured_path);
        std::uint64_t bytes_written = 0U;
        std::string err;
        const bool flushed = FlushSerializerToPathAtomic(
            captured_ser, &raw_impl->compiler_serializer_mutex, write_path, captured_family,
            raw_impl->flush_tmp_seq, &bytes_written, &err, /*allow_empty_noop=*/!wrote_primary);
        if (flushed) {
          std::scoped_lock lock(raw_impl->mutex);
          ++raw_impl->archive_flush_count;
          if (raw_impl->active_archive_path == captured_path) {
            raw_impl->archive_bytes_on_disk =
                wrote_primary ? bytes_written : (raw_impl->archive_bytes_on_disk + bytes_written);
            raw_impl->pipelines_harvested_at_last_flush =
                std::max(raw_impl->pipelines_harvested_at_last_flush, flush_harvested);
          }
        }
      }
      dispatch_group_leave(g);
    }
  });
  return true;
}

void PipelineCache::WaitForPendingArchiveFlushes() {
  if (impl_ && impl_->flush_group != nil) {
    dispatch_group_wait(impl_->flush_group, DISPATCH_TIME_FOREVER);
  }
}

std::uint32_t PipelineCache::ActiveTitleId() const noexcept {
  std::shared_lock lock(impl_->mutex);
  return impl_->active_title_id;
}

std::filesystem::path PipelineCache::ActiveArchivePath() const {
  std::shared_lock lock(impl_->mutex);
  return impl_->active_archive_path;
}

std::string_view PipelineCache::ActiveGpuFamilyTag() const noexcept {
  std::shared_lock lock(impl_->mutex);
  return impl_->gpu_family_tag;
}

bool PipelineCache::HasLoadedArchive() const noexcept {
  std::shared_lock lock(impl_->mutex);
  return impl_->archive_loaded;
}

std::uint32_t PipelineCache::EffectiveCompilerThreads() const noexcept {
  return GetConfiguredCompilerThreads();
}

std::uint32_t PipelineCache::LastSpecializationWorkerQosClass() const noexcept {
  return impl_ ? impl_->last_worker_qos_class.load(std::memory_order_acquire) : 0U;
}

bool PipelineCache::FlushArchiveToPath(const std::filesystem::path& output_path,
                                       std::string* error_out) const {
  if (!impl_) {
    if (error_out != nullptr) {
      *error_out = "PipelineCache not initialized or serializer disabled";
    }
    return false;
  }

  std::scoped_lock flush_lock(impl_->flush_mutex);

  id<MTL4PipelineDataSetSerializer> ser = nil;
  std::string_view family_tag = "unknown";
  std::uint64_t harvested_count = 0U;
  {
    std::shared_lock lock(impl_->mutex);
    if (!impl_->initialized || impl_->serializer == nil || output_path.empty()) {
      if (error_out != nullptr) {
        *error_out = "PipelineCache not initialized or serializer disabled";
      }
      return false;
    }
    ser = impl_->serializer;
    family_tag = impl_->gpu_family_tag;
    harvested_count = impl_->pipelines_harvested_in_serializer;
  }

  std::uint64_t bytes_written = 0U;
  if (!FlushSerializerToPathAtomic(ser, &impl_->compiler_serializer_mutex, output_path, family_tag,
                                   impl_->flush_tmp_seq, &bytes_written, error_out)) {
    return false;
  }

  {
    std::scoped_lock lock(impl_->mutex);
    ++impl_->archive_flush_count;
    impl_->archive_bytes_on_disk = bytes_written;
    if (impl_->active_archive_path == output_path) {
      impl_->pipelines_harvested_at_last_flush =
          std::max(impl_->pipelines_harvested_at_last_flush, harvested_count);
    }
  }
  return true;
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
