// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "pipeline_cache_internal.h"
#include "xello/base/cvar.h"
#include "xello/base/logging.h"
#include "xello/base/profiling.h"
#include "xello/gpu/metal4/metal4_context.h"

#include <CommonCrypto/CommonDigest.h>
#include <sys/sysctl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace xello::gpu::metal4 {

namespace {

std::mutex g_compiler_cvar_mutex;
std::atomic<bool> g_compiler_cvar_callback_registered{false};
std::atomic<std::uint32_t> g_cached_compiler_threads{
    static_cast<std::uint32_t>(k_default_compiler_threads)};
std::vector<std::weak_ptr<CompilerConcurrencyGate>> g_registered_compiler_gates;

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

}  // namespace

void RegisterCompilerGate(const std::shared_ptr<CompilerConcurrencyGate>& gate) {
  std::scoped_lock gate_lock(g_compiler_cvar_mutex);
  std::erase_if(g_registered_compiler_gates, [](const auto& wp) { return wp.expired(); });
  g_registered_compiler_gates.push_back(gate);
}

std::string_view DetectDeviceGpuFamilyTag(id<MTLDevice> device) noexcept {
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

std::string FormatNsError(NSError* error, std::string_view fallback) {
  if (error == nil) {
    return std::string(fallback);
  }
  NSString* desc = [NSString stringWithFormat:@"%@ (%ld): %@", error.domain ?: @"NSError",
                                              static_cast<long>(error.code),
                                              error.localizedDescription ?: @"(no description)"];
  const char* utf8 = [desc UTF8String];
  return (utf8 != nullptr) ? std::string(utf8) : std::string(fallback);
}

bool IsMetalShaderValidationEnabled() noexcept {
  const char* env = std::getenv("MTL_SHADER_VALIDATION");
  return env != nullptr && std::strcmp(env, "1") == 0;
}

id<MTLRenderPipelineState> LookupRenderPipelineInArchives(NSArray<id<MTL4Archive>>* archives,
                                                          MTL4PipelineDescriptor* desc) {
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

id<MTLComputePipelineState> LookupComputePipelineInArchives(NSArray<id<MTL4Archive>>* archives,
                                                            MTL4ComputePipelineDescriptor* desc) {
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

LoadedArchiveOutcome LoadLookupArchiveFromDisk(id<MTLDevice> device,
                                               const std::filesystem::path& archive_path,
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

// =============================================================================
// Phase 8 Wave 8A: Persistent Metal 4.1 Shader Archive Helpers & CVars
// =============================================================================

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
  // Sprint #15: Never perform filesystem syscalls while holding impl_->mutex.
  std::filesystem::path skip_check_path;
  {
    std::shared_lock lock(impl_->mutex);
    if (impl_->shutting_down.load(std::memory_order_acquire) || !impl_->initialized ||
        !impl_->archive_enabled || impl_->serializer == nil || impl_->active_archive_path.empty() ||
        impl_->flush_queue == nil || impl_->flush_group == nil ||
        impl_->pipelines_harvested_in_serializer == 0U) {
      return false;
    }
    if (impl_->pipelines_harvested_in_serializer <= impl_->pipelines_harvested_at_last_flush) {
      skip_check_path = impl_->active_archive_path;
    }
  }
  if (!skip_check_path.empty()) {
    // Skip redundant archive disk writes when zero new binaries were harvested since the last
    // successful flush and the verified archive file is already present on disk.
    std::error_code ec;
    if (std::filesystem::is_regular_file(skip_check_path, ec) && !ec) {
      return true;
    }
  }
  {
    std::shared_lock lock(impl_->mutex);
    if (impl_->shutting_down.load(std::memory_order_acquire) || !impl_->initialized ||
        !impl_->archive_enabled || impl_->serializer == nil || impl_->active_archive_path.empty() ||
        impl_->flush_queue == nil || impl_->flush_group == nil ||
        impl_->pipelines_harvested_in_serializer == 0U) {
      return false;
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
      bool check_disk_missing = false;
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
            check_disk_missing = true;
          }
        }
      }
      if (check_disk_missing) {
        std::error_code ec;
        should_flush = !std::filesystem::is_regular_file(captured_path, ec) || ec;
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

}  // namespace xello::gpu::metal4
