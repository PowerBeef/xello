// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "primitives/prim_mesh_types.h"
#include "xello/base/cvar.h"
#include "xello/gpu/metal4/mesh_pipeline.h"
#include "xello/gpu/metal4/metal4_context.h"
#include "xello/gpu/metal4/pipeline_cache.h"
#include "xello/gpu/ucode/msl4_emitter.h"
#include "xello/gpu/ucode/ucode.h"
#include "xello/gpu/ucode/ucode_decoder.h"
#include "xello/memory/memory.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread/qos.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <vector>

namespace xello::gpu::metal4 {
namespace {

struct ScopedShaderCacheCVarReset {
  ScopedShaderCacheCVarReset() { RegisterShaderCacheCVars(); }
  ~ScopedShaderCacheCVarReset() {
    auto& reg = xello::base::CVarRegistry::Instance();
    (void)reg.Set<bool>("gpu.shader_cache_enabled", true,
                        xello::base::CVarSource::kRuntimeOverride);
    (void)reg.Set<std::string>("gpu.shader_cache_dir", std::string{},
                               xello::base::CVarSource::kRuntimeOverride);
  }
};

struct ScopedTempDir {
  std::filesystem::path path;

  explicit ScopedTempDir(std::string_view prefix) {
    const auto stamp = static_cast<unsigned long long>(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string name = std::string(prefix) + "_" +
                             std::to_string(static_cast<long long>(::getpid())) + "_" +
                             std::to_string(stamp);
    path = std::filesystem::temp_directory_path() / name;
    std::error_code ec;
    std::filesystem::create_directories(path, ec);
  }

  ~ScopedTempDir() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
};

// Guard for live Metal 4.1 tests: skips cleanly in a restricted sandbox without IOGPU access
// unless XELLO_REQUIRE_GPU=1 forces a hard assertion.
bool RequireLiveMetal4Device() {
  const auto caps = ProbeMetal4Capabilities();
  if (!caps.has_device) {
    const char* req = std::getenv("XELLO_REQUIRE_GPU");
    if (req != nullptr && std::string_view(req) == "1") {
      FAIL("XELLO_REQUIRE_GPU=1 set, but MTLCreateSystemDefaultDevice() returned nil.");
    }
    return false;
  }
  REQUIRE(caps.supports_apple9);
  REQUIRE(caps.supports_metal4);
  REQUIRE(caps.MeetsMinimumFloor());
  return true;
}

class ArchiveTestUcodeBuilder {
 public:
  std::uint32_t AddCf(const ucode::ControlFlowInstruction& cf) {
    const auto idx = static_cast<std::uint32_t>(cfs_.size());
    cfs_.push_back(cf);
    return idx;
  }

  std::uint32_t AddAlu(const ucode::AluInstruction& alu) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeAlu(alu));
    return idx;
  }

  std::uint32_t AddVFetch(const ucode::VertexFetchInstruction& vf) {
    const auto idx = static_cast<std::uint32_t>(body_.size());
    body_.push_back(ucode::EncodeVertexFetch(vf));
    return idx;
  }

  [[nodiscard]] std::vector<std::uint32_t> Build() const {
    std::vector<ucode::ControlFlowInstruction> padded = cfs_;
    if ((padded.size() % 2U) != 0U) {
      padded.push_back(ucode::ControlFlowInstruction{.opcode = ucode::ControlFlowOpcode::kNop});
    }
    const auto cf_slots = static_cast<std::uint32_t>(padded.size() / 2U);
    for (auto& cf : padded) {
      if (ucode::IsControlFlowExec(cf.opcode)) {
        cf.address += cf_slots;
      }
    }

    std::vector<std::uint32_t> out;
    out.reserve((cf_slots + body_.size()) * 3U);
    for (std::size_t i = 0U; i < padded.size(); i += 2U) {
      const ucode::RawInstructionSlot pair = ucode::PackControlFlowPair(
          ucode::EncodeControlFlow(padded[i]), ucode::EncodeControlFlow(padded[i + 1U]));
      out.push_back(pair.dword_0);
      out.push_back(pair.dword_1);
      out.push_back(pair.dword_2);
    }
    for (const auto& slot : body_) {
      out.push_back(slot.dword_0);
      out.push_back(slot.dword_1);
      out.push_back(slot.dword_2);
    }
    return out;
  }

 private:
  std::vector<ucode::ControlFlowInstruction> cfs_;
  std::vector<ucode::RawInstructionSlot> body_;
};

std::vector<std::uint32_t> BuildVariantVertexShaderUcode(int variant_idx) {
  ArchiveTestUcodeBuilder b;
  const std::uint32_t fetch_start = b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 1U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = false,
      .stride = 8U,
      .offset = 0,
  });
  (void)b.AddVFetch(ucode::VertexFetchInstruction{
      .opcode = ucode::FetchOpcode::kVertexFetch,
      .src_reg = 0U,
      .dst_reg = 2U,
      .dst_swiz = 0x688U,
      .const_index = 0U,
      .const_index_sel = 0U,
      .format = ucode::VertexFormat::k32_32_32_32Float,
      .is_mini_fetch = true,
      .stride = 8U,
      .offset = 4,
  });

  const std::uint32_t pos_slot = b.AddAlu(ucode::AluInstruction{
      .vector_opc = ucode::AluVectorOpcode::kMax,
      .vector_dest = 62U,
      .vector_write_mask = 0xFU,
      .export_data = true,
      .src_reg = {1U, 1U, 0U},
  });

  ucode::AluInstruction col_alu{};
  col_alu.vector_opc = ucode::AluVectorOpcode::kMul;
  col_alu.vector_dest = 0U;
  col_alu.vector_write_mask = 0xFU;
  col_alu.export_data = true;
  col_alu.src_reg = {
      2U, static_cast<std::uint8_t>(static_cast<std::uint32_t>(variant_idx + 1) & 0xFFU), 0U};
  col_alu.src_is_const = {false, true, false};
  const std::uint32_t col_slot = b.AddAlu(col_alu);

  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = fetch_start,
      .count = 2U,
      .serialize = 0x5U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kPosition,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExec,
      .address = pos_slot,
      .count = 1U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = col_slot,
      .count = 1U,
  });
  return b.Build();
}

std::vector<std::uint32_t> BuildVariantPixelShaderUcode(int variant_idx) {
  ArchiveTestUcodeBuilder b;
  ucode::AluInstruction out_alu{};
  out_alu.vector_opc = ucode::AluVectorOpcode::kAdd;
  out_alu.vector_dest = 0U;
  out_alu.vector_write_mask = 0xFU;
  out_alu.export_data = true;
  out_alu.src_reg = {
      0U, static_cast<std::uint8_t>(static_cast<std::uint32_t>(variant_idx + 2) & 0xFFU), 0U};
  out_alu.src_is_const = {false, true, false};
  const std::uint32_t out_slot = b.AddAlu(out_alu);

  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kAlloc,
      .alloc_type = ucode::AllocType::kInterpolators,
      .alloc_size = 0U,
  });
  b.AddCf(ucode::ControlFlowInstruction{
      .opcode = ucode::ControlFlowOpcode::kExecEnd,
      .address = out_slot,
      .count = 1U,
  });
  return b.Build();
}

}  // namespace

// =============================================================================
// 1. Pure Sandbox Unit Tests (Zero GPU Requirement — Always Run in Sandbox!)
// =============================================================================

TEST_CASE("Phase 8 Wave 8A: BuildShaderArchivePath and GPU family tag detection",
          "[gpu][metal4][phase8][shader_archive]") {
  // Runtime GPU generation tagging (M6=apple11, M5=apple10, M3/M4=apple9, none=unknown).
  Metal4HardwareCapabilities m6_caps{};
  m6_caps.has_device = true;
  m6_caps.supports_apple9 = true;
  m6_caps.supports_apple10 = true;
  m6_caps.supports_apple11 = true;
  m6_caps.supports_metal4 = true;
  CHECK(DetectGpuFamilyTag(m6_caps) == "apple11");

  Metal4HardwareCapabilities m5_caps = m6_caps;
  m5_caps.supports_apple11 = false;
  CHECK(DetectGpuFamilyTag(m5_caps) == "apple10");

  Metal4HardwareCapabilities m3_caps = m5_caps;
  m3_caps.supports_apple10 = false;
  CHECK(DetectGpuFamilyTag(m3_caps) == "apple9");

  Metal4HardwareCapabilities no_caps{};
  CHECK(DetectGpuFamilyTag(no_caps) == "unknown");

  // Deterministic per-TitleID archive paths: <cache_dir>/<TITLE_ID_HEX8>_<gpu_family>.mtl4archive.
  const std::filesystem::path base_dir("/tmp/xello_shaders");
  const auto halo4_m6 = BuildShaderArchivePath(base_dir, 0x4D530919U, "apple11");
  CHECK(halo4_m6 == base_dir / "4D530919_apple11.mtl4archive");

  const auto halo4_m5 = BuildShaderArchivePath(base_dir, 0x4D530919U, "Apple10");
  CHECK(halo4_m5 == base_dir / "4D530919_apple10.mtl4archive");

  const auto halo4_m3 = BuildShaderArchivePath(base_dir, 0x4D530919U, "apple9");
  CHECK(halo4_m3 == base_dir / "4D530919_apple9.mtl4archive");

  // Archives never collide across GPU generations or TitleIDs.
  CHECK(halo4_m6 != halo4_m5);
  CHECK(halo4_m5 != halo4_m3);
  CHECK(halo4_m6 != BuildShaderArchivePath(base_dir, 0x5454082BU, "apple11"));

  // Leading-zero TitleID formatting, empty cache dir, and tag sanitization against path traversal.
  CHECK(BuildShaderArchivePath(base_dir, 0x0000000FU, "apple11") ==
        base_dir / "0000000F_apple11.mtl4archive");
  CHECK(BuildShaderArchivePath({}, 0x4D5307E6U, "apple11") ==
        std::filesystem::path("4D5307E6_apple11.mtl4archive"));
  CHECK(BuildShaderArchivePath(base_dir, 0x12345678U, "") ==
        base_dir / "12345678_unknown.mtl4archive");
  CHECK(BuildShaderArchivePath(base_dir, 0x12345678U, "../bad/tag") ==
        base_dir / "12345678_badtag.mtl4archive");

  // Default macOS cache location follows ~/Library/Caches/com.xello.emulator/shaders.
  const std::filesystem::path default_dir = DefaultShaderCacheDirectory();
  CHECK(default_dir.filename() == "shaders");
  CHECK(default_dir.parent_path().filename() == "com.xello.emulator");
  CHECK(default_dir.parent_path().parent_path().filename() == "Caches");
  CHECK(default_dir.parent_path().parent_path().parent_path().filename() == "Library");
}

TEST_CASE("Phase 8 Wave 8A: Shader cache CVar registration and directory precedence",
          "[gpu][metal4][phase8][shader_archive]") {
  ScopedShaderCacheCVarReset cvar_guard;

  // Idempotent registration.
  RegisterShaderCacheCVars();
  RegisterShaderCacheCVars();

  auto& reg = xello::base::CVarRegistry::Instance();
  const auto enabled_snap = reg.Find("gpu.shader_cache_enabled");
  REQUIRE(enabled_snap.has_value());
  CHECK(enabled_snap->type == xello::base::CVarType::kBool);
  CHECK(std::get<bool>(enabled_snap->default_value) == true);
  CHECK(IsShaderCacheEnabled());

  const auto dir_snap = reg.Find("gpu.shader_cache_dir");
  REQUIRE(dir_snap.has_value());
  CHECK(dir_snap->type == xello::base::CVarType::kString);
  CHECK(std::get<std::string>(dir_snap->default_value).empty());

  // Default resolution falls back to ~/Library/Caches/com.xello.emulator/shaders.
  CHECK(ResolveShaderCacheDirectory() == DefaultShaderCacheDirectory());

  // CVar directory overrides default.
  REQUIRE(reg.Set<std::string>("gpu.shader_cache_dir", "/tmp/xello-cvar-shader-cache",
                               xello::base::CVarSource::kRuntimeOverride));
  CHECK(ResolveShaderCacheDirectory() == std::filesystem::path("/tmp/xello-cvar-shader-cache"));

  // Explicit override takes precedence over CVar.
  CHECK(ResolveShaderCacheDirectory("/tmp/xello-explicit-shader-cache") ==
        std::filesystem::path("/tmp/xello-explicit-shader-cache"));

  // Leading "~/" expansion works for both CVar and explicit overrides.
  const std::filesystem::path tilde_resolved = ResolveShaderCacheDirectory("~/xello_test_shaders");
  CHECK_FALSE(tilde_resolved.string().starts_with("~/"));
  CHECK(tilde_resolved.filename() == "xello_test_shaders");

  // Disabling via CVar propagates cleanly to IsShaderCacheEnabled().
  REQUIRE(
      reg.Set<bool>("gpu.shader_cache_enabled", false, xello::base::CVarSource::kRuntimeOverride));
  CHECK_FALSE(IsShaderCacheEnabled());
}

TEST_CASE("Phase 8 Wave 8A: Corrupt archive inspection, recovery, and stats invariants",
          "[gpu][metal4][phase8][shader_archive]") {
  ScopedTempDir tmp("xello_shader_archive_unit");
  REQUIRE(std::filesystem::is_directory(tmp.path));

  // 1. Missing & empty paths.
  CHECK(InspectShaderArchiveFile({}).status == ShaderArchiveFileStatus::kNotFound);
  CHECK(InspectShaderArchiveFile(tmp.path / "missing.mtl4archive").status ==
        ShaderArchiveFileStatus::kNotFound);

  // 2. Directory is not a regular file and must never be removed by recovery.
  const auto subdir = tmp.path / "not_a_file.mtl4archive";
  std::filesystem::create_directories(subdir);
  CHECK(InspectShaderArchiveFile(subdir).status == ShaderArchiveFileStatus::kNotRegularFile);
  CHECK_FALSE(RemoveCorruptShaderArchiveFile(subdir, "directory test"));
  CHECK(std::filesystem::is_directory(subdir));

  // 3. Empty & truncated (< 64 B) files are rejected as kTooSmall.
  const auto empty_file = tmp.path / "empty.mtl4archive";
  {
    std::ofstream out(empty_file, std::ios::binary);
  }
  const auto empty_insp = InspectShaderArchiveFile(empty_file);
  CHECK(empty_insp.status == ShaderArchiveFileStatus::kTooSmall);
  CHECK(empty_insp.file_size_bytes == 0U);

  const auto short_file = tmp.path / "short.mtl4archive";
  {
    std::ofstream out(short_file, std::ios::binary);
    out << "NOT_A_VALID_MTL4_ARCHIVE";
  }
  CHECK(InspectShaderArchiveFile(short_file).status == ShaderArchiveFileStatus::kTooSmall);

  // 4. Plain-text garbage >= 64 B, all-zero, and all-0xFF headers are rejected as kInvalidHeader.
  const auto text_file = tmp.path / "text.mtl4archive";
  {
    std::ofstream out(text_file, std::ios::binary);
    const std::string garbage(128U, 'A');
    out.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
  }
  CHECK(InspectShaderArchiveFile(text_file).status == ShaderArchiveFileStatus::kInvalidHeader);
  CHECK(RemoveCorruptShaderArchiveFile(text_file, "plain text test"));
  CHECK_FALSE(std::filesystem::exists(text_file));
  CHECK_FALSE(RemoveCorruptShaderArchiveFile(text_file, "already removed"));

  const auto zero_file = tmp.path / "zero.mtl4archive";
  {
    std::ofstream out(zero_file, std::ios::binary);
    const std::vector<char> zeros(128U, '\0');
    out.write(zeros.data(), static_cast<std::streamsize>(zeros.size()));
  }
  CHECK(InspectShaderArchiveFile(zero_file).status == ShaderArchiveFileStatus::kInvalidHeader);

  const auto ff_file = tmp.path / "ff.mtl4archive";
  {
    std::ofstream out(ff_file, std::ios::binary);
    const std::vector<char> ffs(128U, static_cast<char>(0xFF));
    out.write(ffs.data(), static_cast<std::streamsize>(ffs.size()));
  }
  CHECK(InspectShaderArchiveFile(ff_file).status == ShaderArchiveFileStatus::kInvalidHeader);

  // 5. Valid Metal binary / universal / Mach-O / binary container candidates pass pre-flight.
  const auto check_valid_magic = [&](std::string_view fname, std::array<std::uint8_t, 4U> magic) {
    const auto p = tmp.path / fname;
    std::vector<std::uint8_t> bytes(128U, 0x11U);
    std::ranges::copy(magic, bytes.begin());
    {
      std::ofstream out(p, std::ios::binary);
      out.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    }
    const auto insp = InspectShaderArchiveFile(p);
    CHECK(insp.status == ShaderArchiveFileStatus::kValidCandidate);
    CHECK(insp.file_size_bytes == 128U);
  };
  check_valid_magic("mtlb.mtl4archive", {'M', 'T', 'L', 'B'});
  check_valid_magic("fat_metal.mtl4archive", {0xCBU, 0xFEU, 0xBAU, 0xBEU});
  check_valid_magic("fat_macho.mtl4archive", {0xCAU, 0xFEU, 0xBAU, 0xBEU});
  check_valid_magic("macho64.mtl4archive", {0xCFU, 0xFAU, 0xEDU, 0xFEU});
  // Arbitrary non-allowlisted binary headers (e.g. 0xDEADBEEF) MUST be rejected pre-flight so
  // malformed bytes are never handed to MTLDevice::newArchiveWithURL:error: (CRIT-01).
  {
    const auto deadbeef_path = tmp.path / "opaque_bin.mtl4archive";
    std::vector<std::uint8_t> bytes(128U, 0x11U);
    bytes[0] = 0xDEU;
    bytes[1] = 0xADU;
    bytes[2] = 0xBEU;
    bytes[3] = 0xEFU;
    {
      std::ofstream out(deadbeef_path, std::ios::binary);
      out.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
    }
    CHECK(InspectShaderArchiveFile(deadbeef_path).status ==
          ShaderArchiveFileStatus::kInvalidHeader);
  }

  // 6. Uninitialized PipelineCache stats & archive API guards.
  PipelineCache cache;
  CHECK_FALSE(cache.IsInitialized());
  CHECK_FALSE(cache.HasLoadedArchive());
  CHECK(cache.ActiveTitleId() == 0U);
  CHECK(cache.ActiveArchivePath().empty());
  CHECK(cache.ActiveGpuFamilyTag() == "unknown");
  CHECK_FALSE(cache.OpenTitleArchive(0x4D530919U, tmp.path));
  std::string err;
  CHECK_FALSE(cache.FlushTitleArchiveSync(&err));
  CHECK_FALSE(err.empty());
  CHECK_FALSE(cache.FlushTitleArchiveAsync());
  cache.WaitForPendingArchiveFlushes();
  cache.CloseTitleArchive();

  const PipelineCacheStats stats = cache.Stats();
  CHECK_FALSE(stats.archive_enabled);
  CHECK_FALSE(stats.archive_loaded);
  CHECK(stats.archive_load_ms == 0.0);
  CHECK(stats.archive_lookup_enabled_compiles == 0U);
  CHECK(stats.archive_flush_count == 0U);
  CHECK(stats.archive_bytes_on_disk == 0U);
  CHECK(stats.archive_corrupt_recoveries == 0U);
  CHECK(stats.archive_path.empty());
  cache.Shutdown();
}

// =============================================================================
// 2. Live Metal 4.1 Round-Trip Test (Cleanly SKIPped in Sandbox; Runs on Apple M6)
// =============================================================================

TEST_CASE("Phase 8 Wave 8A: Persistent MTL4Archive harvest, atomic flush, warm reload & recovery",
          "[gpu][metal4][phase8][shader_archive]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  ScopedShaderCacheCVarReset cvar_guard;
  ScopedTempDir tmp("xello_shader_archive_live");
  REQUIRE(std::filesystem::is_directory(tmp.path));

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));
  REQUIRE(ctx.IsInitialized());

  constexpr std::uint32_t k_test_title_id = 0x4D530919U;  // Halo 4 Title ID
  constexpr int k_shader_pair_count = 6;
  const std::string_view expected_family = DetectGpuFamilyTag(ctx.Capabilities());
  REQUIRE(expected_family != "unknown");
  const std::filesystem::path expected_archive_path =
      BuildShaderArchivePath(tmp.path, k_test_title_id, expected_family);

  std::vector<std::vector<std::uint32_t>> vs_programs;
  std::vector<std::vector<std::uint32_t>> ps_programs;
  vs_programs.reserve(k_shader_pair_count);
  ps_programs.reserve(k_shader_pair_count);
  for (int i = 0; i < k_shader_pair_count; ++i) {
    vs_programs.push_back(BuildVariantVertexShaderUcode(i));
    ps_programs.push_back(BuildVariantPixelShaderUcode(i));
  }

  auto compile_all_pairs = [&](PipelineCache& cache, double* out_pso_ms) {
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < k_shader_pair_count; ++i) {
      const ShaderCompileResult vs_res =
          cache.GetOrCompileShader(vs_programs[static_cast<std::size_t>(i)], ShaderType::kVertex);
      REQUIRE(vs_res.ok);
      const ShaderCompileResult ps_res =
          cache.GetOrCompileShader(ps_programs[static_cast<std::size_t>(i)], ShaderType::kPixel);
      REQUIRE(ps_res.ok);

      RenderPipelineKey key{};
      key.vs_hash = vs_res.ucode_hash;
      key.ps_hash = ps_res.ucode_hash;
      key.color_target_mask = 0x1U;
      key.sample_count = 1U;
      key.rasterization_enabled = true;
      key.attachments[0].format = ColorRenderTargetFormat::k_8_8_8_8;
      key.attachments[0].blend_enabled = (i % 2 == 1);
      key.attachments[0].src_rgb = BlendFactor::kSrcAlpha;
      key.attachments[0].dst_rgb = BlendFactor::kOneMinusSrcAlpha;

      const RenderPipelineLookupResult pso_res = cache.GetOrCreateRenderPipeline(key);
      REQUIRE(pso_res.ok);
      CHECK(pso_res.pipeline_handle != 0U);
    }
    cache.WaitForPendingSpecializations();
    const auto t1 = std::chrono::steady_clock::now();
    if (out_pso_ms != nullptr) {
      *out_pso_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
  };

  // ---------------------------------------------------------------------------
  // Step A: Cold launch -> harvest binaries -> atomic Sync & Async flush
  // ---------------------------------------------------------------------------
  double cold_total_ms = 0.0;
  std::uint64_t flushed_file_bytes = 0U;
  {
    PipelineCache cold_cache;
    REQUIRE(cold_cache.Initialize(&ctx));
    CHECK(cold_cache.ActiveGpuFamilyTag() == expected_family);
    REQUIRE(cold_cache.OpenTitleArchive(k_test_title_id, tmp.path));
    CHECK(cold_cache.ActiveTitleId() == k_test_title_id);
    CHECK(cold_cache.ActiveArchivePath() == expected_archive_path);
    CHECK_FALSE(cold_cache.HasLoadedArchive());

    const PipelineCacheStats init_stats = cold_cache.Stats();
    CHECK(init_stats.archive_enabled);
    CHECK_FALSE(init_stats.archive_loaded);
    CHECK(init_stats.archive_path == expected_archive_path.string());

    compile_all_pairs(cold_cache, &cold_total_ms);

    std::string flush_err;
    const bool flushed = cold_cache.FlushTitleArchiveSync(&flush_err);
    INFO("FlushTitleArchiveSync error = " << flush_err);
    REQUIRE(flushed);
    REQUIRE(std::filesystem::is_regular_file(expected_archive_path));
    flushed_file_bytes =
        static_cast<std::uint64_t>(std::filesystem::file_size(expected_archive_path));
    CHECK(flushed_file_bytes >= 64U);

    // Ensure atomic rename left zero stray .tmp files behind.
    for (const auto& entry : std::filesystem::directory_iterator(tmp.path)) {
      CHECK(entry.path().filename().string().find(".tmp.") == std::string::npos);
    }

    const PipelineCacheStats sync_stats = cold_cache.Stats();
    CHECK(sync_stats.compile_failures == 0U);
    CHECK(sync_stats.archive_flush_count == 1U);
    CHECK(sync_stats.archive_bytes_on_disk == flushed_file_bytes);

    // Exercise async Efficiency-core flush and verify Shutdown() cleanly joins without loss/race.
    REQUIRE(cold_cache.FlushTitleArchiveAsync());
    cold_cache.Shutdown();
    REQUIRE(std::filesystem::is_regular_file(expected_archive_path));
    CHECK(std::filesystem::file_size(expected_archive_path) >= 64U);
  }

  // ---------------------------------------------------------------------------
  // Step B: Warm launch -> MTL4Archive reload (< 500 ms) + lookupArchives compile
  // Pitfall #2: Guard archive reload assertions when MTL_SHADER_VALIDATION == "1".
  // ---------------------------------------------------------------------------
  const char* shader_val_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool shader_validation_on =
      (shader_val_env != nullptr && std::strcmp(shader_val_env, "1") == 0);
  double warm_total_ms = 0.0;
  {
    PipelineCache warm_cache;
    REQUIRE(warm_cache.Initialize(&ctx));
    REQUIRE(warm_cache.OpenTitleArchive(k_test_title_id, tmp.path));
    if (!shader_validation_on) {
      CHECK(warm_cache.HasLoadedArchive());

      const PipelineCacheStats loaded_stats = warm_cache.Stats();
      CHECK(loaded_stats.archive_enabled);
      CHECK(loaded_stats.archive_loaded);
      CHECK(loaded_stats.archive_load_ms < 500.0);
      CHECK(loaded_stats.archive_bytes_on_disk == flushed_file_bytes);
      CHECK(loaded_stats.archive_corrupt_recoveries == 0U);
      CHECK(loaded_stats.archive_path == expected_archive_path.string());

      compile_all_pairs(warm_cache, &warm_total_ms);

      const PipelineCacheStats warm_stats = warm_cache.Stats();
      CHECK(warm_stats.compile_failures == 0U);
      CHECK(warm_stats.archive_lookup_enabled_compiles >=
            static_cast<std::uint64_t>(k_shader_pair_count));
      // [P1-GPU-08] Even pairs (blend_enabled == false) use unspecialized + async spec; odd pairs
      // (blend_enabled == true) compile synchronously as specialized PSOs on Frame 1.
      CHECK(warm_stats.compiled_unspecialized_psos ==
            static_cast<std::uint64_t>((k_shader_pair_count + 1) / 2));
      CHECK(warm_stats.specialized_psos == static_cast<std::uint64_t>(k_shader_pair_count));

      INFO("Cold compile total = "
           << cold_total_ms << " ms | Warm MTL4Archive compile total = " << warm_total_ms
           << " ms | Archive load = " << loaded_stats.archive_load_ms
           << " ms | lookupArchives calls = " << warm_stats.archive_lookup_enabled_compiles);
    } else {
      // Under MTL_SHADER_VALIDATION=1, valid archive must NOT be quarantined as corrupt!
      CHECK_FALSE(warm_cache.HasLoadedArchive());
      CHECK(warm_cache.Stats().archive_corrupt_recoveries == 0U);
      CHECK(std::filesystem::is_regular_file(expected_archive_path));
    }

    warm_cache.CloseTitleArchive(/*flush_before_close=*/true);
    CHECK_FALSE(warm_cache.HasLoadedArchive());
    CHECK(warm_cache.ActiveTitleId() == 0U);
    CHECK(std::filesystem::is_regular_file(expected_archive_path));
    warm_cache.Shutdown();
  }

  // ---------------------------------------------------------------------------
  // Step C: Corrupt .mtl4archive recovery (truncated text + binary corruption)
  // ---------------------------------------------------------------------------
  {
    // C1: Truncated plain-text corruption caught in pre-flight, removed, cold compile succeeds.
    {
      std::ofstream out(expected_archive_path, std::ios::binary | std::ios::trunc);
      out << "TRUNCATED_CORRUPT_ARCHIVE";
    }
    PipelineCache recover_text_cache;
    REQUIRE(recover_text_cache.Initialize(&ctx));
    REQUIRE(recover_text_cache.OpenTitleArchive(k_test_title_id, tmp.path));
    CHECK_FALSE(recover_text_cache.HasLoadedArchive());
    CHECK_FALSE(std::filesystem::exists(expected_archive_path));
    CHECK(recover_text_cache.Stats().archive_corrupt_recoveries == 1U);

    const auto vs0 = recover_text_cache.GetOrCompileShader(vs_programs[0], ShaderType::kVertex);
    const auto ps0 = recover_text_cache.GetOrCompileShader(ps_programs[0], ShaderType::kPixel);
    REQUIRE(vs0.ok);
    REQUIRE(ps0.ok);
    RenderPipelineKey key0{};
    key0.vs_hash = vs0.ucode_hash;
    key0.ps_hash = ps0.ucode_hash;
    REQUIRE(recover_text_cache.GetOrCreateRenderPipeline(key0).ok);
    REQUIRE(recover_text_cache.FlushTitleArchiveSync());
    CHECK(std::filesystem::is_regular_file(expected_archive_path));
    recover_text_cache.Shutdown();
  }

  {
    // C2: Corrupt binary payload (passes pre-flight, rejected by MTLDevice newArchiveWithURL).
    {
      std::vector<std::uint8_t> corrupt_bin(4096U);
      for (std::size_t i = 0U; i < corrupt_bin.size(); i += 4U) {
        corrupt_bin[i + 0U] = 0xDEU;
        corrupt_bin[i + 1U] = 0xADU;
        corrupt_bin[i + 2U] = 0xBEU;
        corrupt_bin[i + 3U] = 0xEFU;
      }
      std::ofstream out(expected_archive_path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(corrupt_bin.data()),
                static_cast<std::streamsize>(corrupt_bin.size()));
    }
    PipelineCache recover_bin_cache;
    REQUIRE(recover_bin_cache.Initialize(&ctx));
    REQUIRE(recover_bin_cache.OpenTitleArchive(k_test_title_id, tmp.path));
    CHECK_FALSE(recover_bin_cache.HasLoadedArchive());
    CHECK_FALSE(std::filesystem::exists(expected_archive_path));
    CHECK(recover_bin_cache.Stats().archive_corrupt_recoveries == 1U);

    const auto vs0 = recover_bin_cache.GetOrCompileShader(vs_programs[0], ShaderType::kVertex);
    const auto ps0 = recover_bin_cache.GetOrCompileShader(ps_programs[0], ShaderType::kPixel);
    REQUIRE(vs0.ok);
    REQUIRE(ps0.ok);
    RenderPipelineKey key0{};
    key0.vs_hash = vs0.ucode_hash;
    key0.ps_hash = ps0.ucode_hash;
    REQUIRE(recover_bin_cache.GetOrCreateRenderPipeline(key0).ok);
    CHECK(recover_bin_cache.Stats().compile_failures == 0U);
    recover_bin_cache.Shutdown();
  }

  // ---------------------------------------------------------------------------
  // Step D: CVar gpu.shader_cache_enabled = false disables archive & serializer
  // ---------------------------------------------------------------------------
  {
    REQUIRE(xello::base::CVarRegistry::Instance().Set<bool>(
        "gpu.shader_cache_enabled", false, xello::base::CVarSource::kRuntimeOverride));
    PipelineCache disabled_cache;
    REQUIRE(disabled_cache.Initialize(&ctx));
    CHECK_FALSE(disabled_cache.OpenTitleArchive(k_test_title_id, tmp.path));
    const PipelineCacheStats disabled_stats = disabled_cache.Stats();
    CHECK_FALSE(disabled_stats.archive_enabled);
    CHECK_FALSE(disabled_stats.archive_loaded);
    CHECK_FALSE(disabled_cache.FlushTitleArchiveSync());
    CHECK_FALSE(disabled_cache.FlushTitleArchiveAsync());

    const auto vs0 = disabled_cache.GetOrCompileShader(vs_programs[0], ShaderType::kVertex);
    REQUIRE(vs0.ok);
    disabled_cache.Shutdown();
  }

  ctx.Shutdown();
}

TEST_CASE("Track 4 hardening: CRIT-01 strict magic allowlist and .xmeta integrity verification",
          "[gpu][metal4][shader_archive][hardening]") {
  ScopedShaderCacheCVarReset cvar_guard;
  ScopedTempDir tmp("xello_crit01_archive");

  // 1. Pre-flight allowlist (deterministic, runs both sandboxed and live):
  //    Arbitrary binary payloads (0xDEADBEEF, random bytes) MUST be rejected pre-flight as
  //    kInvalidHeader; only genuine Apple Metal / Mach-O binary headers pass pre-flight.
  {
    const auto deadbeef_path = tmp.path / "deadbeef.mtl4archive";
    {
      std::vector<std::uint8_t> payload(256U);
      for (std::size_t i = 0U; i < payload.size(); i += 4U) {
        payload[i + 0U] = 0xDEU;
        payload[i + 1U] = 0xADU;
        payload[i + 2U] = 0xBEU;
        payload[i + 3U] = 0xEFU;
      }
      std::ofstream out(deadbeef_path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
    }
    const auto insp_deadbeef = InspectShaderArchiveFile(deadbeef_path);
    CHECK(insp_deadbeef.status == ShaderArchiveFileStatus::kInvalidHeader);

    const auto mtlb_path = tmp.path / "valid_magic.mtl4archive";
    {
      std::vector<std::uint8_t> payload(128U, 0x42U);
      payload[0] = 'M';
      payload[1] = 'T';
      payload[2] = 'L';
      payload[3] = 'B';
      std::ofstream out(mtlb_path, std::ios::binary | std::ios::trunc);
      out.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
    }
    const auto insp_mtlb = InspectShaderArchiveFile(mtlb_path);
    CHECK(insp_mtlb.status == ShaderArchiveFileStatus::kValidCandidate);
  }

  // 2. Live GPU .xmeta sidecar SHA-256 / GPU-family / macOS-build tampering verification:
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));
  constexpr std::uint32_t k_title_id = 0x54524B34U;
  const std::string_view family_tag = DetectRuntimeGpuFamilyTag();
  const std::filesystem::path archive_path =
      BuildShaderArchivePath(tmp.path, k_title_id, family_tag);
  const std::filesystem::path meta_path = BuildShaderArchiveMetaPath(archive_path);

  const auto vs_ucode = BuildVariantVertexShaderUcode(11);
  const auto ps_ucode = BuildVariantPixelShaderUcode(11);

  auto build_fresh_archive = [&]() {
    PipelineCache cache;
    REQUIRE(cache.Initialize(&ctx));
    REQUIRE(cache.OpenTitleArchive(k_title_id, tmp.path));
    const auto vs = cache.GetOrCompileShader(vs_ucode, ShaderType::kVertex);
    const auto ps = cache.GetOrCompileShader(ps_ucode, ShaderType::kPixel);
    REQUIRE(vs.ok);
    REQUIRE(ps.ok);
    RenderPipelineKey key{};
    key.vs_hash = vs.ucode_hash;
    key.ps_hash = ps.ucode_hash;
    REQUIRE(cache.GetOrCreateRenderPipeline(key).ok);
    cache.WaitForPendingSpecializations();
    REQUIRE(cache.FlushTitleArchiveSync());
    cache.Shutdown();
    REQUIRE(std::filesystem::is_regular_file(archive_path));
    REQUIRE(std::filesystem::is_regular_file(meta_path));
  };

  // 2A. Flip a byte inside the valid MTLB body -> .xmeta SHA-256 mismatch quarantines cleanly.
  build_fresh_archive();
  {
    std::fstream f(archive_path, std::ios::binary | std::ios::in | std::ios::out);
    REQUIRE(f.is_open());
    f.seekg(64);
    char byte = 0;
    REQUIRE(f.read(&byte, 1));
    byte = static_cast<char>(static_cast<std::uint8_t>(byte) ^ 0x5AU);
    f.seekp(64);
    f.write(&byte, 1);
  }
  {
    PipelineCache tampered;
    REQUIRE(tampered.Initialize(&ctx));
    REQUIRE(tampered.OpenTitleArchive(k_title_id, tmp.path));
    CHECK_FALSE(tampered.HasLoadedArchive());
    CHECK_FALSE(std::filesystem::exists(archive_path));
    CHECK_FALSE(std::filesystem::exists(meta_path));
    CHECK(tampered.Stats().archive_corrupt_recoveries == 1U);
    tampered.Shutdown();
  }

  // 2B. Corrupt macos_build inside .xmeta -> OS-upgrade ABI mismatch quarantines cleanly.
  build_fresh_archive();
  {
    std::ifstream in(meta_path);
    std::string content((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    const std::size_t pos = content.find("macos_build=");
    REQUIRE(pos != std::string::npos);
    content.replace(pos, std::string::npos, "macos_build=00A000\n");
    std::ofstream out(meta_path, std::ios::binary | std::ios::trunc);
    out << content;
  }
  {
    PipelineCache os_mismatch;
    REQUIRE(os_mismatch.Initialize(&ctx));
    REQUIRE(os_mismatch.OpenTitleArchive(k_title_id, tmp.path));
    CHECK_FALSE(os_mismatch.HasLoadedArchive());
    CHECK_FALSE(std::filesystem::exists(archive_path));
    CHECK(os_mismatch.Stats().archive_corrupt_recoveries == 1U);
    os_mismatch.Shutdown();
  }

  // 2C. Missing .xmeta sidecar quarantines cleanly.
  build_fresh_archive();
  {
    std::error_code ec;
    REQUIRE(std::filesystem::remove(meta_path, ec));
  }
  {
    PipelineCache missing_meta;
    REQUIRE(missing_meta.Initialize(&ctx));
    REQUIRE(missing_meta.OpenTitleArchive(k_title_id, tmp.path));
    CHECK_FALSE(missing_meta.HasLoadedArchive());
    CHECK_FALSE(std::filesystem::exists(archive_path));
    CHECK(missing_meta.Stats().archive_corrupt_recoveries == 1U);
    missing_meta.Shutdown();
  }

  ctx.Shutdown();
}

TEST_CASE("Sprint 7: PipelineCache concurrent MTL4Compiler & FlushTitleArchiveAsync safety",
          "[gpu][metal4][archive]") {
  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  ScopedShaderCacheCVarReset cvar_guard;
  ScopedTempDir tmp("xello_s7_serializer_race");
  REQUIRE(std::filesystem::is_directory(tmp.path));

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(nullptr));

  PipelineCache cache;
  REQUIRE(cache.Initialize(&ctx));
  constexpr std::uint32_t k_title_id = 0x4D53082DU;  // Gears of War 2
  REQUIRE(cache.OpenTitleArchive(k_title_id, tmp.path));

  // Stress concurrent MTL4Compiler compiles (with serializer harvesting) + repeated
  // FlushTitleArchiveAsync() calls across threads to guard against _MTLBinaryArchive races.
  std::atomic<bool> stop_flushing{false};
  std::thread flusher([&]() {
    while (!stop_flushing.load(std::memory_order_acquire)) {
      (void)cache.FlushTitleArchiveAsync();
      std::this_thread::yield();
    }
  });

  for (int i = 0; i < 12; ++i) {
    const auto vs_ucode = BuildVariantVertexShaderUcode(100 + i);
    const auto ps_ucode = BuildVariantPixelShaderUcode(100 + i);
    const auto vs = cache.GetOrCompileShader(vs_ucode, ShaderType::kVertex);
    const auto ps = cache.GetOrCompileShader(ps_ucode, ShaderType::kPixel);
    REQUIRE(vs.ok);
    REQUIRE(ps.ok);

    RenderPipelineKey key{};
    key.vs_hash = vs.ucode_hash;
    key.ps_hash = ps.ucode_hash;
    key.attachments[0].blend_enabled = (i % 2 == 1);
    const auto pso = cache.GetOrCreateRenderPipeline(key);
    REQUIRE(pso.ok);
    if (i % 3 == 0) {
      (void)cache.FlushTitleArchiveAsync();
    }
  }

  stop_flushing.store(true, std::memory_order_release);
  flusher.join();
  cache.WaitForPendingSpecializations();
  cache.WaitForPendingArchiveFlushes();
  if (std::getenv("MTL_SHADER_VALIDATION") == nullptr) {
    REQUIRE(cache.FlushTitleArchiveSync());
    CHECK(std::filesystem::is_regular_file(cache.ActiveArchivePath()));
  }

  cache.Shutdown();
  ctx.Shutdown();
}

TEST_CASE("Sprint 9 Track 2: PipelineCache hitch telemetry & provoking-vertex flag contracts",
          "[gpu][metal4][sprint9][hitch]") {
  PipelineCache uninit_cache;
  CHECK(uninit_cache.LastSpecializationWorkerQosClass() == 0U);
  const PipelineCacheStats init_stats = uninit_cache.Stats();
  CHECK(init_stats.archive_binary_hits == 0U);
  CHECK(init_stats.max_get_or_create_ms == 0.0);
  CHECK(init_stats.hitches_gt_100ms == 0U);
  CHECK(init_stats.async_specializations_completed == 0U);

  RectQuadMeshDrawRequest req{};
  CHECK_FALSE(req.provoking_vtx_last);
  CHECK(shaders::k_prim_flag_provoking_vtx_last == (1U << 10U));

  if (!RequireLiveMetal4Device()) {
    SKIP("Metal GPU device unavailable in sandboxed environment.");
  }

  ScopedShaderCacheCVarReset cvar_guard;
  ScopedTempDir tmp("xello_s9_warm_hitch");
  REQUIRE(std::filesystem::is_directory(tmp.path));

  xello::memory::Memory mem;
  REQUIRE(mem.Initialize());

  Metal4Context ctx;
  REQUIRE(ctx.Initialize(&mem));

  constexpr std::uint32_t k_title_id = 0x434307D4U;  // Resident Evil 5
  constexpr int k_warm_pairs = 8;

  std::vector<std::vector<std::uint32_t>> vs_ucodes;
  std::vector<std::vector<std::uint32_t>> ps_ucodes;
  for (int i = 0; i < k_warm_pairs + 8; ++i) {
    vs_ucodes.push_back(BuildVariantVertexShaderUcode(200 + i));
    ps_ucodes.push_back(BuildVariantPixelShaderUcode(200 + i));
  }

  // 1. Cold harvest + verify QOS_CLASS_UTILITY background specialization worker + archive flush.
  {
    PipelineCache cold_cache;
    REQUIRE(cold_cache.Initialize(&ctx));
    REQUIRE(cold_cache.OpenTitleArchive(k_title_id, tmp.path));

    for (int i = 0; i < k_warm_pairs; ++i) {
      const auto vs = cold_cache.GetOrCompileShader(vs_ucodes[static_cast<std::size_t>(i)],
                                                    ShaderType::kVertex);
      const auto ps =
          cold_cache.GetOrCompileShader(ps_ucodes[static_cast<std::size_t>(i)], ShaderType::kPixel);
      REQUIRE(vs.ok);
      REQUIRE(ps.ok);

      RenderPipelineKey key{};
      key.vs_hash = vs.ucode_hash;
      key.ps_hash = ps.ucode_hash;
      // Opaque draws exercise the E-core QOS_CLASS_UTILITY async specialization worker.
      key.attachments[0].blend_enabled = false;
      const auto pso = cold_cache.GetOrCreateRenderPipeline(key);
      REQUIRE(pso.ok);
      CHECK(pso.specialization_scheduled);
    }

    cold_cache.WaitForPendingSpecializations();
    const PipelineCacheStats cold_stats = cold_cache.Stats();
    CHECK(cold_stats.async_specializations_completed == static_cast<std::uint64_t>(k_warm_pairs));
    CHECK(cold_cache.LastSpecializationWorkerQosClass() ==
          static_cast<std::uint32_t>(QOS_CLASS_UTILITY));

    if (std::getenv("MTL_SHADER_VALIDATION") == nullptr) {
      REQUIRE(cold_cache.FlushTitleArchiveSync());
    }
    cold_cache.Shutdown();
  }

  // 2. Warm reload + concurrent warm PSO lookup stress while E-core specialization & async archive
  //    flushes execute in parallel -> assert 0 hitches > 100 ms!
  const char* shader_val_env = std::getenv("MTL_SHADER_VALIDATION");
  const bool shader_validation_on =
      (shader_val_env != nullptr && std::strcmp(shader_val_env, "1") == 0);
  const char* debug_layer_env = std::getenv("MTL_DEBUG_LAYER");
  const char* capture_env = std::getenv("METAL_CAPTURE_ENABLED");
  const bool validation_slowdown =
      shader_validation_on ||
      (debug_layer_env != nullptr && std::strcmp(debug_layer_env, "1") == 0) ||
      (capture_env != nullptr && std::strcmp(capture_env, "1") == 0);

  {
    PipelineCache warm_cache;
    REQUIRE(warm_cache.Initialize(&ctx));
    REQUIRE(warm_cache.OpenTitleArchive(k_title_id, tmp.path));

    std::vector<RenderPipelineKey> warm_keys;
    warm_keys.reserve(k_warm_pairs);
    for (int i = 0; i < k_warm_pairs; ++i) {
      const auto vs = warm_cache.GetOrCompileShader(vs_ucodes[static_cast<std::size_t>(i)],
                                                    ShaderType::kVertex);
      const auto ps =
          warm_cache.GetOrCompileShader(ps_ucodes[static_cast<std::size_t>(i)], ShaderType::kPixel);
      REQUIRE(vs.ok);
      REQUIRE(ps.ok);

      RenderPipelineKey key{};
      key.vs_hash = vs.ucode_hash;
      key.ps_hash = ps.ucode_hash;
      key.attachments[0].blend_enabled = false;
      // Retail d3d9.lib upper ~param_shade bits set (0xFFFEU) while active PS slot 0 is smooth!
      key.interpolator_flat_mask = 0xFFFEU;
      const auto pso = warm_cache.GetOrCreateRenderPipeline(key);
      REQUIRE(pso.ok);
      warm_keys.push_back(key);
    }
    warm_cache.WaitForPendingSpecializations();

    if (!shader_validation_on) {
      CHECK(warm_cache.Stats().archive_binary_hits >= static_cast<std::uint64_t>(k_warm_pairs));
    }

    // Prime one warm GuestMeshPipeline as well.
    RenderPipelineKey mesh_key = warm_keys[0];
    mesh_key.attachments[0].blend_enabled = false;
    REQUIRE(warm_cache.GetOrCreateGuestMeshPipeline(mesh_key).ok);

    // Pre-compile shader libraries for background cold PSO workers, then reset stats so latency
    // tracking measures pure warm render-thread lookups during concurrent background E-core work!
    std::vector<RenderPipelineKey> bg_cold_keys;
    for (int i = k_warm_pairs; i < k_warm_pairs + 8; ++i) {
      const auto vs = warm_cache.GetOrCompileShader(vs_ucodes[static_cast<std::size_t>(i)],
                                                    ShaderType::kVertex);
      const auto ps =
          warm_cache.GetOrCompileShader(ps_ucodes[static_cast<std::size_t>(i)], ShaderType::kPixel);
      REQUIRE(vs.ok);
      REQUIRE(ps.ok);
      RenderPipelineKey ckey{};
      ckey.vs_hash = vs.ucode_hash;
      ckey.ps_hash = ps.ucode_hash;
      // Mix opaque (async spec) and blended (sync specialized) background compilations.
      ckey.attachments[0].blend_enabled = (i % 2 == 1);
      ckey.attachments[0].src_rgb = BlendFactor::kOne;
      ckey.attachments[0].dst_rgb = BlendFactor::kOne;
      bg_cold_keys.push_back(ckey);
    }

    warm_cache.ResetStats();

    std::atomic<bool> bg_done{false};
    std::thread bg_worker([&]() {
      for (const auto& ckey : bg_cold_keys) {
        (void)warm_cache.GetOrCreateRenderPipeline(ckey);
        (void)warm_cache.FlushTitleArchiveAsync();
      }
      bg_done.store(true, std::memory_order_release);
    });

    double max_render_warm_lookup_ms = 0.0;
    std::uint64_t warm_iterations = 0U;
    while (!bg_done.load(std::memory_order_acquire) || warm_iterations < 2000U) {
      const RenderPipelineKey& k =
          warm_keys[static_cast<std::size_t>(warm_iterations) % warm_keys.size()];
      const auto t0 = std::chrono::steady_clock::now();
      const auto res = warm_cache.GetOrCreateRenderPipeline(k);
      const auto mesh_res = warm_cache.GetOrCreateGuestMeshPipeline(mesh_key);
      const auto t1 = std::chrono::steady_clock::now();
      REQUIRE(res.ok);
      REQUIRE(res.cache_hit);
      REQUIRE(mesh_res.ok);
      REQUIRE(mesh_res.cache_hit);
      const double call_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
      max_render_warm_lookup_ms = std::max(max_render_warm_lookup_ms, call_ms);
      ++warm_iterations;
    }

    bg_worker.join();
    warm_cache.WaitForPendingSpecializations();
    warm_cache.WaitForPendingArchiveFlushes();

    const PipelineCacheStats stress_stats = warm_cache.Stats();
    if (!validation_slowdown) {
      CHECK(max_render_warm_lookup_ms < 100.0);
      CHECK(stress_stats.hitches_gt_100ms == 0U);
      CHECK(stress_stats.max_get_or_create_ms < 100.0);
    }
    CHECK(stress_stats.cache_hits >= warm_iterations * 2U);
    warm_cache.Shutdown();
  }

  // 3. Live GPU RES-D3-BRIDGE kQuadList provoking-vertex [[flat]] + smooth normal interpolation:
  //    Verify zero diagonal seam across both triangles of a kQuadList quad for BOTH default v0
  //    provoking vertex and PA_SU_SC_MODE_CNTL::provoking_vtx_last = true (v3), while smooth
  //    normal/gradient interpolator (interp1) interpolates continuously across the quad!
  @autoreleasepool {
    MeshPipelineManager mesh_mgr;
    REQUIRE(mesh_mgr.Initialize(&ctx));

    NSString* ps_src = @"#include <metal_stdlib>\n"
                        "using namespace metal;\n"
                        "struct StageIn {\n"
                        "  float4 position [[position]];\n"
                        "  float4 flat_col [[user(interp0), flat]];\n"
                        "  float4 smooth_nrm [[user(interp1)]];\n"
                        "};\n"
                        "fragment float4 quad_flat_smooth_ps(StageIn in [[stage_in]]) {\n"
                        "  return float4(in.flat_col.x, in.smooth_nrm.x, in.smooth_nrm.y, 1.0f);\n"
                        "}\n";
    NSError* comp_err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion4_1;
    id<MTLDevice> mtl_dev = MTLCreateSystemDefaultDevice();
    REQUIRE(mtl_dev != nil);
    id<MTLLibrary> guest_ps_lib = [mtl_dev newLibraryWithSource:ps_src
                                                        options:opts
                                                          error:&comp_err];
    REQUIRE(guest_ps_lib != nil);

    // Write 4 quad vertices into guest physical RAM at 0x00100000 (stride = 48 B: pos, flat, nrm):
    //   v0=(-1, +1) TL: flat=0.25, smooth=(0, 0)
    //   v1=(+1, +1) TR: flat=0.50, smooth=(1, 0)
    //   v2=(+1, -1) BR: flat=0.75, smooth=(1, 1)
    //   v3=(-1, -1) BL: flat=1.00, smooth=(0, 1)
    constexpr std::uint32_t k_vb_phys = 0x00100000U;
    const std::array<float, 48U> quad_verts = {
        -1.0F, +1.0F, 0.5F, 1.0F, 0.25F, 0.0F, 0.0F, 1.0F, 0.0F, 0.0F, 0.0F, 1.0F,  // v0
        +1.0F, +1.0F, 0.5F, 1.0F, 0.50F, 0.0F, 0.0F, 1.0F, 1.0F, 0.0F, 0.0F, 1.0F,  // v1
        +1.0F, -1.0F, 0.5F, 1.0F, 0.75F, 0.0F, 0.0F, 1.0F, 1.0F, 1.0F, 0.0F, 1.0F,  // v2
        -1.0F, -1.0F, 0.5F, 1.0F, 1.00F, 0.0F, 0.0F, 1.0F, 0.0F, 1.0F, 0.0F, 1.0F,  // v3
    };
    std::memcpy(mem.physical_ram_backing_rw() + k_vb_phys, quad_verts.data(),
                quad_verts.size() * sizeof(float));

    for (const bool prov_last : {false, true}) {
      RectQuadMeshDrawRequest qreq{};
      qreq.primitive_type = PrimitiveType::kQuadList;
      qreq.vertex_base_bytes = k_vb_phys;
      qreq.vertex_stride_bytes = 48U;
      qreq.vertex_endian = Endian::kNone;
      qreq.indexed = false;
      qreq.index_count = 4U;
      qreq.provoking_vtx_last = prov_last;
      qreq.pos_offset_bytes = 0U;
      qreq.color_offset_bytes = 16U;
      qreq.uv_offset_bytes = 32U;
      qreq.has_color_attr = true;
      qreq.has_uv_attr = true;
      qreq.target.guest_ps_hash = prov_last ? 0x9902ULL : 0x9901ULL;
      qreq.target.guest_ps_library = (__bridge void*)guest_ps_lib;
      qreq.target.guest_ps_entry_name = "quad_flat_smooth_ps";

      std::vector<std::uint8_t> rgba;
      REQUIRE(mesh_mgr.RenderRectQuadToRgba8(qreq, 16U, 16U, rgba));
      REQUIRE(rgba.size() == 16U * 16U * 4U);

      const auto px = [&](std::uint32_t x, std::uint32_t y) {
        const std::size_t off = (static_cast<std::size_t>(y) * 16U + x) * 4U;
        return std::array<std::uint8_t, 4U>{rgba[off], rgba[off + 1U], rgba[off + 2U],
                                            rgba[off + 3U]};
      };

      // Sample opposite sides of the quad diagonal: upper-right (12, 3) vs lower-left (3, 12).
      const auto ur = px(12U, 3U);
      const auto ll = px(3U, 12U);
      const int expected_flat_r = prov_last ? 255 : 64;
      // ZERO diagonal seam: both triangles MUST share the exact same [[flat]] R value!
      CHECK(std::abs(static_cast<int>(ur[0]) - expected_flat_r) <= 2);
      CHECK(std::abs(static_cast<int>(ll[0]) - expected_flat_r) <= 2);
      CHECK(ur[0] == ll[0]);
      // Meanwhile, smooth normal/UV channels (G=x, B=y) MUST interpolate smoothly across the quad!
      CHECK(ur[1] > 170U);
      CHECK(ll[1] < 85U);
      CHECK(ur[2] < 85U);
      CHECK(ll[2] > 170U);
    }

    mesh_mgr.Shutdown();
  }

  ctx.Shutdown();
  mem.Shutdown();
}

}  // namespace xello::gpu::metal4
