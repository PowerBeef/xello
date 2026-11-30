// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/apu/audio_system.h"
#include "xmetal/base/host_telemetry.h"
#include "xmetal/base/version.h"
#include "xmetal/bridge/xmetal_bridge.h"
#include "xmetal/cpu/a64/module_info.h"
#include "xmetal/gpu/metal4/metal4_graphics_system.h"
#include "xmetal/kernel/module_info.h"
#include "xmetal/memory/module_info.h"
#include "xmetal/runtime/emulator.h"
#include "xmetal/vfs/module_info.h"

#include <array>
#include <catch2/catch_test_macros.hpp>
#include <cstdint>
#include <memory>
#include <spdlog/sinks/null_sink.h>
#include <spdlog/spdlog.h>
#include <sstream>
#include <string>
#include <string_view>
#include <tlsf.h>
#include <toml++/toml.hpp>
#include <xbyak_aarch64.h>
#include <zarchive/zarchivereader.h>
#include <zarchive/zarchivewriter.h>
#include <zstd.h>

TEST_CASE("VersionInfo and module count match Phase 0 architecture", "[phase0][base]") {
  const auto& info = xmetal::base::VersionInfo();
  CHECK(!info.version.empty());
  CHECK(!info.build_config.empty());
  CHECK(info.target_arch == "arm64");
  CHECK(info.module_count == 15U);

  CHECK(xmetal::runtime::Emulator::LinkedModuleCount() == 14U);
  CHECK(xmetal_module_count() == 15U);
  CHECK(std::string_view(xmetal_version_string()) == info.version);
  CHECK(std::string_view(xmetal_build_config_string()) == info.build_config);
}

TEST_CASE("QueryHostTelemetry reports Apple Silicon hardware properties", "[phase0][telemetry]") {
  const auto host = xmetal::base::QueryHostTelemetry();
  CHECK(host.page_size_bytes == 16384U);
  CHECK(host.cache_line_bytes == 128U);
  CHECK(host.perf_level_count >= 2U);
  CHECK(host.physical_cpu_count >= 4U);
  CHECK(host.memory_size_bytes >= (8ULL * 1024ULL * 1024ULL * 1024ULL));
  CHECK(host.has_feat_lse);
  CHECK(host.has_feat_crc32);
  CHECK(host.has_feat_frintts);
  CHECK(host.jit_write_protect_supported);
  CHECK(!host.CpuBrandView().empty());

  XMetalHostTelemetry bridge_telemetry{};
  REQUIRE(xmetal_query_host_telemetry(&bridge_telemetry) == 0);
  CHECK(bridge_telemetry.page_size_bytes == 16384U);
  CHECK(bridge_telemetry.cache_line_bytes == 128U);
  CHECK(bridge_telemetry.perf_level_count == host.perf_level_count);
  CHECK(bridge_telemetry.physical_cpu_count == host.physical_cpu_count);
  CHECK(bridge_telemetry.memory_size_bytes == host.memory_size_bytes);
  CHECK(bridge_telemetry.jit_write_protect_supported == 1U);
  CHECK(bridge_telemetry.reserved == 0U);
  CHECK(std::string_view(bridge_telemetry.cpu_brand) == host.CpuBrandView());

  CHECK(xmetal_query_host_telemetry(nullptr) != 0);
}

TEST_CASE("XMetalBridge engine lifecycle creates and destroys cleanly", "[phase0][bridge]") {
  XMetalEngine* engine = xmetal_engine_create();
  REQUIRE(engine != nullptr);
  xmetal_engine_destroy(engine);
  xmetal_engine_destroy(nullptr);
}

TEST_CASE("Metal 4.1 module links and probes capabilities cleanly", "[phase0][metal4]") {
  const xmetal::gpu::metal4::Metal4GraphicsSystem metal4_system;
  CHECK(metal4_system.BackendName() == "metal4");
  CHECK(xmetal::gpu::metal4::ModuleName() == "xmetal-gpu-metal4");

  const auto caps = xmetal::gpu::metal4::ProbeMetal4Capabilities();
  if (caps.has_device) {
    // Live GPU access available (host/unsandboxed environment).
    CHECK(caps.supports_apple9);
    CHECK(caps.supports_metal4);
    CHECK(caps.MeetsMinimumFloor());
    CHECK(!caps.device_name.empty());
  } else {
    // Sandboxed/headless environment without IOGPU access fails closed cleanly.
    CHECK(!caps.MeetsMinimumFloor());
  }
}

TEST_CASE("Pinned third_party libraries compile and execute cleanly", "[phase0][third_party]") {
  // 1. tlsf
  alignas(16) std::array<std::uint8_t, 65536> pool_buffer{};
  REQUIRE(xmetal::memory::TlsfControlBlockBytes() > 0U);
  tlsf_t allocator = tlsf_create_with_pool(pool_buffer.data(), pool_buffer.size());
  REQUIRE(allocator != nullptr);
  void* block = tlsf_malloc(allocator, 256U);
  REQUIRE(block != nullptr);
  CHECK(tlsf_check(allocator) == 0);
  tlsf_free(allocator, block);
  tlsf_destroy(allocator);

  // 2. xbyak_aarch64
  CHECK(!xmetal::cpu::a64::AssemblerVersion().empty());
  const Xbyak_aarch64::Error status(Xbyak_aarch64::ERR_NONE);
  CHECK(static_cast<int>(status) == Xbyak_aarch64::ERR_NONE);

  // 3. spdlog
  auto null_sink = std::make_shared<spdlog::sinks::null_sink_mt>();
  spdlog::logger logger("xmetal_smoke", null_sink);
  logger.set_level(spdlog::level::info);
  logger.info("X-Metal Phase 0 smoke log: {}", xmetal::base::VersionInfo().version);
  CHECK(logger.name() == "xmetal_smoke");

  // 4. tomlplusplus
  const toml::table config = toml::parse(R"(
    project = "X-Metal"
    [platform]
    macos_min = 27
    metal_minor = 1
  )");
  CHECK(config["project"].value_or(std::string_view{}) == "X-Metal");
  CHECK(config["platform"]["macos_min"].value_or(0) == 27);
  CHECK(config["platform"]["metal_minor"].value_or(0) == 1);

  // 5. zstd (BSD-3-Clause, static)
  CHECK(xmetal::vfs::ZstdVersionNumber() >= 10507U);
  CHECK(ZSTD_versionNumber() == xmetal::vfs::ZstdVersionNumber());

  // 6. ZArchive (MIT, static, backed by pinned zstd)
  std::string archive_bytes;
  const auto new_file_cb = [](const std::int32_t /*part_index*/, void* /*ctx*/) {};
  const auto write_data_cb = [](const void* data, std::size_t length, void* ctx) {
    auto* out = static_cast<std::string*>(ctx);
    out->append(static_cast<const char*>(data), length);
  };
  constexpr std::string_view kPayload = "X-Metal Phase 1 ZArchive + Zstd smoke payload";
  {
    ZArchiveWriter writer(new_file_cb, write_data_cb, &archive_bytes);
    REQUIRE(writer.StartNewFile("hello.txt"));
    writer.AppendData(kPayload.data(), kPayload.size());
    writer.Finalize();
  }
  REQUIRE(!archive_bytes.empty());
  auto stream = std::make_unique<std::istringstream>(archive_bytes);
  std::unique_ptr<ZArchiveReader> reader(ZArchiveReader::OpenFromStream(std::move(stream)));
  REQUIRE(reader != nullptr);
  const ZArchiveNodeHandle node = reader->LookUp("hello.txt");
  REQUIRE(node != ZARCHIVE_INVALID_NODE);
  REQUIRE(reader->GetFileSize(node) == kPayload.size());
  std::string round_trip(kPayload.size(), '\0');
  REQUIRE(reader->ReadFromFile(node, 0U, round_trip.size(), round_trip.data()) == kPayload.size());
  CHECK(round_trip == kPayload);

  // 7. libmspack (LGPL-2.1, embedded @rpath/libmspack.dylib)
  CHECK(xmetal::kernel::MspackLibraryVersion() >= 1);

  // 8. ffmpeg-xma (LGPL-2.1, embedded @rpath/libavcodec.dylib + @rpath/libavutil.dylib)
  CHECK(xmetal::apu::AvcodecLibraryVersion() > 0U);
  CHECK(xmetal::apu::AvutilLibraryVersion() > 0U);
  CHECK(xmetal::apu::HasXma2Decoder());
}
