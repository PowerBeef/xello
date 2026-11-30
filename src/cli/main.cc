// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/base/host_telemetry.h"
#include "xmetal/base/version.h"
#include "xmetal/gpu/metal4/metal4_graphics_system.h"
#include "xmetal/runtime/emulator.h"

#include <iostream>
#include <string_view>

namespace {

void PrintVersion() {
  const auto& info = xmetal::base::VersionInfo();
  const auto host = xmetal::base::QueryHostTelemetry();
  std::cout << "X-Metal " << info.version << " (" << info.build_config << ", " << info.target_arch
            << ")\n"
            << "Compiler: " << info.compiler << "\n"
            << "Modules: " << info.module_count << " ("
            << xmetal::runtime::Emulator::LinkedModuleCount() << " runtime + xmetal-bridge)\n"
            << "Host: " << host.CpuBrandView() << " (" << host.physical_cpu_count << " cores, "
            << host.perf_level_count << " perf tiers, " << host.page_size_bytes << " B pages, "
            << host.cache_line_bytes << " B cache line)\n";
}

void PrintHostInfo() {
  const auto& info = xmetal::base::VersionInfo();
  const auto host = xmetal::base::QueryHostTelemetry();
  const auto gpu = xmetal::gpu::metal4::ProbeMetal4Capabilities();
  const std::uint64_t memory_gib = host.memory_size_bytes / (1024ULL * 1024ULL * 1024ULL);

  const std::string_view metal_device_name =
      gpu.has_device ? std::string_view(gpu.device_name) : std::string_view("none");

  std::cout << "X-Metal Host Telemetry (" << info.version << " / " << info.build_config << ")\n"
            << "  CPU Brand:      " << host.CpuBrandView() << "\n"
            << "  Physical CPUs:  " << host.physical_cpu_count << "\n"
            << "  Perf Tiers:     " << host.perf_level_count << "\n"
            << "  Unified Memory: " << memory_gib << " GiB (" << host.memory_size_bytes
            << " bytes)\n"
            << "  Page Size:      " << host.page_size_bytes << " bytes\n"
            << "  Cache Line:     " << host.cache_line_bytes << " bytes\n"
            << "  ARM64 ISA:      LSE=" << (host.has_feat_lse ? 1 : 0)
            << " LSE2=" << (host.has_feat_lse2 ? 1 : 0)
            << " CRC32=" << (host.has_feat_crc32 ? 1 : 0)
            << " FRINTTS=" << (host.has_feat_frintts ? 1 : 0)
            << " AFP=" << (host.has_feat_afp ? 1 : 0) << " CSSC=" << (host.has_feat_cssc ? 1 : 0)
            << "\n"
            << "  MAP_JIT W^X:    " << (host.jit_write_protect_supported ? "supported" : "no")
            << "\n"
            << "  Metal Device:   " << metal_device_name << "\n"
            << "  Metal Families: Apple9=" << (gpu.supports_apple9 ? 1 : 0)
            << " Apple10=" << (gpu.supports_apple10 ? 1 : 0)
            << " Apple11=" << (gpu.supports_apple11 ? 1 : 0)
            << " Metal4=" << (gpu.supports_metal4 ? 1 : 0)
            << " MetalFX4=" << (gpu.supports_metalfx4 ? 1 : 0) << "\n"
            << "  Modules (" << info.module_count << "):";

  for (const std::string_view name : xmetal::runtime::Emulator::LinkedModules()) {
    std::cout << ' ' << name;
  }
  std::cout << " xmetal-bridge\n";
}

void PrintUsage() {
  std::cout << "Usage: xmetal-cli [--version | --host-info | --help]\n";
}

}  // namespace

int main(int argc, char* argv[]) {
  if (argc <= 1) {
    PrintVersion();
    return 0;
  }

  for (int i = 1; i < argc; ++i) {
    const std::string_view arg(argv[i]);
    if (arg == "--version" || arg == "-v") {
      PrintVersion();
      return 0;
    }
    if (arg == "--host-info") {
      PrintHostInfo();
      return 0;
    }
    if (arg == "--help" || arg == "-h") {
      PrintUsage();
      return 0;
    }
    std::cerr << "Unknown option: " << arg << "\n";
    PrintUsage();
    return 1;
  }
  return 0;
}
