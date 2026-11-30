// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include "xmetal/bridge/xmetal_bridge.h"

#include "xmetal/base/host_telemetry.h"
#include "xmetal/base/version.h"
#include "xmetal/runtime/emulator.h"

#include <cstring>
#include <memory>
#include <new>

struct XMetalEngine {
  std::unique_ptr<xmetal::runtime::Emulator> emulator;
};

extern "C" {

const char* xmetal_version_string(void) {
  return xmetal::base::VersionString();
}

const char* xmetal_build_config_string(void) {
  return xmetal::base::BuildConfigString();
}

uint32_t xmetal_module_count(void) {
  return static_cast<uint32_t>(xmetal::runtime::Emulator::LinkedModuleCount() + 1U);
}

int32_t xmetal_query_host_telemetry(XMetalHostTelemetry* out_telemetry) {
  if (out_telemetry == nullptr) {
    return -1;
  }

  const xmetal::base::HostTelemetry host = xmetal::base::QueryHostTelemetry();
  std::memset(out_telemetry, 0, sizeof(*out_telemetry));

  out_telemetry->page_size_bytes = host.page_size_bytes;
  out_telemetry->cache_line_bytes = host.cache_line_bytes;
  out_telemetry->perf_level_count = host.perf_level_count;
  out_telemetry->physical_cpu_count = host.physical_cpu_count;
  out_telemetry->memory_size_bytes = host.memory_size_bytes;
  out_telemetry->has_feat_lse = host.has_feat_lse ? 1U : 0U;
  out_telemetry->has_feat_lse2 = host.has_feat_lse2 ? 1U : 0U;
  out_telemetry->has_feat_crc32 = host.has_feat_crc32 ? 1U : 0U;
  out_telemetry->has_feat_frintts = host.has_feat_frintts ? 1U : 0U;
  out_telemetry->has_feat_afp = host.has_feat_afp ? 1U : 0U;
  out_telemetry->has_feat_cssc = host.has_feat_cssc ? 1U : 0U;
  out_telemetry->jit_write_protect_supported = host.jit_write_protect_supported ? 1U : 0U;
  out_telemetry->reserved = 0U;
  std::memcpy(out_telemetry->cpu_brand, host.cpu_brand.data(), sizeof(out_telemetry->cpu_brand));
  out_telemetry->cpu_brand[sizeof(out_telemetry->cpu_brand) - 1U] = '\0';

  return 0;
}

XMetalEngine* xmetal_engine_create(void) {
  auto emulator = std::make_unique<xmetal::runtime::Emulator>();
  auto* engine = new (std::nothrow) XMetalEngine{std::move(emulator)};
  return engine;
}

void xmetal_engine_destroy(XMetalEngine* engine) {
  delete engine;
}

}  // extern "C"
