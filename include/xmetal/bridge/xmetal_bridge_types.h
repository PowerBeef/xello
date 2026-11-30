// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#ifndef XMETAL_BRIDGE_XMETAL_BRIDGE_TYPES_H_
#define XMETAL_BRIDGE_XMETAL_BRIDGE_TYPES_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct XMetalEngine XMetalEngine;

typedef struct XMetalHostTelemetry {
  uint32_t page_size_bytes;
  uint32_t cache_line_bytes;
  uint32_t perf_level_count;
  uint32_t physical_cpu_count;
  uint64_t memory_size_bytes;
  uint8_t has_feat_lse;
  uint8_t has_feat_lse2;
  uint8_t has_feat_crc32;
  uint8_t has_feat_frintts;
  uint8_t has_feat_afp;
  uint8_t has_feat_cssc;
  uint8_t jit_write_protect_supported;
  uint8_t reserved;
  char cpu_brand[128];
} XMetalHostTelemetry;

#ifdef __cplusplus
}
#endif

#endif  // XMETAL_BRIDGE_XMETAL_BRIDGE_TYPES_H_
