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

typedef enum XMetalGuideButtonAction {
  XMETAL_GUIDE_BUTTON_ACTION_UNKNOWN = 0,
  XMETAL_GUIDE_BUTTON_ACTION_SYSTEM_DEFAULT = 1,
  XMETAL_GUIDE_BUTTON_ACTION_DEFER_TO_APP = 2,
  XMETAL_GUIDE_BUTTON_ACTION_DISABLED = 3,
} XMetalGuideButtonAction;

typedef struct XMetalAudioTelemetry {
  double latency_ms;
  double resample_ratio;
  uint64_t underruns;
  uint64_t overruns;
  uint64_t frames_rendered;
  uint64_t frames_submitted;
  uint64_t xma_packets_decoded;
  uint64_t xma_frames_decoded;
  uint32_t xma_contexts_active;
  uint32_t xma_muted_contexts;
  uint32_t hardware_buffer_frames;
  uint32_t queued_frames;
  uint8_t workgroup_joined;
  uint8_t work_interval_active;
  uint8_t headless_fallback;
  uint8_t muted;
  uint8_t force_stereo;
  uint8_t reserved[3];
} XMetalAudioTelemetry;

typedef struct XMetalInputTelemetry {
  double poll_avg_us;
  double poll_max_us;
  uint64_t total_polls;
  uint64_t last_event_to_poll_latency_ns;
  uint32_t connected_controllers;
  uint32_t guide_button_action;
  uint8_t keyboard_fallback_enabled;
  uint8_t rumble_enabled;
  uint8_t reserved[6];
} XMetalInputTelemetry;

typedef struct XMetalControllerInfo {
  uint32_t user_index;
  uint8_t connected;
  uint8_t controller_kind;
  uint8_t has_haptics;
  uint8_t has_dual_handle_haptics;
  uint8_t has_impulse_triggers;
  uint8_t has_adaptive_triggers;
  uint8_t has_home_button;
  uint8_t has_elite_paddles;
  float battery_level;
  uint8_t battery_state;
  uint8_t reserved[3];
  char vendor_name[128];
  char product_category[64];
} XMetalControllerInfo;

typedef void (*XMetalGuideButtonCallback)(uint32_t user_index, uint8_t pressed, void* user_data);

#ifdef __cplusplus
}
#endif

#endif  // XMETAL_BRIDGE_XMETAL_BRIDGE_TYPES_H_
