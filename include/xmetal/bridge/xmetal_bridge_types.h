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

typedef enum XMetalUpscalerMode {
  XMETAL_UPSCALER_MODE_NONE = 0,
  XMETAL_UPSCALER_MODE_SPATIAL = 1,
  XMETAL_UPSCALER_MODE_TEMPORAL = 2,
} XMetalUpscalerMode;

typedef struct XMetalPerformanceTelemetry {
  double aot_warm_load_ms;
  double shader_archive_load_ms;
  double metalfx_last_spatial_gpu_ms;
  double metalfx_last_temporal_gpu_ms;
  double metalfx_last_interpolation_gpu_ms;
  double display_link_frame_interval_ms;
  uint64_t aot_warm_loaded_functions;
  uint64_t aot_active_functions;
  uint64_t aot_background_compiled_functions;
  uint64_t aot_warm_boot_wx_toggles;
  uint64_t aot_gameplay_wx_toggles;
  uint64_t aot_smc_invalidations;
  uint64_t shader_archive_lookup_compiles;
  uint64_t shader_archive_flush_count;
  uint64_t shader_archive_bytes_on_disk;
  uint64_t shader_archive_corrupt_recoveries;
  uint64_t metalfx_spatial_passes;
  uint64_t metalfx_temporal_passes;
  uint64_t metalfx_interpolation_passes;
  uint64_t display_link_callbacks;
  uint64_t display_link_frames_presented;
  uint32_t target_fps;
  float max_edr_headroom;
  uint8_t aot_enabled;
  uint8_t aot_warm_cache_loaded;
  uint8_t shader_archive_enabled;
  uint8_t shader_archive_loaded;
  uint8_t upscaler_mode;
  uint8_t frame_interpolation_enabled;
  uint8_t hdr_edr_enabled;
  uint8_t hdr_edr_active;
  uint8_t supports_neural_accelerators;
  uint8_t layer_attached;
  uint8_t reserved[6];
} XMetalPerformanceTelemetry;

typedef enum XMetalSessionState {
  XMETAL_SESSION_IDLE = 0,
  XMETAL_SESSION_LOADING = 1,
  XMETAL_SESSION_RUNNING = 2,
  XMETAL_SESSION_PAUSED = 3,
  XMETAL_SESSION_FAULTED = 4,
  XMETAL_SESSION_STOPPING = 5,
} XMetalSessionState;

typedef enum XMetalEdramMode {
  XMETAL_EDRAM_MODE_AUTO = 0,
  XMETAL_EDRAM_MODE_TIER_A = 1,
  XMETAL_EDRAM_MODE_TIER_B = 2,
} XMetalEdramMode;

typedef struct XMetalGameMetadata {
  uint32_t title_id;
  uint32_t media_id;
  uint32_t pdata_function_count;
  uint32_t disc_number;
  uint64_t file_size_bytes;
  uint8_t valid;
  uint8_t has_profile;
  uint8_t reserved[6];
  char package_format[64];
  char title_name[128];
  char engine_family[64];
  char default_edram_mode[16];
} XMetalGameMetadata;

typedef struct XMetalRuntimeSnapshot {
  XMetalSessionState state;
  uint32_t active_title_id;
  uint32_t active_media_id;
  uint32_t active_threads;
  double fps;
  double frame_time_ms;
  uint64_t compiled_functions;
  uint64_t hle_calls_total;
  uint64_t gpu_draws;
  uint64_t tier_a_passes;
  uint64_t tier_b_passes;
  uint64_t memexport_draws;
  uint64_t resident_memory_bytes;
  uint64_t frame_count;
  char active_title_name[128];
  char last_error[256];
} XMetalRuntimeSnapshot;

typedef void (*XMetalStateChangeCallback)(XMetalSessionState new_state, void* user_data);

#ifdef __cplusplus
}
#endif

#endif  // XMETAL_BRIDGE_XMETAL_BRIDGE_TYPES_H_
