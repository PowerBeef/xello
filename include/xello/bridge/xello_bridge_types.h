// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#ifndef XELLO_BRIDGE_XELLO_BRIDGE_TYPES_H_
#define XELLO_BRIDGE_XELLO_BRIDGE_TYPES_H_

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
// Give C bridge enums a fixed uint32_t underlying type in C++ so -fsanitize=enum
// permits explicit out-of-range boundary guard tests while keeping C/Swift ABI identical.
#define XELLO_ENUM_U32 : uint32_t
#else
#define XELLO_ENUM_U32
#endif

typedef struct XelloEngine XelloEngine;

typedef struct XelloHostTelemetry {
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
  uint8_t has_feat_rpres;
  uint8_t reserved_tail[7];
} XelloHostTelemetry;

typedef enum XelloGuideButtonAction XELLO_ENUM_U32 {
  XELLO_GUIDE_BUTTON_ACTION_UNKNOWN = 0,
  XELLO_GUIDE_BUTTON_ACTION_SYSTEM_DEFAULT = 1,
  XELLO_GUIDE_BUTTON_ACTION_DEFER_TO_APP = 2,
  XELLO_GUIDE_BUTTON_ACTION_DISABLED = 3,
} XelloGuideButtonAction;

typedef struct XelloAudioTelemetry {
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
} XelloAudioTelemetry;

typedef struct XelloInputTelemetry {
  double poll_avg_us;
  double poll_max_us;
  uint64_t total_polls;
  uint64_t last_event_to_poll_latency_ns;
  uint32_t connected_controllers;
  uint32_t guide_button_action;
  uint8_t keyboard_fallback_enabled;
  uint8_t rumble_enabled;
  uint8_t reserved[6];
} XelloInputTelemetry;

typedef struct XelloControllerInfo {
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
} XelloControllerInfo;

typedef void (*XelloGuideButtonCallback)(uint32_t user_index, uint8_t pressed, void* user_data);

typedef enum XelloUpscalerMode XELLO_ENUM_U32 {
  XELLO_UPSCALER_MODE_NONE = 0,
  XELLO_UPSCALER_MODE_SPATIAL = 1,
  XELLO_UPSCALER_MODE_TEMPORAL = 2,
} XelloUpscalerMode;

typedef struct XelloPerformanceTelemetry {
  double aot_warm_load_ms;
  double shader_archive_load_ms;
  double metalfx_last_spatial_gpu_ms;
  double metalfx_last_temporal_gpu_ms;
  double metalfx_last_interpolation_gpu_ms;
  double metalfx_last_optical_flow_gpu_ms;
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
  uint64_t metalfx_optical_flow_passes;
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
  uint8_t neural_optical_flow_enabled;
  uint8_t neural_optical_flow_active;
  uint8_t reserved[4];
} XelloPerformanceTelemetry;

typedef enum XelloSessionState XELLO_ENUM_U32 {
  XELLO_SESSION_IDLE = 0,
  XELLO_SESSION_LOADING = 1,
  XELLO_SESSION_RUNNING = 2,
  XELLO_SESSION_PAUSED = 3,
  XELLO_SESSION_FAULTED = 4,
  XELLO_SESSION_STOPPING = 5,
} XelloSessionState;

typedef enum XelloEdramMode XELLO_ENUM_U32 {
  XELLO_EDRAM_MODE_AUTO = 0,
  XELLO_EDRAM_MODE_TIER_A = 1,
  XELLO_EDRAM_MODE_TIER_B = 2,
} XelloEdramMode;

typedef enum XelloReadbackMode XELLO_ENUM_U32 {
  XELLO_READBACK_MODE_AUTO = 0,
  XELLO_READBACK_MODE_NONE = 1,
  XELLO_READBACK_MODE_FAST = 2,
  XELLO_READBACK_MODE_FULL = 3,
} XelloReadbackMode;

typedef enum XelloNetworkMode XELLO_ENUM_U32 {
  XELLO_NETWORK_MODE_OFFLINE = 0,
  XELLO_NETWORK_MODE_SYSTEM_LINK = 1,
} XelloNetworkMode;

typedef struct XelloNetworkTelemetry {
  XelloNetworkMode mode;
  uint8_t initialized;
  uint8_t bonjour_active;
  uint16_t system_link_port;
  uint32_t local_virtual_ipv4;
  uint32_t discovered_peer_count;
  uint32_t active_socket_count;
  char local_ipv4_text[32];
  char service_type[32];
} XelloNetworkTelemetry;

typedef enum XelloCVarSource XELLO_ENUM_U32 {
  XELLO_CVAR_SOURCE_GLOBAL_CONFIG = 1,
  XELLO_CVAR_SOURCE_RUNTIME_OVERRIDE = 5,
} XelloCVarSource;

typedef struct XelloVirtualGamepad {
  uint16_t buttons;
  uint8_t left_trigger;
  uint8_t right_trigger;
  int16_t thumb_lx;
  int16_t thumb_ly;
  int16_t thumb_rx;
  int16_t thumb_ry;
} XelloVirtualGamepad;

typedef struct XelloExecutableEntry {
  char relative_path[256];
  uint32_t title_id;
  uint8_t is_default;
  uint8_t reserved[3];
} XelloExecutableEntry;

typedef struct XelloGameMetadata {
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
} XelloGameMetadata;

typedef struct XelloRuntimeSnapshot {
  XelloSessionState state;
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
} XelloRuntimeSnapshot;

typedef struct XelloTitlePatchInfo {
  char name[128];
  char desc[256];
  char author[64];
  char source_file[128];
  uint32_t entry_count;
  bool default_enabled;
  bool is_enabled;
  bool has_user_override;
  uint8_t reserved;
} XelloTitlePatchInfo;

typedef void (*XelloStateChangeCallback)(XelloSessionState new_state, void* user_data);

#undef XELLO_ENUM_U32

#ifdef __cplusplus
}
#endif

#endif  // XELLO_BRIDGE_XELLO_BRIDGE_TYPES_H_
