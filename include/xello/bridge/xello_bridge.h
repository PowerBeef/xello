// Copyright (c) 2026 Xello Contributors
// SPDX-License-Identifier: BSD-3-Clause

#ifndef XELLO_BRIDGE_XELLO_BRIDGE_H_
#define XELLO_BRIDGE_XELLO_BRIDGE_H_

#include "xello_bridge_types.h"

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* xello_version_string(void);
const char* xello_build_config_string(void);
uint32_t xello_module_count(void);
int32_t xello_query_host_telemetry(XelloHostTelemetry* out_telemetry);
XelloEngine* xello_engine_create(void);
void xello_engine_destroy(XelloEngine* engine);

int32_t xello_engine_get_audio_telemetry(const XelloEngine* engine,
                                         XelloAudioTelemetry* out_telemetry);
int32_t xello_engine_get_input_telemetry(const XelloEngine* engine,
                                         XelloInputTelemetry* out_telemetry);
int32_t xello_engine_get_controller_info(const XelloEngine* engine, uint32_t user_index,
                                         XelloControllerInfo* out_info);
int32_t xello_engine_set_audio_muted(XelloEngine* engine, uint8_t muted);
int32_t xello_engine_set_audio_muted_with_source(XelloEngine* engine, uint8_t muted,
                                                 XelloCVarSource source);
int32_t xello_engine_set_audio_muted_ex(XelloEngine* engine, uint8_t muted,
                                        uint8_t is_runtime_override);
int32_t xello_engine_set_audio_force_stereo(XelloEngine* engine, uint8_t force_stereo);
int32_t xello_engine_set_audio_force_stereo_with_source(XelloEngine* engine, uint8_t force_stereo,
                                                        XelloCVarSource source);
int32_t xello_engine_set_audio_force_stereo_ex(XelloEngine* engine, uint8_t force_stereo,
                                               uint8_t is_runtime_override);
XelloGuideButtonAction xello_engine_query_guide_button_action(const XelloEngine* engine);
int32_t xello_engine_open_guide_button_settings(const XelloEngine* engine, char* error_buffer,
                                                uint32_t error_buffer_size);
int32_t xello_engine_set_keyboard_key(XelloEngine* engine, uint16_t mac_key_code, uint8_t pressed);
int32_t xello_engine_reset_keyboard_state(XelloEngine* engine);
int32_t xello_engine_set_guide_button_callback(XelloEngine* engine,
                                               XelloGuideButtonCallback callback, void* user_data);

int32_t xello_engine_get_performance_telemetry(const XelloEngine* engine,
                                               XelloPerformanceTelemetry* out_telemetry);
int32_t xello_engine_set_upscaler_mode(XelloEngine* engine, XelloUpscalerMode mode);
int32_t xello_engine_set_upscaler_mode_with_source(XelloEngine* engine, XelloUpscalerMode mode,
                                                   XelloCVarSource source);
int32_t xello_engine_set_upscaler_mode_ex(XelloEngine* engine, XelloUpscalerMode mode,
                                          uint8_t is_runtime_override);
int32_t xello_engine_set_frame_interpolation(XelloEngine* engine, uint8_t enabled);
int32_t xello_engine_set_frame_interpolation_with_source(XelloEngine* engine, uint8_t enabled,
                                                         XelloCVarSource source);
int32_t xello_engine_set_frame_interpolation_ex(XelloEngine* engine, uint8_t enabled,
                                                uint8_t is_runtime_override);
int32_t xello_engine_set_neural_optical_flow(XelloEngine* engine, uint8_t enabled);
int32_t xello_engine_set_neural_optical_flow_with_source(XelloEngine* engine, uint8_t enabled,
                                                         XelloCVarSource source);
int32_t xello_engine_set_neural_optical_flow_ex(XelloEngine* engine, uint8_t enabled,
                                                uint8_t is_runtime_override);
uint8_t xello_engine_get_neural_optical_flow(const XelloEngine* engine);
int32_t xello_engine_set_hdr_edr(XelloEngine* engine, uint8_t enabled);
int32_t xello_engine_set_hdr_edr_with_source(XelloEngine* engine, uint8_t enabled,
                                             XelloCVarSource source);
int32_t xello_engine_set_hdr_edr_ex(XelloEngine* engine, uint8_t enabled,
                                    uint8_t is_runtime_override);
int32_t xello_engine_set_target_fps(XelloEngine* engine, uint32_t target_fps);
int32_t xello_engine_set_target_fps_with_source(XelloEngine* engine, uint32_t target_fps,
                                                XelloCVarSource source);
int32_t xello_engine_set_target_fps_ex(XelloEngine* engine, uint32_t target_fps,
                                       uint8_t is_runtime_override);
int32_t xello_engine_set_resolution_scale(XelloEngine* engine, uint32_t scale);
int32_t xello_engine_set_resolution_scale_with_source(XelloEngine* engine, uint32_t scale,
                                                      XelloCVarSource source);
int32_t xello_engine_set_resolution_scale_ex(XelloEngine* engine, uint32_t scale,
                                             uint8_t is_runtime_override);
uint32_t xello_engine_get_resolution_scale(const XelloEngine* engine);
int32_t xello_engine_set_rumble_enabled(XelloEngine* engine, uint8_t enabled);
int32_t xello_engine_set_rumble_enabled_with_source(XelloEngine* engine, uint8_t enabled,
                                                    XelloCVarSource source);
int32_t xello_engine_set_rumble_enabled_ex(XelloEngine* engine, uint8_t enabled,
                                           uint8_t is_runtime_override);
uint8_t xello_engine_get_rumble_enabled(const XelloEngine* engine);
int32_t xello_engine_test_controller_rumble(XelloEngine* engine, uint32_t user_index);
int32_t xello_engine_set_left_deadzone(XelloEngine* engine, uint32_t deadzone);
int32_t xello_engine_set_left_deadzone_with_source(XelloEngine* engine, uint32_t deadzone,
                                                   XelloCVarSource source);
int32_t xello_engine_set_left_deadzone_ex(XelloEngine* engine, uint32_t deadzone,
                                          uint8_t is_runtime_override);
uint32_t xello_engine_get_left_deadzone(const XelloEngine* engine);
int32_t xello_engine_set_right_deadzone(XelloEngine* engine, uint32_t deadzone);
int32_t xello_engine_set_right_deadzone_with_source(XelloEngine* engine, uint32_t deadzone,
                                                    XelloCVarSource source);
int32_t xello_engine_set_right_deadzone_ex(XelloEngine* engine, uint32_t deadzone,
                                           uint8_t is_runtime_override);
uint32_t xello_engine_get_right_deadzone(const XelloEngine* engine);
int32_t xello_engine_set_trigger_threshold(XelloEngine* engine, uint32_t threshold);
int32_t xello_engine_set_trigger_threshold_with_source(XelloEngine* engine, uint32_t threshold,
                                                       XelloCVarSource source);
int32_t xello_engine_set_trigger_threshold_ex(XelloEngine* engine, uint32_t threshold,
                                              uint8_t is_runtime_override);
uint32_t xello_engine_get_trigger_threshold(const XelloEngine* engine);
int32_t xello_engine_set_aot_cache_enabled(XelloEngine* engine, uint8_t enabled);
int32_t xello_engine_set_aot_cache_enabled_with_source(XelloEngine* engine, uint8_t enabled,
                                                       XelloCVarSource source);
int32_t xello_engine_set_aot_cache_enabled_ex(XelloEngine* engine, uint8_t enabled,
                                              uint8_t is_runtime_override);
uint8_t xello_engine_get_aot_cache_enabled(const XelloEngine* engine);
int32_t xello_engine_set_shader_cache_enabled(XelloEngine* engine, uint8_t enabled);
int32_t xello_engine_set_shader_cache_enabled_with_source(XelloEngine* engine, uint8_t enabled,
                                                          XelloCVarSource source);
int32_t xello_engine_set_shader_cache_enabled_ex(XelloEngine* engine, uint8_t enabled,
                                                 uint8_t is_runtime_override);
uint8_t xello_engine_get_shader_cache_enabled(const XelloEngine* engine);
int32_t xello_engine_attach_metal_layer(XelloEngine* engine, void* ca_metal_layer);
int32_t xello_engine_detach_metal_layer(XelloEngine* engine);
int32_t xello_engine_reconfigure_metal_layer(XelloEngine* engine, float max_edr_headroom);

int32_t xello_inspect_game_package(const char* path, const char* profiles_dir,
                                   XelloGameMetadata* out_meta);
int32_t xello_inspect_game_package_with_fallback(const char* path, const char* user_profiles_dir,
                                                 const char* bundled_profiles_dir,
                                                 XelloGameMetadata* out_meta);
int32_t xello_inspect_package_executables(const char* container_path,
                                          XelloExecutableEntry* out_entries, uint32_t max_entries,
                                          uint32_t* out_count);
int32_t xello_engine_launch_title_async(XelloEngine* engine, const char* path,
                                        const char* profiles_dir, const char* patches_dir);
int32_t xello_engine_launch_executable_async(XelloEngine* engine, const char* container_path,
                                             const char* xex_relative_path,
                                             const char* profiles_dir, const char* patches_dir);
int32_t xello_engine_pause(XelloEngine* engine);
int32_t xello_engine_resume(XelloEngine* engine);
int32_t xello_engine_reset(XelloEngine* engine);
int32_t xello_engine_stop(XelloEngine* engine);
int32_t xello_engine_swap_disc(XelloEngine* engine, const char* utf8_disc_path);
uint64_t xello_engine_get_disc_swap_generation(const XelloEngine* engine);
uint64_t xello_recommend_texture_cache_budget_mib(uint64_t unified_memory_bytes);
XelloSessionState xello_engine_get_session_state(const XelloEngine* engine);
int32_t xello_engine_get_runtime_snapshot(const XelloEngine* engine,
                                          XelloRuntimeSnapshot* out_snapshot);
int32_t xello_engine_set_state_change_callback(XelloEngine* engine,
                                               XelloStateChangeCallback callback, void* user_data);
int32_t xello_engine_set_edram_mode(XelloEngine* engine, XelloEdramMode mode);
int32_t xello_engine_set_edram_mode_with_source(XelloEngine* engine, XelloEdramMode mode,
                                                XelloCVarSource source);
int32_t xello_engine_set_edram_mode_ex(XelloEngine* engine, XelloEdramMode mode,
                                       uint8_t is_runtime_override);
XelloEdramMode xello_engine_get_edram_mode(const XelloEngine* engine);
int32_t xello_engine_set_readback_mode(XelloEngine* engine, XelloReadbackMode mode);
int32_t xello_engine_set_readback_mode_with_source(XelloEngine* engine, XelloReadbackMode mode,
                                                   XelloCVarSource source);
int32_t xello_engine_set_readback_mode_ex(XelloEngine* engine, XelloReadbackMode mode,
                                          uint8_t is_runtime_override);
XelloReadbackMode xello_engine_get_readback_mode(const XelloEngine* engine);
int32_t xello_engine_set_license_mask(XelloEngine* engine, uint32_t mask);
int32_t xello_engine_set_license_mask_with_source(XelloEngine* engine, uint32_t mask,
                                                  XelloCVarSource source);
int32_t xello_engine_set_license_mask_ex(XelloEngine* engine, uint32_t mask,
                                         uint8_t is_runtime_override);
uint32_t xello_engine_get_license_mask(const XelloEngine* engine);
int32_t xello_engine_set_network_mode(XelloEngine* engine, XelloNetworkMode mode);
int32_t xello_engine_set_network_mode_with_source(XelloEngine* engine, XelloNetworkMode mode,
                                                  XelloCVarSource source);
int32_t xello_engine_set_network_mode_ex(XelloEngine* engine, XelloNetworkMode mode,
                                         uint8_t is_runtime_override);
XelloNetworkMode xello_engine_get_network_mode(const XelloEngine* engine);
int32_t xello_engine_get_network_telemetry(const XelloEngine* engine,
                                           XelloNetworkTelemetry* out_telemetry);
int32_t xello_engine_read_profile_toml(const char* profiles_dir, uint32_t title_id, char* out_buf,
                                       uint32_t buf_size);
int32_t xello_engine_write_profile_toml(const char* profiles_dir, uint32_t title_id,
                                        const char* toml_utf8);
int32_t xello_engine_set_user_profiles_dir(XelloEngine* engine, const char* path_utf8);
int32_t xello_engine_set_patch_overrides_dir(XelloEngine* engine, const char* overrides_dir);
int32_t xello_patches_list_for_title(const char* patches_dir, const char* overrides_dir,
                                     uint32_t title_id, XelloTitlePatchInfo* out_items,
                                     uint32_t capacity, uint32_t* out_count);
int32_t xello_patches_set_enabled(const char* overrides_dir, uint32_t title_id,
                                  const char* patch_name, bool enabled);
int32_t xello_patches_reset_overrides(const char* overrides_dir, uint32_t title_id);
int32_t xello_engine_copy_frame_times(const XelloEngine* engine, double* out_ms_ring,
                                      uint32_t max_count, uint32_t* out_written);
int32_t xello_engine_clear_caches(XelloEngine* engine, uint8_t clear_aot, uint8_t clear_shaders);

int32_t xello_engine_set_virtual_gamepad(XelloEngine* engine, uint32_t user_index,
                                         const XelloVirtualGamepad* gamepad);
int32_t xello_engine_clear_virtual_gamepad(XelloEngine* engine, uint32_t user_index);
int32_t xello_engine_capture_frame_png(XelloEngine* engine, const char* out_png_path);
int32_t xello_engine_request_gpu_trace(XelloEngine* engine, const char* out_gputrace_path);

#ifdef __cplusplus
}
#endif

#endif  // XELLO_BRIDGE_XELLO_BRIDGE_H_
