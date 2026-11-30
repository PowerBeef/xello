// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#ifndef XMETAL_BRIDGE_XMETAL_BRIDGE_H_
#define XMETAL_BRIDGE_XMETAL_BRIDGE_H_

#include "xmetal_bridge_types.h"

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* xmetal_version_string(void);
const char* xmetal_build_config_string(void);
uint32_t xmetal_module_count(void);
int32_t xmetal_query_host_telemetry(XMetalHostTelemetry* out_telemetry);
XMetalEngine* xmetal_engine_create(void);
void xmetal_engine_destroy(XMetalEngine* engine);

int32_t xmetal_engine_get_audio_telemetry(const XMetalEngine* engine,
                                          XMetalAudioTelemetry* out_telemetry);
int32_t xmetal_engine_get_input_telemetry(const XMetalEngine* engine,
                                          XMetalInputTelemetry* out_telemetry);
int32_t xmetal_engine_get_controller_info(const XMetalEngine* engine, uint32_t user_index,
                                          XMetalControllerInfo* out_info);
int32_t xmetal_engine_set_audio_muted(XMetalEngine* engine, uint8_t muted);
int32_t xmetal_engine_set_audio_force_stereo(XMetalEngine* engine, uint8_t force_stereo);
XMetalGuideButtonAction xmetal_engine_query_guide_button_action(const XMetalEngine* engine);
int32_t xmetal_engine_open_guide_button_settings(const XMetalEngine* engine, char* error_buffer,
                                                 uint32_t error_buffer_size);
int32_t xmetal_engine_set_keyboard_key(XMetalEngine* engine, uint16_t mac_key_code,
                                       uint8_t pressed);
int32_t xmetal_engine_set_guide_button_callback(XMetalEngine* engine,
                                                XMetalGuideButtonCallback callback,
                                                void* user_data);

int32_t xmetal_engine_get_performance_telemetry(const XMetalEngine* engine,
                                                XMetalPerformanceTelemetry* out_telemetry);
int32_t xmetal_engine_set_upscaler_mode(XMetalEngine* engine, XMetalUpscalerMode mode);
int32_t xmetal_engine_set_frame_interpolation(XMetalEngine* engine, uint8_t enabled);
int32_t xmetal_engine_set_hdr_edr(XMetalEngine* engine, uint8_t enabled);
int32_t xmetal_engine_set_target_fps(XMetalEngine* engine, uint32_t target_fps);
int32_t xmetal_engine_attach_metal_layer(XMetalEngine* engine, void* ca_metal_layer);
int32_t xmetal_engine_detach_metal_layer(XMetalEngine* engine);

#ifdef __cplusplus
}
#endif

#endif  // XMETAL_BRIDGE_XMETAL_BRIDGE_H_
