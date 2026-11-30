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

#ifdef __cplusplus
}
#endif

#endif  // XMETAL_BRIDGE_XMETAL_BRIDGE_H_
