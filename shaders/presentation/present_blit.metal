// Copyright (c) 2026 X-Metal Contributors
// SPDX-License-Identifier: BSD-3-Clause

#include <metal_stdlib>
using namespace metal;

struct PresentBlitVertexOut {
    float4 position [[position]];
    float2 texcoord;
};

vertex PresentBlitVertexOut present_blit_vertex(uint vertex_id [[vertex_id]]) {
    const float2 uv = float2(float((vertex_id << 1u) & 2u), float(vertex_id & 2u));

    PresentBlitVertexOut out;
    out.position = float4(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f, 0.0f, 1.0f);
    out.texcoord = uv;
    return out;
}

fragment float4 present_blit_fragment(
    PresentBlitVertexOut in [[stage_in]],
    texture2d<float, access::sample> source_texture [[texture(0)]],
    sampler source_sampler [[sampler(0)]]) {
    return source_texture.sample(source_sampler, in.texcoord);
}
