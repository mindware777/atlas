#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 1) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

// Narkowicz's ACES filmic fit.
vec3 aces(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

void main() {
    vec3 c = aces(texture(scene_color, v_uv).rgb * G.params.y);
    if (pc.swap_unorm != 0u) c = linear_to_srgb(c);
    o_color = vec4(c, 1.0);
}
