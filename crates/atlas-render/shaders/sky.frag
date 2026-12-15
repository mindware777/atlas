#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec2 v_ndc;
layout(location = 0) out vec4 o_color;

float hash(vec3 p) {
    p = fract(p * 0.3183099 + 0.1);
    p *= 17.0;
    return fract(p.x * p.y * p.z * (p.x + p.y + p.z));
}

void main() {
    vec4 p = G.inv_view_proj * vec4(v_ndc, 1.0, 1.0);
    vec3 dir = normalize(p.xyz / p.w);
    float h = dir.y;
    vec3 col = mix(G.sky_horizon.rgb, G.sky_zenith.rgb, pow(clamp(h, 0.0, 1.0), 0.5));
    if (h < 0.0) col = mix(G.sky_horizon.rgb, G.fog.rgb, clamp(-h * 6.0, 0.0, 1.0));

    float sd = max(dot(dir, G.sun_dir.xyz), 0.0);
    col += G.sun_color.rgb * (pow(sd, 1200.0) * 30.0 + pow(sd, 16.0) * 0.12);

    // Stars fade in as the sky darkens.
    float night = clamp(1.0 - dot(G.sky_zenith.rgb, vec3(4.0)), 0.0, 1.0);
    if (h > 0.0 && night > 0.0) {
        vec3 cell = floor(dir * 350.0);
        float s = step(0.997, hash(cell));
        col += vec3(s * night * 1.5 * h);
    }
    o_color = vec4(col, 1.0);
}
