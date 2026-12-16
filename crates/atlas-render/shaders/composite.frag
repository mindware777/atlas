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
    vec4 center = texture(scene_color, v_uv);
    vec3 c = aces(center.rgb * G.params.y);
    // Cover both sides of masked hair edges. A separable [1 2 1] tent
    // stabilizes isolated strands and one-pixel gaps. Filter in display
    // range to keep bright backgrounds from wiping out dark silhouettes.
    vec2 pixel = 1.0 / vec2(textureSize(scene_color, 0));
    vec4 left = texture(scene_color, v_uv - vec2(pixel.x, 0.0));
    vec4 right = texture(scene_color, v_uv + vec2(pixel.x, 0.0));
    vec4 up = texture(scene_color, v_uv - vec2(0.0, pixel.y));
    vec4 down = texture(scene_color, v_uv + vec2(0.0, pixel.y));
    float mask = min(center.a, min(min(left.a, right.a), min(up.a, down.a)));
    if (mask < 0.999) {
        vec3 cross_sum = aces(left.rgb * G.params.y) + aces(right.rgb * G.params.y)
                       + aces(up.rgb * G.params.y) + aces(down.rgb * G.params.y);
        vec3 corners = vec3(0.0);
        for (int y = -1; y <= 1; y += 2)
            for (int x = -1; x <= 1; x += 2)
                corners += aces(textureLod(scene_color, v_uv + vec2(x, y) * pixel, 0.0).rgb * G.params.y);
        c = mix(c, (c * 4.0 + 2.0 * cross_sum + corners) / 16.0, 1.0 - mask);
    }
    // Debug views show raw values: no exposure, tonemapping or filtering.
    if (G.debug.x != 0.0) c = clamp(center.rgb, 0.0, 1.0);
    if (pc.swap_unorm != 0u) c = linear_to_srgb(c);
    o_color = vec4(c, 1.0);
}
