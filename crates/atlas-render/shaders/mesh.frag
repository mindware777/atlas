#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 v_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec4 v_color;
layout(location = 4) flat in uint v_material;

layout(location = 0) out vec4 o_color;

float shadow_factor(vec3 world, vec3 n, float ndl) {
    if (G.params.w == 0.0) return 1.0;
    // Normal offset hides acne on surfaces facing away from the light.
    vec3 p = world + n * (0.04 + 0.12 * (1.0 - ndl));
    vec4 lp = G.light_view_proj * vec4(p, 1.0);
    vec3 c = lp.xyz / lp.w;
    vec2 uv = c.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || c.z >= 1.0) return 1.0;
    float texel = G.params.z;
    float sum = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            sum += texture(shadow_map, vec3(uv + vec2(x, y) * texel, c.z - 0.0004));
    vec2 edge = min(uv, 1.0 - uv);
    return mix(1.0, sum / 9.0, smoothstep(0.0, 0.08, min(edge.x, edge.y)));
}

void main() {
    Material m = materials[v_material];
    vec4 base = m.color * v_color;
    if (m.texture != NO_TEXTURE) base *= texture(textures[nonuniformEXT(m.texture)], v_uv);

    vec3 n = normalize(v_normal);
    vec3 l = G.sun_dir.xyz;
    float ndl = max(dot(n, l), 0.0);
    float shadow = shadow_factor(v_pos, n, ndl);
    vec3 ambient = mix(G.ambient_ground.rgb, G.ambient_sky.rgb, n.y * 0.5 + 0.5);

    vec3 color;
    if ((m.flags & MATERIAL_UNLIT) != 0u) {
        // Authored to look flat: keep shadows and day/night, drop N·L.
        color = base.rgb * (G.sun_color.rgb * 0.55 * shadow + ambient * 1.4);
    } else {
        color = base.rgb * (G.sun_color.rgb * ndl * shadow + ambient);
    }

    float dist = length(v_pos);
    float fog = 1.0 - exp(-dist * G.fog.w);
    color = mix(color, G.fog.rgb, clamp(fog, 0.0, 1.0));
    o_color = vec4(color, 1.0);
}
