#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 a_pos;
layout(location = 1) in vec3 a_normal;
layout(location = 2) in vec2 a_uv;
layout(location = 3) in vec4 a_color;

layout(location = 0) out vec3 v_pos;
layout(location = 1) out vec3 v_normal;
layout(location = 2) out vec2 v_uv;
layout(location = 3) out vec4 v_color;
layout(location = 4) flat out uint v_material;
layout(location = 5) flat out uint v_flags;

void main() {
    Instance inst = instances[gl_InstanceIndex];
    vec4 p = vec4(a_pos, 1.0);
    vec3 world = vec3(dot(inst.row0, p), dot(inst.row1, p), dot(inst.row2, p));
    v_pos = world;
    v_normal = vec3(dot(inst.row0.xyz, a_normal), dot(inst.row1.xyz, a_normal), dot(inst.row2.xyz, a_normal));
    v_uv = a_uv;
    v_color = a_color * inst.tint;
    v_material = inst.info.x;
    v_flags = inst.info.y;
    gl_Position = G.view_proj * vec4(world, 1.0);
}
