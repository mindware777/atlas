#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 a_pos;

void main() {
    Instance inst = instances[gl_InstanceIndex];
    vec4 p = vec4(a_pos, 1.0);
    vec3 world = vec3(dot(inst.row0, p), dot(inst.row1, p), dot(inst.row2, p));
    gl_Position = G.light_view_proj * vec4(world, 1.0);
}
