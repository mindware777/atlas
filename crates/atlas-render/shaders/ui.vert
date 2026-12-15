#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec2 a_pos;     // virtual pixels, origin top-left
layout(location = 1) in vec2 a_uv;
layout(location = 2) in vec4 a_color;   // sRGB
layout(location = 3) in uint a_tex;

layout(location = 0) out vec2 v_uv;
layout(location = 1) out vec4 v_color;
layout(location = 2) flat out uint v_tex;

void main() {
    v_uv = a_uv;
    v_color = vec4(srgb_to_linear(a_color.rgb), a_color.a);
    v_tex = a_tex;
    gl_Position = vec4(a_pos / pc.screen * 2.0 - 1.0, 0.0, 1.0);
}
