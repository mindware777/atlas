#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec2 v_uv;
layout(location = 1) in vec4 v_color;
layout(location = 2) flat in uint v_tex;
layout(location = 0) out vec4 o_color;

void main() {
    vec4 c = v_color;
    if (v_tex != NO_TEXTURE) c *= texture(textures[nonuniformEXT(v_tex)], v_uv);
    if (pc.swap_unorm != 0u) c.rgb = linear_to_srgb(c.rgb);
    o_color = c;
}
