#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec2 v_uv;
layout(location = 1) flat in uint v_material;

void main() {
    Material m = materials[v_material];
    vec2 du = dFdx(v_uv), dv = dFdy(v_uv);
    if ((m.flags & MATERIAL_FIBER) != 0u &&
        textureGrad(textures[nonuniformEXT(m.texture)], v_uv, du, dv).a < FIBER_CLIP) discard;
}
