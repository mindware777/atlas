#version 460

layout(location = 0) out vec2 v_ndc;
layout(location = 1) out vec2 v_uv;

// One triangle covering the screen; depth 0 = far plane in reverse-Z.
void main() {
    vec2 p = vec2((gl_VertexIndex << 1) & 2, gl_VertexIndex & 2);
    v_uv = p;
    v_ndc = p * 2.0 - 1.0;
    gl_Position = vec4(v_ndc, 0.0, 1.0);
}
