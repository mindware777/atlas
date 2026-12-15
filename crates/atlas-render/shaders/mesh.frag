#version 460
#extension GL_GOOGLE_include_directive : require
#include "common.glsl"

layout(location = 0) in vec3 v_pos;
layout(location = 1) in vec3 v_normal;
layout(location = 2) in vec2 v_uv;
layout(location = 3) in vec4 v_color;
layout(location = 4) flat in uint v_material;
layout(location = 5) flat in uint v_flags;

layout(location = 0) out vec4 o_color;

float shadow_factor(vec3 world, vec3 n, float ndl) {
    if (G.params.w == 0.0) return 1.0;
    // Normal offset hides acne on surfaces facing away from the light.
    vec3 p = world + n * (G.shadow.x * (1.5 + 3.0 * (1.0 - ndl)));
    vec4 lp = G.light_view_proj * vec4(p, 1.0);
    vec3 c = lp.xyz / lp.w;
    vec2 uv = c.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || c.z >= 1.0) return G.shadow.w;
    float texel = G.params.z;
    float sum = 0.0;
    for (int y = -1; y <= 1; y++)
        for (int x = -1; x <= 1; x++)
            sum += texture(shadow_map, vec3(uv + vec2(x, y) * texel, c.z - G.shadow.y));
    vec2 edge = min(uv, 1.0 - uv);
    return mix(G.shadow.w, sum / 9.0, smoothstep(0.0, 0.08, min(edge.x, edge.y)));
}

// Derive the tangent frame from screen-space gradients. glTF's V axis
// points down, so a positive green channel points toward decreasing V.
vec3 mapped_normal(vec3 n, vec3 sample_n, vec3 dx, vec3 dy, vec2 ux, vec2 uy) {
    float det = ux.x * uy.y - ux.y * uy.x;
    vec3 t = (dx * uy.y - dy * ux.y) * sign(det);
    t -= dot(n, t) * n;
    if (dot(t, t) < 1e-20) return n;
    t = normalize(t);
    vec3 b = cross(n, t);
    if (dot(b, (dy * ux.x - dx * uy.x) * sign(det)) > 0.0) b = -b;
    return normalize(mat3(t, b, n) * sample_n);
}

// Lambert diffuse and GGX specular with Schlick Fresnel and Smith visibility.
vec3 surface(vec3 n, vec3 v, vec3 l, vec3 albedo, vec3 orm) {
    float nl = max(dot(n, l), 0.0);
    float nv = max(dot(n, v), 0.001);
    vec3 h = normalize(l + v);
    float nh = max(dot(n, h), 0.0);
    float a = max(orm.g * orm.g, 0.02);
    float a2 = a * a;
    float d = nh * nh * (a2 - 1.0) + 1.0;
    float visibility = 0.5 / max(nl * sqrt(nv*nv*(1.0-a2)+a2) + nv * sqrt(nl*nl*(1.0-a2)+a2), 1e-5);
    vec3 f0 = mix(vec3(0.04), albedo, orm.b);
    vec3 f = f0 + (1.0 - f0) * pow(1.0 - clamp(dot(v, h), 0.0, 1.0), 5.0);
    // Match the renderer's convention of irradiance divided by pi.
    return nl * ((1.0 - f) * (1.0 - orm.b) * albedo + f * visibility * a2 / (d*d));
}

void main() {
    Material m = materials[v_material];
    vec4 base = m.color * v_color;
    if (m.texture != NO_TEXTURE) base *= texture(textures[nonuniformEXT(m.texture)], v_uv);

    vec3 n = normalize(v_normal);
    vec3 l = G.sun_dir.xyz;
    float ndl = max(dot(n, l), 0.0);
    float shadow = (v_flags & 1u) != 0u ? 1.0 : shadow_factor(v_pos, n, ndl);
    bool pbr = m.normal != NO_TEXTURE && (m.flags & MATERIAL_UNLIT) == 0u;
    vec3 orm = vec3(1.0);
    vec3 dx = dFdx(v_pos), dy = dFdy(v_pos);
    vec2 ux = dFdx(v_uv), uy = dFdy(v_uv);
    if (pbr) {
        vec3 nm = textureGrad(textures[nonuniformEXT(m.normal)], v_uv, ux, uy).xyz;
        n = mapped_normal(n, nm * 2.0 - 1.0, dx, dy, ux, uy);
        orm = textureGrad(textures[nonuniformEXT(m.orm)], v_uv, ux, uy).rgb;
    }
    vec3 ambient = mix(G.ambient_ground.rgb, G.ambient_sky.rgb, n.y * 0.5 + 0.5);

    vec3 local = vec3(0.0);
    vec3 view = normalize(-v_pos);
    int count = int(G.shadow.z);
    for (int i = 0; i < count; i++) {
        Light L = G.lights[i];
        vec3 d = L.pos_radius.xyz - v_pos;
        float dist = length(d);
        float r = L.pos_radius.w;
        if (dist >= r) continue;
        vec3 ld = d / max(dist, 1e-4);
        float atten = 1.0 / (1.0 + dist * dist);
        float edge = 1.0 - (dist / r) * (dist / r);
        atten *= edge * edge;
        if (L.spot_dir.w > 0.0) {
            float c = dot(-ld, L.spot_dir.xyz);
            atten *= smoothstep(L.spot_cos.y, L.spot_cos.x, c);
        }
        if (pbr) {
            local += L.color.rgb * atten * surface(n, view, ld, base.rgb, orm);
            continue;
        }
        float nl = max(dot(n, ld), 0.0);
        // Soft Blinn-Phong highlight so surfaces read as solid.
        float spec = pow(max(dot(n, normalize(ld + view)), 0.0), 24.0) * 0.12;
        local += L.color.rgb * atten * (nl + spec * nl);
    }

    vec3 color;
    if (pbr) {
        color = ambient * base.rgb * orm.r + local + G.sun_color.rgb * shadow * surface(n, view, l, base.rgb, orm);
    } else if ((m.flags & MATERIAL_UNLIT) != 0u) {
        // Authored to look flat: keep shadows and day/night, drop N·L.
        color = base.rgb * (G.sun_color.rgb * 0.55 * shadow + ambient * 1.4 + local);
    } else {
        float sun_spec = pow(max(dot(n, normalize(l + view)), 0.0), 32.0) * 0.08 * ndl;
        color = base.rgb * (G.sun_color.rgb * (ndl + sun_spec) * shadow + ambient + local);
    }

    float dist = length(v_pos);
    float fog = 1.0 - exp(-dist * G.fog.w);
    color = mix(color, G.fog.rgb, clamp(fog, 0.0, 1.0));
    o_color = vec4(color, 1.0);
}
