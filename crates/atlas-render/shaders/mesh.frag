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

// Distance tiers (G.debug.z near, G.debug.w far): the shadow filter is
// one step wider in close-up and a single tap far away.
int shadow_radius(float vd) {
    int r = int(G.debug.y);
    if (G.debug.w > 0.0 && vd > G.debug.w) return 0;
    if (vd < G.debug.z) return min(r + 1, 3);
    return r;
}

float shadow_factor(vec3 world, vec3 n, float ndl) {
    if (G.params.w == 0.0) return 1.0;
    // Normal offset hides acne on surfaces facing away from the light.
    vec3 p = world + n * (G.shadow.x * (1.5 + 3.0 * (1.0 - ndl)));
    vec4 lp = G.light_view_proj * vec4(p, 1.0);
    vec3 c = lp.xyz / lp.w;
    vec2 uv = c.xy * 0.5 + 0.5;
    if (any(lessThan(uv, vec2(0.0))) || any(greaterThan(uv, vec2(1.0))) || c.z >= 1.0) return G.shadow.w;
    float texel = G.params.z;
    int r = shadow_radius(length(world));
    float sum = 0.0;
    for (int y = -r; y <= r; y++)
        for (int x = -r; x <= r; x++)
            sum += texture(shadow_map, vec3(uv + vec2(x, y) * texel, c.z - G.shadow.y));
    float taps = float((2 * r + 1) * (2 * r + 1));
    vec2 edge = min(uv, 1.0 - uv);
    return mix(G.shadow.w, sum / taps, smoothstep(0.0, 0.08, min(edge.x, edge.y)));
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

// Two shifted longitudinal highlights, with the bitangent recovered
// from card UVs. Fiber lighting is invariant to the side of the strip.
vec3 fiber_light(vec3 t, vec3 n, vec3 v, vec3 l, vec3 base) {
    vec3 h = normalize(l + v);
    float th = dot(t, h);
    float tl = dot(t, l);
    float along = sqrt(max(0.0, 1.0 - tl*tl));
    float primary = exp(-72.0 * (th - 0.10) * (th - 0.10));
    float secondary = exp(-26.0 * (th + 0.21) * (th + 0.21));
    // The scalp blocks light from the far side. Keep a small forward
    // scattering lobe at the rim without lighting the entire rear hemisphere.
    float nl = dot(n, l);
    float wrap = clamp(0.22 + 0.78 * nl, 0.0, 1.0);
    float rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 4.0);
    return along * (wrap * (0.54 * base + 0.007 * primary + 0.52 * base * secondary)
                    + 0.28 * rim * max(-nl, 0.0) * base);
}

vec3 skin_light(vec3 n, vec3 v, vec3 l, vec3 base, vec3 orm) {
    float nl = dot(n, l);
    vec3 wrap = vec3(0.38, 0.20, 0.14);
    vec3 diffuse = max((nl + wrap) / (1.0 + wrap), vec3(0.0)) * base;
    vec3 reflected = surface(n, v, l, base, orm);
    // Cavity and root occlusion also attenuate the broad unshadowed
    // lights. This keeps the specular lobe off the hair underlayer.
    return mix(diffuse, reflected, 0.40) * mix(0.18, 1.0, orm.r);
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
    bool fiber = (m.flags & MATERIAL_FIBER) != 0u;
    bool skin = (m.flags & MATERIAL_SKIN) != 0u;
    if (fiber && base.a < FIBER_CLIP) discard;
    vec3 axis = dy * ux.x - dx * uy.x;
    if (fiber) {
        float det = ux.x * uy.y - ux.y * uy.x;
        axis = dot(axis,axis) > 1e-24 ? normalize(axis) * sign(det) : n;
    }
    if (pbr) {
        // Far tier: normal detail fades out (and isn't sampled) beyond it.
        float vd = length(v_pos);
        float detail = G.debug.w > 0.0 ? 1.0 - smoothstep(G.debug.w, G.debug.w * 1.5, vd) : 1.0;
        if (detail > 0.0) {
            vec3 nm = textureGrad(textures[nonuniformEXT(m.normal)], v_uv, ux, uy).xyz;
            n = normalize(mix(n, mapped_normal(n, nm * 2.0 - 1.0, dx, dy, ux, uy), detail));
        }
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
        if (fiber || skin) {
            local += L.color.rgb * atten * (fiber ? fiber_light(axis, n, view, ld, base.rgb)
                                                  : skin_light(n, view, ld, base.rgb, orm));
            continue;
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
    if (fiber || skin) {
        vec3 direct = fiber ? fiber_light(axis, n, view, l, base.rgb) : skin_light(n, view, l, base.rgb, orm);
        color = ambient * base.rgb * orm.r + local + G.sun_color.rgb * shadow * direct;
    } else if (pbr) {
        color = ambient * base.rgb * orm.r + local + G.sun_color.rgb * shadow * surface(n, view, l, base.rgb, orm);
    } else if ((m.flags & MATERIAL_UNLIT) != 0u) {
        // Authored to look flat: keep shadows and day/night, drop N·L.
        color = base.rgb * (G.sun_color.rgb * 0.55 * shadow + ambient * 1.4 + local);
    } else {
        float sun_spec = pow(max(dot(n, normalize(l + view)), 0.0), 32.0) * 0.08 * ndl;
        color = base.rgb * (G.sun_color.rgb * (ndl + sun_spec) * shadow + ambient + local);
    }

    int debug_view = int(G.debug.x);
    if (debug_view != 0) {
        if (debug_view == 1) color = base.rgb;
        else if (debug_view == 2) color = n * 0.5 + 0.5;
        else if (debug_view == 3) color = vec3(shadow);
        else {
            // White surface: ambient + Lambert sun + local lights.
            vec3 white = ambient + G.sun_color.rgb * ndl * shadow;
            for (int i = 0; i < count; i++) {
                Light L = G.lights[i];
                vec3 d = L.pos_radius.xyz - v_pos;
                float dist = length(d);
                float r = L.pos_radius.w;
                if (dist >= r) continue;
                vec3 ld = d / max(dist, 1e-4);
                float edge = 1.0 - (dist / r) * (dist / r);
                float atten = edge * edge / (1.0 + dist * dist);
                if (L.spot_dir.w > 0.0) atten *= smoothstep(L.spot_cos.y, L.spot_cos.x, dot(-ld, L.spot_dir.xyz));
                white += L.color.rgb * atten * max(dot(n, ld), 0.0);
            }
            color = white;
        }
        o_color = vec4(color, 1.0);
        return;
    }

    float dist = length(v_pos);
    float fog = 1.0 - exp(-dist * G.fog.w);
    color = mix(color, G.fog.rgb, clamp(fog, 0.0, 1.0));
    // Scene alpha is an internal mask for the subpixel fiber resolve.
    o_color = vec4(color, fiber ? 0.0 : 1.0);
}
