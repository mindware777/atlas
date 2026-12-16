// Shared declarations. Must match the Rust structs in src/gpu_types.rs.
#extension GL_EXT_nonuniform_qualifier : require

const int MAX_LIGHTS = 16;

struct Light {
    vec4 pos_radius;       // camera-relative position, radius
    vec4 color;
    vec4 spot_dir;         // xyz direction, w: 1 = spot, -2 = point
    vec4 spot_cos;         // x: cos inner, y: cos outer
};

struct Globals {
    mat4 view_proj;        // camera-relative: the camera sits at the origin
    mat4 inv_view_proj;
    mat4 light_view_proj;  // camera-relative as well
    vec4 sun_dir;          // xyz: unit vector toward the sun
    vec4 sun_color;        // rgb: radiance
    vec4 sky_zenith;
    vec4 sky_horizon;
    vec4 ambient_sky;
    vec4 ambient_ground;
    vec4 fog;              // rgb: color, w: density
    vec4 params;           // x: time, y: exposure, z: shadow texel size, w: shadows on
    vec4 shadow;           // x: shadow texel world size, y: depth bias, z: light count, w: fallback
    vec4 debug;            // x: view (0 final, 1 albedo, 2 normals, 3 shadow, 4 lighting), y: shadow filter radius,
                           // z: near tier (m), w: far tier (m); 0 = off
    Light lights[MAX_LIGHTS];
};

struct Instance {
    vec4 row0;             // 3x4 affine transform, rows, camera-relative
    vec4 row1;
    vec4 row2;
    vec4 tint;
    uvec4 info;            // x: material, y: flags (1 = ignore shadow map)
};

struct Material {
    vec4 color;
    uint texture;          // 0xFFFFFFFF = none
    uint flags;            // MATERIAL_* bits
    uint normal;
    uint orm;
};

const uint NO_TEXTURE = 0xFFFFFFFFu;
const uint MATERIAL_UNLIT = 1u;
const uint MATERIAL_FIBER = 2u;
const uint MATERIAL_SKIN = 4u;
const float FIBER_CLIP = 0.32;

layout(set = 0, binding = 0) uniform sampler2D textures[];
layout(set = 0, binding = 1, std430) readonly buffer Materials { Material materials[]; };
layout(set = 0, binding = 2, std430) readonly buffer Instances { Instance instances[]; };
layout(set = 0, binding = 3, std430) readonly buffer GlobalsBuf { Globals globals[]; };
layout(set = 0, binding = 4) uniform sampler2DShadow shadow_map;
layout(set = 0, binding = 5) uniform sampler2D scene_color;

layout(push_constant) uniform Push {
    uint frame;            // index into globals[]
    uint swap_unorm;       // 1 if the swapchain needs manual sRGB encoding
    vec2 screen;           // UI virtual resolution
} pc;

#define G globals[pc.frame]

vec3 srgb_to_linear(vec3 c) {
    return mix(c / 12.92, pow((c + 0.055) / 1.055, vec3(2.4)), greaterThan(c, vec3(0.04045)));
}

vec3 linear_to_srgb(vec3 c) {
    return mix(c * 12.92, 1.055 * pow(c, vec3(1.0 / 2.4)) - 0.055, greaterThan(c, vec3(0.0031308)));
}
