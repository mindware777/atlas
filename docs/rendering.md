# ATLAS rendering notes

How `atlas-render` draws a frame, and the techniques behind each step. Code: `crates/atlas-render/src/lib.rs`
(frame building), `shaders/` (GLSL compiled to SPIR-V at build time), `quality.rs` (runtime options).

## Frame structure

The internal render resolution is fixed at startup (`RendererDesc`), so every render target is allocated once. Two
frames are in flight (`FRAMES_IN_FLIGHT`). Per frame:

1. **Staged uploads**: mesh and texture data written since the last frame is copied from a per-frame staging buffer.
2. **Culling and instancing** (`prepare_instances`): every draw is culled (frustum, distance range, screen size), then
   sorted by `(mesh, material)` and turned into instanced draws. Shadow draws are sorted by mesh only, since shadows
   ignore materials.
3. **Shadow pass**: one sun shadow map around the camera.
4. **Scene pass**: HDR color with reverse-Z depth; meshes first, then the sky.
5. **Composite pass** into the swapchain: exposure, ACES tonemapping, the hair-edge filter, letterboxing, then UI.
6. **Capture** (optional): the swapchain image is copied to a host-visible buffer (see "Frame capture").

## Memory layout

- **One vertex buffer and one index buffer** for all geometry, sub-allocated per mesh by a range allocator
  (`alloc.rs`). Streaming the world in and out never creates buffers. Capacities are `VERTEX_CAPACITY` and
  `INDEX_CAPACITY`.
- Destroyed meshes keep their ranges for `FRAMES_IN_FLIGHT + 1` frames, since a frame in flight may still read them.
  If an allocation fails while frees are pending (typical when a scene change unloads and loads a lot in one frame),
  `create_mesh` waits for the GPU to go idle, releases them at once and retries.
- **Bindless textures**: one descriptor array indexed by material, so draws never rebind textures.
- **Camera-relative positions**: world positions are `f64` (`DVec3`); everything sent to the GPU is relative to the
  camera, so precision holds far from the origin.
- **Static batches** (`StaticBatch`): prebuilt draw lists (one streamed cell, one building) with node matrices resolved
  at build time. A batch is culled by its bounds first, then per item.

## Shading (`mesh.frag`)

- **Materials**: base color × vertex color × texture. PBR materials add a normal map and an ORM map (occlusion,
  roughness, metalness).
- **Normal mapping without stored tangents**: the tangent frame is derived per pixel from screen-space derivatives of
  position and UV (`mapped_normal`), so imported meshes need no tangent attribute.
- **PBR**: Lambert diffuse plus GGX specular with Schlick Fresnel and height-correlated Smith visibility (`surface`),
  scaled to the renderer's irradiance-over-π convention.
- **Skin**: wrapped diffuse with a red-shifted wrap term (a cheap stand-in for subsurface scattering), mixed with the
  GGX lobe and attenuated by cavity occlusion (`skin_light`).
- **Hair cards (fiber)**: alpha-tested cards lit with two shifted longitudinal highlights along the strand direction
  recovered from the card UVs (Kajiya-Kay/Marschner-style), a wrap term and a small rim lobe (`fiber_light`). Scene
  alpha is 0 on hair, which the composite pass uses as a mask.
- **Ambient**: a sky/ground hemisphere blend by normal.
- **Local lights**: up to 16 nearest point/spot lights per frame, with inverse-square falloff windowed to zero at the
  light radius and smoothstep spot cones. No local-light shadows.
- **Unlit** materials keep shadows and day/night but drop N·L; plain materials get Lambert with a soft Blinn-Phong
  highlight.
- **Fog**: exponential by distance, toward the fog color.
- **Debug views** (`Quality::view`): albedo, normals, shadow factor, lighting on white.

## Sun shadows

- **One map** (resolution fixed at startup), an orthographic box around the camera, centered a little ahead of it or
  at `Environment::shadow_center`, with `shadow_extent` as its half size.
- **Texel snapping**: the light-space center is snapped to whole shadow texels in world space (in `f64`), so shadows
  don't shimmer as the camera moves.
- **Normal offset**: the lookup position is pushed along the normal, more on surfaces facing away from the light, to
  hide acne. A constant depth bias handles the rest.
- **PCF** with a hardware comparison sampler; radius from `Quality::shadow_filter` (0 = one tap … 3 = 7×7), changed by
  distance tier (below). Lookups fade to `shadow.w` (the out-of-area value) near the map edge.
- Draws can opt out of receiving (`DrawParams::receive_shadow`) or casting (`cast_shadow`), cast only within a distance
  (`shadow_distance`), or exist only in the shadow pass (`shadow_only`).

## Rendering by distance

Quality follows distance from the camera: ultra-close gets everything, farther away detail is cut as far as it stops
being visible.

| Mechanism | Where | What it does |
|---|---|---|
| Shading tiers | `Quality::lod_near` (4 m), `lod_far` (25 m); `G.debug.z/w` | Closer than `lod_near`: shadow PCF one step wider. Beyond `lod_far`: PCF takes one tap, and the normal map fades out over `lod_far`…1.5 × `lod_far` and isn't sampled past it. |
| Distance ranges | `DrawParams::min_distance` / `max_distance` | Culls a draw outside its range; a detailed mesh `[0, d]` plus a simplified one `[d, …]` makes a discrete LOD switch. |
| Screen-size culling | `Quality::min_pixels` (1 px) | Skips draws whose bounding sphere projects smaller than this radius in pixels, and skips their shadows below twice that. |
| Shadow distance | `DrawParams::shadow_distance` | Stops casting beyond it; small things far away don't cost a shadow draw. |
| Shadow proxies | `DrawParams::shadow_only` | A coarse mesh casts the shadow for a detailed mesh drawn with `cast_shadow: false`. |
| Mesh simplification | `atlas::asset::simplify` | Builds LOD meshes at load time (below). |
| Global scale | `Quality::draw_distance` | Multiplies the tier distances and every draw's distance range together, so a lower setting moves all switches closer. |

**Simplification** (`atlas-asset/src/simplify.rs`) is grid vertex clustering: vertices are grouped by a uniform grid
cell and by which of six axis directions their normal faces (so the two sides of a thin panel don't merge), each group
becomes one vertex at the average position and normal (UVs, color and skin weights from the first member), and
degenerate or duplicate triangles are dropped. It's fast and keeps skinning, so `model_lod` works on skinned
characters (same nodes and skins, so poses fit). Meshes smaller than a cell are kept unchanged. The vertex error is at
most about a cell, so a tier made with cell size `c` is invisible beyond the distance where `c` projects to about one
pixel: `c × px_per_radian`, where `px_per_radian = height / 2 / tan(fov_y / 2)`.

## Composite and post

- **Exposure** (environment × `Quality::exposure`) and **ACES** (Narkowicz's filmic fit).
- **Hair-edge filter**: where the scene alpha mask says hair (on the pixel or a neighbor), a 3×3 tent filter is applied
  in display range, which stabilizes single-pixel strands and gaps without blurring the rest of the image.
- **sRGB**: written by the swapchain format, or converted in the shader on UNORM swapchains.

## Sky

A procedural gradient from horizon to zenith, fading to fog below the horizon, with a sun disc and glow, and hashed
stars that fade in as the sky darkens (`sky.frag`).

## Characters

- **CPU skinning** (`skin.rs`): linear-blend skinning on the CPU, streamed into per-frame vertex ranges (one per frame
  in flight, so the GPU never reads a range being rewritten). Each `SkinnedInstance` owns its ranges.
- **Retargeting** (`retarget.rs`) between skeletons (UE ↔ Biped / Mixamo) with root motion Keep / InPlace.
- **Compute jobs** (`compute.rs`): small synchronous kernels with an in/out prefix and an immutable tail (for example
  inference weights), for CPU consumers such as the TinyNeDO cloth correction in Prison.

## Frame capture and fixed timestep

- `Renderer::set_capture(true)` adds `TRANSFER_SRC` usage to the swapchain (when supported) and, after the composite
  pass, copies the presented image into a host-visible buffer; `take_capture()` returns it as a `CapturedFrame` (size,
  BGRA or RGBA, pixels). The frame waits for its fence, so capture is meant for offline recording, not live play.
- `Engine::set_fixed_dt(Some(dt))` makes every frame advance exactly `dt` of game time regardless of wall time, so slow
  offline rendering still produces smooth video.

## Statistics

`Renderer::stats()` returns per-frame counts (draws submitted and visible, instanced calls, shadow instances,
triangles) and `gpu_time_ms()` the GPU time; the developer overlay (`atlas::dev`, F12) shows them with CPU timings.

## Next steps

- GPU skinning (CPU skinning dominates dense crowds).
- Error-driven (QEM) simplification, so near LODs can come closer without faces and hands collapsing.
- Shadow cascades instead of one map with distance-dependent PCF.
- SSAO, IBL from HDRIs, bloom, TAA, volumetric light shafts, local-light shadows.
