# Architecture

## Crates

```text
crates/rray-render   renderer library
crates/rray-usd      USD translation (the only crate depending on openusd)
apps/rray            command-line renderer
apps/rray-gui        interactive GUI
```

Dependencies point one way: `rray-render` ← `rray-usd` ← apps. The renderer knows nothing about
USD. It renders BLASes, instances, OpenPBR materials, shading networks and a light set, which is
what the USD translation produces. MoonRay splits its rendering libraries from `hdMoonray` the
same way. Another scene format (Alembic, MaterialX documents) would be a sibling of `rray-usd`.

## `rray-render` modules

| Module | Contents | MoonRay analogue |
|---|---|---|
| `geom/` | `Geom` / `Part` (authoring geometry), `curves`, `subdiv`, `Blas`, instances, the render `Scene`, OBJ/STL loaders, demo scene | `geom` |
| `accel/` | Compact BVH (32-byte nodes, multi-primitive leaves) and allocation-free traversal | `rt` (Embree) |
| `camera.rs` | `View` (renderer camera) and the orbit `Camera` controller | `rndr` camera |
| `shading/` | OpenPBR `Material`, the lobe stack (`openpbr.rs`), lobes (`microfacet`, `fresnel`, `diffuse`, `fuzz`), albedo `tables`, shader `network`s, procedural `maps` | `shading` + material shaders |
| `texturing/` | Image decoding, textures (UDIM, mips), parallel loading | `texturing` |
| `lights/` | `LightSet`, light `shapes`, the light `bvh`, `environment` maps | `pbr/light` |
| `sampling/` | `PathSampler` with fixed dimensions; Random and Z-Sobol | `pbr` samplers |
| `integrator/` | `Tracer`: shared state and two-level traversal (`mod.rs`), the path tracer (`path.rs`), viewport shading (`viewport.rs`) | `pbr` integrator |
| `render/` | `RenderSettings`, `RenderJob` / `RenderOutput`, the bucket/scanline driver | `rndr` |
| `film/` | Bucket framebuffer (`ProgressImage`), display transform, EXR/PNG output | film / output |

## `rray-usd` modules

| Module | Translates |
|---|---|
| `stage.rs` | Entry point (`load`), traversal, the hierarchy tree, the import result |
| `xform.rs` | xformOps, matrices, placement |
| `mesh.rs` | Meshes, subdivision, normals / UV primvars, GeomSubsets |
| `curves.rs` | BasisCurves |
| `gprims.rs` | Sphere, Cube, Cylinder, Cone, Capsule, Plane, Points |
| `instancing.rs` | Native instances, PointInstancer, prototypes |
| `materials.rs` | Bindings and surface shaders → OpenPBR |
| `materialx.rs` | Shader graphs → shading networks |
| `usdlux.rs` | UsdLux lights, DomeLight |
| `camera.rs` | Cameras, RenderSettings, USD camera → `View` |
| `values.rs` | `sdf::Value` conversions |
| `session.rs` | Headless load + render, used by the CLI |

Shared translation state (`Ctx`, `Batch`, `Emit`, …) lives at the crate root, so every module
can use it. Each module adds its part of `impl Ctx`.

## Data flow

```text
USD stage ──openusd──▶ composed prims
   │  rray-usd: walk, translate
   ▼
UsdImport
   ├─ chunks: local-space BLAS per prim/material  + placement transform
   ├─ prototypes: BLAS per unique prototype
   ├─ instances: (prototype, material map, transform)
   ├─ materials + shading networks (textures deferred)
   ├─ lights (LightDesc), dome, cameras, RenderSettings
   └─ hierarchy tree (for the GUI)
   │
   ▼  Scene::build
Scene (top-level BVH over all instances)  +  LightSet (light BVH)
   │
   ▼  render::render(job)
Tracer per job: path tracer / viewport integrator  →  linear RGBA
   │
   ▼  film
EXR (linear) · PNG/JPEG (display transform) · GUI texture (viewer transform)
```

## The render scene

Everything is an **instance of a BLAS** (bottom-level acceleration structure):

- A **BLAS** stores geometry once in local space: shared vertex positions, per-vertex normals and
  UVs, 16-byte primitive records (three indices plus a *part* index), spheres, curve control
  vertices in their native basis (`[x, y, z, radius]`), and its BVH. A curve segment is a record
  pointing at its vertex window.
- An **instance** places a BLAS with a transform and a **material map**: part → material slot,
  or *hidden* (which is how per-prim visibility works inside instances). Plain objects are
  identity instances.
- The **top-level BVH** is built over instance bounds. Rays entering an instance are
  transformed into its local space; the closest-hit distance carries across instances.

Visibility changes and edits only rebuild the top-level BVH; BLASes are built once, in the
loading worker.

## Ray traversal

`accel::FlatBvh` has its own builder: parallel **binned SAH** (16 bins, all three axes), with
subtrees built concurrently via `rayon::join` and bounds and binning computed in parallel chunks
for large nodes. It needs about 60 bytes of transient memory per primitive, and flattens into
32-byte nodes with small leaves and primitives reordered into leaf order.

- **Closest hit**: fixed stack, both children tested, near child first. Each stacked node keeps
  its entry distance and is skipped once a closer hit exists.
- **Any hit** (shadow rays): early exit at the first blocker.

The same code serves the top level and every BLAS; callers supply the leaf test as a closure.

## Threading

- The GUI thread only runs the UI. Loading, BVH builds, texture loading and rendering run on a
  rayon thread pool, and results come back over a channel.
- A USD `Stage` is not thread-safe, so a load runs on one worker. Only the translated
  result crosses threads, and BLAS builds then fan out in parallel.
- Renders take buckets from a shared counter in spiral order; interaction previews use rayon's
  work-stealing over scanlines.
- Every render has a generation number; stale renders stop early when a newer one starts.
- Lazily initialised shared data (albedo tables, procedural sky) is built on the main thread
  before any worker runs. Building it inside a rayon worker can deadlock the pool.

## Conventions

- The renderer is **Y-up, right-handed**, with linear RGB throughout.
- Transforms from USD are row-major 3×4 (`[f32; 12]`) at crate boundaries.
- Anything shown to a user as "stats" distinguishes *stored* from *effective* (instanced)
  counts.
