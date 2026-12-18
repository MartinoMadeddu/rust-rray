# Architecture

## Crates

```text
crates/rray-shade    shading programs: instructions, registers, executor (no dependencies)
crates/rray-mtlx     MaterialX: documents, .mtlx reader, libraries, graph → program compiler
crates/rray-render   renderer library
crates/rray-usd      USD translation (the only crate depending on openusd)
apps/rray            command-line renderer
apps/rray-gui        interactive GUI
```

Dependencies point one way: `rray-shade` ← `rray-mtlx`, `rray-render` ← `rray-usd` ← apps. The
renderer knows nothing about USD or MaterialX. It renders BLASes, instances, OpenPBR materials,
shading programs and a light set, which is what the USD translation produces.

`rray-shade` is kept separate so the executor has no renderer or MaterialX dependencies.
Textures are reached through a trait the renderer implements, and outputs are named, so a
different front end could produce or run programs. Another scene format (Alembic, MaterialX
documents) would be a sibling of `rray-usd`.

## `rray-render` modules

| Module | Contents |
|---|---|
| `geom/` | `Geom` / `Part` (authoring geometry), `curves`, `subdiv`, `Blas`, instances, the render `Scene`, OBJ/STL loaders, demo scene |
| `accel/` | Compact BVH (32-byte nodes, multi-primitive leaves) and allocation-free traversal |
| `camera.rs` | `View` (renderer camera) and the orbit `Camera` controller |
| `shading/` | `ShadingPoint` and `PathState` (`point.rs`), OpenPBR `Material`, the lobe stack (`openpbr.rs`), the general layered BSDF for MaterialX closure trees (`layered.rs`), lobes (`microfacet`, `fresnel`, `diffuse`, `fuzz`), albedo `tables`, `network` (a compiled `rray-shade` program bound to OpenPBR parameters, plus its textures), procedural `maps` |
| `texturing/` | Image decoding, textures (UDIM, mips), tiled EXR and `.tx` reads (`tiled.rs`, the TIFF reader in `tiff.rs`), the tile cache with its memory budget (`tilecache.rs`), anisotropic filtering, parallel loading |
| `lights/` | `LightSet`, light `shapes`, the light `bvh`, `environment` maps |
| `sampling/` | `PathSampler` with fixed dimensions; Random and Z-Sobol |
| `integrator/` | `Tracer`: shared state and two-level traversal (`mod.rs`), the path tracer (`path.rs`), viewport shading (`viewport.rs`) |
| `render/` | `RenderSettings`, `RenderJob` / `RenderOutput`, the bucket/scanline driver |
| `film/` | Bucket framebuffer (`ProgressImage`), display transform, EXR/PNG output |

## `rray-mtlx` modules

| Module | Contents |
|---|---|
| `document.rs` | Reading `.mtlx` files (`roxmltree`): node definitions, nodegraphs (flattened), materials, `fileprefix` |
| `graph.rs` | The graph representation shared by `.mtlx` documents and converted UsdShade graphs |
| `library.rs` | MaterialX's standard libraries: node definitions and the graphs implementing compound nodes |
| `compile.rs` | Graph → `rray_shade::Program`: native nodes, compound-node inlining, constant folding, sharing |

## `rray-usd` modules

| Module | Role |
|---|---|
| `stage.rs` | Entry point (`load`): translate → walk → assemble the import result |
| `to_scene.rs` | USD stage → scene layer (`rray-scene`); the only code reading the stage |
| `from_scene.rs` | Scene-layer walk: transforms, motion keys, visibility, bindings, the hierarchy tree |
| `xform.rs` | xformOps, matrices, placement, quaternions |
| `mesh.rs` | Meshes, subdivision, normals / UV primvars, GeomSubsets, deformation keys |
| `curves.rs` | BasisCurves |
| `gprims.rs` | Sphere, Cube, Cylinder, Cone, Capsule, Plane, Points |
| `instancing.rs` | Native instances, PointInstancer, prototypes |
| `scene_materials.rs` | Captured networks → OpenPBR parameters and shading networks |
| `scene_lights.rs` | UsdLux lights, DomeLight |
| `camera.rs` | Cameras, RenderSettings (`rray:*`), USD camera → `View` |
| `materials.rs` / `materialx.rs` | Material keys and sources; MaterialX documents and compilation |
| `export.rs` | `.usda` override-layer export |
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

## Curve primitives

Curves follow the layout Embree uses for production grooms:

| Data | Size | Notes |
|---|---|---|
| Control vertices `[x, y, z, radius]` | 16 B per vertex | Native basis (linear, Bézier, B-spline, Catmull-Rom). Pinned phantom points and periodic wrap-around vertices are written out once. |
| Ribbon normals | 12 B per vertex | Only for curves with authored `normals`. |
| Curve table (first vertex, segment count) | 8 B per curve | Gives each hit its position along the whole curve. |
| Texture coordinates, per curve | 8 B per curve | Only when `st` is authored as uniform / constant. |
| Texture coordinates, per vertex | 8 B per vertex | Only when `st` is authored as vertex / varying; aligned with the vertex buffer, phantom and periodic vertices included, interpolated with the curve basis. |
| Segment record | 16 B per segment | Points at the segment's first vertex (up to 3 pieces per segment with `RRAY_CURVE_OBB=0`). |
| BVH | ~16 B per piece | |

A curve primitive record is encoded as:

```text
v[0] = 0xFFF0_0000 | piece << 4 | pieces    (marks a curve piece)
v[1] = first vertex of the segment's window
v[2] = curve index
part = BLAS part (basis, oriented flag, material)
```

Every segment is a window of consecutive vertices: 2 for linear curves, 4 for cubic ones, advancing
by 1 vertex (by 3 for Bézier). While a ray tests a piece, the window is converted to a cubic Bézier
with one 4×4 basis-matrix product (positions and radius together), restricted to the piece's
sub-range, and intersected in a ray-aligned frame with recursive subdivision (after PBRT-v4). Hits
report the parameter over the whole segment, so shading doesn't depend on how it was split.

The recursion depth depends on how precisely the curve must be approximated. That's 5% of its width
(PBRT-v4's rule) or a quarter of the ray's footprint at the segment's distance, whichever is larger.
Distant, sub-pixel hair therefore needs far fewer levels than hair seen close up. The footprint is
the camera's pixel angle times distance.

### Loading curves fast

Time to first pixel for a groom is dominated by import and primitive generation, so both run in
parallel:

1. **Import** (`rray-usd/src/curves.rs`): reading attributes and a sequential layout pass (where
   each curve's vertices go, O(curves)) run on the USD stage's thread. Writing the vertices
   (transform, radius, phantom points, normals, UVs) then runs in parallel over groups of 2048
   curves, each writing its own slice of the output.
2. **Primitive generation** (`Blas::build`): Bézier conversion, piece count and box for every
   segment run in parallel over curves (triangles likewise). The results move straight into the
   BLAS without copying when it holds a single part, the usual case for a groom.
3. **BVH build**: the parallel binned-SAH builder (below).

**Oriented boxes** (after Woop et al. 2014, as Embree does for hair). Each segment is one
primitive, and after the BVH is built, `FlatBvh::fit_obbs` gives nodes with at most
`RRAY_OBB_MAX_PRIMS` (default 4, i.e. leaves) primitives below them an oriented box where it's
clearly tighter (surface area under 80% of the axis-aligned box). The box follows the strands' main
direction (segment directions, sign-aligned), its cross-section is turned to the points' principal
axis, and it bounds the Bézier control points padded by the radius. Boxes are stored aside
(`obbs`, indexed by `obb_of`; nodes keep their 32-byte layout and axis-aligned bounds), and
traversal tests a node's oriented box by mapping the ray into its unit-cube space. Fitting is one
pass: subtree primitives are contiguous in leaf order, so each topmost eligible subtree computes
its primitives' points once and fits itself and its descendants from slices of them, with
per-thread result vectors (`fold`). Deforming BLASes keep axis-aligned boxes.

`RRAY_CURVE_OBB` selects the scheme for comparisons: unset = whole segments with oriented boxes;
`whole` = whole segments, axis-aligned only; `0` = segments split into up to `MAX_PIECES = 3`
axis-aligned pieces (the previous scheme).

Measured on a 70 M-segment groom (1280×720, 64 spp):

| | Pieces | Whole, axis-aligned | Whole + oriented (≤ 4, default) |
|---|---|---|---|
| Largest BLAS primitives | 115 M | 43 M | 43 M |
| Scene BVH nodes | 116 M | 49 M | 49 M (21 M oriented) |
| BLAS builds (wall) | 20.2 s | 8.3 s | 11.1 s |
| Import | 40.5 s | 28.1 s | 30.7 s |
| Render | ~40 s | 40.0 s | **34.5 s** |
| Curve tests per ray | 9.9 | 16.2 | 9.4 |

Oriented boxes on subtrees of up to 16 or 64 primitives rendered no faster than on leaves alone, and
cost more boxes and fitting time.

**Curve primvars.** Grooms often carry many per-point attributes nothing renders. Curves and
points capture the standard primvars (`widths`, `normals`, texture coordinates, `displayColor` /
`displayOpacity`) plus those named with a prefix, `user:` by default (`primvars:user:mask`, kept
as `user:mask`); `SceneOptions::curve_primvars` / `-curve-primvars` change the prefix or capture
`all` (`-dump-scene` captures all). Skipped names are listed in the import notes, with a timing
breakdown of the translation. (Curve geometry passes only texture coordinates to shading so far.)

**Curve data flow.** Primvars convert straight from USD's array types to their final form (float
arrays are moved; large arrays convert in parallel), without a padded intermediate. Before the
walk, the data of curve prims drawn exactly once (outside PointInstancers and native prototypes)
is moved out of the scene layer (`take_curve_payloads`), and the walk hands it to the curve
builder without copying (`Sampled::into_at` moves values at a sample). The import notes split
attribute time into openusd decoding and rray's conversion.

**BLAS scheduling.** BLASes are built in two parallel phases, non-instanced chunks then
prototypes (keeping their build-time memory peaks apart), each largest first, so a huge BLAS
(typically a groom) starts immediately and gains threads as the smaller ones finish. The import
notes report when the largest started and finished, and when all the others were done. On a 70 M-
segment groom the largest BLAS starts at once and finishes ~2.6 s after the rest: the remaining cost
is build work itself, not scheduling.

## BVH construction

All BVHs (mesh and curve BLASes, the top-level instance BVH, the light intersection BVH) are
built by `accel::FlatBvh::build_boxes`. Every primitive first becomes a 32-byte **build record**
(its box plus its original index), and the input boxes are released. The build moves those
records, so it always streams through memory. Then one of two paths runs:

### Binned SAH (up to 2 million primitives)

1. Compute the bounds of the records and of their centroids once, at the root.
2. At each node, bin the centroids into 16 bins on **each** axis (in parallel chunks for nodes
   over 128 K records), and pick the split with the lowest surface-area-heuristic cost. The
   children's box bounds come from the bins; their centroid bounds are the parent's, cut at the
   split plane. So no node below the root scans its records for bounds.
3. Stop at ≤ 4 primitives, or at ≤ 8 when the best split isn't cheaper than a leaf. Nodes whose
   centroids all fall in one bin are split in the middle.
4. Partition the records with a two-pointer pass and recurse, halves in parallel via
   `rayon::join`. Subtrees of ≤ 4096 records are built sequentially straight into flat nodes.

### Hybrid Morton + SAH (more than 2 million primitives)

Binned SAH touches every record at every level: for a 115 M-piece groom that's about 33 passes
over 3.7 GB. Very large BLASes therefore use an HLBVH-style build that does most of the work once:

1. **Morton sort:** quantise each centroid to 10 bits per axis, interleave into a 30-bit Morton
   code, and sort `(code, index)` keys with a parallel LSD radix sort (4 passes). Then gather the
   records into that order. Nearby primitives are now adjacent.
2. **Clusters:** cut the sorted array into contiguous clusters of ≤ 4096 records along Morton bit
   boundaries, with binary searches only.
3. **Cluster subtrees:** build every cluster with the binned-SAH builder above, all in parallel.
   The bottom of the tree, where most traversal happens, keeps full SAH quality.
4. **Top of the tree:** binned SAH over the cluster boxes (tens of thousands of items), each leaf
   being one cluster's subtree.

The flattening step splices every subtree into the final 32-byte node array. Transient memory
is the 32-byte records, plus, on the hybrid path, 8-byte sort keys and a second record array
during the gather.

**Tried and reverted: cache-line-aligned sibling pairs.** Storing each node's two children as one
64-byte-aligned pair (root at index 1) measured 2.5 % slower on Apple Silicon (10.64 vs 10.91
Mrays/s): the extra index arithmetic per node cost more than the alignment saved, the hardware
prefetcher evidently already covering the straddling cases.

**Tried and reverted: a 4-wide BVH.** Collapsing the binary tree into 4-wide nodes (four child
boxes as structure-of-arrays, tested together) halved nodes visited per ray, but on the lion scene
it was **15 % slower** (8.17 vs 9.59 Mrays/s for identical rays). It did ~40 box tests per ray
instead of ~32, with 128-byte nodes and per-node sorting. A wide BVH only pays with hand-tuned
SIMD and compressed nodes, so the binary BVH stays.

## Ray traversal

- **Closest hit**: fixed stack, both children tested, near child first. Each stacked node keeps
  its entry distance and is skipped once a closer hit exists.
- **Any hit** (shadow rays): early exit at the first blocker.
- **Triangles**: two-sided Möller–Trumbore whose barycentric and distance tests compare against
  determinant-scaled bounds, so the one division happens only for an accepted hit. Results are
  bit-identical to dividing first.

**Build flags.** `.cargo/config.toml` compiles for the building machine's CPU
(`target-cpu=native`), enabling AVX2 / FMA on x86-64, where the default target is SSE2 only. For
portable x86 binaries use `target-cpu=x86-64-v3` or remove the file.

The same code serves the top level and every BLAS; callers supply the leaf test as a closure.

## Scene layer (`rray-scene`)

`rray-scene` is the planned source of truth between scene sources and the renderer, following
Hydra's design: **scene sources** (the USD importer, a DCC such as XMS) fill it, and the renderer
**syncs** its own structures (BVHs, compiled materials, light sets) from it, rebuilding only what
changed after an edit.

- **USD-shaped prims, keyed by path:** `Mesh`, `Curves`, `Points`, `Instancer`, native
  `Instance`, `Material` (a UsdShade / MaterialX network), UsdLux `Light`, `Camera`,
  `RenderSettings`. Edits are USD attribute changes, so they can be written back as an override
  layer that references the original stage.
- **Time samples** on what USD can animate (transforms, points, primvars, instancer positions /
  orientations / scales, visibility, light intensity, camera focal length and focus), with USD's
  rules: linear between samples, held outside them. `Sampled::within(open, close)` and
  `Scene::world_xform_samples` give what a shutter interval needs for motion blur.
- **Double-precision transforms** (`Mat4d`, USD's row-vector convention).
- **Change tracking:** per-prim dirty bits (transform, points, topology, primvars, material
  binding, visibility, material, parameters); added and removed prims; transform, visibility and
  binding changes propagate to descendants.
- **Dependency-free**, so a DCC can use it without the renderer.

Phases: (1) the crate and its tests; (2) `rray-usd` fills `rray-scene` and a sync step builds the
render structures, checked against the regression suite for identical images; (3) incremental
edits and override-layer export in rray-gui; (4) motion blur from the time samples.

**Phase 2a: the USD translator** (`rray_usd::translate_to_scene`, `to_scene.rs`) captures raw,
USD-shaped data, as Hydra's UsdImaging does: meshes with their topology, primvars, subdivision
tags and GeomSubsets; curves; points; implicit gprims (kept implicit); PointInstancers;
native-instance prototypes, once each; materials as UsdShade / MaterialX node networks, following
connections through NodeGraph outputs and interface inputs; UsdLux lights; cameras; RenderSettings;
stage metadata (up axis, units, time range). Each animated attribute is read only at the time
samples the shutter window needs (the samples inside it plus the bracketing ones, via
`openusd`'s `time_samples_in_interval` / `bracketing_time_samples`); static ones are read once.
Transforms are sampled at the union of their xformOps' sample times. `rray -dump-scene` prints
what was translated.

**Phase 2b-1: geometry through the scene layer** (`rray -scene-layer`). Each USD reader is split
into an input struct and a shared `emit_*` builder, and `from_scene.rs` walks the translated scene
instead of the stage, so both paths build geometry with the same code. Native instances stop at
the instance (the prototype is translated once), so a path *inside* an instance, as used by
PointInstancer prototypes under instanceable assets (Moana's coral `xgCabbage`), is mapped the way
USD maps instance proxies: the nearest instance ancestor's prefix is replaced by its prototype
path, repeatedly.

**Phase 2b-2: everything else from the scene layer.** Materials, lights, the dome, cameras and
RenderSettings are built from scene-layer prims (`scene_materials.rs`, `scene_lights.rs`, `camera.rs`), mirroring the stage readers
value for value, so the stage is only used for translation. Materials compile from the captured
UsdShade / MaterialX networks (one material per USD `Material` prim, as before): connections were
already resolved through NodeGraph outputs and interface inputs at translation, and each shader
node keeps its USD type (for nodes without `info:id`) and its texture `file` color space. Camera
apertures are kept in double precision in the scene layer, because USD's fallbacks (20.955,
15.2908) aren't exact in f32 and the field of view derives from them.

**Phase 2c: the scene layer is the only path.** Verified bit-identical on the lion, the teapot
and the Moana island (and checked in the GUI), the scene layer became the default import (2c-1),
then the direct path was removed (2c-2): the stage walk and its readers for meshes, curves,
gprims, PointInstancers, materials (UsdShade → MaterialX graphs), lights, the dome, cameras and
RenderSettings. The USD stage is now read only by the translator (`to_scene.rs`); everything the
renderer gets is built from the scene layer (`from_scene.rs`, `scene_materials.rs`, `scene_lights.rs`, `camera.rs` and the shared
`emit_*` builders). The functions removed were found by a call-graph reachability check: those
reachable only from the stage walk.

## Instant visibility (phase 3a)

Visibility in the GUI is a hybrid of masking and rebuilding:

- **Builds include only what's visible.** Plain objects that are hidden aren't passed to the
  build, and instances whose every part is hidden are left out of the top-level BVH, so hidden
  geometry costs no top-level memory or build time. (Prims authored invisible, or with `guide` /
  `proxy` purpose, are never built at all: the importer only lists them in the hierarchy.)
- **Hiding is instant.** `Scene::instances`, `tlas` and `material_maps` are shared (`Arc`), so
  `Scene::with_visibility(hidden_objects, usd_maps)` makes a new scene in milliseconds: same
  geometry, instances and top-level BVH, new material maps and a per-instance **hidden mask**
  (`instance_hidden`, in top-level leaf order). Closest-hit and shadow traversal skip a masked
  instance at the top-level leaf, before transforming the ray; hidden parts inside a visible
  instance are rejected per hit (`HIDDEN` material-map entries).
- **Showing again is instant** for anything hidden *since* the build (it's still in the scene,
  only masked). Showing something that was hidden *when the scene was built* starts a background
  rebuild: `with_visibility` reports it (the scene records which material maps were dropped,
  `dropped_maps`), and the GUI checks plain objects against `object_ids`.
- After any rebuild, the GUI applies the current visibility to the new scene, in case toggles
  happened meanwhile.

Why not keep hidden things in the top-level BVH so that every toggle is instant: an instance
costs about 200 bytes there (record, transforms, box, BVH nodes), so hiding most of the Moana
island's 40M instances would keep ~4 GB around for nothing.

## Live edits (phase 3b)

An interactive session (`SessionOptions::live`: XMS | Imago's IPR) keeps the scene layer after
loading, with what the top level is built from (the plain objects, the USD instances, motion and
link data) and the lights as built, and takes edits in memory (`Session::apply`, `LiveEdit`), as
Arnold's IPR does. The scene layer is updated first, then only what the edit touches:

| Edit | Rebuilt |
|---|---|
| Transform of a prim with geometry | its objects placed anew (by the change of the prim's world); the top-level BVH around the same BLASes |
| Transform of a light or camera | the light set; the camera |
| Visible (a prim, a group's subtree) | the top level without the hidden objects; the light set |
| A light's attributes (`inputs:intensity`, `color`, `radius`, shaping, …); the dome's intensity | the light set; the environment's scale |
| RenderSettings (`resolution`, `rray:*`) | the settings |
| A mesh's points, point keys (deformation blur), primvars | that mesh built again from the scene layer (`mesh_input`, `mesh_job`: subdivision, normals, subsets as at load), its chunks' BLASes replaced; the top level |
| A shader's inputs (values, not connections) | its material compiled again from the scene layer (an import context over an empty stage); textures already loaded reused; every slot using it replaced |

Anything else answers "load again" (`Ok(false)`): instances and prims under instancers, prims
that move during the shutter, curves' and points' data, `displayColor` (it picks a material), a
connection or a new input on a shader, a camera relationship or motion blur turned on or off. Edits are checked before any is applied, so none is half done.
The render data stays immutable while rendering: an edit builds new `Arc`s, swapped in for the
next render. Command-line renders don't keep the scene (it holds the geometry once more).
`crates/rray-usd/tests/live.rs` checks that edits give the image a load of the edited scene
gives.

## Override-layer export (phase 3d)

`rray_usd::export` writes a `.usda` layer that sublayers the source stage (relative path when
possible) and holds `over` opinions only, plus `def` prims for rray's camera and render settings.
The import records each material's source (`MaterialSource`: USD material, surface shader,
`info:id`, connected inputs), and the GUI keeps the materials as imported, so an export writes
just the changed parameters, mapped back by the inverse of the import's mapping per shader type.
Camera vectors are converted back to the stage's axes (Z-up: `(x, y, z)` → `(x, −z, y)`).
Visibility opinions inside instances are reported, not written (USD ignores them); edits that
can't be written are kept in the layer as comments. RenderSettings carry rray's settings as
`rray:*` attributes (`RRAY_SETTINGS`); `apply_render_settings` reads them back, in the GUI on a
fresh load and in `rray` unless the matching flag was given.

(Phase 3b, transform edits, was dropped; 3c, material edits recompiling one network, is parked.)

## Motion blur (phase 4)

- **Time:** a render with a shutter interval sets `RenderSettings::motion_blur`; the driver then
  draws each camera path's time in [0, 1) from a dedicated sampler dimension (`TIME_DIM`, far
  beyond the per-bounce blocks, so no other dimension moves) and carries it in the per-thread
  trace context (`Stats::time`), which every traversal of the path receives.
- **Shutter source:** `UsdOptions::shutter`, else the render camera's `shutter:open` / `close`
  (the camera named by `rray -camera` when it's a prim path, else the RenderSettings camera),
  read before translation so the scene layer captures the samples the shutter needs.
- **Camera (4a-1):** a camera that moves during the shutter is imported at shutter open with its
  pose at close attached (`UsdCamera::at_close`); the render job carries both views and each path
  sees `View::lerp(open, close, time)`.
- **Objects and instances (4a-2):** the walk computes each top-level prim's world transforms
  across the shutter (`MotionKeys`, from the scene layer's `world_xform_samples`, animated parents
  included); a moving prim is always placed by a transform, and native-instance / PointInstancer
  instances get the keys composed with their local transforms. Keys travel in side tables
  (`UsdChunk::motion`, `UsdImport::instance_motion`, `SceneMotion`), never in the instance arrays.
  In the scene, a moving instance holds an index into `Scene::motions` (`Instance::motion`, 4
  bytes: `node_index` became u32, so `Instance` keeps its size on 40M-instance scenes); its
  top-level box is the union of its boxes at every key (conservative for linear interpolation),
  and traversal uses `Scene::instance_xf(inst, time)`. Static instances keep using their stored
  transforms by reference, and static transforms are computed exactly as before, so static
  scenes are bit-identical.
- **Deformation (4b-1):** a mesh whose points change during the shutter gets keys: its points
  at shutter open (its base points then), at every sample inside, and at close. The mesh job is
  built once per key with only the points swapped (subdivision is linear in the points;
  normals, triangulation and vertex splitting depend only on topology, so every key gives the
  same vertices, checked), and each part gets `PartMotion` (positions and normals per key).
  `Part::append` and `Blas::build` merge keys on one time list (static parts repeat theirs);
  the BLAS keeps them as `BlasMotion`, triangle boxes cover every key, and `intersect` /
  `surface` interpolate vertices and normals at the ray's time (`pos_t` / `nrm_t`; static BLASes
  read their arrays as before). Spheres don't deform.
- **Deforming curves (4b-2):** a BasisCurves prim whose points change during the shutter gets
  the same keys (`Ctx::point_keys`); `emit_curves` fills its native-basis vertices once more per
  key (radii, normals and st as at the first) into `PartMotion::curve_verts`. `Part::append`
  merges them (`curve_keys_on`), the BLAS keeps them as `BlasMotion::curve_verts` (only when
  some part's curves move), each segment's box covers it at every key (a Bézier's points are
  linear in its vertices, so linear interpolation stays inside), and `curve_segment(pr, time)`
  interpolates the segment's window at the ray's time. Oriented boxes are not fitted for moving
  BLASes (as before).
- Next: `velocities`, animated PointInstancer arrays.

## Colour (`rray-color`)

Colour spaces (linear Rec.709, ACEScg, ACES2065-1) with conversion
matrices computed from primaries and white points (Bradford adaptation, matching the ACES / OCIO
matrices to 1e-5 in tests), transfer functions, `.cube` LUTs (Resolve and Adobe formats, 1D
shaper + 3D table, tetrahedral interpolation), and display views. ACES views are LUTs baked with
OCIO (`tools/bake_aces_luts.py`) and listed in `color/views.txt`; `ViewTransform` prepares a view
once per image (matrix from the working space, LUT loaded on first use).
`config` reads textures' colour spaces through an OpenColorIO config (the
`ocio` crate): `texture_pair` gives a texture's sRGB decode and matrix for an
8/16-bit and a float file; the texture system picks one once the file is
read and applies the matrix after filtering (`Texture::sample`).

**Working space.** Authored colour values are in the working space already: material constants,
colour primvars, light and dome colours are taken as they are. The MaterialX compiler
(`compile_in`) converts a colour-typed constant only when its input names a `colorspace`
(`color_value`; the subsurface radius never: `is_distance`); texture reads come converted from the
texture system (`TextureSlot::colour`; data is never converted); colour temperature is worked out
in linear Rec.709 and converted (`light_radiance_scene`); the HDRI
loader (`load_colour`) converts texels through the config; the procedural sky is built per working space
(`RenderSettings::working_space`). ACEScg is the default; with linear Rec.709 every conversion is
skipped (renders identical to before colour management). EXRs carry the working space's `chromaticities`; the GUI's layer export converts edited
colours back to the shader's linear Rec.709.

## Instancing at scale

Scenes with millions of instances (the Moana island) stress the importer's bookkeeping more than
its geometry:

- **Shared material keys.** An instance's binding (material key per prototype part) is a shared,
  reference-counted list. A prototype that names all its materials gives every instance the
  same list; one that inherits a material builds the list once per (prototype, inherited
  material) and reuses it. Previously every instance cloned every key string.
- **Material maps.** Resolving a key list to material indices is cached per list. Per-instance
  hierarchy nodes stay per instance, since the GUI uses them for visibility, selection and stats.
  The headless session (`rray`) also deduplicates identical material maps by content, so the
  scene holds a few hundred maps instead of one per instance.
- **Hashing.** Internal maps in `rray-usd` use FxHash (`rustc-hash`) instead of SipHash, which
  only matters for adversarial input.
- **Tried and reverted: partial re-braiding** (Benthin et al. 2017). Building the top level over
  `(instance, start node)` entries, with the largest 25 % of instances opened into up to 3
  entries, made the Moana island **5.7× slower** (764 s vs 133 s) and instances per ray *rose*
  (24.9 vs 22.7). The decisive cost was memory locality: the top-level build reorders the
  instance array into leaf order, so a leaf's instances are contiguous; entries reaching
  instances through an index jumped randomly into a ~6 GB array on every entry. A re-braiding
  that copies instance data into the entries could avoid that, but the measured instance counts
  gave no sign the opening itself would pay on this scene.
- **Timing.** `rray -info` logs a load breakdown (import, textures, objects and material maps,
  scene build, lights and environment, freeing import data) and the import's own teardown
  (import context, USD stage), so time outside rendering is accounted for.
- **Exit.** `rray` exits without freeing the scene after writing the image; freeing millions of
  objects one by one took minutes, and the OS reclaims the memory at once.
- **Releasing the stage.** Freeing the composed USD stage took 50 s on the Moana island, plus
  ~9 s for the import context and leftovers. `UsdOptions::release` controls it:
  - `StageRelease::Keep` (`rray`): never freed, since the process exits after rendering.
  - `StageRelease::Background` (GUI, the default): openusd's `Stage` is built on `Rc`, so it
    can't be freed on another thread. It's parked in a thread-local slot on the loading thread
    and freed when that thread exits; the GUI loads on a short-lived thread that ends after
    handing the result to the UI, so the app never waits for it. The import leftovers are freed
    on a background thread; the import context, which borrows the stage, is freed in place.

## Parallel mesh translation

The USD walk itself is sequential (it reads through `openusd`'s stage and builds the hierarchy
in order), but the expensive part of each mesh isn't done there. The walk reads a mesh's raw data
into a `MeshJob` (points, faces, normals, UVs, primvars, subsets, subdivision level, creases,
placement) and emits **placeholder** batches. Queued jobs are built **in parallel** with rayon
(subdivision, normals, triangulation, primvar splitting, part building) whenever ~256 MB of raw
data is waiting, and once more after the walk. Placeholders are then swapped for the finished
parts in traversal order, so the result is identical to a sequential build. The triangle budget
is checked during the walk from each mesh's known output size.

## Shading points and path state

Everything known about a shaded hit is collected once, in a **`ShadingPoint`**
(`rray-render/src/shading/point.rs`), built by the integrator at the closest hit. BSDF
preparation, shading programs, lights and (soon) AOVs all read it; programs get a read-only view.
Field names follow OSL conventions (`P`, `N`, `Ng`, `dPdu`, …). Traversal produces only a compact
intersection; the full shading point is built once per shaded hit.

| Field | Meaning |
|---|---|
| `P`, `Po` | hit position in world and object space |
| `N` | final shading normal (after normal maps and adaptation), facing the viewer |
| `Ns` | smooth interpolated normal, before normal maps |
| `Ng` | geometric normal, facing the viewer |
| `tangent`, `bitangent` | unit UV frame, orthonormal to `N` (mirrored UVs keep their handedness) |
| `dPdu`, `dPdv` | unnormalized UV derivatives |
| `uv` | primary texture coordinates |
| `bu`, `bv` | barycentrics in the primitive |
| `uv_density`, `uv_footprint` | UV units per world unit; texture footprint in UV units (selects the mip level) |
| `dPdx`, `dPdy`, `dNdx`, `dNdy` | derivatives with respect to the image (exact from ray differentials on camera and specular paths, else from the ray cone; `diff_exact` says which) |
| `dudx`, `dudy`, `dvdx`, `dvdy` | UV derivatives, the texture footprint's two axes |
| `Ro`, `Rd`, `Rl` | ray origin, unit direction, hit distance |
| `front` | the ray hit the outside of the surface |
| `instance` | stable instance id: a plain object's id, or `INSTANCED \| n` for the n-th USD instance (unaffected by BVH reordering) |
| `geometry`, `part`, `primitive` | BLAS index, part within it (prim / material chunk), primitive within it |
| `surf` | material slot, or the helper ground plane |
| `object_to_world`, `world_to_object` | the instance's transforms |

Field names follow OSL capitalisation (`P`, `N`, `dPdx`, …), so the struct carries
`#[allow(non_snake_case)]`.

Path-level data lives in **`PathState`**, carried from bounce to bounce:

| Field | Meaning |
|---|---|
| `ray_type` | camera, diffuse, glossy or transmission |
| `depth`, `diffuse_depth`, `glossy_depth`, `transmission_depth` | bounces so far, in total and by the class of lobe sampled |
| `non_specular` | the path has bounced off a non-specular surface (path regularization) |
| `cone_width`, `cone_spread` | the ray cone, used for texture footprints after non-specular bounces |
| `diff` | the ray differential while the path is exact (camera ray and specular chains) |

BSDF samples report the class of the lobe they came from (`LobeClass`), which drives the ray type
and depth counters.

Shading programs see a read-only view of the shading point (`rray_shade::Context`): the world
and object-space frames, `Ng`, `Ns`, barycentrics and ids. Each compiled program records the
costly data it reads (`Program::needs`: object-space vectors, barycentrics, ids), and the renderer
computes only those per hit.

**Named primvars** are stored per BLAS (constant per part, or one value per vertex) and looked up
at a hit from its `geometry`, `primitive` and barycentrics (`Blas::primvar`). Shading programs
reach them through the same interface as textures.

Planned next: AOVs, read from these two records.

## Threading

- The GUI thread only runs the UI. Loading, BVH builds, texture loading and rendering run on a
  rayon thread pool, and results come back over a channel.
- BVH builds are parallel inside each build (subtrees via `rayon::join`), and BLASes for different
  prototypes and chunks build concurrently at import.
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