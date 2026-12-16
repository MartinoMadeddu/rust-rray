# USD support

rray reads USD through the pure-Rust [`openusd`](https://crates.io/crates/openusd) crate, which
resolves composition: sublayers, references, payloads, variants, inherits and specializes. The
`rray-usd` crate then walks the composed stage and translates it into renderer data. This page
lists what is translated.

## Stage

| Feature | Support |
|---|---|
| `.usda`, `.usdc`, `.usdz` | Yes |
| `upAxis = "Z"` | Yes. The stage is rotated into the renderer's Y-up space. |
| `metersPerUnit` | Read and shown; scenes aren't rescaled. |
| Time samples | Yes. Evaluated at the requested frame (`-frame`, **Reload at frame**); with a shutter, sampled across it for motion blur. |
| `active = false`, `visibility = invisible`, `purpose = guide / proxy` | Yes. Skipped (shown dimmed in the GUI hierarchy). |
| Composition errors | Reported as import notes. |

## Transforms

The full `xformOpOrder` is supported: `translate`, `scale`, every `rotateX/Y/Z` and `rotateXYZ`
ordering, `orient` (quaternion), `transform` (matrix), `!invert!` ops and `!resetXformStack!`.

Non-instanced geometry keeps its authored local-space points and is placed by its world
transform, like an instance. Nothing is baked into world space.

## Geometry

| Prim | Support |
|---|---|
| **Mesh** | Yes. N-gons (fan-triangulated), `holeIndices`, `orientation = leftHanded`, normals of any interpolation (vertex, faceVarying, uniform, constant, indexed), UVs from `primvars:st` (or `st0`, `UVMap`, `uv`, `map1`), and every other numeric primvar (see [Primvars](#primvars)). Vertices are shared unless their attributes differ. |
| **Subdivision** (authored `subdivisionScheme` catmullClark / loop) | Yes. Catmull-Clark refinement with limit-surface projection, a level per mesh, `interpolateBoundary`, creases and corners. See [Subdivision surfaces](#subdivision-surfaces). |
| **GeomSubset** (`familyName` materialBind) | Yes. Per-face material assignments. |
| **Sphere** | Yes. Analytic (exact ellipsoids under non-uniform scale). |
| **Cube, Cylinder, Cone, Capsule, Plane** | Yes. Tessellated. |
| **Points** | Yes. One sphere per point, radius = width / 2. |
| **BasisCurves** | Yes. See [Curves](#curves). |
| Volume | Read, not rendered yet: its `field:` relationships' `OpenVDBAsset`s (`filePath`, a sequence's at the frame, `fieldName`, `fieldIndex`), each grid found in its file's header. `rray -info` lists them; a grid not found is a note. |
| NurbsCurves, HermiteCurves, NurbsPatch, TetMesh | No. Skipped (listed in import notes). |
| UsdSkel | No. Skinned meshes render in their authored pose (one import note). |

### Subdivision surfaces

Only meshes that **author** `subdivisionScheme = "catmullClark"` are subdivided. `loop` is refined
with Catmull-Clark too; `bilinear`, `none` and an **unauthored** scheme render as polygons. USD's
schema fallback is catmullClark, but exporters commonly leave the attribute unset on plain polygon
meshes, and production renderers only subdivide what is tagged. Unauthored meshes without normals
still get smooth normals; an explicit `none` gives faceted ones.

Tagged meshes are refined with uniform Catmull-Clark subdivision, and the final vertices are
projected onto the limit surface, so low levels already give the smooth shape.

### Subdivision level

Each tagged mesh gets its own level. There is no scene-wide level:

1. **Authored:** `primvars:rray:subdivLevel`, or `primvars:arnold:subdiv_iterations` (a common exporter convention),
   which production files often already carry.
2. **Adaptive**, when nothing is authored: the level that brings the mesh closest to about 20,000
   refined faces (each level multiplies faces by about 4), clamped to 1–3.

   | Base faces | Level | Refined faces |
   |---|---|---|
   | 12 (a backdrop) | 3 | 768 |
   | 1,000 | 2 | 16,000 |
   | 5,000 | 1 | 20,000 |
   | 200,000 | 1 | 800,000 |

3. **Capped** by **USD: max subdivision level** (GUI) / `-subd-max` (CLI), default 3. The cap
   guards memory; 0 disables subdivision entirely, e.g. for fast layout work.

**In raster space** instead: `primvars:rray:subdivPixels` on a prim (a float, 0 = off; inherited
by the prims below, as the level is) sets each tagged mesh's level so its faces are about that
many pixels across; `rray:subdivPixels` on the RenderSettings (0 = off) is a global override, over
every prim's own. Both are seen from the dicing
camera: `rray:dicingCamera` (a camera's path), else the view the application gives
(`SessionOptions::dicing_view`: Imago's Viewer, in its IPR), else the render camera, else the
stage's only camera. It takes the place of the
authored and adaptive levels, up to level 6 (past the cap above, which only switches it off at 0).
A mesh's size is its box: its nearest point to the camera, so one the camera is inside is fine.
Levels are chosen once, at load. An IPR keeps them while the camera moves (no mesh is built again
for a camera change); starting it again chooses them again. A point instancer's prototype is diced
in its own space, not where its copies are.

The import notes report how many meshes were subdivided, at which levels, and the faces produced.

### Displacement

A material's displacement terminal is read: MaterialX `displacement` (`ND_displacement_float`,
along the normal; `ND_displacement_vector3`, in the (dPdu, dPdv, N) frame from the UVs), times its
`scale`, or UsdPreviewSurface's `displacement` (along the normal). Its graph is compiled as a
surface input's is and run at each vertex of the mesh as built, after subdivision, with the
vertex's position, normal and UV (a vertex on a UV seam takes the first UV it is used with). The
displaced points are the mesh, normals computed from them: nothing is displaced at hit time, so
detail is as fine as the subdivision (raster-space dicing above gives it where it shows). Its
textures are loaded once, apart from the surface's. The mesh's own material gives it; a
GeomSubset's material does not displace. An IPR keeps the displacement of the load: a change to
the displacement graph shows after the IPR starts again.

MaterialX's noises (`noise2d`, `noise3d`, `fractal3d`, `cellnoise2d`, `cellnoise3d`) are read
everywhere, as its reference library has them. Unwired, the 3D ones take the object-space
position, so a unit sphere shows a few large bumps: multiply the position for finer ones.

| Attribute | Support |
|---|---|
| `interpolateBoundary` | Yes. `edgeAndCorner` (default), `edgeOnly`. `none` is treated as `edgeOnly`. |
| `creaseIndices`, `creaseLengths`, `creaseSharpnesses` | Yes. Semi-sharp creases: sharpness ≥ 1 is sharp and drops by 1 per level, fractions blend. Per-crease and per-edge sharpness both work. |
| `cornerIndices`, `cornerSharpnesses` | Yes |
| `faceVaryingLinearInterpolation` | UVs are always refined linearly. |
| Normals | Computed from the refined surface. Authored normals are ignored, as USD specifies. |

### Primvars

Every numeric `primvars:<name>` attribute on a mesh is imported (float, int, vector2, color3 /
vector3 / point / normal, vector4), with its `:indices` and any interpolation:

| Interpolation | Stored as |
|---|---|
| `constant` (and unauthored single values) | one value per mesh part |
| `vertex` / `varying` | one value per point |
| `faceVarying`, `uniform` | per vertex too: vertices are split only where values differ between faces, like UV seams |

On **subdivision surfaces**, non-constant primvars are refined with the mesh, linearly like UVs
(exact for face-varying and uniform data; vertex data is interpolated linearly rather than
smoothly).

Not imported as named primvars: `normals` and the UV sets (stored as the mesh's own normals and
UVs, but still available by name: `st` / `uv` / … and `normals` / `N`), and renderer-namespaced
attributes such as `primvars:rray:subdivLevel`.

Primvars can be read by shading programs (`geompropvalue` / `UsdPrimvarReader` with the
primvar's name; the node's `default` / `fallback` where a geometry doesn't have it) and shown in
the GUI's **Display › Primvar** view. Curves, spheres and point instancers don't carry named
primvars yet.

### Shadow opacity

`primvars:rray:opaque` (int / bool; also `rray:opaque`, and Arnold's `primvars:arnold:opaque` as a
fallback), authored on a prim or any ancestor, controls whether shadow rays pass through its
refractive and cut-out materials: `1` = opaque shadows, `0` = transmissive shadows. Without it,
the **Transmissive shadows** render setting decides. See
[Rendering › Transmissive shadows](rendering.md#transmissive-shadows).

### Curves

`BasisCurves` render as native curve primitives: no tessellation into triangles, and no conversion
at import. As in Embree, control vertices are stored once in their **native basis** as
`[x, y, z, radius]` (16 bytes each). Each segment is a 16-byte record pointing at its window of
vertices, converted to Bézier only while a ray tests it. Long, thin segments get up to 3 BVH pieces
for tighter bounds, all referencing the same vertices.

Memory is roughly **16 bytes per control vertex + 30–100 bytes per segment** (record plus BVH),
so a production groom costs a few GB rather than tens. See [Architecture › Curve primitives](architecture.md#curve-primitives)
for the layout.

| Attribute | Support |
|---|---|
| `type` linear / cubic | Yes |
| `basis` bezier, bspline, catmullRom | Yes. Converted exactly to Bézier segments. |
| `wrap` nonperiodic, periodic, pinned | Yes. Pinned curves get USD's phantom endpoints. |
| `widths` | Yes. constant, uniform, vertex (interpolated with the curve basis, as USD specifies), varying. Missing widths default to 0.01. |
| `normals` | Yes. When authored, curves render as **oriented ribbons** (e.g. grass blades). Otherwise they are **ray-facing ribbons** shaded with a rounded normal, reading as round fibres. |
| `primvars:st` (or `st0`, `uv`, `UVMap`, `map1`) | Yes. Any interpolation, indexed or not. **uniform** / **constant** are stored per curve (e.g. the scalp UV at each hair's root). **vertex** / **varying** are stored per vertex and interpolated along the curve with its basis. Without authored `st`, textures see (position along the curve 0 → 1, position across the fibre). |

Curves are currently shaded with OpenPBR. A dedicated hair BSDF (MaterialX `chiang_hair_bsdf`)
is on the [roadmap](limitations.md).

## Instancing

| Feature | Support |
|---|---|
| Native instancing (`instanceable = true`) | Yes. Each prototype is stored once; instances reference it. Instance proxies appear in the hierarchy. |
| **PointInstancer** | Yes. `protoIndices`, `positions`, `orientations`, `scales`. `invisibleIds` is ignored. |
| Nested instancing | Yes. Flattened into a single level of instances with composed transforms. |
| Per-instance material inheritance | Yes. Instances of one prototype can inherit different material bindings. |

The render scene is two-level: one BVH per prototype, plus a top-level BVH of instances (see
[Architecture](architecture.md#the-render-scene)). Very large environments stay cheap: a park
with 2.9 million instances and 56 billion effective triangles stores 60 million.

## Materials

| Feature | Support |
|---|---|
| `material:binding`, `material:binding:full`, `material:binding:preview` | Yes. Inherited down the hierarchy. |
| Collection-based bindings | No |
| `primvars:displayColor` | Yes. Used when nothing is bound. |
| MaterialX **OpenPBR Surface** (`ND_open_pbr_surface_surfaceshader`) | Yes. All parameters map 1:1. |
| MaterialX / Autodesk **Standard Surface** | Yes. Converted to OpenPBR. |
| **UsdPreviewSurface** | Yes. Converted (diffuse, metallic, roughness, IOR, clearcoat, opacity, emission). |
| **OmniPBR** | Yes. Basic parameters. |
| MaterialX **closure materials** (`surface` + pbrlib BSDF nodes, `ND_surface`) | Yes. Rendered with a general layered BSDF. See [Materials › Closure materials](materials.md#materialx-closure-materials-layered-bsdf). |
| Shader graphs (textures, math nodes) | Yes. See [Textures and shader networks](textures.md). |
| Materials referenced from `.mtlx` files | Yes. Read directly with `rray-mtlx` (USD can't compose `.mtlx` layers without its MaterialX plugin); references in `.usda` root layers. See [`.mtlx` documents](textures.md#mtlx-documents). |
| Other shader ids (e.g. renderer-specific) | Fall back to UsdPreviewSurface-style inputs, or the default material. |

See [Materials](materials.md) for how each is mapped.

## Lights

All UsdLux light types except mesh and portal lights. See [Lights](lights.md).

| Light | Support |
|---|---|
| DistantLight, SphereLight, RectLight, DiskLight, CylinderLight | Yes |
| DomeLight, DomeLight_1 | Yes. As the environment map. |
| `treatAsPoint` spheres | Yes. Point lights. |
| ShapingAPI (cone, softness, focus) | Yes |
| GeometryLight / MeshLight, PortalLight | No |
| RectLight textures | No. Constant color (listed in import notes). |

## Cameras

| Attribute | Support |
|---|---|
| Transform | Yes. Full basis, roll included. |
| `focalLength`, `horizontalAperture`, `verticalAperture` | Yes |
| `horizontalApertureOffset`, `verticalApertureOffset` | Yes |
| Aspect conform | USD's default **expandAperture**: when the image aspect differs from the film back, the aperture grows to fit. |
| `clippingRange` | Near applied (camera rays start on the near plane); far not yet. |
| `focusDistance`, `fStop` (depth of field) | Yes: a thin lens, focal length / `fStop` wide (focal length in millimetres, whatever the stage's units, as cameras and DCCs have it: through `metersPerUnit`, centimetres when unset), in focus at `focusDistance`. `fStop` 0 = a pinhole. |
| Motion blur (`shutter:open` / `shutter:close`) | Yes. Camera, transforms and deforming meshes. |

`rray` renders through the camera named by `-camera`, else the RenderSettings camera, else the
first camera on the stage.

## RenderSettings

| Attribute | Support |
|---|---|
| `resolution` | Yes. Default image size (`rray` and the GUI). |
| `camera` relationship | Yes. Default camera (`rray` and the GUI). |
| Stage metadata `renderSettingsPrimPath` | Yes. Picks which RenderSettings prim to use. |
| RenderProduct / RenderVar (AOVs) | Yes: the `products`' `orderedVars`, raw ones, by `sourceName` (else the var's name). Rray's [AOVs](rendering.md#aovs) only; one file. |

RenderSettings can also carry rray's own settings as `rray:*` attributes (`samplesPerPixel`,
`maxBounces`, `sampler`, `pixelFilter`, …), as written by the GUI's *Export layer…*; both the
GUI and `rray` apply them (see [Render settings from the stage](cli.md#render-settings-from-the-stage)).
Also `textureFootprint` (pixels, 1), `textureCache` (the tile cache's budget in MB, 2048),
`bucketSize` (32) and `threads` (0, every core: for the
application's pool), and two read at load, as they decide what is built: `subdivMax` (the
subdivision cap, 3; 0 never subdivides), `curves` (off: BasisCurves skipped) and
`curvePrimvars` (`used`: the standard ones, `user:…` and those the scene's shaders read by
name; `all`). On the stage they win over the options given (the `-subd-max`, `-no-curves`
and `-curve-primvars` flags too). `hairBounces` (10) limits bounces off hair, counted apart
from `maxBounces`.

## Time samples and motion blur

The stage is first translated into rray's scene layer, keeping the time samples a shutter needs
(see [Architecture](architecture.md#scene-layer-rray-scene)). With a shutter (the render
camera's `shutter:open` / `shutter:close`), animated transforms, cameras and mesh points give
motion blur; see [Rendering and output](rendering.md#motion-blur).

## Memory guard

**USD: max triangles** / `-max-triangles` stops importing geometry once the number of *stored*
primitives (triangles plus curve segments) exceeds the limit. Instanced geometry counts once per
prototype. It prevents a huge stage from exhausting RAM; the import notes say when it triggered.

Curves are imported by default. The import notes report how many curve segments a stage stored.
Curves cost more per ray than triangles, so curve-heavy environments (grass, foliage, grooms)
render noticeably slower than the same scene without them. **USD: import curves** (GUI) /
`-no-curves` (CLI) skips them, for comparison or for faster layout work.
