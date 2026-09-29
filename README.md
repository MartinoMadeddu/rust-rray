# Rray Render

A CPU path tracer for OpenUSD scenes, written in Rust and parallelized with rayon, with an egui
window for loading and viewing scenes and the `rray` command-line tool for rendering. It started on
the [`bvh`](https://crates.io/crates/bvh) crate; it now has its own parallel BVH builder and
traversal, and uses `bvh` only for its bounding-box and ray types.

## Build and run

This is a Cargo workspace:

```sh
cargo build --release                 # builds everything: target/release/rray and target/release/rray-gui
cargo run --release -p rray-gui       # interactive GUI
cargo run --release -p rray -- scene.usd -o out.exr
cargo install --path apps/rray        # put `rray` on your PATH (likewise apps/rray-gui)
```

Linux needs the usual windowing and file-dialog development packages.

## Documentation

The full user and developer guide is an [mdBook](https://rust-lang.github.io/mdBook/) in
[`docs/`](docs/src/SUMMARY.md):

```sh
cargo install mdbook          # one-time
mdbook serve docs --open      # browse locally, rebuilds as you edit
mdbook build docs             # static site in docs/book/
```

API documentation for the libraries: `cargo doc --no-deps --open`.

**MaterialX:** shader graphs are compiled by `crates/rray-mtlx` into `crates/rray-shade` programs.
For compound nodes, copy MaterialX's `libraries` folder into `crates/rray-mtlx/libraries` (or set
`RRAY_MTLX_LIBRARIES`).

## Command-line rendering: `rray`

```sh
cargo build --release
./target/release/rray my_scene.usd -o renders/my_render.1001.exr -info
```

Options use MoonRay's single-dash style (`--long` also works; `_` and `-` are interchangeable):

| option | meaning |
|---|---|
| `-in scene.usd` | input stage (also accepted positionally) |
| `-out`, `-o image.exr` | output. `.exr` = linear half-float RGBA; `.png` / `.tif` / `.jpg` = display-transformed. Default `<scene>.exr` |
| `-camera path` | camera prim path, or a suffix of it. Default: the RenderSettings camera, else the first camera |
| `-frame n` | USD time code. Default: the frame number in the output name (`name.1001.exr`), else the stage start |
| `-size W H` | resolution. Default: RenderSettings `resolution`, else 1280 720 |
| `-res d` | resolution divisor |
| `-spp n` / `-max-depth n` | samples per pixel (16) / path depth (4) |
| `-sampler zsobol\|random` | sample generator |
| `-bucket n` / `-threads n` | bucket size / thread count |
| `-max-triangles m` | import guard in millions (0 = unlimited) |
| `-no-curves` | skip BasisCurves (hair, fur, grass) at import |
| `-filter box\|mitchell` / `-filter-width w` | pixel reconstruction filter (default box 1 px; mitchell 4 px) |
| `-clamp v` / `-no-regularize` | indirect firefly clamp (default 20) / disable path regularization |
| `-compare ref.exr` / `-diff a.exr ref.exr` | print RMSE / relMSE against a reference |
| `-no-dome` | ignore the stage's DomeLight |
| `-info` | verbose progress and statistics |

- **Cameras** are exact USD cameras: full transform (including roll), focal length, apertures
  and aperture offsets. When the image aspect differs from the film back, the aperture is
  expanded to fit, which is USD's default conform policy.
- **Linear output:** renders are linear and scene-referred, and alpha is camera-ray coverage.
  Nothing display-related is part of a render. The GUI's **Viewer** section (sRGB curve,
  exposure, optional ACES look) is a display transform applied to the linear image. EXRs are always
  written linear. 8-bit files get the viewer transform: plain sRGB from `rray`, and whatever the
  viewer shows from the GUI.

## Rray-gui usage

## OpenUSD

Open or drop `.usd`, `.usda`, `.usdc` or `.usdz` files. The stage is opened with the pure-Rust
[`openusd`](https://crates.io/crates/openusd) crate, which handles composition (sublayers,
references, payloads, variants, inherits, instancing). The importer then flattens everything the
raytracer can draw.

Supported:

- **Geometry:** `Mesh` (n-gons, holes, left-handed winding, normals with any interpolation, indexed
  primvars; smooth normals are computed when a subdivision mesh has none), `Sphere` (kept as an
  analytic sphere), `Cube`, `Cylinder`, `Cone`, `Capsule`, `Plane`, and `Points` (drawn as spheres).
- **Transforms:** the full `xformOpOrder`, including `!invert!` and `!resetXformStack!`, plus the stage
  `upAxis` (Z-up stages are rotated to Y-up).
- **Instancing:** native instanceable prototypes and `PointInstancer`. Prototypes are extracted once
  and then transformed per instance.
- **Filtering:** `active`, `visibility`, and `purpose` (guide and proxy prims are skipped).
- **Materials:** `material:binding` (inherited, and per-face via `GeomSubset`); UsdPreviewSurface
  and OmniPBR-style inputs (diffuse, metallic, roughness, emissive); connections through material
  interface inputs; and `displayColor` when nothing is bound. Imported objects are grouped per
  material, so the side panel stays usable.
- **Lights (UsdLux):** Rect, Disk, Sphere, Cylinder, Distant and point (`treatAsPoint` or zero
  radius); see *Lights and light sampling* below.
- **DomeLight:** becomes the environment map (its texture, or its constant color if it has none).
  - **Orientation:** the latlong map follows the UsdLux/OpenEXR convention, identical to
    MoonRay's EnvLight (`uv2local` + `sLocalOrientation`): +Y at the top, image centre → +Z,
    u = 0.25 → +X.
  - **Transform:** the dome's full rotation is applied. A `DomeLight_1` with `poleAxis` "Z" (or
    "scene" on a Z-up stage) gets USD's `OrientToStageUpAxis` correction (rotate X +90°).
  - **Color:** `inputs:color` tints the texture.
  - **Linear data:** EXR/HDR maps are always treated as linear.
- **Cameras:** listed in the panel; click **View** to look through one.
- **Stage hierarchy:** instead of a flat object list, the side panel shows the composed prim tree,
  like usdview. It includes Xforms, meshes, lights, cameras, material networks, and instance
  proxies under each instance. Invisible, guide, inactive and shading prims are dimmed.
  - The checkbox hides or shows a prim and its whole subtree.
  - Clicking a prim selects it and shows its path, type, primitive count and materials; material
    edits apply everywhere that material is used.
  - **Frame** zooms to the selected prim, **Isolate** hides everything else, **Show all** resets
    visibility, and camera prims get **View through**.
  - Toggles and the selection survive **Reload at frame**.
- **Prims vs triangles:** the UI follows USD terminology. *Prims* are scene-graph nodes (Xform,
  Scope, Mesh…); *triangles* are the render geometry they produce. Tree rows show both, e.g.
  `Mesh · 901.1k tris` or `Scope · 12 prims · 1.1M tris`.
- **Instancing:** a two-level acceleration structure, like MoonRay's.
  - **Prototypes:** each unique prototype's geometry is stored and BVH-built once, in its local
    space, in parallel at import.
  - **Instances:** native instances, PointInstancer points and nested instances (flattened) are
    small records holding a transform, its inverse, a world bounding box and a material map.
    Rays that hit an instance box are traced in the prototype's space.
  - **Material maps:** an instance's inherited material binding picks its materials, and a
    hidden marker in the map keeps per-prim visibility working inside instances.
  - **Cheap visibility toggles:** they only rebuild the flat and top-level BVHs; prototypes are
    reused.
  - **Stats:** the stats bar shows triangles as rays see them, how many are actually stored, and
    the instance and prototype counts.
- **Max triangles** (Scene panel, default 200 M, 0 = unlimited) guards memory on huge stages. It
  counts triangles actually stored: flat geometry plus each prototype once.
- **Curves (`BasisCurves`):** hair, fur, grass, stored like MoonRay and Embree store them.
  - **Native storage:** control vertices stay in their original basis (linear, bezier, bspline,
    catmullRom) in one shared buffer of `[x, y, z, radius]`, 16 bytes each. Pinned phantom points
    and periodic wrap-around vertices are written out once, so every segment is a window of
    consecutive vertices. Nothing is converted or copied at import.
  - **Segments:** each segment is a 16-byte record pointing at its vertex window. Long, thin
    segments get up to 3 BVH pieces for tighter bounds, all referencing the same vertices.
  - **Intersection:** the window is converted to a cubic Bézier on the fly (one basis-matrix
    product), then intersected PBRT-v4 style (ray-aligned frame, recursive subdivision). The
    recursion stops at 5% of the curve's width or a quarter of the pixel footprint, whichever is
    coarser, so distant hair is cheap.
  - **Loading:** vertex expansion at import and primitive generation in the BLAS build both run
    in parallel. Only attribute reading and a quick O(curves) layout pass use the USD stage's
    thread.
  - **Primvars:** widths (vertex widths interpolate with the curve basis, as USD specifies),
    normals and `primvars:st`, in any interpolation. Per-curve UVs (e.g. the scalp UV at each
    hair's root) cost 8 bytes per curve; per-vertex UVs 8 bytes per vertex, interpolated with
    the curve basis.
  - **Styles:** curves without normals are ray-facing ribbons shaded with a rounded normal, so
    they read as round fibres. Curves with normals are oriented ribbons.
  - **Memory:** about 16 bytes per control vertex plus 30–100 bytes per segment (record and BVH).
  - **Placement:** curves live in BLASes like any geometry (instancing, visibility, local-space
    placement), and hits carry the fibre tangent.
- **Subdivision surfaces:** only meshes that **author** `subdivisionScheme` catmullClark (or loop,
  treated the same) are refined, with Catmull-Clark (`rray-render/src/geom/subdiv.rs`), and
  projected onto the limit surface. Unauthored means polygons: USD's schema fallback is
  catmullClark, but exporters commonly leave it unset on polygon meshes.
  - **Rules:** `interpolateBoundary` (edgeAndCorner / edgeOnly), semi-sharp creases and corners
    (`crease*`, `corner*`), linear face-varying UVs.
  - **Faces:** holes and GeomSubsets follow the original faces.
  - **Normals:** come from the limit surface; authored normals are ignored, as USD specifies.
  - **Level, per mesh:** `primvars:rray:subdivLevel` or Arnold's
    `primvars:arnold:subdiv_iterations` if authored. Otherwise adaptive: about 20k refined faces,
    levels 1–3, so a 12-face backdrop gets level 3 and a dense asset gets level 1.
  - **Cap:** **USD: max subdivision level** in the GUI, `-subd-max` in `rray`. Default 3; 0
    disables subdivision. It limits levels but never sets one for the whole scene.
- **Time samples:** evaluated at the stage start frame. Pick another frame and hit
  **Reload at frame**.

Not yet supported (listed under *Import notes* when encountered): texture sampling (texture
fallbacks are used instead), UsdSkel skinning, volumes, `invisibleIds`, collection-based
material bindings, and textures packed inside `.usdz` archives.

## HDRI / image-based lighting

Click **Load HDRI…** in the Lighting section, or drop a `.exr`, `.hdr`, or `.hdri` file on
the window. The map must be equirectangular (lat-long). The format is detected from the
file's contents, so a `.hdri` file works whether it's actually EXR or Radiance.

- **Sampled IBL** (the default for final renders) fires shadow rays toward the map, so you
  get occlusion and contact shadows. It picks directions two ways (by the map's brightness
  and by the usual cosine spread) and blends them (MIS). That keeps a small, bright sun in
  the map from turning into speckle noise.
- **Irradiance lookup** uses a precomputed 64×32 map. It's noise-free but has no occlusion,
  and it's what the interactive previews always use.
- Reflections and the background sample the map directly. "Show as background" only hides
  the map from camera rays, so reflections still show it.
- Loading an HDRI turns the procedural sun off, since most maps already contain one. You can
  turn it back on.
- Exposure and the ACES look are viewer settings; the indirect firefly clamp and path
  regularization are render settings.

## Where the parallelism is

| Stage              | How                                                                  |
|--------------------|----------------------------------------------------------------------|
| BVH build          | Our binned-SAH builder: subtrees in parallel (`rayon::join`), bounds and binning in parallel chunks for large nodes |
| BLAS builds        | Every prototype and prim/material chunk builds in parallel at import  |
| Rendering          | Spiral buckets pulled from a shared counter by every thread; previews use `par_chunks_mut` per scanline |
| Loading            | Each file (and deferred texture set) is loaded as a task on the pool  |

Each ray query is single-threaded, so the speedup comes from tracing many rays at once. Use the
**Threads** slider to compare 1 thread against all of them. The Mrays/s readout shows the
scaling.

## Layout

- **Left:** the scene, meaning Open/Demo/Clear, import options, the USD stage hierarchy and the
  OBJ/STL object list.
- **Middle:** the render view, with a status bar under it. The bar shows primitive counts and the
  BVH, memory (process total plus geometry, BVH, textures, environment map and image), last-frame
  timing and throughput, render progress and messages.
- **Right:** Viewport/Render, output size, render settings, lighting, camera and output.

## Materials: OpenPBR Surface

Every surface uses the [OpenPBR Surface](https://academysoftwarefoundation.github.io/OpenPBR/)
uber-material with the full 1.1 parameter set. The layer/mix structure (fuzz over coat over a
base mixing metal, glass and glossy-diffuse) is reduced to a fixed lobe stack using the spec's
albedo-scaling formulas, like Adobe's reference implementation:

- **Metal:** F82-tint Fresnel with Turquin multiple-scattering compensation.
- **Gloss / glass:** rough GGX dielectric (reflection plus refraction), anisotropy, the
  `specular_weight` IOR modulation and coat-aware IOR with the TIR fix.
- **Diffuse:** EON (energy-preserving Oren-Nayar).
- **Coat:** view-dependent absorption, albedo scaling, darkening and base roughening.
- **Fuzz:** a sheen lobe.
- **Thin film:** RGB interference.
- **Glass:** Beer-law absorption (`transmission_depth`) and dispersion (Abbe number; each path is
  locked to one RGB channel).
- **Geometry:** thin-walled mode and opacity cutout.
- **Energy compensation:** directional-albedo tables are integrated numerically at startup.

The material editor groups parameters like the spec and has presets (metals, glass, diamond, car
paint, velvet, soap bubble, …). USD import maps UsdPreviewSurface, OmniPBR, Autodesk Standard
Surface and MaterialX `open_pbr_surface` shaders onto OpenPBR.

Known approximations:

- Subsurface is rendered as diffuse; there is no volumetric random walk yet.
- `transmission_scatter` is ignored, so glass interiors only absorb.
- Fuzz uses the Charlie sheen lobe, not the Zeltner LTC fit.
- Thin film uses an RGB Airy model, not the spectral Belcour-Barla model.
- Without mesh tangents, the anisotropy direction is arbitrary.
- Shadow rays treat glass and cutouts as opaque.

## Textures and shader networks

Texturing follows MoonRay's split. A texturing library holds the images. Shader nodes ("Maps")
are bound to material attributes. The USD translation layer builds these networks from the
stage.

- **Texturing (`rray-render/src/texturing/`):**
  - Formats: PNG, JPEG, TIFF, TGA, EXR and HDR.
  - OpenEXR is read with the `exr` crate directly, not through `image`. Half-float files stay
    half in memory, only R/G/B/A (or Y) are kept, and every mip level in the file is loaded.
  - 8- and 16-bit images keep their native precision; float images stay float.
  - sRGB is decoded on fetch.
  - Sampling is bilinear, with MaterialX address modes (periodic, clamp, mirror, constant) and
    UDIM tiles (`<UDIM>`).
  - For a `.tx` file that can't be read, the same-named `.exr`/`.tif`/`.png`/… next to it is used.
  - Every texture is loaded once, in parallel, at import.
- **Shader networks (`rray-render/src/shading/network.rs`):** nodes named after MaterialX. They are
  `image`, `tiledimage`, `texcoord`, `constant`, `multiply`, `add`, `subtract`, `mix`, `extract`,
  `dot`/`convert` and `place2d`, plus UsdPreviewSurface's `UsdUVTexture`,
  `UsdPrimvarReader_float2` and `UsdTransform2d`. Network outputs are bound to OpenPBR
  parameters and evaluated at every hit before the BSDF is built.
- **USD translation:** connected inputs of MaterialX OpenPBR, Standard Surface and
  UsdPreviewSurface shaders are followed through NodeGraphs and interface inputs.
  - Color space comes from the `colorSpace` metadata or `sourceColorSpace`; otherwise color
    outputs are sRGB and float/vector outputs are raw data.
  - UVs come from `primvars:st` (or a common alias) with any interpolation and indices.
  - Unknown node types and missing textures are listed under *Import notes*.
- **UVs elsewhere:** OBJ files use their `vt` coordinates, and spheres get a lat-long mapping.
  **Texture…** on an OBJ or demo object binds an image to its base color.
- **Mip filtering:** each hit's texture footprint comes from a ray cone (pixel spread × distance,
  widened after diffuse bounces) and the triangle's UV density. Mip-mapped EXRs are sampled
  trilinearly; other images use their single level.
- **Deferred loading:** USD import builds the networks but doesn't load texture pixels, which
  keeps first load fast.
  - **Viewport:** a **Textures** toggle, off by default, loads and shows textures on demand.
    While textures aren't loaded, materials use their constant or fallback values.
  - **Render mode:** always textured. Entering it loads any missing textures (the badge shows
    LOADING TEXTURES…), and the full render starts once they're resident.
  - **Caching:** loaded textures are cached by file and color space, so stage reloads (for
    example Reload at frame) and mode switches never load a texture twice. Files that fail to
    load are listed once under Import notes.

Not yet supported: normal and bump maps, generating mips for images that don't contain them,
multiple UV sets, and texture-driven displacement.

## Viewport vs Render

The **Viewport** / **Render** buttons at the top of the left panel switch between two integrators.

- **Viewport** is fast and interactive. It traces one camera ray per pixel and lights the hit
  from each light's centre, with an optional shadow ray per light. The environment comes from
  the prefiltered irradiance map plus one blurred mirror lookup. There are no secondary bounces,
  MIS, area-light or environment sampling. Glass shows what's behind it without refraction. It
  uses the same OpenPBR material, collapsed to diffuse, specular and transmission terms, so
  colors match the final render. **AA samples** adds antialiasing once the view settles.
- **Render** runs the full path tracer with the render settings below. While the camera moves
  you see the fast preview; when it stops, the full render restarts. Click **Render** again to
  restart it by hand.

## Output size

Below the Viewport/Render switch you choose how big the image is.

- **Resolution** (the default, 1280×720) renders viewport and final images at exactly that size.
  Type a size, pick a preset (720p, 1080p, 1440p, 4K, DCI 2K, scope, square, portrait, 4:5) or
  swap width and height with ⇄.
  - The image is fitted into the view with neutral bars around it, and never enlarged past 1:1.
  - Resizing the window doesn't re-render.
  - Interaction previews drop to a lower resolution at the same aspect ratio.
  - Save PNG writes the exact size.
- **Free mode** follows the panel size (times **Resolution scale**), the original behaviour.

## Ray-tracing core (`rray-render/src/accel/`)

This is the layer MoonRay hands off to Embree.
- **Build:** our own parallel binned-SAH builder, used for every BVH (meshes, curves, the top
  level, lights).
  - **Splits:** 16 bins on all three axes.
  - **Parallel:** subtrees build concurrently, and large nodes compute bounds and bins in
    parallel chunks.
  - **Cache-friendly:** the build moves 32-byte records (box plus index) rather than indexing
    into the original arrays, so every level streams through memory. Small subtrees are built
    straight into flat nodes.
  - **Huge BLASes** (over 2 M primitives, e.g. grooms) use a hybrid HLBVH-style build: a
    parallel radix sort by Morton code, clusters of ≤ 4096 primitives each built with SAH in
    parallel, and SAH over the cluster boxes for the top of the tree.
  - **Memory:** about 36 B of transient memory per primitive (the `bvh` crate's builder needed
    about 190 B).
  - **Output:** compact 32-byte nodes, leaves of up to 4 primitives (a few more when a split
    wouldn't pay off), primitives reordered into leaf order.
- **Closest hit:** allocation-free, front to back. Each stacked node remembers its entry
  distance and is skipped once a closer hit exists.
- **Shadow rays:** a separate any-hit traversal that stops at the first blocker.
- **USD geometry stays in local space.** Non-instanced USD prims keep their authored points,
  normals and UVs (no world-space baking at import). Each prim/material chunk is its own BLAS,
  placed by the prim's world transform. Inside prototypes, sub-prims are still combined into
  prototype space (one BLAS per prototype).
- **Everything is an instance of a BLAS.** Plain objects (OBJ/STL, demo, non-instanced USD prims)
  get their own BLAS, built once when loaded, and are placed as identity instances. USD
  instances are transformed ones. Rebuilds (visibility, edits) only touch the top-level BVH, and
  identity instances skip the ray transform.
- **Indexed geometry:** each BLAS stores shared vertex positions, per-vertex normals and UVs (only
  if present), and a 16-byte record per triangle (three indices plus a part index). Spheres live
  in their own array.
  - Vertices are de-duplicated by position, normal and UV, so face-varying data only splits
    vertices along real seams.
  - USD meshes are built directly from `points` / `faceVertexIndices` / primvars.
  - Intersection reads only the three positions; normals and UVs are fetched for the final hit.

The stats bar shows the last render's rays (camera, bounce, shadow) and, per ray, the BVH nodes
visited, triangles tested and instances entered. The **Tri heatmap** and **Node heatmap** modes
show the same per camera ray.

## Sampling and bucket rendering

- **Samplers (`rray-render/src/sampling/`):** every random decision in a path draws from a fixed dimension.
  Those are camera jitter, then per bounce the lobe choice, BSDF direction, refraction choice,
  dispersion channel, cutout, Russian roulette, sun cone, environment samples and each light.
  Branching can't shift the sequence.
  - **Z-Sobol** (default) is Z sampling after Ahmed & Wonka 2020, following pbrt-v4's
    `ZSobolSampler`: Morton-ordered pixels with per-digit random permutations index an
    Owen-scrambled Sobol sequence. Error is lower and spreads as blue-noise-like grain.
  - **Random** is the independent baseline.
  - Switch between them in Render settings to compare.
- **Buckets:** final renders (Viewport and Render) are cut into buckets (16–128 px, default 32)
  rendered in a square spiral from the centre.
  - Finished buckets appear immediately and active buckets are outlined.
  - Unfinished areas show the last preview scaled up.
  - Interaction previews still render by scanline, because they're too fast to benefit.
- **Planned with progressive rendering:** Z++ temporal ordering across passes, and ZEnv as an
  experiment against the current environment importance sampling.

## Lights and light sampling (`rray-render/src/lights/`)

- **UsdLux semantics:**
  - radiance = `intensity` × 2^`exposure` × `color`;
  - `enableColorTemperature` / `colorTemperature` apply a blackbody color relative to D65
    (6500 K ≈ white);
  - `normalize` divides by the light's area;
  - ShapingAPI cone angle, softness and focus shape the emission.
  - Rect and disk lights emit along their −Z axis, one-sided.
- **Choosing a light: a light BVH** (after PBRT-v4's `BVHLightSampler`, Estevez & Kulla 2018).
  - **Bounds:** each light gets a bounding box, its power, and a cone of emission normals plus an
    emission falloff angle.
  - **Build:** PBRT's cost of power × emission solid angle × box area.
  - **Sampling:** walks the tree, choosing children by *importance* at the shading point. That's
    power ÷ distance², reduced by how far the emission cone and the surface normal are turned
    away.
  - **Exact probabilities:** each light's path through the tree is stored, so the pick
    probability can be recomputed for MIS.
  - **Light samples / hit** sets how many lights are picked per shading point.
- **Sampling each shape:**
  - **Rect:** spherical rectangle sampling (Ureña et al. 2013), falling back to area sampling
    when tiny or skewed.
  - **Sphere:** spherical cap sampling.
  - **Disk / cylinder:** area sampling converted to solid angle.
  - **Point:** delta light.
- **MIS:** lights are intersectable. BSDF rays that hit an area light add its emission weighted
  against light sampling (power heuristic), so glossy reflections of lights stay clean. Lights
  don't block rays.
- **Visibility:** lights are always visible in reflections. Camera visibility is off by default:
  enable it with **Area lights visible to camera**, or per light with Karma's
  `karma:light:renderlightgeo`.
- **Distant lights** (and the built-in sun) are sampled at every hit, as they're few and at
  infinity. The DomeLight keeps its own importance sampling.
- **Viewport:** local lights are treated as points at their centres (first 256), for speed.
- **Not yet:** RectLight textures, IES profiles, MeshLights, light linking.

## Integrator

The renderer is a unidirectional path tracer:

- Next-event estimation for the sun and USD lights.
- Importance-sampled environment lighting (the HDRI, or the procedural sky), combined with BSDF
  sampling by MIS.
- Russian roulette after 3 bounces.
- **Max bounces** limits path length. Previews use 1 bounce at 1 sample per pixel.

## Project structure

```
Cargo.toml                 workspace (shared dependency versions and build profiles)
crates/
  rray-render/             the renderer library
    geom/                  meshes (Geom, Part), curves, BLAS, instances, the two-level scene,
                           OBJ/STL loaders, demo scene
    accel/                 compact BVH and ray traversal
    camera.rs              renderer View, orbit camera controller
    shading/               OpenPBR material and lobes, albedo tables, shader networks
    texturing/             images, textures (UDIM, mips), parallel loading
    lights/                UsdLux light set, light BVH, shape sampling, environment maps
    sampling/              fixed-dimension samplers (random, Z-Sobol)
    integrator/            tracer state and traversal (mod.rs), path tracer (path.rs),
                           fast viewport shading (viewport.rs)
    render/                settings, jobs, the bucket/scanline render driver
    film/                  bucket framebuffer, display transform, EXR/PNG output
  rray-usd/                OpenUSD translation (the only crate depending on openusd)
    stage.rs               entry point, traversal, hierarchy tree
    mesh.rs, curves.rs, gprims.rs, instancing.rs, xform.rs
    materials.rs, materialx.rs, usdlux.rs, camera.rs, values.rs
    session.rs             headless load + render (used by the CLI)
apps/
  rray/                    command-line renderer
  rray-gui/                GUI: state (main.rs), behaviour (app.rs),
                           scene_panel.rs, settings_panel.rs, stats_bar.rs
```

Dependencies point one way: `rray-render` ← `rray-usd` ← apps. The renderer knows nothing about
USD. It works on BLASes, instances, OpenPBR materials, shading networks and a `LightSet`, which is
what the USD translation produces (MoonRay splits `lib/rendering` from `hdMoonray` the same way).
