# Rray Render

A production-oriented CPU path tracer for OpenUSD scenes, written in Rust and parallelized with
rayon. It comes as a renderer library, an egui GUI (`rray-gui`) for loading, inspecting and
look-developing scenes, and a command-line renderer (`rray`). It's pure Rust end to end: no C++
dependencies, including its USD, MaterialX, OpenEXR and TIFF support.

**Highlights**

- **OpenUSD:** meshes, subdivision surfaces, BasisCurves (grooms), gprims, native and point
  instancing, UsdLux lights, cameras, RenderSettings, time samples.
- **Materials:** the full OpenPBR Surface 1.1 model, plus a **general layered BSDF** for MaterialX
  closure materials (pbrlib `surface` graphs with layer / mix / dielectric / conductor / sheen …).
- **MaterialX:** a pure-Rust pipeline that compiles graphs into compact per-hit programs:
  `.mtlx` documents, UsdShade graphs, MaterialX library loading, about 70 standard nodes, **normal
  maps** (per lobe for closure materials).
- **Textures:** **tiled, mipmapped EXR and `.tx` files streamed on demand** through a
  memory-bounded tile cache, **ray differentials** for exact texture footprints, and
  **anisotropic filtering**. UDIM sets open only the tiles the render sees.
- **Path tracing:** Z-Sobol sampling, a light BVH, MIS-compensated HDRI sampling, path
  regularization, an indirect firefly clamp, shading-normal consistency, and complete MIS at every
  path vertex. Plus Box and Mitchell pixel filters.
- **Speed:** its own parallel binned-SAH BVH builder (hybrid Morton + SAH for multi-million-
  primitive grooms), a two-level acceleration structure, compact traversal.
- **Production plumbing:** a `ShadingPoint` / `PathState` record of everything known at a hit
  (P, N, Ng, Ns, dPdx, dudx, …, OSL naming), noise measurement against references
  (`-compare`), texture and load statistics.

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

Options use single-dash style (`--long` also works; `_` and `-` are interchangeable):

| option | meaning |
|---|---|
| `-in scene.usd` | input stage (also accepted positionally) |
| `-out`, `-o image.exr` | output. `.exr` = linear half-float RGBA; `.png` / `.tif` / `.jpg` = display-transformed. Default `<scene>.exr` |
| `-camera path` | camera prim path, or a suffix of it. Default: the RenderSettings camera, else the first camera |
| `-frame n` | USD time code. Default: the frame number in the output name (`name.1001.exr`), else the stage start |
| `-size W H` / `-res d` | resolution (default: RenderSettings `resolution`, else 1280 720) / resolution divisor |
| `-spp n` / `-max-depth n` | samples per pixel (16) / path depth (4) |
| `-sampler zsobol\|zsobol4d\|random` / `-legacy-rr` | sample generator / previous Russian roulette (for comparisons) |
| `-filter box\|mitchell` / `-filter-width w` | pixel reconstruction filter (default box 1 px; mitchell 4 px) |
| `-clamp v` / `-path-regularisation` | indirect firefly clamp (default 20, 0 = off) / turn path regularization on (soft caustics) |
| `-transmit-shadow 0\|1` | transmissive shadows (default 1) |
| `-texture-cache MB` | texture tile cache budget (default 2048); tiled EXR / `.tx` are read on demand |
| `-texture-aniso n` | maximum texture anisotropy (default 8; 1 = isotropic trilinear) |
| `-texture-footprint px` | texture footprint at camera hits (default 1 pixel; smaller is sharper but slower) |
| `-bucket n` / `-threads n` | bucket size (32) / thread count (all) |
| `-max-triangles m` | import guard in millions (0 = unlimited) |
| `-subd-max n` | cap on per-mesh subdivision levels (default 3, 0 = never subdivide) |
| `-no-curves` | skip BasisCurves (hair, fur, grass) at import |
| `-no-dome` / `-dome-rotate deg` / `-dome-pole auto\|y\|z` | ignore the DomeLight / extra rotation / pole axis |
| `-compare ref.exr` / `-diff a.exr ref.exr` | print RMSE / relMSE / relMSE × time against a reference |
| `-info` | verbose progress and statistics: load-time breakdown, ray counts, texture cache |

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
  - **Orientation:** the latlong map follows the UsdLux/OpenEXR convention: +Y at the top, image centre → +Z,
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
- **Instancing:** a two-level acceleration structure, roughly based on MoonRay's.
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
- **Max triangles** (Scene panel, default 0 = unlimited) guards memory on huge stages. It
  counts triangles actually stored: flat geometry plus each prototype once.
- **Curves (`BasisCurves`):** hair, fur, grass, stored similarly to Embree's.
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
  - **Cap:** **USD: max subdivision level** in the GUI (default 2), `-subd-max` in `rray` (default 3); 0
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
- **Display menu** (top-centre of the image): **Beauty**, or quick views of **P**, **N**, **UV** and any
  named **Primvar** (typed in; black where it doesn't exist),
  shown raw (no viewer transform).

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

### MaterialX closure materials: a general layered BSDF

Materials built from MaterialX's physically based closure nodes (a `surface` node fed by pbrlib
BSDFs, from `.mtlx` documents or UsdShade `ND_surface` shaders) are rendered as authored, not
mapped onto OpenPBR. The closure tree (`layer`, `mix`, `add`, `multiply` over
`oren_nayar_diffuse_bsdf`, `burley_diffuse_bsdf`, `dielectric_bsdf` with R / T / RT scattering,
`conductor_bsdf` with exact complex-IOR Fresnel, `generalized_schlick_bsdf`, `sheen_bsdf`,
`translucent_bsdf`, `subsurface_bsdf`, `uniform_edf`) is flattened at each hit into up to 12
weighted lobes:
- **Layering:** a `layer` attenuates its base by the top's directional albedo.
- **Pruning:** zero-weight lobes are dropped before any evaluation.
- **Sampling:** lobes are picked by estimated reflectance and MIS-combined.
- **Per-lobe normals:** each lobe can have its own shading frame (its own normal map).

### Normal maps

Tangent-space normal maps (`normalmap`, with `scale`) are decoded in UV-aligned tangent frames
computed per triangle from ∂P/∂u and ∂P/∂v (mirrored UVs keep their handedness). They replace
the shading normal of OpenPBR-path materials (UsdPreviewSurface / standard_surface `normal`,
open_pbr `geometry_normal`), or a single lobe's normal in closure materials.

Known approximations:

- Subsurface is rendered as diffuse; there is no volumetric random walk yet.
- `transmission_scatter` is ignored, so glass interiors only absorb.
- Fuzz uses the Charlie sheen lobe, not the Zeltner LTC fit.
- Thin film uses an RGB Airy model, not the spectral Belcour-Barla model.
- Anisotropy direction doesn't follow UV tangents yet; generalized-Schlick transmission isn't
  supported.
- Transmissive shadows pass through glass and cutouts without bending (no refractive caustics;
  `-transmit-shadow 0` restores the previous behaviour).

## Textures and shader networks

### MaterialX pipeline

Shader graphs compile once, at load, into compact register programs that run at every hit:

- **`rray-mtlx`:** reads `.mtlx` documents (lenient about MaterialX-style XML such as
  `<UDIM>` in attributes) and UsdShade graphs into one graph model. It loads MaterialX's
  standard libraries so **compound nodes are inlined** (copy MaterialX's `libraries` folder into
  `crates/rray-mtlx/libraries`, or set `RRAY_MTLX_LIBRARIES`), folds constants, shares common
  subgraphs, drops unused nodes, and compiles closure surfaces into closure trees.
- **`rray-shade`:** the program format and executor. It has no dependencies and knows neither
  MaterialX nor the renderer; textures are reached through a trait the renderer implements.
- **Nodes:**
  - images and placement (`image`, `tiledimage`, `UsdUVTexture`, `place2d`, `UsdTransform2d`);
  - math, ranges and vectors (`remap`, `range`, `contrast`, `clamp`, `smoothstep`, `power`,
    trigonometry, `dotproduct`, `crossproduct`, `normalize`, `combine2–4`, `luminance`, …);
  - conditionals;
  - geometry data (`position`, `normal`, `tangent`, `bitangent` in world or object space,
    `viewdirection`);
  - built-in renderer data via `geompropvalue` (`rray:Ng`, `rray:Ns`, `rray:barycentric`, instance /
    geometry / part / primitive ids);
  - `normalmap`, `artistic_ior`.
  Unsupported nodes are listed in the import notes.
- **Only what's needed:** each program records which costly hit data it reads (object-space
  vectors, ids, …), and the renderer computes only that.
- **`.mtlx` references** in USD (`references = @look.mtlx@</…>`) are read directly (from `.usda`
  root layers), since USD composition can't open `.mtlx` layers.

### Texture system

- **Formats:** PNG, JPEG, TIFF, TGA, EXR, HDR. 8/16-bit stays 8/16-bit, half stays half, sRGB is
  decoded on fetch.
- **On-demand tiles:** tiled, mipmapped **EXR** and **`.tx`** (tiled
  TIFF, as written by `maketx`, with our own pure-Rust reader: deflate / LZW / PackBits,
  predictors, BigTIFF) are read **tile by tile, only at the mip levels lookups need**.
  - **Memory:** tiles live in a shared cache bounded by **Texture cache (MB)** /
    `-texture-cache`, with least-recently-used eviction (clock).
  - **Concurrency:** 64 locked shards, a tile missed by several threads is read once, and each
    thread keeps its last few tiles.
  - **Untiled images** are decoded whole.
  - **UDIM:** tiles open lazily, on first lookup.
- **Ray differentials:** camera rays carry exact differentials, transferred to each hit and
  propagated through mirror reflection and refraction. They give anisotropic UV footprints and
  `dPdx`, `dNdx`, `dudx` … After rough bounces, ray cones take over, so indirect rays read coarse
  mip levels and touch few tiles. **Texture footprint** (default 1 pixel) trades sharpness for
  speed.
- **Filtering:** bilinear, trilinear across mips, and **anisotropic**: up to **Max anisotropy**
  (default 8) trilinear probes along a stretched footprint's long axis, with the mip level set by
  the short axis.
- **Statistics:** `rray -info` prints tiles read, hit rate, memory in use / peak and evictions;
  the GUI's memory line includes the cache.
- **Deferred loading:** USD import opens no pixels; textures load when the viewport's
  **Textures** toggle is on or a final render starts, and are cached by file and colour space.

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

Based on Intel's Embree.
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
  - **Z-Sobol 4D** keeps the Z ordering but draws each bounce's lobe choice, direction and
    refraction choice (and each light sample's pick and position) as one jointly stratified 4D
    Sobol point.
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

A unidirectional path tracer:

- **Lights:** next-event estimation through the light BVH (power heuristic MIS), distant lights
  and the sun at every hit.
- **Environment:** importance-sampled with an **MIS-compensated** distribution (Karlík et al. 2019:
  sample the part brighter than the map's average; BSDF sampling covers the rest). Measured 6–28×
  lower variance on diffuse surfaces under HDRIs.
- **Complete MIS at the last vertex:** the final BSDF ray is still traced for emission /
  environment / lights, so light sampling's MIS partner always contributes.
- **Path regularization** (PBRT-v4 §13.4.1): near-specular lobes are roughened after a
  non-specular bounce, for soft caustics; off by default, `-path-regularisation` to enable).
- **Indirect firefly clamp:** light arriving after at least one bounce is clamped (**Indirect
  clamp** / `-clamp`); direct lighting and highlights never are.
- **Shading normals:** light and BSDF samples must be on the same side of the shading and
  geometric normals, and the shading normal is adapted at grazing views (Keller et al. 2017).
- **Russian roulette** as in PBRT-v4 (throughput-driven from the second bounce, corrected for
  refraction; `-legacy-rr` for the old rule); **Max bounces** limits path length.
- **`ShadingPoint` / `PathState`:** one record of everything known at a hit (P, Po, N, Ns, Ng,
  UV frame, dPdu, dPdx, dNdx, dudx …, ray, ids, transforms), and the path's ray type, depths per
  lobe class and ray differential. These feed shading programs and, next, AOVs.

**Pixel filters:** Box (1 px, default) and Mitchell (4 px), applied by filter importance sampling,
so buckets and the sampler are unaffected (`-filter`, `-filter-width`).

**Measuring noise:** `rray -compare ref.exr` prints RMSE, relMSE and relMSE × time against a
high-sample reference, and `-diff a.exr b.exr` compares two images.

## Project structure

```
Cargo.toml                 workspace (shared dependency versions and build profiles)
crates/
  rray-shade/              shading programs: instructions, closure trees, executor (no dependencies)
  rray-mtlx/               MaterialX: .mtlx reader, graphs, libraries, graph → program compiler
  rray-render/             the renderer library
    geom/                  meshes, curves, subdivision, BLAS, instances, the two-level scene
    accel/                 compact BVH, parallel SAH / hybrid Morton builder, traversal
    camera.rs              renderer View (ray differentials), orbit camera controller
    shading/               ShadingPoint / PathState (point.rs), OpenPBR lobe stack (openpbr.rs),
                           layered closure BSDF (layered.rs), lobes, albedo tables, networks
    texturing/             images, UDIM, tiled EXR / .tx reads (tiled.rs, tiff.rs),
                           tile cache (tilecache.rs), anisotropic filtering
    lights/                UsdLux light set, light BVH, shape sampling, environment maps
    sampling/              fixed-dimension samplers (random, Z-Sobol)
    integrator/            hits and differentials (mod.rs), path tracer (path.rs),
                           fast viewport shading (viewport.rs)
    render/                settings, jobs, the bucket/scanline render driver
    film/                  pixel filters, framebuffer, display transform, EXR/PNG output, comparison
  rray-usd/                OpenUSD translation (the only crate depending on openusd)
    stage.rs               entry point, traversal, hierarchy tree, load profiling
    mesh.rs, curves.rs, gprims.rs, instancing.rs, xform.rs
    materials.rs, materialx.rs, usdlux.rs, camera.rs, values.rs
    session.rs             headless load + render (used by the CLI)
apps/
  rray/                    command-line renderer
  rray-gui/                GUI: state (main.rs), behaviour (app.rs),
                           scene_panel.rs, settings_panel.rs, stats_bar.rs
docs/                      mdBook user and developer guide
```

Dependencies point one way: `rray-shade` ← `rray-mtlx`, `rray-render` ← `rray-usd` ← apps. The
renderer knows nothing about USD or MaterialX. It works on BLASes, instances, OpenPBR materials,
compiled shading programs and a `LightSet`, which is what the USD translation produces.