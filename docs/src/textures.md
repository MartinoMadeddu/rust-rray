# Textures and shader networks

## Image textures

| Feature | Support |
|---|---|
| Formats | PNG, JPEG, TIFF, TGA, EXR, HDR. |
| Precision | 8- and 16-bit images stay 8/16-bit in memory; float images stay float. |
| TIFF / `.tx` | Tiled TIFFs (OpenImageIO `.tx`) are read **on demand** through the [texture cache](#texture-cache). Other TIFFs are decoded whole by the `image` crate. |
| OpenEXR | Read directly with the `exr` crate: half-float data stays half, and only R/G/B/A (or Y) is kept. **Tiled** EXRs are read **on demand**, tile by tile, through the [texture cache](#texture-cache); scanline EXRs are decoded whole, with every mip level stored in the file. DWAA/DWAB compression isn't supported. |
| `.tx` fallback | If a `.tx` can't be read (unsupported encoding), a same-named `.exr` / `.tif` / `.png` / … next to it is used. |
| UDIM | `<UDIM>`, `<udim>` and `%(UDIM)d` patterns; tiles 1001–1100. |
| Address modes | periodic, clamp, mirror, constant (MaterialX `uaddressmode` / UsdUVTexture `wrapS`, `wrapT`). |
| Filtering | Bilinear; trilinear across mip levels when the file has them; **anisotropic** (several probes along stretched footprints, see [Mip selection](#mip-selection)). |

### Color spaces

Read through an **OpenColorIO config** (the `ocio` crate, as XMS | Imago):
the one set by the caller (Imago gives its own), else `$OCIO`, else Imago's,
built in (`crates/rray-color/imago.ocio`: ACEScg rendering, sRGB textures).

- **Named** (`colorSpace` on the file input, UsdUVTexture `sourceColorSpace`,
  MaterialX `colorspace`, a DomeLight's `inputs:texture:file`): that space of
  the config, by name, alias or role, converted to the working space. Data
  spaces (Raw) are not converted. A name the config lacks is read by its name
  as before, with a warning.
- **Auto** (none, or `auto`), as Arnold's: 8/16-bit files the config's sRGB
  texture space, float files (EXR, HDR) the **rendering space**, so not
  converted (an HDRI is ACEScg with Imago's config, as Arnold reads it).
- **Data**: float and vector outputs are raw, never converted.

The config's transform is applied as two steps a lookup already has: the sRGB
decode of 8/16-bit texels, then a 3×3 matrix after filtering (worked out by
probing the transform). A space that is neither (a log or LUT space) is
approximated by its matrix, with a warning.

### Mip selection

Each hit knows its texture **footprint**, the area of texture one pixel covers, and it selects
the mip level:

- **Camera rays and specular chains** (mirrors, clear glass, polished metal) carry **ray
  differentials**: the exact projection of the pixel onto the surface, giving the UV
  derivatives `dudx`, `dudy`, `dvdx`, `dvdy`. A floor at a grazing angle gets a long, thin
  footprint instead of a blurry circle, and a textured wall seen in a mirror is filtered for its
  distance through the mirror. See [Rendering › Ray differentials](rendering.md#ray-differentials).
- **After a diffuse or rough bounce**, the path switches to a **ray cone**, which widens with
  distance and with each rough bounce, giving an isotropic footprint. Indirect rays therefore ask
  for coarse mip levels, which is what makes on-demand texture tiles efficient.

**Anisotropic filtering:** when the footprint is stretched (a floor at a grazing angle), the
lookup takes several trilinear **probes** along its long axis and averages them, with the mip
level chosen by the short axis, as OpenImageIO does. The number of probes is the
footprint's anisotropy, capped by **Max anisotropy** / `-texture-aniso` (default 8). 1 gives a
single isotropic trilinear lookup sized by the footprint's area-equivalent width (the geometric
mean of the two axes). Round footprints, and everything after a rough bounce (ray cones), always
take one lookup. In a test on high-frequency stripes seen at 8:1, anisotropic probes were about
19× closer to the exact footprint average than isotropic trilinear, which has to either blur
along one axis or alias along the other. Images without stored mips use their full resolution.

## Texture cache

Tiled, mipmapped **OpenEXRs** and **`.tx` files** (OpenImageIO's tiled TIFFs, as written by
`maketx`) work like OpenImageIO's ImageCache: nothing but the header
is read up front, and during rendering **only the tiles and mip levels lookups actually touch**
are read and decompressed.

`.tx` / tiled TIFF support covers what `maketx` writes: classic TIFF and BigTIFF in either byte
order, mip levels as reduced-resolution directories, contiguous or separate planes, 8/16-bit
unsigned, half and float samples, no / LZW / deflate (ZIP) / PackBits compression, and the
horizontal and floating-point predictors. 8-bit tiles stay 8-bit in the cache and are
sRGB-decoded when fetched, for colour textures. Files outside that set (stripped TIFFs, JPEG
compression, …) are decoded whole instead. TIFFs are recognised by their signature, so `.tx`,
`.tif` and `.tiff` all work.

- **Memory budget:** tiles live in a shared cache limited to **Texture cache (MB)** /
  `-texture-cache` (default 2048). Beyond it, least-recently-used tiles are evicted (the "clock"
  second-chance approximation, cheap with many threads). Tiles in use are never freed under a
  running lookup.
- **Mip levels do the heavy lifting:** the [texture footprint](#mip-selection) picks the level,
  so distant surfaces and indirect rays (wide ray cones after rough bounces) read small, coarse
  levels. A UDIM set only ever opens the tiles the render sees.
- **Concurrency:** the cache is split into 64 independently locked shards. A tile that several
  threads miss at once is read once while the others wait. Each thread also remembers its last
  few tiles, so neighbouring texels of a lookup rarely touch a lock.
- **Statistics:** `rray -info` prints tiles read, decoded MB, hit rate, memory in use, peak and
  evictions after each render; the GUI's memory line counts the cache's current use under
  *textures*. The counters restart with each final render; cached tiles are kept between renders.
- **Untiled images** (PNG, JPEG, stripped TIFF, scanline EXR) are decoded whole and stay
  resident, as before. Convert them with OpenImageIO's `maketx` to get on-demand loading.
- **Sizing the budget:** it should hold the tiles in view. If the hit rate drops sharply and
  evictions climb, raise it. Thrashing costs time, not correctness.

## Deferred loading

USD import builds every shader network but loads **no texture pixels**, so scenes open quickly.

- **Viewport** mode shows constant material values until you tick **Textures**. Textures then
  load in the background and appear when ready.
- **Render** mode always uses textures. Entering it loads anything missing (the badge shows
  *LOADING TEXTURES…*), and the full render starts once they're resident.
- Loaded textures are cached by file and colour space for the session, so reloads and mode
  switches never read a texture twice. Files that fail to load are reported once in the import
  notes.
- `rray` loads all textures before rendering.

## Shader networks

Shader graphs (MaterialX nodes in UsdShade, UsdPreviewSurface nodes, or `.mtlx` documents) are
**compiled once at load** into a small program that the renderer runs at every hit. Its outputs
override OpenPBR parameters before the BSDF is built.

1. **Graph:** `rray-usd` converts the UsdShade graph (every `Shader` prim becomes a node;
   connections are followed through NodeGraph outputs and interface inputs), or `rray-mtlx`
   reads a `.mtlx` document, into the same graph representation.
2. **Compile** (`rray-mtlx`):
   - Nodes implemented natively become instructions.
   - **Compound nodes**, which MaterialX's libraries define as graphs of other nodes, are
     inlined, with their interface inputs bound. This is how MaterialX's own code generators
     work.
   - Constant sub-graphs fold into constants, and every node output is computed once and
     shared. Nodes that no bound parameter needs are dropped.
3. **Run** (`rray-shade`): a flat list of register instructions per hit, with textures sampled
   through the renderer.

Natively implemented nodes so far:

| Node | Source ids |
|---|---|
| constant | `constant` |
| texture coordinates | `texcoord`, `geompropvalue` / `UsdPrimvarReader` (vector2) |
| image | `image`, `tiledimage` (with `uvtiling`, `uvoffset`), `UsdUVTexture` (with `scale`, `bias`, `fallback`, wrap modes) |
| arithmetic | `add`, `subtract`, `multiply`, `divide`, `min`, `max` |
| mix | `mix` |
| channels | `extract`, output channels (`outr`, `outg`, …) |
| passthrough | `dot`, `convert` |
| placement | `place2d`, `UsdTransform2d` |
| math | `absval`, `floor`, `ceil`, `round`, `sign`, `sqrt`, `exp`, `ln`, `sin`, `cos`, `tan`, `asin`, `acos`, `atan2`, `power`, `safepower`, `modulo`, `invert` |
| ranges | `clamp`, `smoothstep`, `remap`, `range`, `contrast` |
| vectors | `dotproduct`, `crossproduct`, `normalize`, `magnitude`, `distance`, `combine2`, `combine3`, `combine4`, `luminance` |
| conditionals | `ifgreater`, `ifgreatereq`, `ifequal` |
| geometry | `position`, `normal`, `tangent`, `bitangent` (`space`: `object` by default as in MaterialX, `model` = object, or `world`), `viewdirection` (world) |
| primvars | `geompropvalue` / `UsdPrimvarReader` with any authored primvar's name (see [USD › Primvars](usd.md#primvars)); empty or UV-set names (`st`, `uv`, …) read the main UVs |
| renderer data | `geompropvalue` / `UsdPrimvarReader` with a built-in name (see below) |
| normal mapping | `normalmap` (tangent space, `scale`) |
| conductor colours | `artistic_ior` (`ior` and `extinction` outputs) |

Closure surfaces (`surface` with pbrlib BSDF nodes) compile the same way, into a closure tree
plus the program computing its parameters. See
[Materials › Closure materials](materials.md#materialx-closure-materials-layered-bsdf).

With MaterialX's libraries available (see below), compound nodes built from these also work.
Still to come from the standard library: procedural noises and patterns, colour-space and
colour-adjustment nodes (`hsvadjust`, `colorcorrect`, …), compositing, matrices, and
`bump` / `heighttonormal`. Unknown nodes are listed in the import notes, and
the parameter keeps its constant value.

### Built-in geometric properties

Renderer data that MaterialX has no dedicated node for is read with `geompropvalue`
(`geomprop`) or `UsdPrimvarReader` (`varname`) using these names:

| Name | Value |
|---|---|
| `rray:Ng` | geometric normal (world, facing the viewer) |
| `rray:Ns` | smooth interpolated normal before normal maps (world) |
| `rray:barycentric` | barycentrics in the primitive (bu, bv, 0) |
| `rray:instance_id` | stable instance id (plain objects: object id; USD instances: their index) |
| `rray:geometry_id`, `rray:part_id`, `rray:primitive_id` | the geometry (BLAS), part within it, primitive within it |

Ids are exact as floats up to 2²⁴. They're typically used to vary a material per object or
instance, e.g. feeding a random or ramp node.

**Cost:** object-space vectors (a transform per hit), barycentrics and ids are only computed when
a material's compiled program reads them. Each program records what it needs when it's
compiled.

### MaterialX libraries

Compound-node expansion needs MaterialX's standard library definitions (`stdlib`, `pbrlib`, …,
Apache-2.0), with Rray's own (`rray_hair`), in `crates/rray-mtlx/libraries`. They are bundled
into the build too, so a binary run on another machine has them. `RRAY_MTLX_LIBRARIES`
points at another folder; the source's folder, when there, comes before the bundled copy.

### `.mtlx` documents

A material that references a MaterialX document (`references = @look.mtlx@</MaterialX/Materials/name>`)
is read directly with `rray-mtlx`, since USD composition can't open `.mtlx` layers. The named
`surfacematerial`'s surface shader is mapped onto OpenPBR (`open_pbr_surface` 1:1,
`standard_surface`, `UsdPreviewSurface`), and the graphs feeding it are compiled as above. Such
references are currently found by reading `.usda` root layers.

In the GUI, **Texture…** on an OBJ/STL object builds a one-image program bound to `base_color`.

### Normal maps

Normal maps are decoded in the **tangent space** of the surface's UVs. For every UV-mapped
triangle the renderer computes ∂P/∂u and ∂P/∂v, and at each hit orthonormalizes them against
the shading normal (keeping their handedness, so mirrored UVs work). `normalmap` then turns the
texel into a world-space normal.

- **OpenPBR-path materials:** UsdPreviewSurface and standard_surface `normal`, and
  open_pbr_surface `geometry_normal`, replace the shading normal at the hit.
- **Closure materials:** each lobe's `normal` input gives that lobe its own shading frame (see
  [Closure materials](materials.md#materialx-closure-materials-layered-bsdf)).

## Texture coordinates on curves

Curves with authored `primvars:st` pass it to texture networks like meshes do. The most common
case is a groom whose hairs carry the scalp UV at their root (per-curve `st`), so each hair picks
up the scalp texture's colour at its root. Curves without `st` provide (position along the curve,
position across the fibre) instead. Curve hits use the finest mip level.

## Not yet supported

Bump maps, multiple UV sets, and the rest of the MaterialX node library (in progress).
