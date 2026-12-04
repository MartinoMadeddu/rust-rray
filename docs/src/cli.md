# The `rray` command line

`rray` renders a USD stage to an image on disk, with no UI. It uses the same renderer as the GUI,
so a frame rendered with `rray` matches what the GUI's **Render** mode produces.

```sh
rray my_scene.usd -o renders/my_render.1001.exr
```

Options use a single-dash style (`-spp 64`). The GNU-style `--long` form works too, and `_` and
`-` are interchangeable (`-max_depth` is the same as `-max-depth`).

## Installing

`cargo build --release` builds `rray` alongside the GUI in `target/release/`. To use it from any
folder:

```sh
cargo install --path apps/rray
```

## Options

### Input and output

| Option | Description | Default |
|---|---|---|
| `-in scene.usd` | Input stage (`.usd`, `.usda`, `.usdc`, `.usdz`). May also be given positionally. | — |
| `-out`, `-o image.exr` | Output image; the format follows the extension (see [Output formats](#output-formats)). | `<scene>.exr` |
| `-frame n` | USD time code to render. | frame number in the output name, else the stage start |
| `-aov a,b,…` | AOVs written beside the beauty in the EXR (see [AOVs](rendering.md#aovs)), or `all`. | the stage's RenderVars |

### Camera and resolution

| Option | Description | Default |
|---|---|---|
| `-camera path` | Camera prim path, or any suffix of it (`-camera cam` matches `/World/cam`). | RenderSettings camera, else the first camera |
| `-size W H` | Image size in pixels. | RenderSettings `resolution`, else `1280 720` |
| `-res d` | Resolution divisor: `-res 2` renders at half size. | `1` |

### Quality

| Option | Description | Default |
|---|---|---|
| `-spp n` | Samples per pixel. | `16` |
| `-max-depth n` | Maximum path depth (bounces). | `4` |
| `-hair-depth n` | Bounces off hair (curves), counted apart from `-max-depth`. | `10` |
| `-soft-hair 0\|1` | Hair lobes widened after the first bounce: far fewer fireflies; the camera's view as sharp. | `1` |
| `-adaptive t` | Adaptive sampling: a pixel stops once the standard error of its luminance is under `t` of its brightness (floored at 0.05); `-spp` is the most. 0.02 clean, 0.05 quicker; 0 off. | `0.02` (on) |
| `-adaptive-min n` | Samples every pixel takes before it may stop. | `12` |
| `-hair-samples n` | Light samples on hair the camera sees, times the usual. | `1` |
| `-far-hair 0\|1` | Hair averaged across each fibre (4 offsets): far less noise for strands thinner than a pixel; off for close-ups of thick strands. | `1` |
| `-sampler name` | `zsobol4d` (joint 4D stratification per bounce and light sample), `zsobol` (Z-ordered Sobol, 2D pairs) or `random`. See [Sampling](rendering.md#sampling). | `zsobol4d` |
| `-legacy-rr` | Previous Russian roulette, for comparisons. | off |
| `-transmit-shadow 0\|1` | Transmissive shadows: shadow rays pass through glass and cut-outs, tinted, refraction ignored. `0` = they stop at every surface. See [Transmissive shadows](rendering.md#transmissive-shadows). | `1` |
| `-default-light 0\|1` | Default light: a sun and sky for a scene with no lights and no environment map. `0` = never (black without lights). See [Lights](lights.md). | `1` |
| `-filter name` | Pixel filter: `box` or `mitchell` (see [Pixel filtering](rendering.md#pixel-filtering)). | `box` |
| `-filter-width w` | Filter width in pixels. | box 1, mitchell 4 |
| `-texture-cache MB` | Texture tile cache budget; tiled EXRs are read on demand (see [Texture cache](textures.md#texture-cache)). | `2048` |
| `-texture-aniso n` | Maximum texture anisotropy (see [Mip selection](textures.md#mip-selection)). | `8` |
| `-texture-footprint px` | Texture footprint at camera hits, in pixels (see [Ray differentials](rendering.md#ray-differentials)). | `1` |
| `-bucket n` | Bucket size in pixels. Buckets render in a spiral from the centre. | `32` |
| `-threads n` | Render threads: 0 every core, N that many (at most every core), -N every core but N. | `0` |

### Display

| Option | Meaning | Default |
|---|---|---|
| `-working-space S` | Rendering colour space: `acescg` or `lin_rec709`. Colour inputs are converted into it; EXRs are written in it, tagged with its chromaticities | `acescg` |
| `-view NAME` | Display view for 8-bit outputs (`.png` / `.jpg` / `.tif`): a baked ACES view (any unique part of its name), `sRGB` or `Raw` | ACES 2.0 SDR Rec.709 when baked, else `sRGB` |
| `-list-views` | List the available views and exit | |

### Motion blur

| Option | Meaning | Default |
|---|---|---|
| `-shutter OPEN CLOSE` | Shutter in frames relative to the current one (e.g. `-0.25 0.25`) | the render camera's `shutter:open` / `close` |
| `-no-motion-blur`, `-motion-blur 0` | Render an instant (RenderSettings: `disableMotionBlur`, or `rray:motionBlur` 0) | off |
| `-dof 0\|1` | Depth of field from the camera's `fStop` and `focusDistance` (RenderSettings: `rray:depthOfField`). `0` = a pinhole. | `1` |

### Scene translation

| Option | Description | Default |
|---|---|---|
| `-subd-max n` | Cap on per-mesh subdivision levels; `0` never subdivides. Only meshes that author `subdivisionScheme` catmullClark / loop are subdivided, each at its authored or adaptive level (see [Subdivision level](usd.md#subdivision-level)). `-subd-level` is accepted as an alias. | `3` |
| `-max-triangles m` | Memory guard in millions of *stored* primitives (triangles + curve segments, each prototype once); `0` = unlimited. | `0` |
| `-curve-primvars P` | Curve / points primvars to read besides the standard ones (widths, normals, st / uv, displayColor / displayOpacity) and those the scene's shaders read by name: those named `P…`, or `all` | `user:` |
| `-no-curves` | Skip BasisCurves (hair, fur, grass) at import. | off |
| `-no-dome` | Ignore the stage's DomeLight. | off |
| `-dome-rotate deg` | Extra rotation of the DomeLight around the up axis. | `0` |
| `-dome-pole auto\|y\|z` | Where the latlong map's pole points in dome space. | `auto` |

> **Note — dome pole.** `auto` (the default) follows the USD spec: a `DomeLight_1` on a Z-up
> stage gets its pole on +Z. `y` keeps the latlong map's pole on the dome's +Y axis, matching
> pipelines that don't apply USD's up-axis correction to domes, including the reference renders
> this project was validated against. See [Lights › DomeLight](lights.md#domelight-and-environment-maps).

### Noise and comparison

| Option | Description | Default |
|---|---|---|
| `-clamp v` | Firefly clamp on indirect light; `0` = off. | `20` |
| `-path-regularisation` | Turn path regularization on: soft caustics. Off = caustics off, smooth reflections aren't followed after a diffuse bounce (see [Path regularization](rendering.md#path-regularization)). Also `-path-regularization`. | off |
| `-diff-image d.exr` | With `-diff`: also write the per-pixel absolute difference. `-diff` itself reports how many pixels differ, their bounding box and the largest difference. | — |
| `-dump-scene` | Translate the stage into rray's scene layer and print a summary (prims by type, geometry sizes, animated values), then exit without rendering. For checking the translator. | — |
| `-compare ref.exr` | After rendering, print RMSE, relMSE, relMSE × time and means against a reference. Use EXR for noise; a PNG / JPEG reference is compared in display space (see [Measuring noise](rendering.md#measuring-noise)). | — |
| `-diff a.exr ref.exr` | Compare two images and exit (no scene needed). Both must be linear (EXR) or both display-encoded (PNG / JPEG). | — |

See [Rendering › Noise reduction](rendering.md#noise-reduction).

### Diagnostics

| Option | Description |
|---|---|
| `-info` | Verbose output: stage summary, import notes, ray and traversal counters. |
| `-help`, `-h` | Print the option summary. |

## Output formats

| Extension | Contents |
|---|---|
| `.exr` | **Linear**, scene-referred half-float RGBA. Alpha is camera-ray coverage. Use this for compositing. AOVs go in the same file (one part): `diffuse.R`, …, `P.R`, …, `Z`; positions, normals and depth in full float. |
| `.png`, `.tif` | 8-bit RGBA through the standard sRGB display transform. |
| `.jpg` | 8-bit RGB through the standard sRGB display transform. |

Missing output folders are created. EXRs are never tone mapped (see
[Color and output](rendering.md#linear-output-and-the-viewer-transform)). The GUI's viewer settings
(view, exposure) only affect what it displays and its own 8-bit saves; `rray` uses `-view`.

## Frame numbers

If `-frame` isn't given, `rray` takes the frame from the last dot-separated number in the output
name:

```sh
rray shot.usd -o out/beauty.1001.exr   # renders time code 1001
rray shot.usd -o out/beauty.exr        # renders the stage start time
```

## Examples

```sh
# Quick sRGB preview at half resolution
rray kitchen.usd -o preview.png -res 2 -spp 4

# Final frame from a specific camera, more samples, verbose statistics
rray kitchen.usd -camera /World/cameras/shotCam -spp 128 -o finals/kitchen.1001.exr -info

# Follow the USD spec for the dome pole, and turn the dome 90°
rray lion.usda -dome-pole auto -dome-rotate 90 -o lion.exr
```

## Reading the output

A render prints progress on stderr and a one-line summary when done:

```text
  100%
Wrote finals/kitchen.1001.exr (1920×1080) · render 42.3 s · 3.81 Mrays/s · total 47.9 s
```

With `-info` it also prints the stage summary before rendering and the ray counters after:

```text
Rays: 33177600 camera · 71842113 bounce · 98511204 shadow · per ray 38.2 nodes, 6.9 tri tests, 1.84 instances
```

See [Rendering and output](rendering.md#ray-counters) for what the counters mean.

## Render settings from the stage

A stage's RenderSettings apply to `rray` renders: its resolution and camera, and rray's own
`rray:*` attributes (as written by the GUI's *Export layer…*): `samplesPerPixel` (`-spp`),
`maxBounces` (`-max-depth`), `hairBounces` (`-hair-depth`), `softHair` (`-soft-hair`), `farHair` (`-far-hair`), `hairSamples` (`-hair-samples`), `adaptive`, `adaptiveThreshold` (`-adaptive`), `adaptiveMinSamples` (`-adaptive-min`), `pathRegularization` (`-path-regularisation`),
`transmissiveShadows` (`-transmit-shadow`), `indirectClamp` (`-clamp`), `sampler`
(`-sampler`), `pixelFilter` (`-filter`), `filterWidth` (`-filter-width`), `lightSamples`,
`envLightSamples`. A flag given on the command line wins over the stage's value; with `-info`,
`rray` logs which settings came from the stage.

