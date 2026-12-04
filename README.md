# Rray Render

A production-oriented CPU path tracer for OpenUSD, written in Rust. It comes as a renderer
library, a command-line renderer (`rray`) and a GUI (`rray-gui`). Pure Rust end to end: USD,
MaterialX, OpenEXR and TIFF support included, no C++ dependencies.

## Highlights

- **OpenUSD**: meshes, subdivision surfaces, curves, gprims, native and point instancing,
  UsdLux lights, cameras, RenderSettings, time samples.
- **Scene layer** (`rray-scene`): USD is translated into a USD-shaped, time-sampled scene
  description with change tracking; the renderer builds from it.
- **Materials**: OpenPBR Surface, plus a layered BSDF for MaterialX closure graphs. MaterialX
  graphs compile to compact per-hit programs.
- **Textures**: tiled, mipmapped EXR / `.tx` streamed through a bounded tile cache, UDIMs, ray
  differentials, anisotropic filtering.
- **Path tracing**: Z-Sobol sampling, light BVH, MIS, HDRI importance sampling, path
  regularization.
- **Motion blur**: camera, transforms and deforming meshes.
- **Scale**: two-level BVH with prototypes stored once; renders the Moana island (40M instances).
- **GUI**: instant visibility toggles, `.usda` override-layer export, RenderSettings round trip.

## Download

Releases and builds of `main` for Linux, macOS and Windows are on the
[Releases page](https://github.com/MartinoMadeddu/rust-rray/releases); see
[Builds and releases](docs/src/releases.md) and the [changelog](CHANGELOG.md).

## Build and run

```sh
cargo build --release                               # target/release/rray and rray-gui
cargo run --release -p rray-gui                     # GUI
./target/release/rray scene.usd -o out.exr -info    # command line
```

For MaterialX compound nodes, copy MaterialX's `libraries` folder into
`crates/rray-mtlx/libraries` (or set `RRAY_MTLX_LIBRARIES`).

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
| `-hair-depth n` | bounces off hair, apart from the path depth (10) |
| `-soft-hair 0\|1` / `-far-hair 0\|1` | hair widened after the first bounce / averaged across each fibre (both on) |
| `-sampler zsobol\|zsobol4d\|random` / `-legacy-rr` | sample generator / previous Russian roulette (for comparisons) |
| `-filter box\|mitchell` / `-filter-width w` | pixel reconstruction filter (default box 1 px; mitchell 4 px) |
| `-clamp v` / `-path-regularisation` | indirect firefly clamp (default 20, 0 = off) / turn path regularization on (soft caustics) |
| `-transmit-shadow 0\|1` | transmissive shadows (default 1) |
| `-shutter OPEN CLOSE` / `-no-motion-blur` | motion-blur shutter in frames (default: the render camera's `shutter:open` / `close`) / render an instant |
| `-texture-cache MB` | texture tile cache budget (default 2048); tiled EXR / `.tx` are read on demand |
| `-texture-aniso n` | maximum texture anisotropy (default 8; 1 = isotropic trilinear) |
| `-texture-footprint px` | texture footprint at camera hits (default 1 pixel; smaller is sharper but slower) |
| `-bucket n` / `-threads n` | bucket size (32) / threads (0 all, N, -N all but N) |
| `-max-triangles m` | import guard in millions (0 = unlimited) |
| `-subd-max n` | cap on per-mesh subdivision levels (default 3, 0 = never subdivide) |
| `-no-curves` | skip BasisCurves (hair, fur, grass) at import |
| `-curve-primvars user:\|all` | curve primvars to read besides the standard ones: those with the prefix (default `user:`), or all |
| `-no-dome` / `-dome-rotate deg` / `-dome-pole auto\|y\|z` | ignore the DomeLight / extra rotation / pole axis |
| `-compare ref.exr` / `-diff a.exr ref.exr` | print RMSE / relMSE / relMSE × time against a reference (`-diff` also reports where pixels differ; `-diff-image d.exr` writes the difference) |
| `-working-space acescg\|lin_rec709` | rendering colour space (default `acescg`); inputs are converted into it, EXRs written in it |
| `-view NAME` / `-list-views` | display view for 8-bit outputs (default ACES 2.0 SDR Rec.709 when baked, else `sRGB`) / list them |
| `-dump-scene` | translate the stage into the scene layer, print a summary, don't render |
| `-info` | verbose progress and statistics: load-time breakdown, ray counts, texture cache |

A stage's RenderSettings apply too: resolution, camera, and rray's `rray:*` settings (samples,
bounces, sampler, filter, …), unless the matching flag is given.

- **Cameras** are exact USD cameras: full transform (including roll), focal length, apertures
  and aperture offsets. When the image aspect differs from the film back, the aperture is
  expanded to fit, which is USD's default conform policy.
- **Linear output:** renders are linear and scene-referred, and alpha is camera-ray coverage.
  Nothing display-related is part of a render. Display views (sRGB, Raw, and ACES views baked
  from OCIO into LUTs, see [`color/`](color/README.md)) apply to the GUI viewer and to 8-bit
  files; EXRs are always written linear.

## Documentation

The user and developer guide is an mdBook in [`docs/`](docs/src/SUMMARY.md):

```sh
cargo install mdbook && mdbook serve docs --open
```

API docs: `cargo doc --no-deps --open`.

## Layout

```
crates/
  rray-color/     colour spaces, matrices, LUTs, display views (no dependencies)
  rray-shade/     shading programs (no dependencies)
  rray-mtlx/      MaterialX reader and compiler
  rray-scene/     scene layer: USD-shaped prims, time samples, change tracking
  rray-render/    the renderer: geometry, BVH, shading, textures, lights, integrator
  rray-usd/       OpenUSD translation (the only crate depending on openusd), sessions, export
apps/
  rray/           command-line renderer
  rray-gui/       GUI
docs/             mdBook guide
color/            baked ACES display views (tools/bake_aces_luts.py)
tests/render/     render regression suite (run_suite.py)
tests/scenes/     small test scenes
```

## Testing

```sh
cargo test
python3 tests/render/run_suite.py --build     # renders, compares against references, flags regressions
```

See the [regression suite guide](docs/src/testing.md).
