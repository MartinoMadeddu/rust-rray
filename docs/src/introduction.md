# Introduction

**rray** is a CPU path tracer written in Rust that renders OpenUSD scenes. It aims for
production-renderer behaviour: physically based materials, linear scene-referred output,
two-level instancing for very large environments, and an interactive viewport, while staying a
pure-Rust project that builds with `cargo` on macOS and Linux.

It comes as two applications on top of one renderer library:

| | |
|---|---|
| **`rray`** | Command-line renderer: a USD stage in, an EXR (or PNG/JPEG) out. See [The `rray` command line](cli.md). |
| **`rray-gui`** | Interactive application: load scenes, inspect the USD hierarchy, edit materials, switch between a fast viewport and full path tracing. See [The GUI](gui.md). |

## Highlights

- **OpenUSD scenes** through the pure-Rust `openusd` crate: composition, meshes, subdivision
  surfaces, curves, native and point instancing, UsdPreviewSurface / MaterialX / Standard Surface
  materials, UsdLux lights, cameras and RenderSettings. See [USD support](usd.md).
- **OpenPBR Surface** as the single material model, with energy compensation, coat, fuzz,
  transmission, thin film and dispersion. See [Materials](materials.md).
- **Textures**: image and UDIM textures, mip-mapped EXRs, MaterialX node graphs, deferred
  loading. See [Textures and shader networks](textures.md).
- **Lights**: all UsdLux light types, sampled through a light BVH and combined with BSDF
  sampling by multiple importance sampling. See [Lights](lights.md).
- **Rendering**: unidirectional path tracing with next-event estimation, Z-ordered Sobol
  sampling, spiral bucket rendering, and linear output with a separate viewer transform. See
  [Rendering and output](rendering.md).
- **Scale**: prototypes are stored once and placed by instances in a two-level BVH. Scenes
  with tens of billions of effective triangles render in a few GB of memory.
- **Scene layer**: USD is translated into `rray-scene`, a USD-shaped, time-sampled scene
  description with change tracking, which the renderer builds from. See [Architecture](architecture.md).
- **Motion blur**: camera, transforms, deforming meshes and curves. See [Rendering and output](rendering.md).
- **GUI**: instant visibility, and `.usda` override-layer export. See [The GUI](gui.md).

## How this guide is organised

The **user guide** covers building, running and what the renderer supports. The
**developer guide** explains how the code is organised and how to extend it. API-level
documentation for the libraries is generated from the source:

```sh
cargo doc --no-deps --open
```
