# Rendering and output

## The integrator

Full renders use a **unidirectional path tracer**:

- **Next-event estimation** at every hit: one or more local lights chosen through the
  [light BVH](lights.md#choosing-a-light-the-light-bvh), every distant light, and environment
  samples.
- **Multiple importance sampling** (power heuristic for lights, balance heuristic for the
  environment) combines light sampling with BSDF sampling.
- **BSDF sampling** of the OpenPBR lobe stack to continue the path; lobes are picked by estimated
  albedo and MIS-combined.
- **Russian roulette** after three bounces; **Max bounces** / `-max-depth` caps path length.
- **Media**: glass interiors absorb by Beer's law; dispersive materials lock a path to one RGB
  channel.
- **Firefly clamp**: per-sample radiance is clamped to the **Firefly clamp** value (0 = off).

The **viewport** integrator (GUI Viewport mode, and interaction previews) is much cheaper. It
uses one camera ray, direct light from light centres with optional shadows, the prefiltered
irradiance map plus one blurred mirror lookup for the environment, and straight-through glass.
Materials use the same OpenPBR model reduced to diffuse / specular / transmission terms, so
colours match.

## Sampling

Every random decision in a path draws from a **fixed sampler dimension**: camera jitter, then per
bounce the lobe choice, BSDF direction, refraction choice, dispersion channel, cutout, Russian
roulette, and each light and environment sample. Branching can't shift the sequence.

| Sampler | Description |
|---|---|
| **Z-Sobol** (default) | Z sampling (Ahmed & Wonka 2020) as in pbrt-v4's `ZSobolSampler`: pixels in Morton order with per-digit random permutations index an Owen-scrambled Sobol sequence. Lower error at the same sample count, spread as fine blue-noise grain. |
| **Random** | Independent samples: the baseline, for comparison. |

## Buckets

Full renders are split into buckets (16–128 px, default 32) rendered in a **square spiral from
the centre**. Finished buckets appear immediately; active ones are outlined in orange;
unfinished areas show the last preview scaled up. Interaction previews render by scanline.

## Ray cones

Each camera ray carries a cone one pixel wide, which widens with distance and after diffuse
bounces. It's used to select texture mip levels (see
[Textures › Mip selection](textures.md#mip-selection)).

## Linear output and the viewer transform

The renderer works and outputs in **linear, scene-referred** RGB. Alpha is camera-ray coverage
(0 where the camera sees only the environment).

Display is a separate step:

| Output | What you get |
|---|---|
| EXR (`rray` or **Save image…**) | The linear render, half-float RGBA, never tone mapped. |
| PNG / TIFF / JPEG from `rray` | The linear render through the standard sRGB transfer function. |
| PNG / JPEG from the GUI | What the viewer shows: the current viewer exposure, optional ACES look, sRGB curve. |
| The GUI view | The viewer transform applied to the linear image. Changing it never re-renders. |

With the viewer's **sRGB curve** off, the raw linear values look dark and contrasty. That's
expected, and a quick check that nothing is baking a curve into the render.

Diagnostic modes (normals, heatmaps) are data, not radiance, and are shown without the curve.

## Ray counters

The status bar's **Rays** row and `rray -info` report, for the last render:

| Counter | Meaning |
|---|---|
| camera / bounce / shadow | Rays traced of each kind. |
| nodes per ray | BVH nodes visited per ray, both levels. |
| tri tests per ray | Primitive intersection tests per ray. |
| instances per ray | Instances entered per ray (top-level BVH leaves). |

Together with the **Tri heatmap** and **Node heatmap** render modes, they show where traversal
time goes.

## Memory

The status bar's **Memory** row shows the process's resident memory as reported by the OS,
plus estimates for:

| Item | What it covers |
|---|---|
| geometry | Every resident BLAS, counted once: mesh vertices, normals, UVs and primitive records; spheres; curve control vertices, normals, curve tables and segment records. |
| BVH | Every BLAS's BVH plus the top-level BVH. |
| instances | Instance records and material maps. |
| textures | Loaded textures, shared ones counted once. |
| env map | The environment map and its sampling tables. |
| image | The framebuffer and the last full render kept for saving. |

## Load profiling

Every USD load reports where its time went, on the terminal and at the top of **Import notes**:

```text
Load timing: open stage 3.10 s · translate 9.84 s (attribute reads 7.95 s, meshes 0.40 s,
curves read 8.02 s + expand 0.61 s) · BLAS builds 2.20 s wall (…) · import total 15.30 s
```

| Phase | What it covers |
|---|---|
| open stage | `openusd` parsing the files and composing layers |
| translate | the prim walk. *Attribute reads* is the time spent in `openusd` returning values (decoding arrays); *meshes* and *curves* are the per-type translators (curves split into reading/converting attributes and expanding vertices) |
| BLAS builds | building every chunk and prototype (in parallel): primitive generation and BVH, summed, plus the largest BLAS on its own |

A second line profiles the BVH builder on the largest BLAS: which path it took (binned SAH, or
the hybrid Morton + SAH builder for BLASes over 2 M primitives), and for the hybrid, the time to
Morton-sort, to build the clusters with SAH, and to build the SAH tree over the clusters, plus the
tree depth. See [Architecture › BVH construction](architecture.md#bvh-construction).

The GUI adds the rest of the chain once the first image appears:

```text
First pixel 17.9 s after Open: import 15.4 s → apply on UI thread 0.3 s → scene build done at 16.6 s → first frame 1.3 s
```

