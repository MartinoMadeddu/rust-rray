# Volumes

Rray renders USD `Volume` prims from OpenVDB files: smoke, clouds, fog.

## What is read

A `Volume`'s `field:<name>` relationships name its fields, each an
`OpenVDBAsset` prim:

| Attribute | Read as |
|---|---|
| `filePath` | The `.vdb` file; time-sampled for a sequence, read at the frame |
| `fieldName` | The grid's name in the file; empty, the field's name |
| `fieldIndex` | Which of several grids of that name (0, the first) |

Files are read with the `vdb` crate, a Rust port of OpenVDB: no C++. `rray
-info` lists each volume's grids (name, type, voxel size) and size; a grid
not in its file is a note.

## How it renders

- **Its density grid** (the field its shader's Density Channel names, else
  the first float grid) scales its scattering and absorption. Voxels are
  kept in blocks of 8³, only those holding density; values between voxel
  centres are trilinear.
- **Its shader**: the material bound to it, by its `volume` output. Rray
  reads Arnold's `standard_volume` (Imago's `ai_standard_volume`), so one
  material shades it in both:

  | Input | Read as |
  |---|---|
  | `density`, `density_channel` | A multiplier on the grid, and which grid |
  | `transparent`, `transparent_depth` | The extinction: what is left of light after Transparent Depth at density 1 (default e⁻¹ at 1: extinction 1) |
  | `scatter`, `scatter_color` | The albedo: the share of the extinction scattered, per channel (default 0.5); the rest is absorbed |
  | `scatter_anisotropy` | Henyey-Greenstein: −1 backwards, 0 evenly, 1 forwards |

  A connected input keeps its default, with a note; with no shader bound, a
  volume renders with `standard_volume`'s defaults.
- **Unbiased tracking**: spectral tracking finds where a ray scatters in it
  (delta tracking whose weights carry colour, so absorption may differ by
  channel), ratio tracking how much light a shadow ray carries through it,
  both against the largest extinction of each block, walked block by block
  (empty ones skipped). Volumes that overlap are tracked one after the
  other: an approximation there.
- **Shadows**: volumes shadow surfaces and each other, and shadow rays from
  every light (sun, USD lights, the dome) pass through them.
- **Volume Depth** (`rray:volumeDepth`, Arnold's `GI_volume_depth`): how many
  times light may scatter in volumes after the first, counted apart from
  surface bounces. 0 (the default): volumes lit directly (single scattering).
  Clouds and thick smoke need more: they look darker than they are without.

## Not yet

Emission and fire (`standard_volume`'s emission and blackbody), colour and
other inputs read from grids or connections, MaterialX's volume nodes,
motion blur from `vel`, volume AOVs and LPE `V` events, frustum-transformed
grids.
