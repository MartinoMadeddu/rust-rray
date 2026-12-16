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

- **Its density grid** (the field named `density`, else the first float
  grid) is the extinction, per unit of world distance, as Arnold's
  `density`. Voxels are kept in blocks of 8³, only those holding density;
  values between voxel centres are trilinear.
- **Shading** is, for now, Arnold's `standard_volume` defaults: a grey
  scatter (albedo 0.5), isotropic. Volume shaders are read next.
- **Unbiased tracking**: delta tracking finds where a ray scatters in it,
  ratio tracking how much light a shadow ray carries through it, both
  against the largest density of each block, walked block by block (empty
  ones skipped).
- **Shadows**: volumes shadow surfaces and each other, and shadow rays from
  every light (sun, USD lights, the dome) pass through them.
- **Volume Depth** (`rray:volumeDepth`, Arnold's `GI_volume_depth`): how many
  times light may scatter in volumes after the first, counted apart from
  surface bounces. 0 (the default): volumes lit directly (single scattering).
  Clouds and thick smoke need more: they look darker than they are without.

## Not yet

Volume shaders (Arnold's `standard_volume`, MaterialX's volume nodes),
emission and fire, motion blur from `vel`, volume AOVs and LPE `V` events,
frustum-transformed grids.
