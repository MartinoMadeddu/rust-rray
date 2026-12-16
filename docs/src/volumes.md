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
- **Its shader**: the material bound to it, by its `volume` output: Rray's
  own `rray_volume` (below), or Arnold's `standard_volume` (Imago's
  `ai_standard_volume`), so one material shades it in both:

  | Input | Read as |
  |---|---|
  | `density`, `density_channel` | A multiplier on the grid, and which grid |
  | `transparent`, `transparent_depth` | The extinction: what is left of light after Transparent Depth at density 1 (default e⁻¹ at 1: extinction 1) |
  | `scatter`, `scatter_color` | The albedo: the share of the extinction scattered, per channel (default 0.5); the rest is absorbed |
  | `scatter_anisotropy` | Henyey-Greenstein: −1 backwards, 0 evenly, 1 forwards |

  A connected input keeps its default, with a note; with no shader bound, a
  volume renders with `standard_volume`'s defaults.
- **Rray Volume** (`rray_volume`, in `libraries/bxdf/rray_volume.mtlx`): few
  controls, named for what you see.

  | Input | What it does |
  |---|---|
  | `density`, `density_channel` | How thick it is (the extinction), and the grid |
  | `color` | The colour it ends up after many bounces: Rray works out the single-scattering albedo that gives it (Chiang et al. 2016's fit; 0.5 becomes about 0.89). Black only absorbs, white never does |
  | `transparency_color` | Extra absorption per channel: the colour light keeps through one unit at density 1 (white: none) |
  | `anisotropy`, `back_anisotropy`, `back_mix` | Two Henyey-Greenstein lobes: forwards, and a backwards one with its share (clouds) |
  | `emission_mode` | `none`, `channel` (a grid × Emission Color), `blackbody` (from a temperature grid) |
  | `emission`, `emission_color`, `emission_channel` | Its intensity; channel mode's colour and grid (`heat`) |
  | `temperature_channel`, `temperature_scale`, `kelvin` | Blackbody: Kelvin = the grid (`temperature`) × Temperature Scale × Kelvin |
  | `physical` | Off: the colour of that temperature, its brightness the grid × Temperature Scale × Emission (easy to art-direct). On: Planck's law's visible brightness, 1 at 1500 K and rising steeply (a hot core blows out, as real fire), × Emission |
  | `multiple_scattering`, `octaves` | Approximate multiple scattering (Wrenninge et al. 2015): the brightness of many bounces without tracing them. Each octave halves the extinction, the contribution and the anisotropy. It is added where a path stops scattering in the volume (at Volume Depth 0, the first scattering), so it stands in for the bounces not traced. Not energy-conserving: an artistic control |

  Its graph, of standard nodes, is for other renderers: Color as the
  albedo, one lobe, no approximation.
- **Emission** (fire, explosions): radiance per unit of world distance,
  whatever the density, so flames show where there is little smoke. Its grid
  is laid out with the density's (resampled when the two are placed
  differently); where it emits, tracking takes steps about half a voxel
  apart. Emission is gathered at every step (unbiased). Blackbody colours
  and brightness come from Planck's law through the CIE observer (Wyman et
  al. 2013's curves), 400 K to 12000 K. A volume's emission lights other
  things only by paths that bounce into it (it is not light-sampled): noisy
  on what is near fire. `standard_volume`'s emission is read too:
  `emission_mode` none, channel, density or blackbody (its default, where a
  temperature grid is there), `blackbody_kelvin`, `blackbody_intensity`,
  `temperature`, physical.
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

Volume emission as a light (sampled), colour and other inputs read from
grids or connections, MaterialX's volume nodes,
motion blur from `vel`, volume AOVs and LPE `V` events, frustum-transformed
grids.
