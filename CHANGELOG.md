# Changelog

What changed in each version of Rray. New work goes under **Unreleased**;
a release moves it under its version (see
[Releases](docs/src/releases.md)).

## [Unreleased]

### Added

- Motion blur on deforming curves: hair and fur whose points move during
  the shutter blur, as deforming meshes do (every basis; widths, normals and
  UVs as at shutter open). Imago's moving curves blur with it.

### Changed

- USD is read by openusd 0.9, upstream's latest, through Imago's fork
  (branch `xms`: upstream and one commit, a format a program registers once
  read by every stage, so Imago's Alembic still opens here). Arrays come as
  `vt::Array`; nothing Rray renders changed.

## [0.4.1] - 2026-12-17

Eyes and anything else behind glass lit by the dim side of an HDRI.

### Fixed

- Things behind glass (an eye's iris in its cornea, a room behind a window)
  are lit by the dim parts of an HDRI again. Environment sampling leaves the
  parts below the map's average to bounce rays, which were not added
  through glass, so an iris lit from the dim side of an HDRI (the key light
  behind the head) went black. The environment through glass is now shared
  by MIS between shadow rays and bounce rays, as it is in the open.

### Changed

- Rray Volume's `multiple_scattering` shows as **Multiple Scatter Approx**
  (its folder too): it approximates, it does not trace the bounces.

## [0.4.0] - 2026-12-16

Volumes: VDB smoke, clouds and fire, with Rray's own volume shader.

### Added

- Volumes, first step: USD `Volume` prims are read, with each `field:`
  relationship's `OpenVDBAsset` (`filePath`, a sequence's at the frame,
  `fieldName`, `fieldIndex`). Their grids are found in the VDB files'
  headers with the `vdb` crate (a Rust port of OpenVDB, the commit Imago
  uses): type, voxel size, box. `rray -info` lists each volume; a grid not
  found is a note.
- Volumes rendered: the density grid as extinction (Arnold's `density`),
  kept in blocks of 8³ voxels, trilinear. Delta tracking for scattering,
  ratio tracking for shadow rays, against each block's largest density.
  Volumes shadow surfaces and each other; light sampled at a scattering
  point through a Henyey-Greenstein phase.
- **Volume Depth** (`rray:volumeDepth`, 0): scattering in volumes past the
  first, counted apart from bounces, as Arnold's `GI_volume_depth`.
- Volume shading: the bound material's Arnold `standard_volume` (Imago's
  `ai_standard_volume`) is read, as Arnold documents it: transparent and its
  depth the extinction, scatter × scatter colour the albedo (the share
  scattered), density and its channel, anisotropy. Extinction may differ by
  channel: spectral tracking (Kutz et al. 2017) in place of delta tracking,
  shadow transmittance a colour. Unbound volumes use its defaults.
- **Rray Volume** (`rray_volume`, `libraries/bxdf/rray_volume.mtlx`, the same
  file as Imago's): Color the colour a volume ends up after many bounces,
  the albedo worked out from it (Chiang et al. 2016); Density; Transparency
  Color (extra absorption per channel); two phase lobes; approximate
  multiple scattering (Wrenninge et al. 2015, octaves), added where a path
  stops scattering in a volume.
- Volume emission (fire): blackbody from a temperature grid (Planck's law
  through the CIE observer, physical or art-directed) or a grid × a colour,
  gathered at every tracking step, whatever the density. For `rray_volume`
  (`emission_mode`, `emission`, `emission_color`, `emission_channel`,
  `temperature_channel`, `temperature_scale`, `kelvin`, `physical`) and
  `standard_volume` (its emission modes, blackbody its default where a
  temperature grid is there). The emission grid is laid out with the
  density's.

## [0.3.46] - 2026-12-09

### Added

- The `light_groups` AOV: the beauty split by light group, one AOV each
  named after it, and one of emissive surfaces; they add up to the beauty.
  The dome's group has the camera's view of it.

### Changed

- A light with no light group is in a group of its own name (the dome
  too), not `default`: `<L.'key'>` matches the light called `key`.

## [0.3.45] - 2026-12-09

### Added

- Light path expressions (LPEs): an AOV of the light along the paths an
  expression matches, as OSL, Arnold and Karma write them (`C<RD>L`,
  `C<RS[^'coat''sheen']>.*`, `C.*<L.'key'>`). From RenderVars of
  `sourceType` `lpe`, `-lpe name=expr` or `RenderSettings::lpes`; up to 16.
  Each compiled to an automaton; the path's light split exactly by lobe at
  every bounce. Arnold's built-in expressions match Rray's AOVs per pixel.
- Light groups: `rray:lightGroup`, `primvars:arnold:aov` or
  `karma:light:lpetag` on a light (the dome too), `default` when none.
- `AovImage::name`: an AOV's name, an LPE's as asked.

## [0.3.44] - 2026-12-08

### Fixed

- Subsurface at small radii keeps its colour: the walk started a
  scene-sized step under the surface, up to a whole scattering distance at
  a 0.001 radius, and lost the shortest channel most (blue, on skin: a warm
  tilt). It now starts on the surface. A skin ball at 0.001 radius in a big
  scene: within 0.3% of diffuse (it was 5, 12 and 19% darker).

## [0.3.43] - 2026-12-08

### Fixed

- Subsurface keeps the colour asked: the colour is remapped for the
  refracted way in (by walks measured per colour and IOR) before Chiang's
  mapping, which assumes a diffuse one. Skin lost 7, 11 and 12% of red,
  green and blue (it went orange, and blurred less than Arnold's); now
  within 2% of the same surface shaded diffuse, as Arnold's.

## [0.3.42] - 2026-12-08

### Changed

- Subsurface guiding on by default: visibly cleaner skin in production
  renders. `rray:subsurfaceGuiding` / `-sss-guiding 0` turns it off, to
  compare.

## [0.3.41] - 2026-12-08

### Added

- Subsurface guiding (`rray:subsurfaceGuiding`, `-sss-guiding 1`, off by
  default): Dwivedi sampling of the random walk, as Cycles', forward and
  backward with MIS. Unbiased (checked), but measured it does not lower the
  noise in the test scenes, so it is not on.

## [0.3.40] - 2026-12-07

### Fixed

- Depth of field: the lens is in millimetres, whatever the stage's units,
  through `metersPerUnit` (centimetres when unset, as before). It was taken
  in tenths of a scene unit: on a metre stage the aperture was 100 times too
  wide (f/8 rendered as f/0.08), the focus far too shallow.

## [0.3.39] - 2026-12-07

### Fixed

- A material with both a universal surface (`outputs:surface`) and a
  MaterialX one (`outputs:mtlx:surface`) rendered the universal one. Rray's
  own context and MaterialX's now come first, as a renderer takes them in
  USD: a MaterialX network Imago makes over a file's UsdPreviewSurface, at
  the same path, is the one rendered, and its edits show.

## [0.3.38] - 2026-12-06

### Fixed

- Dome HDRIs: values were capped at 65504 (half-float's largest) as the
  map was read. A float EXR's sun goes far past it (117 000 in a 2k
  racetrack HDRI): such a sun lit a quarter too dimly, against Arnold the
  whole key light 20 to 25 % darker. A white plane under that HDRI now
  comes out at the map's irradiance exactly.

### Changed

- Dome sampling is built on the map widened by a pixel around bright
  spots: radiance is looked up between pixels, so a sun a few pixels
  across also lights from the half pixel around it, which only BSDF
  sampling could find. Same brightness, 5 times less noise from a small
  sun at the same samples.

## [0.3.37] - 2026-12-06

### Fixed

- `Cargo.lock`: 0.3.35's version bump also moved the futures crates and
  `pkg-config` to 0.3.35, which doesn't exist: the build failed to resolve.
  Back to 0.3.34.

## [0.3.36] - 2026-12-06

### Changed

- Colour values authored in the scene are taken as the working space, as
  Arnold takes them: material and MaterialX constants, colour primvars
  (`displayColor`), light and dome colours. They were taken as linear
  Rec.709 and converted (ACEScg: (0.8, 0.55, 0.45) became 0.70, 0.57, 0.47,
  paler). Rendering is in the working space and textures are converted to
  it, so a typed value means the same. A MaterialX input naming its own
  `colorspace` is still converted from it; colour temperature and the
  procedural sky, worked out in Rec.709, still are. With a linear Rec.709
  working space nothing changes. Against Arnold on the subsurface test
  scene, the lit side now matches within 5 %.

## [0.3.35] - 2026-12-06

### Fixed

- Subsurface: the radius per channel (OpenPBR's `subsurface_radius_scale`,
  Standard Surface's `subsurface_radius`) was converted to the working space
  as a colour, Rec.709 to ACEScg: red's radius shortened by a quarter, blue's
  lengthened. Light now goes as far as authored. In the test scene's shadow,
  red is 3 to 8 times what it was, within 5 to 25 % of a reference walk
  computed apart (Arnold's still about twice that).
- Docs: the subsurface radius was listed as read but not used.

### Fixed

- The subsurface and light-linking test scenes were not valid USD (two
  properties on one line): Arnold's USD left them out. Rray's reader took
  them. Checked with Pixar's USD now.

## [0.3.34] - 2026-12-06

### Changed

- Subsurface walk: in by a rough refraction through the material's specular
  interface (its IOR and roughness; the dielectric over it in a MaterialX
  network), as Cycles since 4.0, not a diffuse transmission. Light goes in
  straighter and deeper: redder in shadow edges (red over green up to 15 %
  more in the test scene's penumbra), slightly darker (5 to 10 %), more so
  in green and blue. Out of the mesh still as a diffuse.

### Added

- Test scenes for subsurface (`tests/scenes`): `sss_slab.usda`, a thick
  slab under an even dome (its colour after many bounces), and
  `sss_terminator.usda`, a head-sized ball with a shadow edge and an
  ear-thin plate lit from behind, for comparing renderers.

## [0.3.33] - 2026-12-06

### Changed

- Subsurface walk: less noise at the same samples (on a skin-like sphere,
  16 samples: 27 % less noise, 30 % less colour noise; brightness the same).
  Its way in, first step and first turn come from the path's sampler, not
  a generator of its own; each step's channel is chosen by what the walk
  still carries of it (as Cycles), the three weighed together; walk or the
  rest of the BSDF is chosen by what each reflects, the specular counted
  (an all-subsurface material always walks).
- Docs: subsurface was still described as rendered as diffuse; it is a
  random walk.

## [0.3.32] - 2026-12-06

### Fixed

- The live test of a shader input set for the first time expected a load
  again; since 0.3.23 it is applied live. Tests only.

## [0.3.31] - 2026-12-04

### Removed

- Hair Samples (`rray:hairSamples`, `-hair-samples`, per prim): more light
  samples on camera-seen hair didn't clean grooms at equal time, nor did
  splitting the whole path there (tried, not kept): a camera sample costs
  about as much and also moves where on the strand it lands.

## [0.3.30] - 2026-12-04

### Changed

- Adaptive sampling on by default (threshold 0.02, 12 samples first);
  `-adaptive 0` turns it off.
- Threads (`rray:threads`, `-threads`): 0 every core, N that many (at most
  every core), -N every core but N. `RenderSettings::threads` is an `i32`;
  `thread_count()` gives the number.

## [0.3.29] - 2026-12-04

### Added

- Adaptive sampling (`RenderSettings::adaptive`, `rray:adaptive`,
  `-adaptive t`): a pixel stops once the standard error of its luminance
  is under the threshold of its brightness, after `adaptive_min` samples
  (16); the samples per pixel are the most. In buckets per pixel, in
  progressive passes a clean pixel skips the passes after. The camera ray
  count reports the samples taken.
- Tests: hair sampling matches its pdf (near and far field); far field is
  the average across the fibre, also seen square on and lit from behind.

## [0.3.28] - 2026-12-04

### Fixed

- The MaterialX libraries are bundled into the build (`Library::bundled`),
  used when no `libraries` folder is found: a build made on another
  machine (a release, an app embedding Rray) had none, so library nodes
  such as `rray_hair` were unsupported (rendered as a plain grey).

## [0.3.27] - 2026-12-04

### Added

- Hair Samples (`rray:hairSamples`, `-hair-samples`, 1; per prim
  `primvars:rray:hairSamples`): light samples on hair the camera sees,
  times the usual.

## [0.3.26] - 2026-12-04

### Added

- Medulla: `rray_hair_bsdf` (Chiang's hair BSDF with a medulla, Yan 2015
  simplified) and Rray Hair's Medulla input. Fur's scattering core: part
  of the light inside goes to a broad fifth lobe; energy kept. Elsewhere
  the node is Chiang's.

## [0.3.25] - 2026-12-04

### Added

- Soft Bounces and Far Field per prim: `primvars:rray:softHair` and
  `primvars:rray:farHair` (inherited like primvars) win over the render
  settings for that prim's curves.

## [0.3.24] - 2026-12-03

### Added

- Hair noise: `RenderSettings::soft_hair` (`rray:softHair`, `-soft-hair`,
  on) widens hair lobes after the first bounce; `far_hair` (`rray:farHair`,
  `-far-hair`, on) averages hair across each fibre. On a test groom at
  16 spp: error less than half, no fireflies, 26 % more time; the
  far-field image about 5 % darker.

### Fixed

- Hair picks its lobes by their tinted attenuation (a dark Specular Color
  sampled R as if white).

## [0.3.23] - 2026-12-03

### Fixed

- IPR: a shader input set for the first time (its default until then) is
  applied live; it loaded the whole scene again.

## [0.3.22] - 2026-12-03

### Added

- Rray Hair (`rray_hair`): hair and fur in the way of 3Delight's hair
  shader, as a MaterialX library graph on the Chiang hair BSDF. Melanin or
  dye colour, a specular colour, two roughnesses, synthetic fibre, a matte
  layer (dirt), variation per strand. Surfaces made by a library graph
  (ending in `surface`) now compile.
- `rray:strandV` and `rray:strandRandom`: on curves, root 0 → tip 1 and a
  random number per curve, read through `geompropvalue`.
- Hair bounces: bounces off curves counted apart, up to
  `RenderSettings::hair_bounces` (10; `rray:hairBounces`, `-hair-depth`).
- `rray:curvePrimvars` (`used` / `all`), read at load.

### Changed

- Curves also keep the primvars the scene's shaders read by name (primvar
  readers, `geompropvalue`), not only standard and `user:` ones.

## [0.3.21] - 2026-12-03

### Added

- RenderSettings read `rray:textureCache`: the texture tile cache's budget
  in MB (2048), as `-texture-cache`.

## [0.3.20] - 2026-12-03

### Added

- RenderSettings read `rray:textureFootprint`, `rray:bucketSize` and
  `rray:threads` (`RenderSettings::threads`, 0 = every core, for an
  application's pool), and at load `rray:subdivMax` and `rray:curves`
  (over the options given). The flags `-texture-footprint`, `-bucket`,
  `-threads`, `-subd-max` and `-no-curves` match them.

## [0.3.19] - 2026-12-03

### Fixed

- Per-prim values written as a constant primvar array of one (as Imago
  writes them: `float[] primvars:rray:subdivPixels = [2]`) were not read:
  `subdivPixels`, `subdivLevel`, `opaque` and every other number Rray reads
  now take an array's first value.

## [0.3.18] - 2026-12-03

### Changed

- Raster-space subdivision is per prim: `primvars:rray:subdivPixels`
  (0 = off), inherited by the prims below. `rray:subdivPixels` on the
  RenderSettings is now a global override, over every prim's own (0, the
  default, leaves them).
- The subdivision level (`primvars:rray:subdivLevel`, Arnold's
  `subdiv_iterations`) is inherited from a group too, not read on the mesh
  only.

## [0.3.17] - 2026-12-02

### Added

- `SessionOptions::dicing_view` (`DicingView`): the view raster-space
  subdivision measures from when no `rray:dicingCamera` is named (an
  application's viewer); then the render camera, else the stage's only
  camera.

## [0.3.16] - 2026-12-02

### Fixed

- Displacement did nothing: its network was dropped for having no surface
  output, and its outputs were read by position (a dropped input made
  `scale` the amount). Now kept, and read by name.

### Added

- MaterialX `noise2d`, `noise3d`, `fractal3d`, `cellnoise2d`,
  `cellnoise3d` (float and vector), after MaterialX's reference library
  (`rray_shade::noise`).

## [0.3.15] - 2026-12-02

### Added

- Displacement: a material's MaterialX `displacement` (float along the
  normal, vector3 in the dPdu, dPdv, N frame) or UsdPreviewSurface
  `displacement`, run at each vertex after subdivision (`displace.rs`,
  `ShadingNetwork::run_context`).
- Raster-space subdivision: `rray:subdivPixels` (0 = off) picks each
  tagged mesh's level from its size on screen, from `rray:dicingCamera`
  or the render camera; chosen once at load, kept by an IPR.

## [0.3.14] - 2026-12-02

- 0.3.13 again (its tag was taken): no other change.

## [0.3.13] - 2026-12-02

### Added

- `rray:bucketOrder` (`spiral`, the default, or `random`): buckets in a
  shuffled order, so an IPR pass cut short covers the whole frame thinly
  instead of the centre only. `ProgressImage::ordered`.

## [0.3.12] - 2026-12-01

### Fixed

- Standard Surface's subsurface radius, scale and anisotropy are read (as
  OpenPBR's radius scale, radius and anisotropy, values and textures): its
  walks used a fixed radius.

## [0.3.11] - 2026-12-01

### Added

- Subsurface by random walk (OpenPBR's subsurface, MaterialX
  `subsurface_bsdf` with `radius` and `anisotropy`): inside closed meshes,
  spectral MIS, Henyey-Greenstein, Chiang 2016's colour and radius mapping.
  An open mesh shades as diffuse there, counted and warned about
  (`RayCounters::sss_lost`). `rray:subsurfaceWalk` / `-sss-walk 0` turns it
  off (a diffuse lobe, as before).

## [0.3.10] - 2026-12-01

### Added

- Hair: MaterialX `chiang_hair_bsdf` (Chiang et al. 2016, as pbrt): R, TT,
  TRT and residual lobes, cuticle tilt, absorption, sampled exactly; on
  curves its frame and the offset across the fibre come from the hit. And
  `chiang_hair_roughness`, `chiang_hair_absorption_from_color`,
  `deon_hair_absorption_from_melanin`.
- AOV `hair_combined`: hair's light, all lobes (R also in `specular`, TT in
  `transmission`, TRT and residual in `diffuse`).

## [0.3.9] - 2026-12-01

### Fixed

- Smooth-shaded low-poly meshes no longer step face by face along their
  shadow edge (the shadow terminator): light above the smooth normal counts,
  and its ray starts from the smooth surface (Hanika 2021).

### Changed

- Textures' and HDRIs' colour spaces are read through an OpenColorIO config
  (the `ocio` crate, as XMS | Imago): the caller's, else `$OCIO`, else
  Imago's, built in. Auto, as Arnold: 8/16-bit files sRGB, float files the
  rendering space (an HDRI was taken as linear Rec.709 and converted; with
  Imago's config it is ACEScg, as Arnold reads it). Named spaces by the
  config. A DomeLight's texture `colorSpace` is read.

## [0.3.8] - 2026-12-01

### Changed

- AOVs fill in as the beauty does: bucket by bucket, every pass, into the
  caller's `ProgressImage` (`aovs`, and `take_aov_rects` for what changed).
  They came only when the render finished.

## [0.3.7] - 2026-11-30

### Added

- AOVs: `diffuse`, `specular`, `transmission`, `sss`, `coat`, `sheen`,
  `direct`, `indirect`, `emission`, `background`, `diffuse_albedo`, `P`, `N`,
  `restP`, `Z`. Split at the first surface, by lobe and by bounce; they add
  up to the beauty. Asked for by `rray -aov` or the stage's RenderVars,
  written as channels of the beauty's EXR. None asked: the render is as
  before, bit for bit.

- Live edits (`SessionOptions::live`, `Session::apply`): an interactive
  session keeps its scene and takes transforms, visibility, lights'
  attributes and RenderSettings in memory, rebuilding only the top-level BVH
  or the light set. Also meshes' points, point keys and primvars (that mesh
  built again) and shaders' input values (that material compiled again,
  textures reused). Anything else asks for a load. XMS | Imago's IPR uses it.

## [0.3.6] - 2026-11-30

(0.3.5 was skipped: its tag went out on 0.3.4's commit.)

### Added

- Light linking: each light's `lightLink` and `shadowLink` collections
  (UsdCollectionAPI), the DomeLight's too. A surface left out of a light
  link isn't lit by it; one left out of a shadow link casts no shadow from
  it. Resolved at load into a bit per link and a group per prim; lights
  without links cost nothing. Also in the GUI.

## [0.3.4] - 2026-11-30

The first numbered release. Rray now builds on XMS | Imago's fork of
openusd and is Imago's built-in renderer.

### Added

- Progressive rendering (`rray:progressive`, on): interactive final renders
  in passes of 1, 2, 4, … samples, each pass in spiral buckets from the
  centre over the last image. Used by the GUI and by Imago.
- Depth of field from the camera's `fStop` and `focusDistance`, and the
  near clipping plane.
- Bump maps: MaterialX `bump` and `heighttonormal`.
- Default light (`rray:defaultLight`, `-default-light`, on): the built-in
  sun and sky light only a scene with no lights; any light turns them off.
- Switches for motion blur (`rray:motionBlur`, `-motion-blur 0`) and depth
  of field (`rray:depthOfField`, `-dof 0`).
- `rray -version` and the GUI's title show the version and, for a build
  from GitHub, its build number and commit.
- Builds and releases on GitHub (Linux, macOS, Windows): a pre-release for
  every push to `main`, a release for every version tag.

### Changed

- `rray-usd` reads USD with Imago's openusd fork (0.8, branch `xms`).
- Motion blur's camera: the RenderSettings camera, else the stage's only
  camera; `disableMotionBlur` is followed.

### Fixed

- An unauthored DistantLight intensity is USD's 50000, not 1.
- With path regularization off, smooth reflections are dropped only after a
  diffuse bounce, as Arnold's caustics off: a polished metal's
  interreflections no longer go black.
