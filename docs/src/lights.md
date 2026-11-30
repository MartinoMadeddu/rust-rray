# Lights

rray implements the UsdLux light types as physically based emitters. Lights are importance
sampled, intersectable (so they appear in reflections), and combined with BSDF sampling by
multiple importance sampling.

## Units

Following UsdLux:

- **Radiance** = `intensity` × 2^`exposure` × `color`.
- `enableColorTemperature` / `colorTemperature` multiply the colour by a blackbody colour
  relative to D65, so 6500 K is white, lower is warmer and higher is cooler.
- `normalize` divides by the light's world-space surface area, so resizing the light doesn't
  change its power.
- **ShapingAPI**: `shaping:cone:angle`, `shaping:cone:softness` and `shaping:focus` shape the
  emission around the light's −Z axis (spotlights).

**DistantLight** intensity is treated as irradiance; unauthored, it is USD's fallback, 50000
(the others' is 1). **USD light scale** in the GUI scales all stage lights, useful when a DCC's
units differ.

**Default light.** A scene with no lights and no environment map is lit by a built-in sun and
procedural sky, so it renders at all. Any light (a USD light, a DomeLight, a loaded map) turns
both off: they aren't sampled, and the background is black, as default lighting in other
renderers. **Default light** off (`-default-light 0`, `rray:defaultLight`, the GUI's checkbox)
never uses them.

## Light types

| Type | Shape | Sampling |
|---|---|---|
| **RectLight** | `width` × `height`, one-sided along −Z | Spherical rectangle sampling (Ureña et al. 2013), uniform in solid angle; area sampling when tiny or skewed. |
| **DiskLight** | `radius`, one-sided along −Z | Area sampling converted to solid angle. |
| **SphereLight** | `radius` | Spherical-cap (cone) sampling from outside; area sampling from inside. |
| Point (`treatAsPoint`, or radius 0) | — | Delta light. |
| **CylinderLight** | `length` along X, `radius` | Area sampling on the side (no caps). |
| **DistantLight** | `angle` | Cone sampling within the angle; sampled at every hit. |
| **DomeLight** / **DomeLight_1** | — | The environment map; see below. |

Rect and disk lights take their emission direction from their edges, so mirrored transforms
stay consistent.

## Choosing a light: the light BVH

Scenes can have many lights, and testing every light at every hit would make cost grow linearly
with their number. Instead, local lights are organised in a **light BVH** (after PBRT-v4's
`BVHLightSampler`, based on Estevez & Kulla 2018):

- Each light gets **bounds**: a box, its power, a cone bounding its emission normals, and an
  emission falloff angle (90° for an area light, narrower with a ShapingAPI cone).
- Nodes hold the union of their children's bounds. The tree is built to minimise PBRT's cost
  (power × emission solid angle × box area).
- At a shading point the tree is walked from the root. At each node a child is chosen in
  proportion to its **importance**: power over squared distance, reduced by how far its emission
  cone faces away and how far the surface faces away. Nearby, facing, bright lights get the
  samples.
- Each light's path through the tree is stored, so the probability of choosing a given light at
  a given point can be recomputed exactly for MIS.

**Light samples / hit** (GUI) sets how many lights are chosen per shading point.

Distant lights and the built-in sun are few and at infinity, so they're sampled directly at every
hit.

## MIS and visibility

Area lights are intersectable. When a BSDF-sampled ray hits a light, its emission is added with
a power-heuristic weight against light sampling, and vice versa. This keeps both glossy
reflections of lights and soft lighting from large lights clean.

- Lights are **always visible in reflections**.
- Lights are **hidden from camera rays** by default. Enable **Area lights visible to camera**
  in the GUI, or set `karma:light:renderlightgeo` on a light.
- Lights don't cast shadows onto each other or block rays.

## DomeLight and environment maps

A DomeLight becomes the environment light. Its texture (or constant colour) is importance
sampled with an MIS-compensated distribution (the part brighter than the map's average), and
combined with BSDF sampling by MIS (see [Noise reduction](rendering.md#noise-reduction)).

**Hierarchical sampling distribution.** The distribution is two-level:

- **Coarse level:** a 512 × 256 grid over the sphere.
- **Fine level:** coarse cells whose content is *uneven* (the brightest pixel's compensated
  luminance above 1.25× the cell's mean: part of a sun, a window edge, a city light) get a table
  over their own **full-resolution pixels** (up to 64 × 64 bins, each the average of its pixels).
  Smooth cells are sampled uniformly inside.

So a tiny sun in a 16k map is sampled at full resolution, while a smooth sky costs nothing extra.
The fine tables have a 32 MB budget, filled with the cells holding the most energy first, for
grainy photographic maps.

In simulations, the old single 1024-wide grid had 10–100× more environment noise than a
full-resolution distribution: sun and sky 100×, a small window 14×, night city lights 10×. The
two-level version matched full resolution in all three with about 1 MB of tables (a
full-resolution table needs ~67 MB at 4k and ~1 GB at 16k). Sampling still uses two random
numbers: the uniform position inside the chosen coarse cell is reused to pick the fine bin, so
stratification is preserved.

| Aspect | Behaviour |
|---|---|
| Texture | Equirectangular (latlong) EXR/HDR, **always linear**. `inputs:color` tints it. |
| Intensity | `intensity` × 2^`exposure`, no normalisation. |
| Orientation | The UsdLux / OpenEXR latlong convention: +Y at the top row, the image centre facing +Z, a quarter from the left facing +X. The dome's full transform rotation is applied. |
| Pole axis | See below. |
| No texture | The dome's constant colour. |
| No DomeLight | A procedural sky (**Sky intensity** in the GUI), only as the default light (below). |

### Dome pole

USD's `DomeLight_1` has a `poleAxis` attribute: with `"scene"` (the default) on a Z-up stage,
the map's pole should point along +Z. Not every pipeline applies that correction. The pole
option chooses the behaviour:

| Setting | Behaviour |
|---|---|
| **Y** | The pole stays on the dome's +Y axis, whatever the stage's up axis. This matches the reference renders this project is validated against. |
| **Auto** (default) | The USD spec: `DomeLight_1` with `poleAxis` "Z", or "scene" on a Z-up stage, is rotated so its pole is +Z (USD's `OrientToStageUpAxis` correction). |
| **Z** | Always rotate the pole to +Z. |

Set it with **USD: dome pole** in the GUI (applies on load / reload) or `-dome-pole` on the
command line. **Rotation°** / `-dome-rotate` add an extra spin around the up axis.

### Manually loaded HDRIs

**Load HDRI…** in the GUI uses the same latlong convention with no dome transform; **Rotation°**
turns it.

## Light linking

Each light's `lightLink` collection says what it lights and its `shadowLink` collection what
shadows it (UsdLux, through UsdCollectionAPI): `includeRoot`, `includes`, `excludes` and
`expansionRule`. A prim is in a collection when the nearest of its includes and excludes at or
above it is an include (`explicitOnly`: only the paths named), else when `includeRoot` is on,
which is the default: a light without links lights and shadows everything. The DomeLight's
links apply to the environment.

- **Light link:** a surface left out isn't lit by the light: neither by light sampling nor by
  BSDF rays reaching the light.
- **Shadow link:** a surface left out casts no shadow from the light (shadow rays pass it).
  It is still lit.

Collections are resolved once at load: each light that has one gets a bit (up to 64 light links
and 64 shadow links; more are ignored with a note), and each prim the bits it is left out of
(its link group). Instanced prims follow the prim each part comes from. Lights without links
cost nothing. `tests/scenes/light_linking.usda`: the left sphere isn't lit by the key light,
the right one casts no shadow from it.

## Not yet supported

Mesh / geometry lights, portal lights, RectLight textures and IES profiles.
