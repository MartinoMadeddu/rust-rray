# Materials (OpenPBR)

Every surface in rray uses one material model: the
[OpenPBR Surface](https://academysoftwarefoundation.github.io/OpenPBR/) uber-shader (version
1.1). Other shading models found in USD files are converted to it on import.

## How the model is built

OpenPBR describes a surface as physical layers combined by *layering* and *mixing*:

```text
surface      = fuzz layered over coated_base
coated_base  = coat layered over base
base         = mix of dielectric_base and metal         (by base_metalness)
dielectric   = mix of opaque_base and translucent_base  (by transmission_weight)
opaque_base  = mix of glossy_diffuse and subsurface      (by subsurface_weight)
glossy_diff. = gloss layered over diffuse
```

rray evaluates this as a fixed stack of lobes weighted by *albedo scaling*, as the spec and
Adobe's reference implementation do. Each layer takes its share of the energy, and what it
doesn't reflect flows to the layers below. The lobes:

| Lobe | Model |
|---|---|
| Metal | GGX microfacet with **F82-tint** Fresnel and multiple-scattering compensation. |
| Gloss / glass | Rough GGX dielectric (reflection + refraction), anisotropic, with the `specular_weight` IOR modulation and the coat-aware IOR (including the total-internal-reflection fix). |
| Diffuse | **EON**: energy-preserving Oren-Nayar. |
| Coat | GGX dielectric with view-dependent absorption, darkening and base roughening. |
| Fuzz | Sheen lobe. |
| Thin film | Interference on the specular Fresnel. |

Energy-compensation terms come from directional-albedo tables integrated numerically when
the renderer starts, so they always match the exact lobe models used.

## Parameters

Names, ranges and defaults follow the OpenPBR 1.1 parameter reference.

### Base

| Parameter | Default | Meaning |
|---|---|---|
| `base_weight` | 1 | Scales the base color. |
| `base_color` | (0.8, 0.8, 0.8) | Diffuse albedo, or metal reflectance at normal incidence. |
| `base_metalness` | 0 | Dielectric (0) to metal (1). |
| `base_diffuse_roughness` | 0 | Oren-Nayar roughness (0 = Lambertian). |

### Specular

| Parameter | Default | Meaning |
|---|---|---|
| `specular_weight` | 1 | Scales specular reflectance (modulates the IOR for dielectrics). |
| `specular_color` | (1, 1, 1) | Tint of dielectric reflection; edge tint for metals (F82). |
| `specular_roughness` | 0.3 | Microfacet roughness. |
| `specular_roughness_anisotropy` | 0 | Stretches highlights along the tangent. |
| `specular_ior` | 1.5 | Index of refraction. |

### Transmission

| Parameter | Default | Meaning |
|---|---|---|
| `transmission_weight` | 0 | Opaque (0) to transparent (1). |
| `transmission_color` | (1, 1, 1) | Tint; with `transmission_depth` > 0 it becomes the colour reached at that depth (Beer's law). |
| `transmission_depth` | 0 | Absorption distance. |
| `transmission_dispersion_scale` | 0 | Dispersion strength. |
| `transmission_dispersion_abbe_number` | 20 | Abbe number (lower = more dispersion). |
| `transmission_scatter`, `transmission_scatter_anisotropy` | — | Read, not used yet (absorption only). |

### Subsurface

| Parameter | Default | Meaning |
|---|---|---|
| `subsurface_weight` | 0 | Mix toward subsurface. |
| `subsurface_color` | (0.8, 0.8, 0.8) | Subsurface albedo. |
| `subsurface_radius`, `subsurface_radius_scale`, `subsurface_scatter_anisotropy` | — | The random walk's mean free path per channel, radius × radius scale, in scene units (Standard Surface: `subsurface_radius` × `subsurface_scale`), and its anisotropy. The radius scale is a distance per channel: not converted to the working space as colours are. |

Subsurface is currently rendered as a diffuse lobe with `subsurface_color`.

### Coat

| Parameter | Default | Meaning |
|---|---|---|
| `coat_weight` | 0 | Coverage of the clear coat. |
| `coat_color` | (1, 1, 1) | Absorption tint (view-dependent). |
| `coat_roughness` | 0 | Coat roughness. |
| `coat_roughness_anisotropy` | 0 | Coat anisotropy. |
| `coat_ior` | 1.6 | Coat index of refraction. |
| `coat_darkening` | 1 | Physically motivated darkening of the base under the coat. |

### Fuzz

| Parameter | Default | Meaning |
|---|---|---|
| `fuzz_weight` | 0 | Sheen coverage. |
| `fuzz_color` | (1, 1, 1) | Sheen colour. |
| `fuzz_roughness` | 0.5 | Sheen spread. |

### Thin film

| Parameter | Default | Meaning |
|---|---|---|
| `thin_film_weight` | 0 | Coverage of the film. |
| `thin_film_thickness` | 0.5 | Thickness in micrometres. |
| `thin_film_ior` | 1.4 | Film index of refraction. |

### Emission and geometry

| Parameter | Default | Meaning |
|---|---|---|
| `emission_luminance` | 0 | Emitted luminance in scene units (1 ≈ display white). |
| `emission_color` | (1, 1, 1) | Emission colour. |
| `geometry_opacity` | 1 | Cutout opacity (stochastic). |
| `geometry_thin_walled` | false | Thin shell: transmission passes straight through without refraction. |

## Approximations

These are documented departures from the full physical model:

- Subsurface is a random walk inside the mesh (on by default; `-sss-walk 0`
  or Subsurface Walk off: a diffuse lobe of its colour). Not guided yet.
- Translucent interiors absorb but don't scatter.
- Fuzz uses a Charlie sheen lobe rather than the Zeltner LTC fit.
- Thin-film interference is evaluated at three RGB wavelengths rather than spectrally.
- Without authored tangents the anisotropy direction is arbitrary but consistent.
- With **transmissive shadows** (default), shadow rays pass through glass and cutouts tinted by
  their transmission but without bending, so there are no refractive caustics. With
  `-transmit-shadow 0` they stop at every surface (see [Transmissive shadows](rendering.md#transmissive-shadows)).

## Presets

The GUI's material editor has presets as starting points: Default (OpenPBR), Matte white,
Plastic red, Rubber black, Clay, Gold, Silver, Copper, Aluminium brushed, Chrome, Glass clear,
Glass green, Glass frosted, Diamond (dispersive), Water, Car paint, Lacquered wood, Velvet,
Skin (approx.), Soap bubble and Emitter.

## Editing materials in the GUI

Materials appear in two places:

- **USD stages**: select a prim in the hierarchy; the materials used under it are listed with the
  editor. Edits apply everywhere the material is used.
- **OBJ / STL objects**: each object has its own editor in the object list.

The editor is grouped like the OpenPBR reference: Base, Specular, Transmission, Subsurface,
Coat, Fuzz, Thin film, Emission and Geometry. When a texture or node graph drives a parameter,
the editor lists the binding (for example `base_color ← wood_diff.png (2048×2048)`). The bound
value overrides the slider.

## BSDF sampling

Each lobe is importance-sampled with a method matched to its shape, and a sample picks one lobe
in proportion to its estimated reflectance at the view direction. Every lobe's pdf is then
combined by MIS, in both the OpenPBR stack and the layered closure BSDF.

| Lobe | Sampling |
|---|---|
| Diffuse (EON), translucent | Cosine-weighted hemisphere |
| Specular, metal, coat; closure dielectric-R, conductor, generalized Schlick | **Bounded VNDF** (Eto & Tokuyoshi 2023): visible normals whose reflection would point below the surface are mostly never drawn. Measured 1.1–7× lower variance than standard visible-normal sampling, most on rough lobes, with identical results |
| Refraction (glass, dielectric RT / T) | Visible normals (Heitz 2018), then reflect or refract by Fresnel. Standard VNDF here, since the reflect-or-refract choice is made per microfacet |
| Sheen / fuzz (Charlie) | Cosine-weighted. Half-vector sampling of the Charlie distribution, alone or mixed with cosine sampling, measured noisier: the lobe's grazing peak comes from its visibility term. Exact sampling arrives with the Zeltner LTC sheen model |

## MaterialX closure materials (layered BSDF)

Materials built from MaterialX's physically based closure nodes (pbrlib) are rendered with a
**general layered BSDF** rather than being mapped onto OpenPBR. A `surface` node's BSDF graph,
from a `.mtlx` document or authored in UsdShade as `ND_surface`, compiles into a closure tree.
At each hit the tree is flattened into a list of weighted lobes, and that list is what gets
evaluated and sampled.

| Node | Rendered as |
|---|---|
| `oren_nayar_diffuse_bsdf`, `burley_diffuse_bsdf` | EON diffuse (colour, roughness) |
| `dielectric_bsdf` | Rough dielectric: `scatter_mode` R (reflection), T (transmission) or RT (both, split by Fresnel); `tint`, `ior`, anisotropic `roughness` (GGX α), thin film |
| `conductor_bsdf` | Rough conductor with exact complex-IOR Fresnel (`ior` + `extinction`), thin film |
| `generalized_schlick_bsdf` | Schlick Fresnel between `color0` and `color90` with `exponent` (reflection) |
| `sheen_bsdf` | Charlie sheen |
| `translucent_bsdf` | Diffuse transmission |
| `subsurface_bsdf` | Random walk (`radius`, `anisotropy`), as OpenPBR's subsurface; a diffuse lobe of its colour with the walk off or from inside |
| `chiang_hair_bsdf` | Hair (Chiang 2016, as pbrt): R, TT, TRT and a residual lobe, cuticle tilt, absorption; on curves the fibre's frame and offset across it come from the hit. Roughness per lobe is (longitudinal variance, azimuthal scale), as `chiang_hair_roughness` gives |
| `chiang_hair_roughness`, `chiang_hair_absorption_from_color`, `deon_hair_absorption_from_melanin` | Their formulas (Chiang 2016, d'Eon 2011) |
| `rray_hair` | Rray Hair (below): a library graph of the nodes above |
| `layer(top, base)` | The base is attenuated by the top's directional albedo at the view direction (albedo scaling) |
| `mix(fg, bg, mix)`, `add`, `multiply` | Weighted combinations of whole BSDFs |
| `surface` | `bsdf`, `edf` (`uniform_edf`) as emission, `opacity` as cutout |
| `surface_unlit` | Emission (`emission` × `emission_color`) and opacity |

Every lobe parameter can be driven by a pattern graph, compiled into the same per-hit program
as other shader networks. Lobes with zero weight at a hit (e.g. masked out) are dropped before
any evaluation. Sampling picks lobes by their estimated reflectance and MIS-combines all of them,
and path regularization applies to their microfacet lobes like it does for OpenPBR.

`open_pbr_surface`, `standard_surface` and `UsdPreviewSurface` keep using the OpenPBR model
above.

### Rray Hair

`rray_hair` (`libraries/bxdf/rray_hair.mtlx`) is hair and fur in the way of 3Delight's hair
shader: one physical strand (Chiang 2016) and paths through the groom do the look, with few
controls. Colour: Melanin, Melanin Redness, and a Dye (weight and colour). Look: Specular
Color (the primary highlight: white is physical), Roughness Along and Around, Synthetic
Fiber (no melanin, no cuticle tilt, smoother), Medulla (fur's scattering core). Diffuse: a matte layer by weight (dirt,
dust, stylised looks). Variation per strand: Melanin, Roughness, Dye Hue, White Hair.

It is a nodegraph of standard MaterialX nodes, so it renders wherever that file is
loaded. Per strand it reads two values Rray gives curves, through `geompropvalue`:
`rray:strandV` (root 0 → tip 1) and `rray:strandRandom` (0–1 per curve, the same every
frame while the curves keep their order). Elsewhere they read their defaults, no variation.

Bounces off hair are counted apart, up to `hairBounces` (10): light hair needs many.

**Medulla** (`rray_hair_bsdf`: Chiang's inputs plus `medulla`): the core of a fur fibre,
full of air cells, as Yan 2015's double cylinder, simplified. `medulla` is the core's radius
over the fibre's. Each pass inside crosses the core where its offset is under that radius;
what scatters there (σ = 4 per radius) leaves TT, TRT and the rest for a fifth lobe, broad
(variance 0.6) and even all round, coloured by the cortex it went through. Energy is kept.
Fur looks softer, brighter and less glassy; human hair has little. Not in it: Yan 2017's
scattered profiles, the dark core of a thick fibre seen close, a colour of its own.
Elsewhere `rray_hair_bsdf` is Chiang's (its graph), the medulla left out.

**Hair noise.** Two settings, both on: `softHair` widens hair lobes after the first
bounce (variance at least 0.09, azimuthal scale 0.2), so light through a groom isn't found
by narrow lobes alone (fireflies); the camera's view keeps them as they are. `farHair`
averages each hit across the whole fibre (4 stratified offsets, sampled as their mixture):
a strand thinner than a pixel is seen as that average, so where on it a sample lands no
longer makes noise. Measured on a 12,000-strand blonde test (160×120, 16 spp, against 512):
error 0.153 → 0.068, fireflies 19 → 0, 26 % more time. The far-field image is about 5 %
darker than the near-field one; which is closer is not yet known. Off for close-ups of
thick strands. Per prim: `primvars:rray:softHair` and `primvars:rray:farHair` (bool,
inherited like primvars) win over the settings for that prim's curves.

**Bump maps:** MaterialX `bump` (a height, its `scale`, the `normal` to bump) gives a world
normal for `normal` inputs; `heighttonormal` gives a tangent-space normal for a `normalmap`. The
height is in scene units along the normal; its gradient comes from running the material again
half a pixel's footprint along u and along v (three runs, only for materials with a bump).

**Per-lobe normals:** a lobe whose `normal` input is connected (typically a `normalmap`) gets its
own shading frame. It's evaluated and sampled in that frame, bent just enough toward the
surface normal that the view direction stays above it, so glaze, metal and dust can each carry
their own detail.

Current approximations: Burley and subsurface use the EON lobe; generalized-Schlick
transmission isn't supported yet.

## Converting other shading models

A material's surface is taken from its outputs as a renderer takes them in
USD: Rray's own (`outputs:rray:surface`), then MaterialX's
(`outputs:mtlx:surface`), then the universal `outputs:surface`, then any other
render context. A material with a MaterialX network made over a
UsdPreviewSurface one, at the same path, renders its MaterialX network.

| Source | Mapping |
|---|---|
| **MaterialX OpenPBR Surface** | 1:1. |
| **Autodesk Standard Surface** | `base` → `base_weight`, `metalness` → `base_metalness`, `specular` → `specular_weight`, `specular_IOR` → `specular_ior`, `specular_anisotropy` → `specular_roughness_anisotropy`, `transmission*`, `subsurface*`, `coat*`, `sheen*` → `fuzz*`, `thin_film_thickness` (nm → µm), `emission` × `emission_color`, `opacity`, `thin_walled`. |
| **UsdPreviewSurface** | `diffuseColor` → `base_color`, `metallic` → `base_metalness`, `roughness` → `specular_roughness`, `ior`, `clearcoat` / `clearcoatRoughness` → coat, `emissiveColor` → emission. A constant `opacity` below 1 becomes transmission (glass); a *textured* opacity becomes a cutout (`geometry_opacity`). |
| **OmniPBR** | Diffuse, metallic and roughness constants; emission gated by `enable_emission` and scaled by `emissive_intensity`. |
| `displayColor` (no material) | `base_color`, roughness 0.5. |
