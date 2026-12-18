# Known limitations and roadmap

## Current limitations

| Area | Limitation |
|---|---|
| USD | `.mtlx` references are found in `.usda` root layers only (not binary or nested layers). Most MaterialX standard-library nodes aren't implemented yet. Collection-based material bindings, UsdSkel skinning and NURBS aren't supported. Textures inside `.usdz` archives aren't extracted. |
| Geometry | Subdivision is uniform (no adaptive refinement), UVs refine linearly, no displacement. |
| Subsurface | Random walk inside closed meshes (Chiang 2016's mapping, as Cycles): entered by a rough refraction through the material's specular interface (its IOR and roughness, as Cycles since 4.0), out as a diffuse; its first steps stratified by the path's sampler, its channel chosen by what it carries (spectral MIS). Test scenes: `tests/scenes/sss_slab.usda`, `sss_terminator.usda`. An open mesh or a single sheet shades as diffuse, with a warning. Not guided yet. |
| Curves | Hair: MaterialX `chiang_hair_bsdf` (Chiang 2016), and Rray Hair (`rray_hair`) on it; Rray Hair's medulla is a simplified Yan 2015; other materials shade them as surfaces. No round-tube mode for thick curves. Curve leaves use axis-aligned boxes (split into up to 3 pieces). Oriented bounding boxes, as Embree uses for hair, would traverse faster but build slower; they're planned once load times match other renderers. |
| Materials | Generalized-Schlick transmission isn't supported; transmission scattering is ignored; anisotropy direction doesn't follow UV tangents yet. |
| Ray offsets | Secondary rays start a fixed, scene-scaled distance off the surface (on smooth-shaded meshes, from the smooth surface: see [Rendering](rendering.md#shadow-terminator)). The robust offset of Wächter & Binder 2019 needs hit points reconstructed from barycentrics, planned together. |
| Volumes | Emission lights other things only through bounces (not light-sampled); no inputs from grids or connections, MaterialX volume nodes or motion blur yet. Overlapping volumes are approximated (see [Volumes](volumes.md)). |
| Lights | No mesh or portal lights, RectLight textures or IES profiles. Transmissive shadows ignore refraction; sharp refractive caustics need a dedicated technique (manifold next-event estimation, planned). |
| Camera | Far clipping isn't applied (near is). No lens shapes (bokeh blades) or tilt-shift. |
| Motion blur | Camera, transforms, deforming meshes and curves: not yet `velocities` or animated PointInstancer arrays. Adaptive sampling can stop pixels before thin fast-moving things (hair) reach them, losing part of their blur. Transforms interpolate linearly (large rotations between samples shear slightly). Motion blur is in `rray`; the GUI renders instants. |
| Scene layer | Prims under `over` (undefined) prims are traversed, unlike USD's default. Ptex textures aren't supported. |
| Colour | Textures in a log or LUT colour space are approximated by their primaries (a warning says so). |
| GUI export | Material edits are written for `open_pbr_surface`, `standard_surface` and `UsdPreviewSurface` shaders only (not `.mtlx`-defined or other renderers' shaders). |
| Output | AOVs: no per-lobe direct/indirect split yet, no light groups, no Cryptomatte. No denoising. |
| Rendering | No adaptive sampling yet. |
| GUI | Scene management isn't shared with the headless `Session` yet. |

## Roadmap

Roughly in the order planned:

1. **Subsurface**: Dwivedi-guided walks (faster on skin); the walk is done.
   **Hair**: faster sampling, and its own bounce count (as 3Delight's).
2. **Hair**: the microfacet hair model (Huang et al. 2022, elliptical
   fibres) beside Chiang's.
3. **More AOVs** (the standard set is done): direct/indirect per lobe, light
   groups, Cryptomatte, motion vectors; `rray` frame ranges.
4. **Denoising** with Intel Open Image Denoise, using the albedo and normal AOVs.
5. **Anisotropy along UV tangents** (bump maps and depth of field are done).
6. **Adaptive rendering** (progressive passes are done), with Z++ temporal sample ordering across passes.
6. **Motion blur, remaining**: `velocities`, animated PointInstancer arrays, deforming curves.
7. **Displacement** on top of subdivision.
8. **Incremental edits through the scene layer**: material edits recompiling one network
   (parked), streaming meshes out of the scene layer to lower peak memory; GUI on the shared
   `Session`.
9. **More lights**: textured rect lights, IES profiles, mesh lights (light linking is done).
