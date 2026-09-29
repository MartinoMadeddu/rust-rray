# Known limitations and roadmap

## Current limitations

| Area | Limitation |
|---|---|
| USD | `.mtlx` references are found in `.usda` root layers only (not binary or nested layers). Most MaterialX standard-library nodes aren't implemented yet. Collection-based material bindings, UsdSkel skinning, NURBS, volumes and RenderProduct/RenderVar aren't supported. Textures inside `.usdz` archives aren't extracted. |
| Geometry | Subdivision is uniform (no adaptive refinement), UVs refine linearly, no displacement. |
| Curves | Shaded with OpenPBR; no hair BSDF yet. No round-tube mode for thick curves. Curve leaves use axis-aligned boxes (split into up to 3 pieces). Oriented bounding boxes, as Embree uses for hair, would traverse faster but build slower; they're planned once load times match other renderers. |
| Materials | MaterialX closure materials ignore per-lobe normal inputs (until normal mapping) and generalized-Schlick transmission; subsurface renders as diffuse; transmission scattering is ignored; no normal or bump maps; anisotropy direction is arbitrary without tangents. |
| Ray offsets | Secondary rays start a fixed, scene-scaled distance off the surface. The robust offset of Wächter & Binder 2019 needs hit points reconstructed from barycentrics, planned together. |
| Lights | No mesh or portal lights, RectLight textures, IES profiles or light linking. Shadow rays treat glass as opaque. |
| Camera | No depth of field or motion blur; clipping range isn't applied. |
| Output | Beauty only: no AOVs, no denoising. |
| Rendering | Single-pass: no progressive or adaptive sampling yet. |
| GUI | Scene management isn't shared with the headless `Session` yet. |

## Roadmap

Roughly in the order planned:

1. **Hair BSDF**: Chiang et al. 2016 (R, TT, TRT lobes), mapped from MaterialX
   `chiang_hair_bsdf`.
2. **AOVs and render outputs**: albedo, normal, depth, diffuse/specular, light groups;
   multi-layer EXR; USD RenderProduct / RenderVar; `rray` frame ranges.
3. **Denoising** with Intel Open Image Denoise, using the albedo and normal AOVs.
4. **Normal and bump maps**, with tangent frames from UVs.
5. **Progressive and adaptive rendering**, with Z++ temporal sample ordering across passes.
6. **Displacement** on top of subdivision, then **motion blur**.
7. **GUI on the shared `Session`**, then **incremental sync** for fast animation scrubbing.
8. **More lights**: textured rect lights, IES profiles, mesh lights, light linking.
