# Rendering and output

## The integrator

Full renders use a **unidirectional path tracer**:

- **Next-event estimation** at every hit: one or more local lights chosen through the
  [light BVH](lights.md#choosing-a-light-the-light-bvh), every distant light, and environment
  samples.
- **Multiple importance sampling** combines light sampling with BSDF sampling: the power
  heuristic for lights; for the environment, power or balance chosen per map (see
  [Environment MIS compensation](#environment-mis-compensation)). The environment is sampled
  from an **MIS-compensated** distribution.
- **BSDF sampling** of the OpenPBR lobe stack to continue the path; lobes are picked by estimated
  albedo and MIS-combined.
- **Russian roulette** from the **third** bounce: a path whose throughput (corrected for
  refraction) has dropped below 1 survives with probability equal to that throughput, but never
  less than 5 %, so surviving paths are boosted at most 20× (still unbiased; avoids rare,
  extreme samples). Paths with throughput ≥ 1 always continue. Starting at the second bounce,
  as PBRT-v4 does, was ~10 % faster but measured up to 1.7× more noise on indirect-lit surfaces
  (a cyc lit mostly by bounce light), a poor trade. Paths with throughput ≥ 1 always
  continue, and the throughput is corrected for refraction (radiance scales by 1/η² across a
  refraction), so paths inside glass don't die early. `-legacy-rr` restores the previous rule
  for comparisons. **Max bounces** / `-max-depth` caps path length.
  At the last vertex the BSDF is still sampled and that one ray traced, collecting only what it
  sees directly (environment, area lights, emission). That completes the MIS of the vertex's
  light sampling, whose weights expect a BSDF-sampled partner. `-max-depth 0` therefore gives
  complete direct lighting.
- **Media**: glass interiors absorb by Beer's law; dispersive materials lock a path to one RGB
  channel.
- **Path regularization** and an **indirect firefly clamp** keep caustic paths from turning into
  fireflies (see [Noise reduction](#noise-reduction)).

The **viewport** integrator (GUI Viewport mode, and interaction previews) is much cheaper. It
uses one camera ray, direct light from light centres with optional shadows, the prefiltered
irradiance map plus one blurred mirror lookup for the environment, and straight-through glass.
Materials use the same OpenPBR model reduced to diffuse / specular / transmission terms, so
colours match.

## Noise reduction

Three techniques target the noise that remains at moderate sample counts. They're applied in
the full path tracer (not the viewport integrator).

### Environment MIS compensation

The environment's sampling distribution is built from `max(L − L̄, 0)` rather than from `L`,
where `L̄` is the map's average over the sphere (Karlík et al. 2019, *MIS Compensation*). Light
sampling then concentrates on the parts brighter than average (windows, lamps, the sun). The
flat remainder, which cosine / BSDF sampling already handles well, is left to BSDF sampling
through MIS.

This is **unbiased**: every direction stays reachable, because BSDF sampling covers what
the light distribution no longer samples. In tests with one light and one BSDF sample on a diffuse
surface, variance fell 6× (a large soft light) to 28× (a small bright sun), and about 200× for a
sun-and-sky map in a later test.

**Heuristic per map.** Which MIS heuristic works best with compensation depends on how
concentrated the light is. Measured variance, power ÷ balance: studio softboxes 0.13, sun and
sky 0.90, interior windows 1.01, overcast 1.95. rray measures, when the map loads, how much of
the sphere is brighter than average. Under 15 % (peaky: sun, studio lights, windows) it uses the
**power heuristic**, otherwise (broad, overcast) the **balance heuristic**. Both sides of the MIS
pair use the same choice, so it stays unbiased. A near-constant map, with nothing above its
average, falls back to plain luminance sampling.

**Verification.** Both MIS pairs (local lights, environment) use the same pdfs, sample counts and
heuristic on the light-sampling and BSDF-hit sides; the BSDF pdf is the full lobe mixture of the
BSDF actually sampled (including regularization and caustics-off changes). The environment
estimator was checked numerically against the exact integral for several map types (within
±0.06 %). Full MIS weight is used only where BSDF sampling can't deliver the light: delta lights,
light samples whose shadow ray crossed a *refractive* surface, and bounce rays leaving a surface
that skipped light sampling. Shadow rays through pure cut-outs keep normal MIS, since bounce
rays pass through cut-outs too.

### Transmissive shadows

Refractive surfaces (glass, water, eyes' cornea and aqueous) and cut-outs would otherwise block
shadow rays completely: anything behind or inside them gets no direct light, only what bounce rays
happen to find by refracting all the way out to a light, which is both too dark and speckled. With
**Transmissive shadows** (on by default), rray handles them the way Arnold and Karma do with
caustics off:

- **Shadow rays pass through** every surface whose material transmits light (OpenPBR transmission,
  closure materials with transmissive lobes, cutout opacity, including texture-driven ones),
  multiplied at each crossing by its transmission tint × (1 − Fresnel) and by (1 − opacity) for
  cut-outs. Refraction is ignored (the shadow ray doesn't bend), and the first opaque surface
  blocks. Shadow rays with nothing in the way keep the fast any-hit test.
- **No double counting:** once a path has bounced off a diffuse or rough surface, the shadow rays
  already deliver the light that would reach it through glass, so the path doesn't collect that
  light again:
  - transmissive surfaces it then reaches don't sample lights (this is also what keeps path
    regularization's soft caustics from stacking on top of the transmissive shadow);
  - area lights it reaches *through* them aren't added.

  Area-light samples that crossed a transmissive surface, and bounce rays leaving a surface that
  skipped light sampling, take full weight (no MIS split), so no light is lost. Emissive
  surfaces behind glass still show, since shadow rays don't sample them.
- **The environment through glass is split by MIS**, as it is in the open: its shadow rays
  through glass and the bounce rays that pass through it to the sky share it, the bounce ray
  weighted by the surface it left before the glass. Environment sampling is compensated (it
  samples what is brighter than the map's average, leaving the rest to bounce rays), so shadow
  rays alone would miss every part of the HDRI dimmer than its average: an eye lit from the dim
  side of an HDRI, its key light behind the head, had a black iris. The last ray of a path goes
  on through glass straight, tinted as the shadow rays are, so its share isn't lost at the
  bounce limit.
- **Fresnel at each crossing** is the entry-side value at the shadow ray's angle. The shadow ray
  doesn't bend, so using glass→air Fresnel where it leaves would fake total internal reflection
  over most of a ball or torus. By Fresnel reciprocity, real light leaves with the same
  transmittance it entered with, so a solid object transmits (1 − F)²: bright in the middle,
  darkening smoothly to the rim. Transmission colour applies at every crossing, as it does for
  camera rays through the object.

**Per object:** `primvars:rray:opaque` (int or bool, inherited down the hierarchy like any
primvar; Arnold's `primvars:arnold:opaque` is read as a fallback) overrides the setting for that
object: `1` = always blocks shadow rays (solid shadows even if it's glass), `0` = transmissive
shadows even when the setting is off. Unauthored objects follow the setting. Objects inside
native instances use the prototype's own attributes.

The trade-off is that **refractive caustics are off**: the glass ball casts a lighter, tinted
shadow instead of a focused caustic, and the light reaching an iris arrives straight rather than
refracted. Turn the setting off (**Transmissive shadows** / `-transmit-shadow 0`) for the previous
behaviour, where shadow rays stop at every surface and soft caustics come from path
regularization. Sharp, correct caustics need a dedicated technique such as manifold next-event
estimation (Hanika et al. 2015), which is planned.

### Path regularization

Paths that bounce off a diffuse or rough surface and then hit a near-specular one are hard to
sample. They show up as isolated bright sparkles, the classic caustic fireflies. After the first
non-specular bounce, rray therefore roughens near-specular lobes (PBRT-v4 §13.4.1): GGX α = r²
below 0.3 is doubled and clamped to [0.1, 0.3], for specular and coat roughness.

It's **biased**: reflections seen through a diffuse bounce look slightly blurrier. Direct
reflections, and chains of specular bounces from the camera (glass, mirrors), are unchanged.

**Caustics off when it's off (the default).** After a diffuse bounce, smooth
*reflection* lobes (specular, coat, metal, and closure dielectric-R / conductor / Schlick lobes
with GGX α < 0.3) are dropped from the BSDF, as Arnold does with caustics off. A floor next to a
glazed teapot otherwise occasionally finds a bright light through the glaze's mirror-like
reflection, which shows up as sparse coloured fireflies. Transmission and rough lobes are kept,
and some indirect light that smooth objects reflect onto diffuse surfaces is lost, the usual
trade with caustics off. Only a diffuse bounce counts: after a glossy one (a polished metal seeing
itself, a rough mirror) smooth reflections are followed, or a metal's interreflections go black.

**On:** those lobes are roughened instead, so reflective and refractive caustics become soft,
renderable light. In practice it's the switch for **soft caustics**: with it on, light
focused through glass onto diffuse surfaces becomes renderable (blurred), which plain path tracing
can't find from a sun or small light. That only applies to objects whose shadows *aren't*
transmissive; through transmissive surfaces the shadow rays already carry that light and caustics
stay off. So for a solid glass object under a sun, `primvars:rray:opaque = 1` plus path
regularization gives a dark shadow with a soft caustic, closest to reality, while windows and eyes
keep transmissive shadows. **Path regularization** in the GUI; `-path-regularisation` in `rray`.

### Indirect clamp

Light arriving after **at least one bounce** (at shading vertex ≥ 1; light found by a BSDF ray
counts toward the vertex it left) is clamped to **Indirect clamp** / `-clamp`
(default 20; 0 = off), per contribution, before it's accumulated. Direct lighting, emission seen
by the camera and highlights are never clamped. The previous clamp applied to whole camera
samples, which also dimmed legitimate direct highlights. Clamping is biased (energy is lost in
the brightest indirect paths), so keep the value well above the scene's normal brightness.

### Shading normal consistency

Smooth (interpolated) shading normals don't match the actual triangle, and at grazing angles the
difference lets light through surfaces. A light direction can be "above" the shading normal
yet below the real surface; its shadow ray then starts on the wrong side and can leak through
thin parts of the model, showing up as bright speckles in shadowed areas. Two corrections apply
to every non-curve hit (they're exact, not approximations):

- **Consistency** (Veach 1997, §5.3): a light sample or BSDF sample counts only if its direction
  is on the same side of the shading and the geometric normal. Failing light samples are
  skipped, and a failing BSDF sample ends the path.
- **Shading normal adaptation** (Keller et al. 2017, *The Iray Light Transport Simulation and
  Rendering System*): when the view direction is almost tangent to the shading normal, or its
  mirror reflection would point below the real surface, the shading normal is bent toward the
  geometric normal by the smallest amount (found by bisection) that makes both valid.

Curves are exempt: their rounded ribbon normal is deliberately tilted away from the ribbon.

### Profiling

To find where render time goes, profile a release build with debug symbols, e.g. with
[samply](https://github.com/mstange/samply) (macOS and Linux):

```sh
CARGO_PROFILE_RELEASE_DEBUG=true cargo build --release -p rray
samply record ./target/release/rray scene.usda -spp 16 -o /tmp/p.exr
```

### Measuring noise

To judge a change, compare against a high-sample reference rather than by eye:

```sh
rray scene.usda -spp 4096 -o ref.exr                   # reference, once
rray scene.usda -spp 64 -o test.exr -compare ref.exr   # error vs reference
rray -diff a.exr ref.exr                               # compare two existing images
```

**Use EXRs for noise.** EXR values are linear light, which is what noise measurements need.
PNG / JPEG files hold *display* values: through a display view (sRGB or ACES) and exposure.
Comparisons handle both, but never mix them:

- `-compare ref.png` compares in display space: the render is encoded exactly as `rray` writes PNGs
  (through the same display view, `-view`), then compared with the PNG's stored values. Use the
  view the reference was saved with.
- `-diff a.png b.png` compares the two PNGs' displayed values.
- `-diff a.exr b.png` is refused: light and displayed brightness aren't comparable, and tone
  mapping isn't reliably invertible.

Display-space results are flagged with a note. Their means are of displayed values (an sRGB
display value of about 0.41 corresponds to about 0.15 in linear light), so don't compare them
with linear means.

| Metric | Meaning |
|---|---|
| RMSE | Root-mean-square error (linear RGB). |
| relMSE | Mean of (a − b)² / (b² + 0.01): relative error, robust for HDR values; the usual metric in rendering papers. |
| relMSE × time | Error at equal cost: compare settings by this, lower is better. |
| mean | Average value of the render and the reference; a mismatch reveals bias. |

## Sampling

Every random decision in a path draws from a **fixed sampler dimension**: camera jitter, then per
bounce the lobe choice, BSDF direction, refraction choice, dispersion channel, cutout, Russian
roulette, and each light and environment sample. Branching can't shift the sequence.

| Sampler | Description |
|---|---|
| **Z-Sobol** | Z sampling (Ahmed & Wonka 2020) as in pbrt-v4's `ZSobolSampler`: pixels in Morton order with per-digit random permutations index an Owen-scrambled Sobol sequence. Lower error at the same sample count, spread as fine blue-noise grain. Each 2D decision is well stratified, but separate decisions are combined at random ("padded"). |
| **Z-Sobol 4D** (default) | The same Z ordering, but the decisions of one bounce (lobe choice, 2D direction, refraction choice) and of one light sample (light pick, 2D position) come from **one 4D Owen-scrambled Sobol point**, so they're stratified jointly (4D padding as in Burley 2020, *Practical Hash-based Owen Scrambling*). Directions use Sobol dimensions 0–1, the best 2D projection. |
| **Random** | Independent samples: the baseline, for comparison. |

On a test integrand shaped like one bounce (a lobe choice between a glossy and a diffuse lobe, a
Fresnel refraction split), Z-Sobol 4D gave 23 % (16 spp), 38 % (64 spp) and 58 % (256 spp) lower
RMSE than Z-Sobol. In real renders it looks the same or cleaner and renders faster, so it's the
default. Measure with [`-compare`](#measuring-noise) and switch per scene (**Sampler** / `-sampler`).

## Pixel filtering

A pixel's value is reconstructed from its samples with a **pixel filter**:

| Filter | Default width | Character |
|---|---|---|
| **Box** (default) | 1 px | Each sample counts only for the pixel it lands in, with equal weight. Sharpest, but thin features (hair, distant edges, fine texture) alias and shimmer more. At width 1 it's exactly the previous behaviour. |
| **Mitchell** (B = C = ⅓) | 4 px | Samples up to 2 px away contribute, weighted by the Mitchell–Netravali cubic. Smoother edges and subpixel detail with slight sharpening; a faint ring (and small negative values in the EXR) can appear next to very high-contrast edges. |

Width is the filter's full width in pixels. **Pixel filter** in the GUI; `-filter` / `-filter-width`
in `rray`.

Filters are applied by **filter importance sampling** (Ernst et al. 2006, as in PBRT-v4). Instead
of splatting each sample into every pixel the filter covers, each pixel draws its sample
positions from the filter's shape and weights them by its sign (about 3% of Mitchell's samples
fall in the negative lobe). The pixel is the weighted mean of its own samples, so the image
matches a splatted one, but samples never touch other pixels. Buckets, the Z-Sobol sampler and
future adaptive sampling are unaffected. Filtering costs no extra rays. Single-sample
interaction previews and the diagnostic modes (normals, heatmaps) always use a 1-px box.

## Buckets

Full renders are split into buckets (16–128 px, default 32) rendered in a **square spiral from
the centre**. Finished buckets appear immediately; active ones are outlined in orange;
unfinished areas show the last preview scaled up. Interaction previews render by scanline.
`rray:bucketOrder` `random`: buckets in a shuffled order (the same each
time) instead, so a pass cut short by a change is spread over the frame.

## Progressive passes

A job with `progressive` set (and a `buckets` image) renders the whole frame in **passes**
instead: 1 sample per pixel, then up to 2, 4, 8, … and the settings' samples last
(`render::pass_targets`). Each pass goes through the same spiral buckets from the centre; a
bucket adds its samples to its pixels' sums and resolves them into the shared buffer as it
finishes, so a noisy frame fills in from the centre and clears pass by pass; `progress` counts
the passes done, and moving the generation cancels between buckets. The **Progressive** setting
(`rray:progressive`, on; the GUI's checkbox) is read by interactive callers: the GUI's final
renders and XMS | Imago's interactive ones. The samples are the same as a
bucket render's (Z-Sobol indices 0..spp per pixel, powers of two staying well spread at every
pass), so the last pass gives the same image, summed in another order. `rray` writes a file,
so renders in buckets.

## Subsurface

A random walk (as Arnold's and Cycles'): at a hit with subsurface, by its
share, the path goes into the mesh (a cosine about the inward normal),
takes exponential steps (one channel picked, all three weighed: spectral
MIS) and Henyey-Greenstein turns (`anisotropy`) until it crosses the same
object's surface, then goes on from there as a white diffuse surface. The
medium comes from colour (the albedo after many bounces) and radius (the
mean free path) by Chiang, Kutz & Burley 2016's mapping, the colour first
remapped for the way in: the mapping assumes light going in diffusely, and
Rray refracts it in through the surface's IOR (as Cycles since 4.0), deeper,
so it lost 10 to 13% at skin's colours (green and blue most: skin went
orange, and blurred less than Arnold's). The remap is measured: walks in a
flat medium per colour and IOR (1 to 2), read backwards. Checked: a
skin-coloured ball comes out as the same ball shaded diffuse within 2% per
channel (it was 7, 11 and 12% darker in red, green and blue). The walk
starts on the surface: its first step from the way in counted from there
(it started a scene-sized step under it, up to a whole scattering distance
at small radii, which lost blue most: a warm tilt). Checked: at a 0.001
radius in a big scene, within 0.3%. A walk that finds
no way out (an open mesh, a single sheet) shades as the diffuse lobe it
was, counted: `rray` and Imago warn. `rray:subsurfaceWalk` / `-sss-walk 0`:
off, the diffuse lobe (faster, flatter). Checked: a white ball under a white
dome stays at 1; thick grey at 0.5 comes out at 0.52.

The walk is guided as Cycles' is (Dwivedi sampling: Křivánek & d'Eon 2014;
Meng, Hanika & Dachsbacher 2016): after its first step, half of the turns
(less with anisotropy) head back towards the surface it came in by, or, when
the first step's ray found a far side near, towards that one, with steps
stretched along them; each step weighed by every way it could have been
taken, so the result is the same (checked: a skin-like ball within 4% per
channel, with and without). On skin it is visibly cleaner; on Rray's simple
test balls it measured about the same. `rray:subsurfaceGuiding` /
`-sss-guiding 0` turns it off, to compare.

## Shadow terminator

A smooth-shaded low-poly mesh (vertex normals) used to light each face whole or
not at all along its shadow edge: light above the smooth normal but below the
flat face was refused (Veach's consistency test), and its shadow ray, from the
flat face, hit the next face. Now, as Arnold and Cycles: such light counts,
and rays leaving the front start from the smooth surface the vertex normals
imply (Hanika 2021, "Hacking the shadow terminator", Ray Tracing Gems II), so
the edge is the round shape's (`tests/terminator.rs`). Other surfaces keep the
strict test.

## AOVs

Asked for by `-aov`, the stage's RenderVars, or `RenderSettings::aovs`;
none asked, the render is as before, bit for bit.

A path is classified at the **first surface** the camera sees, as Arnold
does. The lobe it leaves through picks its shading AOV; light reaching that
surface with no bounce between is **direct**, the rest **indirect**.

| AOV | What |
|---|---|
| `diffuse` | Diffuse and diffuse-translucent lobes |
| `specular` | Metal, dielectric and Schlick reflection |
| `transmission` | Refraction |
| `sss` | Subsurface (a diffuse lobe until random walk exists) |
| `coat` | The coat: OpenPBR's, or a MaterialX layer over other layers |
| `sheen` | OpenPBR fuzz, MaterialX sheen |
| `direct`, `indirect` | All lobes, by bounce |
| `emission` | Emissive surfaces and lights the camera sees |
| `background` | The dome or sky the camera sees |
| `diffuse_albedo` | The diffuse lobe's colour, unlit |
| `light_groups` | One AOV per light group, named after it: a light's `rray:lightGroup`, `primvars:arnold:aov` or `karma:light:lpetag`, else the light's own name (the dome's too, the camera's view of it included; `default` for the default sun and sky); and `emission`, the emissive surfaces'. They add up to the beauty (`tests/light_groups.rs`). A name another AOV has gets `_group` |
| `hair_combined` | Hair's light, all its lobes (R in `specular`, TT in `transmission`, TRT and the rest in `diffuse` too): the beauty minus it, the hair's shading gone |
| `P`, `N` | World position, shading normal (after bump) |
| `restP` | The `rest`, `restP` or `Pref` primvar |
| `Z` | Depth along the camera's axis, the nearest sample; 1e30 where nothing |

The shading AOVs add up to `direct` + `indirect`; those plus `emission` and
`background` add up to the beauty (`tests/aovs.rs` checks it). Light
sampling at the first surface is split by lobe exactly; a bounce off it by
how each lobe shares the BSDF in that direction. Light AOVs are filtered as
the beauty is; with a filter whose weights cancel out (Mitchell at very few
samples) a pixel may be off by a little. A render into a `ProgressImage`
(rray-gui, Imago) fills its `aovs` bucket by bucket, every pass, as the
beauty, and lists the rectangles changed (`take_aov_rects`).

### Light path expressions

An LPE AOV is the light that reached the camera along the paths its
expression matches, as OSL, Arnold and Karma write them. Asked for by a
RenderVar of `sourceType` `lpe` (named as the var, its `sourceName` the
expression), `-lpe name=expr`, or `RenderSettings::lpes`; up to 16. One
that does not read is left out and said in the settings log.

A path is a string of events from the camera to the light. An event is
`<type scattering 'label'>`:

- type: `C` camera, `R` reflection, `T` transmission, `L` a light (the dome
  once the path has bounced), `O` an emissive surface, `B` the background
  (the dome or sky the camera sees directly)
- scattering: `D` diffuse, `S` specular or glossy (`G` read as `S`)
- label: `'coat'`, `'sheen'`, `'sss'` on those lobes; a light's group

Rray's lobes: diffuse `<RD>`, specular `<RS>`, coat `<RS'coat'>`, sheen
`<RS'sheen'>`, transmission `<TS>`, subsurface `<TD'sss'>` (the walk is
one event). A light's group is its `rray:lightGroup`,
`primvars:arnold:aov` or `karma:light:lpetag`, else the light's own name
(`default`: the default sun and sky).

In an expression: `.` any event, a letter any event of that type or
scattering, `'label'` any event with that label, `<…>` an event by its
parts (`.` for any), `[…]` any of the events in it, `[^…]` any other, and
`*`, `+`, `?`, `{n}`, `{n,m}`, `|`, `(…)`.

| Expression | What |
|---|---|
| `C<RD>.*` | `diffuse` |
| `C<RS[^'coat''sheen']>.*` | `specular` |
| `C<RS'coat'>.*` | `coat` |
| `C<TD>.*` | `sss` |
| `C.[LO]`, `C..+[LO]` | `direct`, `indirect` |
| `C[LO]`, `CB` | `emission`, `background` |
| `C<RD>L` | Diffuse lit directly |
| `C.*<L.'key'>` | Light group `key` |

Each expression is compiled to a small automaton over the events a render
can produce. A path carries, per expression, how its light splits among
the automaton's states, split exactly by each lobe's share at every bounce
(light sampling by lobe and light group), so the expressions above match
their AOVs per pixel and the groups add up to the beauty (`tests/lpe.rs`).
With none asked, nothing is done for them. Beyond 32 light groups, the
rest count as the 32nd.

## Ray differentials

Each camera ray carries a **ray differential** (Igehy 1999): how its origin and direction change
per pixel step in x and y. At a hit, the offset rays are intersected with the surface's tangent
plane, giving the exact pixel footprint `dPdx`/`dPdy`. That's solved against ∂P/∂u,v for the UV
derivatives, and against the triangle's edges for the normal derivatives `dNdx`/`dNdy` (from the
smooth vertex normals, so meshes without UVs work too).

- **Footprint width:** differentials span **one pixel** by default (**Texture footprint** /
  `-texture-footprint`, in pixels), as production renderers do. PBRT instead shrinks them by
  1/√spp, which reads much finer mip levels at high sample counts. With large or UDIM textures
  that can make a render roughly twice as slow for little visible gain, so it's opt-in: lower the
  footprint (e.g. 0.25) for extra texture sharpness. The pixel filter's sample offsets don't
  affect the differential.
- **Specular bounces:** differentials are carried exactly through mirror reflection and
  refraction (PBRT-v3's formulas). The relative IOR is recovered from the refracted direction
  itself (Snell's law), so any BSDF works. Cutout pass-throughs keep them too.
- **Non-specular bounces:** the differential is dropped and the **ray cone** takes over. It
  widens with distance and with each rough bounce and gives an isotropic footprint. PBRT-v4 and
  Cycles similarly stop tracking exact differentials after rough bounces, where they
  would spread too fast to mean anything.
- **Fallbacks:** curves, spheres, grazing tangent-plane hits and degenerate UVs use the cone (a
  zero footprint would otherwise select the finest mip level).

The derivatives are part of the [shading point](architecture.md#shading-points-and-path-state)
(`dPdx`, `dPdy`, `dNdx`, `dNdy`, `dudx` … `dvdy`, plus `diff_exact`), and shading programs can
read the UV derivatives. The viewport integrator uses cones only.

## Linear output and the viewer transform

The renderer works and outputs in **linear, scene-referred** RGB. Alpha is camera-ray coverage
(0 where the camera sees only the environment).

Display is a separate step:

| Output | What you get |
|---|---|
| EXR (`rray` or **Save image…**) | The linear render, half-float RGBA, never tone mapped. |
| PNG / TIFF / JPEG from `rray` | The linear render through the display view (`-view`; ACES 2.0 SDR Rec.709 by default when baked, else plain sRGB). |
| PNG / JPEG from the GUI | What the viewer shows: the current view and exposure. |
| The GUI view | The viewer transform applied to the linear image. Changing it never re-renders. |

With the **Raw** view, linear values look dark and contrasty. That's expected, and a quick check
that nothing is baking a curve into the render.

**Working space.** Rendering happens in **ACEScg** (default) or linear Rec.709
(`-working-space lin_rec709`, or *Working space* in the GUI). Textures are converted into it at
load by their colour space (colour textures only, data never), and the HDRI (by its colour space
through the OCIO config, see [Textures](textures.md#color-spaces): Auto, a float HDRI is the
rendering space). Colour values authored in the scene (material and MaterialX constants, colour
primvars such as `displayColor`, light and dome colours) are taken as the working space already,
as Arnold takes them: an ACEScg scene's (0.8, 0.55, 0.45) is that in ACEScg. A MaterialX input
with its own `colorspace` is converted from it. Colours Rray works out itself in linear Rec.709
(colour temperature, the procedural sky) are converted. The subsurface radius is a distance
per channel and never converted. EXRs are written in the working space and
tagged with its chromaticities, and the views convert from it. Demo-scene and OBJ / STL materials
and the built-in procedural sky (used without an HDRI) are converted too.

**Display views.** Besides sRGB and Raw, rray offers ACES views (ACES 2.0 and 1.0 SDR, sRGB and
Rec.709 displays) baked from OpenColorIO into `.cube` LUTs (an ACEScct shaper and a 3D table,
applied with tetrahedral interpolation), so they match OCIO-based tools to LUT precision without
linking OCIO. Bake them once with `tools/bake_aces_luts.py` (see `color/README.md`).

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
Load timing: open stage … s · translate … s (attribute reads … s, meshes … s read + … s
built in parallel, curves read … s + expand … s) · BLAS builds … s wall (…) · import total … s
```

| Phase | What it covers |
|---|---|
| open stage | `openusd` parsing the files and composing layers |
| translate | the prim walk plus parallel mesh building. *Attribute reads* is the time spent in `openusd` returning values (decoding arrays). *Meshes read* is the walk's share of mesh work (reading attributes, subsets, placement); *built in parallel* is subdivision, normals, triangulation and part building, run on all threads in chunks of ~256 MB of raw data. *Curves* are split into reading / converting attributes and expanding vertices (parallel) |
| BLAS builds | building every chunk and prototype (in parallel): primitive generation and BVH, summed, plus the largest BLAS on its own |

A second line profiles the BVH builder on the largest BLAS: which path it took (binned SAH, or
the hybrid Morton + SAH builder for BLASes over 2 M primitives), and for the hybrid, the time to
Morton-sort, to build the clusters with SAH, and to build the SAH tree over the clusters, plus the
tree depth. See [Architecture › BVH construction](architecture.md#bvh-construction).

The GUI adds the rest of the chain once the first image appears:

```text
First pixel 17.9 s after Open: import 15.4 s → apply on UI thread 0.3 s → scene build done at 16.6 s → first frame 1.3 s
```

## Motion blur

Motion blur is on when the render has a **shutter interval**: the render camera's
`shutter:open` / `shutter:close` (offsets from the frame, e.g. 0 and 0.5, or −0.25 and 0.25), or
`rray -shutter OPEN CLOSE`. The render camera is the one `-camera` names, else the RenderSettings
camera, else the stage's camera when it has only one. RenderSettings' `disableMotionBlur` or
`rray:motionBlur` 0 turn it off (no time samples read). Each camera path then gets its own time within the shutter (a
dedicated sampler dimension), and everything it hits is seen at that time. `-no-motion-blur`
renders an instant.

Supported: **camera motion** (the camera's transform between shutter open and close) and
**transform motion**: moving prims, native instances, and PointInstancers whose prim moves
(every point moves with it), including motion inherited from animated parents. Transforms are
interpolated linearly between the samples inside the shutter (component-wise, as USD
interpolates resolved matrices), so large rotations between two samples shear slightly; more
samples give smoother arcs. **Deforming meshes** (animated `points`, subdivision surfaces
included) blur too: their vertices and normals are interpolated at each ray's time. So do
**deforming curves** (hair, fur: animated `points` on BasisCurves, every basis): their control
vertices are interpolated at each ray's time, widths, normals and UVs kept as at shutter open.
Not yet: PointInstancers whose positions / orientations are themselves animated, `velocities`,
and deforming points. Thin things moving fast (hair, a wire) are in few of a pixel's samples:
adaptive sampling can stop such a pixel before it sees them, losing part of the blur, so render
motion-blurred hair with **Adaptive** off or a higher minimum. A static scene, or
any render without a shutter, is bit-identical to before: the time dimension is only drawn when
motion blur is on.

Time samples follow USD's rules: values are interpolated between samples and **held** outside
them, never extrapolated. A shutter reaching before the first sample (or after the last) sees
the object still there, so for centred shutters the animation needs samples on both sides of
the frame.

`tests/scenes/motion_camera.usda` is a small test: three spheres and a camera moving sideways at
constant speed (samples at frames 0–3), rendered at frame 1 with a 0–0.5 shutter; try
`-shutter -0.5 0.5` for a centred blur twice as long. `tests/scenes/motion_objects.usda` has a
static camera and moving things: a sliding sphere, a spinning cube, a rising native instance and
a PointInstancer moving towards the camera. `tests/scenes/motion_deform.usda` has a rippling
subdivision surface (animated points) next to a static sphere.

