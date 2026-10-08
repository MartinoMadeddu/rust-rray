# The GUI

`rray-gui` is the interactive front end. It uses the same renderer as the
[`rray` command line](cli.md), plus a fast viewport integrator for interaction.

```sh
cargo run --release -p rray-gui
```

The window has three areas:

| Area | Contents |
|---|---|
| **Left panel** | The scene: loading files, import options, the USD stage hierarchy and properties, the object list for OBJ/STL files. |
| **Centre** | The image, with a status bar underneath. |
| **Right panel** | Viewport/Render mode, output size, render settings, lighting, viewer, camera and output. |

## Navigating

| Action | Result |
|---|---|
| Left-drag | Orbit around the target |
| Right- or middle-drag | Pan |
| Mouse wheel | Zoom (dolly) |
| Double-click | Frame the whole scene |

The GUI camera is an orbit controller. To look through a USD camera, select the camera prim in
the hierarchy and click **View through**, or use **View** in the stage's camera list. Renders from
`rray` always use the USD camera exactly (see [USD support › Cameras](usd.md#cameras)).

## Viewport and Render modes

The buttons at the top of the right panel switch between two integrators:

| Mode | What it does |
|---|---|
| **Viewport** | Fast, interactive shading: one camera ray per pixel, direct light from light centres with optional shadows, environment from a prefiltered map. No secondary bounces or noise-driven sampling. |
| **Render** | The full path tracer with the render settings below. Clicking **Render** again restarts the render. |

In both modes, moving the camera shows a low-resolution preview immediately. The full-quality
image renders in [spiral buckets](rendering.md#buckets) from the centre once you stop, with
active buckets outlined in orange.

Viewport options, shown in Viewport mode:

- **Shadows**: one shadow ray per light (off is faster).
- **Textures**: load and show textures (off by default; see
  [deferred loading](textures.md#deferred-loading)). Render mode always uses textures.
- **AA samples**: antialiasing samples once the view settles.

## Output size

| Button | Behaviour |
|---|---|
| **Resolution** | Render at a fixed pixel size (default 1280 × 720), letterboxed in the view and never enlarged past 1:1. Type a size, pick from **Presets**, or swap width and height with ⇄. Resizing the window doesn't re-render. |
| **Free mode** | Follow the view panel's size, scaled by **Resolution scale** (in Camera & output). |

## Display menu

The **Display** menu at the top-centre of the framebuffer switches between the **Beauty** render
and quick diagnostic views of the closest hit:

| View | Shows |
|---|---|
| **P** | world-space position |
| **N** | shading normal, before normal maps (mapped to colour as N·½ + ½) |
| **UV** | texture coordinates as (u, v, 0) |
| **Primvar** | a named [primvar](usd.md#primvars) of the hit geometry, typed into the field next to the menu (applied on Enter); **black** where the geometry doesn't have it. Floats show as grey, vector2 as (x, y, 0), colours and vectors as they are. |

These views don't run materials and are shown raw (no viewer transform), so saving them to EXR
keeps the actual values. They'll become proper AOVs with the AOV system.

## Render settings

| Setting | Meaning |
|---|---|
| **Shaded / Tri heatmap / Node heatmap** | Render mode. The heatmaps show triangles tested / BVH nodes visited per camera ray (scale with **Heatmap max**). P, N and UV views are in the framebuffer's **Display** menu. |
| **Samples / pixel** | Samples per pixel for Render mode (default 16). |
| **Texture cache (MB)** | Memory budget for tiles of tiled EXRs, read on demand (default 2048). See [Texture cache](textures.md#texture-cache). |
| **Max anisotropy** | Texture probes along stretched footprints (default 8; 1 = isotropic trilinear). See [Mip selection](textures.md#mip-selection). |
| **Texture footprint (px)** | Width of the texture footprint at camera hits (default 1 pixel). Smaller is sharper but slower with large textures. See [Ray differentials](rendering.md#ray-differentials). |
| **Max bounces** | Maximum path depth. |
| **Shadows** | Shadow rays for lights. |
| **Ground plane** | A helper checkerboard ground under the scene (switched off automatically for USD stages). |
| **Transmissive shadows** | Shadow rays pass through glass, water and cut-outs, tinted, without refraction (default on). See [Transmissive shadows](rendering.md#transmissive-shadows). |
| **Path regularization** | Roughen near-specular lobes after a diffuse or rough bounce: soft caustics from objects whose shadows aren't transmissive (off by default). See [Path regularization](rendering.md#path-regularization). |
| **Sampler** | **Z-Sobol 4D** (default), **Z-Sobol** or **Random**; see [Sampling](rendering.md#sampling). |
| **Pixel filter** | **Box** or **Mitchell**, with its width in pixels (defaults 1 and 4). See [Pixel filtering](rendering.md#pixel-filtering). |
| **Bucket size** | 16 / 32 / 64 / 128 pixels. |

## Lighting

| Setting | Meaning |
|---|---|
| **Load HDRI… / Remove HDRI** | Use an equirectangular `.exr` / `.hdr` as environment light (you can also drop it on the window). |
| **Intensity / Rotation°** | Environment intensity and extra rotation around the up axis. |
| **Show as background** | Show the environment to camera rays. |
| **Env light samples / hit** | Environment samples per shading point (MIS with BSDF sampling). |
| **Sky intensity** | Brightness of the procedural sky used when no HDRI is loaded. |
| **Sun (directional light)**, **intensity / azimuth / elevation** | The built-in sun. It's switched off automatically when a USD stage brings its own lights or a DomeLight. |
| **USD lights**, **USD light scale** | Toggle and scale the stage's UsdLux lights. |
| **Light samples / hit** | Lights picked per shading point through the [light BVH](lights.md#choosing-a-light-the-light-bvh). |
| **Area lights visible to camera** | Also show area lights to camera rays (they're always visible in reflections). |
| **Indirect clamp** | Firefly clamp on light arriving after at least one bounce (0 = off). Direct lighting and highlights are never clamped. |

## Viewer

The viewer settings are a **display transform** only. Changing them never re-renders, and
they never affect EXR output (see
[Linear output](rendering.md#linear-output-and-the-viewer-transform)).

| Setting | Meaning |
|---|---|
| **Working space** (Render settings) | ACEScg (default) or linear Rec.709. Changing it re-imports the stage and reloads the environment. |
| **View** | Display view: **sRGB** (no tone mapping), **Raw** (linear values as-is), or an ACES view baked from OCIO (baked with `tools/bake_aces_luts.py` into the repository's `color/` folder). Defaults to ACES 2.0 SDR 100 nits (Rec.709) when baked. |
| **Exposure (EV)** | Viewer exposure, before the view. |

## Camera & output

**FOV°**, **Resolution scale** (Free mode), **Threads**, **Frame all**, and **Save image…**.
Save image writes the last full render: `.exr` is linear, `.png` / `.jpg` use the current viewer
transform.

## The scene panel

### Loading

**Open…** accepts USD (`.usd`, `.usda`, `.usdc`, `.usdz`), OBJ and STL. **Demo scene** restores
the built-in demo, **Clear** removes everything. Import options:

| Option | Meaning |
|---|---|
| **Import OBJ/STL as Z-up** | Rotate Z-up meshes into the renderer's Y-up space. |
| **USD: use DomeLight as environment** | Use a stage's DomeLight as the environment map. |
| **USD: max triangles** | Memory guard in millions of stored primitives: triangles plus curve segments, each prototype once (default 0 = unlimited). |
| **USD: import curves** | Import BasisCurves (hair, fur, grass). Off skips them, e.g. to compare load and render cost. |
| **USD: max subdivision level** | Cap on per-mesh subdivision (default 2; 0 = never subdivide). Only tagged meshes are subdivided, each at its own level; see [Subdivision level](usd.md#subdivision-level). |
| **USD: dome pole** | Where the dome's latlong pole points (default **Auto**, the USD spec); see [DomeLight](lights.md#domelight-and-environment-maps). |

The USD options apply on the next load or **Reload at frame**.

### The USD stage

After loading a stage the panel shows its name, up axis, units, prim / triangle / material /
instance counts and load time. It also has:

- **Frame** + **Reload at frame**: re-import at another time code. Visibility toggles and the
  selection are kept.
- **Hierarchy**: the composed prim tree, like usdview's. Each row has a visibility checkbox
  (hides the prim and its children), the prim name (click to select), its type and counts.
  Instances and instance proxies are italic. Inactive, invisible, guide/proxy-purpose and
  shading prims are dimmed. **Show all** resets visibility.
- **Selected prim**: path, type, descendant prims and triangles, plus **Frame**, **Isolate** and
  (for cameras) **View through**. The materials used under the prim are listed with a full
  [OpenPBR editor](materials.md#editing-materials-in-the-gui). Edits apply everywhere the
  material is used.
- **Cameras**, **Import notes** (warnings such as unsupported node types or missing textures).

### OBJ / STL objects

Each loaded file becomes an object with a visibility toggle, **Remove**, a material editor and
**Texture…**, which binds an image to the base color using the mesh's UVs.

## The status bar

| Row | Contents |
|---|---|
| **Geometry / BVH** | Triangles as seen by rays and actually stored, instances and prototypes, curve segments; BVH node count and build time. |
| **Memory** | Process memory (from the OS) and estimates for geometry, BVH, instances, textures, environment map and image. |
| **Last frame** | Mode, size, time, throughput. |
| **Status / Rendering** | Messages, or a progress bar during a full render. |
| **Rays** | Camera / bounce / shadow ray counts, and nodes visited, triangles tested and instances entered per ray. See [Ray counters](rendering.md#ray-counters). |

## Visibility

Hiding objects (the object list's **Visible** checkbox, or the USD hierarchy's checkboxes) is
instant, even on the Moana island: hidden geometry is skipped by rays, nothing is rebuilt.
Showing it again is instant too, unless it was already hidden when the scene was last built
(for example hidden before reloading the stage): then the top-level BVH is rebuilt in the
background to include it. Builds only include visible geometry, so hidden things cost no memory
there.

## Exporting a USD layer

**Export layer…** (next to *Remove* in the USD stage panel) saves your changes as a `.usda`
**override layer**: it sublayers the loaded stage and holds only what changed, so the original
files are never modified. Open the layer in rray, usdview or Solaris to get the scene with your
edits on top. It contains:

- **Hidden prims**: `visibility = "invisible"` on the topmost prims you hid. Prims *inside* an
  instance can't be edited in USD; they're reported, not written (hide the instance itself).
- **Edited materials**: only the parameters you changed, written on the material's surface
  shader with the right names and types for `open_pbr_surface`, `standard_surface` and
  `UsdPreviewSurface`. Parameters driven by a texture connection, and closure-graph materials,
  are reported instead (a value wouldn't override a connection).
- **Camera and render settings**: the current view as `/rray/camera` (in the stage's own axes,
  Z-up stages included) and `/rray/settings`, made the stage's render settings: resolution,
  camera, and rray's settings as `rray:*` attributes (`samplesPerPixel`, `maxBounces`,
  `pathRegularization`, `transmissiveShadows`, `indirectClamp`, `sampler`, `pixelFilter`,
  `filterWidth`, `lightSamples`, `envLightSamples`).

Edits that couldn't be written (for example a material defined in a referenced MaterialX
document, or a texture-driven parameter) are listed in the status message and as comments at
the top of the layer.

## Render settings from the stage

When a stage has RenderSettings (its `renderSettingsPrimPath`, or the first RenderSettings
prim), loading it sets the GUI to them: the resolution (in Resolution mode), rray's `rray:*`
settings, and the view through its camera. A reload of the same stage keeps your current
settings instead. The import notes list what was applied.

The layer also repeats the stage's `upAxis`, `metersPerUnit` and time range: USD reads those only
from the root layer. An example:

```
#usda 1.0
(
    doc = "rray overrides of lion.usda"
    subLayers = [
        @./lion.usda@
    ]
    upAxis = "Z"
    metersPerUnit = 1
    renderSettingsPrimPath = "/rray/settings"
)

over "Statue"
{
    over "base"
    {
        token visibility = "invisible"
    }
}
```

