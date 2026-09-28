# Textures and shader networks

## Image textures

| Feature | Support |
|---|---|
| Formats | PNG, JPEG, TIFF, TGA, EXR, HDR. |
| Precision | 8- and 16-bit images stay 8/16-bit in memory; float images stay float. |
| OpenEXR | Read directly with the `exr` crate: half-float data stays half, only R/G/B/A (or Y) is kept, and **every mip level stored in the file is loaded**. |
| `.tx` files | If a `.tx` can't be decoded, a same-named `.exr` / `.tif` / `.png` / … next to it is used. |
| UDIM | `<UDIM>`, `<udim>` and `%(UDIM)d` patterns; tiles 1001–1100. |
| Address modes | periodic, clamp, mirror, constant (MaterialX `uaddressmode` / UsdUVTexture `wrapS`, `wrapT`). |
| Filtering | Bilinear, trilinear across mip levels when the file has them. |

### Color spaces

- **Float images (EXR, HDR) are always linear.**
- **8/16-bit images**: the `colorSpace` metadata on the file input (or UsdUVTexture
  `sourceColorSpace`) decides. Values containing `srgb` are decoded as sRGB. `raw`, `lin*`,
  `acescg`, `scene-linear`, `data` and `utility` are treated as linear.
- **Unspecified**: colour outputs (`color3`, UsdUVTexture `rgb`) are sRGB; float and vector outputs
  are raw data.

### Mip selection

Each hit carries a *ray cone*: its width starts at one pixel and grows with distance, and
widens after diffuse bounces. Combined with the triangle's UV density, it gives the texture
footprint, which selects mip levels. Distant textures from mip-mapped EXRs therefore don't
shimmer. Images without stored mips use their full resolution.

## Deferred loading

USD import builds every shader network but loads **no texture pixels**, so scenes open quickly.

- **Viewport** mode shows constant material values until you tick **Textures**. Textures then
  load in the background and appear when ready.
- **Render** mode always uses textures. Entering it loads anything missing (the badge shows
  *LOADING TEXTURES…*), and the full render starts once they're resident.
- Loaded textures are cached by file and colour space for the session, so reloads and mode
  switches never read a texture twice. Files that fail to load are reported once in the import
  notes.
- `rray` loads all textures before rendering.

## Shader networks

Texture graphs are translated into small renderer-side networks. Nodes are named after their
MaterialX equivalents, and their outputs are bound to OpenPBR parameters. They're evaluated
at every hit before the BSDF is built.

| Node | Source ids |
|---|---|
| image | `ND_image_*`, `ND_tiledimage_*` (with `uvtiling`, `uvoffset`), `UsdUVTexture` (with `scale`, `bias`, `fallback`) |
| texcoord | `ND_texcoord_vector2`, `ND_geompropvalue_vector2`, `UsdPrimvarReader_float2` |
| constant | `ND_constant_*` |
| multiply / add / subtract | `ND_multiply_*`, `ND_add_*`, `ND_subtract_*` |
| mix | `ND_mix_*` |
| extract | `ND_extract_*` |
| passthrough | `ND_dot_*`, `ND_convert_*` |
| transform | `ND_place2d_vector2`, `UsdTransform2d` |

Connections are followed through NodeGraph outputs and material interface inputs. Unknown node
types are listed in the import notes, and the parameter keeps its constant value.

In the GUI, **Texture…** on an OBJ/STL object builds a one-node network binding an image to
`base_color`.

## Texture coordinates on curves

Curves with authored `primvars:st` pass it to texture networks like meshes do. The most common
case is a groom whose hairs carry the scalp UV at their root (per-curve `st`), so each hair picks
up the scalp texture's colour at its root. Curves without `st` provide (position along the curve,
position across the fibre) instead. Curve hits use the finest mip level.

## Not yet supported

Normal and bump maps, generating mips for images that don't contain them, multiple UV sets,
reading standalone `.mtlx` files, and the rest of the MaterialX node library.
