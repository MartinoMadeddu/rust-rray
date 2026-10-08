# Colour views

Display views for rray: ACES view transforms baked from OpenColorIO into `.cube` LUTs, and
`views.txt`, the manifest listing them (`name | file | input colour space`). rray applies the
LUTs in pure Rust; it never links OCIO.

Bake (or re-bake) them once with OCIO's Python bindings (OCIO 2.4+ for the ACES 2.0 views):

```sh
pip install opencolorio
python3 tools/bake_aces_luts.py           # ACES 2.0 / 1.0 SDR views, sRGB and Rec.709
python3 tools/bake_aces_luts.py --list    # what the config offers
```

Each LUT maps ACEScg to display-encoded values through an ACEScct shaper and a 33³ table
(`--size 65` for finer ones). rray finds this folder via `RRAY_COLOR_DIR`, next to the executable
or above it, or in the repository for development builds.
