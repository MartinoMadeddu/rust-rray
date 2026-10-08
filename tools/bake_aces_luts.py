#!/usr/bin/env python3
"""Bake rray's ACES display views into .cube LUTs with OpenColorIO.

Run once (needs OCIO's Python bindings: `pip install opencolorio`, OCIO 2.4+ for the
ACES 2.0 views). rray itself never links OCIO: it applies these LUTs in pure Rust.

    python3 tools/bake_aces_luts.py            # bake into color/
    python3 tools/bake_aces_luts.py --list     # show the config's displays and views
    python3 tools/bake_aces_luts.py --size 65  # finer 3D LUTs (bigger files)

Each LUT maps ACEScg (scene-linear) to display-encoded values: a 1D ACEScct (log)
shaper, so HDR values up to ~222 are covered, then a 3D table. The views and their
files are listed in color/views.txt.
"""
import argparse
import os
import sys

try:
    import PyOpenColorIO as ocio
except ImportError:
    sys.exit("PyOpenColorIO not found: pip install opencolorio")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "color")

# (rray view name, display substring, view substring, file)
WANTED = [
    ("ACES 2.0 - SDR 100 nits (sRGB)", "srgb", "aces 2.0 - sdr 100 nits", "aces20_sdr100_srgb.cube"),
    ("ACES 2.0 - SDR 100 nits (Rec.709)", "rec.1886 rec.709", "aces 2.0 - sdr 100 nits", "aces20_sdr100_rec709.cube"),
    ("ACES 1.0 - SDR Video (sRGB)", "srgb", "aces 1.0 - sdr video", "aces10_sdr_srgb.cube"),
    ("ACES 1.0 - SDR Video (Rec.709)", "rec.1886 rec.709", "aces 1.0 - sdr video", "aces10_sdr_rec709.cube"),
]


def find(names, sub):
    sub = sub.lower()
    hits = [n for n in names if sub in n.lower()]
    # Prefer the shortest match (e.g. "sRGB - Display" over "Display P3 - Display"... with "srgb")
    return sorted(hits, key=len)[0] if hits else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="ocio://studio-config-latest", help="OCIO config (default: the built-in ACES studio config)")
    ap.add_argument("--size", type=int, default=33, help="3D LUT size (default 33)")
    ap.add_argument("--shaper-size", type=int, default=4096, help="1D shaper size (default 4096)")
    ap.add_argument("--list", action="store_true", help="list displays and views, then exit")
    a = ap.parse_args()

    config = ocio.Config.CreateFromFile(a.config)
    print(f"OCIO {ocio.__version__} · config: {config.getName() or a.config}")
    displays = list(config.getDisplays())
    if a.list:
        for d in displays:
            print(f"  {d}: " + ", ".join(config.getViews(d)))
        return

    os.makedirs(os.path.join(OUT, "aces"), exist_ok=True)
    manifest = ["# rray display views: name | file | the LUT's input colour space",
                f"# baked by tools/bake_aces_luts.py from {config.getName() or a.config} (OCIO {ocio.__version__}),"
                f" {a.size}^3 with a {a.shaper_size}-entry ACEScct shaper"]
    for name, dsub, vsub, fname in WANTED:
        display = find(displays, dsub)
        view = find(list(config.getViews(display)), vsub) if display else None
        if not (display and view):
            print(f"  skipped {name}: no display/view matching '{dsub}' / '{vsub}' in this config")
            continue
        baker = ocio.Baker()
        baker.setConfig(config)
        baker.setFormat("resolve_cube")
        baker.setInputSpace("ACEScg")
        baker.setShaperSpace("ACEScct")
        baker.setDisplayView(display, view)
        baker.setCubeSize(a.size)
        baker.setShaperSize(a.shaper_size)
        path = os.path.join(OUT, "aces", fname)
        text = baker.bake()
        with open(path, "w") as f:
            f.write(text if isinstance(text, str) else text.decode())
        manifest.append(f"{name} | aces/{fname} | acescg")
        print(f"  baked {name}  ({display} / {view}) -> color/aces/{fname}")
    with open(os.path.join(OUT, "views.txt"), "w") as f:
        f.write("\n".join(manifest) + "\n")
    print(f"wrote color/views.txt ({len(manifest) - 2} view(s))")


if __name__ == "__main__":
    main()
