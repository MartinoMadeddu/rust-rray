#!/usr/bin/env python3
"""rray render regression suite.

Renders each test scene with `-info -compare <test>/reference.exr`, keeps the full
log, parses the key numbers, appends them to <test>/history.csv and flags
regressions against the previous run. Standard library only.

    python3 tests/render/run_suite.py                     # run every test
    python3 tests/render/run_suite.py --only lion,teapot  # a subset
    python3 tests/render/run_suite.py --build             # cargo build --release first
    python3 tests/render/run_suite.py --make-references   # (re)render references
    python3 tests/render/run_suite.py --note "bounded vndf"   # label the run in history
"""

import argparse
import csv
import datetime as dt
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

SUITE_DIR = Path(__file__).resolve().parent
REPO = SUITE_DIR.parents[1]

NUM = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"
PATTERNS = {
    "wrote": re.compile(rf"render {NUM} s · {NUM} Mrays/s · total {NUM} s"),
    "error": re.compile(rf"RMSE {NUM} · relMSE {NUM} · mean {NUM} \(reference {NUM}\)(?: · relMSE × time {NUM})?"),
    "rays": re.compile(
        rf"Rays: (\d+) camera · (\d+) bounce · (\d+) shadow · per ray {NUM} nodes, {NUM} tri tests, {NUM} instances"
    ),
    "scene": re.compile(r"Scene: (\d+) BVH nodes, built in (\d+) ms"),
    "stage": re.compile(r"Stage: (\d+) prims · (\d+) triangles"),
    "breakdown": re.compile(r"Load breakdown: (.*)"),
    "import_total": re.compile(rf"import total {NUM} s"),
}

HISTORY_FIELDS = [
    "timestamp", "commit", "dirty", "note", "status",
    "render_s", "total_s", "mrays_per_s",
    "rmse", "relmse", "relmse_x_time", "mean", "reference_mean",
    "nodes_per_ray", "tri_tests_per_ray", "instances_per_ray",
    "import_s", "scene_build_s", "load_total_s",
]


def git_info():
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout.strip())
        return commit or "unknown", dirty
    except OSError:
        return "unknown", False


def parse_log(text):
    """Pull the key numbers out of an rray -info / -compare log."""
    r = {}
    if m := PATTERNS["wrote"].search(text):
        r["render_s"], r["mrays_per_s"], r["total_s"] = (float(x) for x in m.groups())
    if m := PATTERNS["error"].search(text):
        r["rmse"], r["relmse"], r["mean"], r["reference_mean"] = (float(x) for x in m.groups()[:4])
        if m.group(5):
            r["relmse_x_time"] = float(m.group(5))
    if m := PATTERNS["rays"].search(text):
        g = m.groups()
        r["camera_rays"], r["bounce_rays"], r["shadow_rays"] = int(g[0]), int(g[1]), int(g[2])
        r["nodes_per_ray"], r["tri_tests_per_ray"], r["instances_per_ray"] = float(g[3]), float(g[4]), float(g[5])
    if m := PATTERNS["scene"].search(text):
        r["bvh_nodes"], r["scene_build_s"] = int(m.group(1)), int(m.group(2)) / 1000.0
    if m := PATTERNS["stage"].search(text):
        r["prims"], r["triangles"] = int(m.group(1)), int(m.group(2))
    if m := PATTERNS["breakdown"].search(text):
        parts = {}
        for name, val in re.findall(rf"([a-z][a-z &]*?) {NUM} s", m.group(1)):
            parts[name.strip().replace(" & ", "_").replace(" ", "_")] = float(val)
        r["load_breakdown"] = parts
        if "import" in parts:
            r["import_s"] = parts["import"]
        if "total" in parts:
            r["load_total_s"] = parts["total"]
    elif m := PATTERNS["import_total"].search(text):
        r["import_s"] = float(m.group(1))
    return r


def rray_command(rray, test, spp, out, reference=None):
    cmd = [str(rray), test["scene"], "-spp", str(spp), "-o", str(out), "-info"]
    if size := test.get("size"):
        cmd += ["-size", str(size[0]), str(size[1])]
    if camera := test.get("camera"):
        cmd += ["-camera", camera]
    # Each entry is split like a shell would, so "-subd-max 1" and "-subd-max", "1"
    # both work (quote values containing spaces)
    for a in test.get("args", []):
        cmd += shlex.split(str(a))
    if reference is not None:
        cmd += ["-compare", str(reference)]
    return cmd


PROGRESS = re.compile(r"\r\s*(\d+)%")


def run(cmd, log_path, label=""):
    """Run rray, showing its progress live (when the output is a terminal) and
    keeping the complete stdout / stderr for the log."""
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    chunks = {"out": [], "err": []}
    state = {"pct": None}

    def pump(stream, key):
        tail = ""
        while True:
            b = os.read(stream.fileno(), 65536)
            if not b:
                break
            chunks[key].append(b)
            if key == "err":
                # Progress is "\r  NN%" on stderr; keep a little text across chunk boundaries
                text = tail + b.decode("utf-8", "replace")
                for m in PROGRESS.finditer(text):
                    state["pct"] = int(m.group(1))
                tail = text[-16:]

    threads = [threading.Thread(target=pump, args=(p.stdout, "out"), daemon=True),
               threading.Thread(target=pump, args=(p.stderr, "err"), daemon=True)]
    for th in threads:
        th.start()
    live = sys.stdout.isatty()
    while p.poll() is None:
        if live:
            e = int(time.time() - t0)
            what = "loading scene" if state["pct"] is None else f"rendering {state['pct']:3d}%"
            sys.stdout.write(f"\r{label} {what} · {e // 60}:{e % 60:02d}   ")
            sys.stdout.flush()
        time.sleep(0.5)
    for th in threads:
        th.join()
    wall = time.time() - t0
    if live:
        sys.stdout.write("\r" + " " * (len(label) + 40) + "\r")
        sys.stdout.flush()
    stdout = b"".join(chunks["out"]).decode("utf-8", "replace")
    stderr = b"".join(chunks["err"]).decode("utf-8", "replace")
    # The log keeps everything except the progress updates
    stderr_log = PROGRESS.sub("", stderr)
    text = f"$ {' '.join(cmd)}\n\n--- stdout ---\n{stdout}\n--- stderr ---\n{stderr_log}\n--- exit code {p.returncode} · wall {wall:.1f} s ---\n"
    log_path.write_text(text)
    return p.returncode, stdout + "\n" + stderr, wall


def last_history_row(path):
    if not path.exists():
        return None
    rows = [r for r in csv.DictReader(path.open()) if r.get("status") == "ok"]
    return rows[-1] if rows else None


def append_history(path, row):
    new = not path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HISTORY_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def pct(new, old):
    try:
        new, old = float(new), float(old)
    except (TypeError, ValueError):
        return None
    return (new - old) / old if old else None


def main():
    ap = argparse.ArgumentParser(description="rray render regression suite")
    ap.add_argument("--suite", default=str(SUITE_DIR / "suite.json"))
    ap.add_argument("--only", help="comma-separated test names")
    ap.add_argument("--rray", help="path to the rray binary (default: suite.json, relative to the repo)")
    ap.add_argument("--build", action="store_true", help="cargo build --release -p rray first")
    ap.add_argument("--make-references", action="store_true", help="render references instead of tests")
    ap.add_argument("--note", default="", help="label for this run in history.csv")
    a = ap.parse_args()

    suite = json.loads(Path(a.suite).read_text())
    rray = Path(a.rray or suite.get("rray", "target/release/rray"))
    if not rray.is_absolute():
        rray = REPO / rray
    tests = suite["tests"]
    if a.only:
        wanted = {n.strip() for n in a.only.split(",")}
        tests = [t for t in tests if t["name"] in wanted]
        missing = wanted - {t["name"] for t in tests}
        if missing:
            sys.exit(f"unknown test(s): {', '.join(sorted(missing))}")

    if a.build:
        print("Building rray (cargo build --release -p rray)…", flush=True)
        if subprocess.run(["cargo", "build", "--release", "-p", "rray"], cwd=REPO).returncode != 0:
            sys.exit("build failed")
    if not rray.exists():
        sys.exit(f"rray binary not found: {rray} (build it, or pass --rray)")

    commit, dirty = git_info()
    stamp = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    max_rel = float(suite.get("max_relmse_increase", 0.05))
    max_time = float(suite.get("max_time_increase", 0.10))
    failures, regressions, summary = [], [], []

    for t in tests:
        tdir = SUITE_DIR / t["name"]
        tdir.mkdir(parents=True, exist_ok=True)
        # A variant of another test (e.g. the same scene through -scene-layer) can
        # share that test's reference: identical relMSE then means an identical image
        shared = t.get("reference_from")
        reference = (SUITE_DIR / shared / "reference.exr") if shared else (tdir / "reference.exr")

        if a.make_references:
            if shared:
                print(f"[{t['name']}] uses {shared}'s reference")
                continue
            spp = int(t.get("reference_spp", 4096))
            print(f"[{t['name']}] reference at {spp} spp…", flush=True)
            code, out, wall = run(rray_command(rray, t, spp, reference), tdir / "reference_log.txt", f"[{t['name']}]")
            meta = {"timestamp": stamp, "commit": commit, "dirty": dirty, "spp": spp, "wall_s": round(wall, 1), **parse_log(out)}
            (tdir / "reference.json").write_text(json.dumps(meta, indent=2))
            if code != 0:
                failures.append(t["name"])
                print(f"[{t['name']}] FAILED (exit {code}), see {tdir / 'reference_log.txt'}")
            else:
                print(f"[{t['name']}] reference written in {wall // 60:.0f}:{wall % 60:02.0f}")
            continue

        rdir = tdir / "runs" / stamp
        k = 2
        while rdir.exists():
            rdir = tdir / "runs" / f"{stamp}-{k}"
            k += 1
        rdir.mkdir(parents=True)
        has_ref = reference.exists()
        if not has_ref:
            print(f"[{t['name']}] no reference.exr yet (run --make-references): rendering without comparison")
        print(f"[{t['name']}] rendering at {t['spp']} spp…", flush=True)
        code, out, wall = run(
            rray_command(rray, t, t["spp"], rdir / "render.exr", reference if has_ref else None), rdir / "log.txt", f"[{t['name']}]"
        )
        res = parse_log(out)
        status = "ok" if code == 0 and "render_s" in res else "failed"
        prev = last_history_row(tdir / "history.csv")
        result = {"test": t["name"], "timestamp": stamp, "commit": commit, "dirty": dirty, "note": a.note,
                  "status": status, "exit_code": code, "wall_s": round(wall, 1), "spp": t["spp"], **res}

        flags = []
        if status != "ok":
            failures.append(t["name"])
        elif prev:
            d_rel = pct(res.get("relmse"), prev.get("relmse"))
            d_time = pct(res.get("render_s"), prev.get("render_s"))
            result["vs_previous"] = {"relmse": d_rel, "render_s": d_time, "previous_commit": prev.get("commit")}
            if d_rel is not None and d_rel > max_rel:
                flags.append(f"relMSE +{100 * d_rel:.1f}%")
            if d_time is not None and d_time > max_time:
                flags.append(f"render time +{100 * d_time:.1f}%")
            if flags:
                regressions.append(f"{t['name']}: " + ", ".join(flags))
        result["regressions"] = flags
        (rdir / "result.json").write_text(json.dumps(result, indent=2))
        append_history(tdir / "history.csv", result)
        summary.append((t["name"], status, res, result.get("vs_previous"), flags))

    if a.make_references:
        sys.exit(1 if failures else 0)

    # Summary table
    def f(v, fmt):
        return fmt.format(v) if isinstance(v, (int, float)) else "–"

    def d(v):
        return f"{100 * v:+.1f}%" if isinstance(v, (int, float)) else ""

    print(f"\nrray suite · {stamp} · commit {commit}{' (dirty)' if dirty else ''}{' · ' + a.note if a.note else ''}")
    print(f"{'test':10} {'status':7} {'render s':>9} {'Δ':>7} {'Mrays/s':>8} {'relMSE':>10} {'Δ':>7} {'nodes/ray':>9}")
    for name, status, res, vs, flags in summary:
        vs = vs or {}
        print(
            f"{name:10} {status:7} {f(res.get('render_s'), '{:.1f}'):>9} {d(vs.get('render_s')):>7} "
            f"{f(res.get('mrays_per_s'), '{:.2f}'):>8} {f(res.get('relmse'), '{:.6f}'):>10} {d(vs.get('relmse')):>7} "
            f"{f(res.get('nodes_per_ray'), '{:.1f}'):>9}{'  ← ' + ', '.join(flags) if flags else ''}"
        )
    if failures:
        print(f"\nFailed: {', '.join(failures)} (see runs/<timestamp>/log.txt)")
    if regressions:
        print("\nRegressions vs previous run:\n  " + "\n  ".join(regressions))
    sys.exit(1 if failures or regressions else 0)


if __name__ == "__main__":
    main()