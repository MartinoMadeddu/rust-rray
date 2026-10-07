# Render regression suite

`tests/render/` holds a small suite that renders the lion, the teapot and the Moana island
with `-info -compare`, keeps every run's log and numbers, and flags regressions. Several past
problems (a 4-wide BVH that was 15 % slower, a Russian-roulette change that added noise, opaque
MaterialX materials treated as glass) were caught late, by eye; the suite catches them at once.

## Workflow

1. Set the scene paths in `tests/render/suite.json`.
2. Make the references once: `python3 tests/render/run_suite.py --make-references`.
3. After each change: `python3 tests/render/run_suite.py --build --note "what changed"`.

Each run prints a table (render time, Mrays/s, relMSE, nodes per ray, with differences against
the previous run) and exits with code 1 if a test failed or regressed: relMSE up by more than
5 % or render time up by more than 10 % (both set in `suite.json`).

A test can reuse another test's reference with `"reference_from"` (for example `lion_direct`,
the lion imported with `-direct-import`, against `lion`'s reference), to check that two code paths give
the same image: rray's sampler is deterministic, so identical relMSE means an identical image.

## What's stored

| Path | Contents |
|---|---|
| `<test>/reference.exr`, `reference.json` | Reference image and its settings and numbers |
| `<test>/runs/<timestamp>/log.txt` | The complete rray output (`-info`, `-compare`) |
| `<test>/runs/<timestamp>/result.json` | Parsed numbers and differences against the previous run |
| `<test>/runs/<timestamp>/render.exr` | The image |
| `<test>/history.csv` | One line per run: commit, note, times, Mrays/s, RMSE, relMSE, relMSE × time, rays / nodes / instances per ray, import and scene-build times |

Run folders and EXRs are ignored by git; `history.csv` is small and worth committing, so the
history travels with the code.

## Notes

- rray's sampler is deterministic: unchanged code gives an identical image and relMSE, so any
  change in noise comes from the code. Render times vary by a few percent between runs.
- Re-make references only when an intended change alters the image (a new feature, a fixed
  bug), never to make a regression go away.
- References use linear EXRs, so the comparison measures noise in light, not displayed values
  (see [Measuring noise](rendering.md#measuring-noise)).
