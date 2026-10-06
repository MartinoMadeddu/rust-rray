# Render regression suite

Renders a few test scenes with `-info -compare`, keeps every run's log and numbers,
and flags regressions in noise (relMSE) or render time against the previous run.

## Setup

1. Edit `suite.json`: set each test's `scene` path (the assets aren't in the repo),
   and adjust size, spp, camera and extra flags if needed.
2. Build rray and make the references once (high sample counts; the island takes a while):

       cargo build --release -p rray
       python3 tests/render/run_suite.py --make-references

   Re-make references only when an intended change alters the image (new feature,
   fixed bug), never to make a regression go away.

## Running

    python3 tests/render/run_suite.py                       # all tests
    python3 tests/render/run_suite.py --only lion,teapot    # a subset
    python3 tests/render/run_suite.py --build --note "bounded VNDF"

The run prints a summary table and exits with code 1 if a test failed or regressed
(relMSE up by more than `max_relmse_increase`, or render time up by more than
`max_time_increase`, both fractions, against that test's previous successful run).

## What's stored

    <test>/reference.exr          reference image (made with --make-references)
    <test>/reference.json         its settings and numbers
    <test>/runs/<timestamp>/      one folder per run:
        render.exr                  the image
        log.txt                     the complete rray output (-info, -compare, everything)
        result.json                 parsed numbers, differences vs the previous run
    <test>/history.csv            one line per run: commit, note, times, Mrays/s,
                                  RMSE, relMSE, relMSE × time, rays / nodes / instances
                                  per ray, import and scene-build times

rray's sampler is deterministic: unchanged code gives an identical image and relMSE,
so any change in the numbers comes from the code. Render times vary by a few percent
run to run (thermal state, background apps), hence the 10 % default threshold.
