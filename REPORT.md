# One engine everywhere: WAM2layers in Rust

## Demo

```sh
./rust/demo.sh          # build, check that all hosts agree, and show the web page (localhost:8000)
./rust/demo.sh check    # the same without the page; about 1 minute the first time
```

Needs Rust 1.84+ with the target `wasm32-unknown-unknown`, `wasm-pack`, Node and `uv`.
The page tracks the small cases at once. Drag a box on the map to tag another region.

Optional: `python rust/compare_eiffel.py <folder>` compares the Eiffel case with version 3, and
`python rust/break_the_physics.py` checks the tests (10 minutes).

## The idea

All of the model is one library in Rust: reading ERA5 (netCDF 3 and 4), preprocessing, tracking
and writing output. Three thin hosts around it make it a **program**, a **Python package** and a
**web page without a server**. They read the same config files as version 3, and write files that
are the same down to the last byte.

Read the code in this order: `rust/core/src/lib.rs` (with a short guide for people who know Python
but not Rust), `tracking.rs`, `layers.rs`. Formulas are written for one grid cell. Forward and
backward tracking are one function instead of two parallel files.

## Structure

```mermaid
flowchart TD
    subgraph core["core: one Rust library"]
        layers["layers: many levels to two"]
        tracking["tracking: one time step"]
        stages["preprocess, experiment: the two stages"]
        support["config, calendar, grid, netcdf, files"]
        stages --> layers & tracking & support
    end
    cli["cli: program of 3.5 MB"] --> stages
    python["python: config files,<br>or numpy arrays in and out"] --> stages & layers & tracking
    web["web: engine of 0.6 MB (compressed),<br>files stay in the browser"] --> stages
```

## Results against the reference

**The hosts agree.** All 10 output files of the small cases have the same SHA-256 from the program
(1 and 8 threads), the Python package, Node, and headless Chromium. The 14 Eiffel files from the
real web page are also the same as those from the program. A program that was compiled for newer
processors (AVX2) gives the same bytes too; one in double precision doesn't, so the check can fail.
This works because the engine brings its own `sin`, `cos` and `exp` (crate `libm`), and Rust never
reorders sums.

**Compared with version 3**, with the option `like_v3: true` that repeats its known mistakes.
Largest difference divided by the largest value:

| | Eiffel, all 14 days | small cases |
|---|---|---|
| preprocessed fields, model levels | 1.6e-7 | 7e-7 |
| tracked evaporation or rain | 1.8e-5 | 1.2e-5 |
| tracked moisture in the air, losses | 4.8e-5 | 4.3e-5 |
| all tracking output, with the area of version 3 | **1.0e-6** | below 1.5e-6 |

What is left, and why:
- The area of grid cells in single precision explains the 1e-5, as the last row shows.
- Pressure levels: 12 of 40,344 cells differ up to 0.6%. Version 3 cuts off the decimals of the
  surface pressure, and there it then equals the pressure of a level. The order of the two points is
  then arbitrary. All other cells agree.
- In dry cells, rain differs by 5e-10 kg m-2 s-1: rounding while unpacking 16-bit numbers.

**Corrected** (the default): 2.0% more tracked evaporation for Eiffel; in the small forward case
the rain from the lower layer changes by 3.6%. Fixed or avoided: rain and evaporation divided by the
area, restart, the edge in periodic domains, NaN without wind, and the cut off decimals.

**Do the tests protect this?** The small cases never reach the limits in the model. So there are
made-up cases, compared step by step with the Python code of version 3, that reach every limit. I
broke the code in 31 ways (no limit on the vertical flux, excess water not moved to the other
layer, wrong wind direction, ...), and a test fails for all 31. The first round was useful: it showed
one mistake that no test noticed, and a test that compared the output with itself.

## Speed and memory

Eiffel (121 x 321 cells, 337 hours, 2520 steps); a laptop that other jobs were also using.
Numbers of `main` come from the reference logs.

| | main | Rust | Rust, 1 thread | browser |
|---|---|---|---|---|
| preprocess | 48 s, 350 MB | **2.7 s, 56 MB** (4.1 s if the files are not in the disk cache) | 6.4 s, 28 MB | not measured |
| track, same input | 71 s, 233 MB | **2.0 s, 28 MB** | 2.9 s, 19 MB | 4.6 to 6.7 s |
| track, own uncompressed input | | 1.6 s, 27 MB | | |
| of which stepping | about 60 s (from a profile of one day) | 1.1 s | 1.1 s | |

- SIMD made a step about 2x faster. Compiling for AVX2 gives another 2x per step, but only 0.4 s
  for the whole run, so I left it out.
- Threads hardly help for Eiffel, because the grid is small. On a made-up global grid of 0.25 degrees
  (641 x 1440) a step takes 12 ms with 1 thread and 4 ms with 8; with 22 it gets slower again.
- Tracked water of less than 1e-20 mm is set to 0. Such tiny numbers made the run 25% slower.
- **Most of the gain doesn't need Rust.** I also wrote the step in plain numpy and with numba, for
  timing only (`rust/step_in_python.py`, added later): 2.7 and 1.0 ms per step, against 0.44 ms in Rust and roughly 25 ms in `main`.
  `main` spends its time in xarray, not in arithmetic.

## Size and dependencies

- Lines of code, without comments, blanks and tests: core 1,960, hosts 320, web page 420. The
  Python modules that this replaces have 1,720. But those also do things that are missing here.
- Python dependencies to run the model: from 20 packages to 1 (numpy). The wheel is 1.4 MB.
- New: 8 direct Rust dependencies, 52 packages in total. The one to worry about is `netcdf-reader`,
  which reads netCDF without C libraries. It is 9 months old, and at version 0.11.
- Output is netCDF 3 without compression: 2 to 3 times larger files, but nothing to install.

## What got easier

- Teaching and trying out: no installation, and a new region gives a new map within a second.
- Running on a cluster: copy one file.
- Reproducibility: the same bytes on every host tested, so a hash is a regression test.
- Python stays in control if you want: `Tracker.step(...)` takes numpy arrays, so new data sources
  can be written in Python.
- Restart, periodic domains and forward/backward tracking have less code, and fewer special cases.

## What got harder

- **Changing the physics.** A researcher needs a compiler, and waits 7 to 8 seconds after each
  change. No `print(ds)`, no plot halfway, no notebook inside the time step.
- **Fast code is less readable.** The loops over a row have a form that the compiler can speed up.
  A single "obvious" loop was 2x slower, and nothing warns you about that.
- **Building.** Wheels are needed for Linux, macOS (2x) and Windows. `abi3` makes one wheel per
  platform work for all Python versions, but the wheel I built only works on recent Linux;
  others need a special container. I didn't set up or test this.
- **Versions.** With Rust from January 2025, the newest `netcdf-reader` and `wasm-bindgen` don't work. I
  had to pin older ones. Expect this once or twice a year.
- **Two languages in one repository**, and few people who can review the Rust part.

## Dead ends

- Splitting the big loop over a row into small loops, for SIMD: no faster. What made the difference
  was to tell the compiler that all fields in the loop have the same length. I kept the small
  loops because they read better.
- 22 threads by default: slower than 4 for small grids. The engine now gives a thread at least 10,000
  cells, but it doesn't choose the number of threads.
- Looking at assembly with link-time optimization on: it looks as if nothing is vectorized.
- A fresh clone failed at first: `wasm-pack` gives a misleading error if its cache folder doesn't exist.

## Doesn't work (yet)

Shapefiles, masks that change in time, CMIP, ARCO-ERA5, data over the internet (OPeNDAP),
compressed output, plots, and the debug files about limited wind. `julian` calendar. The page has one thread and
keeps all files in memory; ERA5 preprocessing in the page is only tested for the small case. Only tested on Linux
(x86-64) and in Chromium. Same bytes on ARM or macOS are expected, not tested. Unknown options in
a config are ignored without a warning. *Added later: like version 3, the engine assumes
that grid cells are as high as they are wide, so areas are wrong for other grids (1.5 times too large
for 1.25 x 1.875 degrees).* Global data were only tested for speed, with made-up fields.

## Answer to my question

**Is a second language worth it? For the engine of WAM2layers as it is now: no.** The model is slow
because of how it uses Python, not because of Python. Clean numpy would bring Eiffel from 71 to
roughly 10 seconds (expected, from the timing of a step), and numba further, without asking
anything of contributors. A team with an hour per month can't carry a second language, wheels for
four platforms and a young netCDF library for the last few seconds.

It becomes worth it if you want what Python can't give: the model in a web page, for teaching or
to explore a paper, or a program without installation. Then Rust is a good choice, because one
engine really does serve all three. But it needs somebody who wants to own it for years. Without that
person, treat the page as a demo next to the Python model, tested against it, and not as its core.

## What I'd take to WAM2layers

1. **Compression level 1 instead of 8** in preprocessed files (two numbers): the files get 2% larger,
   and writing one day of Eiffel takes 0.4 s instead of 2.0 s. For all files that would save about 22 of
   the 48 seconds of preprocessing (estimate from one day, written at once). *Correction: measured
   for all files later, it saves about 14 seconds.*
2. **The made-up test cases and the list of 31 mistakes** (1 day). They protect limits that no
   test reaches now, whatever the language.
3. **The corrected vertical flux and the other fixes** (hours each, but the first changes results by 2%).
4. **One step for both directions, on plain arrays** (days): half the code, and 5 to 10 times faster
   in numpy (expected).
5. **"Water at the edge is gone" as a rule** (hours): it removes the special cases for the edge and
   for padding.
6. **The web page as a separate demo** (1 to 2 weeks, plus some care every year), if somebody wants
   to own it.
