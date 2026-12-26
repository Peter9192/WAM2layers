# The tracking step in Taichi

**In short.** Taichi works well for this model. The same Python file runs on a normal processor and on a graphics card,
gives the same results as the numpy step, and reads as physics. For Eiffel, a step is about 6 times faster on
the processor and 15 to 50 times on a small graphics card; on a global grid that is 20 to 30 and 40 to 80 times. A whole Eiffel run
only goes from 25 s to about 17 s, because reading files then takes most of the time. The main problem is maintenance: **the last change to Taichi was in July 2025, and it doesn't support Python 3.14.**
A fork, Quadrants, is actively maintained and runs our script unchanged.

This is an experiment, not supported and not part of the package. `track.py` is the model, `compare.py` checks and times it.

```sh
uv venv --python 3.13 venv && uv pip install --python venv/bin/python taichi -e .
venv/bin/python wings/taichi/track.py config.yaml --device cuda --precision f32   # or cpu, f64; --show for a live view
venv/bin/python wings/taichi/compare.py same      # also: speed, derivative, run
```

On WSL, first `export LD_LIBRARY_PATH=/usr/lib/wsl/lib`. Without it, Taichi doesn't find the graphics card, and uses the processor
after a warning. For Quadrants: install `quadrants` instead, and set `USE_QUADRANTS=1`.

## Same results?

Yes (measured). The Eiffel case, 14 days, 2520 steps, against the output of `wam2layers track`:

| | Found, backward | Found, forward | Largest difference in a cell, relative to the maximum |
|---|---|---|---|
| Package | 43.07% | 22.29% | |
| Taichi, f64 and f32, processor and graphics card | 43.07% | 22.29% | below 1e-6 |

The package stores single precision, so that comparison can't be sharper. For a stricter check, `compare.py same` does 20 steps with
made-up extreme weather, in both directions, with and without a periodic boundary. The largest difference is 1e-15 in f64, and 9e-7 in f32.
I also removed or changed six parts of the physics on purpose. Each was noticed, one only after I had made the test stricter.

Not included: restart, daily output files, tagging regions that change in time, and missing values in the input.

## How does it read?

Upwind transport in the x direction, numpy (`tracking/core.py`, shortened) and Taichi:

```python
sp, up = pad_xy_zero(s), pad_xy_zero(stagger_x(u))
us = np.where(up > 0, up * sp[inner, west], up * sp[inner, east])
adv_x = us[:, west] - us[:, east]
```

```python
for j, i in ti.ndrange(
    (1, M - 1), (first, N + 1 - first)
):  # the west side of each cell
    west, east = (i - 1) % N, i % N
    eastward = turn * (fx[j, west] + fx[j, east]) / 2
    flow_x[j, i] = advect(eastward, fraction[j, west], fraction[j, east])
```

- **Better:** you follow one cell and its neighbours, as on paper. No padding, staggered shapes or `axis=`. With `[lower, upper]` in each
  cell, `s.sum()` is the whole column. The step has 72 lines of code, against 76 in `core.py` plus its helpers in `utils/grid.py`.
- **Worse:** functions change shared fields instead of returning new arrays, so you can't see from a call what it does. That is
  the opposite of what we just did in `core.py`. Fields and settings are fixed when a function is compiled: changing `kvf` later has no
  effect, and gives no warning. Inside a kernel there is no plotting or xarray.
- A scientist should recognise the physics, but has to learn `kernel`, `func`, `field` and `ti.sync`. That is my guess; nobody was asked.

## How fast?

Measured on a laptop (NVIDIA RTX 500 Ada with 4 GB, at most 8 threads) that was also used by others. Milliseconds per step, with made-up
weather that is already in memory. Median of 5 series, done twice; the range is between those two:

| | Eiffel grid, 121 x 321 | Global 0.25°, 721 x 1440 |
|---|---|---|
| numpy (the package) | 8.2 to 11 | 244 to 249 |
| Taichi, processor, f64 / f32 | 1.5 / 1.2 to 1.4 | 12 / 8 |
| Taichi, graphics card, f64 / f32 | 0.3 to 0.6 / 0.2 to 0.3 | 6.5 / 3.1 |
| Quadrants, f32, processor / graphics card (once) | 1.4 / 0.15 | 9 / 3.1 |

The whole Eiffel run, backward, f32, in seconds. The package takes 25 s in total, and Taichi 15 to 18 s.

| | Start | Read and copy input | First step, with compiling | Other steps | Collect output |
|---|---|---|---|---|---|
| Processor | 0.2 | 9 | 0.1 to 0.3 | 7 to 8 | 0.1 |
| Graphics card | 2.2 to 2.5 | 9 to 12 | 0.3 to 0.4 | 2.5 to 3.0 | 0.2 to 0.3 |

- These steps also interpolate the input, and wait for the device after each step to read the clock. So they are slower than in the first table.
- Taichi keeps compiled code on disk. The very first start, compile and step took 0.8 to 1 s on the processor, and 2.4 to 4.1 s on the card.
- The global grid used about 320 MB on the card: only three input times are there at once.
- Not tested: a global run with real data.

## What else does it offer?

- **One code for many devices.** Processor and CUDA work. Vulkan ran too, but at 3 ms per step: probably in software, as this
  computer has no Vulkan driver for the card. Metal (Apple) and AMD weren't tested.
- **Live view** (`--show`): a few lines, and it works here. It is a plain grey image. I didn't try the 3D version (GGUI).
  Quadrants has removed this part.
- **Derivatives**: `compare.py derivative` asks how the tag in the lower layer after one step responds to evaporation, for all cells at once.
  Three cells agree with finite differences to 2e-6 or better. Only one step was tried: a whole run would have to keep the fields of
  every step, because Taichi doesn't do that for you. All code in a kernel must then be inside loops.
- **Browser**: not with this code. [taichi.js](https://github.com/AmesingFlank/taichi.js) is a separate project where you write kernels in JavaScript.
  Its [last release](https://www.npmjs.com/package/taichi.js) was in May 2023. Not tested.

## Is it maintained?

Looked up on 26 December 2026:

- **Taichi**: [version 1.7.4](https://pypi.org/project/taichi/) of 31 July 2025 supports Python 3.9 to 3.13. The
  [last commit](https://github.com/taichi-dev/taichi/commits/master) is from 30 July 2025, and no PR was merged since. There are 877 open
  issues. [Is Taichi still under development?](https://github.com/taichi-dev/taichi/issues/8791) got no answer from the developers. An open report says
  that [derivatives can be silently wrong](https://github.com/taichi-dev/taichi/issues/8802) in some loops.
- **[Quadrants](https://github.com/Genesis-Embodied-AI/quadrants)** was split off in June 2025 by a robotics company, Genesis AI. It writes that Taichi
  is no longer maintained. [Version 1.6.0](https://pypi.org/project/quadrants/) is from 18 December 2026, for Python 3.12 to 3.14. It doesn't promise to
  stay compatible with Taichi, and it depends on one company. All checks above passed with it, except that I ran only the backward Eiffel case, on the card.

## Side by side

Only the Taichi column was measured now. The others come from earlier rounds, with **another version of the step, other precision and other
conditions, so don't compare the speeds directly**.

| | numba | JAX | Rust | Shaders in the browser | Taichi |
|---|---|---|---|---|---|
| Eiffel, tracking | 5 to 6 s | 6 s; 5 s on the card | 2 s | 4 s to first result, of which stepping 0.25 s | 17 s; 15 to 18 s on the card |
| Global 0.25°, per step | 14 to 17 ms, with input | not measured | 4 ms (641 x 1440) | input for only two days fits | 8 ms; 3 ms on the card |
| Graphics card | not tried | NVIDIA | not built | any, through WebGL2 | NVIDIA tested; others claimed |
| Installation | 190 MB | 1 GB; 5 GB with the card | 1.4 MB wheel, or one program of 3.5 MB | nothing, only a browser | 160 MB (Quadrants 100 MB) |
| Lines of code | 132, only the fast step (council) | 790, with preprocessing | 1960, the whole model | 640, only the model | 227, of which the step 72 |
| Readability | loops over cells | numpy style, but no changes in place | formulas per cell; fast loops are harder to read | formulas per cell; hard to debug | loops over cells; shared fields |
| Second language | no | no | yes | yes, two | no, but a dialect of Python |
| Derivatives | no | yes, whole run (25 s) | no | no | yes, one step tested |
| Browser | no | no | yes | yes | no |
| Maintenance risk | an extra dependency | large packages; subtle bugs | few reviewers; packages for each platform | second copy of the physics; drivers | Taichi has stopped; the fork depends on one company |

Taichi's total is higher than for the others mainly because it reads with the package's own `read_input` (9 s). Its steps take 7 to 8 s on the processor.
The shaders were really built: a [live globe](https://github.com/Peter9192/WAM2layers/blob/explore/control-room/REPORT.md) in WebGL2, on
`explore/control-room`. Only the step in WebGPU compute shaders stayed an idea. Sources: `REPORT.md` on `explore/scale`, `explore/linear-jax`, `explore/rust` and
`explore/control-room`, `trailblaze/COMPARISON.md` on `council/base`, and `wings/fast.py` on `council/wing-performance`.
