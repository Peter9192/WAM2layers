# BMI all the way: what do you gain, and is it worth the compromises?

## Demo

```sh
uv run --extra bmi python demo/demo.py
```

About 20 seconds after installation, with only the test data. If Rust is installed it also
builds and runs the compiled engine. A comparison with the Eiffel reference (3 minutes):
`uv run --extra bmi python demo/demo.py --eiffel <folder with the reference run>`.

## The idea

The Basic Model Interface (BMI) is a list of 41 functions, such as `initialize`, `update`,
`get_value` and `set_value`, that make a model look the same from outside, in any language. Here
it is not a wrapper: every part of WAM2layers is a BMI component. A coupler of 140 lines runs
them. It knows nothing about moisture and uses nothing but BMI. `wam2layers track` and
`wam2layers preprocess` only make a list of components. `wam2layers compose` prints that list,
and `wam2layers run` runs it after you changed it.

## Structure

```mermaid
graph LR
  subgraph "wam2layers preprocess"
    raw[RawData] --> files[PreprocessedFiles]
  end
  files -.netCDF.-> forcing
  subgraph "wam2layers track"
    forcing[Forcing<br>plays the tape,<br>also in reverse] --> tracker
    tagging[Tagging] --> tracker
    tracker[Tracker<br>Python, Rust, or<br>in another process] --> output[Output]
  end
  forcing -.-> land[Land, or landlab]
  tagging -.-> land
  land -.evaporation,<br>tagged fraction.-> tracker
  tracker -.tagged rain.-> land
```

Solid arrows are BMI, made by the coupler. Dashed ones are files or optional. The physics is in
`tracking/core.py` (numpy only) and `bmi/tracker.py`, one time step for both directions.

## Results against the reference

Largest difference of any variable in any file, relative to the largest value of that variable:

| | as it is | with the rounding of `main` |
|---|---|---|
| Preprocessing, Eiffel | 0 | |
| Rhine, backward | 5e-5 (`e_track` 1e-5) | 3e-7 |
| West Africa, forward | 1e-5 (rain 1e-6) | 6e-7 |
| Eiffel, backward | 5e-5 (`e_track` 2e-5) | 7e-7 |

The difference is not rounding noise in our code: `main` calculates the area of grid cells in
single precision, with errors up to 4e-5. With that same error put back, the difference is gone.
I kept double precision.

Python and Rust agree to about 14 digits; the engine in another process agrees exactly.

**A new bug in `main`, not fixed here.** In the balance that gives the vertical flux
(`calculate_fz`), precipitation and evaporation are divided by the cell area, although they are
per m² already. So they vanish from the balance. The reference depends on it, so I kept it, with
a note in the code. Without the bug, Eiffel changes from 42.3% to 43.1% tracked, and the map of
sources by 2% (sum of absolute differences) with at most 4% of the maximum in one cell.
Peter and the core team should look at this one, whatever they think of BMI.

**Known bugs**: all four are fixed, three with a test (restart, periodic boundary, no wind).
The figure has a new reference image. I also fixed `visualize input`, which crashes in `main`.

**Do the tests protect the results?** I broke the physics in 16 ways. The test cases in the
repository noticed none of these: no limit on the vertical flux, excess water not moved to the
other layer, no limit on the horizontal flux, forgotten losses or gains. These cases never reach
those limits. Even Eiffel changes by only 4e-4 without the limit on the vertical flux. So I added
small made-up cases (`tests/test_components.py`). They missed two at first; with two more cases,
each of the 16 makes at least one test fail. The Rust engine is only compared with Python.

## Speed and memory

Eiffel, on a computer that was also doing other things. Numbers for `main` were given to me; ours
are from one or two runs:

| | `main` | Python | Rust (xmipy) | other process (gRPC) |
|---|---|---|---|---|
| Preprocessing | 48 s, 350 MB | 46 s, 325 MB | | |
| Tracking, whole command | 71 s, 233 MB | 15 s, 307 MB | 12 s, 308 MB | |
| – reading and interpolating | | 4.0 s | 3.7 s | 4.6 s |
| – stepping (2520 steps) | | 8.8 s | 4.3 s | 17 s |
| – **exchange through BMI** | | **0.5 s** | **0.6 s** | **60–64 s** |
| – coupler itself | | 0.1 s | 0.1 s | 4.5 s |
| – writing | | 0.7 s | 0.7 s | 0.7 s |

- **The speedup has nothing to do with BMI.** It comes from numpy instead of xarray in the time
  step, and from reading each hour once. A plain class would have it too.
- Within one process, passing data through BMI takes 4% of the time. I measured this inside the
  coupler, not against a version without BMI. Over gRPC it makes the run six
  times as slow. Over HTTP (remotebmi, numbers as text) the small test takes 11 s instead of
  0.2 s. I did not run Eiffel that way; scaling with grid and steps gives more than an hour.
- Memory is higher than `main`. I did not find out why; double precision explains only a part.

## Size and dependencies

Lines of Python without comments, docstrings and blank lines: 2938 in `main`, about 3240 here.
About 500 of these are only there for BMI (`component`, `coupler`, `compose`, `variables`,
`serve`, `experiment`), and 76 are the new land surface. The tracking code itself got smaller.
The Rust engine is 545 lines, of which half is the interface.
Added: `bmipy` (tiny). Optional: `bmi-tester`, `grpc4bmi`, `landlab`, `xmipy`. Removed: `psutil`.

## What got easier

- **Coupling.** `Land` remembers which part of the soil water is tagged, so rain can evaporate
  and be tracked again (cascading moisture recycling). The tracker did not change for it: the
  tagging region was an input already. On the Eiffel domain, evaporation from France and its
  surroundings gives 10% more tracked rain (`demo/recycling.png`). This is a demonstration, not
  science: there is no land mask, and the size of both stores is a guess. *Correction: the 10% is for
  evaporation of 1–5 July. For the whole period it is 0.6 to 6.6%, depending on those guesses.*
- **A model of others.** The soil moisture model of landlab gives the evaporation, with only a
  configuration and one line that asks landlab for a BMI. No code of landlab was changed.
- **Another engine**: `wam2layers track --engine <library or address>`.
- **Several tagging regions in one run**: list more trackers, and the forcing is read once. Tried
  with two (same results as separate runs), but it took 11 links to say who gets what.
- **Restarting** is `set_value` on two variables.
- Components are easy to test on their own, with made-up input.

Tools of others, tried on our components:

| Tool | Last activity | Result |
|---|---|---|
| bmi-tester (CSDMS) | Dec 2026 | All components pass. So does a tracker that ignores its input and returns -999: it checks the form only |
| xmipy (Deltares, MODFLOW) | Aug 2026 | Works with the Rust engine. Two BMI functions for units are missing |
| grpc4bmi (eWaterCycle) | Oct 2026 | The client works. Its server listens to the whole network, so I start it with our own 30 lines. A global 0.25° field is too large for its default settings |
| remotebmi (eWaterCycle) | 0.1.0 is from 2024 | Client works. In the Python server, `set_value` and `get_input_var_names` fail; I replace both. The second is fixed on GitHub, not released |
| eWaterCycle | Sep 2026 | `LocalModel` runs a complete forward experiment and gives maps with coordinates. Needs conda and ESMValTool |
| pymt (CSDMS) | Oct 2024 | Runs the tracker, after pinning old versions of two dependencies and adding four files with metadata. `pip install pymt` gives an unrelated package |
| landlab | Dec 2026 | See above |
| bmi-controller | | Not on PyPI, and no repository where I looked |

eWaterCycle and pymt ran in separate environments and are not part of the demo or the tests.

## What got harder: what had to bend

- **Backward time.** BMI time increases, and the tester wants it to start at 0. So time is
  "seconds since we started going back". The forcing plays the tape in reverse and the tracker
  reverses the fluxes. It works well inside, but a tool can't get the date: "seconds since ..."
  can't count backward. So I expect wrong dates from eWaterCycle for a backward run (not tried).
- **Which time is a value for?** A step needs the states at its start and end, and fluxes
  halfway. BMI can't say that, so it is in the name (`..._start-of-step_...`). The order in which
  components run also matters, and nothing checks it.
- **Names.** `e_track` became `atmosphere_layer~lower_water~tagged~leaving__cumulative_mass`. The
  standard has no names for our variables, so nobody else's match either, and every coupling
  needs a list of links.
- **Units** are text that you can compare, but not convert. I had to give the factors for landlab
  by hand. An error there goes unnoticed.
- **Grids.** No units for coordinates and no projection. A regular grid must have positive
  spacing; our latitude decreases, so we say "rectilinear". landlab has no cells around its outer
  nodes, so I asked for two extra rows and columns.
- **Layers** are separate variables. That was fine.
- **Tagging.** One tracker has one tag. BMI has no dimension for "region". And BMI in C has no
  handle for a model, so the Rust engine can run only once per process.
- **Configuration** has to be a file. The coupler writes one per component, and even the grid goes
  through YAML. Mistakes show up later than with function arguments.
- **Metadata.** The source of the data can't be passed on. It goes around BMI, through the
  configuration. Accumulated fields can't be reset, so they became meters that only go up.
- **Data types** have no standard names. Only `double` works in all tools.
- **Debugging.** The field with the stability correction is no longer written to a file.

A plain Python class with `step(state, forcing)` gives names, dates, units (with xarray), several
regions, configuration objects and type checking for free, and no copies.

## Dead ends

- The LeakyBucket model of eWaterCycle as land surface. It has a BMI, but reads its rain from a
  file and has no way to set it. A BMI doesn't mean that a model can be coupled.
- `uniform_rectilinear` as grid type (see above).
- remotebmi in the demo by default: its dependencies conflict with `cffconvert`.
- My first Rust version was slower than numpy: it looked up variables by name in the inner loop.
- Containers: the clients of grpc4bmi and remotebmi publish the port to the whole network, which
  was not allowed here. Not tried.

## Answer to my question

**What do you gain?** Coupling and swapping engines really work, across languages and with
software of others. But the gain comes mostly from *what BMI forces you to do*: no reading,
writing or configuration in the tracker, and tagging as an input. You can have that without BMI.

**Is it worth it as the spine?** No, not for WAM2layers. Most users run one model from raw data
to a figure. For them BMI adds 500 lines, long names and files, and hides the date in a backward
run. It is worth it:

- **as an outer layer**, for people who couple models or teach with eWaterCycle, or who want to
  use WAM2layers from MODFLOW-like couplers. On a clean tracker class, one BMI class is enough;
- **as the spine**, only if WAM2layers becomes one of several models in a coupled system. The
  strongest scientific case is moisture recycling with a real land or vegetation model.

## What I'd take to WAM2layers

1. **Decide about the surface fluxes in `calculate_fz`.** One line, but it changes results.
   Needs a decision by the core team and new reference data.
2. **The small made-up test cases**, for the limits that the current tests never reach. Half a
   day to adapt to `main`. No risk.
3. **One time step in plain numpy for both directions**, with fixes for restart, periodic
   boundary and no wind: 5 times as fast. A few PRs. The review is the main cost; differences up
   to 5e-5 need an explanation.
4. **A tracker that doesn't read or write**, with tagging as an input that can change every step.
   Comes almost for free with 3, and makes the rest possible.
5. **The land surface**, as a feature. Needs a land mask, a scientist who wants it, and validation.
6. **One BMI class around the tracker** (`component.py` and `experiment.py`, about 170 lines), if
   somebody asks for it. The coupler, the servers and the Rust engine can stay here.
