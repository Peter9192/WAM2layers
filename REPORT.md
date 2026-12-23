# Five packages: what in WAM2layers is useful to others?

## Demo

```sh
./demo.sh          # 35 seconds
./demo.sh eiffel   # 90 seconds, also runs Eiffel and compares it with the reference
```

It builds six wheels. Each of the five packages gets a clean environment without WAM2layers, where
its README code, example and tests run. Then WAM2layers is installed from the wheels, tested, and
compared with the reference. Nothing was uploaded, and no names were registered.

## The idea

I looked for general problems that WAM2layers solves somewhere inside, checked what exists, and
made a package of what was left. WAM2layers runs on top of them.

| Package | Purpose | Example | What exists |
|---|---|---|---|
| `wherefrom` | Follow tagged material through a grid of stocks and flows, forward or backward | Which river is our drinking water from? | Particle models, and stocks and flows without a grid |
| `growcdf` | Append xarray data to a netCDF file | A simulation that stops and continues | Nothing; [xarray issue](https://github.com/pydata/xarray/issues/1672) open since 2017 |
| `partialcolumn` | Integrate between boundaries that differ per place | Ozone below the tropopause | Whole columns or other coordinates: xgcm, geocat-comp, MetPy |
| `lonbox` | Select regions across the edge of the map | Sea temperature around Fiji | Only in Iris |
| `betweentimes` | Fields at any moment, from files with a field every now and then | Drifting buoys | `Dataset.interp`, if it fits in memory |

Candidates that I dropped, because something good exists: downloading by DOI (`fairly` lists 4TU as
supported), masks from shapes (`regionmask`, `exactextract`), accumulations to rates
(`earthkit-transforms`), humidity (`MetPy`), checks of datasets (`xarray-schema`). I didn't
replace the code in WAM2layers by these. My search was a few hours of web and PyPI, not exhaustive.

## Structure

```mermaid
graph TD
    raw[(ERA5, CMIP)] --> pre
    subgraph W[wam2layers: config, data sources, what the numbers mean]
        pre[preprocessing] --> files[(daily files)] --> track[tracking/run.py] --> out[(output)] --> fig[figures]
    end
    pre --> partialcolumn & growcdf & lonbox
    track --> wherefrom & betweentimes & lonbox
```

The packages are in `packages/`, in one uv workspace. A test checks that they don't import
WAM2layers or each other. There is one time loop for both directions: backward tracking is
`flows.reversed()`, which makes precipitation the source and evaporation the sink.

## Results against the reference

Largest difference in any output variable, relative to the largest value of that variable:

| Case | Preprocessing | Tracking |
|---|---|---|
| Rhine, model levels, backward | identical | 3e-5 |
| Rhine, pressure levels | 6e-3, in cells explained below; elsewhere 7e-5 | - |
| West Africa, forward | - | 4e-6 |
| Eiffel, all 14 files | identical | 6e-5 |
| "Storm": made-up data that need every limit, both directions | - | below 1e-5 |

- The small differences in tracking come from the area of the cells, which `main` calculates in single
  precision (corrected afterwards: I first wrote that it was rounding in general).
- **Pressure levels: a new bug in `main`.** Surface pressure is cut off to whole pascals, because
  the pressure levels are integers. That matters if the surface is within 1 Pa of a level (17 of
  40344 values). With one `.astype(float)` in `main`, both versions are identical.
- **Vertical flux: another new bug in `main`, not fixed here.** `calculate_fz` divides precipitation
  and evaporation by the area of the grid cell, but they are per m2 already. So they have no
  influence on the vertical flux. Correcting it gives 1.9% more tracked evaporation for Eiffel (up
  to 4% of the maximum in one cell), and local changes up to 6% for West Africa. I kept the old
  behaviour, because this is a scientific decision. The switch is `SURFACE_FLUXES_IN_VERTICAL_FLUX`
  in `tracking/run.py`.
- The four known bugs are fixed, with tests for restart, calm wind and the periodic boundary. The
  new reference figures include the last output file; no test checks that separately.
- Also changed: a domain across the date line now includes its edges, and gained water has the right
  sign in the log.

I broke the code on purpose in 23 places. The first time, the tests of WAM2layers didn't notice
five of the breaks in the packages, including removing the limit on the vertical flux and not
moving excess water to the other layer. The storm case was added for that. Now they miss one, a
limit that the model never needs; the tests of `wherefrom` do find it.

## Speed and memory

Eiffel. I ran `main` again on the same evening; the reference log is in brackets.

| | `main` | here |
|---|---|---|
| Preprocessing | 41 s (48 s), 350 MB | 37 s, 336 MB |
| Tracking, total | 70 s (71 s), 233 MB | 16.5 s, 274 MB |
| - reading and interpolating | 16.8 s | 4.2 s |
| - limit on horizontal fluxes | 19.6 s | 2.0 s |
| - vertical flux | 12.1 s | 2.6 s |
| - moving tracked water | 14.6 s | 4.0 s |
| - writing | 0.5 s | 0.5 s |

The gain is from numpy instead of xarray in the time loop, and from reading each field once. It
doesn't need separate packages. Loading in the background saved only 0.3 s, so it is off.

## Size and dependencies

| Lines in `src` (without blank lines, comments and docstrings) | `main` | here |
|---|---|---|
| WAM2layers | 5115 (2938) | 4013 (2347) |
| Five packages | | 1143 (699) |
| Total | 5115 (2938) | 5156 (3046) |

The model got 20% smaller, but the total didn't. `seaborn` and `distributed` are no longer
dependencies (nothing used them); the five packages are new ones. `wherefrom` and `partialcolumn`
only need numpy.

## What got easier

- Testing. Without the model around it, `wherefrom` can be tested against theory: water from A that
  arrives in B is the same amount forward and backward, to 11 digits, if the budget is closed.
- Finding bugs. Both new bugs showed up because a package had to say what its units and types are.
- Reading. `run.py` is about meteorology; limits and bookkeeping are elsewhere.

## What got harder

- **Releasing.** Five packages must be on PyPI before `pip install wam2layers` works. A fix in the
  numerics needs two releases, in the right order. Until the names are registered, somebody else
  could take them, and then a plain `pip install .` would install their code.
- **Installing from a clone.** Plain pip doesn't know the workspace: `pip install ./packages/* .`.
  I changed CI and Read the Docs for this, but couldn't run them.
- **Hidden connections.** `growcdf` and a reader in another thread must share the locks of xarray,
  which are not a public interface. Finding this took longer than writing the code.
- **Following a calculation** now means going through two or three packages.

## Dead ends

- Loading in the background by default. With xarray 2025.3 to 2026.9, Python crashed when one thread
  read and another wrote, also with xarray alone. It worked with xarray 2026.12 and netCDF4 1.7.6. I
  don't know which of the two made the difference: that check was blocked by the permission
  settings of my session, and I left it.
- A limit on flows through the sides of cells in `wherefrom`: cleaner, but it changes the results.
  The old limit stays in WAM2layers.

## Answer to my question

**Fewer than five hold up.** All five build, install and work alone, but that is not the same as
deserving a place on PyPI.

- **`wherefrom`: yes.** This is what WAM2layers knows and others don't have. I'd maintain this one.
- **`growcdf`: yes, for now.** There is clear demand. The snippet that `main` copied from the issue
  silently stores 06:00 as 00:00 in a file with whole days. It belongs in xarray, though.
- **`partialcolumn`: as a contribution**, to MetPy or geocat-comp. Useful, but one idea of 120 lines.
- **`lonbox`: as a contribution**, to cf-xarray for example. People look for a function in a package
  that they have, not for a package.
- **`betweentimes`: no.** It is nice inside the model, but others will write these 40 lines themselves.

**The cost for WAM2layers** is mostly time of maintainers: five more changelogs, releases and issue
lists, for a team that has little. Nearly all advantages also come with five folders
inside `wam2layers` that don't import the rest, guarded by the same test.

## What I'd take to WAM2layers

1. **Decide about the bug in the vertical flux.** Hours to fix; new reference data and a note for users.
2. **The storm test**: half a day. It protects limits that no test protected.
3. **The fix for whole pascals**: one line, plus new reference data.
4. **One time loop with numpy** (`run.py` and the code of `wherefrom` as a folder): four times faster
   and no mirrored files. A few days, mostly review.
5. **The fixes for the four known bugs**, which come with 4.
6. **Checks when appending** to netCDF, and `partialcolumn` and `lonbox` as modules: a day each.
7. **Publish `wherefrom`**, once somebody outside the team wants to use it. Not before.

**Not done or not tested:** CMIP and ARCO-ERA5 preprocessing, downloads and OPeNDAP input go through
changed code, but weren't run. Parallel preprocessing and a tagging region that changes in time were
only compared with `main` by hand, for the Rhine. WAM2layers itself was only run with Python 3.12.
The documentation wasn't built.
