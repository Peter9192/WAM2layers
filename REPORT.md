# Researcher first: which API do users want?

## Demo

```sh
uv run wam2layers
```

In a clone of this branch. No account, and no download except the Python packages. In a new
clone with an empty cache it took 5 seconds here (fast internet), and 2 seconds the second time. It
follows the rain of the Eifel flood to its sources, prints the result in words, and makes `eifel.png`.
Then see the three [notebooks](notebooks/README.md). Notebook 1 also downloads two weeks of real ERA5
without an account (one minute here). Optional comparison with version 3:
`uv run python tests/compare_with_v3.py [folder with the Eiffel reference]`.

## The idea

I first described three people, with the figure and the sentence they want in their paper, and wrote
their notebooks before any code (first commit). Then I built what those notebooks need and removed
everything else: the command line, YAML, CMIP, ARCO-ERA5, restart and moving regions. They are gone
because no notebook asked for them, not because they are useless.

| | wants | answer |
| --- | --- | --- |
| Sanne, one flood | map and percentages by Friday | an example in the package, and a download without an account |
| Amina, climatology | recycling ratio per month for 40 years | `track_each`: one file per period, continues after a crash, refuses to mix settings |
| Ines, comparisons | which choice matters? | `compare`, `plot_difference`, all terms of the budget, own xarray data |

## Structure

```mermaid
flowchart LR
    A["example()"] --> D
    B["download_era5()"] --> D
    C["prepare_era5()"] --> L["two_layers()"] --> D
    X[own xarray data] --> L
    O["open_data()"] --> D
    D[(two layers<br>xarray)] --> K{checks} --> T["track()<br>track_each()"]
    T --> R[(result: xarray<br>with settings inside)]
    R --> N["budget() compare()<br>sentence()"]
    R --> P["plot_map()<br>plot_difference()"]
    R --> M["methods()"]
    P --> F["savefig(): png or pdf<br>with settings inside"] --> S["settings()"] -. repeat .-> T
```

One file per box, about. `numerics.py` (179 lines, only numpy) has one time step for both directions.

## Results against the reference

I rewrote the numerics, with the same equations. Largest difference in any variable, as part of its
largest value, with `like_v3=True`:

| | as is | also with the cell area of `main` | known bugs repaired |
| --- | --- | --- | --- |
| Rhine, backward | 4e-5 | 2e-7 | 0.8% |
| West Africa, forward | 4e-6 | 3e-7 | 6% |
| Eiffel, 14 daily files | 5e-5 | 8e-7 | 12% (one cell and day) |

- All differences above 1e-5 come from the area in single precision (second column).
- The repair of the vertical flux gives 1.9% more tracked evaporation for Eiffel (43.3% instead of 42.4% of
  the rain, same time step).
- Prepared data: identical to `main` for Eiffel (every bit), 1e-6 for the small case. For pressure levels
  the difference is up to 0.6%. I traced this to the integer levels: `main` cuts off the surface pressure, so
  now and then the surface and a level get the same pressure and are mixed up. With decimals, `main`'s own code gives my numbers.
- Repaired or avoided: vertical flux (precipitation, periodic edges), no wind, area, integer levels. Restart and the
  forgotten last file can't happen any more.

What I found on the way, in `main`:

- With the time step of the Eiffel case (480 s) the horizontal flux is limited in 8% of the cells and steps. The
  effect is about 1 percentage point. The model now chooses 240 s.
- Tagging takes one time step too many, just outside the event.
- Rain of 13:00 to 14:00 is used as if it fell around 14:00: half an hour late. I kept this.
- `verify_output/preprocessed_data/2022-08-31` has rain of 5e-10 in dry cells, unlike what the tests make.

## Speed and memory

Eiffel, same computer. Figures for `main` are from the reference logs.

| | `main` | here |
| --- | --- | --- |
| preprocessing | 48 s, 0.35 GB | 25 s, **1.7 GB** |
| tracking, 480 s steps | 71 s, 0.23 GB | 9 s, 0.31 GB (reading 1.5 s, the rest mostly stepping) |
| tracking, own choice (240 s) | - | 16 s, 0.31 GB |
| example on 1 degree | - | 0.7 s |

I expect, but didn't test, that 480 monthly runs for Europe on 0.5 degrees take a few hours, and that the download
of 40 years takes most of a day or more and about 80 GB.

## Size and dependencies

- Lines of Python in `src`: 5115 in `main`, 2159 here. That isn't a fair comparison: this does less. Tests: 865 and 748.
- Dependencies: 19 to 8. Removed: cartopy, scipy, pydantic, pyyaml, click, regionmask, seaborn, cmocean, distributed,
  psutil, threddsclient, cftime (still there through netCDF4). None added.
- Data in the package: 2.3 MB example and 0.3 MB coastlines (Natural Earth, public domain), so maps work offline.

## What got easier

- From nothing to a map in a few seconds. In `main` the example needs 2 GB and three commands with a YAML file of 20 entries.
- **A flood of your own without an account**: 1941 to 2024, half a degree, about 4 s per day.
- Errors say what to do. I provoked more than 30 mistakes. A regression between the water balance terms even finds data that is upside down
  or in metres per hour, which no other check sees. It was right for all five datasets that we have.
- `settings("figure1.png")` gives what you need to repeat the run, and a fingerprint of the input data.
- The sentence and the map mention what isn't known (54% came from outside the domain).

## What got harder

- No command line, so no `wam2layers track` in a job script; write three lines of Python.
- CMIP needs work by the user: `two_layers` expects a regular grid, and all variables at the same times.
- Existing configs and scripts don't work. Prepared data of version 3 does.
- Long forward runs over many years can't be stopped and continued; only separate events can.
- The scripts to download raw ERA5 from the Climate Data Store were removed too; `prepare_era5` still needs those files.

## Dead ends

- Reading the 4TU server through xarray. It regularly sends an empty answer, after which the netCDF library kept failing.
  I now read the answers directly, ask again, and otherwise take the whole file (120 MB per day). It happened for up to half of the days.
  *Correction after the discussion: plain xarray, in a new process for each day, failed for only 3 of 28 days, so my own reader is hardly needed (`discussion/opendap.py`).*
- A linear colour scale. It hid the Atlantic, which gives 13% of the rain, in white. Hence steps of 1, 2, 5.
- My own test environment. It still had scipy from `main`; only a really new one showed that it was missing.
- Checking units by the size of the numbers only: metres per hour is just a factor 3.6 away. So your own data must say its units.

## Answer to my question

The API became 15 functions around one kind of object, an xarray dataset. There is no configuration object: the arguments of `track` are the
configuration, and they travel along with the result. Compared with the wishes only three things changed: a separate `compare` for many runs
(one table shape for each function), units that have to be stated, and `track` settings in their own part of `settings()`.

Where the wishes clash:

| | Sanne | Amina | Ines | choice |
| --- | --- | --- | --- | --- |
| time step | don't ask me | the same for all years | never change it silently | automatic, but always recorded; fix it to compare. `track_each` keeps the choice of its first run |
| numbers | one sentence | one ratio per month | every term, also the errors | `sentence`, `compare`, `budget` |
| unknown sources | leave out? | scale to 100%? | show it | always shown, never scaled |
| data | small and now | decades, on disk | any model | the same dataset, in memory or on disk |
| checks | stop me | don't stop at night | let me overrule | errors and warnings, `check=False` is mentioned in `methods` |
| output | a map | small files | everything | daily maps for `track`, one map per run for `track_each` |

The deepest conflict: Sanne wants the package to decide, and Ines wants to see every decision. Recording and reporting
all settings serves both; hiding or asking serves only one.

## What I'd take to WAM2layers

1. **Example data in the package and a demo in one command** (half a day). Largest effect on first contact.
2. **Settings and data fingerprint in every result and figure** (half a day; works with YAML too).
3. **Download of any period without an account, with retries** (a day). `main` has the download; the direct reading and the fallback are new.
4. **Checks with advice, and the water balance check** (one or two days). Needs a trial on CMIP and global data.
5. **`budget`, `sentence` and `methods`** (a day). The team should agree on the words, since people will copy them.
6. **Warn about the time step, and choose one** (half a day). Changes results a bit, so it needs a release note.
7. **`track(data, ...)` with xarray in and out** (a week or more). The basis for notebooks; the command line can be a thin layer on top. Do this after
   the bugs are repaired, with `like_v3` to show what changed.
8. **`track_each`** (a day, after 7).

What doesn't work or wasn't tested: real global data (only a small made-up globe), data that crosses the date line in `download_era5`, a real climatology,
moving regions, other models than ERA5, Windows and macOS. The notebooks are about one flood and two weeks, so agreement between
1, 0.5 and 0.25 degrees (within 1 to 2 percentage points) may not hold elsewhere. No real student has tried it.
