# Scale: what if the data is the bottleneck?

## Demo
```sh
uv venv --python 3.12 && uv pip install -e '.[arco]'
.venv/bin/python -m wam2layers.scale demo
```
Less than a minute, no downloads. Made-up weather on a globe, two months: three regions are tracked
at once; the run is killed (SIGKILL) at random moments and continued; it is split into periods;
and a lost file is noticed. Results and a figure are in `runs/demo`.

Optional: `python -m wam2layers.scale prepare configs/global-12h.yaml`, then `track`, for the globe
at 0.25 degrees. With `source: arco` it says beforehand how much it downloads (0.37 GB per hour of
weather) and how much memory it needs, and asks if that's fine.
`tools/compare_eiffel.sh <reference folder>` compares Eiffel with `main`.

## The idea
I measured first, on 13 hours of ARCO-ERA5 for the whole globe. `main` can do this, but slowly:

| `main`, global 0.25° | time | where it goes |
|---|---|---|
| preprocess, per input time | 7.8 s, 4.0 GB | 52% sorting and interpolating levels, 19% compressing, 13% reading |
| track, per step | 0.22 s, 0.5 GB | 75% stepping, 11% reading and copying, 10% interpolating, 1% writing |

So 40 years would take `main` a month of preprocessing and one to two weeks of tracking, after a
month of downloading. Three choices follow from that:

1. **Do less work, before spreading it.** Walk down each column once instead of sorting it, and
   compile the step with numba. On one core that is 9 times faster for
   preprocessing and 6 for tracking; tracking gains another factor 2 with four threads.
2. **One file per piece of work, and one checkpoint.** Workers need no coordination, and "continue"
   means "make what isn't there".
3. **Many regions in one run.** Reading, winds and the vertical flux are the same for every region.

## Structure
```mermaid
flowchart LR
  raw[(ERA5 files, ARCO-ERA5,\nCMIP on Google Cloud)] -->|sources.py| layers[layers.py\ndown each column once]
  layers -->|prepare.py: many workers| store[(two_layers.zarr\none file = whole time steps)]
  store -->|read ahead| winds[kernel.winds\nonce per step]
  winds --> move[kernel.move\nonce per region]
  move -->|output, then checkpoint| results[(results.zarr\n+ checkpoint.npz)]
  results -. continue .-> move
  results -->|periods.py: add up| total[(sum of periods)]
```
It is a separate package, `src/wam2layers/scale`, that reads the same YAML config. `main`'s code is
unchanged, so both can be compared in one environment.

## Results against the reference
Largest difference, divided by the largest value, over all output times. This is with
`--like-main`, which repeats `main`'s vertical flux and cell area.

| case | e_track or p_track | tracked storage |
|---|---|---|
| Rhine, backward, from the raw files | 3e-7 | 2e-7 |
| West Africa, forward, from `main`'s two-layer data | 2e-7 | 3e-7 |
| Eiffel, two weeks, from the raw files | 7e-7 | 4e-7 |
| Globe 0.25°, 12 h, wide region across the dateline, backward / forward | 4e-7 / 4e-7 | 4e-7 / 1e-6 |

Differences above 1e-5 that I found, and why:
- **Two-layer data on pressure levels: 6e-3.** `main` cuts off the decimals of the surface pressure.
  With that repaired in `main`, 3e-7 is left. The global row above uses the repaired version.
- **Rhine from `verify_output/preprocessed_data`: 2e-5.** That file differs by 7e-7 from what `main`
  makes today. So rounding errors in the input can grow about 30 times.
- **Losses in the Rhine case: 8e-3 of the maximum**, from that same file. The losses are tiny there:
  the difference is 3e-6 mm.

Without `--like-main`, the known bugs are repaired: the vertical flux (Eiffel: 1.9% more tracked
evaporation), the dateline, and cells without wind. Turning the globe by 90 degrees now gives exactly the
turned result. I also found that `main` uses the longitude spacing for the height of a cell, so
areas are 50% too large on the grid of HadGEM3 (1.25 x 1.875 degrees).

**The time step matters more than any of this.** At 0.25° and 480 s, the horizontal flux is limited
in 19% of the cells between 30 and 60 degrees latitude, and in 30% between 60 and 75. For ten regions
over 12 hours, up to 15% of the tracked water ends up in another place than with 60 s. With 240 s it is
0.5%. For Eiffel, 480 s puts 2% in another place, and up to 10% of the maximum in one cell.
These are differences, not errors: 60 s isn't the truth, as short steps spread water slightly more.

**The same to the last bit** (tested at 0.25° and in the tests): 1, 3, 4 or 16 threads; one region
or five; and after 4 kills while preparing plus 4 while tracking. A small-grid test also kills the
process just before individual renames and disk syncs. Another number of workers or times per file
gives the same bits too (tested on a small grid).

**Breaking it on purpose** (`tools/break_it.py`): 14 changes, such as removing the limits,
skipping one time, leaving excess water where it is, and saving the checkpoint before the output.
Each makes at least one test fail. My first tests missed two weak spots: evaporation left out of
the repaired vertical flux wasn't noticed, and no test for tracked water reached the horizontal limit. Both are covered now.

## Speed and memory
| | `main` | this branch |
|---|---|---|
| Eiffel, preprocess | 48 s, 350 MB | 17 s, 480 MB (1 worker); 7 s (4 workers) |
| Eiffel, track | 71 s, 230 MB | 5 s, 310 MB, of which 2.1 s winds, 1.5 s moving, 0.5 s writing |
| Globe, preprocess, per time | 7.8 s, 4.0 GB | 0.85 s (1 worker), 0.40 s (4 workers), 1.3 GB each |
| Globe, track, per step | 221 ms, 0.5 GB | 14-17 ms, 0.8-1.3 GB, 4 threads |
| Globe, each extra region, per step | 221 ms (another run) | 5-7 ms, 75 MB |

Does it scale? With one thread, a step costs 24 to 31 ns per cell from 28 thousand to 4 million cells,
so it is close to proportional. In time it is less perfect: a run of 30 days (5400 steps, the same 12 hours
repeated) took 17.4 ms per step for one region, against 14-17 ms in runs of 90 steps. For ten
regions it was 83 ms against 63-72 ms. I use the slower numbers below, and don't know the cause.

**Memory bandwidth is the limit on one computer.** More than 4 threads doesn't help. Eight runs side by
side together do 89 steps per second, one run with 4 threads does about 60.

### 40 years, hourly, 0.25°, output every day
| | `main`, this laptop | this branch, this laptop | this branch, one cluster node |
|---|---|---|---|
| Download 127 TB | 29 days | 29 days | 28 hours |
| Two-layer data | 32 days (1 process) | 39 hours | 4 hours |
| Track 1 region, 480 s | 7 days | 13 hours | 1.4 hours |
| Track 1 region, 240 s (better) | 13 days | 25 hours | 3 hours |
| Track 10 regions, 240 s | 135 days | 5 days | 13 hours |
| Memory | 4 GB | 5 GB (4 workers); 1.3 GB tracking, 2 GB with 10 regions | about 10 times that |
| Two-layer data on disk | 7.9 TB | 8.5 TB, or 4.6 TB rounded to 12 bits | same |
| Output per region | not measured | 39 GB | same |

- *Measured* on this laptop: size and speed of the download (407 Mbit/s), seconds per time, milliseconds
  per step, MB per file. The rest is multiplication (`tools/extrapolate.py`); the longest real run at
  0.25° was 30 days with repeated weather.
- *Assumed* for the node: ten times this laptop, and 10 Gbit/s. I had no cluster. It also assumes
  periods of a year with a tail of 30 days, which takes 8% more steps.
- `main` could also run several processes side by side; I didn't measure that.

Coarser data is another world. Per 40 years, for 5 regions, from shorter measured runs:

| | download | two-layer data | tracking |
|---|---|---|---|
| ERA5 1.5°, hourly (WeatherBench 2) | 1.8 TB | 2 hours | 1 hour |
| ERA5 5.6°, 6-hourly | 21 GB | 3 min | 13 min |
| One HadGEM3 member, daily, 1.25 x 1.875° | 32 GB | 15 min | 1 hour, one core |

### What can't run in parallel
Steps of one region follow each other. Different regions and tagging periods are independent, so a long
run can be split if each period is followed for a while after its tagging stops. For a year of real ERA5
at 5.6°, in periods of 30 days, this is what is still in the air after that tail:

| tail | steps | backward | forward | largest difference in one cell |
|---|---|---|---|---|
| 10 days | 1.3 x | 6-17% | 6-17% | 7% |
| 30 days | 1.9 x | 0.3-2.4% | 0.5-3.1% | 1.0% |
| 45 days | 2.3 x | 0.05-0.6% | 0.1-0.8% | 0.3% |
| whole year | 6.5 x | 0 | 0 | 0.3% |

The last 0.3% doesn't go away: where tracked water reaches its limit, the sum of parts isn't the whole.
On one laptop, short periods cost more than they win. Use long periods on a cluster, and put regions
together in one run.

### CMIP
Real data: two members of HadGEM3, 84 days from 1850, read anonymously from Google Cloud. It has a
360-day calendar, 8 levels, daily means at noon, and winds on a different grid than humidity. Members are
simply separate processes. It runs and the balance closes, but I have **nothing to compare it with**. Daily means
miss the covariance of wind and humidity within a day, so treat the result as a technical test.

For all of this I downloaded 8.5 GB, and deleted it afterwards; `tools/mirror.py` gets it again.

## Size and dependencies
2040 lines in `scale`, next to 2200 in `main`'s `preprocessing` and `tracking`; the step itself is 290.
Added: numba (190 MB with llvmlite), and zarr is no longer optional. `scale` doesn't use dask,
but the rest of the package still does. 550 lines of tests, which take about 75 s.

## What got easier
- Continue after any crash with the same command, also for preprocessing.
- 50 regions at once: 25 s for 12 global hours, 4.6 GB.
- Lost or damaged files give an error that says what to do. This found a real problem: the
  dewpoint at 5.6° in WeatherBench 2 has only missing values.
- Forward and backward are one piece of code.

## What got harder
- Numba compiles for some seconds the first time, and its errors are hard to read. It has to follow
  new versions of Python and numpy.
- You can't look at intermediate fields with xarray inside the step.
- Results are Zarr. `--netcdf` writes `main`'s files as well.
- Reading a small region still unpacks the globe (about 20 ms per time).

## Dead ends
- **Dask for the step**: 185-600 ms per step, slower than plain numpy (144 ms). Numpy in bands of rows with
  4 threads: 69 ms. Numba: 33 ms with one thread, 11 with four. For preprocessing, a process pool
  is enough. Dask is worth it for analysing results, not for running the model.
- **Small tiles in space**: 8 times slower to read, because every step needs the whole globe.
- **A default number of threads**: with all 22, Eiffel took 76 s instead of 4.
- **Rounding, first version**: stored garbage without any error, because bits were converted instead of
  reinterpreted. A check of the tracked result found it; now there is a test. Correct, 12 bits save 46%
  and change e_track by 6e-5 of its maximum.
- **Zarr's defaults**: a missing file reads as the fill value, usually 0, without an error. I use NaN and check.

## Answer to my question
**Which choices matter at scale?** In this order: not downloading 127 TB (run next to the data, or
use coarser data); a compiled step and one walk per column; several regions per run; one file per piece
with a checkpoint; fast compression. Parallel periods matter only with several nodes. Dask doesn't.

**Do they hurt the small case?** Hardly. Eiffel takes 22 s instead of 2 minutes with the same config (12 s with 4 workers). The
costs are numba as a dependency, a few seconds of compiling the first time, and 100 MB more memory.

**What doesn't work, or isn't tested**: tagging regions that change in time; periods together with
a `tracking_domain`; a real cluster or network disk (the lock uses `flock`); power failure (files are synced, but I
only tested kills); real global runs longer than 12 hours at 0.25°; reading the raw data from a slow disk. A killed
write can leave a `.partial` file, which is harmless but isn't cleaned up.

## What I'd take to WAM2layers
1. **A warning about the time step**, or a shorter default at 0.25°. Small change; largest effect on results.
2. **Faster compression** (zlib level 1 instead of 8): one line, writes 3 times faster, 2% larger files.
3. **Walk down the column** for pressure levels: 9 times faster and a third of the memory. About 100
   lines, and it repairs the integer levels. Needs numba.
4. **Repair of the cell area** for grids that aren't square, before anybody trusts CMIP results. A few lines.
5. **Checkpoint in double precision, written after the output**: about 50 lines, repairs restart.
6. **Several tagging regions per run**: large gain for studies with many regions, but it touches config and output.
7. **The compiled step**: 6 to 13 times faster, but new code that every maintainer must be able to read. I would do
   this last, with `tests/test_scale.py` as safety net.
8. **Zarr with one file per piece**: only when somebody really needs decades.
