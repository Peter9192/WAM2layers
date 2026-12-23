# Design A: the table of moved water

Team: purist (wrote the first version), gamer, librarian (both changed it). "Ran" means that it ran in `A/prototype`.
"Expected" means that nobody tried it.

## 1. The idea

For every step, one table says how many kg of water went from which place to which place. Places are the cells of the
air, the ground, the edge of the domain, and "unexplained". Divide a row by the water at the start, and you follow water
forward; divide a column by the water at the end, and you follow it backward. A game, a film, a second opinion and a
library of results all read this same table. **Even the web page carries the table**, so it answers new questions in
both directions by multiplying and adding, without a server and without physics in a second language. And because nothing changes in place, a bookmark in a game and a record in
a library follow the same rule: nothing is overwritten. A record is **a value, and the function call that made it**, small enough to travel inside a figure or a page.

```mermaid
flowchart LR
  S["sources/<br>recipe per dataset"] --> W[("weather<br>5 variables,<br>any number of layers")]
  W --> T["model.py<br>table of moved water"]
  T -- "rows: forward<br>columns: backward" --> R[("result<br>evaporation or rain,<br>edge, air, unexplained")]
  T -- "rounded, as data" --> P
  T --> F["film.py<br>every movement, drops"] --> P["page.html"]
  T --> G["world.py<br>pour, step, fork"] --> P
  T --> X["exam.py<br>known answers"]
  L["library.py<br>record = code + settings + inputs"] -. "wraps any function" .- S & T & R
```

## 2. Package layout

| File | What is in it | Lines (estimate) |
|---|---|---|
| `__init__.py` | the public names | 30 |
| `names.py` | one list of variables: name, unit, meaning, reference. What isn't in it can't be written | 60 (prototype: 30) |
| **`model.py`** | `Grid`, `movements`, `table`, `Flow`, `track`. No files, no dates, no settings from outside | 330 (prototype: 325) |
| `weather.py` | check a weather dataset, `fewer_layers`, `fewer_cells`, `imagine`, `region` (box, mask, shapefile), `during`, `made_up`, `kg` | 190 |
| `sources/recipe.py` | from anybody's variables on levels to weather; checks units, order, calendar | 160 |
| `sources/era5.py`, `cmip6.py`, `arco.py` | recipes that we ship, through the same door | 220 |
| `files.py` | opens data for the sources, reads old forcing files, writes a page | 50 |
| `library.py` | `register`, `run`, `open`, `deposit`, `repeat`, `cite`. Apart from this file and `files.py`, nothing touches your files | 380 (prototype: 371) |
| `film.py` | the movements one by one, drops, bookkeeping of one cell | 140 |
| `world.py` | an immutable moment in the weather, with coloured water | 110 |
| `page.py` + `page.html` | rounds the table and puts it in one page that works offline. The page multiplies and adds; it knows no wind, mixing or limits | 90 + 350 (prototype: 39 + 104) |
| `exam.py` | known answers, each with a mistake that it must notice | 160 |
| `__main__.py` | `play`, `repeat`, `cite`. No command to track | 40 |
| **Total Python** | next to 5132 in `base` | **about 1960**, ceiling 2000 |

Dependencies: numpy, scipy, xarray and netcdf4. With what they need that is 11 packages
and about 256 MB (counted in the environment of `base`). Shapefiles need no package: reading polygons takes 30 lines, and gives
the same 290 cells for the Rhine as geopandas (ran). It doesn't check the map projection yet. Now: 20 direct ones, 59 in all, 636 MB (maintainer's
count). matplotlib is optional.
A wing `doubt/` (assumptions with ranges, and a parcel model that doesn't import `model.py`) comes on top: about 450 lines.

## 3. Objects and functions

**Weather** is an xarray dataset. `water` [kg m-2], `east`, `north` [kg m-1 s-1] with dimensions (time, layer, latitude,
longitude); `rain`, `evaporation` [kg m-2 s-1] with (time, latitude, longitude), both positive. Layer 0 is at the ground.
A source gives one layer per level of the data. `fewer_layers(weather, 2)` adds them up. So the number of layers is a
choice of the question, not of the data.

```python
fewer_layers(weather, 2 or [0.72])  -> weather        # sides as part of the surface pressure
fewer_cells(weather, 2)             -> weather        # blocks of 2 x 2 cells as one
imagine(weather, rain=..., evaporation=...) -> weather  # another world, in which the books still close
region(box | mask | shapefile, weather, times=during(weather, start, stop)) -> where
page(flow, hole, near) -> html                        # the table in a page; `share` also writes it
track(weather, rain=where, mixing=3, reach=300e3, longest_step=600) -> result       # backward
track(weather, evaporation=where, air=tagged_water, ...)            -> result       # forward
flow = Flow(weather, mixing, reach, longest_step, keep)   # the tables; doesn't depend on the tag
flow.track(rain | evaporation, air, total, start, stop)
world = World(weather); world.chance(hole); world.pour(colour, part); world.step(); world.fork(weather=...)
library.register(files | array, source=, licence=) -> Record       # what somebody else made
library.run(function, *records, **settings) -> Record  # .id, .data, .parent, .save("map.png"), .deposit("box")
library.open("box" | "map.png" | "golf.html") -> Record  # all of them carry the recipe
```

`where` is the tagged part, 0 to 1, with any of time, latitude and longitude. Any other dimension is a tracer: regions,
colours, pixels. The direction isn't an option: rain has origins, evaporation has a fate. The result has, in kg m-2
per input interval, `evaporation` (or `rain`), `edge`, `unexplained`, `tagged`, and at the end `air`.

**The central step** (complete and running in `prototype/model.py`; this is the heart):

```python
# [from, to] in kg. A row adds up to the water at the start, a column to the water at the end.
if backward:
    matrix = matrix.T
water = matrix.sum(axis=1)[:air_cells]
part = concatenate([tagged / water, where_on_the_ground, 0, 0])   # tagged part of every place
arriving = matrix.T @ part                                      # kg: air, ground, edge, unexplained
```

The table is filled by named processes. Each gives (from, to, kg), and all kg are at least 0:

| Process | kg per step |
|---|---|
| wind | mean flux of two neighbours x length of the side x seconds |
| edge | the same at the edge, with the flux of the last cell |
| rain, evaporation | rain from all layers in proportion to their water; evaporation into layer 0 |
| repair | the smallest movements between neighbouring columns that bring water to where it is missing, within about `reach` |
| unexplained | what the column still misses, divided over its layers |
| layers | what each layer then misses, from its neighbours above and below |
| mixing | the same amount up and down: `kvf` x the net flux, or your own function |
| stays | the rest |

- **Time step.** What stays must be at least 0. If not, the step of the whole domain is split until it is. Wind is never
  slowed down, and nothing is clipped. Below 5 s the run stops with an error. Mixing is the exception: it can't
  do more than mix completely what stays. That is allowed, because mixing changes no balance.
- **Edge.** Water that leaves gets the address "edge". Longitudes all around the earth are recognised. Turning a small made-up
  globe (5 degrees, with both poles) gives the same answer, within 5e-16 (ran).
- **Transpose.** Yes, exactly, by construction. Box to region, backward divided by forward minus 1: 2e-16 for Rhine and for Eiffel (ran).

**Unexplained water is the discovery of this design, and it nearly sank it.** The purist's dream gave all of it its own address.
For Eiffel that takes 72% of the rain, because ERA5's hourly errors come and go, and each time take tagged water along:

| Eiffel, 14 days (ran) | evaporation | edge | unexplained | in the air | misplaced next to `base` | backward / forward |
|---|---|---|---|---|---|---|
| `base` | 42.4% | 54.3% | hidden | 3.3% | | two models |
| table, reach 0 | 17.5% | 10.2% | 72.1% | 0.2% | 18.5% | equal |
| reach 100 km | 31.4% | 31.9% | 35.2% | 1.5% | 6.6% | not run |
| **reach 300 km** | **36.7%** | **41.7%** | **19.3%** | **2.4%** | **4.4%** | equal (2e-16) |
| reach 1000 km | 39.9% | 47.4% | 9.8% | 2.9% | 3.8% | not run |
| reach 30 000 km | 40.9% | 49.6% | 6.4% | 3.0% | 3.5% | not run |
| unexplained water ignored (as if it is like its surroundings) | 42.6% | 53.8% | hidden | 3.6% | 0.4% | **differ by 20%** |

"Misplaced" is half the sum of absolute differences between two maps that each add up to 1. The last row reproduces
`base` almost exactly, so the core is right. But then forward and backward aren't the same question.

A map of hourly errors (one week) shows why the repair is fair: on average 0.32 mm per hour is missing or too much in a
column, but the mean over all columns and hours is 0.005. Much of it is noise between neighbours. At 9 and 21 UTC it
is more than three times as large, when ERA5 probably jumps to a new analysis. At 300 km, the repair moves 2.4% of what the wind moves (one step).
**300 km is a guess**, and a new assumption that changes the answer (31 to 41%). It isn't new uncertainty: `base` hides it.

**Rhine next to `base`** (stored output, 18 to 23 h): total -1.9%, sum of absolute differences 4.1% (reach 0: 2.9%).

**Speed.** Rhine: 0.14 s for all tables, 0.04 s per region, 0.12 s for 16 regions, 12 s for all 1681 pixels. Eiffel: 70 to 83 s
(`base`: 39 s; plain numpy last round: 8 to 18 s), and up to 3 GB with the comparison included. Filling the tables takes more than
four fifths of the time. So a second region is nearly free, but the first is slow.

**Is 70 seconds fun? No, so play starts coarse.** The number of cells is a choice of the question too, as with layers. All of
Eiffel, 14 days backward (ran, `prototype/evidence_play.py`):

| cells | time | evaporation | misplaced next to 0.25° |
|---|---|---|---|
| 1° | 4.5 s | 37.0% | 9.3% |
| 0.5° | 16 s | 36.7% | 4.0% |
| 0.25° | 74 s | 36.5% | |

`play` will show 1° first and calculate 0.25° behind it (not built). These runs split only where the wind asks for it (`longest_step=3600`). Even at 0.25° an hour of weather takes 0.2 s, so you can watch the run
while it calculates. The core stays as slow as it is: faster tables would make `model.py` longer.

**The page carries the table** (ran). Each step has 13 kinds of movement per cell (7 inside the air, 3 out, 3 in), rounded to
whole numbers from 0 to 1023. The page divides by the sums of its own rows and columns, so a rounded table still can't leak
(5e-14, 30 cells). The small day is 3.6 MB. In JavaScript, one shot takes 40 ms and the chances for *all* cells 52 ms. Par is 4.579%,
in Python 4.580%. Forward and backward agree within 1e-5. I clicked in it with a headless browser: `A/rain-golf.html`, try it. Changing the
*weather* or the mixing needs Python: that makes another table. Size is the limit: Eiffel at 1° would take
about 3.4 MB per day, so 48 MB for two weeks (estimate). A globe isn't supported.

**Another world must close its books.** If you only set rain to 0, the missing rain gets another name: the unexplained part of the
ball doubles from 3.3 to 6.8%. `imagine` leaves water that doesn't fall in its column, and takes away water that doesn't evaporate. Then
it stays 3.2% (ran). It gives an error if a cell would run dry (twice the rain did). The wind doesn't react to it, and the page must say so.

**Records** (ran, `prototype/library.py` and `evidence_records.py`). `library.run(track, weather, rain=where, mixing=3)` writes the
call down. It is only calculated when somebody asks for `.data`. The identifier is a checksum of everything that can change the numbers:

- the **source code** of the function and of all our modules that it imports. So nobody has to raise a version by hand;
- all settings, defaults too. That's why `track` writes them all out, instead of accepting `**settings`;
- the identifiers of the inputs; for files, the checksum of their contents.

Folder, date, computer, origin and licence are written down, but don't count. The functions themselves know nothing about records.

- **A box is complete.** `deposit` makes a folder with `result.nc` (CF attributes from `names.py`), `recipe.json`, the inputs or only
  their checksums, and **the code**: `model.py` is 16 kB, so the model travels with its result. For Rhine the box is 2 MB.
- **A figure or a page is enough.** The PNG and the golf page contain the whole recipe, and the sums of the result.
  `wam2layers repeat map.png --inputs <folder>` computes them again. `wam2layers cite map.png` lists every setting, also the guess of 300 km.
- **`repeat` tells code and numbers apart** (ran). After adding a remark to `model.py`: "other code, same numbers". With 10% less mixing: "other code,
  other numbers", exit code 1. With `--trust` it runs the code from the box, and gets the original numbers back.
- **Your own mixing rule** is recorded as text, and rebuilt from that text before use. So it can't secretly depend on the rest of your script.
  Running code from somebody else's box needs `--trust`: read it first.
- **Unknown arrays are refused** by `library.run`, with the name of the argument. `register` accepts an array too, with an origin and a licence.
- **`repeat` never uses the shelf.** The first version did, and then missed the changed byte: it returned the earlier result.

Cost: tracking Rhine takes 0.53 s, and 0.61 s with checksums, reading and writing (busy computer). Checksums run at 0.9 GB/s: about 2 s for the
2 GB of raw Eiffel data (calculated). A `World` is not a record. The page is: it knows its weather, hole and settings.

## 4. What is deleted or replaced

- **`config/` (924 lines), the CLI for preprocessing, tracking and figures, all YAML.** An experiment is a script or a record.
- **`model/` with its solvers, limiters and caps** (about 780 lines): `cap_outflow`, `cap_vertical_flux`, `fit_in_column`, `gains`,
  `losses`, MPDATA. The table can't lose or create water, so nothing needs repairing afterwards.
- **`AtmosphereData`, `ForcingData`, `OutputData`, `Simulation`**: plain datasets and one `Flow`.
- **`stores.py`, downloads, OPeNDAP and THREDDS, `monitoring.py`, `analyse/`**, and with them dask, distributed, pydantic, click,
  pandas (as a direct dependency), geopandas, regionmask, seaborn, cmocean, psutil.
- UKESM as a built-in source: somebody who needs it writes a recipe.

Old forcing files stay readable. Old configs and old output files don't.

## 5. The nine scripts

`A/run.sh purist gamer ...` runs a script in the root of `base` against the prototype.

| Script | | Remarks |
|---|---|---|
| purist | **ran** | reads stored layers instead of raw ERA5. Ceiling 350 lines, not 300 |
| performance | **ran** when the computer was free | agreement 6e-16 (asked: 1e-4). 1681 regions cost 280 times one (asked: < 400). While the pixel experiment was running: 533 and 1009 times, so then this check fails. No numba: scipy is the fast engine, adding up movements one by one the slow one |
| gamer | **ran**, with a page that you can play | par equals the score within 1e-9 (asked: 25%), because the caddy reads the same table. New check: a drought must not become "unexplained". `world.step()` returns a new world. 1.6 s when the computer is free |
| maintainer | **ran**, except the ceiling | five known answers, each notices its mistake. Refused: 1000 lines (2000), 10 packages (11), the map in the terminal |
| explainer | **ran**, except the page | eight processes; no gap; 100 000 drops misplace 11%. His page with processes inside a step is a wing: the core offers `Table.moved`. The table in the page adds the processes up |
| scientist | **ran**, without parcels | difference with the theory 0.009. His own mixing rule is one function. Parcels are in the wing `doubt`. The package keeps its name |
| toolmaker | expected | the core offers tracers as a dimension and any number of layers. `Recipe` must be written |
| librarian | **ran**, 8 s | from raw ERA5 to a repeated result: originals deleted, new process, changed byte noticed. `repeat` has no `--library` any more, see above. Refused: getting inputs from an address by itself |
| sceptic | after the wing `doubt` | the core offers: every assumption is an argument of `Flow` or `fewer_layers`. `reach` replaces his "unexplained like its surroundings", because that breaks the balance between the directions |

Refused for everybody: higher-order transport (section 8), a choice between solvers, calendars of 360 days inside the model
(a recipe converts times).

## 6. Cost to keep alive

About **10 to 14 hours a year** (a guess): dependencies 3, sources 4 (ERA5 changes names or units), the page 2, records 2, questions 2.
That fits in one hour a month, if `doubt` and any source beyond ERA5 have another owner.
The first to break: `sources/`, as always. Then the recipe format in `library.py`: old boxes must stay readable, so it needs one old
box as a test. `model.py` uses little that can change: `numpy`, `csr_array` and `splu`.

## 7. Who won and who lost

| Conflict | Decision | Evidence |
|---|---|---|
| purist: unexplained water always has an address / everybody: a useful answer | purist **lost**: first `repair`, then an address | 72% unexplained for Eiffel |
| purist: 300 lines / the repair | purist lost: 350 | the repair takes about 30 lines |
| gamer: change the world in place / librarian: nothing changes | librarian won; the gamer gets rewind for free | the replay is equal bit for bit |
| gamer: no files, no metadata / librarian: every result a record | both: the library wraps functions from outside, so a game never notices | `gamer.py` runs unchanged; its page is a record |
| librarian: no unregistered data in tracking / purist, gamer: any dataset | purist won: `track` takes any dataset, but only `library.run` gives an identifier, and that refuses unknown arrays | the scripts of six others pass plain datasets |
| gamer: accuracy may be 10% off / librarian: one engine | one engine, for games and papers | 24 hours of golf in 0.6 s |
| gamer: a live page / purist and explainer: no physics in the page | both: the table is data. The page is one engine less, not one more | same par within 0.03%; no leak |
| gamer: change the weather live / purist: the table never changes | purist won: another weather is another table. In the page you can only pour | 0.5 s in Python for the small day; for Eiffel, the times above |
| gamer: rain off is `rain = 0` / the books | gamer lost: `imagine`, and an error where the air would run dry | unexplained doubled |
| gamer: a fast first answer / purist: a short core | purist won: no faster table, but `fewer_cells` | 4.5 s at 1° |
| gamer: steps as long as the wind allows, everywhere / purist: 600 s | purist won for `track`. `World` uses the long ones (92 instead of 138 a day) | with 3600 s the purist's rain-out test fails its 1% |
| librarian: versions per function, and "draft" for uncommitted code / maintainer's hour | librarian gave up both: a checksum of the code, and the code in the box. Nobody can forget it | a changed `model.py` was noticed, and the box still repeated itself |
| librarian: every step on the shelf / speed and disk | librarian lost: only what you keep or deposit is stored; the steps before it are recipes | the box is complete without them |
| librarian: a result from a box, just like that / safety | librarian lost: code from a box needs `--trust` | none; a choice |
| purist: `**settings` in `track` / librarian: defaults in the record | librarian won: three names written out | a hidden default can't be recorded |
| gamer: `share` calculates and writes / librarian: results are values | librarian won: `page` returns text, `share` writes it | needed to put a recipe in the page |

The Eiffel table comes from `prototype/evidence_eiffel.py`; `base` ran with `prototype/base_eiffel.yaml`.

## 8. Weakest point

1. **Water spreads too much.** Upwind misplaced 4.6% for Eiffel (right-answer). A table with only positive kg can't be more accurate
   than first order. MPDATA and limiters depend on the tagged water itself, so they don't fit. This is the price of
   exact transposes, drops and many tracers. The only cure here is a finer grid.
2. **`reach` is a guess that matters**: 31% to 41% found evaporation. It needs a scientist, and made-up weather with a known error.
3. **Thin layers and poles.** One bad cell sets the step for everybody. Eight layers for Rhine worked (at most 16 steps per hour), but all 22
   levels needed steps shorter than 5 s, and stopped. A globe at 0.25 degrees probably does the same near the poles. Not tried.
4. **Twice as slow as `base`** for one region at full detail; `fewer_cells` hides that, and misplaces 4 to 9%. The movements for a globe take several GB per step (estimate).
5. **A page is only as good as its label.** A game with par 4.6% invites belief. The page shows "eaten by errors in the weather data" next to each
   score, but nobody has played it yet, and it has no coastlines.
6. **Identifiers change often.** Any edit in `model.py`, even a remark, gives every result a new one, and the shelf calculates again.
   The team prefers that to a change that nobody notices. Repeating was only tried on this computer; another processor or numpy may differ, hopefully below 1e-6.
   The code in a box still needs a numpy, scipy and xarray that can run it. `Flow(keep=...)` only saves time, but counts as a setting: the skeleton must move it.
7. The exam checks the bookkeeping, not the atmosphere. Equal answers from both directions prove nothing about ERA5. Nor does a repeated result: wrong is repeatable too.
