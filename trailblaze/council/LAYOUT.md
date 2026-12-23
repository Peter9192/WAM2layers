# The layout: moves of all water, and a net account of what the data can't explain

By the neutral architect. "Ran" means: with the prototype in `final/prototype` (moves.py, flow.py, exam.py, fast.py; here in `layout/prototype`), on 23 December,
on a busy computer. The prototype is part of this layout: where text and code differ, the code counts.

## 1. The idea

**First work out where all water moves, then follow the tagged part.** For each time step, `make_moves` says how many kg go from
each cell to each neighbour, to the ground, over the edge, and how much appears or vanishes without a reason. No number is negative.
Backward tracking is the same film with *from* and *to* swapped. Everything else (film, game, fast engine, ranges, records) reads the moves
or wraps `track`, and never touches the physics.

```mermaid
flowchart LR
  F[(any files)] -- recipe --> A[atmosphere<br>on levels]
  A -- to_layers --> B[forcing<br>in layers]
  S[(old layer files)] -- open_forcing --> B
  M[made_up] --> B
  B -- make_moves: all physics --> C[moves<br>kg from, to, per step]
  C -- "forward / backward" --> O[output<br>found, edge, in air,<br>appeared, vanished]
  E[exam: known answers,<br>30+ broken lines] -.-> A & B & C & O
  C -.-> W1[film, play, fast, table]
  O -.-> W2[library, doubt]
```

Three kinds of data, all plain xarray datasets: **atmosphere**, **forcing**, **output**. A workflow is a script of ten lines. This is Peter's
taste, and the attacks gave no reason against it. The three classes, the YAML config and the command line go.

## 2. The files

| `src/wam2layers/` | Purpose | Ceiling | May import |
|---|---|---|---|
| `__init__.py` | public names only | 40 | all of the core |
| `moves.py` | the physics: `Moves`, `PROCESSES`, `make_moves`, `changes`, `forward`, `backward` | 230 (now 174) | numpy |
| `flow.py` | grid, time steps, `Flow`, `track`, `budget`, `misplaced`, checksum of the code | 260 | numpy, xarray, `moves`, `forcing` |
| `forcing.py` | the contract and its check, `to_layers`, `open_forcing` (also version 3 files), `made_up` | 230 | numpy, xarray |
| `atmosphere.py` | the reader: `Recipe`, `open_atmosphere`, units, signs, intervals, `humidity`, `DataError` | 270 | numpy, xarray |
| `recipes/` | `era5.py` (with its table of levels), `cmip6.py`. The only place that names a dataset | 130 | `atmosphere` |
| `regions.py` | `region` (box, mask, shapefile), `during` | 110 | numpy, xarray |
| `exam.py` | known answers, the list `MISTAKES`, `exam` | 330 | the core |
| **Core** | `base` has 5138 | **1600** | numpy, xarray, netcdf4 |
| `wings/` | one file or folder per wing. Nothing in the core imports it | no ceiling | everything |

Only `forcing.py`, `atmosphere.py`, `regions.py` and wings open files. Nothing in the core writes them: `output.to_netcdf()` does. One test checks the
imports and the ceilings. matplotlib, numba, zarr and gcsfs are extras.

**In the skeleton:** the whole core, the scripts and tests. `moves.py`, `flow.py` and `exam.py` exist; the reader is `designs/C/prototype/recipe.py`; shapefiles are in
A's prototype. Still missing in the prototype: warnings, attributes, `exam()` as a function,
`unexplained_weather` (see `alarm.py`), readable formatting. So the real work is the reader, its exam and the deleting. If time runs out, `cmip6.py` and shapefiles go first, in that order; not the exam.

## 3. The step

`final/prototype/moves.py` is complete. Arrays are [layer, latitude, longitude]; layer 0 at the ground, latitude from north to south.

```python
@dataclass
class Moves:                # all in kg per step, all >= 0
    before, after           # water in each cell at the start and the end
    between                 # {process: (axis, on, back)}
    rain, evaporation, edge_out, edge_in, appeared, vanished     # [L, M, N]
    held_back               # part of the wind that could not blow; a number
    reverse                 # the same water played backward (cached)
```

`on` goes from a cell to the next one along the axis (0 up, 1 south, 2 east), `back` comes from it; both are stored at the first cell, on the grid's own size.
Whatever the process, there is one stencil:

```python
net = back[..., None] * np.roll(share, -1, axis) - on[..., None] * share
change = net - np.roll(net, 1, axis)          # around the earth: nothing extra; at an edge on and back are 0
```

And following a tag is this (tags last: [L, M, N, tag]; `books` are [M, N, tag]):

```python
def forward(moves, kg, tag, books):           # kg of tagged water
    cells, ground, edge = carry(moves, part(kg, moves.before - moves.vanished), tag)
    books["found"] += ground; books["edge"] += edge; books["tagged"] += moves.evaporation.sum(0)[..., None] * tag
    return cells

def backward(moves, chance, tag, books):      # part of the water that becomes the tagged rain: the transpose
    cells, ground, edge = carry(moves.reverse, chance, tag)
    earlier = part(cells, moves.before - moves.vanished)
    books["found"] += ground; books["edge"] += edge; books["tagged"] += moves.rain.sum(0)[..., None] * tag
    books["appeared"] += (moves.appeared[..., None] * chance).sum(0)
    books["vanished"] += (moves.vanished[..., None] * earlier).sum(0)
    return earlier
```

`make_moves(before, after, east, south, rain, evaporation, mixing=3, seconds=None, wraps=False)`, in this order:

1. **Rain** leaves each layer in proportion to `min(before, after)`: it must be there forward and backward. **Evaporation** enters layer 0.
2. **Wind**: kg through a side = mean flux of its two cells x length of the side x seconds. No cell gives more than it had, or gets more than it has
   afterwards. The rest is held back.
3. **Exchange**: what the layers below lack comes down. What the whole column lacks is spread over the layers by their water.
4. **Mixing**: `mixing * |exchange|` both ways, at most complete mixing. Or your function `(water, net, seconds) -> kg` [L, M, N], through the top of each layer.
5. **Unexplained** is the rest: `appeared` or `vanished`, never both in one cell.

- **Time.** States are at the times of the forcing, linear in between. Winds are taken in the middle of a step. **Rain and evaporation are the mean of the
  interval that ends at their label**, constant within it. A tag multiplies the rain with the same label, so the first label is never used.
- **Steps** are at most `longest_step` (600 s). An interval is split in 2, 4, ... 16 until no wind is held back. What is still held back is
  in the output's attributes, with a warning. `make_moves` raises an error if a step rains more than there is; then the interval is split too.
- **Edges.** All cells are real. Water crosses the outer sides with the flux of the last cell; that is `edge`. Longitudes around the earth are recognised.
- **One earth.** Winds and areas use one radius (6371 km). `base` has 0.1% less for winds.

## 4. Unexplained water: "net"

Water that appears has no tag. Water that vanishes **leaves its tag behind**. Backward, `unexplained = appeared - vanished`.

| Ran | found | edge | in air | appeared | vanished | unexplained |
|---|---|---|---|---|---|---|
| Rhine, 11 h of rain | 6.7% | 5.4% | 81.4% | 20.7% | 14.2% | **6.5%** |
| Eiffel | 36.9% | 44.3% | 2.9% | **133%** | **117%** | **15.9%** |
| Sceptic's storm, clean / hourly noise | 66.2 / 66.2% | 5.9 / 6.0% | 27.9 / 27.8% | 0 / 25% | 0 / 25% | 0 / 0.0% |
| ... half the evaporation missing (truth 33%) | 33.1% | 8.1% | 26.1% | 32.7% | 0 | **32.7%** |
| Purist's still air, rain half of what evaporates | **170%** | 0 | 15% | 0 | 85% | **-85%** |

This is an accounting rule, not physics. It wins because it is the only one of the four that passes noise *and* keeps both directions equal *and* has no
parameter. Its price is in the table. The 16% of Eiffel is a small difference between two large numbers. A lasting error gives more than 100% found. Therefore:

- The output has `appeared` and `vanished`, never one map called "unexplained". `budget` adds the net, with its sign.
- `track` warns if the net is above 25% or below -5% of the tagged water. These limits are my guess.
- `Flow.unexplained_weather()` is the alarm for bad *input*: unexplained water of all columns, added up over 12 hours, as part of all water. Warn above 15%. On the three
  test days it is 5, 11 and 12%; with a reversed wind 20 to 116%, with rain 24 times too large 34 and 139%. Half an east wind gives 7% in West Africa: missed (ran, `alarm.py`).
- Another rule is a change of the moves, in a wing. C's "apart" is `replace(m, edge_out=m.edge_out + m.vanished, vanished=0 * m.vanished)`; it gave
  19.4% on the Rhine, as C has it (ran).

## 5. Objects and functions

```python
atmosphere = open_atmosphere(files_or_dataset, recipe, trust=())   # q, u, v, p_top, p_bottom [time, level, M, N]; ps, rain, evaporation
Recipe(q, u, v, rain, evaporation, surface_pressure, surface={}, total_water=None, edges=None, prepare=None)   # names or functions
forcing = to_layers(atmosphere, layers=2)      # 2: one border, 0.72878581 * ps + 7438.803 Pa as in version 3; n: equal parts of ps; or a list of borders as parts of ps
forcing = open_forcing(path_or_dataset)        # new names or version 3; an error names what is missing
forcing = made_up(hours, latitude, longitude, water, east, north, rain, evaporation, every=1)    # winds in m/s
region(box | mask | shapefile | array, grid) -> [latitude, longitude], 0 to 1
during(forcing, start=None, stop=None) -> [time], 1 for intervals that lie between start and stop

flow = Flow(forcing, mixing=3, longest_step=600, keep=False)       # .area [M, 1], .seconds, .moves(i) -> list, .unexplained_weather()
flow.track(rain=tag | evaporation=tag, air=None, every=None, engine=moves) -> output
track(forcing, rain=None, evaporation=None, air=None, mixing=3, longest_step=600, every=None, engine=moves) -> output
budget(output) -> kg per tag;  misplaced(a, b) -> 0 to 1
exam(mistakes=False) -> [Check(name, passes, message, notices)];  MISTAKES: [Mistake(name, file, right, wrong)]
```

- **forcing**: `water` [kg m-2], `east`, `north` [kg m-1 s-1] (time, layer, latitude, longitude); `rain`, `evaporation` [kg m-2 s-1] (time, latitude, longitude), both positive.
- **tag**: 0 to 1, a number or DataArray with any of time, latitude, longitude, and at most one other dimension: the tracers. A dict becomes the dimension `tag`.
  Rain goes back, evaporation forward; both at once is an error. `air` is tagged water in kg m-2 at the start (forward) or the end (backward). So `in_air` of one run
  is `air` of the next, in the same direction.
- **output** [kg m-2]: `tagged`, `found` (backward: evaporation; forward: rain), `edge`, `appeared`, `vanished` (latitude, longitude, tag; with `every` also time), `in_air` (also layer), coordinate
  `area` [m2]. found + edge + in_air + appeared - vanished = tagged. Each variable has units, long_name, description.
- **Attributes of the output**: every setting with its value (a function as its source text), first and last time, number of steps, held back, the version,
  and a checksum of `moves.py`, `flow.py`, `forcing.py` and `atmosphere.py`. A `mixing` that hides values (a closure) is refused: write the number in the function.
- **engine**: any module with `forward` and `backward` as above. It may keep its own arrays on a `Moves`, as `fast.py` does.
- With `keep`, moves stay in memory: 60 MB for the Rhine day, about 40 GB for Eiffel (calculated), so not there.

**The reader** gets C's rules: units and order from the file, errors that name the user's variable, `trust`, dew split off before averaging, and intervals from
bounds or labels (anything unclear is an error). It opens one day at a time: `for day: to_layers(open_atmosphere(day_files, era5)).to_netcdf(...)`. No dask.

## 6. The conflicts

| Conflict | Side taken | Evidence | Who lost |
|---|---|---|---|
| Unexplained water: repair (A), net (B), apart (C) | **net** | it passes the noise tests of sceptic, scientist and purist; "apart" leaves 72% of Eiffel unexplained (ran by three members); the repair moves water against the wind and hides a reversed wind (54.7 to 2.1%) | purist (repair), scientist, sceptic and toolmaker ("apart"); two of them now ask for net |
| How moves are stored: sparse matrix (A), signed fluxes (C), sides (B) | **two positive arrays per process, on the grid** | backward is a swap, without signs; one stencil for wind, exchange and mixing. Filling the matrix took most of A's 70 s; here Eiffel took 29 to 74 s on a busy computer | purist's one table; it is a wing |
| Where the tag sits, and which engine | **last in memory; numpy in the core; the engine replaces the whole step** | numpy: 16 regions cost 5.2 times one. My first hook covered only the stencil: 11.6 times with numba. With the whole step the check of 4 passes | performance: no numba in the core |
| Rain at its label (A, B, `base`) or over the hour before | **over the hour** | half an hour late tags 13.6% more rain (ran), 16% misplaced for 6-hourly data | nobody defends the old way |
| Is the weather one object with all levels, or a step to layers first? | **two datasets** | six scripts start from layers. Still any number of layers from one atmosphere | scientist and toolmaker: layers aren't part of the method |
| Reader in the package or in wings? | **in the package** | one reader found that `main` moved CMIP water the wrong way. The exam must break its lines too | maintainer |
| 1000 lines | **1600** | reader and exam, which he wants himself, need 600 | maintainer; the ceiling is now honest (it counts all files but wings) |
| Single runs | **allowed** | seven of nine scripts need them | sceptic |
| Better transport (MPDATA) | **no** | it depends on the tag: no transpose, no many tags. Price: 4.6% misplaced on Eiffel | accuracy. Finer cells are the cure |
| Version by hand (`RESULTS`) or checksum | **checksum, in every output** | the counter missed a change of 15% | maintainer; he agrees |
| Records, ranges, pages in the core? | **wings** | all three ran or can run on `track`, `Moves` and `Flow` | librarian, sceptic, explainer |

**Against Peter's taste:** no config file and no commands. **For it:** the three kinds of data, stencils on arrays the size of the grid, reasons next to
the code, warnings that can be overruled.

**Vetoes:** nobody used one. Conditions that are met: performance (no core for one tag at a time), librarian (no hidden `mixing`, an identifier with the code),
scientist (no repair of winds). The maintainer's `<= 1000` is refused.

## 7. The wings: their files and hooks

All under `src/wam2layers/wings/`, with `tests/wings/test_<name>.py`. Scripts: `scripts/council/<name>.py`.

| Wing | Files | Hooks |
|---|---|---|
| sceptic | `doubt.py` | `to_layers(air, n)`, `Flow(mixing, longest_step)`; a subclass of `Flow` whose `moves(i)` changes the moves; C's `finer` for cells |
| librarian | `library.py` | wraps any function of the core; attributes and checksum of the output. A's code |
| toolmaker | `sources/` (`arco.py`, `ukesm.py`), `questions.py` (moving regions) | `Recipe(prepare=, edges=)`, dicts of tags |
| scientist | `parcels.py` | reads the atmosphere; returns an output, so `budget` and `misplaced` work. Imports nothing from `moves` or `flow` |
| explainer | `film.py`, `page/`, and `docs/` | `flow.moves(i)`, `changes(moves.reverse, chance)`, `PROCESSES` |
| purist | `table.py` | writes the moves as one sparse table [from, to]; the whole model again in 100 lines, as a second opinion for the exam |
| performance | `fast.py`, `every_pixel.py` | `engine=` |
| gamer | `play.py`, `golf.html` | `flow.moves(i)`, `forward`, `backward`; moves as whole numbers in a page |
| maintainer | `.github/`, `tests/test_ceilings.py`, `wings.toml` | `exam()`, import rules, releases, "no owner, no merge" |

`changes` on reversed moves calls what *leaves* "rain": there that is the evaporation. The film needs these four lines (ran: gap 2e-17, and hiding any of the eight processes shows):

```python
change = changes(m.reverse, chance)
change["evaporation"] = change.pop("rain")
change["rain"] = m.rain[..., None] * tag
change["unexplained"] = m.vanished[..., None] * earlier - m.appeared[..., None] * chance
```

## 8. The nine scripts (`final/<name>.py`)

| Script | Status | What changed, or is refused |
|---|---|---|
| purist | **skeleton** (ran with the prototype) | "at most 300 lines" is now `moves.py` <= 230. He starts from layers, not raw ERA5 |
| maintainer | **skeleton** | 1600 lines, not 1000; the exam must break all four files. Tagged rain within 1e-5 instead of 1% |
| toolmaker | **skeleton** | a call for layers in between; the 15% alarm replaces "unexplained is not hidden" |
| scientist | wing `parcels`; its theory ran (0.009 off, 0.02 allowed) | `unexplained > 0` became "not zero": the sign is a result |
| performance | wing `fast`; checks 1 to 3 and 16 regions ran | 1681 regions: 474 times one with 4 threads (limit 400); needs blocks of tags |
| explainer | wing `film`; paper case and named processes ran | `unexplained` is hidden too now; drops may get heavier |
| gamer | wing `play`; 1300 steps per second with three colours (asked: 300) | par equals the score. No rain means `imagine`, which also changes the water |
| sceptic | wings `doubt`, `parcels` | refused: that a single run can't exist |
| librarian | wing `library` | refused: identifiers for everything inside the core. The output has settings and checksum |

**Not tried:** raw ERA5 through this core, a globe, and the parts of scripts that need a wing or the reader (those are only checked for syntax).

## 9. Deleted from `base`, and names

**Deleted:** `config/`, `cli/`, `model/` (solvers, limiters, caps), `track/`, `forcing/`, `output/`, `analyse/`, `conventions/`, `utils/`, `stores.py`, `atmosphere/`
(its physics moves to `atmosphere.py` and `recipes/`; `arco` and `ukesm` wait for the toolmaker); `configs/`, `example_config.yaml`; old tests except the data. Dependencies: pydantic, click, pyyaml,
dask, distributed, scipy, psutil, regionmask, geopandas, seaborn, cmocean. Gone as features: restart files (`in_air`), MPDATA, OPeNDAP, downloads, progress logs, `gains`, `losses`.

| Old | New | | Old | New |
|---|---|---|---|---|
| `s`, `s_lower`, `s_upper` | `water` (layer) | | `kvf` | `mixing` |
| `fx`, `fy` | `east`, `north` | | `timestep` | `longest_step` |
| `precip`, `evap` | `rain`, `evaporation` | | `e_track`, `p_track` | `found` |
| `s_track` | `in_air` | | `tagged_precip` | `tagged` |
| `fz` | `exchange` | | `tagging_region`, `tagging_dates` | `region`, `during` |
| `backtrack`, `forwardtrack`, `Simulation` | `track`, `Flow` | | `losses` / `gains` | `edge` / `appeared`, `vanished` |

## 10. Is the skeleton right?

1. **Exam**: all known answers pass; every one of the 30 mistakes of the prototype is noticed (ran: 0 missed), **plus at least eight in `atmosphere.py` and `forcing.py`**: south wind turned, humidity
   factor, order of layers, dew, interval of rain, order of latitudes, border of layers, total water. A `made_up` atmosphere on levels with known layers is needed for them.
2. Every step: before + in - out = after within 1e-12, nothing negative. Output adds up within 1e-9. Forward equals backward within 1e-9, for 1, 2 and 8 layers.
3. Tagged rain equals rain x region x area in the input within 1e-9.
4. **Reader**: ERA5 on model and pressure levels against the layers of `base` within 1e-6; the toolmaker's disguise within 1e-4.
5. **Rhine**: found 6.7, edge 5.4, in air 81.4, unexplained 6.5%, each within 0.1 point.
6. **Eiffel**, one cause at a time (ran, 480 s; `eiffel.py`, `against_base.py`):

| | found | edge | in air | unexplained | misplaced next to `base` | next to `main` |
|---|---|---|---|---|---|---|
| `base` | 42.4% | | | hidden | 0 | **2.33%** (`main`'s wind limit) |
| new core with two old habits: appeared water is like the rest ("spread"), rain half an hour late | 42.6% | 53.8% | 3.6% | hidden | **0.44%** | 2.36% |
| ... rain in the right hour | 42.5% | 54.0% | 3.6% | hidden | 0.68% | 2.51% |
| ... and "net": **the layout** | 36.9% | 44.3% | 2.9% | 15.9% | 3.62% | 4.76% |

   Steps of 240, 480 and 600 s give the same within 0.02 points. Tagged rain is 1.003 times that of `main`. The scientist got 36.9, 44.3, 2.9 and 16.0% with C's moves, independently.
   `base`'s map is kept in `final/prototype/base_eiffel.npz`. What makes up the last 0.44% isn't separated: real outer cells, one radius, and rain by the smallest water are left. "Spread" is only in `eiffel.py`.
7. Eiffel in a minute (ran: 29 to 74 s on a busy computer, 1.8 GB). The whole test suite in a minute.

## 11. Minority opinions

- **Purist (for the repair):** "You keep an address that can be -85%. My places can't be negative, and all of them mean something. A guess of 300 km that is printed is more honest
  than a rule without a parameter that finds 170% of the rain."
- **Sceptic:** "Your alarm at 25% is invented. Eiffel has 133% appearing and 117% vanishing, and you print 16%. That isn't an answer; it is luck that they cancel. Show the range, or
  show nothing."
- **Maintainer:** "Every design started at 1000 lines and grew. You write 1600 with nine wings next to it, and I am the only owner in sight."
- **Performance:** "The step exists twice from day one: numpy and numba. C's fast version was 39% wrong before somebody looked. Put one fast version in the core."
- **Scientist:** "Upwind smears as much as mixing does, and you closed the door on better schemes for an exact transpose, which proves nothing about the atmosphere."
- **Explainer:** "I still can't say in one honest sentence why a tag stays when its water vanishes."
- **Old users:** "Nobody asked us." True.

## 12. What would make us regret this in two years

1. **A scientist shows that "net" is wrong**, for example with a weather model that has tagged water. Published numbers then change by 12% for Eiffel. The rule is in four lines of
   `forward` and `backward`, which limits the damage.
2. **A globe.** Cells near the poles need far more than 16 parts per interval, and one bad cell sets the step for all. Not tried.
3. **A need for less smearing** that finer cells can't pay (8 times the work per halving).
4. **Wings without owners** that break silently, and make the package look dead.
5. **The YAML users** stay on version 3, and we maintain two models after all.
6. My exam and its mistakes were written by the same hand. A real bug will be of a kind that isn't in the list.
