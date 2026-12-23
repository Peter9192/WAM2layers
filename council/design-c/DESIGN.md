# Design C: the moves of all water

Team: scientist (lead), sceptic, toolmaker. Written by the scientist, amended by the sceptic and then the toolmaker. The prototype in `C/prototype` ran;
the package and its nine scripts have not been built. "Measured" means: with that prototype, on the small Rhine case.

## 1. The idea

1. **First work out where all water moves, then follow the tagged part of it.**
2. A *method* turns weather into **moves**: for each time step, how many kg go from where to where (cell, layer,
   ground, edge). What the weather data can't account for is a move too, called *unexplained*.
3. Following a tag only multiplies and adds. Backward tracking is the same function with the film reversed, so it is
   the exact transpose of forward, without a second model.
4. A tag is a question: which rain, evaporation or air, where and when. It decides the direction, and there can be one or 1681 at once.
5. A single run is a *run*; an *answer* is many runs: every combination of the ends of our assumptions, finer cells, and a second method. Only an answer has a range, and the range itself is tested on weather with a known truth.

```mermaid
flowchart LR
  D[(any files)] -- recipe --> W[weather<br>checked, all levels]
  W -- "method: Layers(2, mixing)" --> M["moves<br>kg from, to, per step"]
  T["tags: rain / evaporation / air"] --> F
  M --> F["follow<br>forward, or reversed"] --> R["run<br>found, edge, in air, unexplained"]
  W -- "method: Parcels" --> R
  A[assumptions<br>value, range, reason] --> ASK[ask] --> R
  R --> N["answer<br>range, causes, budget"]
  K[known answers] --> E[exam, with mistakes] --> M
```

## 2. Package layout

The import name stays `wam2layers`: papers cite it. The scientist gave that up.

| File | What | Lines (guess) |
|---|---|---|
| `__init__.py` | the public names, nothing else | 40 |
| `core/moves.py` | `Moves`, `make_moves`, `Moves.reversed`. **numpy only** | 200 |
| `core/follow.py` | `changes`, `follow`, the text and equation of each process. **numpy only** | 130 |
| `weather/conventions.py` | names, units, signs, order; the one check with units; `DataError` | 120 |
| `weather/recipe.py` | `Recipe`: which variable is what; reads units, order, longitude, calendar and intervals | 185 |
| `weather/open.py` | `open_weather`, `made_up`; reads one input time at a time | 130 |
| `weather/levels.py` | pressure at the edges of levels, humidity, negative humidity, total water | 110 |
| `weather/recipes/` | `era5` 70, `arco` 50, `version3` 30 (old layered files), `cmip6` 15. UKESM becomes an example outside the package | 165 |
| `methods/layers.py` | `Layers(count, mixing, cells)`, `kvf`: levels to layers, finer cells, then `make_moves` | 180 |
| `methods/parcels.py` | `Parcels(number, seed)`: random walkers. Imports nothing from `core` or `layers` | 230 |
| `tags.py` | `rain`, `evaporation`, `air`; boxes, masks, files, moving regions | 130 |
| `link.py` | `link`, `follow`: the loop, substeps, the run as a dataset, `budget`, `misplaced`, `compare`; warns if too much water is unexplained | 205 |
| `assumptions.py` | the one list: value, range, reason. The only place with defaults | 100 |
| `ask.py` | run all combinations and the finer cells; `Answer`, causes, agreement | 210 |
| `exam.py` | four cases and their mistakes; `storm` with its own way to calculate the truth | 310 |
| `figures.py` | one map, one answer, always with what it can't show | 120 |
| **Total** | | **2565** (`base`: 5132) |

Dependencies: numpy, xarray, netcdf4. Extras: `figures` (matplotlib), `regions` (geopandas, regionmask; for shapefiles),
`fast` (numba), `remote` (zarr, gcsfs). dask, pydantic, click, cartopy and seaborn go.

Wings, outside this count: `fast.py` (numba; 90 lines in the prototype), `film.py` with a page, `library.py`, `play.py`.

**Who may import what** (tested): `core` imports only numpy. `weather` imports no method. Only `weather/open.py`, `tags.py` and
wings open files. Names of datasets occur only in `weather/recipes/`.

## 3. Objects and functions

```python
weather = open_weather(files_or_dataset, recipe, trust=())   # or made_up(...); a plain dataset with the agreed names also works
tags = rain(where, when, until=None)                  # or evaporation(...), air(...); a dict of them: several at once, in one direction
method = Layers(2, mixing=kvf(3), cells=1)            # mixing: any function that gives kg per step; cells=2: each cell in 2 x 2
link_ = link(weather, method, timestep=None, engine="numpy")   # .moves, .load() keeps them, .follow(tags), .shared(a, b), .unexplained
run = follow(tags, weather, method=None, every=None)  # short for link(...).follow(tags); method=None: from the assumptions
kg = budget(run)                                      # totals per tag, in kg
answer = ask(tags, weather, assumptions, method=Layers)   # .found .share(where) .budget: low, high; .causes .runs .figure()
exam(method, mistake=None)
```

**Weather**, for each input time; latitude from north to south, longitude -180 to 180:

| | Dimensions | Units |
|---|---|---|
| on levels: `q`, `u`, `v`, `p_top`, `p_bottom` | level, latitude, longitude | kg/kg, m/s, Pa |
| or in layers: `water`, `east`, `north` | layer (from the bottom), latitude, longitude | kg m-2, kg m-1 s-1 |
| `rain`, `evaporation`: both positive, mean over the interval that **ends** at `time` | latitude, longitude | kg m-2 s-1 |

**A recipe** says which variable is what. Everything else is read from the data:

```python
cmip6 = Recipe(q="hus", u="ua", v="va", rain="pr", evaporation="hfls", surface_pressure="ps",
               surface=dict(q="huss", u="uas", v="vas"))
```

- A name may also be a function of the dataset. `edges(level, ps)` gives the pressures around levels that aren't pressures.
  `prepare(dataset)` is for what a list can't say, such as winds on another grid.
- **Units** come from the file. An unknown unit, or a size that no weather has, is an error that names *the user's* variable. Who
  knows better says `trust=["pr"]`. That is needed for a small domain without rain, for example.
- **Rain and evaporation** are averaged over the intervals between the weather times, with the bounds in the file. Without bounds, a
  label between two weather times is the middle, and a label on every weather time is the end. Anything else is an error.
- **Dew** is split off before averaging, because afterwards it has cancelled against evaporation.
- **Sizes can't show a wind that is turned around, but the unexplained water can.** `link` adds up all unexplained water per
  column over 12 hours, and warns above 15%.

**Run**: a plain dataset. `found` (backward: evaporation; forward: rain), `edge`, `unexplained`, `tagged` [tag, time, latitude,
longitude] and `in_air` [tag, layer, latitude, longitude], in kg m-2. All settings are in its attributes. Without `every`, there is no `time`. A
single tag gives no `tag` dimension, except when the user's mask has one.

**A new method** is any object with `link(weather, timestep)`, which returns something with `follow(tags)`. A new mixing rule is just
a function: it gets `layers.water`, `layers.net` (the net exchange) and `layers.seconds`, and returns kg per step. (The prototype only
passes the net exchange.) Both live in the user's script.

### From runs to an answer

An assumption has a value, two ends and a reason. By default there are three: mixing (0 to 10), layers (2 to 8), and unexplained water
(apart, or like its surroundings). `ask` does this:

1. Run the values themselves, and **every combination of the ends**: 9 runs. One at a time is not enough (see below).
2. Run the lowest, the central and the highest again with each cell divided in 2 x 2. Water and winds stay the same, so
   only the smearing by the grid changes. **Three times that change is added to the range.** Theory says
   two (the error halves with the cells); the third is a margin, because the lowest and the highest run needn't have the largest error.
3. `causes` says how much of the map each assumption moves, and the grid is one of them. A cause that moves nothing is reported as such.
4. `unexplained` gets a range too, from zero (like its surroundings) to all of it.

A run has no range, and says so: its attributes and every figure state "one run, no range", with the assumptions that it used.

**The exam** has four cases. Each mistake is a changed copy of the core; the exam must refuse it.

| Case | Truth from | The only one that notices |
|---|---|---|
| steps on paper, east and south | pen and paper | nothing; it is there to explain |
| rain from the coast | formula | nothing; it is there for theory |
| storm: the upper layer blows three times as fast | points that move exactly, without a grid | no mixing |
| wild random weather | adding up; nothing negative; share at most 1; both directions agree | any limit removed, hidden unexplained water, wrong division, up and down swapped |

### The central step (runs, from `C/prototype/moves.py`)

`before`, `after` [L, M, N] in kg. `east` [L, M, N+1] and `south` [L, M+1, N]: kg per step through the sides, including the outer sides.
`outflow`, `upstream` and `hold_back` are 3 to 8 lines each.

```python
def make_moves(before, after, east, south, rain, evaporation, mixing, periodic=False):
    """Complete the table: rain per layer, exchange between layers, and what stays unexplained.

    All in kg per step; rain and evaporation [M, N]. mixing(net) gives the extra exchange, both ways, from the
    net exchange, for example lambda net: 3 * abs(net).
    """
    mean = (before + after) / 2
    held = np.minimum(before, after)  # the same forward and backward
    to_ground = rain * held / held.sum(0)  # rain takes from each layer in proportion to its water
    from_ground = np.zeros_like(before)
    from_ground[0] = evaporation

    # No cell gives more than it had, or receives more than it has afterwards.
    give, take = before - to_ground, after - from_ground
    if min(give.min(), take.min()) < 0:
        raise ValueError("More rain or evaporation in one step than the air holds: take a shorter step")
    leaving, arriving = outflow(east, south), outflow(-east, -south)
    may_give = give / np.maximum(leaving, give)  # 1 if there is enough
    may_take = take / np.maximum(arriving, take)
    east, south, held_back = hold_back(east, south, may_give, may_take, periodic)
    leaving, arriving = outflow(east, south), outflow(-east, -south)

    # The exchange between the layers explains as much of the change as it can. What is then left of a column is
    # spread over its layers, in proportion to their water.
    residual = after - before - (arriving + from_ground - leaving - to_ground)
    spread = mean / mean.sum(0) * residual.sum(0)
    net = np.cumsum(residual - spread, axis=0)[:-1]  # downward
    room = np.maximum(np.minimum(give - leaving, take - arriving), 0)
    sides = np.full((len(before), 1, 1), 2.0)
    sides[0] = sides[-1] = 1
    limit = np.minimum((room / sides)[:-1], (room / sides)[1:])
    net = np.clip(net, -limit, limit)
    extra = np.minimum(mixing(net), limit - abs(net))
    down, up = np.maximum(net, 0) + extra, np.maximum(-net, 0) + extra

    into = np.zeros_like(before)
    into[:-1] += net
    into[1:] -= net
    return Moves(before, after, east, south, up, down, from_ground, to_ground, residual - into, periodic), held_back


def changes(tagged, moves, unexplained="apart"):
    """What each process does to the tagged water, in kg. The step only adds these up.

    unexplained: "apart" (it is an address of its own) or "like its surroundings" (water that disappears without
    a reason went where the rest of the cell went; backward: it came from where the rest came from).
    """
    vanishes = np.maximum(-moves.unexplained, 0)
    if unexplained == "apart":
        share = tagged / moves.before  # water is well mixed within a cell
    else:
        share, vanishes = tagged / (moves.before - vanishes), 0 * vanishes
    from_x, from_y = upstream(share, moves.east, moves.south, moves.periodic)
    east, south = moves.east * from_x, moves.south * from_y
    down, up = moves.down * share[..., 1:, :, :], moves.up * share[..., :-1, :, :]
    exchange = np.zeros_like(tagged)
    exchange[..., :-1, :, :] += down - up
    exchange[..., 1:, :, :] += up - down
    return {
        "wind": east[..., :-1] - east[..., 1:] + south[..., :-1, :] - south[..., 1:, :],
        "exchange": exchange,
        "to ground": -moves.to_ground * share,
        "unexplained": -vanishes * share,
    }, through_edge(east, south, moves.periodic)


tagged = tagged + sum(changes(tagged, moves)[0].values()) + tag * moves.from_ground   # that is a step
```

**Time steps.** Moves are always safe: a cell gives at most what it has, and receives at most what it holds afterwards. That
second half is what backward needs. What is held back isn't lost: the balance puts it under *unexplained*. So a step that is too long
shows up in the answer instead of in a log. `link` splits a step until nothing is held back, at most 16 times. The report says
how much was held back; above 1% of the wind it stops, unless overruled. Near the poles this will happen on a global grid.

**Unexplained water.** `after - before - everything known`, per cell. It is an address of its own (`"apart"`), or it gets the
composition of its surroundings, as in `main` backward. You can have two of these three:
every kg adds up, both directions agree, nothing is unexplained. All three need weather with a closed balance.

**Edges.** All cells are real. Water leaves or enters through the outer sides, and that is `edge`. The ring of cells that `main` empties is gone.
On a whole globe, east and west are joined, and nothing passes the poles.

**Backward is the transpose.** Forward divides a move by the water at its start, backward by the water at its end. `after` of one step
is `before` of the next, so a chain of moves gives the same kg from both sides. This holds for `"apart"`, and for any mixing rule that depends on the weather only.

### Measured

| | |
|---|---|
| Against `base` (same steps of 300 s, same rain, unexplained like its surroundings) | sources **0.05% misplaced**, tagged rain equal to 1e-8 |
| The same, unexplained apart (our default) | 1.1% misplaced |
| Where the Rhine's rain comes from | 6.4% found, 4.7% edge, 69.5% still in the air, **19.4% unexplained** |
| Budget of the tagged water; of all water per cell | 1e-16; 3e-16 |
| Box to Rhine, forward against backward | equal to 1e-15, for 1, 2 and 8 layers and four kinds of mixing |
| ... with one wind reversed in one direction | 46% off, so the check can fail |
| ... with unexplained like its surroundings | 2.2% off |
| 300 random cases far beyond ERA5 (32 to 99% of the wind held back) | no cell gives too much; both budgets close; directions agree |
| Known answers: nine cells on paper; steady wind with rain | exact; 0.009 off (allowed 0.02) |
| Storm, truth 0.1512 of the rain from a box upwind (mixing 6): cells whole, halved, in four | 0.1448, 0.1477, 0.1492: it converges to the truth |
| ... range over mixing 0 to 10, without finer cells | 0.077 to 0.153: contains the truth for mixing 3 and 6, **misses it for 0 and 10** |
| ... with 3 x the effect of finer cells | 0.067 to 0.163: contains all four (with 2 x: still misses 0 and 10, by about 1%) |
| ... pretending to be sure that mixing is 0 | 0.077: misses, as it should |
| Rhine, stored: smearing by the grid, whole cells against cells in four | **7.0% misplaced**; halved cells 2.9% |
| Rhine, raw: found, one assumption at a time | 6.1 to 6.8% |
| ... every combination | 6.1 to **7.5%**: eight layers without mixing, unexplained like its surroundings |
| Unexplained, all water in 22 h, added up per cell over 5 min, 2, 11 and 22 h before we look | 22, 18, 9 and **6%** |
| 14 deliberate mistakes in the core | all refused by the exam |
| One ERA5 recipe on pressure levels and on model levels, against the layers or columns that `base` stored | equal to 1e-7, 5e-7 |
| ERA5 disguised as an unknown model (names, units, calendar, both axes) | the same map, to 1e-15; two halves add up to the whole |
| ERA5 written as CMIP6 does (6-hourly, 3-hourly mean fluxes, labels in the middle), against the layers of `base` | 0.46% misplaced: `huss` and no total water |
| ... with the south wind reversed; with rain one interval late | 47%; 29% misplaced, so the check can fail |
| ... 6-hourly instead of hourly weather, same recipe | 7.6% misplaced |
| All water unexplained in 11 h, on three days: right; south wind reversed; east wind reversed | 2 to 6%; 6 to 56%; 22 to 34% |
| A variable 1000 times too large or small | always refused, for all 9. Rain 100 times too large, or hourly fluxes read as daily (24 x), is **not** noticed |
| numpy: one tag, 276 steps; making the moves | 0.03 to 0.1 s; 0.4 ms per step |
| numba, 4 threads, 138 steps: 1, 16, 1681 tags | 6, 7 and 444 ms; equal to numpy within 5e-7 |

Two mistakes that these checks found in my own code: rain divided by the *mean* water could empty a thin layer, and my first fast engine put
backward rain in the bottom layer only (39% off).

## 4. Deleted or replaced

- **`config/` (924 lines) and `cli/` (328).** A script is the configuration; its settings are written in the run. Old YAML files stop working.
- **The forcing stage**: `forcing/`, `stores.py`, `output/` (about 1020 lines), with settings checks, and daily files. Layers belong to the method. Old
  layered files can still be read (`recipes.version3`).
- **`Simulation` and the backward branch in `step`**; `fit_in_column`, clipping, `gains`, `losses`, and MPDATA with the flux limiters (not linear,
  so no transpose).
- Restart files (`in_air` is the restart), the profiler and progress reports, animation, THREDDS download.

## 5. The nine scripts

All in `C/`. They compile, but none can run yet. Where the prototype could test the physics, the table says so.

| Script | Verdict | Why |
|---|---|---|
| scientist | works | the known answer, budget and link are measured; parcels aren't built |
| sceptic | works, one check changed | the range catches the storm, and false certainty misses it (measured). The script now asks for rain *from a box*: the total barely depends on mixing. Parcels aren't built |
| toolmaker | works, one check added | same map, halves, budgets and layered data are measured. New: a wind turned around must show up as unexplained water |
| purist | works, one check changed | still air 0.14% and south wind 0.35% off (allowed 1 and 2%). "300 lines for the whole model" is now **350 lines for `core/`** |
| maintainer | works, two changes | see below. The ceiling is **2600 instead of 1000** lines, without recipes in a separate place |
| performance | after wing `fast` | needs `Moves` and nothing else; numpy takes 10 to 28 times as long for 16 tags, so numpy alone fails its ratio |
| explainer | after wing `film` | needs `changes` by name, and the text per process; both are in core. Its toy case is exact |
| librarian | after wing `library` | needs: settings in each run, versions of methods, no files in core. It wraps `follow`, instead of being the only door |
| gamer | after wing `play` | needs one step at a time, and weather that may change. Par 5.1%, shot 5.1%, from the west 0.1 and 0.8%, no rain after 3 h: 0.001% |

**Refused**, or changed on purpose:
- *Sceptic: no single runs.* `follow` gives one, labelled "no range".
- *Maintainer: 1000 lines.* A second method and an exam cost about 500 lines, and that is what this team stands for.
- *Maintainer: expected rain.* His formula interpolates the hourly rain. ERA5 gives the sum of the past hour, so we add up hours. That
  is a different amount: about 12% less for this short event (calculated by hand). The check stays: tagged equals the rain in the input within 1%.
- *Librarian: no unregistered data.* Only the wing refuses it.
- *Performance: `count=`* is new in `follow`: forward, count only the rain in a period.
- *Gamer and maintainer: budgets* now have a fourth address, unexplained. Without it they would not add up.

## 6. Cost to keep alive

A guess: **12 to 15 hours a year**, a little more than the maintainer has.

| | Hours |
|---|---|
| Dependencies and Python versions (three packages; numba only in the wing) | 3 |
| Recipes: names and formats of ERA5 and ARCO change. CMIP6 is a closed archive | 5 |
| Questions from users; the exam table is the bug report | 4 |
| Parcels, figures | 2 |

**Breaks first:** the recipe for new ERA5 downloads, as now. Second: reading units, because real data has wrong or missing ones. `trust`, or a unit set in the user's script, repairs that without us.
The core has no reason to change.

## 7. Who won and who lost

The scientist proposed, the sceptic (S) and the toolmaker (T) amended.

| Conflict | Who | Evidence |
|---|---|---|
| One number, or always a range? | Both: `follow` gives a run, `ask` an answer. The sceptic loses "no single runs" | teaching, speed and coupling need single runs. Every run does state its assumptions |
| Is unexplained water apart by default? | Scientist | only then do both directions agree (1e-15 against 2.2%). The sceptic keeps it as an assumption with two values |
| More accurate transport, or a linear one? | Scientist and purist over the sceptic | no clipping, exact transpose, any number of tags. Price: 4.6% misplaced for Eiffel (right-answer). Parcels don't have this error, so they show it |
| Datasets built in, or only recipes? | Toolmaker | ours use the same door; the test is his script |
| A second method in the package? | Sceptic and scientist over the maintainer | on Eiffel, two independent methods showed that `main` was the one that was off (right-answer) |
| The name | Toolmaker | nothing measured; citations |
| S: is the crude transport a footnote or part of the range? | Sceptic over the scientist | with mixing at 0 or 10, the range without it misses a known truth. It moves 7% of the Rhine map, about as much as mixing |
| S: a better scheme, or finer cells? | Scientist; the sceptic gives up "the best scheme" | finer cells keep the exact transpose and converge to the truth, in 15 lines (`finer`) instead of a second scheme |
| S: one assumption at a time, or all combinations? | Sceptic | one at a time stops at 6.8%, combinations reach 7.5% |
| S: which storm is the known truth? | Sceptic, against his own first idea | with equal wind in both layers, mixing changes **nothing** (four decimals), so such a storm tests nothing |
| S: is 19% unexplained a fact? | Neither | 6 to 22%, depending on how long you add up. So it gets a range, and isn't blamed on ERA5 alone |
| T: CMIP6 in the package? | Toolmaker, against the sceptic's first amendment | "nothing to compare with" isn't true any more: ERA5 written as CMIP6 has a known answer (0.46%). It costs 15 lines. `main`'s own CMIP code moved water the wrong way north-south and subtracted dew, and nobody noticed: that is what a shared reader prevents |
| T: UKESM in the package? | Sceptic; the toolmaker gives in | its winds are on other grids and its levels are heights: about 40 lines of its own physics, and no known answer. As an example, it has to show that `prepare` and `edges` are enough (not tried) |
| T: is unexplained water only an answer, or also a check? | Toolmaker, with the scientist's idea | a south wind that is reversed gives 34 and 56% instead of 4 and 6%. On the third day 6 instead of 2%, so it warns and doesn't refuse |
| T: refuse strange sizes, or warn? | Toolmaker | refuse, unless the user names the variable in `trust`. A warning gives a map that is wrong |
| T: stored layers, to skip the reading next time | Toolmaker loses | layers belong to the method. Reading old ones still works, and `.load()` keeps moves in memory |
| S: single runs | Sceptic loses | seven of the nine scripts need them |

## 8. Weakest point

**The transport is the crude upwind scheme, and the design depends on it.** Every move must be positive and independent of the tag; the better schemes
break that. Finer cells work and tell how large the error is, but halving them costs eight times the work. An answer is then 9 runs and
3 finer ones, together about 33 times one run, and eight layers cost more. That is seconds for the Rhine; for Eiffel it needs the wing `fast`, or patience.

**The factor 3 rests on one storm and a rule of thumb.** A second storm, with wind that turns, should test it before anybody relies on it.

**A range over our assumptions isn't a probability**, and it only contains what we thought of. Its ends (`kvf` 0 to 10) are themselves guesses.

Next: **"19% unexplained"** will be the first thing users ask about. Most of it cancels within a day, so it is largely noise between hours, in
ERA5 or in how we connect hourly winds and rain. Using rain at the hour instead of over the hour hardly changes it (22.0 and 21.9%). And "equal to 1e-15 both
ways" may look like proof, while it follows from the construction: it says nothing about the real atmosphere.

**A recipe checks less than it seems to.** Rain that is 24 times too large passes the sizes, and even *lowers* the unexplained water (2%
instead of 6%). And 6-hourly weather moves 7.6% of the map, as much as the grid does, but `ask` can't include it: for a climate
model there is no hourly truth. The disguises are also cleaner than real files. No real CMIP6 file was read, and its latitudes aren't exactly regular.

Not tried: Eiffel, a globe, UKESM as a recipe, interval bounds, `trust`, tags in shapefiles, stopping and splitting steps, parcels, `ask` as one function, and speed from raw files without dask.
