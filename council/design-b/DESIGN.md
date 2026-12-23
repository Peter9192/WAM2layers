# Design B: the ledger

Team: performance (lead, first version), explainer, maintainer. Status: **final**. Written by performance, changed by the explainer, then by the maintainer.

## 1. The idea

For every time step, six **named processes** write in a **ledger** how many kg of water went from each cell to each neighbour, to the
ground, and to "nothing explains this". That is all of the physics, and it knows no tags.
Tracking only needs the ledger as shares: which part of the water in a cell goes where. Forward multiplies tagged water by
these shares, backward by their transpose, so the two directions agree exactly, and any number of tags can use the same ledger.
A film is the same ledger too, drawn instead of multiplied. A ledger always adds up, also when it is wrong, so the package carries an **exam**: known answers, repeated with one line of the model broken.

```mermaid
flowchart LR
  raw[(any raw data)] -->|recipe, outside the core| levels[levels] -->|to_layers| air
  stored[(stored layers)] -->|open_air| air
  toy[toy_air] --> air[air: plain dataset]
  air -->|make_ledger: all physics| L[ledger per step<br>kg, by named process]
  L -->|divide by the water in the cell| S[shares: one matrix per step]
  S -->|transposed| B[backward: rain to its origin]
  S --> F[forward: evaporation to its fate]
  L -->|draw| film[film, drops] --> page[page, a wing]
  exam[exam: known answers,<br>17 broken lines] -->|checks| L & S
```

## 2. Package layout

Lines are estimates. The prototypes: `book.py` (which becomes `ledger.py`) has 156, without the sparse matrices, which go to `flow.py`; the film with
drops about 100 without the experiments around it; `exam.py` (becomes `selftest.py`) 199.

| `src/wam2layers/` | What | Lines |
|---|---|---|
| `__init__.py` | the public names, `track` | 40 |
| `air.py` | the one door: `open_air`, checks with units, old names, cell area, fluxes through sides; `toy_air`, `steady_air` | 220 |
| `layers.py` | `to_layers`: levels to any number of layers | 90 |
| `ledger.py` | the six processes, each with equation, sentence and code in one place; `make_ledger` | 170 |
| `flow.py` | `prepare`, time steps, shares, `backward`, `forward`, result as dataset, `budget` | 190 |
| `film.py` | keeps every step, bookkeeping of a cell, drops | 110 |
| `selftest.py` | seven known answers in made-up air, the list of mistakes; `text_map` | 180 |
| **All files in the core** | **ceiling 1000, checked by CI** | **1000** |

There is no slack. If the estimate is too low, the drops leave the core first, then the ceiling is discussed.

| `src/wam_wings/` (same repository and same download; nothing in the core imports it) | Lines |
|---|---|
| `recipes/`: `__init__.py` (`Recipe`), `era5.py`; and `arco.py`, `cmip6.py`, `ukesm.py` if they find an owner | 450 |
| `page.py`, `page.html`: writes and plays a film; no physics, no libraries, `page.html` at most 150 lines | 190 |
| `regions.py`: shapefiles and boxes to tags | 60 |
| `records.py`: boxes with checksums, `repeat`, `cite` | 350 |
| `doubt.py`: assumptions with ranges, exam with mistakes | 250 |
| `parcels.py`: a second model from the weather alone, shares no code with the ledger | 200 |
| `golf.py`: the game | 150 |
| `fast.py`: the sparse product in numba or on a graphics card | 60 |

`base` has 5132 lines in the package. The core is 1000. With all wings it is about 2700, but only the recipes and
regions (510) replace something that exists. The rest of the wings are new wishes, and each can be deleted without touching the core.

**The rules for wings.** A short list, `wings.toml`, gives for each wing its owner and the extra packages that it needs.
- *No owner, no merge.* Until then a wing lives on its branch. Today nobody has volunteered, so only `recipes/era5.py` and
  `regions.py` go in, with the maintainer as owner: a model without ERA5 has no users.
- A pull request runs the tests of the core and of ERA5 only. The other wings are tested monthly, and a failure goes to their owner.
- After three failed months, the job opens a pull request that deletes the wing. Git keeps it.
- Extra packages of a wing aren't in `pyproject.toml` or the lockfile, so their updates never reach the maintainer. A missing
  one gives an error with the line to install it.

**Dependencies of the core:** numpy, scipy, xarray, netcdf4: 10 packages and 256 MB, counted in the environment of `base`.
The maintainer's ceiling of 10 is just met. `scipy` is 112 MB of it, but `base` has it already. The three of the maintainer's dream (without scipy) would be 9 packages and 147 MB.

## 3. Objects and functions

```python
air = open_air(path_or_dataset)  # refuses missing names, wrong units, wrong order
air = to_layers(levels, layers=2)  # or a list of fractions of the surface pressure
flow = prepare(air, longest_step="10min", mixing=3)  # weather once
flow.backward(rain=tag, every=None)  # -> dataset; every="6h" adds a time dimension
flow.forward(evaporation=tag, within=None, start=None, every=None)  # start: tagged water in the air
flow.ledgers; flow.shape; flow.inside  # to look at, or to write your own loop
flow.film(rain=tag)  # -> Film: before, after, change(process), at(time).cell(...).explain(), drops(n)
PROCESSES  # name, equation, words and code of each process; the theory page of the docs is made from it
track(air, rain=tag, **settings)  # prepare + backward; with evaporation=tag: forward
selftest(); budget(result)
```

- **air**, a plain `xarray.Dataset`: `water` [time, layer, lat, lon] kg/m2; `east`, `north` [same] kg/m/s;
  `rain`, `evaporation` [time, lat, lon] kg/m2/s; coordinate `area` m2. Layers from the surface up, latitude decreasing.
- **tag**, a `DataArray` from 0 to 1 with latitude and longitude. If it has `time`, a value holds from its time to the next, so
  a moving region needs nothing extra. *Every other dimension is a tracer.*
- **ledger**, in kg per cell [layer, lat, lon]: `before`, `after`, and `entries[process][way]`. A way is east, west, north, south, up or
  down (seen from the cell that the water leaves), `out` (to the ground, or gone from the data) or `in` (from the ground, or new in the data).
  Derived: `moves(way)`, summed over the processes, and `stay()`. `held_back` says what a process wanted to move, but couldn't.
- **result**, a plain dataset in kg/m2 with dimensions [tracer, lat, lon]: `tagged`; `evaporation` (backward) or `rain` (forward);
  `edge`, `unexplained` (0 forward); and `air` with layers. The last four add up to the first. The settings are in its attributes. `air` is also the restart.

### The central step

This runs (`prototype/book.py`). The step is a loop over six small functions, in the order in which they are registered. `book.gone` and
`book.come` are the running totals of what left and arrived in each cell; `arrive` shifts an array to the neighbour, `leave` shifts it back.

```python
def make_ledger(air, dt, mixing=3):
    book = Book(air, dt, mixing)
    for p in PROCESSES.values():
        book.write(p.name, p.write(book))  # adds the kg to the entries and the totals
    return book


@process("wind", "kg = dt * flux", "The wind carries water through each side, out of the cell it blows from.")
def wind(book):
    east, north, dt = book.air.east, book.air.north, book.dt
    return {
        "east": dt * np.maximum(east, 0),
        "west": dt * np.maximum(-arrive(east, MOVES["east"]), 0),
        "north": dt * np.maximum(arrive(north, MOVES["south"]), 0),
        "south": dt * np.maximum(-north, 0),
    }


@process("rain", "kg = dt * P * W / sum(W)", "Rain takes water from every layer, most from the wettest.")
def rain(book):
    mean = (book.before + book.after) / 2
    return {"out": book.dt * book.air.rain * divide(mean, mean.sum(axis=0) * np.ones_like(mean))}


@process("evaporation", "kg = dt * E", "Water evaporates from the ground into the lowest layer.")
def evaporation(book):
    kg = np.zeros_like(book.before)
    kg[0] = book.dt * book.air.evaporation
    return {"in": kg}


@process("exchange", "net = sum below (need)",
         "What the layers below are short of comes down from above; what they have too much goes up.")
def exchange(book):
    after = book.after
    need = after - book.before - book.come + book.gone
    # What the whole column is short of is not exchange: share it out by the water in each layer
    need -= divide(after, after.sum(axis=0) * np.ones_like(after)) * need.sum(axis=0)
    net = np.cumsum(need, axis=0)  # downward through the top of each layer
    net[-1] = 0
    return {"up": np.maximum(-net, 0), "down": arrive(np.maximum(net, 0), MOVES["up"])}


@process("unexplained", "kg = after - arrived - stayed",
         "The weather data have more or less water here than all of the above can explain.")
def unexplained(book):
    fit_to_the_water(book)  # no cell gives more than it had, or gets more than it ends up with
    left = np.maximum(book.stay(), 0)
    new = np.maximum(book.after - book.come, 0)
    stay = np.minimum(left, new)
    return {"out": left - stay, "in": new - stay}


@process("mixing", "up = down = mixing * |net|", "Up and down draughts swap equal amounts of water between the layers.")
def mixing(book):
    sides = np.full((len(book.before), 1, 1), 2.0)
    sides[[0, -1]] = 1
    spare = np.maximum(book.stay(), 0) / sides
    wanted = book.mixing * np.abs(book.net_down())
    kg = np.minimum(wanted, np.minimum(spare, leave(spare, MOVES["up"])))
    kg[-1] = 0
    book.held_back["mixing"] = wanted - kg
    return {"up": kg, "down": arrive(kg, MOVES["up"])}
```

A process without an equation and a sentence can't be registered. The page shows all three next to the numbers: the equation, the sentence, and
these lines of code. `mixing` may also be a function of the layers.
The matrices need only `moves(way)`, `stay()`, `out` and `in`. The older `ledger.py` in the prototype does the same in one long function.

Following a tag is then all of this
(`prototype/adjoint.py`; `kg` and `chance` are [cell, tracer]; `to_cells` and `to_ground` are sparse, divided by `before - vanished`):

```python
# forward: kg of tagged water in each cell, [cell, tracer]
rained += to_ground @ kg
kg = to_cells @ kg + evaporation * tag
edge, kg[outer] = edge + kg[outer], 0

# backward: the chance that water in this cell becomes the rain that we ask about
found += evaporation * chance
unexplained += appeared * chance
chance = to_cells.T @ chance + to_ground.T @ tag
unexplained -= vanished * chance  # not in the outer cells
edge += (before - vanished)[outer] * chance[outer]
chance[outer] = 0
# at the end: water * chance is what was in the air already
```

- **Time steps.** `prepare` splits an input interval until no cell inside the domain gives or receives more than it holds, up to
  ten times `longest_step`. Beyond that (thin layers, poles) `fit_to_the_water` reduces the flows. That isn't silent: `held_back` counts it, `prepare`
  warns if it isn't zero, and the water that then misses shows up in `unexplained`. Clipping, `gains` and `fit_in_column` are gone, because no share can be negative or above one.
- **Unexplained water.** Water that appears in the data has no tag, and water that vanishes takes no tag along. Backward, this gives a
  place of its own, `unexplained`, with a map: what appeared minus what vanished. This is called "net" below, and there is no other choice.
  "Spread" treats what appears like the rest of the cell, as `base` does backward; it is only used below to compare with `base`. It needs a second
  division and a second set of matrices, and breaks the transpose, and with it the best check. "Own" lets water that vanishes take its tag along: tidy, but useless, see the measurements.
  Who wants the other extreme shares `unexplained` out over the other places afterwards. For the Rhine that gives 6.80% found where "spread" gives 6.56%, and
  1.4% of it in another place. For Eiffel it would be 44.0% where "spread" gives 42.4%.
- **Edges.** The outer ring of cells isn't followed. Water that enters it goes to `edge`, at that cell. A globe has no ring east and west.
- **Backward is the transpose of forward**, by construction. Not after flux limiters: these depend on the tag.

### What the prototype measured

Small Rhine case, stored forcing, 23 hours, 138 steps, against a run of `base` with the same settings
(`prototype/rhine.py`; the laptop was also used by others, so times are rough):

| | found | edge | still in air | unexplained |
|---|---|---|---|---|
| `base` | 6.55% | 7.58% | 85.88% | hidden |
| B, `"spread"` | 6.56% | 7.62% | 85.81% | 0 |
| **B, `"net"`** (the design) | 6.31% | 7.52% | 78.89% | **7.29%** |
| B, `"own"` (rejected) | 6.03% | 6.54% | 67.40% | 20.04% |

- With `"spread"`, **0.13% of the found water is in another place than in `base`**. So it is the same physics.
- Water appears and vanishes back and forth: together 3.5 and 3.0 times the rain in the domain. `"own"` counts both, so
  noise in ERA5 washes the tags out. `"net"` counts the difference. linear-jax found the same dead end last round.
- With `"net"`, steps of 100 instead of 600 s change each place by at most 0.2 percentage points.
- The tagged amount is equal to all 7 digits shown. The four places add up to 1 within 2e-16.
- Every row and column of every ledger adds up within 4e-16, and no number is negative.
- Forward from all 1681 pixels against backward from the Rhine: 1e-15 of the maximum. With other mixing in one of them: 18%, so the check can fail.
- The chance that water rains into the gamer's hole, from backward, equals the score forward within 4e-16 (6.56%, `golf.py`).
- Known answers (`known.py`): the explainer's paper case gives exactly 4.5, 3, 0.5; the scientist's coast is at most 0.009 from theory.

**The explainer's part** (`prototype/book.py`, `film.py`, `page.py`, `weights.py`):

- The six processes give the same ledger as the one long function: 3e-16 of the water in a cell. They are also **faster**, 6 instead of 10 ms on a
  grid as large as Eiffel, because the totals are kept instead of added again. (With steps of an hour, where flows are held back, up to 0.2% differs:
  mixing now follows the exchange that really happened. Without mixing they are equal.)
- Tagged water before + all changes = after, in every cell and step, within 6e-16 kg/m2. Hide any of the seven changes (the processes and the edge), and
  the gap is 0.01 to 0.3 kg/m2.
- Nothing is held back in the Rhine case, nor in five days of Eiffel.
- 10 000 drops misplace 28 to 33%, 100 000 drops 10%. So the drops do approach the map.
- **Backward, a drop isn't one drop.** Where water vanished from the data, the tag stays on less water, so the drop gets heavier: 1.16 (median) for
  the Rhine day, 2.6 after four days of Eiffel (99%: 6.7), growing by about a quarter per day. Forward, all shares of a cell add up to 1, and a drop stays one drop.
- The page works in a headless browser: play, stop inside a step, click a cell, read its bookkeeping and the code, switch the mixing between 0, 3 and 10.
  It is 2.4 MB for three runs, loads nothing from elsewhere, and equals the film within 2e-5 of the largest value, read back from the file. It adds the two layers,
  so exchange and mixing look empty; it needs a view per layer. Drops aren't drawn yet. Playing and clicking weren't tested, only drawing.

**The maintainer's part** (`prototype/exam.py`, 2 seconds in all, 0.2 for the unbroken model). Seven known answers in made-up air, so they also run in a user's
installation: a puff in four winds, a column with exchange and mixing, a leak of known size, evaporation first and rain last, the edge there and back,
rough air in both directions, and a wind that is too strong for one step. Then 17 lines are broken, one at a time:

- The unbroken model passes; **all 17 mistakes are noticed**. If a broken line no longer exists, the exam stops, so the list can't go stale silently.
- **The transpose and the balance alone miss 10 of the 17**: a wind that is halved or turned, no rain, half the evaporation or evaporation in the
  wrong layer, exchange upside down, no mixing, no short steps, wrong cell sizes. Known answers find these.
- **Unexplained water is no alarm.** I broke the same lines in the Rhine case. With half the west wind, 15% of the source is
  misplaced and `unexplained` *falls* from 7.3 to 4.4%. With the south wind turned: 14% and 5.2%. With wrong cell sizes: 15% and 3.9%.
- The Rhine case doesn't change at all with "no limit per cell" or "no short steps". So stored output can't replace the exam.
- The page's check can't fail on the page itself: with nonsense instead of its JavaScript, it still says "1.5e-05 of the largest", because it only reads the numbers.

| Time | |
|---|---|
| 138 ledgers | 0.4 to 0.6 s |
| one region for a day | 0.010 s |
| 16 regions | 0.043 s |
| 1681 regions, in blocks of 64 | 3.5 s (all at once: 9.5 s) |

**Eiffel**, two weeks, at most 480 s (4152 steps after splitting), through `heavy.sh`:

| | found | edge | still in air | unexplained |
|---|---|---|---|---|
| `main` (from the comparison of last round) | 42.3% | 54.3% | 3.4% | hidden |
| B, `"spread"` | 42.37% | 54.30% | 3.33% | 0 |
| **B, `"net"`** | 37.34% | 44.95% | 2.67% | **15.05%** |
| B, `"own"` (rejected) | 17.43% | 10.38% | 0.20% | 71.99% |

**The prototype isn't fast yet for one region**: 50 s with `"spread"`, and 129 s with `"net"`, on a busy computer. `base` was reported at 23 s.
On a grid of this size the ledger takes 15 ms per step, the shares 6 ms, and following one tag less than 1 ms. So nearly all time goes
to the ledger and its bookkeeping, which many tags share. I expect 10 to 20 s after removing double sums and copies, but haven't shown it.
One tag might not need the matrices at all: the named processes with 50 000 drops did five days (1207 steps) of Eiffel in 11 s without them.

## 4. What is deleted

- **The config and the command line**: `config/`, `cli/` (about 1250 lines), pydantic, click, the upgrade of old files.
- **The three data classes and the store layer**: `ForcingData`, `AtmosphereData`, `OutputData`, `stores.py`. An `xarray` dataset does it.
- **All solvers** (`upwind`, `mpdata`, the limiters) and the choice between them. Limiters break the transpose.
- `Simulation`, restart files, tagging dates, `tracking_direction`, `losses`, `gains`, `cap_outflow`, `fit_in_column`.
- The hand-written equations in `docs/theory.md`: that page is made from `PROCESSES`, and the examples in the docs are scenes that run.
- `analyse/`, `monitoring.py`, logs, downloads, OPeNDAP retries, dask distributed.
- Raw data sources leave the core and become recipes. ARCO, CMIP6 and UKESM leave the release until somebody owns them.
- The release checklist of eleven boxes (section 6).
- Old results stay possible with `pip install "wam2layers<4"`; there is no upgrade and no option that imitates them.

## 5. The nine scripts

None has run: the package doesn't exist. I only checked their syntax, so "works" means: the design offers everything it needs.

| Script | Status | Why, and what the core offers |
|---|---|---|
| performance | works | `flow.ledgers` for the slow comparison. 1681 regions cost about 350 times one; the limit is 400, so this is tight |
| explainer | works after wing `page` | mostly tried in the prototype: bookkeeping, drops, page. Now hides *every* process, not four. A film keeps all steps, so only small cases |
| maintainer | works | `created` is gone; `unexplained` takes its place in the sum. The ceiling now counts every file, not only Python: the page had escaped it |
| purist | works, with one change | the model is two files (400 lines), not one of 300. ERA5 comes from a recipe |
| scientist | works after wing `parcels` | layers belong to `to_layers`; own mixing is a function. "Weather keeps its levels": the recipe's output does |
| toolmaker | works after wings `recipes`, `regions` | tags are a dimension; the core door checks units. The recipe must name the user's variable |
| gamer | works after wings `golf`, `page` | `start=`, ledgers per step, a state is one array. "The caddy" is now exact, so I made that check stricter |
| sceptic | works after wings `doubt`, `parcels` | `mixing` is an argument; layers in `to_layers`; unexplained water is shared out after the run, by the wing. **Refused**: that a single run can't exist |
| librarian | works after wing `records` | the core reads one file type and writes none; settings are in the attributes. **Refused**: identifiers in the core |

## 6. Cost to keep alive

One hour a month is 12 per year. These are the maintainer's guesses, not measurements.

| The maintainer | Hours per year |
|---|---|
| dependency updates: at most eight pull requests (packages and CI, each quarter) | 2 |
| the monthly issue, when something fails | 2 |
| questions and small repairs; a bug report starts with the table of `selftest()` | 4 |
| `recipes/era5.py` and `regions.py` | 3 |
| **Sum** | **11** |

So it is full. The page, with a headless browser in CI to test it for real, doesn't fit. That is why it is a wing.
Other owners: 1 to 2 hours for each recipe, 2 for the page. The other wings: unknown.

**Releases.** On the first of the month, one job tests with the newest packages. If that passes and the core changed since the last release, it
publishes: the version is the date (`2027.2.0`), the notes are the titles of the merged pull requests. Nobody presses anything. Building and publishing must be in
that same job, because GitHub starts no other workflow for a release made by a workflow (from its documentation, not tried).
If the numbers of the small Rhine case change, CI fails until the pull request raises `RESULTS`, a counter that is written in every result.
Zenodo is the weak link: according to the checklist, only one person can repair that connection.

**What breaks first:** GitHub switches scheduled jobs off after 60 days without activity in a public repository (documentation, not tried). Then the
monthly check and the releases stop, and nobody notices. The quarterly dependency updates don't prevent that, so the maintainer's monthly hour starts by
looking whether the job ran. After that: ERA5's download format, and scipy's move from `csr_matrix` to `csr_array`; the prototype already uses the new one.

## 7. Who won and who lost

The first version is by performance. The explainer added or changed the rows marked E, the maintainer those marked M.

| Conflict | Outcome | Evidence |
|---|---|---|
| M: performance wants numba (190 MB); the maintainer wants three dependencies | **both lost**: no numba in the core, and a fourth dependency, scipy (109 MB extra) | for one region, the product takes 17 microseconds with scipy and 95 with numpy; for 64 it is 0.5 against 3 ms. Making the ledger costs more than either |
| performance wants every pixel of Eiffel in half an hour | **lost** in the core, goes to wing `fast` | bare numba took 1.0 ms per step for 1681 tracers with 4 threads; scipy takes about 25, with bookkeeping, and threads didn't help (11.3 s with one, 8.5 to 10.6 with more) |
| E: named processes, or one long function with processes promised for later | **explainer won**: the step *is* the list | same numbers, and 6 instead of 10 ms. Exchange and mixing were one number; now they are two |
| E: a limit that reduces flows without a word | **explainer won**: `held_back` | it is zero in both cases, so it costs nothing to show |
| E: explainer demanded "no cell gives more than it holds" | **won** | no share above 1; `base` promised up to 113% in 451 of 463 956 cases |
| E: explainer wants true drops; `"net"` makes them heavier backward | **explainer lost** | true drops need `"own"`, and then 72% of Eiffel is unexplained. The page must draw a heavier drop larger |
| performance wanted the simplest table: vanished water takes its tag along | **performance lost** | 72% of the Eiffel rain then becomes unexplained |
| explainer wants nothing hidden; `base` clips and spreads | **explainer won** | 7% of the Rhine rain comes from water that ERA5 doesn't explain, 15% for Eiffel, and `base` doesn't say so backward |
| performance and explainer want transpose and simple; accuracy wants MPDATA | **accuracy lost** | limiters depend on the tag. Price: 4.6% misplaced for Eiffel (right-answer, last round) |
| M: the explainer wants the page in the package; the maintainer wants no web pages in this repository | **both lost half**: the film, its bookkeeping and the drops stay in the core; the page is a wing with an owner | its check passes with nonsense for JavaScript. A real test needs a browser in CI, and the 12 hours are full |
| M: `unexplained="net"` or `"spread"`, as an option | **maintainer won**: only net. **The sceptic, not in this team, lost** a setting to vary | "spread" needs a second set of matrices and breaks the transpose. Sharing out afterwards gives nearly the same map (1.4% misplaced) |
| M: wings in this repository | **maintainer lost** "outside the package", **won** "no owner, no merge" | separate packages mean separate releases; five-packages gave that up last round. The price: most wings of this council stay on a branch |
| M: ERA5 as somebody else's recipe | **maintainer lost**: owns it | nobody else is there, and all nine scripts use ERA5, stored or raw |
| M: is a ledger that adds up a test? | **maintainer won**: the exam is in the core, 50 lines more than planned | transpose and balance miss 10 of 17 mistakes |
| M: the maintainer wants 1000 lines; the explainer film and drops | ceiling kept, and now without exceptions. Drops go first if it doesn't fit | an estimate, not a measurement |

## 8. Weakest point

1. **A ledger makes everything add up, also when it is wrong.** An error in the wind can even make `unexplained` smaller (measured, section 3). The agreement of
   both directions shows consistency, not truth. The exam finds mistakes in the code, but only of kinds that somebody thought of: I wrote both the mistakes and
   the known answers. It says nothing about the reading of ERA5 (`air.py`, `layers.py`, the recipe), where no line was broken yet, nor about the real atmosphere.
2. **Unexplained water in a place of its own changes the published numbers**: 4% less evaporation found in the Rhine case, and 12% less for Eiffel. No scientist agreed to that. And forward,
   a cell can hold more tagged water than water: with all water tagged at the start, up to 1.35 times (2% of the tag is too much). With only
   evaporation tagged, the largest share was 0.24. `base` clips this; here it must be a warning.
3. **One accurate scheme can't be added** without losing the transpose, or allowing negative shares.
4. **Speed for one region isn't proven**: the prototype is slower than `base` for Eiffel. The gain is in many tags.
5. Ledgers in memory: about 0.3 MB per step for the small case. Eiffel can't keep all steps, so it makes them again for a second question.
   Asking all questions at once avoids that.
6. No YAML and no command line: old users must write a script. ARCO and CMIP6 users may find no recipe. Nobody asked them.
7. **The tag can stay while its water vanishes.** That is what "net" means, and it is hard to explain: forward a cell can be more than full of tag, and backward
   drops grow. The bookkeeping shows it as "unexplained", but showing isn't justifying. Over weeks, a single backward path means little.
8. **It depends on owners who don't exist yet.** If none come, this is a core with ERA5, and most of the nine dreams stay on branches.
