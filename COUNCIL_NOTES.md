# The skeleton: notes for those who build on it

The package of `LAYOUT.md`, working. 23 December 2026.

## Try it

```sh
uv venv --python 3.12 && uv pip install -e '.[dev]'
.venv/bin/python scripts/council/purist.py    # one question, both directions, known answers
.venv/bin/pytest -n 4                         # 157 tests in 6 s
```

## What works

- Raw ERA5 on model levels or pressure levels, CMIP6 by its names, layers of version 3, made-up weather.
- Any number of layers, any number of tags, both directions, runs in parts (`air`), totals per period (`every`), another engine.
- Of the nine scripts, **purist**, **maintainer** and **toolmaker** run. The other six stop at the import of their wing.
- `exam()` has 17 known answers in about 1 s. `exam(mistakes=True)` repeats them for 83 broken lines: 72 s on one core.
  The tests run the same mistakes in parallel.

## Results

**Rhine, stored layers:** found 6.7%, edge 5.4%, in the air 81.4%, unexplained 6.5% (net), as in the layout. 0.1 s.

**The reader next to `base`:** the same layers within 6e-8 on pressure levels, and on model levels with a border at 0.8 of the surface
pressure. With the usual two layers on model levels the layers differ: version 3 put the border at a model level. On 14 days of raw Eiffel data, whole
columns of water agree within 7e-8, and fluxes within 0.6% at worst. That is the repair of negative humidity, which old `main` didn't have: without
it, the fluxes on two test days agree within 9e-8. From raw data or from the old layers, Eiffel is the same within 0.02 points per address;
0.38% of the water lies elsewhere. I expect that this is the border, but didn't separate it.

**Eiffel** (14 days, 0.25 degrees, stored layers, steps of at most 480 s). The old habits are put back one at a time, each on top of the ones above
(`scripts/against_base.py`). "Misplaced" is after giving both maps the same total. I ran `base` again on the same files.

| | found | edge | in air | unexplained | misplaced next to `base` | next to `main` |
|---|---|---|---|---|---|---|
| `base` (42.37% found) | | | | | 0 | 2.33% (from the layout) |
| **the skeleton** | 36.89% | 44.34% | 2.85% | 15.92% | 3.62% | 4.76% |
| + water that appears is like the rest | 42.47% | 53.96% | 3.58% | hidden | 0.68% | 2.51% |
| + rain and evaporation half an hour late | 42.57% | 53.84% | 3.59% | hidden | 0.44% | 2.37% |
| + water in the outer cells is lost | 42.33% | not booked | 3.32% | hidden | 0.18% | 2.33% |
| + three details of the exchange and the rain | 42.33% | | 3.32% | hidden | 0.18% | 2.34% |
| + an earth that is 0.1% smaller for the winds | 42.36% | | 3.33% | hidden | 0.14% | 2.33% |
| the same, steps of at most 240 s | 42.37% | | 3.34% | hidden | **0.08%** | 2.36% |
| + the wind limit of `main` (480 s) | 43.17% | | 3.38% | hidden | 2.19% | **0.65%** |

So the difference with `base` is explained up to 0.08%. The one with `main` only up to 0.65%, with 1.9% more found: I put its wind limit back
at the times of the data instead of in each step, and left out its other rules (overfull cells, vertical flux without rain).

**Speed and size.** The computer was busy, so these are rough.

| | skeleton | `base` |
|---|---|---|
| Eiffel, tracking | 24 to 37 s, 1.3 GB (all layers in memory) | 37 s, 0.35 GB (one day in memory) |
| Eiffel, 16 days raw to layers | 58 s, 3.0 GB for this and reading them back | not measured |
| lines of code | 1780, of which 531 for the exam | 5138 (from the layout) |
| other packages needed | 9 | 20 direct ones |
| tests | 157 in 6 s with `-n 4` | |



## Does the exam notice mistakes?

- The main session found 6 lines in the prototype that nobody checked. All are in `MISTAKES` now. "Rain by the water at the
  start only" is not an error of physics: any rule that takes no more than the layer has closes the books. It is a choice, and
  the comment in `make_moves` says so. The known answer `leftover` holds us to that choice.
- Then I wrote 33 more mistakes. **18 were missed at first.** One of them changed nothing, so I deleted that line of code; the
  others are noticed now. Examples: a rule for mixing was ignored, square cells hid a wrong area, the alarm wasn't checked.
- Then I let a script change every operator and number once in `moves.py` (148 changes) and `flow.py` (220). That showed two
  more real holes: no known answer had different winds in neighbouring cells, and none had wind that lifts water.
  Now 2 survive in `moves.py`, and neither changes a result. In `flow.py` 57 of 220 survive, mostly
  in warnings, texts and checks of input, which the exam doesn't cover (some are covered by `tests/test_use.py`).
  In the reader, `forcing.py` and `regions.py` 124 of 301 survived the exam. I looked at those by eye only.
- One mistake was in the prototype itself: wind that was held back at an outer side wasn't counted, so the step wasn't
  split and there was no warning. Repaired.

## Where the layout was wrong

1. **The exam is 531 lines, not 330.** So the package has 1780 lines, not 1600. The rest has 1249, and may have 1270 as in the layout.
   Most of the growth is the gaps above. I raised the number in `scripts/council/maintainer.py` to 1800, openly.
   Lines may be 100 characters wide in `src` (`src/ruff.toml`); with 88 it would be more lines.
2. `flow.py` needs 316 lines instead of 260 (warnings, attributes, errors), `atmosphere.py` 284 instead of 270, `regions.py` 115 instead of 110.
   `forcing.py` and the recipes need less. `tests/test_ceilings.py` has the numbers.
3. `track` has `engine=None` instead of `engine=moves`; None is `moves.py`.
4. A `mixing` with default arguments or global numbers is refused too, not only a closure: they hide values as well.
5. The first rain value is missing (NaN) if the data don't cover its interval. It is never used.
6. Rows of cells may have different heights (some climate models), and the row at a pole is half a row. Longitudes must be even.
7. `air` counts as tagged in both directions. In the prototype only forward.

## Missing

- A region across the date line can be read from layers, but the reader sorts longitudes from -180 to 180, which leaves a gap. That is an error now.
- A globe: made-up weather at 1 degree, up to the poles, needs 96 steps per hour (10 s for 6 hours). At 0.25 degrees I expect that wind is
  held back near the poles. Not tried. No real global data either.
- Real CMIP6 files: only made-up ones with their names were read.
- ARCO, UKESM, downloads, figures, records. All documentation, except the index; the old pages are excluded in `docs/conf.py`.
- `CLAUDE.md` and `PLAN.md` still describe the old package. I left them to Peter.
- Dew counts as rain, also in `tagged`.

## Hooks for wings

Put your wing in `src/wam2layers/wings/<name>.py` and its tests in `tests/wings/`. The core never imports it. Working examples of the
first four are in `tests/test_use.py`.

**An engine** (performance): a module or object with `forward` and `backward`, as in `moves.py`. It may keep arrays on `moves`.

```python
from wam2layers.wings import fast

flow = wam.Flow(forcing, keep=True)  # keep the moves for many questions
output = flow.track(rain=tag, engine=fast)
assert output.engine == "fast"
```

**Another physics or rule** (sceptic): a subclass that changes the moves.

```python
class Apart(wam.Flow):
    def moves(self, i):
        return [
            replace(m, edge_out=m.edge_out + m.vanished, vanished=0 * m.vanished)
            for m in super().moves(i)
        ]


Apart(forcing).track(rain=tag)
```

**A film** (explainer, gamer): go through the steps yourself. `chance`, `tag` and `books` as in `moves.backward`.

```python
for m in reversed(flow.moves(i)):  # the steps between times i and i + 1
    earlier = wam.moves.backward(m, chance, tag[i + 1], books)
    change = wam.changes(m.reverse, chance)  # kg per process
    change["evaporation"] = change.pop(
        "rain"
    )  # see section 7 of LAYOUT.md for the other two
    chance = earlier
```

**Many tags** (toolmaker, performance): one extra dimension, or a dict.

```python
boxes = {
    "west": wam.region([0, 45, 5, 55], forcing),
    "east": wam.region([5.1, 45, 10, 55], forcing),
}
output = wam.track(forcing, rain=boxes, every="6h")
output.found.sel(tag="west")
```

**Another dataset** (toolmaker): a recipe. Names, or functions of the variables; `prepare` changes each file first.

```python
mine = wam.Recipe(
    q="hus",
    u="ua",
    v="va",
    rain="pr",
    evaporation="hfls",
    surface_pressure="ps",
    edges=lambda level, ps: (
        top(level, ps),
        bottom(level, ps),
    ),  # Pa; not needed on pressure levels
)
atmosphere = wam.open_atmosphere(
    "files/*.nc", mine, trust=["pr"]
)  # trust: a strange size is right
```

**A mistake for your own check** (sceptic, purist, maintainer): `exam.copy` gives the package with lines replaced.

```python
exam = sys.modules["wam2layers.exam"]  # wam.exam is the function
broken = exam.copy(
    exam.Mistake("no mixing", "moves", "else mixing * abs(net)", "else 0 * net")
)
assert (
    wam.misplaced(broken.track(forcing, rain=tag), wam.track(forcing, rain=tag)) > 0.01
)
```
