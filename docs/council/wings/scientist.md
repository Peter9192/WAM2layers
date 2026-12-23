# Wing: parcels, a second method

`src/wam2layers/wings/parcels.py` follows drops of tagged water, each with its own place, through the same weather. It imports nothing
from the core (tested), and returns the same kind of output.

## Try it

```sh
.venv/bin/python scripts/council/scientist.py   # Rhine: five methods and a figure, 10 to 20 s
```

Open `docs/council/two_methods.png` for the Eifel. To repeat it: `python scripts/two_methods.py FOLDER OUT`, about half an hour.
In a script: `parcels.track(atmosphere_or_forcing, rain=tag, layers=2, mixing=3, number=200_000, seed=1)`.

## What it shows: where did the rain of the Eifel come from?

**The two methods agree if they assume the same.** Found 36.9% (cells) and 37.1% (parcels), edge 44.3 and 43.8%, unexplained 15.9 and
16.2%. Of the found water 5.3% lies elsewhere, of which chance alone explains 1.5%.

**That difference is mostly smearing in the core.** On the Rhine it is 11.0%. With each cell cut in 2, 4 and 8 it becomes 6.9, 4.1 and 2.3%, and 0.7% when
extrapolated; chance is 0.4%. So the cells move towards the parcels. For the Eifel I have not tried finer cells yet.

**The assumptions matter more than the method** (Eifel; misplaced next to parcels with two layers and mixing 3; chance is about 2%):

| | found | misplaced | mean distance |
|---|---|---|---|
| two layers, mixing 3 | 37.1% | | 1009 km |
| two layers, mixing 0 | 42.1% | 20% | 887 km |
| eight layers, mixing 3 | 38.9% | 10% | 958 km |
| two layers, mixed by the vertical wind | 40.7% | 15% | 922 km |
| **eight layers, mixed by the vertical wind** | **43.7%** | **22%** | 856 km |

**Is there a reason for `mixing` 3?** The vertical wind follows from the mass of the air. Where it carries more water than the water balance shows, something
carried the rest back. That gives a mixing without a guess: **0.26** for the Eifel, and 0.18 for the Rhine, at the usual border. So the wind on
the grid doesn't explain 3. This is probably too low: showers and turbulence smaller than a grid cell are missing.

**The core hides part of its own uncertainty.** Smearing works like mixing. On the Rhine, five other choices of layers and mixing move 5 to 13% of the map in cells,
and 7 to 20% in parcels. For the Eifel, mixing 0 moves 17 against 20%. A range made with cells only is too narrow.

## Checks

Seven known answers (coast, a cloud that keeps its size, two layers, leaks, rising air) notice all 16 mistakes on a list. Also: both directions agree within 5%,
two seeds differ as much as `sampling_error` says, and the budget closes exactly. The formula for paths is from Pollock (1988).

## Where the layout helped or hurt

- Helped: plain datasets. `budget`, `misplaced`, `region` and `during` worked at once, and my script ran the first time. The core is unchanged.
- Hurt: `Flow.moves(i)` keeps all steps of an hour in a list. With eight thin layers on the Eifel that took 9.2 GB and over ten minutes, so I stopped it: there are
  no cells with eight layers in the Eifel figure.

## What doesn't work

- **It isn't independent about the assumptions**: "net", rain from all layers, and ERA5 are shared. Agreement shows that the numerics are right, not the answer.
- One tag at a time, no `every`, no `air` to continue a run. Weights grow backward, because of "net".
- With every level as its own layer, chance is 5% with 100 000 parcels: few of them visit the lowest, thin layer.
- One flood and one day. The vertical wind is taken from hourly snapshots.

## If only a third could stay

`track` with two layers and one mixing, and the known answers: about 250 lines. It tells how much the core smears. Next I would keep `mixing_by_air`.
