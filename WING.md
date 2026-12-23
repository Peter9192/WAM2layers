# The sceptic's wing: `doubt`

One question, answered with a range, and which assumption matters most. Code: `src/wam2layers/wings/doubt.py`.

## Try it
- `python scripts/council/sceptic.py`: the Rhine day in the repository, plus storms with a known answer. 2 to 4 minutes.
- [docs/council/eiffel_with_doubt.png](docs/council/eiffel_with_doubt.png): the Eiffel flood. Remaking it takes 45 minutes and raw ERA5: `scripts/doubt_eiffel.py`.

## What it shows
Rain of 13 and 14 July 2021 on the Eiffel, 480 s, 0.25 degrees, 19 runs:

| | our values | range | | assumption | map that moves | found |
|---|---|---|---|---|---|---|
| evaporation found | 36.9% | 34 to 53% | | mixing, none to complete | 31% | −9.7 points |
| of which on land | 26.5% | 24 to 41% | | layers, 2 to 4 | 5.9% | +3.7 |
| came over the edge | 44.3% | 33 to 57% | | smearing by the grid | 4.4% | +0.1 |
| in the air at the start | 2.9% | 2 to 5% | | rule for unexplained water | 4.1% | +5.9 |
| unexplained | 15.9% | −3 to 20% | | noise in the weather / time step | 2.1 / 0.1% | −1.5 / 0.0 |

- **Mixing matters most.** The usual value gives nearly the lowest "found" of all runs, so the doubt is mostly upwards.
- Changing the rule for unexplained water hardly moves the map, but does move the total.

**What each range is based on**
- Mixing: the limits of physics. The 3 itself was found "by trial and error" on cells of 1.5 degrees (van der Ent et al. 2014, appendix B2).
- Unexplained water: the rules of version 3 (`spread`) and version 4 (`net`).
- Layers: 4 is what the computer could do, not a limit. Time step: half and about double.
- Grid: three times the change with half cells. In 108 made-up storms with a known answer the range held the truth in 96%; with twice, in 87%.
- Noise: as large as the hourly water that ERA5 doesn't explain itself. Three random draws.

A range covers these assumptions. It is not a probability.

## Where the layout helped or hurt
- Helped: finer cells and noise are one subclass of `Flow`, the other rule is one `engine=`. The core didn't change. `made_up` gave storms with a known truth.
- Hurt: `Doubted` overrides `_at` and other private parts of `Flow`, so a change there can break it. `mixing` means something else with
  another number of layers: on the Rhine, 8 layers with 3 look most like 2 layers with 0.5.

## What doesn't work
- **The upper end of "found" is probably too low.** One run with 8 layers and no mixing gives 48.3%, 3 points above 4 layers. It isn't in the range.
- `spread` only works backward. Half cells were tried with 2 layers only.
- Errors in rain and large-scale winds are shared by all runs, so the range can't show them.
- "Complete" mixing is a value of 1,000,000, where the core swaps whole layers (petition of the purist). On the Rhine this moves 0.4% of the map and leaves
  "found" the same. I didn't rerun the Eiffel. That petition, like any change of the core, also makes the saved runs unusable (45 minutes to redo).
- Parcels (scientist) give 37.1% here for our values, and 43.7% with 8 layers mixed by the vertical wind. Both are inside the range. They aren't in the
  figure; `figure(second_opinion=...)` can draw them. The script checks them only if `parcels.py` is there, and says so if not.

## Checks
The tests fail for 13 of the 13 mistakes that I made in the code on purpose; two needed new tests first.

## What I'd keep if only a third could stay
`ask` with its combinations and `causes`, for mixing, layers and the rule. Then half cells. The noise can go: it cost the most code for 2% of the map.
