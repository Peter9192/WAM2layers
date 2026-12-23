# The purist's wing: the model again, on two pages

> The petition below went in: in `council/together` the core mixes completely at most, and equals the table within 1e-15.

## Try it

```sh
python -m wam2layers.wings.second_opinion   # the core next to the table, a few seconds
python -m wam2layers.wings.repair           # two rules for unexplained water, 20 s to a minute
```

And read `src/wam2layers/wings/table.py`: 89 lines of code, 134 with the explanation. It needs numpy only.

## What it shows

**The core is right, twice.** `table.py` writes every movement of water as (from, to, kg), and does the wind, the exchange, the tag
and the time steps again. On three real days it equals the core within 1e-12 of the tagged water, and in 388 random weathers within 5e-14, if
one line of the core is changed:

**The core mixes too much.** It says that draughts "can't do more than mix completely", but it lets two layers swap all their water. With
much mixing, a tag in the upper layer is then for 90% in the lower one after one step, where completely mixed is 57%. With the usual mixing of 3 it
doesn't matter (0.0001% at most); with 10 it misplaces 0.01 to 0.03%, with 100 0.3%. The exam had the same mistake in a known answer. See the petition.

**It is a second exam.** Of 62 deliberate mistakes in `moves.py` and `flow.py` it notices 50 (add `--mistakes`, a minute). The other 12 are mostly in warnings, periods and starting
water, which the table doesn't have.

**My rule against "net".** Missing water first comes from neighbouring columns, within a guessed 300 km. Then nothing can be negative.

| % of the tagged rain | truth: found | net: found / no reason / misplaced | repair: found / no reason / misplaced |
|---|---|---|---|
| 2% noise in the water, every hour | 41.4 | **41.5 / 0.0 / 0.1** | 41.0 / 1.7 / 1.4 |
| half of the rain missing in the data | 86.4 | 129.6 / -64.8 / 10.3 | **86.4 / 0.0 / 0.0** |
| half of the evaporation missing | 41.4 | 20.7 / 20.7 / 0.0 | 20.7 / 20.7 / 0.0 |
| the wind reversed | 41.4 | 26.3 / 0.0 / 75.5 | 26.3 / 0.0 / 75.5 |
| Rhine, real (truth unknown) | | 6.7 / 6.5 / - | 6.8 / 4.5 / 1.8 from net |

One win each and two draws. Net is better with noise, and has no guess. Mine is better when water keeps vanishing. A reversed wind fools both, without a trace.
So I no longer ask for the repair in the core. But a run that finds more than 100% should not be trusted, and net can say that.

## Where the layout helped or hurt

It helped: section 3 was enough to write the model again. `exam.copy` made it easy to test the comparison itself. Subclassing `Flow` was enough for another rule.
It hurt: a rule can't have its own address, so in the repair, forward, vanished water counts as `edge`.

## What doesn't work

- **It isn't fully independent.** I had read an earlier version of the core before I wrote it, and both follow the same layout. A mistake in the description is in both.
- The table stops where the core holds wind back (12 layers on the Rhine day). It needs evenly spaced latitudes, and has one tag at a time. It is 2 to 10 times as slow.
- The repair is only for small areas (up to 5000 columns), and not on a globe. I didn't run it on Eiffel here.
- I also tried random changes of the core, to look for more gaps. That run used up all memory and took the computer down, with everybody's jobs. It gave no results, and I didn't repeat it.

## What I'd keep if only a third could stay

`table.py` and its test. It is the page to give to a student, and the only check of the core that isn't a list of answers.
