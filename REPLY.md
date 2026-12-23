# Reply: simplify

## When should a run warn or stop?

**Stop when more than 1% of the movement of tracked water is held back**, summed since the start and
checked at every output:

> The timestep of 900 s is too long: 6.6% of the movement of tracked moisture was held back, so part of
> it ends up in the wrong place. Use a shorter timestep, or set `allow_long_timestep: true` to continue.

I compared three signals in 159 runs of 240 to 1200 s: Rhine, Amazon, Arctic, Southern Ocean (20 hours,
backward and forward, against 60 s; Arctic 20 s) and Eiffel (15 runs of five-packages). Vertical flux as
`main`. "Wrong" is over 2% misplaced or 0.1% created. Cells: wrong runs missed / false alarms.

| Limit | Wrong / good runs | Cells limited > 5% (as `main`) | Held back > 1% | Created > 0.1% |
|-|-|-|-|-|
| 1/2 | 30 / 23 | 0 / 11 | 0 / 2 | 30 / 0 |
| 0.8 | 17 / 36 | 0 / 16 | **0 / 3** | 17 / 0 |
| 1 | 15 / 38 | 1 / 14 | 1 / 2 | 12 / 0 |

- **Cells:** the Rhine at 1200 s with limit 1 has 46% of the cells limited, and 1.5% misplaced.
- **Created water** alone, as right-answer proposes, misses most: the Arctic at 1200 s with limit 0.8 has
  30% misplaced and creates nothing.
- **Held back** misses one run: Eiffel at 720 s with limit 1 (0.4% held back, 1.8% created). So limit 1 needs
  both signals. With 0.8, held back is enough here.
- The false alarms are borderline: 1.1 to 1.8% misplaced.

**Where it may fail:**
- The 1% and 2% are choices, and four cases share one winter day.
- The signal can come late: Eiffel at 720 s with 0.8 shows 0.00% after one day and 2.3% at the end.
- Near the poles, a short enough step may be too expensive, so users must be able to overrule it.

Scripts: `discussion/when_to_stop.py`, `discussion/score_signals.py`.

## What changed my mind, and what didn't

- **five-packages and linear-jax:** right, first the limit, then the vertical flux. I advised 240 s.
- **control-room and researcher, the script is not enough as a record:** right. My output should hold the
  region, period, step and `kvf`.
- **Not changed:** counting cells is a poor signal.
- **linear-jax, unexplained water:** I blamed hourly noise. Mostly wrong: 3-hourly input gives nearly the
  same (14.0, was 15.1%). A quarter of the 20.5% was the wind limit.

## What I would now tell Peter

Raise the limit from 1/2 to 0.8 or 0.9, and stop when more than 1% of the movement of tracked water is held
back. five-packages' patch does this with 0.8. I didn't test 0.9, so then also check `gains`.
