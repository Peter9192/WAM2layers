# End of the first round of trailblazing

Closed on 22 December 2026, after six steps ("rounds" in `FINDINGS.md`). Earlier versions
of this page are in git.

## What it produced
- A working branch with one step for both directions, any number of layers, a choice of
  advection schemes, and three kinds of data (atmosphere, forcing, output).
- Bugs found in v3, some of them serious (CMIP latitude order): see `FINDINGS.md`.
- A control centre, a config form, a docs page about the structure, a CMIP7 study, and
  lists of papers and events.
- Never tried: Zarr for stores and output, and BMI.

## What comes next
**Start here: `COUNCIL.md`**, the result of the third round (23 December 2026). The second round,
described below, is done too: see `COMPARISON.md`.

**No structured implementation yet.** `WRAPUP.md` describes how to turn this into a new
`PLAN.md` (v3.x, then v4). Peter decided on 22 December to do another round first, and to
write that plan afterwards, from both rounds.

The second round starts again from `main`. Nine agents each take one question to its
extreme, isolated from each other and from this branch, on branches `explore/<name>`:

1. `control-room`: what does a live front end need from the model?
2. `bmi`: what do you gain from a standard interface, and is it worth the compromises?
3. `simplify`: what is the simplest code that does the same?
4. `five-packages`: what in WAM2layers is useful to others?
5. `linear-jax`: are forward and backward really two models?
6. `rust`: is a second language worth it?
7. `right-answer`: how wrong are we, and why?
8. `scale`: what if the data is the bottleneck?
9. `researcher`: which API do users want?

Then the agents discussed each other's results, with this branch as the tenth entry. The
result is `COMPARISON.md`: what they agree on, where they differ, and the tradeoffs.
Peter draws the conclusions for `PLAN.md`.

## Still open from this round
See "Open questions to put in the plan" in `WRAPUP.md`.
