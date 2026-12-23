# The maintainer attacks A and C

I changed one line at a time in copies of both prototypes, and ran their own exams. Hours are guesses, at the same rates as B's 11.

## A: the table

**The exam doesn't protect the part that decides the answer.** `repair` moves Eiffel from 72 to 19% unexplained. I turned it around:
**all five known answers still pass.** For the Rhine, `unexplained` goes from 4.5 to 34.7%, and 3% of the source is misplaced.
Of 13 mistakes, 7 pass: also repair switched off, `reach` ten times larger, rain from the lowest layer only (6% misplaced), weather from the start of the step
(4%), no step splitting, no limit on mixing. So **my own script passes on a broken model**: each check has only one mistake, chosen for it.

Noticed: the south wind turned, evaporation halved or in the wrong layer, layers swapped, lost inflow, hidden unexplained water.

**Cost: about 20 hours a year** (A says 10 to 14). Same basis as B: 8 for dependencies, failures and questions; ERA5 3, ARCO and CMIP6 4, page 2, records 3.
Old boxes must stay readable forever. The ceiling counts Python only, so the page (350 lines) escapes.

## C: the moves

**"14 mistakes, all refused" is true, but all 14 are in `moves.py`.** I broke `weather.py`, where winds become kg. Four of six
mistakes **pass all four cases**: the south wind turned, the south wind halved, rain halved, and the cell area ignored. East wind halved and
evaporation halved are noticed. The storm blows only east, on the equator, and the other cases skip this file. C itself reports that a reversed
south wind misplaces 47%, and that `main` had such a bug for CMIP. Its warning at 15% unexplained may catch it in a real run.

**B has the same hole:** my exam also passes with the south wind turned in the reader.

**Cost: about 17 hours** (C says 12 to 15, "a little more than the maintainer has"). 8 as above, recipes 5, parcels and figures 2, `ask` and the exam 2. Four wings aren't counted.

## Better there than in B

1. **C: rain is the mean over the hour that ends at `time`.** B and my script interpolate it, which C calculates as 12% more for this event. C is right about ERA5.
2. **C: a core that needs only numpy**, and a storm whose truth is calculated without a grid.
3. **A: a checksum of the code as version.** It replaces my `RESULTS` counter, which somebody must remember.

## Veto

**No veto.** Only `assert lines <= 1000` fails in both. A without library, film, world, page and sources is about 860 lines (its own table), so it is possible with wings.

## One thing

**Must have:** one exam in the core, with a list of broken lines in *every* file between the input and the result, reader included. A mistake that nobody notices
fails CI.

**Must not have:** anything in the core without an owner and a check that can fail. Today that is C's parcels, for example: they aren't built.
