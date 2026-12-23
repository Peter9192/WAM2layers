# Attack by the performance geek (team B)

## Design A: the repair hides broken wind

The repair moves missing water in from neighbouring columns, within about 300 km. It also "explains" water that is missing because the
*wind is wrong*. I ran A's own `Flow` on the small Rhine case:

| | unexplained, no repair | unexplained, repair 300 km | misplaced, with repair |
|---|---|---|---|
| right wind | 20.1% | 4.5% | |
| east-west wind halved | 24.1% | **3.9%** | 14% |
| south wind reversed | 54.7% | **2.1%** | 19% |

So a wrong wind makes A's result look *better*. Without the repair, unexplained water does warn. (B has the same
fault: there it also falls.) And `reach`, a guess, moves the found evaporation of Eiffel from 31 to 41% (A's own table).

**Speed:** 70 to 83 s for one region of Eiffel (A's numbers). B is no better: 50 to 129 s.


## Design C: its default fails on Eiffel

C's default gives unexplained water its own address, *and lets vanishing water take its tag along* (`changes`, `"apart"`). C lists
Eiffel as "not tried". I ran C's `moves.py` there (14 days; the reading and splitting of steps is mine):

| C on Eiffel | found | edge | in the air | unexplained |
|---|---|---|---|---|
| `"apart"` (default) | 17.5% | 10.1% | 0.2% | **72.2%** |
| `"like its surroundings"` | 42.6% | 53.8% | 3.6% | 0 |

Hourly errors in ERA5 wash the tag out. The one-day Rhine case (19%) hides this. A and B met the same number, and changed their rule.
C's range for unexplained water, "from zero to all of it", then becomes 0 to 72%: it says nothing.

**Speed:** for one region C is the fastest of the three: 22 s for the moves, 8 s to follow. But the core has the tracers *first* in memory. By C's own count, 16 regions cost 10 to 28 times one; my limit is 4.
The wing `fast` repairs that with a second version of the step, which must stay equal to the first.

**What held:** almost no wind was held back in 4152 steps (2e-11 of it).

## What is better there

1. **C:** the outer sides are real, so no ring of cells is lost.
2. **C:** the numba loop with tracers last: 1681 tags in 0.44 s, against 3.5 s in B and 12 s in A.
3. **A:** `fewer_cells`: the resolution is a choice of the question. Eiffel at 1° takes 4.5 s.

## Veto

**No veto.** A runs my script. C can after the wing `fast`, if `follow` can use another engine.

## If I could choose one thing

**Must have:** one tag-free set of kg per step, turned into numbers that any engine can multiply, with the tracer dimension last.

**Must not have:** a silent correction of the weather that is on by default. If it is there, report the
unexplained water *before* it too.
