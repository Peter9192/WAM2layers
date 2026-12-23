# Attack by the scientist

**First my own design: C's default is wrong.** I ran it on Eiffel (14 days, 300 s, nothing held back):

| | found | edge | in air | unexplained | misplaced next to "spread" |
|---|---|---|---|---|---|
| C, "apart" | 17.2% | 10.1% | 0.2% | **72.5%** | 19% |
| B's "net", in C's moves | 36.9% | 44.3% | 2.9% | 16.0% | 4% |
| "spread", as `base` | 42.5% | 53.9% | 3.6% | hidden | |

"Apart" counts errors that cancel an hour later. It is A with reach 0, and B's rejected "own".

I tested the definitions in a made-up world with a known answer: steady wind, rain equal to evaporation, 10 days, one layer. Then I
added errors of ERA5's size (0.32 mm per hour), or a lasting one. Found relative to the truth; misplaced:

| Error in the data | C "apart" | B "net" | `base` "spread" | A, 300 km |
|---|---|---|---|---|
| water, single cells | 0.78; 7% | **1.00; 0%** | 1.00; 0% | 0.99; 4% |
| water, patches of 100 km | 0.79; 7% | **1.00; 0%** | 1.00; 0% | 0.94; 11% |
| wind, patches of 100 km | 0.80; 12% | 0.94; 9% | **1.00; 9%** | 0.98; 13% |
| wind, patches of 500 km | 0.81; 24% | 0.97; 23% | **1.01; 22%** | 0.95; 28% |
| evaporation 20% too low | 0.80; 0% | 0.80; 0% | 0.86; 2% | 0.80; 0% |

In the last row 0.80 is the honest answer: the rest is unexplained.

**In a paper I would defend "net"**: errors that cancel, cancel; lasting ones stay visible; both directions agree. It is an accounting
rule, not physics. I would show "spread" next to it.

## Design A: the repair makes good winds worse
When the water is wrong and the wind is right, A changes the wind. Even when the winds *are* wrong, it misplaces more than "net", which
changes nothing (13 against 9%, 28 against 23%). With 1000 km it gets worse still
(14, 29%), while the unexplained part looks better.

## Design B: "net" can be negative, and B only implies it
With evaporation 20% too *high*, `unexplained` is **-10.6%**, and found is 1.20 times the truth. The places still add up to
100%. Show the sign, and what appeared and vanished. "No other choice" goes too far: for wind errors "spread" gets the total better.

## Both A and B: rain at the wrong time
ERA5's rain is the sum of the past hour. A and B interpolate it, half an hour late. For the Rhine (12 to 23 h), A tags **13.6% more rain**
than fell in those hours (ran). B has the same line (`Weather.step`; read, not ran). Every budget still closes.

**What held:** without errors, all definitions, also A's, agree within 0.1 percentage point.

## Better there than in mine
1. B: "net": divide by `before - vanished`, and book `appeared - vanished`.
2. B: named processes with their equation and code, and 17 broken lines. The transpose and the balance miss 10 of them.
3. A: `fewer_cells`, for a fast first answer.

## Veto
None. My script runs on A without parcels, and B allows it with a wing. My line `unexplained > 0` must go: with "net" the sign is a
result.

## One thing
- **Must have:** "net", with this made-up world and its errors in the exam.
- **Must not have:** a repair of the winds that is on by default.

*Limits of my test:* one layer, one wind, one random draw, and errors that I made up. Errors in the water that cancel favour "net" by construction. I don't know
how much of ERA5's error sits in the water, and how much in the wind. Scripts: `attacks/scientist/`.
