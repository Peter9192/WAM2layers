# The explainer attacks A and C

## Design A: it draws water where no wind blew

My script ran in its prototype, and everything held: no gap, true drops (29%, then 11% misplaced), no negative share. My objection is
`repair`, which moves water between columns to close ERA5's balance.

Measured on the small Rhine day, `reach` 300 km:
- Per step, `repair` changes the tagged water in the cells by 21% of what the wind changes. That is **8 times the evaporation**, the thing we look for.
- In kg, it moves 7.4% of what the wind moves (the design reports 2.4%, for one step of Eiffel). 48% of that goes **against** the wind.
- One column that misses water gets it from 145 cells (each at least 0.1% of it), within one step of ten minutes.

What do I tell a student? "The water went east, because a solver wanted it"? The guess of 300 km decides whether Eiffel gives 31, 37 or 41%.

## Design C: its default was already rejected, twice

`unexplained="apart"` is the same rule as `"own"` in B and `reach=0` in A. On the Rhine they agree: 19.4, 20.0 and 20.1% unexplained.
A and B both ran that rule for the 14 days of Eiffel: **72% unexplained**, and 17% found. C lists Eiffel as "not tried". My own run of C on Eiffel never got its turn
in the queue, so 72% is what I expect, not what I measured. The answer would mostly be "we don't know".

Smaller (`moves.py`, `make_moves`): `up` and `down` are the net exchange **plus** the mixing. After that line nobody can tell them
apart, so the page can't show what `kvf` does, while `kvf` is the largest doubt. C's version of my script never hides `unexplained`. "The text and equation of each process" are promised in `core/follow.py`; the prototype has none.

## Better there than in B

1. **C: `Moves.reversed()`.** Backward is the film played in reverse, in one function of six lines. B has two loops.
2. **A: the page carries the table.** Pour water anywhere, without a server, and without wind or mixing in JavaScript.
3. **C: the exam is examined.** 14 deliberate mistakes, and each case says which mistake only that case notices.

## Veto

None. A ran my script, except the page. C can, with a wing.

## If I could choose one thing

**Must have:** the step *is* a list of named processes (exchange and mixing apart), each with its equation, its sentence and its code. Before + changes =
after, and hiding any one of them is noticed.

**Must not have:** a movement of water that only exists to close the books, drawn or summed as if it were transport. Doubt gets its own colour. This also
hits B: with `"net"`, the tag stays when its water vanishes, and drops grow. All three designs still lack a rule for unexplained water that I can
explain in one honest sentence.
