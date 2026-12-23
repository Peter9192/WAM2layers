# The gamer attacks B and C

"Ran" means: with their prototypes, on the stored test days. I didn't get Eiffel through the queue: those numbers come from the designs.

## Design B: an address that you can owe water to

**Objection: `unexplained` goes negative, so the score can pass 100%.** "No share can be negative or above one" is
true for one step, not for the answer. I tracked the rain of single cells backward (ran, the 49 wettest of 99 cells per day):

| day | `unexplained`, lowest to highest | negative in |
|---|---|---|
| Rhine 2022 | **-13% to +13%** | 51% of the cells |
| West Africa 1979 | -4% to +3% | 51% |
| Rhine 2020 | -5% to +6% | 35% |

So for one cell, evaporation, edge and air add up to 113%. Larger regions average it out.
Forward, with all air tagged, a cell holds up to 1.12 times as much tag as water. Without rain, that becomes 1.21.

Also: the page only replays; pouring elsewhere needs Python.

## Design C: most of the water gets eaten

**Objection: C never ran Eiffel, and its default will fail there.** `"apart"` lets vanishing water take its tag along. That is what A calls
"reach 0" and B calls "own". On the Rhine they agree: 19.4% (C) and 20.0% (B) unexplained. On Eiffel, A and B measured that rule
separately: **72.1% and 72.0% unexplained**, and 17.5% found instead of 42%. Both dropped it. I expect the same in C; nobody measured it.
`ask` would then answer about "17 to 42%", before mixing is varied.

In my game (ran): of a ball poured, 20% is eaten in one day. Turn off the rain, and it is 28%.

Smaller: `.load()` keeps all moves: about 14 GB for two weeks of Eiffel (calculated).

Held: three colours run at 1050 steps per second (I asked for 300).

## Better there than in A
1. **C: `Moves` is nine plain numpy arrays with a place, and `reversed()` is five lines.** My page could take them directly; from A's
   sparse matrix it must first find the directions again.
2. **B: each process carries its equation, sentence and code**, and `held_back` counts what was limited.
3. **B: the exam breaks 17 lines**. A has five mistakes.

## Veto
**None.** With a wing, both can run my whole script. But `drought.weather.rain[:] = 0` (C) and `change_weather(rain=0)` (B) must also change the water,
as `imagine` does in A.

## If I could choose
- **Must have:** the moves as data that can leave Python: whole numbers, in a page. Anybody can then ask new questions, both ways, without installing. A shows it: 3.6 MB, 40 ms per shot.
- **Must not have:** an address that can be negative, or that eats most of the water. A's `repair` avoids both, at a price: its reach of 300 km is a guess
  (31 to 41% found), and 19% of Eiffel stays unexplained.
