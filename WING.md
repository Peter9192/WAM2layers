# Wing of the explainer: see every step, and what not to believe

## Try it

Open **[`docs/_static/story.html`](docs/_static/story.html)** by double-clicking. One file, no internet, also on a phone. To make it again (20 s without the
flood; with it about a minute more, and 1.3 GB):

```sh
python -m wam2layers.wings.page --open                                  # --large <Eiffel folder> adds the flood
python scripts/council/explainer.py                                     # my script, unchanged; 12 s
```

## What it shows

1. **The flood of July 2021**, played backward for two weeks: 36.9% evaporated on the map, 44.3% came in over the edge, 15.9% has no explanation.
2. **A row of boxes** that you can check on paper: 8, then 6 and 2, then 4.5, 3 and 0.5. And why a map is smeared.
3. **A day on the Rhine**, step by step. Stop inside a step, choose one of the eight processes, tap on a box: its bookkeeping, the equation, a sentence, and
   the lines of the model. Switch the mixing between 0, 3 and 10. Follow one drop.
4. **Drops become the map**: 27% misplaced with 10 000 drops, 10% with 100 000.
5. **The sentence that was missing:** *When the data lose water without saying why, we leave its tag behind on the rest. That is right if the loss is an error
   that comes back later, and wrong if the water really left.* Both cases are next to each other. Each rule is right once and wrong once.
6. **Why version 3 finds more looking back**, in one box with four numbers: 0.4 instead of 0.2 kg.

All numbers come from the core. The page only adds them up. Before + all changes = after within 1e-12 of the largest value, and hiding any process is
noticed. A test reads the numbers back from the file. With `playwright` installed (it isn't in CI), another one opens the page at phone width, taps on a box, and compares the
table with the film.

Python: `film.py` 307 lines, `page/` 344. The page: 523 lines, without libraries. `docs/processes.md` makes its table of processes from the code.

## Where the layout helped or hurt

- **Helped:** `m.reverse`, `changes` and `PROCESSES` are all that a film needs. No change in the core, no petition. Small made-up weather goes through the same
  functions, so the scenes are real runs. The other rule for vanished water took three lines (a subclass of `Flow`).
- Outside my files I touched `pyproject.toml` (the page has to be in the installed package), `.gitignore`, `docs/index.md` and the changelog.
- **Hurt:** the processes aren't separate functions. `film.CODE` finds their lines in `make_moves` by looking for pieces of text. A test fails if they move. And for
  the backward film I have to rename "rain" to "evaporation", and add the unexplained water myself: seven lines that a next film maker will also need.

## What doesn't work

- The film keeps everything in memory: fine for 41 x 41 cells and a day, not for Eiffel. The flood has only a frame every 4 hours, and no look inside.
- Backward, drops get heavier (that is the price of the rule above). The page draws them larger, but that is hard to see.
- The numbers 72% (the other rule) and 5 to 9% (version 3) are written in the text. They come from the council's experiments, not from this code.
- Tested in Chromium only (light, dark, 1100 and 390 pixels wide). No screen reader, no real phone, and no reader who isn't one of us.
- The page shows one layer below and one above; with more layers it shows the lowest two.

## What I'd keep if only a third could stay

`film.py` without the drops, and scenes 2 and 5 in `docs/processes.md`. The bookkeeping of one cell finds mistakes, and those two scenes explain the
model and its weakest rule. The rest is for joy.
