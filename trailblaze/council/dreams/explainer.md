# The explainer's dream

## My ideal WAM2layers

A film studio for moisture. You track rain and get a **film**: every step, with every movement of water in it.
`wam.play(film)` writes one page. In it you:

- play the day backward, and stop *inside* a step: first the wind, then the exchange between the layers, then rain and evaporation;
- click a cell and see its bookkeeping: what it had, what came in and through which side, what left. Next to each number:
  the equation, one sentence, and the lines of Python that did it;
- follow one drop. Then 300. Then see that 100 000 drops make the map;
- switch the mixing (`kvf`) between 0, 3 and 10, and see the sources shift.

The same `track` runs nine cells that you can check on paper. The documentation is a series of such scenes, from one
cell to the Rhine. If you can't draw a process, it doesn't go in.

## What I gladly sacrifice

- The YAML config, all commands, log files, the profiler, restart files.
- Global runs, and anything that doesn't fit in memory.
- CMIP6, UKESM, ARCO, OPeNDAP and downloading. I want one small, prepared case per lesson.
- MPDATA and the flux limiters: everybody understands "a quarter moves on". The price: 4.6% misplaced water for Eiffel (right-answer).
- `cap_outflow`, `fit_in_column` and the clipping as silent repairs. If needed, they are processes with a name and a colour.

## What must be true of the package

1. **A step is a list of named processes.** Each returns how much water it moves, from where to where. The step only adds them up.
   Test: before + all changes = after, in every cell, within 1e-9.
2. **Explanation and code live together.** Each process carries its equation and one sentence; docs and page read them there.
   Test: a process without them can't run.
3. **No cell gives away more than it holds**, all processes together. Then the numbers are also chances for a drop.
   Test: the shares leaving a cell add up to at most 1, in every step.
4. **The same `track` runs nine toy cells and real weather**, without files or config. Test: paper gives 4.5, 3, 0.5.
5. **No physics in the page.** It shows recorded numbers. Test: read them back from the file and compare.

## What my script must show

The paper case; the bookkeeping per process; drops approaching the map as 1/sqrt(number); one offline page with the
film's own numbers. **It must fail** if water changes without a named process. The script hides each main process in turn,
and the check has to notice.

*Tried on this data, with a throwaway prototype on the present functions:* drops misplace 30% (10 000)
and 9.5% (100 000, 1.6 s); all movements take 1.9 MB compressed. Today demand 3 fails: in 451 of 463 956 cases a cell
promises more than it holds, up to 113%. Not tried: the page and the toy case.
