# Third round: a council of archetypes designs and builds WAM2layers

Approved by Peter on 23 December 2026, and carried out the same day: see `COUNCIL.md`.

**First steps for the session that runs this:** read `COMPARISON.md` (last round) and
`~/wam2layers/expedition2/_shared/` (`STATUS.md`, `FACTS.md`, `heavy.sh`, `compare.py`, `briefs/`, the Eiffel
reference), which show how the last round was run. Then make `~/wam2layers/council/` with a
`STATUS.md`, the rules and one brief per member, and set an hourly check that resumes the work
after a session limit.

**Goal:** one bold, shared design for the whole package, built far enough to try, with each archetype's own part on top. Not a list of small proposals, no decisions for you, and no new `PLAN.md` yet.

## The council
Each has an ideal WAM2layers, and something they gladly sacrifice.
1. **Sceptic**: trusts nothing without a known answer or an uncertainty range. Wants assumptions and sensitivities in plain sight.
2. **Librarian**: every result reproducible, reusable, citable, FAIR.
3. **Toolmaker**: one versatile code for many data sources, regions and uses.
4. **Moisture scientist**: cares about moisture transport; WAM2layers is one tool, next to tracer models, theory and JAX.
5. **Explainer**: 3Blue1Brown for moisture tracking. Wants every step to be understood by seeing it move, and correct.
6. **Purist**: the most elegant and smallest implementation.
7. **Performance geek**: every percentage counts.
8. **Gamer**: as engaging as possible; accuracy comes second.
9. **Maintainer**: one hour a month. A full member with own proposals to ease maintenance: less code, fewer dependencies, automatic checks and releases. Also says what each design costs to keep alive.

## How we avoid small steps
Bargaining over separate proposals favours what nobody minds. So they agree on the **whole** first, and then build in parallel directions.
1. **Base**: branch `council/base` from `trailblaze`, plus the no-brainers of last round that it still lacks. I check that first: compression, cell area and a better wind limit are there already. Candidates: stop when the time step is too long, extreme weather tests, settings in every output, whole-number pressure levels, one tagging step too many, several regions per run.
2. **Dreams**, written alone: a one-page vision, and a short script or notebook that should work in the ideal package. These nine scripts are the test for every design.
3. **Three complete designs** by mixed teams that don't naturally agree: Purist + Gamer + Librarian, Performance geek + Explainer + Maintainer, Sceptic + Toolmaker + Moisture scientist. Each design has a package layout, the main objects and functions, what gets deleted, and all nine scripts written out against it. Timid designs go back: each must drop or replace something large.
4. **One layout**: everybody attacks the other two designs with evidence, then a neutral architect (one extra agent) merges them into one. Not the average: for each conflict it picks a side and writes down why, and who lost. Each member may veto once, only if their own script becomes impossible.
5. **Skeleton**: one agent builds that layout in one go, until Eiffel and the small cases run with explained results. Old names and configs may break.
6. **Wings**: each member builds their own dream on the skeleton, in their own branch, without changing the core. Whoever needs a change in the core must win over two others. That shows where the layout is wrong.
7. **Second lap**: the core changes that were won go in, the wings are merged, and all nine scripts run again. More laps are possible whenever you like.

## Two experiments that run anyway
- **Every pixel its own tracer**: a table "from each cell to each cell". First the 1° example (2,400 cells), then Eiffel at 0.25° (38,841 cells, about 6 GB per direction), starting from the code of `linear-jax`. At its earlier speed that takes over an hour per direction on your graphics card.
- **Forward against backward, for every pair of cells**: the two tables should mirror each other. This maps where the model is inconsistent, with the wind limit of `main` at 1/2 and 0.8.

## Practical
- **Result**: `trailblaze/COUNCIL.md` with the dreams, three designs, chosen layout, who lost what, minority opinions, and what each wing showed. I check the skeleton and wings in fresh clones.
- **Pushing**: `council/*` branches to your fork, with draft PRs for the three designs, the skeleton and each wing. Nothing upstream.
- **Time**: about 6 hours up to and including the skeleton, then 6 to 9 hours for the wings with two at a time, plus waiting for session limits. Based on last round: 1 to 1.7 hours per build, 10 minutes per discussion turn. So tomorrow you'd probably find the designs and skeleton, and the first wings.
- **Order of the wings**: Sceptic, Explainer and Maintainer first, unless you prefer others.
- **Against groupthink**: they're the same AI, so dreams and first judgements are written before reading others, and agreement alone isn't evidence.
- Heavy jobs go through `heavy.sh`, as before, with an hourly check to resume after a session limit.

## Other options, if you prefer
- **Many short laps** on small proposals: safer and easier to follow, but slow to gain momentum.
- **Keep the three designs apart** and build all three skeletons: more contrast for you, about 4 hours extra, and no shared code at the end.
