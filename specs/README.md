# Specs: what we want to do with WAM2layers

Each file here describes one workflow that we wish for, and how far we are. The script at the top is the goal: when it runs as written, and everything under "Done when" is true, the workflow is ready. `PLAN.md` says what we work on now, these files say what it is for.

| | Workflow | What it tests in the package | Today (31 December 2026) | PRs to go |
|---|---|---|---|---|
| 1 | [Reproduce INSPIRE](1-reproduce-inspire.md) | that published results stay the same, almost the whole globe, stages with files in between | The published files can be read, and the comparison works. No run yet | 1 |
| 2 | [Several reanalyses](2-several-reanalyses.md) | the input format, downloads, other grids | ERA5 only; nothing to compare results with | 7 |
| 3 | [How sure is the answer?](3-how-sure.md) | other solvers, sensitivity | Settings: yes. Another scheme: only by overwriting our code | 4 |
| 4 | [Rain in a warmer climate](4-warmer-climate.md) | climate models, calendars, long periods | It runs for five days of one model, downloaded by hand | 4 |
| 5 | [Many events and regions](5-many-events.md) | scale, starting again after a crash | A loop works. Two regions at once gives a wrong answer without a warning | 3 |

"Today" was tried with the code of #108, not guessed. The number of PRs is an estimate.

**These are being revised one by one** (31 December 2026). Peter's comments on 2 are processed. The same for 1. The plan for the others:
- 3 is split in two: the same data with other settings, and your own solver. A more flexible description of the grid is an [idea for later](https://github.com/Peter9192/WAM2layers/issues/113).
- 5 also gets: track from each shape in a shapefile separately.
- 4 becomes: several climate models, tracked forward, with regions from shapefiles or by name from SREX. `regionmask` has those 26 regions, but `load_region` can't use them by name yet.
- `combine` adds up the output of several periods. Peter doubts if it should be a public function: often one line of xarray is enough. Look at this when all workflows run.
- New: moisture recycling. A recycling ratio needs all rain, and `wam_output` only has the tagged and the found water.
- New: a storm in the United States, with a region that moves along, and NARR or HRRR next to ERA5. HRRR (3 km, hourly) is public on AWS, with humidity and wind on pressure and model levels, rain, and the latent heat flux. A file is 0.4 to 0.7 GB for each hour, but you can read single variables. For NARR, the server of NOAA didn't answer on 31 December; NCAR has it too. Both have a Lambert grid, as CERRA.

**Order.** First 2, because its functions are what the others build on. Then 1, that needs `download` and `preprocess` for ERA5 from it.

## What the workflows share

| Building block | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| `download` and `preprocess(start, end, box, folder)` for each dataset | x | makes it | | x | |
| Public names: `import wam2layers as wam` | x | makes it | x | x | x |
| All settings, licence and credit in the output | x | makes it | | x | x |
| The same tests for each dataset | | makes it | | x | |
| `compare` and `plot_comparison` | | makes it | x | x | |
| A Lambert grid | | makes it | | | |
| The same tests for each solver | | | makes it | | |
| Regions: one short function instead of `utils/tagging_region.py` | | | | | makes it |

## Three contracts

Parts of the package only meet in these three places. Whoever keeps to a contract can change everything behind it.

**1. A dataset gives `wam_input`.** An xarray dataset with the variables, units and dimensions in `INPUT_VARIABLES` (`reference/variables.py`). `check_input` verifies it, and [the user guide](../docs/userguide/preprocess.md) explains it. The core never knows which dataset it is.
- To add: a dataset is a script with two functions: `download(start, end, box, folder)`, that skips what is there, and `preprocess(start, end, box, folder)`. The last one returns every time from start up to and including end. The transport of the first time may be missing, because it belongs to the interval before. The attributes have all settings, the licence of the data, and the citation and credit that it asks for.

**2. A solver is a function like `track`.** It takes `wam_input` and a tag, `rain=` or `evaporation=`, and returns `wam_output`. It doesn't know about files, dates or datasets. It may have settings of its own.
- To add: tests that every solver has to pass, see [workflow 3](3-how-sure.md).

**3. An analysis takes `wam_output`.** An xarray dataset with the variables in `OUTPUT` (`tracking.py`), in mm. All tagged water is somewhere: `tagged + gained = found + left_domain + lost + in_atmosphere`. The attributes say how it was made, and have the licence and credit of the input.
- To add: `check_output`, that verifies this. Now only tests do.

## How to work with a spec

For a person or an agent who builds a step:

1. Read this page, the spec, and `CLAUDE.md`. Take one step: it is one PR. Say so in the PR: "Step 2 of workflow 1".
2. Start with the tests for the points under "Done when" that belong to the step. They fail for the right reason, and are marked `xfail(strict=True)`. The last commit removes the marks.
3. Only build what the spec asks. If you need more, or if a point turns out to be impossible or unclear, stop and propose a change of the spec, in a commit of its own.
4. Never loosen a point under "Done when" to make it pass. Only Peter changes those, and the script at the top.
5. Update "How far are we" in the same PR. If you measured something, write down the case and the date.

Each spec has the same parts: the question and the script, *Done when* (points that you can check), *How far are we*, *Decide first* (choices for Peter, with advice), *Steps*, and *Not in this spec*.

Keep a spec to about a page. Reasons and history belong in `PLAN.md`, and how the code works in `CLAUDE.md`.
