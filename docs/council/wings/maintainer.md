# Wing of the maintainer: the hour that is left

**Try it:** `uv run --extra dev python scripts/strangers.py` (40 seconds after installing). Five strangers send a pull request; you see what the
maintainer sees. Then read [MAINTENANCE.md](MAINTENANCE.md), one page with all that has to be done in a year.

**What it shows**
- `.github/review.py` puts one card on each pull request: do the results change, do the known answers notice small mistakes in the new lines, and what does it cost
  to keep? Bug #539, sent again, is refused in 4 seconds. "Faster" changes no result in four runs, and is still refused: three known answers fail.
- I made 14 mistakes that are not in the exam's own list. The card refused 5, asked the right question for 6, and said "no test notices a difference" for 3. The normal tests
  missed 3 of the 14. **Two got past both:** a forgotten name for time, and files with different times filled up with holes (both in `atmosphere.py`).
- The card on the skeleton itself: 15 of 59 random small mistakes aren't noticed by the exam. Most are limits of plausible values, but `misplaced` is one too.
- Releases: one button and one choice instead of 11 boxes. It compares the results with the last release: from 3.3.1 it refused "fix" and accepted "results" (4.0.0).
- *No owner, no merge*: `tests/test_ceilings.py` fails for a wing without an owner in `wings.toml`, without tests, or with an unlisted package. **Other wings need such an entry
  when they are merged.** It also counts files that aren't Python, and installed packages (at most 10).
- My guess, not measured: 3 to 5 hours a year, mostly reading pull requests; two minutes for those that the card refuses.

**Where the layout helped or hurt.** A run in one line made the comparison possible; `exam()` made it say why. It hurt that some checks are only in `tests/`, so a user's
`exam()` doesn't cover the recipes and regions, and that some messages say little (`[0. 0.] instead of [0. 0.]`).

**Size: 1782 lines instead of 1600.** Without losing anything I found 6 lines (petition). The rest costs somebody something:

| cut | lines | who loses |
|---|---|---|
| shapefiles (`outlines`, `part_inside`): take a mask | 42 | the Rhine user |
| `MISTAKES` from the package to `tests/` | not counted | who wants to test the exam after installing |
| `made_up` to the exam or tests | 36 | who has no data yet |

I would do none of these now, and set the ceiling at 1800. Outside the core I would remove `misc/`, the empty `notebooks/` and the old download scripts.

**What doesn't work**
- Not tried on GitHub: the card in CI, the release, Dependabot's groups and the monthly issue. The workflows pass actionlint, and the scripts ran here. The publishing jobs only run upstream.
- I expect, but haven't seen, that Zenodo notices a release made by a workflow.
- The card can't judge whether a changed result is better. It also runs the code of the pull request, with a token that can only read.
- Someone who changes the exam and the code together gets a question, not a refusal.

**What I'd keep if only a third could stay:** the review card. Then the rule about owners.
