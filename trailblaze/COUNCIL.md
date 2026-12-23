# The council: third round of trailblazing

Nine archetypes dreamt, designed, attacked and built one new WAM2layers, on 23 December 2026. This page tells what
came out. It asks nothing of you, and there is no new `PLAN.md` yet.

## What to look at first

Everything is on this computer in `~/wam2layers/council/together`, and in draft PR
[#49](https://github.com/Peter9192/WAM2layers/pull/49).

1. **Open `docs/_static/story.html`** (double-click, 10 minutes). The flood of July 2021 played backward, every step
   explained, and what not to believe.
2. **Play `docs/_static/rain-golf.html`** (5 minutes). Pour water in the air, and make it rain in the right place.
3. **Look at [the Eifel with its doubt](council/figures/eiffel_with_doubt.png)** and [a second method](council/figures/two_methods.png).
   These are the results with the most to say about moisture.
4. **Click on any region**: see [Try the rest](#try-the-rest). You get where its rain came from and where its evaporation went.
5. **Read `src/wam2layers/moves.py`** (225 lines): all the physics. Or `wings/table.py` (134 lines): the same model, written again.

**The five things I would remember:**

- **Forward and backward now agree exactly**, and we know why they didn't. ERA5's water balance doesn't close. In version 3,
  water that appears from nowhere keeps its tag backward, but has none forward.
- **For the flood, 36.9% of the rain evaporated on the map; the range is 34 to 53%.** How much the two layers mix matters
  far more than everything else. The usual value of 3 came from trial and error, and the vertical wind explains only 0.26.
- **16% of that rain has no explanation**, and even that is the small difference of two large numbers: 133% appears and 117% vanishes.
  Version 3 hides this.
- **The core has 1785 lines instead of 5138**, with a third of that for an exam that is itself tested with 86 mistakes.
- **Nobody owns the wings.** Together they are three times as large as the core. That is the price of the fun.

![The flood of July 2021, played backward](council/figures/story.png)

## The dreams

Written alone, before anybody read another ([all nine](council/dreams), each with a script that should work).

| | Dream | Gladly sacrifices |
|---|---|---|
| Sceptic | never an answer without "how do you know?" | single runs, speed |
| Librarian | every figure can be repeated and cited | speed of working |
| Toolmaker | air from anywhere, hundreds of questions at once | the closed list of datasets |
| Scientist | a library about links between evaporation and rain, with several methods | the name WAM2layers |
| Explainer | a film in which you can stop inside a step | big data |
| Purist | one table of moved water, 300 lines | old users |
| Performance | every pixel its own tracer | readability |
| Gamer | a world to pour water in | accuracy |
| Maintainer | 1000 lines, three packages, an hour a month | every feature that needs care |

Most gladly gave up the YAML config and the command line, although the Librarian and the Gamer still used commands. They are the same AI, so agreement isn't evidence.

## The three designs

| | Team | Idea | Unexplained water | Eiffel |
|---|---|---|---|---|
| [A](https://github.com/Peter9192/WAM2layers/pull/38) | Purist, Gamer, Librarian | one sparse table of moved water | repair the winds, within a guessed 300 km | 70 to 83 s, 19% unexplained |
| [B](https://github.com/Peter9192/WAM2layers/pull/36) | Performance, Explainer, Maintainer | six named processes, at most 1000 lines, the rest without owner goes | net: what appears minus what vanishes | 50 to 129 s, 15% |
| [C](https://github.com/Peter9192/WAM2layers/pull/37) | Scientist, Sceptic, Toolmaker | methods with assumptions and ranges, any data source | each error apart | 30 s, 72% |

All three arrived at the same heart: **first work out how many kg move from where to where, and only then follow a tag.**
Backward is then the same film with "from" and "to" swapped.

They disagreed on the water that ERA5 can't explain. In the [attacks](council/attacks), that decided it:

- C's own Sceptic and Scientist voted against C: harmless noise in the data becomes "unexplained", 72% for Eiffel.
- A's repair gives *less* unexplained water when the south wind is reversed. It hides broken data.
- B's rule survives noise and has no guess. But it can be negative, and can find more than 100%.

Nobody used a veto.

## The layout, and who lost what

By a neutral architect, in [LAYOUT.md](council/LAYOUT.md). Three plain xarray datasets: atmosphere, forcing, output. A question is a
script of ten lines.

| Conflict | Chosen | Lost |
|---|---|---|
| unexplained water | net, always shown with what appeared and vanished | Purist (repair), Scientist and Sceptic (apart) |
| speed | numpy, but an engine can replace the whole step | Performance: no numba in the core |
| reading data | one reader in the package | Maintainer |
| size | 1600 lines; it became 1785 | Maintainer, who wanted 1000 |
| records, ranges, films | wings | Librarian, Sceptic, Explainer |
| better transport (MPDATA) | no: then forward and backward differ again | accuracy: 4.6% misplaced on Eiffel. Finer cells are the cure |

**Gone:** config, command line, downloads, restart files, OPeNDAP, the choice of schemes. Old files with layers can still be read.

## Minority opinions

The architect wrote down what each loser would say:

- **Purist:** "A guess of 300 km that is printed is more honest than a rule without a parameter that finds 170% of the rain." (Later the Purist measured both
  rules: one win each and two draws. It is no longer a wish for the core.)
- **Sceptic:** "Eiffel has 133% appearing and 117% vanishing, and you print 16%. That isn't an answer; it is luck that they cancel."
- **Maintainer:** "You write 1600 with nine wings next to it, and I am the only owner in sight."
- **Scientist:** "... you closed the door on better schemes for an exact transpose, which proves nothing about the atmosphere."
- **Performance:** "The step exists twice from day one: numpy and numba."
- **Old users:** "Nobody asked us." The architect: "True."

## The two experiments

**Every pixel its own tracer**, for the flood at 0.25 degrees: 38 841 tracers, forward and backward, with version 3's rules. Then we compared all 1.5 billion pairs.

| | Wind limit 1/2 (version 3) | 0.8 |
|---|---|---|
| backward finds more than forward | 8.9% | 5.3% |
| ... within 100 km | 1.3% | 1.2% |
| ... at 2000 to 4000 km | 23% | 12% |
| water that is with another pair of cells | 5.3% | 3.4% |

![Backward compared with forward, wind limit 1/2](council/experiments/directions_c1_l0.5_dt480.png)

**The cause.** Going back, version 3 treats water that appeared as if it had been there all along. So evaporation gets the credit for it, more often the
farther the water travels. At 1 degree I changed only that: +5.66% became +0.003%. With two small details also equal, the tables are identical
([cause.py](council/experiments/cause.py)). The wind limit adds to it, because wind that is held back also becomes unexplained water.
The new core has this rule built in: for Eiffel, both directions give 1.06550643e+11 kg from a box around Brittany.

## The skeleton

[#39](https://github.com/Peter9192/WAM2layers/pull/39). Eiffel takes about 25 s on a quiet computer. The difference with the old code is explained cause by cause
in its `COUNCIL_NOTES.md`: 3.6% of the source is elsewhere than on `base`, mostly by the rule for unexplained water and by taking the rain in the right half hour. After putting
the old habits back, 0.08% is left. With `main`, 0.65% stays unexplained.

## What each wing showed

| Wing | What it showed | Weakest spot |
|---|---|---|
| [Explainer #40](https://github.com/Peter9192/WAM2layers/pull/40) | The sentence nobody had: "When the data lose water without saying why, we leave its tag behind on the rest. That is right if the loss is an error that comes back later, and wrong if the water really left." | no outside reader yet |
| [Maintainer #41](https://github.com/Peter9192/WAM2layers/pull/41) | A review card for each pull request: an old bug is refused in seconds. A release is one button | the release never ran for real |
| [Performance #42](https://github.com/Peter9192/WAM2layers/pull/42) | Click a region, and see both directions in 30 ms. 1681 regions cost 95 to 190 times one | a second loop that must stay equal to the core |
| [Librarian #43](https://github.com/Peter9192/WAM2layers/pull/43) | A png that can be calculated again, and says which line of code or which file has changed | 1300 lines |
| [Gamer #44](https://github.com/Peter9192/WAM2layers/pull/44) | An honest game: the score is within 0.07 points of the core for every place | five days at 1 degree is all that fits |
| [Scientist #45](https://github.com/Peter9192/WAM2layers/pull/45) | Drops instead of cells, without shared code: 37.1 against 36.9%. Eight layers mixed by the vertical wind put 22% elsewhere | shares ERA5 and "net" with the core |
| [Purist #46](https://github.com/Peter9192/WAM2layers/pull/46) | The model again in 89 lines of code. **It found a mistake in the core that the exam had too** | had read an earlier core |
| [Sceptic #47](https://github.com/Peter9192/WAM2layers/pull/47) | The range, and its causes: mixing moves 31% of the map, everything else at most 6% | the upper end is probably too low |
| [Toolmaker #48](https://github.com/Peter9192/WAM2layers/pull/48) | A typhoon followed across the date line, in ERA5 (69% found) and NCEP (68%) | UKESM only with made-up files |

![An answer with its doubt](council/figures/eiffel_with_doubt.png)

## The second lap

Four [petitions](council/petitions) for the core got their two votes, and are in `council/together`:

- **Purist:** strong mixing swapped whole layers instead of mixing them. With the usual 3 it hardly matters (0.0001%), with 100 it is 0.3%.
- **Toolmaker:** levels in any order, and areas across the date line. The Purist and the Sceptic each found that the first version also shifted whole globes,
  and voted yes with a correction. I wrote the final lines, close to the Sceptic's version, and tests for them.
- **Librarian:** a mixing function can't hide an array, and the checksum includes the recipes.
- **Maintainer:** six lines less.

I repaired one more: a run whose tags have no names couldn't be continued. All nine wings are merged, and all nine scripts run on the result. Eiffel didn't change.

## Where the layout is wrong

- **The processes aren't separate functions.** The film finds their lines by searching for text.
- **`Moves` doesn't say where each process leads.** The game and the pixel table each work that out themselves.
- **An engine gets one step at a time.** With thousands of tags, six steps in one pass are faster, so the table has its own loop.
- **A globe is slow:** 168 s and 8.8 GB for 12 days at 1.5 degrees. Narrow cells at the poles set the step for all. Cut at 80 degrees it takes 8 s.
- **"No owner, no merge" met nine wings without an owner.** One test fails on purpose, and says so.

## How far to trust this

**I checked myself, in fresh clones:** the tests, the scripts, Eiffel, forward against backward, and the pages in a browser. I also made 29 new mistakes on purpose: 15 in the
architect's prototype, of which its exam missed 6, and 14 in the skeleton, of which it missed 2. The exam was extended after both.

**Not checked, or missing:**

- Nobody outside the council has seen it. All members, the architect and I are the same AI.
- No answer is compared with a weather model that tags its own water. Agreement between methods doesn't show that they are right.
- The Sceptic's range for Eiffel was made before the repair of the mixing, which touches its extreme end. On the Rhine that moved 0.4% of the map.
- Real CMIP6 and UKESM files were never read.
- The review card on #49 is red. That is expected: it compares with `develop`, which has the old package.
- The pixel table with the new core is ready at 0.5 degrees. At 0.25 degrees it isn't finished.
- At 19:25 one member's experiment used all memory, and took the computer down for everybody. Nothing was lost except unfinished runs. There is a hard limit now.

## Try the rest

In `~/wam2layers/council/together`, each script takes from a second to four minutes:

```sh
.venv/bin/python scripts/council/purist.py     # one question in both directions; also explainer, gamer, ...
.venv/bin/python -m wam2layers.wings.every_pixel serve ../eiffel-table-half        # then open http://localhost:8000
.venv/bin/python -m wam2layers.wings.library what scripts/council/mailed.png --data tests/test_data
.venv/bin/python scripts/strangers.py          # five strangers send a pull request
```

The texts of the members are in [`council/`](council); how each wing works is in `docs/council/wings` of the branch `council/together`.
