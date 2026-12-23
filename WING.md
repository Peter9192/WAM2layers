# The toolmaker's wing: many sources, moving regions

**Try it**, in about 100 seconds (600 MB of memory; the second time 8, from `weather/`), without an account: `pip install -e '.[arco]'`, then `python scripts/council/storm.py`. It writes `storm.png`;
a copy is in `scripts/council/storm.png`. The question takes one line per source: `questions.ask(weather, lambda f: questions.around(storm, f, km=700))`.

**What it shows.** Where did the rain within 700 km of typhoon Merbok (September 2022) evaporate, while it moved from 27 N to Alaska across
the date line? `questions.storm` follows the lowest pressure. The tagged region moves along, and two sources get the same question.

| | tagged | found | through the edge | still in the air | unexplained |
|---|---|---|---|---|---|
| ERA5, 1.5 degrees | 119 km3 | 69% | 4% | 35% | -7% |
| NCEP/NCAR, 2.5 degrees | 106 km3 | 68% | 8% | 38% | -14% |

On boxes of 5 degrees, 11% of the origin is somewhere else. That is source and grid together; I didn't separate them.

**Real files**
- ERA5 at 1.5 degrees (WeatherBench 2, Google's cloud), against ERA5 files of the Climate Data Store on 36 cells: rain correlates 0.9994, water differs 3%, winds 6 to 13%.
- NCEP/NCAR (NOAA). I assumed that its fluxes cover the 6 hours after their label. Against ERA5, rain then correlates 0.77; shifted by one step 0.49 or 0.66.
- The date line: the storm above. A globe: the same storm in ERA5 without edges gives the same map (0.2% misplaced), and what left through the edge is accounted for.
- The original ERA5 at 0.25 degrees (ARCO-ERA5): two hours only, in 37 s. The largest difference with the Climate Data Store files is 2% of the largest wind, 0.4% of the water.
**Only made-up files:** UKESM (CMIP7). The download of two days over Europe gave nothing in ten minutes, so I stopped it. Grids, heights and the calendar are tested with made-up files.

**Where the layout helped.** `track` takes any [time, lat, lon] tag, so a moving region needed nothing in the core. Recipes covered ERA5 and NCEP.
**Where it hurt.** The reader leaves a gap at the date line, and stops if height levels start at the ground; the wing works around both, and
`petitions/toolmaker.md` has a small patch. `Recipe.edges` gets only levels and surface pressure, but UKESM needs temperature too, so its recipe is made while reading.

**What doesn't work**
- A whole globe is slow: cells near the poles are narrow, so ERA5 needs 576 steps per 6 hours: 168 s and 8.8 GB for 12 days. Cut at 80 degrees it takes 8 s, with 0.2% misplaced.
- `_shared/light.sh` can stop the demo and `arco.full`: its limit counts reserved memory. `heavy.sh` works.
- Both sources have large gaps in their own water balance (unexplained above), partly because the winds are 6 hours apart.
- `storm` follows a pressure minimum: good for a deep cyclone, not for a front. For a front, give your own tag or path.
- WeatherBench 2 stops on 10 January 2023. The servers can change; `WAM_ONLINE=1 pytest tests/wings/test_toolmaker.py` checks them, normal tests don't use the internet.

**If only a third could stay:** `around`, `ask` and `compare`, and `arco.atmosphere`. UKESM goes first.
