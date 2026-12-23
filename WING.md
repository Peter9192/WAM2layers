# Wing of the librarian: a figure that knows where it comes from

**Try it** (2 seconds after installing). Somebody mailed you `scripts/council/mailed.png`, made on this day with slightly other code:

```sh
uv run --extra dev python -m wam2layers.wings.library what scripts/council/mailed.png --data tests/test_data
uv run --extra dev python -m wam2layers.wings.library repeat scripts/council/mailed.png --data tests/test_data --trust
```

The first tells the question, settings, data and code, and shows the line of `moves.py` that is different now. The second calculates it again: data and layers are the same, tracking isn't
(0.32% lies elsewhere), and with the code *inside the figure* it is. Also try `script` (the question as ten lines of Python), `cite` and `compare`.

To record your own work, change one line in a script: `from wam2layers.wings.library import recorded as wam`.

**The catalogue:** open `~/wam2layers/council/catalogue/catalogue.html` (2.7 MB, not in git). It has 11 runs with a record: Rhine, Lake Volta and Eiffel, with other mixing, layers and steps. Tick two to see what
differs. It also lists 16 outputs that other members made with the core alone. Make it: `scripts/council_runs.py`, then `python -m wam2layers.wings.catalogue <folders>`.

**What it shows**
- A png of 100 kB holds the recipe, the code of the core and the map. The identifier is a checksum of code, settings and the *contents* of the files.
- **Two different runs can't look the same any more.** Tested: other mixing, another mixing function, number of layers, time step, region, period, recipe, engine with the same name, and a
  file with the same name but 0.1% more rain. A function that uses something from around it is refused, with the name.
- The fast engine of the performance wing gets another identifier, and the same numbers within 3e-16 (tried by hand).
- I broke 13 lines of `library.py`, one at a time. The tests noticed all 13.
- **The core alone has two holes** (petition): a mixing function can still hide an array (same attributes, 7% misplaced), and its checksum of the code leaves out the recipes. Outputs of the core also don't say which
  files they read: that is true for all 16 in the catalogue, including the sceptic's Eiffel runs.
- Recording costs little: 0.11 instead of 0.09 s for the Rhine, reading included.

**Where the layout helped or hurt.** Functions from datasets to datasets made this possible without touching the core: a record is a call, so one wrapper does everything. The settings in the output helped less than I
expected, because the tag and the files aren't there.

**What doesn't work**
- Screenshots, jpg, and programs that rewrite a png lose the recipe. The record number in the corner stays; look for it in the catalogue. No pdf or svg.
- `Flow` used step by step (film, game) can't be recorded. Their pages can be stamped: `record.stamp("page.html")` (tried on a tiny page only).
- Any edit in `flow.py`, even a remark, changes all identifiers. `repeat` does say that only remarks changed.
- Repeating was only tried on this computer. The figure doesn't hold numpy or xarray, only their versions.
- `--trust` runs somebody else's code. Without it, a recipe can only call the public functions of the core.
- Maps have no coastlines, and data isn't downloaded: the recipe has the source and checksums.
- `library.py` has 1170 lines, and nobody owns it. That is two thirds of the package.

**What I'd keep if only a third could stay:** the recipe in the png, with `what` and `repeat`. The catalogue and `script` go first.
