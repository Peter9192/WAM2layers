# The wing of the performance geek: every cell its own tag

**Try it** (`uv venv --python 3.12 && uv pip install -e '.[dev,fast]'`)

```sh
python -m wam2layers.wings.every_pixel make /tmp/table --layers '<folder with layers>/*.nc' --coarsen 4   # 12 seconds, 0.4 GB
```

Open `/tmp/table/every_pixel.html`, and click a place or drag a box. You see where all its rain came from, and where all its evaporation went.
For Eiffel (14 days), the table of 0.5 degrees is ready on Peter's computer:

```sh
cd ~/wam2layers/council/wing-performance
.venv/bin/python -m wam2layers.wings.every_pixel serve ../eiffel-table-half   # then open http://localhost:8000
```

**The table of 0.25 degrees isn't finished:** 8192 of 38 841 cells. A piece takes 110 s, but three agents shared the computer. `bash ~/wam2layers/council/eiffel_table.sh`
continues where it stopped, and needs about half an hour on a free computer (15 pieces, an estimate). After that, use `../eiffel-table`.

**What it shows**
- *One table answers both questions.* Every cell got a tag on its evaporation, all were followed forward, and a column of the table is then backward tracking.
  Three more tags (the edge, the air at the start, water that appears) complete the budget of the rain of any region.
- *Eiffel, all cells at once*: 2400 cells of 1 degree take 12 s, 9600 cells of 0.5 degrees 61 s plus the preparation. A question then takes about 30 ms.
- Of the evaporation, 14% rains out on the map, on average 1080 km away (0.5 degrees; 1070 km at 1 degree). The Eifel box: 35% of its rain evaporated on the map, 39% came over the edge, 14% is unexplained.
  That 14% hides a lot: water equal to 100% of the rain appeared without a reason, and 86% vanished. This is in the forcing and the core, not in the table.
- `fast.py` is an engine for `Flow.track`. My script passes: 16 regions cost as much as one, 1681 regions 95 to 190 times one (the limit is 400). Both routes agree within 6e-16.
- **Is fast still equal?** Within 1e-13 of `moves.py` in all outputs, for 1, 2 and 5 layers, open and round grids, dry columns. I broke 26 lines, one at a time: all noticed.
  Tables of four small made-up worlds equal the core within 1e-5 (single precision). For Eiffel at 0.5 degrees
  I compared two regions, one in each direction: within 6e-7 of the largest cell (`scripts/check_every_pixel.py`). In the small tests I broke 10 lines by hand. Three weren't noticed at first; I changed the tests, and now they are.

**Where the layout helped or hurt**
- `Moves` helped most: seven numbers per cell are enough for all processes, so `fast.py` contains no physics, and the table needed nothing from the core but `Flow.moves`.
- An engine gets one step at a time. For thousands of tags the memory is the limit, and then six steps in one pass are faster. So the table has its own loop, and a second place that must stay equal.
- `in_air` of a run without tag names can't start the next run: the core adds names, and then says that they differ. I gave the tags in my script a name (`pixel`). A small repair in `flow.py` would be better.

**What doesn't work**
- The table is for one period and one set of assumptions. Other mixing is another table. It has no dates: "all rain in two weeks", not "the rain of 14 July".
- The full table of 0.25 degrees takes 9 GB for the weights and 12 GB for the answer. The page alone has a table of about 1 degree inside, within 2.4% per number, and leaves out what is less than 1e-5 of the largest.
- `follow` is for the processor. I didn't try the graphics card, nor a globe. For a globe, memory and disk grow with the square of the number of cells.
- It shows what the model says, not that it is right.

**If only a third could stay:** `fast.py` with its test (132 + 172 lines). It is small, changes no result, and the exam of the core can't replace that test. The table can live in its own repository.
