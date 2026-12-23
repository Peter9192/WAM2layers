# Wing of the gamer: rain golf

## Try it

Open **[`docs/_static/rain-golf.html`](docs/_static/rain-golf.html)** by double-clicking. One file of PAGE_SIZE MB, no internet, also on a phone. A round takes
about five minutes. To make pages yourself:

```sh
python scripts/council/gamer.py                                        # 1 s; writes rain-golf.html with one small day
python -m wam2layers.wings.play <folder with layers of July 2021>      # the round of five holes
```

## What it shows

You pour water in the air above a real map (2 to 7 July 2021). The wind takes it, and you try to let it rain inside the yellow line. Five holes, three
shots each. Then the caddy shows where you should have stood: that is backward tracking, for all places at once.

- **The wind doesn't always come from the west.** For the hole at sea the best place is 1000 km to the *east*, and for the Tatras to the northeast.
- **Even the best shot is poor:** 7 to 22% of the water. The rest rains elsewhere or stays in the air.
- **The score is honest.** Before `share` writes a page, it compares the score for *every* place and every hole with the core. They differ by at most
  0.07 percentage points, by rounding, and the page says so. Above 0.1 it refuses to write. A test runs the JavaScript of the page in node, next to `Flow.track`.
- The page contains the moves, as whole numbers from 0 to 255. It only multiplies and adds, in both directions, and has no physics. A shot is calculated before you see it move.
- In Python: `World` pours, steps, saves and forks. `imagine` changes rain or evaporation, and keeps the books closed. My script runs unchanged (0.8 s).

I played it in a headless browser, 1280 and 390 pixels wide: all holes, tapping, dragging, keyboard, turning the phone. It also starts in Firefox and WebKit.
I broke the code in 13 ways. Three weren't noticed at first; I added tests, and now all are.

## Where the layout helped or hurt

- **Helped:** `Moves` is exactly what a page needs. `forward` and `backward` are enough for `World`. No change in the core, no petition.
- **Helped:** vanished water leaves its tag behind ("net"). So forward, everything you pour adds up to 100% without an "unexplained" part.
- **Hurt:** that also hides something from the player. Where the data lose water, your colour stays. Only the small print says so.
- **Hurt:** `Moves` can't tell where each process leads, so `ways` has to know that the axes are up, south and east. The table of the performance wing does the same.

## What doesn't work

- **Size.** Five days at 1 degree is nearly all that fits. No globe, no 0.25 degrees. Other weather needs Python: `imagine` isn't in the page.
- With 1 degree, water spreads fast. That makes the game easier and the scores lower. "Best possible" is the best in this model, not in the real air.
- I chose the holes by hand, with a search for strong and surprising winds. They aren't typical weather.
- No real person played it, and no real phone. A screen reader hears the scores, but can't see the map.
- `golf_coast.json` (43 kB) looks like the coast file of the performance wing. One of them can go.

## What I'd keep if only a third could stay

`World` and `imagine` (about 200 lines): stepping, rewinding and "what if" are useful without a game. The page can live as one file on a website, without this code.
