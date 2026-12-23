# Control room

## Demo

```sh
uv run wam2layers control-room
```

Run this in a clone of the branch `explore/control-room`. It opens `http://127.0.0.1:8765` in a
browser that supports WebGL2 with float images (most current ones). For the full Eiffel case, or
another experiment with preprocessed data, give the folder:

```sh
uv run wam2layers control-room path/to/example-input-eiffel
```

Click on the map to choose another region, or drag one with the shift key. Drag the globe,
scroll to zoom, right-drag to tilt. Space plays, R rewinds, and you can drag along the timeline.

![Eiffel, halfway](report/eiffel-running.jpg)

| Close to the surface | The result, with the numbers of one cell |
|---|---|
| ![Close](report/eiffel-close.jpg) | ![Result](report/eiffel-result.jpg) |

Forward tracking works in the same way ([West Africa](report/west-africa.jpg)).

## The idea

The front end doesn't show stored output: it runs the model, on the graphics card. That is fast
enough to do a complete experiment after each click, also for Eiffel. So the page can answer "and
where did the rain *here* come from?" while you're still looking at the spot.

What is real, and what isn't:
- **Real:** the tracked water in both layers, evaporation or rain that was found, the water
  balance, the wind and rain of the input, and all numbers.
- **Decoration:** wind trails and falling drops. They follow the wind and rain of the input, but
  carry no water. The height of the layers is exaggerated. The page says this for the trails and
  drops.
- **Simplified:** the Eiffel case in the repository (3.9 MB): 0.5° instead of 0.25°, input every 3
  hours, 7 days instead of 14, and rounded. It gives other numbers than the full case (37% of the
  rain found as evaporation instead of 42%). The page says that it is simplified.

## Structure

```mermaid
flowchart LR
  nc[(preprocessed<br>netCDF)] --> case
  subgraph Python
    case[case.py<br>a config as JSON<br>and raw slices] --> server[server.py<br>local web server]
  end
  server -- "one slice per input time" --> input
  subgraph Browser
    subgraph "model.js, without a screen"
      input[Input<br>on the graphics card] --> run[Run<br>steps, kept states,<br>water balance]
    end
    run -- "state = images" --> scene[scene.js<br>globe, layers, wind]
    run --> chart[chart.js<br>timeline]
    app[app.js<br>clock and controls] --> run & scene & chart
  end
  run -- "state" --> case --> out[(normal<br>output file)]
```

- **The step** (`model-shaders.js`) takes two passes: limit the horizontal fluxes, then everything
  else. Forward and backward are the same code, with one switch.
- **A state is never changed**; a step makes a new one. The run keeps about 96 of them. Going back
  means taking a kept state and repeating the steps after it, which gives the same bits.
- **Two clocks:** the run is calculated as fast as possible, while you look at any earlier moment.

The Python model wasn't changed, so it could serve as the independent reference.

## Results against the reference

Largest difference as a fraction of the largest value of each variable, over all output files
(`tests/control_room/compare_reference.py`; the same area in single precision as `main`):

| Case | NVIDIA | Software renderer |
|---|---|---|
| Rhine, backward, 4 files | 1.6e-7 | 1.0e-7 |
| West Africa, forward, 4 files | 2.9e-7 | 1.8e-7 |
| Eiffel, backward, 14 files | 4.0e-7 | 2.1e-7 |

Differences above 1e-5, and why:
- The page counts evaporation over the whole run, and `main` starts again after each output file.
  Subtracting two totals to get one day gave 1.35e-5 for Eiffel: rounding in 32 bits. Starting
  again each day, as in the table, removes it.
- `losses` of the stored Rhine reference differs by 8.5e-3. The input stored in the tests is not
  exactly the input that this reference was made with. With `main` run on the same input, the
  difference is 1.6e-7.
- With the vertical flux corrected (a switch, off by default), Eiffel gets 2.0% more evaporation.

Known bugs: zero wind and the periodic edge are right in the new step. The restart, figure and
integer pressure bugs are in code that this doesn't use, and are still there. `main` gives NaN for
the simplified Eiffel case, because rounding made places without wind.

The tests also use made-up weather that is wild enough to reach the limits, compared with `main`
(with its bugs repaired in the test where needed). Ten deliberate mistakes, such as no limit on the
vertical flux and not moving excess water to the other layer, must each be noticed. All tests pass
with the software renderer. On the NVIDIA card one test failed at first: `gains` differed by
1.2e-5 with the corrected flux, so that test now allows 3e-5.

The page tests play, pause, rewind, click, drag, switch layer and case, and save, and check the
state after each. Two mistakes that I made in the page on purpose were noticed (old result kept;
input of the previous case arriving late), the second only after I had made its test stricter.

## Speed and memory

Eiffel, 2520 steps. The computer was also used by others, so these are indications.

| | `main` | NVIDIA RTX 500 Ada | SwiftShader (processor) |
|---|---|---|---|
| Preprocessing | 48 s, 350 MB | not changed | not changed |
| Reading the input | ~16 s (estimate) | ~4 s, once | ~4 s, once |
| Stepping | ~55 s (estimate) | 0.25 s (10,000 steps/s) | 4.8 s (525 steps/s) |
| First result in the page | 71 s (whole run) | 4.4 s | 31 s |
| Another region, from click to result | 71 s | 0.6 to 1.1 s | 7.5 to 8.2 s |
| Jump to another moment | – | 2 ms | 29 ms |
| Frames per second while playing | – | 60 (the limit of the browser) | 8 |
| Time to draw one image | – | 4.3 ms | 76 ms |
| Memory | 233 MB | 1.5 GB browser | 1.9 GB browser |

- The split for `main` comes from timing one day of Eiffel (23% reading), applied to its 71 s.
- Images are 1440 × 860 on the NVIDIA card, and 936 × 559 with fewer particles in software. Headless
  Chromium really used the NVIDIA card, through Mesa's D3D12 driver; the page shows which one it is.
- The input takes 419 MB on the card, and kept states about 120 MB (both calculated). Browser memory
  counts shared memory more than once.
- The Rhine case plays at 60 frames/s on the card and 11 in software.

## Size and dependencies

| | Lines |
|---|---|
| `main`, all Python | 5115 |
| New Python (data and server) | 343 |
| New model in JavaScript and shaders (`model*.js`, `gl.js`) | 640 |
| New interface (globe, chart, controls, page) | 1843 |
| New tests and tools | about 1030 |

No new dependencies to run it, and none removed. No JavaScript library and no build step. The tests
need `playwright` and a Chromium, and are skipped without them. The map is Natural Earth (public
domain, 0.7 MB in the repository).

## What got easier

- Trying things: another region, more mixing or the corrected flux takes a second, not a minute.
- Seeing the water balance. It is on the screen all the time, and closes.
- Finding mistakes in the input or the settings, because you see the whole run at once.
- Teaching and presenting.

## What got harder

- There are now two versions of the numerics, in two languages. Each change to the Python step
  needs its mirror in the shader. The tests notice when they differ, but somebody has to fix it.
- Shaders are hard to debug: no prints, no debugger, and drivers differ.
- Browser tests are slower and heavier: the two test files take about 2 minutes.

## What doesn't work, or wasn't tested

- **Size:** all input must fit on the card. The page refuses more than 1.5 GB. Global data at 0.25°
  is about 33 MB per time, so only two days would fit.
- Regions that change in time are refused. Input through OPeNDAP wasn't tried.
- `periodic_boundary` was only tested in the model, with made-up data, not in the interface.
- No person has used it. I judged motion from series of frames, and didn't test touch or a real
  screen. Firefox gave the right numbers for the Rhine case (with WebGL forced on, as it was off in
  its headless mode); its page only opened. Safari, AMD, Intel and Apple cards weren't tried.
- The two layers have the same colour and differ only in height, so with "Both" they are hard to tell
  apart. Lifted layers also seem to be shifted when you look from the side.
- "Sea" and "land" come from a coastline of 1:50 million, so they're approximate near coasts.
- "Came in over the edge" includes water lost by the numerics inside the domain. For Eiffel that is 0.

## Dead ends

- Timing the steps after each small batch: the page then waited for its own previous image, and
  did 1 step per frame instead of 100. Waiting first, and then timing, solved it.
- Lifting the upper layer a lot looked spectacular, but put the water visibly in the wrong country.
  It is lower now, and there is a shadow on the ground.
- A test for quickly changing the case that passed with and without the bug, because everything was
  too fast. It needed input that was delayed on purpose.

## Answer to my question

**What must a model offer for a live front end?**

1. **A step without side effects:** old state, input and settings in, new state out. No files, no
   config object, no clock inside. This matters most; all the rest follows from it.
2. **A small, complete state.** Here it is 7 numbers per cell. Then you can keep, copy and
   compare states.
3. **Repeatability, not reversibility.** Mixing can't be undone, so tracking the other way
   doesn't give the old state back. Keeping some states and repeating exact steps does.
4. **Totals that belong to a moment**, counted from the start of the run rather than since the
   last output file. Otherwise you can't jump in time.
5. **Speed:** a run in about a second. Below that it feels live; at 7 seconds (software) you wait.
6. **Input per time, ready to use:** all variables of one moment together, in 32 bits, with the
   units that the step needs. The normal netCDF files were fine as source: 5 ms per time.
7. **A water balance** as part of the result, not as an afterthought.

**What was missing in `main`?** The step changes its `output` in place, and the fluxes are
prepared in the time loop, separately for forward and backward. Totals are reset when a file is
written. The restart, which is what rewinding needs, is broken. Loading a config creates folders.
The data format, the grid functions and `write_output` could be used as they are.

**Is it worth it for maintainers with an hour per month?** Not all of it. The shader needs somebody
who knows graphics when a driver changes, and it doubles the numerics. I would keep it outside the
core, as a separate demo that may break without blocking a release. Its requirements are worth it
for the core, because they also help restarts, tests and notebooks.

## What I'd take to WAM2layers

1. **A step without side effects**, shared by forward and backward. About a day, plus review. The
   existing regression tests cover it.
2. **The made-up wild case, and breaking the model on purpose.** Half a day. The real cases hardly
   reach the limits, so mistakes there go unnoticed now.
3. **Fix zero wind and the periodic edge.** An hour or two each; the tests here can be reused.
4. **The water balance per output time**, in the log or the output. Half a day.
5. **The control room as a separate repository**, fed by normal preprocessed files. A day to split
   off, then occasional repairs. Only if somebody wants to own it.
6. **The shader as the main model:** no. It is about 200 times faster in stepping, but limited by
   the memory of the card, and hard to change for researchers who know Python and numpy.
   (Added in the discussion: that compares with xarray in `main`; against the same step in plain
   JavaScript on one processor thread, the shader is 28 times faster.)

These costs are estimates of the work for a person, not measured.
