# Control centre

Watch a tracking experiment on a map while it runs, step back and forth, and restart it
with other settings. A prototype, outside the package: it needs nothing beyond the
dependencies of WAM2layers, and cartopy (extra `viz`) only for coastlines.

```sh
uv run python trailblaze/control_centre/server.py config.yaml
```

Then open <http://localhost:8000> (`--port` for another one). On a remote machine,
start it there and tunnel the port: `ssh -L 8000:localhost:8000 <host>`.

The forcing data has to be preprocessed already. The control centre writes no output.

## What it does

- Run: step, play, step back, play back and reset. Stepping back goes to a snapshot
  and steps forward from there (see `Control` in `control.py`). How far back that goes
  depends on memory: at most 500 MB of snapshots, which covers 20 days for Eiffel.
- Map: the forcing data in the background (moisture, fluxes, precipitation,
  evaporation, per layer or in total), with the tracked moisture in blue on top, and in
  pink where it was found: the evaporation that became the tagged precipitation when
  tracking backward. These two fade to transparent at zero, as in the movies of
  WAM2layers PR #201, so that you see them together with the background. The red line
  is the tagging region, cell by cell as the model sees it. Hover for the values.
- Colour scales grow with the largest value so far (the 99.9th percentile, so one
  extreme cell doesn't take over), and don't jump back; "rescale colours" starts them
  again.
- The tracked water in the whole domain: what was tagged should equal what is still in
  the atmosphere, plus the sources found, plus losses, minus gains.
- Settings: the advection scheme, the timestep and kvf can be changed for a restart.
  All other settings are shown, but would need other data or another grid.

## How it works

`server.py` uses the standard library's HTTP server. It serves the page and sends each
field as raw float32 values; `app.js` colours them and puts them on the map with
[MapLibre GL JS](https://maplibre.org), without tiles or API keys. The server
downloads MapLibre (1 MB) once into `~/.cache/wam2layers-control-centre`, checks its
hash and serves it from there; without internet, the browser gets it from unpkg.
Coastlines and borders come from the Natural Earth files that cartopy downloaded
before.

The images are placed in Web Mercator, so their rows are spread out in latitude to
match. A longitude axis that crosses the antimeridian is not handled yet.

Tests: `uv run pytest trailblaze/control_centre`.

## Speed

Measured in headless Chromium for Eiffel (155 000 pixels, three fields shown), per
frame: one step on the server 18 ms, fetching the fields 9 ms, scaling them (a sort)
12 ms, colouring the pixels 18 ms, encoding them as PNG 14 ms, and MapLibre decoding
and drawing them the rest. Play with one step at a time gives about 7 frames per
second. So with one step per frame the browser takes most of the time, and with 20
steps per frame the simulation does (20 x 18 ms).

What would help, in order of cost:
1. Colour on the GPU: give MapLibre the float32 values as a texture (a custom WebGL
   layer) and colour them in a shader, with the scale as a uniform. That removes the
   sort, the colouring, the PNG and the decoding.
2. Let the server take the next step while the browser draws (or push frames over a
   WebSocket), instead of one request after another.
3. JAX as a backend: 2.4 times faster steps for Eiffel on the CPU (round 2).
4. The whole step in the browser (WebGPU compute shaders): a second copy of the
   algorithm, so only if the others are not enough, e.g. for live global runs.

## Ideas for later

From Peter's first try (21 December 2026):
- Change the tracking domain on the map: draw a box, or pick SREX/IPCC regions; the
  same for the tagging region.
- A form for the whole config, generated from its JSON schema
  (`Config.model_json_schema()` already works), and then run it. And a list of
  prepared cases to start from (see the examples page in the docs), as in
  [class-web](https://github.com/classmodel/class-web).
- Play in the other direction as a live simulation. `State` and `step` already work in
  both directions (dt < 0 tracks backward). What can't be computed is undoing a step:
  that would undo the smearing of the upwind scheme, which amplifies rounding errors
  (`trailblaze/reverse_step.py`: after 20 steps there and back, errors of 4e5 on a blob
  of height 1), and what left at the boundaries or was clipped is gone. Stepping with
  the opposite wind is not an undo either: it smears the moisture out a second time,
  and it is another question (rain is a sink everywhere, not only in the tagged
  region). So play back stays a replay of the history, and a live run in the other
  direction is a second experiment, e.g. forward from the sources that backtracking
  found.
- Show how often timesteps were split, next to the timestep; and offer
  `fixed_timestep`.
- Speak the BMI protocol to the backend (see `trailblaze/REVIEW_NEXT.md`), so that
  [bmi-controller](https://github.com/BSchilperoort/bmi-controller) works too.
- A 3D view of the layers (three.js), wind arrows, domains across the antimeridian.
