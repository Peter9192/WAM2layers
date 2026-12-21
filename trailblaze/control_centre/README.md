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
