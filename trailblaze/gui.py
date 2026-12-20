"""Prototype of a GUI in the browser: watch a simulation while it runs.

uv run python trailblaze/gui.py <config file> [port]

Then open http://localhost:8000. On a remote machine, use an SSH tunnel:
ssh -L 8000:localhost:8000 <host>. The page only asks the server to take a few steps
and to send the tracked moisture as an image; all calculations stay in Python.
"""

import io
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

import cmocean
import numpy as np
from PIL import Image

from wam2layers.config import Config
from wam2layers.tracking.simulation import Simulation

PAGE = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>WAM2layers</title>
<style>body{font-family:sans-serif;margin:2em}img{width:90vw;max-width:1000px;
image-rendering:pixelated;border:1px solid #ccc}button{font-size:1.2em}</style></head>
<body><h2>Tracked moisture in the atmosphere</h2>
<p><button id="play">Play</button> <button id="step">Step</button>
steps per frame <input id="n" type="number" value="6" min="1" style="width:4em">
<span id="time"></span></p><img id="map" alt="map">
<script>
let playing = false;
const $ = (id) => document.getElementById(id);
async function frame() {
  const r = await fetch("step?n=" + $("n").value);
  const info = JSON.parse(r.headers.get("X-Info"));
  $("map").src = URL.createObjectURL(await r.blob());
  $("time").textContent = info.time + (info.finished ? " (finished)" : "");
  if (info.finished) { playing = false; $("play").textContent = "Play"; }
  if (playing) requestAnimationFrame(frame);
}
$("play").onclick = () => {
  playing = !playing; $("play").textContent = playing ? "Pause" : "Play";
  if (playing) frame();
};
$("step").onclick = frame;
frame();
</script></body></html>"""


def to_png(field, region, vmax):
    """Colour the field, draw the tagging region in black, and return a PNG."""
    rgba = cmocean.cm.rain(np.clip(field / vmax, 0, 1), bytes=True)
    edge = (region > 0.5) & ~(np.roll(region, 1, 0) > 0.5) | (region > 0.5) & ~(
        np.roll(region, 1, 1) > 0.5
    )
    rgba[edge] = (0, 0, 0, 255)
    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format="png")
    return buffer.getvalue()


def serve(sim: Simulation, port=8000):
    region = sim.tagging_region
    region = (region.max("time") if "time" in region.dims else region).values
    vmax = [1e-9]  # grows with the largest value so far, so colours don't jump back

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not self.path.startswith("/step"):
                body, kind, info = PAGE.encode(), "text/html", {}
            else:
                n = int(self.path.partition("n=")[2] or 1) if "?" in self.path else 0
                for _ in range(n):
                    if not sim.finished:
                        sim.step()
                field = sim.state.s_track.sum(axis=0)
                vmax[0] = max(vmax[0], np.quantile(field, 0.999))
                body, kind = to_png(field, region, vmax[0]), "image/png"
                info = {
                    "time": sim.time.strftime("%Y-%m-%d %H:%M"),
                    "finished": sim.finished,
                }
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("X-Info", json.dumps(info))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    print(f"Open http://localhost:{port}")
    HTTPServer(("localhost", port), Handler).serve_forever()  # one request at a time


if __name__ == "__main__":
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8000
    serve(Simulation(Config.from_yaml(sys.argv[1])), port)
