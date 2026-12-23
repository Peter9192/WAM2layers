"""Serve the control centre: a page with a map, and a small API around Control.

uv run python trailblaze/control_centre/server.py <config file> [--port 8000]

The page does the drawing; the server only sends numbers. Each field goes to the
page as raw float32 values, so that the page can choose colours and scales, and show
the value under the mouse. All calculations stay in Python.

The standard library's HTTPServer answers one request at a time. That is a feature
here: the simulation is never stepped by two requests at once, so it needs no locks.
"""

import argparse
import hashlib
import json
import logging
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
from control import SAFE_SETTINGS, Control

from wam2layers.config import Config

logger = logging.getLogger(__name__)
HERE = Path(__file__).parent

# MapLibre GL JS draws the map. It is too large (1 MB) to keep in git, so the server
# downloads it once, checks it, and serves it from a cache. Then the browser needs no
# internet, which also works over an SSH tunnel to a machine without it.
MAPLIBRE = "https://unpkg.com/maplibre-gl@5.24.2/dist/"
VENDOR = {
    "maplibre-gl.js": "e9981d3455ab05bc493f11b7ec16148d4445335722dc1f48effb8abccf896db9",
    "maplibre-gl.css": "ab1e70d59ec40465bae7e7030da2f3ccf28133fd502e62bd598eefbadfd7a732",
}
CACHE = Path.home() / ".cache" / "wam2layers-control-centre" / "maplibre-gl-5.24.2"


def vendor(name: str) -> bytes | None:
    """Return a file of MapLibre, from the cache or downloaded; None if offline."""
    path = CACHE / name
    if not path.exists():
        try:
            with urllib.request.urlopen(MAPLIBRE + name, timeout=10) as response:
                content = response.read()
        except OSError as error:
            logger.warning(f"Could not download {name}: {error}")
            return None
        if hashlib.sha256(content).hexdigest() != VENDOR[name]:
            raise ValueError(f"{MAPLIBRE + name} is not the expected file")
        CACHE.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return path.read_bytes()


def cell_edges(centres: np.ndarray) -> np.ndarray:
    """Return the edges of grid cells around these regularly spaced centres."""
    half = (centres[1] - centres[0]) / 2
    return np.concatenate([centres - half, [centres[-1] + half]])


def outline(region: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> dict:
    """Return the outline of a region on the grid as GeoJSON: the sides of its cells.

    A side is part of the outline where the cell on one side is in the region and the
    other is not. So the outline follows the grid cells exactly, as the model sees it.
    """
    inside = np.pad(region > 0.5, 1)
    lat_edges, lon_edges = cell_edges(lat), cell_edges(lon)
    segments = []
    rows, cols = np.nonzero(np.diff(inside[1:-1], axis=1))  # between columns
    for i, j in zip(rows, cols):
        segments.append(
            [[lon_edges[j], lat_edges[i]], [lon_edges[j], lat_edges[i + 1]]]
        )
    rows, cols = np.nonzero(np.diff(inside[:, 1:-1], axis=0))  # between rows
    for i, j in zip(rows, cols):
        segments.append(
            [[lon_edges[j], lat_edges[i]], [lon_edges[j + 1], lat_edges[i]]]
        )
    geometry = {
        "type": "MultiLineString",
        "coordinates": np.round(segments, 4).tolist(),
    }
    return {"type": "Feature", "geometry": geometry, "properties": {}}


def coastlines(west, south, east, north) -> dict:
    """Return coastlines and borders in the domain as GeoJSON, from Natural Earth.

    Cartopy keeps the Natural Earth files that it downloaded before; this uses the
    finest of those that is not too detailed. Without cartopy or the files, the map
    has no coastlines, but everything else works.
    """
    features = []
    try:
        from cartopy.io import shapereader
        from shapely.geometry import box, mapping
    except ImportError:
        logger.warning("No coastlines on the map: install cartopy (extra viz).")
        return {"type": "FeatureCollection", "features": features}
    domain = box(west, south, east, north)
    sources = [("physical", "coastline"), ("cultural", "admin_0_boundary_lines_land")]
    for category, name in sources:
        for resolution in ("50m", "110m"):
            try:
                path = shapereader.natural_earth(resolution, category, name)
            except OSError:  # not downloaded before, and no internet
                continue
            for geometry in shapereader.Reader(path).geometries():
                if geometry.intersects(domain):
                    part = geometry.intersection(domain).simplify(0.02)
                    kind = "coastline" if category == "physical" else "border"
                    properties = {"kind": kind}
                    features.append(
                        {
                            "type": "Feature",
                            "geometry": mapping(part),
                            "properties": properties,
                        }
                    )
            break
    if not features:
        logger.warning("No coastlines on the map: no Natural Earth data found.")
    return {"type": "FeatureCollection", "features": features}


class App:
    """What the page can ask for. Each method answers one path of the API."""

    def __init__(self, control: Control):
        self.control = control
        coords = control.sim.data.coords
        self.lat, self.lon = coords["latitude"].values, coords["longitude"].values
        region = control.sim.tagging_region
        region = region.max("time") if "time" in region.dims else region
        self.region = outline(region.values, self.lat, self.lon)
        lat_edges, lon_edges = cell_edges(self.lat), cell_edges(self.lon)
        self.domain = [lon_edges[0], lat_edges[-1], lon_edges[-1], lat_edges[0]]
        self.coastlines = coastlines(*self.domain)

    def info(self, query, body):
        """What doesn't change while the page is open, except after a restart."""
        config = self.control.config
        return {
            "latitude": self.lat.tolist(),
            "longitude": self.lon.tolist(),
            "domain": [float(x) for x in self.domain],
            "region": self.region,
            "direction": config.tracking_direction,
            "fields": self.control.fields(),
            "config": config.model_dump(mode="json"),
            "settings": SAFE_SETTINGS,
        }

    def status(self, query, body):
        return self.control.status()

    def step(self, query, body):
        self.control.step(int(query.get("n", 1)))
        return self.control.status()

    def back(self, query, body):
        self.control.back(int(query.get("n", 1)))
        return self.control.status()

    def reset(self, query, body):
        self.control.reset()
        return self.control.status()

    def restart(self, query, body):
        """Start again with the settings in the body; pydantic checks their values."""
        self.control.restart(**json.loads(body or b"{}"))
        return self.control.status()

    def field(self, query) -> bytes:
        values = self.control.field(query["name"], query.get("layer", "sum"))
        return values.astype("<f4").tobytes()


def serve(app: App, port: int):
    pages = {"/": ("index.html", "text/html"), "/app.js": ("app.js", "text/javascript")}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.answer()

        def do_POST(self):
            length = int(self.headers.get("Content-Length", 0))
            self.answer(self.rfile.read(length))

        def answer(self, body=None):
            url = urlparse(self.path)
            query = {k: v[-1] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in pages:
                    name, kind = pages[url.path]
                    self.send(200, kind, (HERE / name).read_bytes())
                elif url.path.startswith("/vendor/") and url.path[8:] in VENDOR:
                    name = url.path[8:]
                    if (content := vendor(name)) is None:  # let the browser try
                        self.send_response(302)
                        self.send_header("Location", MAPLIBRE + name)
                        self.end_headers()
                    else:
                        kind = (
                            "text/css" if name.endswith(".css") else "text/javascript"
                        )
                        self.send(200, kind, content)
                elif url.path == "/api/field":
                    self.send(200, "application/octet-stream", app.field(query))
                elif url.path == "/api/coastlines":
                    self.send(
                        200, "application/json", json.dumps(app.coastlines).encode()
                    )
                elif url.path.startswith("/api/") and url.path[5:] in API:
                    result = getattr(app, url.path[5:])(query, body)
                    self.send(200, "application/json", json.dumps(result).encode())
                else:
                    self.send(404, "text/plain", b"not found")
            except ConnectionError:  # the browser no longer wants it, e.g. a reload
                pass
            except Exception as error:  # show it on the page, and keep serving
                logger.exception(f"{self.path} failed")
                self.send(
                    400, "application/json", json.dumps({"error": str(error)}).encode()
                )

        def send(self, code, kind, content):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(content)

        def log_message(self, *args):
            pass

    print(f"Open http://localhost:{port}", flush=True)
    HTTPServer(("localhost", port), Handler).serve_forever()


API = {"info", "status", "step", "back", "reset", "restart"}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", help="the configuration file of the experiment")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("wam2layers").setLevel(logging.INFO)
    serve(App(Control(Config.from_yaml(args.config))), args.port)


if __name__ == "__main__":
    main()
