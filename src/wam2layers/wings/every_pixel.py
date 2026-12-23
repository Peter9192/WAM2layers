"""Every cell its own tag: one table that answers every question about a region.

    python -m wam2layers.wings.every_pixel make <table folder> --layers '<layers folder>/*.nc'
    python -m wam2layers.wings.every_pixel page <table folder>
    python -m wam2layers.wings.every_pixel serve <table folder>

table[j, i] is the water in kg that evaporates in cell j and rains out in cell i, over the
whole period. A row says where the evaporation of a cell went, a column where the rain of a
cell came from. Forward and backward tracking are each other's transpose, so tagging every
cell once, forward, gives both.

Rain also comes from water that isn't in the table: what came in over the edge, what was
in the air at the start, and what appeared in the data without a reason. Those are three
more tags (`others`). What vanished from the data is what the rain then has too much.

The physics is that of the core: `Flow.moves` gives the moves, `fast.weights` turns them
into seven numbers per cell. Only the order of the work is different here. The table is too
large for the memory, so it is made in blocks of tags, and one call may make only some of
them: the next call goes on from there.
"""

import argparse
import base64
import json
import time
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numba
import numpy as np

import wam2layers as wam

from . import fast

GROUP = 64  # tags next to each other in memory
PASS = 6  # steps in one pass through the memory
TINY = np.float32(1e-3)  # kg; less becomes 0: calculating with tiny numbers is slow
OTHERS = ("edge", "air", "appeared")  # rain that didn't evaporate here, in this period


# ------------------------------------------------- the weather, once for all tags


def prepare(forcing, folder, seconds=np.inf, **settings):
    """Write the weights of all steps to files, one per interval of the data.

    Also follow the three other sources of rain through all steps. Stops after about
    this many seconds; the next call goes on. Returns whether it is done.
    """
    folder, start = Path(folder), time.time()
    (folder / "weights").mkdir(parents=True, exist_ok=True)
    flow = wam.Flow(forcing, **settings)
    n, water = len(flow.seconds), flow._at(0)[0]
    grid, state = water.shape[1:], folder / "weather.npz"
    books = ("tagged", "found", "edge")
    names = (*books, "rain", "evaporation")
    if state.exists():
        kept = dict(np.load(state))
    else:
        kept = {b: np.zeros((*grid, 3 if b in books else 1)) for b in names}
        kept["kg"] = np.zeros((*water.shape, 3))  # tagged water now, per other source
        kept["kg"][..., 1] = water
        kept |= {"next": 0, "steps": 0, "held_back": 0.0, "area": flow.area * np.ones(grid)}
        kept |= {k: forcing[k].values for k in ("latitude", "longitude")}
        kept["seconds"] = flow.seconds
        kept["period"] = forcing.time.values[[0, -1]].astype("str")
    nothing, books = np.zeros((*grid, 3)), {b: kept[b] for b in books}
    for i in range(int(kept["next"]), n):
        weights = []
        for m in flow.moves(i):
            w, (rain, _), enters, _ = fast.arrays(m, back=False)
            weights.append(np.concatenate([w, [rain, enters]]).astype("f4"))
            # The other sources: as with evaporation, they enter at the end of the step
            kept["kg"] = fast.forward(m, kept["kg"], nothing, books)
            kept["kg"][..., 0] += m.edge_in
            kept["kg"][..., 2] += m.appeared
            kept["rain"][..., 0] += m.rain.sum(0)
            kept["evaporation"][..., 0] += m.evaporation.sum(0)
        np.stack(weights).tofile(folder / f"weights/{i:05}.f4")
        kept["next"], kept["steps"] = i + 1, kept["steps"] + len(weights)
        kept["held_back"] = max(kept["held_back"], flow.held_back[i])
        if time.time() - start > seconds:
            break
    np.savez(folder / "part.npz", **kept)
    (folder / "part.npz").rename(state)  # so that an interrupted run leaves a whole file
    return int(kept["next"]) == n


# -------------------------------------------------------------- all tags, in blocks


@numba.njit(parallel=True, fastmath={"contract"}, cache=True)
def follow(old, new, found, w, first):
    """Some steps for all tags. The result ends up in old if the number of steps is even.

    old and new are [group, latitude, layer, longitude, tag] in kg; w is [step, number,
    layer, latitude, longitude]. A processor calculates faster than it reads memory. So one
    thread takes a group of tags through all steps in one pass: row y of a step is done
    right after row y + 1 of the step before, while those rows are still close by.

    Tag t of group g is the evaporation of cell first + g * GROUP + t.
    """
    groups, M, L, N, T = old.shape
    for gg in numba.prange(groups):
        g = np.int64(gg)  # numba counts groups unsigned
        own = first + g * T
        for front in range(M - 1 + len(w)):
            for s in range(len(w)):
                y = front - s
                if y < 0 or y >= M:
                    continue
                before, after = (old[g], new[g]) if s % 2 == 0 else (new[g], old[g])
                for z in range(L):
                    for x in range(N):
                        a, b, c, d, e, f, h, rain, enters = w[s, :, z, y, x]
                        # Through an outer side nothing comes: there, the weight is 0
                        here = before[y, z, x]
                        below, above = before[y, z - 1, x], before[y, (z + 1) % L, x]
                        north, south = before[y - 1, z, x], before[(y + 1) % M, z, x]
                        west, east = before[y, z, x - 1], before[y, z, (x + 1) % N]
                        out = after[y, z, x]
                        for t in range(T):
                            kg = (
                                a * here[t] + b * below[t] + c * above[t]
                                + d * north[t] + e * south[t] + f * west[t] + h * east[t]
                            )  # fmt: skip
                            out[t] = kg if kg > TINY else np.float32(0)
                        if rain > 0:
                            ground = found[g, y, x]
                            for t in range(T):
                                ground[t] += rain * here[t]
                        t = y * N + x - own
                        if 0 <= t < T:
                            out[t] += enters


def make(folder, block=2048, most=None):
    """Add rows to the table, `block` cells at a time. Returns whether it is done."""
    folder = Path(folder)
    about = np.load(folder / "weather.npz")
    L, M, N, _ = about["kg"].shape
    cells, output = M * N, folder / "forward.f4"
    done = output.stat().st_size // (4 * cells) if output.exists() else 0
    files = sorted((folder / "weights").glob("*.f4"))
    assert len(files) == about["next"], "the weights are not complete"
    stop = cells if most is None else min(cells, done + most * block)
    for first in range(done, stop, block):
        start, many = time.time(), min(block, cells - first)
        groups = -(-many // GROUP)
        old, new = (np.zeros((groups, M, L, N, GROUP), "f4") for _ in range(2))
        found = np.zeros((groups, M, N, GROUP), "f4")
        for file in files:
            w = np.fromfile(file, "f4").reshape(-1, 9, L, M, N)
            for k in range(0, len(w), PASS):
                follow(old, new, found, w[k : k + PASS], first)
                if len(w[k : k + PASS]) % 2:
                    old, new = new, old
        in_air = old.sum((1, 2, 3), dtype="f8").ravel()[:many]
        rows = found.transpose(0, 3, 1, 2).reshape(-1, cells)[:many]
        with open(folder / "in_air.f8", "r+b" if done else "wb") as f:
            f.seek(8 * first)
            f.write(in_air.tobytes())
        with open(output, "ab") as f:  # last, because its size says what is done
            f.write(rows.tobytes())
        done = first + many
        print(f"{done} of {cells} cells, {time.time() - start:.0f} s", flush=True)
    return done == cells


def turn(folder, size=2048):
    """The same table with rows for the rain: reading a column of the first one is slow."""
    table = Table(folder)
    with open(Path(folder) / "part.f4", "wb") as f:
        for a in range(0, table.cells, size):
            parts = [
                table.open("forward")[b : b + size, a : a + size].T
                for b in range(0, table.cells, size)
            ]
            f.write(np.ascontiguousarray(np.concatenate(parts, 1)).tobytes())
    (Path(folder) / "part.f4").rename(Path(folder) / "backward.f4")


# ------------------------------------------------------------------------ questions


class Table:
    """Questions to a table on disk, about any region [latitude, longitude], 0 to 1."""

    def __init__(self, folder):
        self.folder = Path(folder)
        about = np.load(self.folder / "weather.npz")
        self.latitude, self.longitude, self.area = (
            about[n] for n in ("latitude", "longitude", "area")
        )
        self.period, self.steps = [str(t) for t in about["period"]], int(about["steps"])
        self.rain, self.evaporation = about["rain"][..., 0], about["evaporation"][..., 0]
        self.others = {name: about["found"][..., k] for k, name in enumerate(OTHERS)}
        self.shape, self.cells = self.area.shape, self.area.size

    def open(self, name):
        """Opened again for each question, so that what was read leaves the memory."""
        return np.memmap(self.folder / f"{name}.f4", "f4", "r", shape=2 * (self.cells,))

    def add(self, name, region):
        table, total = self.open(name), np.zeros(self.cells)
        part = np.asarray(region, float).ravel()
        for row in np.flatnonzero(part):
            total += part[row] * table[row]
        return total.reshape(self.shape)

    def origin(self, region):
        """Where the rain of a region came from: a map in kg, and all addresses in kg."""
        found = self.add("backward", region)
        kg = {"rain": (region * self.rain).sum(), "found": found.sum()}
        kg |= {name: (region * other).sum() for name, other in self.others.items()}
        return found, kg | {"vanished": sum(kg.values()) - 2 * kg["rain"]}

    def fate(self, region):
        """Where the evaporation of a region rained out, and where the rest went."""
        found = self.add("forward", region)
        in_air = np.fromfile(self.folder / "in_air.f8").reshape(self.shape)
        kg = {"evaporation": (region * self.evaporation).sum(), "found": found.sum()}
        kg["in_air"] = (region * in_air).sum()
        return found, kg | {"edge": kg["evaporation"] - kg["found"] - kg["in_air"]}


# --------------------------------------------------------------- something to look at

DECADES = 5  # the page leaves out what is less than 1e-5 of the largest
MOST_BLOCKS = 3000  # in the page; that makes it about 3 MB


def blocks(field, size):
    """Sums of size x size cells, over the last two dimensions; the last ones are smaller."""
    for axis in (-2, -1):
        field = np.add.reduceat(field, range(0, field.shape[axis], size), axis)
    return field


def coarse(table, size):
    """The whole table for blocks of cells: [block, block] in kg."""
    M, N = table.shape
    into = (np.arange(M)[:, None] // size) * -(-N // size) + np.arange(N) // size
    result = np.zeros(2 * (into.max() + 1,))
    for first in range(0, table.cells, N):  # a row of cells at a time
        some = table.open("forward")[first : first + N].reshape(N, M, N)
        some = blocks(some.astype("f8"), size).reshape(N, -1)
        np.add.at(result, into.ravel()[first : first + N], some)
    return result


def text(array, kind="f4"):
    return base64.b64encode(np.ascontiguousarray(array, kind).tobytes()).decode()


def middles(x, size):
    """The middle of each block, as if the last one had its full size."""
    step = float(x[1] - x[0])
    return [float(v) + step * (size - 1) / 2 for v in x[::size]]


def write_page(table):
    """One page with the table for larger cells inside; it needs nothing else."""
    size = 1
    while blocks(table.area, size).size > MOST_BLOCKS:
        size += 1
    whole = coarse(table, size)
    largest = np.maximum(whole.max(1), 1e-30)
    part = np.log10(np.maximum(whole / largest[:, None], 1e-30))
    code = np.where(part > -DECADES, np.rint(255 + 254 * part / DECADES), 0)
    # Neighbours look alike, so the difference with the row before it takes half the space
    code = np.diff(code.astype("u1"), axis=0, prepend=np.uint8(0))
    in_air = np.fromfile(table.folder / "in_air.f8").reshape(table.shape)
    fields = {"area": table.area, "rain": table.rain, "evaporation": table.evaporation}
    fields |= table.others | {"in_air": in_air}
    days = [t[:10] for t in table.period]
    about = (
        f"The water of {days[0]} to {days[1]} in {table.cells:,} cells. Each cell got its own "
        f"tag on everything that evaporated there, all were followed through {table.steps:,} "
        "steps, and we wrote down where they rained out. That one table answers both "
        "questions below, for any region: a row says where water went, a column where it came from."
    )
    data = {
        "about": about, "size": size, "decades": DECADES, "largest": text(largest),
        "table": base64.b64encode(zlib.compress(code.tobytes(), 9)).decode(),
        "grid": {n: middles(getattr(table, n), size) for n in ("latitude", "longitude")},
    } | {name: text(blocks(field, size)) for name, field in fields.items()}  # fmt: skip
    here = Path(__file__)
    page = here.with_suffix(".html").read_text()
    coast = json.loads(here.with_name("every_pixel_coast.json").read_text())["lines"]
    page = page.replace("/*DATA*/null", json.dumps(data))
    page = page.replace("/*COAST*/null", json.dumps(coast, separators=(",", ":")))
    output = table.folder / "every_pixel.html"
    output.write_text(page)
    return output


def answer(table, west, south, east, north):
    """Both questions for a box, for the page."""
    start = time.time()
    lat, lon = table.latitude, table.longitude
    rows, columns = (lat >= south) & (lat <= north), (lon >= west) & (lon <= east)
    if not rows.any():
        rows = np.arange(len(lat)) == abs(lat - (south + north) / 2).argmin()
    if not columns.any():
        columns = np.arange(len(lon)) == abs(lon - (west + east) / 2).argmin()
    region = np.outer(rows, columns).astype(float)
    (origin, came), (fate, went) = table.origin(region), table.fate(region)
    came, went = ({k: float(v) for k, v in kg.items()} for kg in (came, went))
    cells, seconds = int(region.sum()), time.time() - start
    return dict(
        origin=text(origin), fate=text(fate), came=came, went=went, cells=cells, seconds=seconds
    )


def serve(table, port):
    """Answer the page from the full table, only to this computer."""
    page = (table.folder / "every_pixel.html").read_bytes()
    grid = {n: getattr(table, n).tolist() for n in ("latitude", "longitude")}
    grid["area"] = text(table.area)

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            url = urlparse(self.path)
            kind, code = "application/json", 200
            if url.path == "/":
                kind, body = "text/html; charset=utf-8", page
            elif url.path == "/about":
                body = json.dumps(grid).encode()
            elif url.path == "/region":
                box = {k: float(v[0]) for k, v in parse_qs(url.query).items()}
                body = json.dumps(answer(table, **box)).encode()
            else:
                code, body = 404, b"{}"
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    print(f"Open http://localhost:{port} (stop with Ctrl-C)", flush=True)
    HTTPServer(("127.0.0.1", port), Handler).serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["make", "page", "serve"])
    parser.add_argument("table", help="folder of the table; at 121 x 321 cells 22 GB")
    parser.add_argument("--layers", help="files with the forcing, such as 'folder/*.nc'")
    parser.add_argument("--longest-step", type=float, default=600)
    parser.add_argument("--coarsen", type=int, default=1, help="4: blocks of 4 x 4 cells as one")
    parser.add_argument("--piece", action="store_true", help="work for about 2 minutes")
    parser.add_argument("--block", type=int, default=2048, help="0.8 MB per tag for Eiffel")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if args.what == "make":
        numba.set_num_threads(min(numba.get_num_threads(), 10))
        while not make_piece(args):
            if args.piece:
                raise SystemExit(3)  # there is more to do
        print(write_page(Table(args.table)))
    elif args.what == "page":
        print(write_page(Table(args.table)))
    else:
        serve(Table(args.table), args.port)


def make_piece(args):
    """The next piece of work. Returns whether everything is done."""
    folder, ready = Path(args.table), False
    if (folder / "backward.f4").exists():
        return True
    if (folder / "weather.npz").exists():
        about = np.load(folder / "weather.npz")
        ready = "seconds" in about and about["next"] == len(about["seconds"])
    if not ready:
        forcing, size = wam.open_forcing(args.layers), args.coarsen
        if size > 1:  # the mean of the weather; the cells in a block hardly differ in size
            forcing = forcing.coarsen(latitude=size, longitude=size, boundary="trim")
            forcing = forcing.mean().load()
        prepare(forcing, folder, 100, longest_step=args.longest_step)
    elif make(folder, args.block, most=1):
        turn(folder)
        return True
    return False


if __name__ == "__main__":
    main()
