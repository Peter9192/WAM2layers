"""Put the table of moved water itself in a page. Reading it is multiplying and adding, so the page
can answer new questions, in both directions, without knowing any physics and without a server."""
import base64, gzip, json
from pathlib import Path
import numpy as np

OUT = [("air", 0), ("air", "east"), ("air", "west"), ("air", "south"), ("air", "north"), ("air", "up"), ("air", "down")]


def pack(flow):
    """All tables as whole numbers, [step, 13 kinds of movement, layer, latitude, longitude], and the
    kg that 1 stands for, per kind. A rounded table is still a table: its rows and columns add up."""
    grid, tables = flow.grid, [t for i in range(len(flow.seconds)) for t in flow.tables(i)]
    assert not grid.round, "a globe needs one more kind of movement"
    nl, ny, nx = grid.shape
    n, m = grid.air.size, ny * nx
    start, end = (np.concatenate([getattr(x, a).ravel() for x in tables[0].moved]) for a in ("start", "end"))
    leaves, enters = end >= n, start >= n
    kind = np.select([leaves, enters], [7 + (end - n) // m, 10 + (start - n) // m], -1)
    for k, step in enumerate([0, 1, -1, nx, -nx, m, -m]):
        kind[(kind < 0) & (end - start == step)] = k
    place = kind * n + np.where(enters, end, start)
    used = kind >= 0  # the repair has movements from the last to the first column, of 0 kg
    kg = np.array([np.bincount(place[used], np.concatenate([x.kg.ravel() for x in t.moved])[used], 13 * n) for t in tables])
    kg = kg.reshape(len(tables), 13, nl, ny, nx)
    scale = np.maximum(kg.max(axis=(0, 2, 3, 4)), 1e-30) / 1023
    return np.round(kg / scale[:, None, None, None]).astype("<u2"), scale


def page(flow, hole, near):
    """The page as text. It writes nothing, so it can be a record like any other result."""
    numbers, scale = pack(flow)
    seconds = np.concatenate([[0], np.cumsum([s / flow.splits[i] for i, s in enumerate(flow.seconds) for _ in range(flow.splits[i])])])
    times = flow.weather.time.values[0] + (seconds * 1e9).astype("timedelta64[ns]")
    about = dict(shape=flow.grid.shape, scale=scale.tolist(), steps=len(numbers), hole=hole.values.ravel().tolist(),
                 near=near.values.ravel().tolist(), times=[str(t)[:16].replace("T", " ") for t in times])
    text = (Path(__file__).parent / "page.html").read_text().replace("/*about*/", json.dumps(about))
    packed = base64.b64encode(gzip.compress(numbers.tobytes(), 6, mtime=0)).decode()
    return text.replace("/*packed*/", packed)


def share(flow, hole, near, path):
    Path(path).write_text(page(flow, hole, near))
    return path
