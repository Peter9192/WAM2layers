"""One HTML file that plays films of tagged water, by double-clicking, without internet.

The page has no physics: it draws numbers that Python worked out, and adds them up.
`page` writes one or more films of the same weather; `story` adds scenes that explain them.

    python -m wam2layers.wings.page --help
"""

import base64
import gzip
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ...moves import PROCESSES

HERE = Path(__file__).parent
DATA = '<script type="application/json" id="data">'
STEPS = 8000  # numbers are rounded to this part of the largest one


def packed(values, steps=STEPS):
    """Round to whole numbers, and compress.

    The first dimension is mostly time, in which not much changes. So we keep the
    differences along it: they are small numbers, which compress about twice as well.
    """
    values = np.asarray(values, float)
    unit = float(abs(values).max()) / steps or 1.0
    return packed_whole(np.round(values / unit)) | {"unit": unit}


def packed_whole(values):
    """Whole numbers up to 32767, without rounding."""
    values = np.asarray(values)
    if abs(values).max(initial=0) > 32767:
        raise ValueError("Numbers in a page can be at most 32767")
    steps = np.diff(values.astype("<i2"), axis=0, prepend=np.int16(0))  # may wrap around
    # First all low bytes, then all high ones, which are nearly always 0 or 255
    raw = steps.astype("<i2").tobytes()
    text = base64.b64encode(gzip.compress(raw[::2] + raw[1::2], 9, mtime=0)).decode()
    return dict(unit=1, shape=values.shape, gzip=text)


def unpacked(pack):
    raw = gzip.decompress(base64.b64decode(pack["gzip"]))
    half = len(raw) // 2
    pairs = np.stack([np.frombuffer(x, "u1") for x in (raw[:half], raw[half:])], -1)
    steps = np.frombuffer(pairs.tobytes(), "<i2").reshape(pack["shape"])
    return steps.cumsum(0, dtype="i2") * pack["unit"]


class Page:
    """A page on disk."""

    def __init__(self, path):
        self.path = Path(path).resolve()
        self.url = self.path.as_uri()
        self.size = self.path.stat().st_size

    def data(self):
        text = self.path.read_text(encoding="utf-8")
        return json.loads(text.split(DATA)[1].split("</script>")[0])

    def read_back(self):
        """The films as they are in the file: before, after, found, change(process)."""
        films = {}
        for name, run in self.data()["film"]["runs"].items():
            states = unpacked(run["states"])
            changes = {p: unpacked(x) for p, x in run["changes"].items()}
            films[name] = SimpleNamespace(
                before=states[:-1], after=states[1:], change=changes.get,
                found=unpacked(run["found"])[-1], units=[run["states"]["unit"]],
            )  # fmt: skip
        return films

    @property
    def rounding(self):
        """The largest error by rounding, in kg m-2, of the tagged water."""
        runs = self.data()["film"]["runs"].values()
        return 0.501 * max(run["states"]["unit"] for run in runs)

    @property
    def links_to_load(self):
        """Everything that the page would load from elsewhere. It should be empty."""
        text = self.path.read_text(encoding="utf-8")
        loads = r"""<link\b[^>]*>|\bsrc\s*=\s*[^\s>]+|url\([^)]*\)|@import[^;]*|\bfetch\([^)]*\)|\bimport\s*\(?["'][^"']+"""
        return re.findall(loads, text.split(DATA)[0] + text.split("</script>", 1)[1])


def grid_of(flow, tag):
    grid = flow.forcing
    return dict(
        lat=np.round(grid.latitude.values, 4).tolist(),
        lon=np.round(grid.longitude.values, 4).tolist(),
        region=np.flatnonzero(tag.max(0) > 0.5).tolist(),
    )


def films_data(films, drops=None):
    """What the page needs of films of the same question with other settings."""
    from ..film import code

    first = next(iter(films.values()))
    ends = "evaporation" if first.backward else "rain"
    runs = {}
    for name, film in films.items():
        out = {k: -film.change(k).sum(1) for k in (ends, "edge", "unexplained")}
        area, total = film.flow.area, film.total
        sums = {k: np.append(0, (x * area).sum((1, 2)).cumsum()) / total for k, x in out.items()}
        sums["in_air"] = (film.states.sum(1) * area).sum((1, 2)) / total
        sums["found"] = sums.pop(ends)
        found = np.concatenate([0 * out[ends][:1], out[ends].cumsum(0)])
        runs[name] = dict(
            states=packed(film.states),
            changes={p: packed(film.change(p), 4000) for p in film.processes},
            found=packed(found),
            sums={k: np.round(x, 5).tolist() for k, x in sums.items()},
        )
    about = [
        dict(name=p, equation=PROCESSES[p][0], words=PROCESSES[p][1], code=code(p))
        for p in first.processes
    ]
    data = grid_of(first.flow, first.tag) | dict(
        backward=first.backward, times=[str(t)[:16] for t in first.times], processes=about,
        runs=runs, shown="mixing 3" if "mixing 3" in runs else next(iter(runs)),
        source="ERA5" if "2022-08-31" in str(first.times[0]) else "",
    )  # fmt: skip
    if drops is not None:
        data["drops"] = dict(
            path=packed_whole(drops.path), weight=packed(drops.weight, 250), end=drops.end.tolist()
        )
    return data


def write(data, save):
    """Put the data in the page. Scenes without data are left out by the page itself."""
    data = {"coast": json.loads((HERE / "coast.json").read_text())} | data
    text = (HERE / "page.html").read_text(encoding="utf-8")
    text = text.replace("<!--DATA-->", DATA + json.dumps(data, separators=(",", ":")) + "</script>")
    Path(save).write_text(text, encoding="utf-8")
    return Page(save)


def page(films, drops=None, save="film.html"):
    """Write films of the same question to one page. films: {name: film}."""
    return write({"film": films_data(films, drops)}, save)


def crowd(film, numbers=(100, 1000, 10_000, 100_000)):
    """The map that so many drops give, next to that of the film."""
    from ...flow import misplaced

    maps, errors = [], []
    for number in numbers:
        found = film.drops(number, seed=1).found
        maps.append(found / film.flow.area)
        errors.append(round(misplaced(found, film.found), 4))
    maps.append(film.found / film.flow.area)
    return dict(numbers=list(numbers), errors=errors, maps=packed(maps))


def flood(flow, rain, every=4):
    """The large scene: only frames, no look inside the steps."""
    from ..film import one_tag, overview

    times, air, found, sums = overview(flow, rain, every)
    # Square roots, because one byte can then show both the flood and its thin edges
    return grid_of(flow, one_tag(flow, rain, None)[0][..., 0]) | dict(
        times=[str(t)[:16] for t in times], air=packed(np.sqrt(air), 160),
        found=packed(np.sqrt(found), 250),
        sums={k: [round(s[k], 5) for s in sums] for k in ("found", "edge", "in_air", "unexplained")},
    )  # fmt: skip


def story(films, drops=None, large=None, save="story.html"):
    """The whole page: a flood, a row of cells, the films, drops, and what we don't know."""
    from . import toys

    film = films.get("mixing 3") or next(iter(films.values()))
    vanishing = {k: {n: x.tolist() for n, x in v.items()} for k, v in toys.vanishing().items()}
    data = {
        "row": {k: np.round(x, 6).tolist() for k, x in toys.row_of_cells().items()},
        "film": films_data(films, drops),
        "crowd": crowd(film),
        "vanishing": vanishing,
        "both": toys.both_ways(),
    }
    if large is not None:
        data["flood"] = large
    return write(data, save)
