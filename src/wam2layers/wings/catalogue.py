"""A page with everything on the shelf of a library: maps, questions, settings and scripts.

    python -m wam2layers.wings.catalogue library --to catalogue.html

Tick two results to see what differs between them. Each map in the page is a png that carries its own
recipe, so somebody can save one and send it on. Outputs that come straight from the core are listed too,
with what they don't say.
"""

import argparse
import base64
import html
import io
import json
import tempfile
from pathlib import Path

import xarray as xr

from . import library

TEMPLATE = Path(__file__).with_name("catalogue.html")


def as_url(png):
    return "data:image/png;base64," + base64.b64encode(png).decode()


def entry(shelf, kept):
    """One result on a shelf, as the page needs it."""
    record = kept.parent
    story = json.loads(kept.read_text())
    data = xr.load_dataset(record / "result.nc")
    about = story["records"][story["record"]]["about"]
    figure = shelf.run(library.picture, shelf.taken(story, data), "found")
    with tempfile.TemporaryDirectory() as folder:
        png = figure.save(Path(folder) / "map.png").read_bytes()
    sources = [r for r in story["records"].values() if "files" in r["recipe"]]
    return {
        "id": story["record"],
        "title": library.title(story),
        "map": as_url(png),
        "budget": about["budget"],
        "warnings": sorted(
            {w for r in story["records"].values() for w in r["about"].get("warnings", [])}
        ),
        "settings": library.settings_of(story),
        "script": library.as_script(story),
        "data": [f"{len(s['recipe']['files'])} file(s): {s['about']['source']}" for s in sources],
        "made": f"{about['computed_at'][:16].replace('T', ' ')} UTC, {about['seconds']:g} s",
        "other": [f"{n} {state}" for n, (state, _) in library.code_differences(story).items()],
    }


def incomplete(path):
    """An output of the core without a record: only what its attributes say."""
    with xr.open_dataset(path) as data:
        if "code" not in data.attrs or "found" not in data:
            return None
        about = {k: str(v) for k, v in data.attrs.items()}
        budget, image = library.shares(data), io.BytesIO()
        library.picture(data).savefig(image, dpi=70)
    return {
        "id": "", "title": f"{path.parent.name}/{path.name}", "map": as_url(image.getvalue()), "budget": budget,
        "warnings": [], "settings": about, "script": "", "data": [], "other": [],
        "made": "comes straight from the core: what was tagged, and which files it read, isn't in it",
    }  # fmt: skip


def write(folders, to):
    """The page. folders: shelves of libraries, or folders with outputs of the core."""
    entries, without = [], []
    for folder in map(Path, folders):
        for kept in sorted(folder.glob("*/recipe.json")):
            if '"tagged"' in kept.read_text() and not kept.parent.name.startswith("."):
                entries.append(entry(Shelf(folder), kept))
        without += [e for f in sorted(folder.glob("*.nc")) if (e := incomplete(f))]
    entries.sort(key=lambda e: (e["title"], e["made"]))
    text = json.dumps(entries + without).replace("<", "\\u003c")  # can't end the script tag
    page = TEMPLATE.read_text().replace("/*entries*/[]", text)
    Path(to).write_text(
        page.replace(
            "<!--where-->", html.escape(", ".join(Path(f).resolve().name for f in folders))
        )
    )
    return len(entries), len(without)


class Shelf(library.Library):
    def taken(self, story, data):
        """A record from its story and its data: nothing is read or calculated again."""
        made = {}
        for one, said in story["records"].items():
            made[one] = library.Record(self, said["recipe"], about=said["about"])
            made[one].call = None
            made[one].story = lambda one=one: story | {"record": one}
        record = self.add(made[story["record"]])
        record._data = data
        return record


def main():
    parser = argparse.ArgumentParser(prog="python -m wam2layers.wings.catalogue")
    parser.add_argument("folders", nargs="+", help="libraries, or folders with outputs of the core")
    parser.add_argument("--to", default="catalogue.html")
    args = parser.parse_args()
    full, rest = write(args.folders, args.to)
    print(f"{args.to}: {full} results with a record, {rest} without")


if __name__ == "__main__":
    main()
