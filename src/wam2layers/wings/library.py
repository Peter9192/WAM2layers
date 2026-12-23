"""Records: every result knows which question, data and code made it. So does every figure.

Change one line in a script, and everything it does is written down:

    from wam2layers.wings.library import recorded as wam   # instead of: import wam2layers as wam

    forcing = wam.to_layers(wam.open_atmosphere("ERA5_*.nc", wam.recipes.era5))
    rain = wam.region("Rhine.shp", forcing) * wam.during(forcing, "2021-07-13")
    output = wam.track(forcing, rain=rain)                 # a Record; output.data is the dataset
    wam.picture(output, "found").save("map.png")

Later, somebody mails you map.png:

    python -m wam2layers.wings.library what map.png        # the question, data and code behind it
    python -m wam2layers.wings.library script map.png      # the same as a script
    python -m wam2layers.wings.library repeat map.png --data folder    # is it still the same?
    python -m wam2layers.wings.library compare map.png other.png       # what differs between them

A record is a function call, written down in a recipe. Its identifier is a checksum of all that can
change the numbers: the code of the function and of what it imports, all settings (defaults too),
and the identifiers of its inputs; for files, the checksum of what is in them. Folder, date, computer
and licence are written down too, but don't count.

The output of the core has its settings and a checksum of the code, but it can't know what was tagged,
and in which files the weather was. That is what this wing adds.
"""

import argparse
import ast
import base64
import builtins
import difflib
import dis
import hashlib
import importlib
import inspect
import json
import linecache
import os
import platform
import shutil
import struct
import subprocess
import sys
import tempfile
import textwrap
import time
import warnings
import zlib
from datetime import UTC, datetime
from functools import cache
from glob import glob
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import xarray as xr

import wam2layers as wam

PACKAGE = Path(wam.__file__).parent
ARITHMETIC = {  # of tags, on DataArrays
    "__mul__": "*", "__add__": "+", "__sub__": "-", "__truediv__": "/", "__and__": "&", "__or__": "|",
}  # fmt: skip
DOESNT_COUNT = {"keep"}  # settings that only save time
SAME = 1e-6  # numbers are the same if they differ less than this part of the largest one
REFERENCES = (
    "Kalverla et al. (2025), https://doi.org/10.5194/gmd-18-4335-2025",
    "Van der Ent et al. (2014), https://doi.org/10.5194/esd-5-471-2014",
    "WAM2layers, https://doi.org/10.5281/zenodo.7010594",
)


class RecordError(Exception):
    """Something isn't what the recipe says, or can't be written down."""


# --- Checksums -----------------------------------------------------------------------------------


def checksum(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def identify(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:16]


@cache
def code_of(module):
    """The files that decide what a module of ours does, and their text: its own, and all it imports.

    They are read once, so the text is that of the code that runs, unless it is edited in between.
    """
    todo, texts = [module], {}
    while todo:
        name = todo.pop()
        file = PACKAGE.parent.joinpath(*name.split("."))
        file = file / "__init__.py" if file.is_dir() else file.with_suffix(".py")
        key = file.relative_to(PACKAGE).as_posix() if file.is_relative_to(PACKAGE) else None
        if key is None or key in texts or not file.exists():
            continue
        texts[key] = file.read_text()
        here = name if file.name == "__init__.py" else name.rpartition(".")[0]
        for node in ast.walk(ast.parse(texts[key])):
            if isinstance(node, ast.Import):
                todo += [n.name for n in node.names]
            elif isinstance(node, ast.ImportFrom):
                parts = here.split(".")[: 1 - node.level or None] if node.level else []
                base = ".".join([*parts, *([node.module] if node.module else [])])
                todo += [base, *(f"{base}.{n.name}" for n in node.names)]
            elif isinstance(node, ast.Constant) and str(node.value)[-5:] in (".html", ".json"):
                extra = file.parent / str(node.value)  # a page or a table next to the code
                if extra.is_file():
                    texts[extra.relative_to(PACKAGE).as_posix()] = extra.read_text()
    return texts


@cache
def code(module):
    return {name: identify(text) for name, text in sorted(code_of(module).items())}


def everything():
    """The code that somebody needs to repeat a record: the core and this file."""
    return code_of("wam2layers") | code_of(__name__)


# --- Writing down --------------------------------------------------------------------------------


def words_for(value):
    """A setting as it is in the recipe. Plain values are themselves, the rest is a dict."""
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and value.is_integer():
        return int(value)  # 3 and 3.0 are the same setting
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Record):
        return {"record": value.id}
    if isinstance(value, (list, tuple)):
        return [words_for(v) for v in value]
    if isinstance(value, dict):
        return {"dict": {str(k): words_for(v) for k, v in value.items()}}
    if isinstance(value, wam.Recipe):
        for name in wam.recipes.__all__:
            if getattr(wam.recipes, name) is value:
                return {"recipe": name, "code": code(f"wam2layers.recipes.{name}")}
        return {"own recipe": {k: words_for(v) for k, v in vars(value).items()}}
    if isinstance(value, ModuleType):
        if value.__name__.startswith("wam2layers."):
            return {"module": value.__name__, "code": code(value.__name__)}
        if text := getattr(value, "__source__", None) or Path(value.__file__).read_text():
            return {"module": value.__name__, "source": text}
    if callable(value):
        return words_for_function(value)
    raise RecordError(f"a {type(value).__name__}, and nobody knows where it comes from")


def words_for_function(function):
    """Ours: where it is, and a checksum of the code. Somebody else's: its text."""
    where, name = function.__module__ or "", function.__qualname__
    if (
        getattr(xr.DataArray, function.__name__, None) is function
        and function.__name__ in ARITHMETIC
    ):
        return {"function": f"xarray:{function.__name__}"}
    if where.split(".")[0] == "wam2layers":
        return {"function": f"{where}:{name}", "code": code(where)}
    try:
        wam.flow.written_down(function)  # the core refuses functions that hide values
        source = textwrap.dedent(inspect.getsource(function))
    except (ValueError, OSError, TypeError) as error:
        raise RecordError(f"the function {name} can't be written down: {error}") from None
    if name.endswith("<lambda>"):
        raise RecordError("a lambda can't be written down: give the function a name, with def")
    around = {i.argval for i in dis.get_instructions(function) if i.opname == "LOAD_GLOBAL"}
    if hidden := around - {"np", "xr", *dir(builtins)}:
        raise RecordError(
            f"{name} uses {sorted(hidden)} from around it: write that in the function"
        )
    return {"function": function.__name__, "source": source}


def from_text(name, source):
    """A function made from its text alone, with only np and xr around it."""
    file = f"<recipe {identify(source)}>"
    linecache.cache[file] = len(source), None, source.splitlines(True), file  # for inspect
    space = {"np": np, "xr": xr, "__name__": "recipe"}
    exec(compile(source, file, "exec"), space)  # noqa: S102, only your own text, or with --trust
    return space[name]


def inside(value):
    """All records in a setting."""
    if isinstance(value, Record):
        return [value]
    if isinstance(value, (dict, list, tuple)):
        values = value.values() if isinstance(value, dict) else value
        return [record for v in values for record in inside(v)]
    return []


def opened(value):
    """The setting with the data instead of the records."""
    if isinstance(value, Record):
        return value.data
    if isinstance(value, dict):
        return {k: opened(v) for k, v in value.items()}
    return type(value)(opened(v) for v in value) if type(value) in (list, tuple) else value


# --- Records -------------------------------------------------------------------------------------


class Record:
    """A value and the call that made it. Nothing is calculated until somebody asks for `.data`."""

    def __init__(self, library, recipe, call=None, files=None, about=None):
        self.library, self.recipe, self.id = library, recipe, identify(recipe)
        self.call, self.files, self.about = call, files, about or {}
        self._data = None

    def __repr__(self):
        return f"<Record {self.id}: {title(self.story())}>"

    @property
    def parents(self):
        return inside(self.call[1]) if self.call else []

    @property
    def parent(self):
        return self.parents[0]

    @property
    def data(self):
        """From memory, from the shelf, or calculated now. Files are checked each time."""
        if self.files is not None:
            self.check()
            if self.recipe.get("array"):
                return xr.load_dataarray(self.files[0])
            files = [str(f) for f in self.files]
            return files[0] if self.recipe["single"] else files
        shelf = self.library.folder / self.id
        if self._data is None and (shelf / "result.nc").exists():
            self._data = xr.load_dataset(shelf / "result.nc")
            self.remember(shelf)
        if self._data is None:
            function, settings = self.call
            settings = {k: opened(v) for k, v in settings.items()}
            start = time.perf_counter()
            with warnings.catch_warnings(record=True) as heard:
                warnings.simplefilter("always")
                self._data = function(**settings)
            said = sorted({str(w.message) for w in heard if issubclass(w.category, UserWarning)})
            for message in said:
                warnings.warn(message, stacklevel=2)
            self.about |= {
                "computed_at": datetime.now(UTC).isoformat(timespec="microseconds"),
                "seconds": round(time.perf_counter() - start, 2),
                "computed_with": f"Python {platform.python_version()}, numpy {np.__version__}, "
                f"xarray {xr.__version__}, {platform.system()} {platform.machine()}",
                "warnings": said,
                "numbers": numbers(self._data),
            }
            if isinstance(self._data, xr.Dataset) and "tagged" in self._data:
                self.about["budget"] = shares(self._data)
        return self._data

    def remember(self, shelf):
        """What was written down when this result and those before it were calculated."""
        for one, said in json.loads((shelf / "recipe.json").read_text())["records"].items():
            record = self.library.records.get(one)
            if record and record.files is None and not record.about:
                record.about = said["about"]

    def check(self):
        """Do the files still have the checksums in the recipe?"""
        wrong = [f.name for f in self.files if not f.exists()]
        if wrong:
            raise RecordError(f"not found: {', '.join(wrong)}. Give the folder with --data")
        wrong = [f.name for f in self.files if checksum(f) != self.recipe["files"][f.name]]
        if wrong:
            raise RecordError(f"changed since the recipe was written: {', '.join(wrong)}")

    def story(self):
        """The recipes of this record and of everything before it."""
        records, todo = {}, [self]
        while todo:
            one = todo.pop()
            if one.id not in records:
                records[one.id] = {"recipe": one.recipe, "about": one.about}
                todo += one.parents
        return {"record": self.id, "records": records}

    def keep(self):
        """Put the result on the shelf. The folder only gets its name when it is complete."""
        goal = self.library.folder / self.id
        if goal.exists():
            self.remember(goal)
        else:
            data = self.data
            if not isinstance(data, xr.Dataset):
                raise RecordError("Only datasets go on the shelf; use save for figures and pages")
            data = data.assign_attrs(
                record=self.id, computed_at=self.about["computed_at"],
                recipe=json.dumps(self.story()), references="; ".join(REFERENCES),
            )  # fmt: skip
            self.library.folder.mkdir(parents=True, exist_ok=True)
            new = Path(tempfile.mkdtemp(dir=self.library.folder, prefix="."))
            small = {name: dict(zlib=True, complevel=1) for name in data.data_vars}
            data.to_netcdf(new / "result.nc", encoding=small)
            (new / "recipe.json").write_text(json.dumps(self.story(), indent=1))
            os.replace(new, goal)
        return goal

    def save(self, path):
        """A figure (png) or a page (html), with the recipe, the code and the maps inside."""
        path, value = Path(path), self.data
        if path.suffix not in (".png", ".html"):
            raise RecordError("Only a png or an html page can carry its recipe")
        if path.suffix == ".html":
            path.write_text(value)
        else:
            shown = next((r for r in self.parents if isinstance(r.data, xr.Dataset)), self)
            value.text(0.995, 0.005, f"record {shown.id}", ha="right", size=6, color="0.4")
            value.savefig(path)
        return self.stamp(path)

    def stamp(self, path):
        """Put this record in a png or page that is there already, such as one of your own."""
        shown = [r for r in [self, *self.parents] if isinstance(r.data, xr.Dataset)]
        load = self.story() | {
            "code": everything() | self.library.own_code(self),
            "maps": {r.id: packed(r.data) for r in shown if "found" in r.data},
        }
        write_inside(path, load)
        return path

    def deposit(self, folder, inputs="copy"):
        """A folder for an archive: result, recipe, code, and the inputs (or only their checksums)."""
        folder = Path(folder)
        shutil.copytree(self.keep(), folder)
        for name, text in (everything() | self.library.own_code(self)).items():
            file = folder / "code" / "wam2layers" / name
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)
        for one in self.story()["records"]:
            record = self.library.records[one]
            if inputs == "copy" and record.files is not None:
                record.check()
                (folder / "inputs" / one).mkdir(parents=True)
                for file in record.files:
                    shutil.copy(file, folder / "inputs" / one)
        (folder / "README.md").write_text(
            f"# Record {self.id}\n\n{cite(self.story())}\n\n`result.nc` opens with any netCDF reader. "
            "`recipe.json` says how it was made, `code` has the model that did it.\nCalculate it "
            "again: `python -m wam2layers.wings.library repeat <this folder>`.\n"
        )
        return folder


for _name in ARITHMETIC:  # so that region * during is a record too

    def _operator(self, other, _name=_name):
        return self.library.run(getattr(xr.DataArray, _name), self, other)

    setattr(Record, _name, _operator)


class Library:
    """The records of a session, and a folder (the shelf) for results that you keep."""

    def __init__(self, folder):
        self.folder, self.records = Path(folder), {}

    def add(self, record):
        return self.records.setdefault(record.id, record)

    def register(self, what, source="not stated", licence="not stated", **about):
        """Something that we didn't make: a file, a folder, files, a pattern, or an array.

        Say where it comes from (such as a doi), and what others may do with it. Of a folder
        only the netCDF files count.
        """
        about = dict(source=source, licence=licence, **about)
        if isinstance(what, xr.DataArray):
            folder = self.folder / "registered"
            folder.mkdir(parents=True, exist_ok=True)
            what.to_netcdf(folder / "new.nc")
            file = (folder / "new.nc").replace(folder / f"{checksum(folder / 'new.nc')[:16]}.nc")
            recipe = {"files": {file.name: checksum(file)}, "single": True, "array": True}
            return self.add(Record(self, recipe, files=[file], about=about))
        single = not isinstance(what, (list, tuple))
        if single and Path(what).is_dir():
            single, what = False, sorted(Path(what).glob("*.nc"))
        elif single and not Path(what).exists():
            single, what = False, sorted(glob(str(what)))
        files = [Path(what)] if single else [Path(f) for f in what]
        if not files:
            raise FileNotFoundError(f"No files for {what}")
        if len({f.name for f in files}) < len(files):
            raise RecordError("Files that are registered together need different names")
        if single and files[0].suffix == ".shp":  # its projection counts too
            files += [f for f in [files[0].with_suffix(".prj")] if f.exists()]
        recipe = {"files": {f.name: checksum(f) for f in files}, "single": single}
        return self.add(Record(self, recipe, files=[f.absolute() for f in files], about=about))

    def recorded_files(self, value):
        """Names of files become records too: two files with the same name can differ."""
        if isinstance(value, Path):
            value = str(value)
        if isinstance(value, str) and "." in value and glob(value):
            return self.register(value)
        names = isinstance(value, list) and all(isinstance(v, (str, Path)) for v in value)
        if names and value and all(Path(v).is_file() for v in value):
            return self.register(value)
        return value

    def run(self, function, /, *inputs, **settings):
        """Write down a call. It is calculated when somebody asks for the data."""
        words = words_for(function)
        if "source" in words:  # use what is written down, not what happens to be around
            function = from_text(words["function"], words["source"])
        call = inspect.signature(function).bind(*inputs, **settings)
        call.apply_defaults()
        settings, written = dict(call.arguments), {}
        for name, value in settings.items():
            settings[name] = value = self.recorded_files(value)
            try:
                own = words_for(value)
            except RecordError as error:
                raise RecordError(
                    f"`{name}`: {error}. (Register it, or make it with run)"
                ) from None
            if isinstance(own, dict) and "source" in own and "function" in own:
                settings[name] = from_text(own["function"], own["source"])
            if name not in DOESNT_COUNT:
                written[name] = own
        for record in inside(settings):
            self.add(record)
        return self.add(Record(self, words | {"settings": written}, call=(function, settings)))

    def own_code(self, record):
        """The text of our modules that a record used, also of other wings."""
        texts = {}
        for one in record.story()["records"].values():
            for words in all_words(one["recipe"]):
                if "code" in words:
                    name = words.get("module") or words.get("function", "").split(":")[0]
                    texts |= code_of(name or f"wam2layers.recipes.{words['recipe']}")
        return texts

    def open(self, path, data=(), trust=False):
        """The record in a box, a result, a figure or a page that somebody gave you."""
        return self.read(read_inside(path), folders(path, data), trust)[0]

    def read(self, story, places, trust=False):
        """Make the records of a story again, with the code that is installed here.

        Returns the last one, and all of them by the identifier that they had in the story. That
        differs from their own if the code is different now.
        """
        made = {}

        def value(words):
            if isinstance(words, list):
                return [value(w) for w in words]
            if not isinstance(words, dict):
                return words
            if "record" in words:
                return make(words["record"])
            if "dict" in words:
                return {k: value(w) for k, w in words["dict"].items()}
            if "recipe" in words:
                if words["recipe"] not in wam.recipes.__all__:
                    raise RecordError(f"there is no recipe {words['recipe']} here")
                return getattr(wam.recipes, words["recipe"])
            if "own recipe" in words:
                return wam.Recipe(**{k: value(w) for k, w in words["own recipe"].items()})
            return known(words, trust)

        def make(one):
            if one in made:
                return made[one]
            recipe, about = (story["records"][one][k] for k in ("recipe", "about"))
            if identify(recipe) != one:
                raise RecordError(f"the recipe of {one} was changed by hand")
            if "files" in recipe:
                files = [find(name, one, recipe["files"][name], places) for name in recipe["files"]]
                made[one] = self.add(Record(self, recipe, files=files, about=dict(about)))
            else:
                settings = {k: value(w) for k, w in recipe["settings"].items()}
                try:
                    made[one] = self.run(known(recipe, trust), **settings)
                except TypeError as error:
                    raise RecordError(f"{recipe['function']} is different here: {error}") from None
            return made[one]

        return make(story["record"]), made


def known(words, trust):
    """The function or module in a recipe. A recipe may come from anybody, so without `trust` it can
    only call the public functions of the core, `picture`, and arithmetic."""
    name = words.get("module") or words["function"]
    if "source" in words:
        if not trust:
            raise RecordError(f"the recipe has code of its own ({name}): read it, then use --trust")
        if "function" in words:
            return from_text(name, words["source"])
        module = ModuleType(name)
        exec(compile(words["source"], name, "exec"), module.__dict__)  # noqa: S102, with --trust
        module.__dict__["__source__"] = words["source"]
        return module
    if name.startswith("xarray:") and name[7:] in ARITHMETIC:
        return getattr(xr.DataArray, name[7:])
    public = {getattr(wam, n) for n in wam.__all__ if inspect.isfunction(getattr(wam, n))}
    for function in public | {picture}:
        if name == f"{function.__module__}:{function.__qualname__}":
            return function
    where, _, inner = name.partition(":")
    if not where.startswith("wam2layers.wings."):
        raise RecordError(f"there is no {name} here")
    if not trust and "module" not in words:
        raise RecordError(
            f"the recipe calls {name}, outside the core: use --trust if that is right"
        )
    try:
        module = importlib.import_module(where)
        return getattr(module, inner) if inner else module
    except (ImportError, AttributeError) as error:
        raise RecordError(f"there is no {name} here: {error}") from None


def folders(path, data):
    data = [data] if isinstance(data, (str, Path)) else list(data or ())
    return [Path(path) / "inputs", *map(Path, data)]


def find(name, one, expected, places):
    """An input file: in the box, or anywhere in the folders. The checksum decides, if there are more."""
    name = Path(name).name  # a recipe can't point outside the folders
    found = [
        f for p in places if p.is_dir() for f in [p / one / name, *p.rglob(name)] if f.is_file()
    ]
    return next((f for f in found if checksum(f) == expected), found[0] if found else Path(name))


def all_words(recipe):
    """All dicts in a recipe that name code."""
    if isinstance(recipe, list):
        return [w for r in recipe for w in all_words(r)]
    if not isinstance(recipe, dict):
        return []
    own = [recipe] if isinstance(recipe.get("code"), dict) else []
    return own + [w for k, r in recipe.items() if k not in ("code", "files") for w in all_words(r)]


def numbers(data):
    """The sum and the largest value of each variable, to see later where a difference begins."""
    if isinstance(data, xr.DataArray):
        data = data.to_dataset(name="value")
    if not isinstance(data, xr.Dataset):
        return {}
    return {
        name: {"sum": float(x.sum()), "largest": float(abs(x).max())}
        for name, x in data.data_vars.items()
        if x.dtype.kind in "fiu"
    }


def shares(output):
    """The budget of the core, as part of the tagged water, of all tags together."""
    kg = wam.budget(output).map(lambda x: x.sum())
    return {k: float(kg[k] / kg.tagged) for k in ("found", "edge", "in_air", "unexplained")}


# --- In and out of figures and pages -------------------------------------------------------------

PNG, KEY = b"\x89PNG\r\n\x1a\n", b"wam2layers"


def packed(output, most=2_000_000):
    """The map of the origin, as text, for a comparison cell by cell. Too large: only the sums."""
    found = output.found.values.astype("<f4")
    if found.nbytes > most:
        return None
    return {
        "shape": found.shape,
        "found": base64.b64encode(zlib.compress(found.tobytes())).decode(),
    }


def unpacked(small):
    raw = zlib.decompress(base64.b64decode(small["found"]))
    return np.frombuffer(raw, "<f4").reshape(small["shape"])


def chunks(data):
    at = len(PNG)
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at : at + 8])
        yield at, kind, data[at + 8 : at + 8 + size]
        at += 12 + size


def write_inside(path, load):
    path, text = Path(path), json.dumps(load).encode()
    if path.suffix == ".html":
        page, tag = path.read_text(), '<script type="application/octet-stream" id="wam2layers">'
        content = base64.b64encode(zlib.compress(text, 9)).decode()
        path.write_text(f"{page.split(tag)[0].rstrip()}\n{tag}{content}</script>\n")
        return
    data = path.read_bytes()
    if not data.startswith(PNG):
        raise RecordError(f"{path.name} isn't a png")
    parts = [(k, c) for _, k, c in chunks(data) if not (k == b"zTXt" and c.startswith(KEY + b"\0"))]
    parts.insert(-1, (b"zTXt", KEY + b"\0\0" + zlib.compress(text, 9)))  # before the end
    path.write_bytes(PNG + b"".join(
        struct.pack(">I", len(c)) + k + c + struct.pack(">I", zlib.crc32(k + c)) for k, c in parts
    ))  # fmt: skip


def read_inside(path):
    """The story in a box, a result, a figure or a page: recipes, and if it has them code and maps."""
    path = Path(path)
    if path.is_dir():
        story = json.loads((path / "recipe.json").read_text())
        texts = (path / "code" / "wam2layers").rglob("*.*")
        top = path / "code" / "wam2layers"
        return story | {"code": {f.relative_to(top).as_posix(): f.read_text() for f in texts}}
    if not path.exists():
        raise RecordError(f"{path} doesn't exist")
    if path.suffix == ".nc":
        with xr.open_dataset(path) as data:
            about = data.attrs
        if "recipe" in about:
            return json.loads(about["recipe"])
        if "code" in about and "longest_step" in about:
            said = "\n".join(f"  {k}: {v}" for k, v in about.items())
            raise RecordError(
                f"{path.name} comes straight from the core, without a record. It says:\n{said}\n"
                "It doesn't say what was tagged, and which files the weather came from."
            )
    data = path.read_bytes()
    if data.startswith(PNG):
        for _, kind, content in chunks(data):
            if kind == b"zTXt" and content.startswith(KEY + b"\0"):
                return json.loads(zlib.decompress(content[len(KEY) + 2 :]))
    elif b'id="wam2layers">' in data:
        content = data.rpartition(b'id="wam2layers">')[2].partition(b"</script>")[0]
        return json.loads(zlib.decompress(base64.b64decode(content)))
    raise RecordError(
        f"{path.name} has no recipe inside. A screenshot, a jpg and some mail and chat programs lose "
        "it. Is there a record number in the corner? Look for that in your library or catalogue."
    )


def picture(output, name="found"):
    """A map of one variable, added up over time, tags and layers; a line around what was tagged."""
    from matplotlib.figure import Figure

    grid = {"latitude", "longitude"}
    field, tag = (output[n].sum(set(output[n].dims) - grid) for n in (name, "tagged"))
    shape = output.sizes["latitude"] / output.sizes["longitude"]
    figure = Figure(
        figsize=(6.4, 1.2 + 5.2 * min(max(shape, 0.35), 1.1)), layout="constrained", dpi=120
    )
    axes = figure.subplots()
    top = float(field.quantile(0.995)) or float(field.max()) or 1.0
    image = axes.pcolormesh(field.longitude, field.latitude, field, cmap="Blues", vmin=0, vmax=top)
    axes.contour(tag.longitude, tag.latitude, tag > 0, levels=[0.5], colors="0.15", linewidths=1)
    figure.colorbar(image, label=f"{name.replace('_', ' ')} [kg m-2]", extend="max", shrink=0.9)
    kg = wam.budget(output)
    part = float(kg[name].sum() / kg.tagged.sum()) if name in kg and name != "tagged" else None
    which = "rain" if output.attrs.get("direction") == "backward" else "evaporation"
    what = {
        "found": f"Origin of the {which}" if which == "rain" else "Where the evaporation rains out"
    }
    text = what.get(name, name.replace("_", " ").capitalize())
    axes.set_title(
        text + (f": {part:.1%} of it is on this map" if part is not None else ""), size=10
    )
    axes.set(xlabel="longitude (line: what was tagged)", ylabel="latitude")
    axes.spines[["top", "right"]].set_visible(False)
    return figure


# --- In words ------------------------------------------------------------------------------------


def short(function):
    name = function.split(":")[-1].split(".")[-1]
    return "tag" if name in ARITHMETIC else name  # tags are what people multiply


def brief(words):
    """A setting in a few words."""
    if not isinstance(words, dict):
        return json.dumps(words) if not isinstance(words, list) else ", ".join(map(brief, words))
    if "dict" in words:
        return ", ".join(words["dict"])
    if "source" in words:
        return f"own {'module' if 'module' in words else 'function'} {words.get('module') or words['function']}"
    return short(
        words.get("module") or words.get("function") or words.get("recipe") or "own recipe"
    )


def title(story):
    """What was asked, in one sentence."""
    records = story["records"]

    def tell(words):
        if isinstance(words, dict) and "dict" in words:
            return ", ".join(f"{k}: {tell(w)}" for k, w in words["dict"].items())
        if not (isinstance(words, dict) and "record" in words):
            return "everywhere" if words == 1 else brief(words)
        recipe = records[words["record"]]["recipe"]
        if "files" in recipe:
            first, *rest = recipe["files"]
            return first + (f" and {len(rest)} more" if rest and not recipe["single"] else "")
        settings = recipe["settings"]
        name = recipe["function"].split(":")[-1]
        if name == "region":
            where = settings["where"]
            return f"[{brief(where)}]" if isinstance(where, list) else tell(where)
        if name == "during":
            start, stop = settings["start"], settings["stop"]
            return " ".join(
                [f"from {start}" if start else "", f"until {stop}" if stop else ""]
            ).strip()
        if name in ARITHMETIC:
            return " ".join(tell(settings[k]) for k in settings)
        return name

    trail = [records[story["record"]]["recipe"]]
    while "settings" in trail[-1] and short(trail[-1]["function"]) != "track":
        ups = [w for w in trail[-1]["settings"].values() if isinstance(w, dict) and "record" in w]
        if not ups:
            break
        trail.append(records[ups[0]["record"]]["recipe"])
    recipe = next((r for r in trail if "function" in r and short(r["function"]) == "track"), None)
    if recipe is None:
        recipe = trail[0]
        return short(recipe["function"]) if "function" in recipe else ", ".join(recipe["files"])
    s = recipe["settings"]
    if s["rain"] is not None:
        return f"Where did this rain come from: {tell(s['rain'])}?"
    if s["evaporation"] is not None:
        return f"Where does this evaporation rain out: {tell(s['evaporation'])}?"
    return "Where does this water in the air go?"


def settings_of(story):
    """All settings of all steps, flat: {"track mixing": "3"}. Files count by their checksum."""
    flat, records = {}, story["records"]

    def visit(one, path):
        recipe = records[one]["recipe"]
        if "files" in recipe:
            for name, code_ in recipe["files"].items():
                flat[f"{path}: file {name}"] = code_[:12]
            return
        name = short(recipe["function"])
        here = name if name != "tag" else path
        for file, sum_ in recipe.get("code", {}).items():
            flat[f"code {file}"] = sum_[:12]
        if "source" in recipe:
            flat[f"{here}: text"] = recipe["source"]
        for key, words in recipe["settings"].items():
            look(words, f"{here} {key}")

    def look(words, path):
        for extra in all_words(words) if isinstance(words, dict) and "record" not in words else []:
            flat.update({f"code {f}": s[:12] for f, s in extra["code"].items()})
        if isinstance(words, dict) and "record" in words:
            visit(words["record"], path)
        elif isinstance(words, dict) and ("dict" in words or "own recipe" in words):
            for key, inner in (words.get("dict") or words["own recipe"]).items():
                look(inner, f"{path} {key}")
        elif isinstance(words, dict):
            flat[path] = words.get("source") or brief(words)
        elif isinstance(words, list) and any(isinstance(w, dict) for w in words):
            for number, inner in enumerate(words):
                look(inner, f"{path} {number}")
        else:
            flat[path] = json.dumps(words)

    visit(story["record"], "")
    return flat


def differences(first, second):
    """What differs between two stories: {setting: (first, second)}."""
    a, b = settings_of(first), settings_of(second)
    return {k: (a.get(k, "-"), b.get(k, "-")) for k in {**a, **b} if a.get(k) != b.get(k)}


def cite(story):
    """Data, methods and references, from the recipe."""
    story = story if isinstance(story, dict) else read_inside(story)
    lines, records = [title(story), ""], story["records"].values()
    for one in records:
        recipe, about = one["recipe"], one["about"]
        if "files" in recipe:
            files = list(recipe["files"])
            names = files[0] + (f" ... {files[-1]} ({len(files)} files)" if files[1:] else "")
            lines.append(
                f"- Data: {names}. Source: {about['source']}. Licence: {about['licence']}."
            )
    for one in records:
        recipe = one["recipe"]
        if "settings" in recipe and short(recipe["function"]) != "tag":
            own = {
                k: w
                for k, w in recipe["settings"].items()
                if not (isinstance(w, dict) and "record" in w)
            }
            said = "; ".join(f"{k}: {brief(w)}" for k, w in own.items() if w is not None)
            lines.append(f"- {short(recipe['function'])}" + (f" ({said})" if said else ""))
        for warning in one["about"].get("warnings", []):
            lines.append(f"  Warning: {warning}")
    return "\n".join([*lines, "", "References: " + "; ".join(REFERENCES)])


def as_script(story):
    """The recipe as a script that needs only the core (and this file for `picture`)."""
    names, lines, texts, records = {}, [], {}, story["records"]
    called = {
        "open_atmosphere": "atmosphere", "to_layers": "forcing", "open_forcing": "forcing",
        "made_up": "forcing", "region": "where", "during": "when", "track": "output",
        "picture": "figure", **dict.fromkeys(ARITHMETIC, "tag"),
    }  # fmt: skip

    def name_for(one, wish):
        taken = set(names.values())
        names[one] = next(
            n for n in [wish, *(f"{wish}{i}" for i in range(2, 999))] if n not in taken
        )
        return names[one]

    def text(words):
        if isinstance(words, list):
            return "[" + ", ".join(map(text, words)) + "]"
        if not isinstance(words, dict):
            return repr(words)
        if "record" in words:
            return write(words["record"])
        if "dict" in words:
            return "{" + ", ".join(f"{k!r}: {text(w)}" for k, w in words["dict"].items()) + "}"
        if "own recipe" in words:
            fields = {k: w for k, w in words["own recipe"].items() if w not in (None, {"dict": {}})}
            return "wam.Recipe(" + ", ".join(f"{k}={text(w)}" for k, w in fields.items()) + ")"
        if "recipe" in words:
            return f"wam.recipes.{words['recipe']}"
        return function(words)

    def function(words):
        name = words.get("module") or words["function"]
        if "source" in words:
            if "module" in words:
                texts[name] = f"import {name}  # a module of your own; its text is in the recipe"
            else:
                texts[name] = words["source"].rstrip()
            return name
        where, _, inner = name.partition(":")
        if where.startswith("wam2layers.wings"):
            wing = where.split(".")[2]
            texts[wing] = f"from wam2layers.wings import {wing}"
            return f"{wing}.{inner}" if inner else wing
        return f"wam.{inner}"

    def write(one):
        if one in names:
            return names[one]
        recipe = records[one]["recipe"]
        if "files" in recipe:
            files = [f"DATA / {n!r}" for n in recipe["files"]]
            value = f"str({files[0]})" if recipe["single"] else "[" + ", ".join(files) + "]"
            value = f"xr.load_dataarray({files[0]})" if recipe.get("array") else value
            name = name_for(one, "files")
            lines.append(f"# From: {records[one]['about']['source']}".replace("\n", " "))
        else:
            words = {k: text(w) for k, w in recipe["settings"].items()}
            kind = recipe["function"].split(":")[-1]
            if kind in ARITHMETIC:
                value = f" {ARITHMETIC[kind]} ".join(words.values())
            else:
                value = (
                    f"{function(recipe)}(" + ", ".join(f"{k}={w}" for k, w in words.items()) + ")"
                )
            name = name_for(one, called.get(kind, kind))
        lines.append(f"{name} = {value}")
        return name

    write(story["record"])
    head = [f'"""{title(story)}\n\nRecord {story["record"]}, written as a script.\n"""']
    head += ["from pathlib import Path\n", "import numpy as np", "import xarray as xr\n"]
    head += [
        "import wam2layers as wam",
        *texts.values(),
        '\nDATA = Path(".")  # the folder with the files',
    ]
    return "\n".join([*head, "", *lines, ""])


def code_differences(story):
    """For each file that decides the numbers: what is different in the code that is installed here."""
    said, old = {}, story.get("code", {})
    for one in story["records"].values():
        for words in all_words(one["recipe"]):
            for name, sum_ in words["code"].items():
                file = PACKAGE / name
                now = file.read_text() if file.exists() else None
                if now is None:
                    said[name] = ("isn't here", [])
                elif identify(now) != sum_ and name not in old:
                    said[name] = ("is different; the recipe has no copy of the old text", [])
                elif identify(now) != sum_:
                    lines = difflib.unified_diff(
                        old[name].splitlines(), now.splitlines(), n=0, lineterm=""
                    )
                    lines = [x for x in lines if x[:3] not in ("---", "+++") and x[:2] != "@@"]
                    same = name.endswith(".py") and meaning(old[name]) == meaning(now)
                    said[name] = (
                        "only has other remarks or layout" if same else "is different",
                        lines,
                    )
    return said


def meaning(text):
    """The code without remarks, layout and docstrings."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if ast.get_docstring(node, clean=False) is not None if hasattr(node, "body") and isinstance(
            node, (ast.Module, ast.FunctionDef, ast.ClassDef)
        ) else False:  # fmt: skip
            node.body = node.body[1:] or [ast.Pass()]
    return ast.dump(tree)


# --- What the commands do ------------------------------------------------------------------------


def what(path, data=()):
    """Tell what is behind a figure, a page, a result or a box, and what is different here."""
    story, places = read_inside(path), folders(path, data)
    last = story["records"][story["record"]]["about"]
    print(f"{title(story)}\n\nRecord {story['record']}", end="")
    print(
        f", made {last['computed_at'][:16]} UTC with {last['computed_with']}"
        if "computed_at" in last
        else ""
    )
    print("\nSettings")
    for key, value in settings_of(story).items():
        if not key.startswith("code ") and ": file " not in key and value != "null":
            print(f"  {key}: " + textwrap.indent(value, "      ").strip())
    print("\nResult")
    for one in story["records"].values():
        for warning in one["about"].get("warnings", []):
            print(f"  Warning at the time: {warning}")
        sums = one["about"].get("budget")
        if sums:
            print("  " + ", ".join(f"{k} {v:.1%}" for k, v in sums.items()))
    print("\nData")
    for one, record in story["records"].items():
        if "files" in record["recipe"]:
            about = record["about"]
            print(f"  Source: {about['source']}. Licence: {about['licence']}")
            for name, sum_ in record["recipe"]["files"].items():
                file = find(name, one, sum_, places)
                state = (
                    "not looked for (use --data)"
                    if len(places) == 1 and not places[0].exists()
                    else "not found"
                )
                if file.exists():
                    state = "the same" if checksum(file) == sum_ else f"CHANGED ({file})"
                print(f"    {name}  {sum_[:12]}  {state}")
    print("\nCode, next to what is installed here")
    said = code_differences(story)
    for name, (state, lines) in said.items():
        print(f"  {name} {state}")
        print(
            "".join(f"    {line}\n" for line in lines[:20])
            + (f"    ... {len(lines)} lines\n" if len(lines) > 20 else ""),
            end="",
        )
    print("" if said else "  the same")


def repeat(path, data=(), to=None, trust=False, old_code=False):
    """Calculate it again with the code that is here, and compare. True if the numbers are the same.

    Always with an empty library: a result from the shelf would hide that an input has changed.
    """
    story, same = read_inside(path), True
    with tempfile.TemporaryDirectory() as empty:
        record, made = Library(empty).read(story, folders(path, data), trust)
        for one in reversed(story["records"]):  # inputs first, so files are checked before we start
            if made[one].files is not None:
                made[one].check()
        seen = False
        for one in made:
            before, now = story["records"][one]["about"].get("numbers"), made[one]
            if not before:
                continue
            seen, after = True, (now.data, now.about["numbers"])[1]
            off = max(
                (abs(after[k]["sum"] - v["sum"]) / max(abs(v["sum"]), v["largest"], 1e-30)
                 if k in after else np.inf for k, v in before.items()), default=0,
            )  # fmt: skip
            text = ""
            old = story.get("maps", {}).get(one)
            if old or (one == story["record"] and Path(path).is_dir()):
                old = (
                    unpacked(old) if old else xr.load_dataset(Path(path) / "result.nc").found.values
                )
                new = now.data.found.values
                if old.shape == new.shape:
                    off = max(off, float(abs(new - old).max() / max(abs(old).max(), 1e-30)))
                    text = f"; {wam.misplaced(old, new):.2%} of the water lies elsewhere"
            fine = off < SAME
            same &= fine
            print(
                f"{short(now.recipe['function']) if now.call else 'array':16} "
                + ("same numbers" if fine else f"OTHER NUMBERS, up to {off:.2g}{text}")
            )
        if not seen:
            raise RecordError("the recipe has no numbers to compare with")
        if to:
            result = next(r for r in [record, *record.parents] if isinstance(r.data, xr.Dataset))
            shutil.copytree(result.keep(), to)
    said = code_differences(story)
    for name, (state, _) in said.items():
        print(f"{name} {state}")
    if not old_code:
        print(verdict(same, said))
        if said and not trust and story.get("code"):
            print(
                "It has its own code inside. To run that instead: --trust (first look at it with `code`)"
            )
    if said and trust and story.get("code") and not old_code:
        print("\nWith the code that was inside:", flush=True)
        same = with_old_code(path, data, story)
    return same


def verdict(same, said):
    changed = [n for n, (state, _) in said.items() if "only" not in state]
    if same:
        return "THE SAME" + (", although the code is different now" if changed else "")
    return "NOT THE SAME" + (
        f". Other code: {', '.join(changed)}" if changed else ", with the same code and data"
    )


def unpack_code(story, folder):
    for name, text in story["code"].items():
        file = (Path(folder) / "wam2layers" / name).resolve()
        if not file.is_relative_to(Path(folder).resolve()):
            raise RecordError(f"{name} lies outside the folder")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(text)
    return Path(folder)


def with_old_code(path, data, story):
    with tempfile.TemporaryDirectory() as folder:
        around = os.environ | {"PYTHONPATH": str(unpack_code(story, folder))}
        run = [
            sys.executable,
            "-m",
            __spec__.name,
            "repeat",
            str(Path(path).absolute()),
            "--old-code",
            "--trust",
        ]
        places = [data] if isinstance(data, (str, Path)) else data or ()
        run += [word for place in places for word in ("--data", str(Path(place).absolute()))]
        done = subprocess.run(run, env=around, cwd=folder, check=False)
    print(
        "THE SAME, with its own code"
        if done.returncode == 0
        else "NOT THE SAME, even with its own code"
    )
    return done.returncode == 0


def compare(first, second):
    """What differs between two figures, pages, results or boxes."""
    one, two = read_inside(first), read_inside(second)
    found = differences(one, two)
    if not found:
        print("The same question, data and code.")
    for key, values in found.items():
        print(key)
        for path, value in zip((first, second), values):
            print(f"  {Path(path).name}: " + textwrap.indent(value, "    ").strip())
    maps = [next(iter(s.get("maps", {}).values()), None) for s in (one, two)]
    if all(maps) and maps[0]["shape"] == maps[1]["shape"]:
        a, b = map(unpacked, maps)
        print(f"\n{wam.misplaced(a, b):.2%} of the water lies elsewhere (by kg m-2, not kg)")


def main():
    parser = argparse.ArgumentParser(prog="python -m wam2layers.wings.library")
    ways = parser.add_subparsers(dest="way", required=True)
    for name, help_ in dict(
        what="the question, data and code behind it, and what is different here",
        script="the same as a script", cite="data, methods and references",
        code="write the code that is inside to a folder", repeat="calculate it again, and compare",
        compare="what differs between two of them",
    ).items():  # fmt: skip
        way = ways.add_parser(name, help=help_)
        way.add_argument("path", help="a figure (png), page (html), result (nc) or box (folder)")
        if name in ("what", "repeat"):
            way.add_argument("--data", action="append", help="a folder where the inputs may be")
        if name in ("code", "repeat"):
            way.add_argument("--to", help="a folder for the result")
        if name == "compare":
            way.add_argument("other")
        if name == "repeat":
            way.add_argument("--trust", action="store_true", help="also run code that is inside it")
            way.add_argument("--old-code", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        if args.way == "what":
            what(args.path, args.data)
        elif args.way == "script":
            print(as_script(read_inside(args.path)))
        elif args.way == "cite":
            print(cite(read_inside(args.path)))
        elif args.way == "code":
            print(unpack_code(read_inside(args.path), args.to or "code"))
        elif args.way == "compare":
            compare(args.path, args.other)
        elif not repeat(args.path, args.data, args.to, args.trust, args.old_code):
            sys.exit(1)
    except RecordError as error:
        sys.exit(f"Stopped: {error}")


# --- For scripts: one library, in ./library or $WAM2LAYERS_LIBRARY -------------------------------

LIBRARY = Library(os.environ.get("WAM2LAYERS_LIBRARY", "library"))
register, run, open_record = LIBRARY.register, LIBRARY.run, LIBRARY.open


class Recorded(SimpleNamespace):
    """The package, but its functions give records."""

    def __getattr__(self, name):
        value = picture if name == "picture" else getattr(wam, name)
        if not inspect.isfunction(value):
            return value
        return lambda *inputs, **settings: LIBRARY.run(value, *inputs, **settings)


recorded = Recorded()


def __getattr__(name):  # library.open(...), without hiding the open of Python in this file
    if name == "open":
        return open_record
    raise AttributeError(name)


if __name__ == "__main__":
    importlib.import_module(__spec__.name).main()  # so that there is only one of each class
