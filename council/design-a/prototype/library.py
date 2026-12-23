"""Records: a value, and the function call that made it.

    library = Library("shelf")
    era5 = library.register("folder", source="doi:...", licence="...")
    result = library.run(track, weather, rain=where)       # nothing is calculated yet
    result.id, result.data                                 # now it is, or it comes from the shelf

The identifier is a checksum of everything that can change the numbers: the source code of the
function (and of what it imports), all settings with defaults, and the identifiers of the inputs. So nobody has
to raise a version by hand. Date, computer, folder and licence are written down, but don't count.
"""
import ast, hashlib, importlib, importlib.metadata, inspect, json, os, platform, shutil, struct, subprocess, sys, tempfile, zlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

from names import REFERENCES, describe

HERE = Path(__file__).parent


class RecordError(Exception):
    """Something isn't what the recipe says."""


# --- Checksums ------------------------------------------------------------------------------

def checksum(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def identify(recipe):
    return hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()[:20]


def code_files(module):
    """The files of a module and of all modules in the package that it imports, and their tables."""
    todo, found = [module], set()
    while todo:
        path = HERE / f"{todo.pop()}.py"
        if path in found or not path.exists():
            continue
        found.add(path)
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ImportFrom):
                todo.append(node.module)
            elif isinstance(node, ast.Import):
                todo += [name.name for name in node.names]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 50:
                if node.value.endswith((".csv", ".html")) and (HERE / node.value).exists():
                    found.add(HERE / node.value)
    return sorted(found)


def code(module):
    return identify({path.name: checksum(path) for path in code_files(module)})


def rebuild(name, source):
    """A function from its text alone. So a recipe can't silently depend on the rest of a script."""
    space = {"np": np, "xr": xr}
    exec(source, space)
    return space[name]


def written_down(function):
    """How a recipe refers to a function: ours by name and code, somebody else's by its text."""
    name = function.__name__
    if getattr(importlib.import_module("wam2layers"), name, None) is function:
        return {"function": name, "code": code(function.__module__)}, function
    if function.__closure__ or name == "<lambda>":
        raise RecordError("a function in a recipe needs a name (def), and can't use variables from around it")
    source = inspect.getsource(function)
    return {"function": name, "source": source}, rebuild(name, source)


# --- Records --------------------------------------------------------------------------------

class Record:
    def __init__(self, library, recipe, about=None, call=None, path=None):
        self.library, self.recipe, self.id = library, recipe, identify(recipe)
        self.about, self.call, self.path = about or {}, call, path
        self.value = None

    @property
    def parents(self):
        refs = [v["record"] for v in self.recipe.get("settings", {}).values() if isinstance(v, dict) and "record" in v]
        return [self.library.records[i] for i in refs]

    @property
    def parent(self):
        return self.parents[0]

    @property
    def data(self):
        """The value: from memory, from the shelf, or calculated now."""
        shelf = self.library.folder / self.id / "result.nc"
        if self.path:
            self.check()
            return xr.load_dataset(self.path)["part"] if self.recipe.get("array") else str(self.path)
        if self.value is None:
            if shelf.exists():
                self.value = xr.load_dataset(shelf)
            else:
                function, settings = self.call
                self.value = function(**{k: v.data if isinstance(v, Record) else v for k, v in settings.items()})
        return self.value

    def check(self):
        """Do the files still have the checksums in the recipe?"""
        folder = self.path if self.path.is_dir() else self.path.parent
        for name, expected in self.recipe["files"].items():
            if not (folder / name).exists() or checksum(folder / name) != expected:
                raise RecordError(f"{name} is not the file in the recipe: missing or changed")

    def keep(self):
        """Put the result on the shelf. The folder gets its name when it is complete."""
        goal = self.library.folder / self.id
        if not goal.exists():
            data = self.data
            if not isinstance(data, xr.Dataset):
                raise RecordError(f"{self.recipe['function']} doesn't give a dataset; use save for figures and pages")
            temporary = Path(tempfile.mkdtemp(dir=self.library.folder))
            self.write(data, temporary)
            os.replace(temporary, goal)
        return goal

    def write(self, data, folder):
        data = describe(data)
        self.about = {
            "computed_at": datetime.now(timezone.utc).isoformat(),
            "computed_with": {"python": platform.python_version(), "machine": platform.machine()}
            | {name: importlib.metadata.version(name) for name in ("numpy", "scipy", "xarray")},
            "numbers": {k: {"sum": float(v.sum()), "largest": float(abs(v).max())} for k, v in data.data_vars.items()},
        }
        data.attrs = {"Conventions": "CF-1.12", "record": self.id, "computed_at": self.about["computed_at"],
                      "references": "; ".join(REFERENCES), "recipe": json.dumps(self.story())}
        data.to_netcdf(folder / "result.nc", encoding={k: {"zlib": True, "complevel": 1} for k in data.data_vars})
        (folder / "recipe.json").write_text(json.dumps(self.story(), indent=1))

    def story(self):
        """The recipes of this record and of everything before it."""
        records, todo = {}, [self]
        while todo:
            one = todo.pop()
            if one.id not in records:
                records[one.id] = {"recipe": one.recipe, "about": one.about}
                todo += one.parents
        return {"record": self.id, "records": records}

    def save(self, path):
        """A figure (png) or a page (html), with the whole recipe inside."""
        for parent in self.parents:
            if isinstance(parent.data, xr.Dataset) and "tagged" in parent.data:
                parent.about = json.loads((parent.keep() / "recipe.json").read_text())["records"][parent.id]["about"]
        text = json.dumps(self.story())
        if Path(path).suffix == ".png":
            self.data.savefig(path, metadata={"recipe": text})
        else:
            Path(path).write_text(self.data + f'\n<script type="application/json" id="recipe">{text.replace("<", chr(92) + "u003c")}</script>\n')
        return path

    def deposit(self, folder, inputs="copy"):
        """A folder for an archive: result, recipe, code, and the inputs or only their addresses."""
        shutil.copytree(self.keep(), folder)
        folder = Path(folder)
        for one in self.story()["records"]:
            record = self.library.records[one]
            if "code" in record.recipe:
                (folder / "code").mkdir(exist_ok=True)
                module = record.call[0].__module__
                for path in [*code_files(module), *code_files("wam2layers")]:
                    shutil.copy(path, folder / "code")
            if inputs == "copy" and record.path:
                record.check()
                (folder / "inputs" / one).mkdir(parents=True)
                source = record.path if record.path.is_dir() else record.path.parent
                for name in record.recipe["files"]:
                    shutil.copy(source / name, folder / "inputs" / one)
        (folder / "README.md").write_text(f"# Record {self.id}\n\n{cite(self.story())}\n\n"
            "`result.nc` opens with any netCDF reader. `recipe.json` says how it was made.\n"
            "Calculate it again: `python -m wam2layers repeat <this folder>`.\n")
        return folder


class Library:
    def __init__(self, folder):
        self.folder, self.records = Path(folder), {}
        self.folder.mkdir(parents=True, exist_ok=True)

    def add(self, record):
        return self.records.setdefault(record.id, record)

    def register(self, what, source, licence="not stated", **about):
        """Files or an array that somebody else made: checksums, origin and licence."""
        array = isinstance(what, xr.DataArray)
        if array:
            path = self.folder / "registered.nc"
            what.rename("part").to_netcdf(path)
            what = path.rename(self.folder / f"{checksum(path)[:20]}.nc")
        path = Path(what)
        if path.is_dir():
            files = [p for p in path.iterdir() if p.is_file()]
        else:  # a shapefile is several files with one name
            files = [p for p in path.parent.glob(path.stem + ".*")] if path.suffix == ".shp" else [path]
        recipe = {"files": {p.name: checksum(p) for p in sorted(files)}} | ({"array": True} if array else {})
        if not path.is_dir():
            recipe["main"] = path.name
        return self.add(Record(self, recipe, dict(source=source, licence=licence, **about), path=path))

    def run(self, function, *inputs, **settings):
        """Write down a call. It is calculated when somebody asks for the data."""
        words, function = written_down(function)
        call = inspect.signature(function).bind(*inputs, **settings)
        call.apply_defaults()
        settings, recipe = dict(call.arguments), {}
        for name, value in settings.items():
            if isinstance(value, Record):
                recipe[name] = {"record": value.id}
                self.add(value)
            elif callable(value):
                recipe[name], settings[name] = written_down(value)
            elif isinstance(value, float) and value.is_integer():
                recipe[name] = int(value)  # 3 and 3.0 are the same setting
            elif value is None or isinstance(value, (bool, int, float, str, list, tuple)):
                recipe[name] = json.loads(json.dumps(value))
            else:
                raise RecordError(f"nobody knows where `{name}` comes from: register it, or make it with run")
        return self.add(Record(self, words | {"settings": recipe}, call=(function, settings)))

    def open(self, path, inputs=None, trust=False):
        """The record in a box, a result, a figure or a page."""
        return self.read(story_in(path), inputs or [Path(path) / "inputs"], trust)

    def read(self, story, inputs, trust=False):
        """Make all records in a story again, with the functions that are installed here."""
        wam, made = importlib.import_module("wam2layers"), {}

        def function(words):
            if "source" not in words:
                return getattr(wam, words["function"])
            if not trust:
                raise RecordError(f"the recipe contains code of its own ({words['function']}); read it, then use --trust")
            return rebuild(words["function"], words["source"])

        def make(one):
            if one not in made:
                recipe, about = story["records"][one]["recipe"], story["records"][one]["about"]
                if "files" in recipe:
                    if identify(recipe) != one:
                        raise RecordError(f"the recipe of {one} was changed")
                    folders = [Path(i) / one for i in inputs] + [Path(i) for i in inputs]
                    first = next(iter(recipe["files"]))
                    folder = next((f for f in folders if (f / first).exists()), folders[0])
                    made[one] = Record(self, recipe, about, path=folder / recipe.get("main", ""))
                else:
                    settings = {k: v if not isinstance(v, dict) else make(v["record"]) if "record" in v else function(v)
                                for k, v in recipe["settings"].items()}
                    if "source" in recipe:
                        words, call = {k: recipe[k] for k in ("function", "source")}, function(recipe)
                        plain = {k: recipe["settings"][k] if not isinstance(v, Record) else {"record": v.id} for k, v in settings.items()}
                        made[one] = Record(self, words | {"settings": plain}, about, call=(call, settings))
                    else:
                        words = {"function": recipe["function"], "code": code(function(recipe).__module__)}
                        plain = {k: {"record": v.id} if isinstance(v, Record) else recipe["settings"][k] for k, v in settings.items()}
                        made[one] = Record(self, words | {"settings": plain}, about, call=(function(recipe), settings))
                made[one] = self.add(made[one])
            return made[one]

        return make(story["record"])

    def cite(self, path):
        return cite(story_in(path))


def story_in(path):
    """The recipe in a box, a netCDF file, a png or a page."""
    path = Path(path)
    if path.is_dir():
        return json.loads((path / "recipe.json").read_text())
    if path.suffix == ".nc":
        with xr.open_dataset(path) as data:
            return json.loads(data.attrs["recipe"])
    data = path.read_bytes()
    if path.suffix == ".html":
        text = data.decode()
        return json.loads(text[text.rindex('id="recipe">') + 12:text.rindex("</script>")])
    at = 8  # png: length, kind, content, checksum
    while at < len(data):
        size, kind = struct.unpack(">I4s", data[at:at + 8])
        content = data[at + 8:at + 8 + size]
        if kind in (b"tEXt", b"zTXt", b"iTXt") and content.startswith(b"recipe\0"):
            content = content[7:]
            if kind == b"iTXt":
                packed, content = content[0], content[2:].split(b"\0", 2)[2]
            else:
                packed, content = kind == b"zTXt", content[1:] if kind == b"zTXt" else content
            return json.loads(zlib.decompress(content) if packed else content)
        at += 12 + size
    raise RecordError(f"{path.name} has no recipe inside")


def cite(story):
    """Methods and references, from the recipe."""
    records = story["records"].values()
    lines = [f"Record {story['record']}. Made with:"]
    for one in records:
        recipe, about = one["recipe"], one["about"]
        if "function" in recipe:
            settings = {k: v if not isinstance(v, dict) else v.get("record", v.get("function")) for k, v in recipe["settings"].items()}
            lines.append(f"- {recipe['function']}: " + ", ".join(f"{k} = {v}" for k, v in settings.items() if v is not None))
        else:
            lines.append(f"- data from {about['source']}, licence: {about['licence']}, {len(recipe['files'])} files")
    return "\n".join(lines + ["References: " + "; ".join(REFERENCES)])


# --- Doing it again ----------------------------------------------------------------------------

def repeat(path, to=None, inputs=None, trust=False):
    """Calculate a record again, and compare. True if it is the same within 1e-6 of the largest value.
    Always with an empty library: a result from the shelf would hide that an input has changed."""
    path, story = Path(path), story_in(path)
    if trust and path.is_dir() and HERE != (path / "code").resolve():
        command = [sys.executable, "-m", "wam2layers", "repeat", path.resolve(), "--trust"]
        command += ["--to", Path(to).resolve()] if to else []
        command += ["--inputs", Path(inputs).resolve()] if inputs else []
        here = {**os.environ, "PYTHONPATH": str((path / "code").resolve()), "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run([str(c) for c in command], env=here).returncode == 0
    with tempfile.TemporaryDirectory() as empty:
        wanted, record = story["record"], Library(empty).open(path, [inputs] if inputs else None, trust)
        while "numbers" not in story["records"][wanted]["about"]:  # a figure: repeat what it shows
            wanted, record = next((r["record"], record.library.records[p.id]) for r, p in zip(
                [v for v in story["records"][wanted]["recipe"]["settings"].values() if isinstance(v, dict) and "record" in v], record.parents))
        shelf = record.keep()
        if to:
            shutil.copytree(shelf, to)
        new, worst = xr.load_dataset(shelf / "result.nc"), 0
        if path.is_dir():
            old = xr.load_dataset(path / "result.nc")
            for name in old.data_vars:
                off = float(abs(new[name] - old[name]).max()) / max(float(abs(old[name]).max()), 1e-30)
                print(f"{name:12} differs {off:.1e} of its largest value")
                worst = max(worst, off)
        else:  # only the sums are in the recipe
            for name, old in story["records"][wanted]["about"]["numbers"].items():
                off = abs(float(new[name].sum()) - old["sum"]) / max(abs(old["sum"]), 1e-30)
                print(f"{name:12} sum differs {off:.1e}")
                worst = max(worst, off)
        print("same code" if record.id == wanted else "OTHER code than in the recipe", "- same numbers" if worst < 1e-6 else "- OTHER numbers")
        return worst < 1e-6


def main():
    import argparse
    parser = argparse.ArgumentParser(prog="wam2layers")
    parser.add_argument("what", choices=["repeat", "cite"])
    parser.add_argument("path")
    for name in ("--to", "--inputs"):
        parser.add_argument(name)
    parser.add_argument("--trust", action="store_true", help="run the code that is in the box")
    args = parser.parse_args()
    try:
        if args.what == "cite":
            print(cite(story_in(args.path)))
        elif not repeat(args.path, args.to, args.inputs, args.trust):
            sys.exit(1)
    except RecordError as error:
        sys.exit(f"error: {error}")
