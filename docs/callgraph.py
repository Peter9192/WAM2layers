"""Draw which functions of WAM2layers call which, from the source code.

Used by how_it_works.md when the documentation is built, so the graph follows the code.
It reads the code with `ast` and doesn't run it. A call is recognised if it names a
function or class of the package: directly, through `self`, through an imported module
(`era5.fetch`), by a method name that only one class has (`self.data.forcing`), or
through a table of modules (`module = DATASETS[name]; module.fetch(...)`): then the
call goes to each imported module that has a function of that name. A call through a
table of functions (`SOLVERS[scheme](...)`) goes to each function in the table. Calls
to other packages are left out.
"""

import ast
from collections import defaultdict
from pathlib import Path

PACKAGE = Path(__file__).parent.parent / "src" / "wam2layers"


def index_package(root=PACKAGE):
    """Return the functions and methods of the package, and what each one calls.

    Keys are "module:name" or "module:Class.name"; module is the path below the package,
    such as "tracking/core".
    """
    calls, imports, defined = {}, defaultdict(dict), defaultdict(set)
    trees = {}
    for path in sorted(root.rglob("*.py")):
        module = str(path.relative_to(root).with_suffix(""))
        tree = ast.parse(path.read_text())
        trees[module] = tree
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith(
                "wam2layers"
            ):
                source = node.module.removeprefix("wam2layers").strip(".")
                for alias in node.names:
                    target = f"{source}/{alias.name}" if source else alias.name
                    # a module (from wam2layers.preprocessing import era5) or a name
                    if (root / f"{target}.py").exists():
                        imports[module][alias.asname or alias.name] = ("module", target)
                    elif (root / target / "__init__.py").exists():  # a package
                        imports[module][alias.asname or alias.name] = (
                            "module",
                            f"{target}/__init__",
                        )
                    else:  # a name, maybe from the __init__ of a package
                        where = source.replace(".", "/")
                        if (root / where / "__init__.py").exists():
                            where = f"{where}/__init__"
                        imports[module][alias.asname or alias.name] = (
                            "name",
                            where,
                            alias.name,
                        )
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                defined[module].add(node.name)

    # Tables of functions, such as SOLVERS = {"upwind": horizontal_advection, ...}:
    # "module:NAME" -> the names of the functions in it (also through partial)
    tables = {}
    for module, tree in trees.items():
        for node in tree.body:
            if (
                isinstance(node, ast.Assign)
                and isinstance(node.targets[0], ast.Name)
                and isinstance(node.value, ast.Dict)
            ):
                names = [
                    n.id
                    for value in node.value.values + node.value.keys
                    if value is not None
                    for n in ast.walk(value)
                    if isinstance(n, ast.Name)
                ]
                tables[f"{module}:{node.targets[0].id}"] = (module, names)

    methods = defaultdict(list)  # method name -> keys
    for module, tree in trees.items():
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        methods[item.name].append(f"{module}:{node.name}.{item.name}")

    def resolve(module, cls, func):
        """Return the keys of the functions that a call refers to."""
        if isinstance(func, ast.Name):
            name = func.id
            if name in defined[module]:
                return [f"{module}:{name}"]
            if name in imports[module] and imports[module][name][0] == "name":
                _, source, original = imports[module][name]
                return [f"{source}:{original}"]
        if isinstance(func, ast.Subscript) and isinstance(func.value, ast.Name):
            table = func.value.id  # a call through a table of functions
            key = f"{module}:{table}"
            if table in imports[module] and imports[module][table][0] == "name":
                _, source, original = imports[module][table]
                key = f"{source}:{original}"
            if key in tables:
                where, names = tables[key]
                return [k for n in names for k in resolve(where, None, ast.Name(n))]
        if isinstance(func, ast.Attribute):
            value, name = func.value, func.attr
            if isinstance(value, ast.Name) and value.id == "self" and cls:
                key = f"{module}:{cls}.{name}"
                return [key] if key in calls else []
            if isinstance(value, ast.Name) and value.id in imports[module]:
                kind, *target = imports[module][value.id]
                if kind == "module":
                    # a name that the __init__ of a package imports from elsewhere
                    reexport = imports[target[0]].get(name)
                    if name not in defined[target[0]] and reexport:
                        return [f"{reexport[1]}:{reexport[2]}"]
                    return [f"{target[0]}:{name}"]
                return [f"{target[0]}:{target[1]}.{name}"]  # a classmethod
            if len(methods[name]) == 1 and not name.startswith("__"):
                return methods[name]
            # a method that several classes have: the one whose class is named like
            # the variable or attribute (atmosphere.at, self.forcing.during)
            receiver = value.id if isinstance(value, ast.Name) else None
            if isinstance(value, ast.Attribute):
                receiver = value.attr
            if receiver:
                like = [
                    k
                    for k in methods[name]
                    if k.split(":")[1].split(".")[0].lower().startswith(receiver)
                ]
                if len(like) == 1:
                    return like
                # maybe a module from a table (module = DATASETS[name])
                modules = [t[1] for t in imports[module].values() if t[0] == "module"]
                return [f"{m}:{name}" for m in modules if name in defined[m]]
        return []

    def collect(module, cls, node):
        return [child.func for child in ast.walk(node) if isinstance(child, ast.Call)]

    # first all keys, then the calls, so that calls through self can be checked
    pending = []
    for module, tree in trees.items():
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                calls[f"{module}:{node.name}"] = []
                pending.append((module, None, node))
            if isinstance(node, ast.ClassDef):
                init = [f"{module}:{node.name}.__init__"]
                has_init = any(
                    isinstance(item, ast.FunctionDef) and item.name == "__init__"
                    for item in node.body
                )
                calls[f"{module}:{node.name}"] = init if has_init else []
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        calls[f"{module}:{node.name}.{item.name}"] = []
                        pending.append((module, node.name, item))
    for module, cls, node in pending:
        key = f"{module}:{cls}.{node.name}" if cls else f"{module}:{node.name}"
        found = [
            k for func in collect(module, cls, node) for k in resolve(module, cls, func)
        ]
        calls[key] = list(dict.fromkeys(k for k in found if k in calls and k != key))

    # A class and its __init__ are one box: calling the class runs __init__
    for key in [k for k in calls if k.endswith(".__init__")]:
        cls_key = key.removesuffix(".__init__")
        calls[cls_key] = calls.pop(key)
        for callees in calls.values():
            callees[:] = dict.fromkeys(cls_key if c == key else c for c in callees)
    return calls


def reachable(calls, start, depth=4, skip=()):
    """Return the edges that can be reached from start, to at most this depth."""
    edges, seen, frontier = [], {start}, [start]
    for _ in range(depth):
        new = []
        for caller in frontier:
            for callee in calls.get(caller, []):
                if any(s in callee for s in skip):
                    continue
                edges.append((caller, callee))
                if callee not in seen:
                    seen.add(callee)
                    new.append(callee)
        frontier = new
    return edges


def mermaid(edges, direction="LR"):
    """Return a Mermaid flowchart of these edges, with a box per module."""
    nodes = {key for edge in edges for key in edge}
    ids = {key: f"n{i}" for i, key in enumerate(sorted(nodes))}
    by_module = defaultdict(list)
    for key in sorted(nodes):
        module, name = key.split(":")
        by_module[module].append(key)
    lines = [f"flowchart {direction}"]
    for module, keys in by_module.items():
        label = f"{module}.py" if module != "__init__" else "wam2layers/__init__.py"
        lines.append(f'  subgraph {module.replace("/", "_")}["{label}"]')
        for key in keys:
            name = key.split(":")[1].replace(".__init__", "")
            lines.append(f'    {ids[key]}["{name}"]')
        lines.append("  end")
    lines += [f"  {ids[a]} --> {ids[b]}" for a, b in edges]
    return "\n".join(lines)


def show(start, depth=4, skip=(), direction="LR"):
    """Display the call graph from start in a notebook cell, as a Mermaid diagram."""
    from IPython.display import Markdown

    graph = mermaid(reachable(index_package(), start, depth, skip), direction)
    return Markdown(f"```{{mermaid}}\n{graph}\n```")


def module_edges(calls, skip=()):
    """Return which module calls which, from the calls between their functions."""
    edges = set()
    for caller, callees in calls.items():
        for callee in callees:
            a, b = caller.split(":")[0], callee.split(":")[0]
            if a != b and not any(s in a or s in b for s in skip):
                edges.add((a, b))
    return sorted(edges)


def show_modules(skip=(), direction="LR"):
    """Display which module calls which, with a box per package."""
    from IPython.display import Markdown

    edges = module_edges(index_package(), skip)
    nodes = sorted({m for edge in edges for m in edge})
    ids = {m: f"m{i}" for i, m in enumerate(nodes)}
    packages = defaultdict(list)
    for m in nodes:
        packages[m.rsplit("/", 1)[0] if "/" in m else ""].append(m)
    lines = [f"flowchart {direction}"]
    for package, members in packages.items():
        if package:
            lines.append(f'  subgraph {package.replace("/", "_")}_pkg["{package}/"]')
        for m in members:
            name = m.rsplit("/", 1)[-1].replace("__init__", f"{package}/__init__")
            lines.append(f'    {ids[m]}["{name}"]')
        if package:
            lines.append("  end")
    lines += [f"  {ids[a]} --> {ids[b]}" for a, b in edges]
    graph = "\n".join(lines)
    return Markdown(f"```{{mermaid}}\n{graph}\n```")


def show_packages(skip=(), direction="LR"):
    """Display which package calls which: one box per package or top-level module."""
    from IPython.display import Markdown

    def package(module):
        return module.split("/")[0]

    edges = sorted(
        {
            (package(a), package(b))
            for a, b in module_edges(index_package(), skip)
            if package(a) != package(b)
        }
    )
    lines = [f"flowchart {direction}"]
    lines += [f"  {a}[{a}] --> {b}[{b}]" for a, b in edges]
    graph = "\n".join(lines)
    return Markdown(f"```{{mermaid}}\n{graph}\n```")
