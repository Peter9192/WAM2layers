"""A film of tagged water: every step, and in every step each process by its name.

    flow = wam.Flow(forcing, keep=True)
    film = record(flow, rain=tag)                              # plays backward in time
    film.at("15:00").cell(latitude=50, longitude=6).explain()  # the bookkeeping of a cell
    film.drops(1000).found                                     # the same story, told by drops
    page({"mixing 3": film}, save="film.html")                 # see page/

A film keeps everything in memory, about 0.6 MB per step for 41 x 41 cells. For larger
areas, `overview` keeps a frame every few hours, and doesn't look inside the steps.
"""

import inspect
from dataclasses import dataclass

import numpy as np

from .. import moves as core
from ..flow import PLACES, tagged
from ..moves import PROCESSES, changes, ratio
from .page import page

__all__ = ["Drops", "Film", "Frame", "overview", "page", "record"]

# Where the code of a process starts and stops in make_moves. Film.code fails if the core
# changes so much that these lines are gone, and so does a test.
WIND = ("on, back = np.maximum(rest", "        if axis == SOUTH")
CODE = {
    "wind east-west": WIND,
    "wind north-south": WIND,
    "exchange": ("need = after - before", "    swap = mixing"),
    "mixing": ("swap = mixing", "    up, down ="),
    "rain": ("held = np.minimum", "    evaporates = "),
    "evaporation": ("evaporates = np.zeros", "    give, take ="),
    "edge": ("if axis == SOUTH or not wraps", "            next_gives"),
    "unexplained": ("rest = after - before", "    return Moves("),
}


def code(process):
    """The lines of moves.make_moves that work out how much a process moves."""
    start, stop = CODE[process]
    text = inspect.getsource(core.make_moves)
    first = text.index(start)
    first = text.rindex("\n", 0, first) + 1
    return inspect.cleandoc("\n" + text[first : text.index(stop, first)])


@dataclass
class Film:
    """Tagged water in kg m-2, in the order in which the film plays.

    states [frame + 1, layer, latitude, longitude]; the changes have one frame less.
    Frame k goes from times[k] to times[k + 1]; for tagged rain that is back in time.
    """

    flow: object
    tag: np.ndarray  # [time, latitude, longitude]
    backward: bool
    times: np.ndarray
    states: np.ndarray
    parts: dict  # process: change in each step

    @property
    def before(self):
        return self.states[:-1]

    @property
    def after(self):
        return self.states[1:]

    @property
    def processes(self):
        return list(self.parts)

    def change(self, process):
        """What a process adds to the tagged water in each cell, in each step."""
        return self.parts[process]

    @property
    def found(self):
        """Where the tagged rain evaporated (or tagged evaporation rained), in kg."""
        ends = "evaporation" if self.backward else "rain"
        return -self.parts[ends].sum((0, 1)) * self.flow.area

    @property
    def total(self):
        """All water that was tagged, in kg."""
        starts = "rain" if self.backward else "evaporation"
        return float((self.parts[starts].sum((0, 1)) * self.flow.area).sum())

    def at(self, time):
        """The step that starts at a time, such as "15:00" or "2022-08-31T15:00"."""
        names = [str(t)[:16] for t in self.times]
        hits = [k for k, name in enumerate(names[:-1]) if name.endswith(time)]
        if not hits:
            raise ValueError(f"No step starts at {time}; the first are {names[:3]}")
        return Frame(self, hits[0])

    def drops(self, number, seed=0):
        """The same story, told by about `number` drops that move or stay by chance."""
        return follow_drops(self, number, seed)


@dataclass
class Frame:
    film: Film
    step: int
    layer: int | None = None
    row: int | None = None
    column: int | None = None

    def cell(self, latitude, longitude, layer=0):
        """The cell that has this place in it, in one layer; 0 is at the ground."""
        grid = self.film.flow.forcing
        row = int(abs(grid.latitude.values - latitude).argmin())
        column = int(abs(grid.longitude.values - longitude).argmin())
        return Frame(self.film, self.step, layer, row, column)

    def explain(self, lines=True):
        """The bookkeeping of the cell: what it had, what each process did, what it has."""
        if self.row is None:
            raise ValueError("Choose a cell first: film.at(...).cell(latitude, longitude)")
        film, k = self.film, self.step
        at = k, self.layer, self.row, self.column
        grid = film.flow.forcing
        place = f"{grid.latitude.values[self.row]:g} N, {grid.longitude.values[self.column]:g} E"
        start, stop = (str(t)[:16] for t in film.times[k : k + 2])
        out = [f"Tagged water at {place}, layer {self.layer}, from {start} to {stop}, in kg m-2"]
        out.append(f"  {'it had':17} {film.before[at]:9.5f}")
        for name in film.processes:
            equation, words = PROCESSES[name]
            out.append(f"  {name:17} {film.change(name)[at] + 0:+9.5f}  {equation:34} {words}")
        out.append(f"  {'it has':17} {film.after[at]:9.5f}")
        if lines:
            out += ["", "The code of each process, from moves.make_moves:"]
            for start, stop in dict.fromkeys(CODE.values()):
                names = [n for n, c in CODE.items() if c == (start, stop)]
                out += [f"\n--- {', '.join(names)}", code(names[0])]
        return "\n".join(out)


def one_tag(flow, rain, evaporation):
    if (rain is None) == (evaporation is None):
        raise ValueError("Film either tagged rain (goes back) or evaporation (forward)")
    tag, names = tagged(evaporation if rain is None else rain, flow.forcing.rain, most=1)
    if names is not None:
        raise ValueError("A film has one tag")
    return tag, rain is not None


def step_times(flow, i, steps):
    """The times at the start of each step in interval i, and at its end."""
    start, end = flow.forcing.time.values[i : i + 2]
    return [start + (end - start) * j / steps for j in range(steps)] + [end]


def record(flow, rain=None, evaporation=None):
    """Film tagged rain on its way back, or tagged evaporation on its way forward."""
    tag, backward = one_tag(flow, rain, evaporation)
    order = range(len(flow.seconds))
    shape = flow.forcing.water.shape[1:]
    share = np.zeros((*shape, 1))  # the tagged part of the water
    states, times, parts = [np.zeros(shape)], [], {name: [] for name in PROCESSES}
    area = flow.area
    for i in reversed(order) if backward else order:
        steps, here = flow.moves(i), tag[i + 1]
        marks = step_times(flow, i, len(steps))
        if backward:
            steps, marks = steps[::-1], marks[::-1]
        times += marks if not times else marks[1:]
        for m in steps:
            books = {name: np.zeros((*shape[1:], 1)) for name in PLACES}
            if backward:
                later, share = share, core.backward(m, share, here, books)
                change = changes(m.reverse, later)
                # What leaves through the ground when the film plays backward evaporated there
                change["evaporation"] = change.pop("rain")
                change["rain"] = m.rain[..., None] * here
                rest = m.vanished[..., None] * share - m.appeared[..., None] * later
                kg = m.before[..., None] * share
            else:
                kg = core.forward(m, states[-1][..., None] * area[..., None], here, books)
                change = changes(m, ratio(states[-1] * area, m.kept)[..., None])
                change["evaporation"] = m.evaporation[..., None] * here
                rest = 0 * kg  # what vanishes leaves its tag behind
            change["unexplained"] = rest
            for name, list_ in parts.items():
                list_.append(change[name][..., 0] / area)
            states.append(kg[..., 0] / area)
    parts = {name: np.array(x) for name, x in parts.items()}
    return Film(flow, tag[..., 0], backward, np.array(times), np.array(states), parts)


@dataclass
class Drops:
    """found [latitude, longitude] in kg, and the path of every drop.

    path [frame + 1, drop]: the number of its cell in [layer, latitude, longitude], or -1.
    weight has the same shape: how much a drop stands for, compared with its start. end:
    the place where it left, or "in_air".
    """

    found: np.ndarray
    path: np.ndarray
    weight: np.ndarray
    end: np.ndarray

    def sample(self, number, seed=0):
        """Some of the drops, each with the same chance to be taken."""
        count = self.path.shape[1]
        some = np.random.default_rng(seed).choice(count, min(number, count), replace=False)
        return Drops(self.found, self.path[:, some], self.weight[:, some], self.end[some])


def follow_drops(film, number, seed=0):
    """Follow drops with the chances that the moves give.

    A step takes a drop from its cell through one of the ways out, each with a chance equal to
    its part of the water. Many drops together give the film again, except for noise.
    Backward, a drop gets heavier where water vanished from the data: the tag stays, on
    less water.
    """
    flow, backward = film.flow, film.backward
    random = np.random.default_rng(seed)
    shape = flow.forcing.water.shape[1:]
    cells = np.arange(np.prod(shape)).reshape(shape)
    at, weight, name = np.zeros(0, int), np.zeros(0), np.zeros(0, int)
    paths, ends, count = [(name, at, weight)], [], 0
    found = np.zeros(shape[1:])
    order = range(len(flow.seconds))
    for i in reversed(order) if backward else order:
        steps = flow.moves(i)
        for m in reversed(steps) if backward else steps:
            play = m.reverse if backward else m  # the water in the order of the film
            ways = [(play.rain, None), (play.edge_out, None)]
            ways.append((play.vanished if backward else 0 * play.vanished, None))
            for axis, on, back in play.between.values():
                ways.append((on, np.roll(cells, -1, axis)))
                ways.append((np.roll(back, 1, axis), np.roll(cells, 1, axis)))
            # Forward, water that vanishes leaves its tag behind on the rest
            whole = play.before if backward else play.kept
            chances = np.cumsum([kg.ravel()[at] for kg, _ in ways], axis=0)
            pick = (random.random(len(at)) * whole.ravel()[at] >= chances).sum(0)
            np.add.at(found.ravel(), at[pick == 0] % found.size, weight[pick == 0])
            for way, place in enumerate(("found", "edge", "unexplained")):
                ends += [(name[pick == way], place)]
            for way, (_, goal) in enumerate(ways):
                if goal is not None:
                    at = np.where(pick == way, goal.ravel()[at], at)
            stays = pick > 2
            at, weight, name = at[stays], weight[stays], name[stays]

            new = play.evaporation * film.tag[i + 1]
            if new.any():
                born = random.poisson(number * new / film.total).ravel()
                fresh = np.repeat(cells.ravel(), born)
                at = np.append(at, fresh)
                weight = np.append(weight, np.ones(len(fresh)))
                name = np.append(name, np.arange(count, count + len(fresh)))
                count += len(fresh)
            if backward:
                weight = weight * ratio(m.before, m.kept).ravel()[at]
            paths.append((name, at, weight))
    path = np.full((len(paths), count), -1, "int32")
    heavy = np.zeros((len(paths), count), "float32")
    for k, (name, at, weight) in enumerate(paths):
        path[k, name], heavy[k, name] = at, weight
    end = np.full(count, "in_air", dtype="U11")
    for name, place in ends:
        end[name] = place
    return Drops(found * film.total / number, path, heavy, end)


def overview(flow, rain, every=3):
    """Tagged rain on its way back, with a frame every so many intervals of the data.

    Returns the times, the tagged water in the air [frame, latitude, longitude], the
    evaporation found so far [same], both in kg m-2, and where all of it is by then: a
    list of dicts, as parts of all tagged rain.
    """
    tag, _ = one_tag(flow, rain, None)
    shape = flow.forcing.water.shape[1:]
    chance = np.zeros((*shape, 1))
    books = {name: np.zeros((*shape[1:], 1)) for name in PLACES if name != "in_air"}
    n, area = len(flow.seconds), flow.area
    times, air, found, sums = [], [], [], []
    for i in reversed(range(n)):
        if (n - 1 - i) % every == 0:
            keep_frame(flow, i + 1, chance, books, times, air, found, sums)
        for m in reversed(flow.moves(i)):
            chance = core.backward(m, chance, tag[i + 1], books)
    keep_frame(flow, 0, chance, books, times, air, found, sums)
    total = float(books["tagged"].sum())
    sums = [{name: kg / total for name, kg in now.items()} for now in sums]
    return np.array(times), np.array(air) / area, np.array(found) / area, sums


def keep_frame(flow, i, chance, books, times, air, found, sums):
    water = flow.forcing.water.values[i].astype(float) * flow.area
    kg = (water * chance[..., 0]).sum(0)
    times.append(flow.forcing.time.values[i])
    air.append(kg.astype("float32"))
    found.append(books["found"][..., 0].astype("float32"))
    now = {name: float(book.sum()) for name, book in books.items()}
    now["unexplained"] = now.pop("appeared") - now.pop("vanished")
    sums.append(now | {"in_air": float(kg.sum())})
