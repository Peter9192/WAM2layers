"""How sure are we? One question, run many times over everything that we assumed.

    assumptions = Assumptions(
        mixing=Assume(3, between=(0, 10), because="..."),
        layers=..., longest_step=..., unexplained=..., cells=...,
    )
    answer = ask(atmosphere, rain=rain, assume=assumptions)
    print(answer)                      # a range for each number, and which assumption matters
    answer.share(land)                 # a range for a part of the map
    answer.figure().savefig("doubt.png")

`ask` runs the values themselves, and every combination of the two ends of each range:
changing one assumption at a time misses what they do together. The doubts that have
nothing to do with these choices are added to the ends of the range instead:

- cells: the grid smears the tag. With cells of half the size, half of that is gone (the
  scheme is of first order). So the way to very small cells is twice the change that we
  see. We take three times, because twice wasn't enough in 13% of 108 made-up storms with
  a known truth; three times wasn't in 4%.
- longest_step: the largest change with shorter or longer steps.
- noise: errors in the weather, as large as the data themselves show.

A range is about *these* assumptions. It isn't a probability, and it can't contain what
nobody thought of: errors that all runs share, such as those in rain and in large winds.
"""

import hashlib
import inspect
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import xarray as xr

from ..flow import CODE, Flow, budget, misplaced
from ..flow import budget as budget_in_kg
from ..forcing import described, made_up, to_layers
from ..moves import carry, ratio

SMEARING, MARGIN = 2, 3  # times the change with half cells: by theory, and in the range
DRAWS = 3  # noise is random, so try it a few times; the largest change counts
CANNOT_SHOW = (
    "All runs share the same rain, large-scale winds and equations. Only a weather model "
    "that tags its own water could show whether those are right."
)


# --- Other physics, or other data: a Flow that changes what the core sees -------------


class Doubted(Flow):
    """A Flow on finer or coarser cells, and with errors added to the weather.

    Arguments:
        cells: 2 divides each cell in 2 x 2; 0.5 joins blocks of 2 x 2 cells. Water and
            the flux through each side stay the same. Finer cells know nothing new about
            the weather: they only smear the tag less.
        noise: 1 adds errors as large as the part of the weather that has no explanation,
            once to the water and once to the winds; 0.5 half of that. The errors are the
            unexplained water of other hours, in random order and with random signs.
    """

    def __init__(self, forcing, mixing=3, longest_step=600, cells=1, noise=0, seed=1):
        self.whole, self.cells, self.noise = Flow(forcing), cells, 0
        self._last = []
        super().__init__(self._other_cells(), mixing, longest_step)
        self.settings |= dict(cells=cells, noise=noise)
        if noise:
            self._make_noise(noise, seed)

    def _other_cells(self):
        """The forcing on the new cells. Its winds aren't used: see _at."""
        old, k = self.whole.forcing, round(max(self.cells, 1 / self.cells))
        if k == 1:
            return old
        lat, lon = old.latitude.values.astype(float), old.longitude.values.astype(float)
        if self.whole.wraps or abs(np.diff(lat, 2)).max(initial=0) > 1e-3:
            raise ValueError("Other cells need evenly spaced rows, and not a whole globe")
        dlat, dlon = lat[1] - lat[0], lon[1] - lon[0]
        if self.cells > 1:
            part = (np.arange(k) + 0.5) / k - 0.5
            lat = (lat[:, None] + part * dlat).ravel()
            lon = (lon[:, None] + part * dlon).ravel()
            new = {n: old[n].values.repeat(k, -1).repeat(k, -2) for n in ("water", *FLAT)}
        else:
            lat, lon = lat[: len(lat) // k * k], lon[: len(lon) // k * k]
            area = self.whole.area
            kg = {n: self._blocks(old[n].values * area) for n in ("water", *FLAT)}
            area = self._blocks(area * np.ones(len(old.longitude)))
            new = {n: (x / area).astype("float32") for n, x in kg.items()}
            lat, lon = (x.reshape(-1, k).mean(1) for x in (lat, lon))
        dims = old.water.dims
        calm = np.broadcast_to(np.float32(0), new["water"].shape)
        new = {n: (dims if x.ndim == 4 else FLAT_DIMS, x) for n, x in new.items()}
        new |= {n: (dims, calm) for n in ("east", "north")}
        return described(xr.Dataset(new, dict(time=old.time, latitude=lat, longitude=lon)))

    def _blocks(self, kg):
        """The sum over blocks of k x k cells; what doesn't fill a block is left out."""
        k = round(1 / self.cells)
        m, n = (size // k for size in kg.shape[-2:])
        kg = kg[..., : m * k, : n * k]
        return kg.reshape(*kg.shape[:-2], m, k, n, k).sum((-3, -1))

    def _at(self, i):
        water, east, south = self.whole._at(i)
        k = round(max(self.cells, 1 / self.cells))
        if self.cells > 1:
            # Between two opposite sides the flux changes in proportion to the area. So
            # each small cell gets its fair part of what the large one gains or loses.
            large = self.whole.area[:, 0].repeat(k)
            rows = (self.area[:, 0] * k / large).reshape(-1, k)
            east = between_sides(east, np.full((east.shape[-1] - 1, k), 1 / k))
            east = east.repeat(k, -2) * rows.ravel()[:, None]
            south = between_sides(south.swapaxes(-1, -2), rows).swapaxes(-1, -2)
            south = south.repeat(k, -1) / k
            water = self.forcing.water.values[i].astype(float) * self.area
        elif self.cells < 1:
            m, n = self.forcing.sizes["latitude"], self.forcing.sizes["longitude"]
            east = east[:, : m * k, : n * k + 1 : k]
            east = east.reshape(len(east), m, k, n + 1).sum(2)
            south = south[:, : m * k + 1 : k, : n * k]
            south = south.reshape(len(south), m + 1, n, k).sum(3)
            water = self._blocks(water)
        if self.noise:
            water, east, south = self._with_noise(i, water, east, south)
        return water, east, south

    def moves(self, i):
        """As in Flow, but without the steps of the interval before, which nobody needs.

        `track` still holds that list when it asks for the next one. One hour of Eiffel in
        eight layers can take 128 steps, and 5 GB; two such hours were too much.
        """
        self._last.clear()
        self._last = super().moves(i)
        return self._last

    def _make_noise(self, noise, seed):
        """Put the unexplained water of all intervals [kg/s per column] in a random order."""
        rest = np.empty((len(self.seconds), *self.forcing.rain.shape[1:]), "float32")
        now = self._at(0)
        for i, seconds in enumerate(self.seconds):
            later = self._at(i + 1)
            rest[i] = (later[0] - now[0]).sum(0) / seconds
            for k, axis in ((1, -1), (2, -2)):
                rest[i] += np.diff((now[k] + later[k]).sum(0) / 2, axis=axis)
            rain, up = (self.forcing[n].values[i + 1] for n in FLAT)
            rest[i] += (rain - up) * self.area
            now = later
        random, times = np.random.default_rng(seed), len(self.seconds) + 1
        self._rest_of = rest
        self._order = random.integers(len(rest), size=(2, times))
        self._sign = random.choice([-1, 1], size=(2, times)) * noise
        self.noise = noise

    def _with_noise(self, i, water, east, south):
        (a, b), (up, blow) = self._order[:, i], self._sign[:, i]
        seconds = self.seconds[min(i, len(self.seconds) - 1)]
        part = ratio(water, water.sum(0))  # each layer gets its part of the error
        # The error of an interval is the difference of two states, so each has 1 / sqrt(2)
        error = self._rest_of[a].astype(float) * up * seconds / np.sqrt(2)
        water = water * (1 + ratio(error, water.sum(0)).clip(-0.5, 0.5))
        to_east, to_south = winds_for(self._rest_of[b].astype(float) * blow)
        middle_x = (part[..., 1:] + part[..., :-1]) / 2
        middle_y = (part[:, 1:] + part[:, :-1]) / 2
        east, south = east.copy(), south.copy()
        east[..., 1:-1] += to_east * middle_x
        south[:, 1:-1] += to_south * middle_y
        return water, east, south


FLAT, FLAT_DIMS = ("rain", "evaporation"), ("time", "latitude", "longitude")


def between_sides(flux, parts):
    """The flux through new sides between the old ones, along the last axis.

    parts [cells, k]: how large each new cell is, as part of the old one.
    """
    passed = np.cumsum(parts, axis=1) - parts  # part of the old cell before the new side
    first, step = flux[..., :-1, None], np.diff(flux)[..., None]
    new = first + step * passed
    return np.concatenate([new.reshape(*flux.shape[:-1], -1), flux[..., -1:]], -1)


def winds_for(gain):
    """The smallest fluxes between the columns that give each column this gain [M, N].

    They are the slope of a potential; its curvature is the gain. Nothing crosses the outer
    sides, so the mean gain is left out. Solved with waves (a cosine transform), as if all
    cells were squares of the same size: good enough for the size of an error.
    """
    m, n = gain.shape
    mirrored = np.block([[gain, gain[:, ::-1]], [gain[::-1], gain[::-1, ::-1]]])
    waves = [2 * np.cos(np.pi * np.arange(2 * k) / k) - 2 for k in (m, n)]
    curvature = waves[0][:, None] + waves[1]
    curvature[0, 0] = np.inf  # leaves out the mean
    height = np.fft.ifft2(np.fft.fft2(mirrored) / curvature).real[:m, :n]
    return -np.diff(height, axis=1), -np.diff(height, axis=0)


class Spread:
    """The other rule for unexplained water: what appears is like the rest of its cell.

    That is what version 3 did backward: the origin of the rest is given to this water
    too, so nothing is called unexplained. It hides lasting errors in the data, and the
    two directions no longer agree. An engine, for backward tracking only.
    """

    __name__ = "spread"

    @staticmethod
    def backward(moves, chance, tag, books):
        explained = (moves.after - moves.appeared)[..., None]
        larger = ratio(chance * moves.after[..., None], explained)
        cells, ground, edge = carry(moves.reverse, larger, tag)
        books["found"] += ground
        books["edge"] += edge
        books["tagged"] += moves.rain.sum(0)[..., None] * tag
        # In a cell where all water appears, there is no rest to look like
        lost = np.where(explained > 0, 0, chance * moves.after[..., None])
        books["appeared"] += lost.sum(0)
        return ratio(cells, moves.before[..., None])

    @staticmethod
    def forward(moves, kg, tag, books):
        raise ValueError("The rule 'spread' only exists backward; use Assume('net', ...)")


RULES = {"net": None, "spread": Spread()}


def run(
    forcing, rain=None, evaporation=None, mixing=3, longest_step=600, unexplained="net",
    cells=1, noise=0, seed=1,
):  # fmt: skip
    """One run with one set of assumptions; the output is on the cells of the forcing.

    With coarser cells (cells < 1), the output keeps those coarse cells.
    """
    flow = Doubted(forcing, mixing, longest_step, cells, noise, seed)
    old = flow.whole
    tag = rain if evaporation is None else evaporation
    like = old.forcing.rain if evaporation is None else old.forcing.evaporation
    tag = (xr.DataArray(tag) * xr.ones_like(like)).transpose(*like.dims)
    k = round(max(cells, 1 / cells))
    if cells > 1:
        tag = tag.values.repeat(k, -1).repeat(k, -2)
    elif cells < 1:  # so that the same water is tagged
        water = like.fillna(0).values * old.area + 1e-12 * old.area
        tag = ratio(flow._blocks(water * tag.values), flow._blocks(water)).clip(0, 1)
    if cells != 1:
        tag = flow.forcing.rain.copy(data=tag)
    names = dict(rain=tag) if evaporation is None else dict(evaporation=tag)
    output = flow.track(**names, engine=RULES[unexplained])
    if cells > 1:
        kg = (output.drop_vars("area") * output.area).coarsen(latitude=k, longitude=k).sum()
        grid = {n: old.forcing[n] for n in ("latitude", "longitude")}
        area = xr.DataArray(old.area * np.ones(len(grid["longitude"])), grid)
        kg = kg.assign_coords(grid)
        output = (kg / area).assign_coords(area=area).assign_attrs(output.attrs)
    output.attrs |= dict(unexplained=unexplained, seed=seed)
    return output


# --- Assumptions, and an answer with a range --------------------------------------------


@dataclass(frozen=True)
class Assume:
    """A value, the two ends of its range, and the reason for both."""

    value: object
    between: tuple
    because: str

    def __post_init__(self):
        if self.between is None or len(self.between) != 2:
            raise ValueError("Give the two ends of the range: between=(low, high)")
        if not self.because.strip():
            raise ValueError("Give the reason for the value and its range: because='...'")

    @property
    def ends(self):
        return tuple(dict.fromkeys(self.between))  # one, if both are the same


class Assumptions(dict):
    """Everything that we assume. What changes the answer and is missing here is an error.

    Noise in the weather is optional: without it, the answer says that it wasn't tried.
    """

    NEEDED = ("mixing", "layers", "longest_step", "unexplained", "cells")
    ADDED = ("cells", "longest_step", "noise")  # to the range, not combined with others

    def __init__(self, **assumed):
        ours = [n for n in inspect.signature(Flow).parameters if n not in ("forcing", "keep")]
        ours += [n for n in inspect.signature(to_layers).parameters if n != "atmosphere"]
        if missing := sorted({*self.NEEDED, *ours} - set(assumed)):
            raise ValueError(f"What do you assume about {', '.join(missing)}?")
        if unknown := set(assumed) - {*self.NEEDED, *self.ADDED}:
            raise ValueError(f"This model has no {', '.join(sorted(unknown))}")
        if wrong := [n for n, a in assumed.items() if not isinstance(a, Assume)]:
            raise ValueError(f"Without a range and a reason: {', '.join(wrong)}")
        super().__init__(assumed)

    @property
    def values_alone(self):
        return {name: a.value for name, a in self.items()}

    def without_ranges(self, **values):
        """The same, as if we were sure; optionally of other values."""
        sure = self.values_alone | values
        why = "as if we were sure"
        return Assumptions(**{n: Assume(v, (v, v), why) for n, v in sure.items()})

    def combinations(self):
        """The values themselves, and then every combination of the ends."""
        names = [n for n in self if n not in self.ADDED]
        yield self.values_alone
        for ends in itertools.product(*(self[n].ends for n in names)):
            yield self.values_alone | dict(zip(names, ends))


@dataclass(frozen=True)
class Range:
    """What the answer lies between, given our assumptions. Deliberately not a number."""

    low: float
    central: float
    high: float

    def __str__(self):
        return f"{self.low:6.1%} to {self.high:6.1%}  (with our values: {self.central:.1%})"


@dataclass(frozen=True)
class Cause:
    """How much one assumption matters.

    moved: which part of the map moves, on average over all combinations of the others
    found: the largest change of the part that is found, from one end to the other
    """

    name: str
    moved: float
    found: float
    assumed: Assume

    def __str__(self):
        ends = ends_in_words(self.name, self.assumed)
        return (
            f"{self.name:13}{ends:14}{self.moved:6.1%} of the map moves, "
            f"found {100 * self.found:+5.1f} points. {self.assumed.because}"
        )


class Table(list):
    def __str__(self):
        return "\n".join(str(x) for x in self)


class Budget(dict):
    def __str__(self):
        return "\n".join(f"{name:12}{x}" for name, x in self.items())


class Answer:
    """All runs for one question, and what they have in common."""

    def __init__(self, assume, runner, untested=()):
        self.assume, self._runner, self.untested = assume, runner, list(untested)
        self.keys = []
        for key in assume.combinations():
            if key not in self.keys:
                self.keys.append(key)
        self.runs = [runner(key) for key in self.keys]
        self.central = self.runs[0]

    def _added(self, name, i=0):
        """Run i again with one of the doubts that are added.

        With the usual layers: many layers on fine cells would take hours.
        Returns the changed runs, and the one to compare them with.
        """
        usual = self.keys[i] | dict(layers=self.assume["layers"].value)
        ends = [{name: end} for end in self.assume[name].ends if end != usual[name]]
        if name == "noise":
            ends = [end | dict(seed=n) for end in ends for n in range(1, DRAWS + 1)]
        return [self._runner(usual | end) for end in ends], self._runner(usual)

    def measure(self, what):
        """The range of any number: what(output) -> float."""
        values = [what(run) for run in self.runs]
        low, high, central = min(values), max(values), values[0]
        for i in {0, values.index(low), values.index(high)}:
            others, whole = self._added("cells", i)
            for fine in others:
                further = values[i] + MARGIN * (what(fine) - what(whole))
                low, high = min(low, further), max(high, further)
        for name in ("longest_step", "noise"):
            others, usual = self._added(name) if name in self.assume else ([], None)
            change = max((abs(what(run) - what(usual)) for run in others), default=0)
            low, high = low - change, high + change
        return Range(low, central, high)

    def share(self, where=1, name="found"):
        """Part of the tagged water that is `found` (or another place) in a region."""
        if isinstance(where, xr.DataArray):
            where = where.values

        def part(run):
            kg = run[name] if name != "unexplained" else run.appeared - run.vanished
            kg = kg.sum("layer") if "layer" in kg.dims else kg
            return float((kg * run.area * where).sum() / budget(run).tagged)

        a = self.measure(part)
        if name == "unexplained":  # the only one with a sign
            return a
        return Range(max(a.low, 0.0), a.central, a.high)  # added doubts can go below 0

    @property
    def found(self):
        return self.share()

    @property
    def budget(self):
        names = ("found", "edge", "in_air", "unexplained", "appeared", "vanished")
        return Budget({name: self.share(name=name) for name in names})

    @property
    def causes(self):
        """Which assumption moves how much of the map, largest first."""
        causes = Table()
        for name, assumed in self.assume.items():
            if name in self.untested or len(assumed.ends) == 1:
                continue
            if name in Assumptions.ADDED:
                times = SMEARING if name == "cells" else 1
                others, usual = self._added(name)
                pairs = [(usual, other) for other in others]
            else:
                times, (a, b) = 1, assumed.ends
                pairs = [
                    (run, self.runs[self.keys.index(key | {name: b})])
                    for key, run in list(zip(self.keys, self.runs))
                    if key[name] == a and key | {name: b} in self.keys
                    and self.keys.index(key) in self._corners
                ]  # fmt: skip
            moved = np.mean([misplaced(x, y) for x, y in pairs])
            found = max((part_found(y) - part_found(x) for x, y in pairs), key=abs)
            causes.append(Cause(name, float(times * moved), float(times * found), assumed))
        return Table(sorted(causes, key=lambda c: -c.moved))

    @property
    def _corners(self):
        inner = [n for n in self.assume if n not in Assumptions.ADDED]
        return {
            i for i, key in enumerate(self.keys)
            if all(key[n] in self.assume[n].ends for n in inner)
        }  # fmt: skip

    def agreement(self, part=0.8):
        """In which part of the runs a cell is among the most important ones [M, N].

        The most important cells are the fewest that together hold this part of the water.
        """
        votes = [important((r.found * r.area).values, part) for r in self.runs]
        return self.central.found.copy(data=np.mean(votes, axis=0)).rename("agreement")

    def figure(self, land=None, title=None, second_opinion=None):
        """One picture: where the runs agree, the ranges, the causes, and what it can't show.

        Arguments:
            land: optional mask [latitude, longitude], to draw a coast
            second_opinion: optional output of another model; its values become crosses
        """
        import matplotlib.pyplot as plt  # only needed here
        from matplotlib.colors import ListedColormap

        ink, quiet, dark, pale = "#222222", "#777777", "#184f95", "#9ec5f4"
        style = {"font.size": 9, "text.color": ink, "axes.edgecolor": quiet,
                 "axes.labelcolor": ink, "hatch.color": dark, "hatch.linewidth": 0.6}  # fmt: skip
        budget, causes, agreement = self.budget, self.causes, self.agreement()
        with plt.rc_context(style):
            figure = plt.figure(figsize=(11, 8.6), layout="constrained")
            above, below, note = figure.subfigures(3, 1, height_ratios=[1.25, 1, 0.1])
            ax = above.subplots()
            x, y = agreement.longitude.values, agreement.latitude.values
            everywhere, somewhere = agreement.values >= 1, agreement.values > 0
            shade = np.where(everywhere, 2.0, np.where(somewhere, 1.0, np.nan))
            ax.pcolormesh(x, y, shade, cmap=ListedColormap([pale, dark]), vmin=1, vmax=2)
            unsure = np.ma.masked_where(~somewhere | everywhere, np.ones(shade.shape))
            ax.contourf(x, y, unsure, levels=[0, 2], colors="none", hatches=["////"])
            if land is not None:
                ax.contour(
                    x, y, np.asarray(land, float), levels=[0.5], colors=quiet, linewidths=0.6
                )
            tagged = self.central.tagged.values
            if tagged.any():
                ax.contour(x, y, tagged > 0, levels=[0.5], colors="#d03b3b", linewidths=1.5)
            both = [plt.Rectangle((0, 0), 1, 1, color=dark),
                    plt.Rectangle((0, 0), 1, 1, facecolor=pale, hatch="////", edgecolor=dark, lw=0),
                    plt.Line2D([], [], color="#d03b3b")]  # fmt: skip
            names = [
                f"a main source in all {len(self.runs)} runs",
                "only in some runs",
                "the water that we follow",
            ]
            ax.legend(both, names, loc="upper left", framealpha=0.95, edgecolor="none")
            ax.set_title(
                f"{title or 'Where did the water come from?'}\nMain sources: the fewest cells "
                "that together hold 80% of what is found", loc="left")  # fmt: skip
            ax.set(xlabel="longitude", ylabel="latitude", aspect=1.4)

            left, right = below.subplots(1, 2, width_ratios=[1, 1.1])
            shown = dict(found="found", edge="came over the edge", in_air="in the air at the start",
                         unexplained="unexplained")  # fmt: skip
            left.axvline(0, color=quiet, lw=0.8)
            for row, (name, words) in enumerate(shown.items()):
                a = budget[name]
                left.plot(
                    [100 * a.low, 100 * a.high], [row, row], color=pale, lw=7, solid_capstyle="butt"
                )
                left.plot(100 * a.central, row, "o", color=dark, ms=7)
                left.annotate(f"{100 * a.low:.0f} to {100 * a.high:.0f}%".replace("-", "\N{MINUS SIGN}"), (100 * a.high, row),
                              (7, 0), textcoords="offset points", va="center")  # fmt: skip
                if second_opinion is not None:
                    kg = budget_in_kg(second_opinion)
                    left.plot(100 * float(kg[name] / kg.tagged), row, "x", color=ink, ms=7)
            left.set_yticks(range(len(shown)), list(shown.values()))
            left.set_title("Origin of the water (dot: with our values)", loc="left")
            left.set(xlabel="% of the tagged water", ylim=(len(shown) - 0.5, -0.5))
            left.margins(x=0.2)

            for row, cause in enumerate(causes):
                right.barh(row, 100 * cause.moved, color=dark, height=0.5)
                right.annotate(f"{100 * cause.moved:.1f}%", (100 * cause.moved, row), (4, 0),
                               textcoords="offset points", va="center")  # fmt: skip
            labels = [f"{WORDS[c.name]}\n{ends_in_words(c.name, c.assumed)}" for c in causes]
            right.set_yticks(range(len(causes)), labels)
            right.set_title("What matters most: part of the map that moves", loc="left")
            right.set(xlabel="% of what is found", ylim=(len(causes) - 0.5, -0.5))
            right.margins(x=0.15)
            for a in (left, right):
                a.spines[["top", "right", "left"]].set_visible(False)
                a.tick_params(axis="y", length=0)
            missing = "" if "noise" in self.assume else " Errors in the weather weren't tried."
            note.text(0.01, 0.5, CANNOT_SHOW + missing, va="center", color=ink, wrap=True)
        return figure

    def __str__(self):
        runs = f"{len(self.runs)} runs with every combination of the ends"
        text = f"{self.budget}\n\nWhat matters most ({runs}):\n{self.causes}\n"
        if "noise" not in self.assume:
            text += "\nNot tried: errors in the weather."
        for name in self.untested:
            text += f"\nNot tried: other {name}, because the data have only one kind."
        return f"{text}\n{CANNOT_SHOW}"


WORDS = dict(
    mixing="mixing", layers="number of layers", unexplained="rule for unexplained water",
    longest_step="time step (s)", cells="smearing by the grid", noise="noise in the weather",
)  # fmt: skip


def ends_in_words(name, assumed):
    def words(end):
        if isinstance(end, tuple):  # borders between layers
            return len(end) + 1
        return "complete" if end == 1e6 else end

    if name == "cells" and assumed.between == (1, 2):
        return "whole or half cells"
    return f"{words(assumed.between[0])} to {words(assumed.between[1])}"


def part_found(run):
    kg = budget(run)
    return float(kg.found / kg.tagged)


def important(kg, part):
    """The fewest cells that together hold this part of the water."""
    order = np.argsort(kg, axis=None)[::-1]
    before = np.cumsum(kg.ravel()[order]) - kg.ravel()[order]
    chosen = np.zeros(kg.size, bool)
    chosen[order[before < part * kg.sum()]] = True
    return chosen.reshape(kg.shape)


def ask(data, rain=None, evaporation=None, assume=None, folder=None, say=None):
    """Answer one question with a range.

    Arguments:
        data: an atmosphere on levels; or forcing, and then the number of layers can't be
            varied; or {number of layers: forcing, or a function that opens it}
        rain or evaporation: what to follow, as in `track`; one tag
        assume: Assumptions
        folder: keep the output of each run here, and don't repeat a run that is there
        say: print, or another function that gets a line about each run
    """
    if (rain is None) == (evaporation is None):
        raise ValueError("Ask about rain (goes back) or evaporation (forward)")
    untested, forcings = [], {}
    if isinstance(data, xr.Dataset) and "water" in data:
        value = assume["layers"].value
        if len(assume["layers"].ends) > 1:
            untested = ["layers"]
            assume = Assumptions(**assume | dict(layers=Assume(value, (value,) * 2, "given")))
        data = {value: data}

    def layered(n):
        if n not in forcings:
            forcings.clear()  # one at a time in memory
            forcing = data[n] if isinstance(data, dict) else to_layers(data, n)
            forcings[n] = forcing() if callable(forcing) else forcing
        return forcings[n]

    done = {}

    def runner(key):
        name = " ".join(f"{k}={v}" for k, v in key.items())
        if name in done:
            return done[name]
        file = Path(folder, f"{identifier(name, rain, evaporation)}.nc") if folder else None
        if file and file.exists():
            with xr.open_dataset(file) as output:
                done[name] = output.load()
        else:
            settings = {k: v for k, v in key.items() if k != "layers"}
            output = run(layered(key["layers"]), rain, evaporation, **settings)
            output.attrs["assumed"] = name
            if file:
                file.parent.mkdir(parents=True, exist_ok=True)
                output.to_netcdf(file)
            done[name] = output
        if say:
            say(f"{name}: found {part_found(done[name]):.2%}")
        return done[name]

    return Answer(assume, runner, untested)


def identifier(name, *tags):
    """Runs with the same assumptions, tag and code have the same name on disk.

    The weather isn't part of it: use a folder for each dataset.
    """
    ours = Doubted, Spread, run, between_sides, winds_for
    ours = "".join(inspect.getsource(part) for part in ours)
    text = hashlib.sha256(f"{name} {CODE} {ours}".encode())
    for tag in tags:
        text.update(np.asarray(0 if tag is None else tag, dtype=float).tobytes())
    return text.hexdigest()[:16]


# --- A storm of which we know the truth -------------------------------------------------


@dataclass(frozen=True)
class Storm:
    forcing: xr.Dataset
    rain: xr.DataArray  # which rain to follow
    box: xr.DataArray  # how much of it evaporated here?
    truth: float  # calculated without a grid


def storm(
    mixing=6, low=(5.0, 0.0), high=(15.0, 0.0), water=(15.0, 10.0), rain=30 / 86400,
    box=(8.75, -0.5, 12.5, 0.5), target=(15.0, -0.5, 16.0, 0.5), hours=23, event=11,
):  # fmt: skip
    """Two layers with different winds (m/s, to the east and north), the same everywhere.

    Rain equals evaporation, so the weather is steady. What we ask: how much of the rain
    on `target` in the last `event` hours evaporated in `box`? Because the winds are the
    same everywhere, where water came from depends only on how long it was in each layer. That
    takes one equation in time, without a grid and without smearing.

    With the same wind in both layers mixing changes nothing, and the storm tests nothing.
    """
    across = max(abs(np.array([low[1], high[1]]))) > 0
    south_north = np.arange(5, -5.1, -0.25) if across else np.arange(1, -1.1, -0.25)
    longitude = np.arange(0, 20.1, 0.25)
    winds = dict(east=[low[0], high[0]], north=[low[1], high[1]])
    forcing = made_up(hours, south_north, longitude, water, **winds, rain=rain, evaporation=rain)
    late = xr.DataArray((np.arange(hours + 1) > hours - event) * 1.0, {"time": forcing.time})
    ones = xr.ones_like(forcing.rain.isel(time=0, drop=True))

    def cells(b):
        near_x = (ones.longitude > b[0]) & (ones.longitude < b[2])
        return ones * near_x * (ones.latitude > b[1]) * (ones.latitude < b[3])

    def edges(mask):  # of the cells that were chosen; the truth is about the same area
        there = mask.where(mask > 0, drop=True)
        x, y = there.longitude.values, there.latitude.values
        return x[0] - 0.125, y[-1] - 0.125, x[-1] + 0.125, y[0] + 0.125

    box, target = cells(box), cells(target)
    areas = edges(box), edges(target)
    truth = true_share(mixing, low, high, water, rain, *areas, hours, event)
    return Storm(forcing, target * late, box, truth)


def true_share(mixing, low, high, water, rain, box, target, hours, event, dt=60.0):
    """Follow the rain back in time; air[layer, k]: k steps of dt were in the lower layer."""
    (w0, w1), steps = water, round(hours * 3600 / dt)
    net = rain * w1 / (w0 + w1)  # goes up, and replaces what rains out of the upper layer
    up, down = (1 + mixing) * net, mixing * net
    rates = np.array([[-(rain + down) / w0, up / w1], [down / w0, -up / w1]])
    values, vectors = np.linalg.eig(rates * dt)
    exchange = (vectors * np.exp(values) @ np.linalg.inv(vectors)).real

    metres = np.deg2rad(1) * 6.371e6
    west, south, east, north = target
    middles = (np.arange(20) + 0.5) / 20  # of 20 x 20 points in the target
    x, y = np.meshgrid(west + (east - west) * middles, south + (north - south) * middles)
    x, y = x.ravel()[:, None], y.ravel()[:, None]
    air = np.zeros((2, steps + 1))
    air[:, 0] = np.array(water) / (w0 + w1)  # rain comes from both, by their water
    below, found = np.arange(steps + 1) * dt, 0.0
    for i in range(steps):
        # Rain that fell late enough: this age then lies after the start
        possible = min((hours * 3600 - (i + 0.5) * dt) / (event * 3600), 1)
        above = i * dt - below
        some = air[0] > 1e-12
        came_x = x - (low[0] * below + high[0] * above)[some] / metres
        came_y = y - (low[1] * below + high[1] * above)[some] / metres
        inside = (came_x > box[0]) & (came_x < box[2]) & (came_y > box[1]) & (came_y < box[3])
        found += (inside.mean(0) * air[0][some]).sum() * rain / w0 * dt * possible
        air[0, 1:], air[0, 0] = air[0, :-1].copy(), 0
        air = exchange @ air
    return float(found)
