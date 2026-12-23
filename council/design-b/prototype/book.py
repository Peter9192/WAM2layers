"""The ledger again, as a list of named processes. Same numbers as ledger.py (checked below).

A process is a function that writes kg in the book, with an equation and one sentence. The step
only runs them in this order. The film and the documentation read the same three things.
"""

import inspect
from typing import NamedTuple

import numpy as np
from ledger import MOVES, arrive, divide, divide_or_one, leave

SIDES = ("east", "west", "north", "south", "up", "down")
PROCESSES = {}


class Process(NamedTuple):
    name: str
    equation: str
    words: str
    write: callable

    @property
    def code(self):
        return inspect.getsource(self.write)


def process(name, equation, words):
    """Register a process. There is no way to add one without an equation and a sentence."""
    if not (equation.strip() and words.strip()):
        raise ValueError(f"The process '{name}' needs an equation and a sentence.")

    def register(write):
        PROCESSES[name] = Process(name, equation, words, write)
        return write

    return register


class Book:
    """All water of one step, in kg per cell. entries: {process: {way: kg}}.

    A way is one of SIDES, seen from the cell that the water leaves, or "out" (to the ground,
    or gone from the data) or "in" (from the ground, or new in the data).
    """

    def __init__(self, air, dt, mixing):
        self.air, self.dt, self.mixing = air, dt, mixing
        self.before, self.after = air.water0, air.water1
        self.entries, self.held_back = {}, {}
        self.gone, self.come = np.zeros_like(self.before), np.zeros_like(self.before)

    def write(self, name, entry):
        """Add what a process moves, and keep the totals per cell."""
        self.entries[name] = entry
        for way, kg in entry.items():
            if way != "in":
                self.gone += kg
            if way != "out":
                self.come += kg if way == "in" else arrive(kg, MOVES[way])

    def scale(self, factor):
        """Multiply all entries: factor(way) is a number per cell."""
        old, self.entries = self.entries, {}
        self.gone, self.come = np.zeros_like(self.before), np.zeros_like(self.before)
        for name, entry in old.items():
            self.write(name, {way: kg * factor(way) for way, kg in entry.items()})

    def moves(self, side):
        return sum(e[side] for e in self.entries.values() if side in e)

    def stay(self):
        return self.before - self.gone

    def net_down(self):
        """What the exchange brings down through the top of each layer."""
        exchange = self.entries["exchange"]
        return leave(exchange["down"], MOVES["up"]) - exchange["up"]


@process("wind", "kg = dt * flux", "The wind carries water through each side, out of the cell it blows from.")
def wind(book):
    east, north, dt = book.air.east, book.air.north, book.dt
    return {
        "east": dt * np.maximum(east, 0),
        "west": dt * np.maximum(-arrive(east, MOVES["east"]), 0),
        "north": dt * np.maximum(arrive(north, MOVES["south"]), 0),
        "south": dt * np.maximum(-north, 0),
    }


@process("rain", "kg = dt * P * W / sum(W)", "Rain takes water from every layer, most from the wettest.")
def rain(book):
    mean = (book.before + book.after) / 2
    return {"out": book.dt * book.air.rain * divide(mean, mean.sum(axis=0) * np.ones_like(mean))}


@process("evaporation", "kg = dt * E", "Water evaporates from the ground into the lowest layer.")
def evaporation(book):
    kg = np.zeros_like(book.before)
    kg[0] = book.dt * book.air.evaporation
    return {"in": kg}


@process("exchange", "net = sum below (need)", "What the layers below are short of comes down from above; what they have too much goes up.")
def exchange(book):
    after = book.after
    need = after - book.before - book.come + book.gone
    # What the whole column is short of is not exchange: share it out by the water in each layer
    need -= divide(after, after.sum(axis=0) * np.ones_like(after)) * need.sum(axis=0)
    net = np.cumsum(need, axis=0)  # downward through the top of each layer
    net[-1] = 0
    return {"up": np.maximum(-net, 0), "down": arrive(np.maximum(net, 0), MOVES["up"])}


@process("unexplained", "kg = after - arrived - stayed", "The weather data have more or less water here than all of the above can explain.")
def unexplained(book):
    fit_to_the_water(book)
    left = np.maximum(book.stay(), 0)
    new = np.maximum(book.after - book.come, 0)
    stay = np.minimum(left, new)
    return {"out": left - stay, "in": new - stay}


@process("mixing", "up = down = mixing * |net|", "Up and down draughts swap equal amounts of water between the layers.")
def mixing(book):
    sides = np.full((len(book.before), 1, 1), 2.0)
    sides[[0, -1]] = 1
    spare = np.maximum(book.stay(), 0) / sides  # rounding can make it -1e-16
    wanted = book.mixing * np.abs(book.net_down())
    kg = np.minimum(wanted, np.minimum(spare, leave(spare, MOVES["up"])))
    kg[-1] = 0
    book.held_back["mixing"] = wanted - kg
    return {"up": kg, "down": arrive(kg, MOVES["up"])}


def fit_to_the_water(book):
    """No cell gives more than it had, or receives more than it ends up with.

    Usually the steps are short enough. Where they aren't, what is held back is written down.
    """
    wanted = book.gone
    if (wanted > book.before).any():
        fit = np.minimum(1, divide_or_one(book.before, wanted))
        book.scale(lambda way: 1 if way == "in" else fit)
    if (book.come > book.after).any():
        fit = np.minimum(1, divide_or_one(book.after, book.come))
        book.scale(lambda way: 1 if way == "out" else fit if way == "in" else leave(fit, MOVES[way]))
    book.held_back["too much for the cell"] = wanted - book.gone


def make_book(air, dt, mixing=3):
    book = Book(air, dt, mixing)
    for p in PROCESSES.values():
        book.write(p.name, p.write(book))
    return book
