"""Small experiments for DISCUSSION.md: python discussion_experiments.py <folder with config-eiffel.yaml>

1. Closing the water balance with a correction of the wind (the idea of linear-jax): when is the
   correction large, and does the answer depend on closing the hours of the analysis jumps?
2. What does the donor cell scheme cost on coarser input?
3. What do the first small corrections of main do together?
"""

import sys
from dataclasses import dataclass, field

import numpy as np
from scipy.fft import dstn, idstn

from wam2layers.numerics.budget import coarser_input
from wam2layers.numerics.case import Case, load_case
from wam2layers.numerics.main_scheme import track_main
from wam2layers.numerics.measures import misplaced, summary
from wam2layers.numerics.scheme import track


def closing(missing):
    """Smallest flux [kg/s] through the faces with convergence `missing` [kg/s] in the interior."""
    b = missing[1:-1, 1:-1]
    ny, nx = b.shape
    kx = 2 * np.cos(np.pi * np.arange(1, nx + 1) / (nx + 1)) - 2
    ky = 2 * np.cos(np.pi * np.arange(1, ny + 1) / (ny + 1)) - 2
    potential = np.zeros(missing.shape)
    potential[1:-1, 1:-1] = idstn(dstn(b, type=1) / (kx + ky[:, None]), type=1)
    du, dv = np.zeros((missing.shape[0], missing.shape[1] + 1)), np.zeros((missing.shape[0] + 1, missing.shape[1]))
    du[:, 1:-1] = potential[:, :-1] - potential[:, 1:]
    dv[1:-1] = potential[:-1] - potential[1:]
    return du, dv


@dataclass
class ClosedCase(Case):
    """A case where the wind is corrected in every step, except in the hours in `skip`."""

    skip: tuple = ()
    log: list = field(default_factory=list)

    def at(self, name, seconds):
        self.now = seconds
        return super().at(name, seconds)

    def face_fluxes(self, fx, fy, main_geometry=False):
        u, v = super().face_fluxes(fx, fy)
        th = self.now
        hour = int(th // self.interval)
        change = (self.s[hour + 1].sum(0, dtype="f8") - self.s[hour].sum(0, dtype="f8")) / self.interval
        rain, evap = self.rain_and_evap(th, True)
        convergence = -np.diff(u, axis=2) - np.diff(v, axis=1)
        missing = (change - evap + rain) * self.area[:, None] - convergence.sum(0)
        du, dv = closing(missing)
        inner = np.s_[2:-2, 2:-2]
        size = lambda x: np.sqrt((x[inner] ** 2).mean())
        self.log.append((hour % 24, size(du) / size(u.sum(0)), size(dv) / size(v.sum(0))))
        after = -np.diff(du, axis=1) - np.diff(dv, axis=0) - missing
        assert abs(after[1:-1, 1:-1]).max() < 1e-6 * abs(missing).max()
        if hour % 24 in self.skip:
            return u, v
        # over the layers: like the flux itself (absolute values)
        part = lambda x: abs(x) / np.maximum(abs(x).sum(0), 1e-9)
        return u + du * part(u), v + dv * part(v)


def show(name, case, result, other=None):
    s = summary(case, result)
    text = " ".join(f"{k} {s[k]:.1f}" for k in ("found", "land", "distance", "edge"))
    if "residual" in s:
        text += f" not closed {s['residual']:.1f}"
    if other is not None:
        text += f" misplaced {misplaced(case, result['track'], other):.2f}"
    print(f"{name:46}{text}", flush=True)


case = load_case(f"{sys.argv[1]}/config-eiffel.yaml")
best = track(case, timestep=1200.0)
show("better scheme", case, best)
untagged = track(case, timestep=1200.0, residual="untagged")
show("  residual untagged", case, untagged, best["track"])

print("\n1. Closing the balance with the wind")
fields = {k: getattr(case, k) for k in case.__dataclass_fields__}
for name, skip in (("closed in all hours", ()), ("not in 9-10 and 21-22 UTC", (9, 21))):
    closed = ClosedCase(**fields, skip=skip)
    for residual in ("surroundings", "untagged"):
        show(f"{name}, {residual}", case, track(closed, timestep=1200.0, residual=residual), best["track"])
    if not skip:
        log = np.array(closed.log)
        jump = np.isin(log[:, 0], (9, 21))
        print("  correction / flux (rms): east, north")
        print("    9-10 and 21-22 UTC", log[jump, 1:].mean(0).round(3))
        print("    other hours       ", log[~jump, 1:].mean(0).round(3))

print("\n2. Coarser input, compared with the better scheme on 0.25 degree")
for cells in (1, 2, 4):
    here = coarser_input(case, cells=cells) if cells > 1 else case
    right = coarser_input(case.but(precip=best["track"][None]), cells=cells).precip[0] if cells > 1 else best["track"]
    for order in (1, 3):
        show(f"{0.25 * cells:g} degree, order {order}", here, track(here, timestep=1200.0, order=order), right)

print("\n3. Small corrections of main")
for name, k in {
    "main, 480 s": {},
    "240 s": dict(timestep=240.0),
    "vertical flux corrected": dict(bug_area=False),
    "both": dict(timestep=240.0, bug_area=False),
}.items():
    show(name, case, track_main(case, **k), best["track"])
