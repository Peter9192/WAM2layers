"""For REPLY.md: is there a robust definition of 'unexplained water'?

python discussion/unexplained.py <folder with config-eiffel.yaml and preprocessed_data>

r is what the column gains in a step without explanation (kg/m2, can be negative), v the part
of water that will become tagged rain. All numbers are percentages of the tagged rain.
"""

import inspect
import os
import sys
import types
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from linearwam import io, physics, run, track
from linearwam.physics import MAIN, Physics

os.chdir(sys.argv[1])
UNITS = MAIN._replace(units_bug=False, clip=False)

# main with limit 1: the same code, with one number changed
source_code = inspect.getsource(physics)
assert source_code.count("limit = 0.5 * s") == 1
limit_1 = types.ModuleType("limit_1")
exec(source_code.replace("limit = 0.5 * s", "limit = 1.0 * s"), limit_1.__dict__)


def coefficients(kind, weather, grid, dt):
    if kind == "donor cell":
        return physics.prepare(weather, grid, dt, Physics(close_balance=False, leak=False))
    if kind == "closed":
        return physics.prepare(weather, grid, dt, Physics())
    module = {"main, limit 1/2": physics, "main, limit 1": limit_1}[kind]
    return module.prepare(weather, grid, dt, UNITS)


def choose(c, choice):
    """What happens to tagged water when r is not 0? Everything is in the leak term."""
    if choice == "untagged":
        return c
    if choice == "noise":  # what disappears takes tagged water along, what appears has no tag
        return c._replace(leak=jnp.maximum(-c.appear, 0), appear=jnp.maximum(c.appear, 0))
    return c._replace(leak=-c.appear, appear=0 * c.appear)  # like its surroundings


@partial(jax.jit, static_argnames=("kind", "choice"))
def one_day(value, regions, data, steps, grid, dt, kind, choice):
    def one_step(carry, now):
        value, total = carry
        c0 = coefficients(kind, track.weather_at(data, now), grid, dt)
        c = choose(c0, choice)

        def one_region(value, region):
            value = value * grid.interior
            r_v = (c0.appear * value).sum(0)
            gross = (jnp.maximum(c.appear, 0) * value).sum(0)
            new = physics.transposed_step(value, now.tagging * region, c, grid)
            out = dict(source=c.evap[1] * value[1], r_v=r_v, gross=gross,
                       rain=now.tagging * region * c.precip.sum(0))
            return new, out

        value, out = jax.vmap(one_region)(value, regions)
        return (value, jax.tree.map(jnp.add, total, out)), (out["r_v"] * grid.area).sum((1, 2))

    zero = {k: jnp.zeros_like(regions) for k in ("source", "r_v", "gross", "rain")}
    (value, total), series = jax.lax.scan(one_step, (value, zero), steps, reverse=True)
    return value, total, series


def thin(data, every):
    """Input every so many hours: moisture and winds at that moment, rain and evaporation averaged."""
    if every == 1:
        return data
    s, fx, fy = (x[::every] for x in (data.s0, data.fx, data.fy))
    # The value at hour h is the amount that fell between h - 1 and h
    average = lambda x: jnp.concatenate([x[:1], x[1:].reshape(-1, every, *x.shape[1:]).mean(1)])  # noqa: E731
    return physics.Weather(s, s, fx, fy, average(data.precip), average(data.evap))


def blocks(x, n):
    """Sums over n by n cells, of [region, lat, lon]."""
    ny, nx = (k // n * n for k in x.shape[1:])
    return x[:, :ny, :nx].reshape(len(x), ny // n, n, nx // n, n).sum((2, 4))


def experiment(regions, kind="donor cell", choice="untagged", dt=240, every=1):
    config = io.Config.from_yaml("config-eiffel.yaml", output_folder="/none", timestep=dt)
    grid = jax.tree.map(lambda x: x.astype("f4"), physics.make_grid(*io.read_coordinates(config), dtype="f8"))
    value, days, series = jnp.zeros((len(regions), 2, 121, 321), "f4"), [], []
    day = np.timedelta64(1, "D")
    for start in np.arange(config.tracking_start_date, config.tracking_end_date, day)[::-1]:
        data, steps = run.load_period(config, start, start + day)
        steps = track.make_steps(len(steps.start), 3600 * every / dt, steps.tagging)
        value, out, each = one_day(value, regions, thin(data, every), steps, grid, float(dt), kind, choice)
        days.append({k: np.asarray(x * grid.area, "f8") for k, x in out.items()})
        per_hour = np.zeros((24, len(regions)))
        np.add.at(per_hour, np.arange(len(each)) * dt // 3600, np.asarray(each, "f8"))
        series.append(per_hour)
    total = {k: sum(d[k] for d in days) for k in days[0]}
    rain = total["rain"].sum((1, 2))
    pct = lambda x: 100 * x / rain  # noqa: E731
    plus = lambda x: np.maximum(x, 0).sum((1, 2))  # noqa: E731
    hours = pct(sum(series))  # [hour of the day, region]
    return dict(
        found=pct(total["source"].sum((1, 2))), net=pct(total["r_v"].sum((1, 2))), gross=pct(total["gross"].sum((1, 2))),
        daily=pct(sum(plus(d["r_v"]) for d in days)), daily_2deg=pct(sum(plus(blocks(d["r_v"], 8)) for d in days)),
        jumps=hours[9] + hours[21], map=total["source"],
    )


def misplaced(a, b):
    a, b = (x / x.sum((1, 2), keepdims=True) for x in (a, b))
    return 50 * abs(a - b).sum((1, 2))


def boxes(config):
    lat, lon = io.read_coordinates(config)
    corners = {"France": (44, 0), "England": (52, -4), "Poland": (50, 18), "Alps": (45, 8), "Spain": (41, -6), "Atlantic": (48, -25)}
    fields = [io.read_region(config, lat, lon)]
    for south, west in corners.values():
        fields.append((lat[:, None] >= south) & (lat[:, None] < south + 4) & (lon >= west) & (lon < west + 6))
    return ["Eiffel", *corners], jnp.asarray(np.stack(fields), "f4")


if __name__ == "__main__":
    names, regions = boxes(io.Config.from_yaml("config-eiffel.yaml", output_folder="/none"))
    show = lambda x: " ".join(f"{v:7.1f}" for v in x)  # noqa: E731
    print(f"{'':65}", " ".join(f"{n[:7]:>7}" for n in names))
    settings = [dict(), dict(dt=60), dict(dt=480), dict(kind="main, limit 1/2", dt=480), dict(kind="main, limit 1", dt=480),
                dict(every=3), dict(every=6)]
    for s in settings:
        label = f"{s.get('kind', 'donor cell')}, {s.get('dt', 240)} s, {s.get('every', 1)} h"
        net, noise, around = (experiment(regions, choice=c, **s) for c in ("untagged", "noise", "surroundings"))
        rows = {"net, untagged": net["net"], "net, like surroundings": around["net"], "gross, noise counts": noise["gross"],
                "gross after daily sums per cell": net["daily"], "gross after daily sums per 2 degrees": net["daily_2deg"],
                "found if untagged": net["found"], "found if like surroundings": around["found"],
                "misplaced between these two": misplaced(net["map"], around["map"])}
        if s.get("every", 1) == 1:
            rows["net, untagged: only 9-10 and 21-22 UTC"] = net["jumps"]
        for k, x in rows.items():
            print(f"{label:26} {k:38}", show(x), flush=True)
    for every in (1, 3, 6):
        print(f"{'closed, 240 s, ' + str(every) + ' h':26} {'found':38}", show(experiment(regions, kind="closed", every=every)["found"]), flush=True)
