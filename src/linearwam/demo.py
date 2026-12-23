"""What a linear, differentiable model can do: python -m linearwam.demo

Uses the small ERA5 case in tests/test_data. With `--eiffel <folder>` (ERA5 or preprocessed
data and config-eiffel.yaml) it runs the case of the Eiffel instead.
"""

import argparse
import tempfile
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

from linearwam import io, operators, preprocess, run, sensitivity, track
from linearwam.physics import MAIN, Physics

TESTS = Path(__file__).parents[2] / "tests" / "test_data"
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#9dc8f7", "#257de0", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#1757ac", "#84b9f3", "#efefef", "#f3a07a", "#b8400f"])


def say(title, *lines):
    print(f"\n{title}", *lines, sep="\n   ", flush=True)


def percent(x):
    return f"{100 * float(x):.2f}%"


def compare_with_reference(config, folder):
    """Same scheme as WAM2layers: compare with the output that is stored for its tests."""
    run.run(config, "main")
    worst = 0
    for file in Path(config.output_folder).glob("*track_*.nc"):
        if not (folder / file.name).exists():
            continue
        with xr.open_dataset(folder / file.name) as old, xr.open_dataset(file) as new:
            for x in "e_track", "tagged_precip", "s_track_upper_restart", "s_track_lower_restart":
                largest = float(abs(old[x]).max()) or 1
                worst = max(worst, float(abs(old[x].values - new[x].values).max()) / largest)
    return worst


def transfer_matrix(e_track, boxes, evap):
    """[i, j]: which part of the evaporation in box j rains out in box i?"""
    from_to = np.einsum("iyx,jyx->ij", e_track, boxes)
    total = np.einsum("yx,jyx->j", evap, boxes)
    return from_to / np.where(total > 0, total, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eiffel", type=Path, help="folder with config-eiffel.yaml and its data")
    parser.add_argument("--figure", default="tmp/demo.png")
    args = parser.parse_args()
    clock = time.perf_counter()
    scratch = Path(tempfile.mkdtemp())
    print(f"Running on {jax.devices()[0]}")

    if args.eiffel:
        import os

        figure = Path(args.figure).absolute()
        os.chdir(args.eiffel)
        config = io.Config.from_yaml("config-eiffel.yaml", output_folder=str(scratch))
        reference, box_size, dtype, per_block = Path("output"), 10, "float32", 180
    else:
        figure = Path(args.figure).absolute()
        config = io.Config.from_yaml(TESTS / "config_rhine.yaml", output_folder=str(scratch),
                                     preprocessed_data_folder=str(scratch))
        config.filename_template = str(TESTS / "era5" / Path(config.filename_template).name)
        config.tagging_region = str(TESTS / "region_rhine.nc")
        preprocess.preprocess(config)
        reference, box_size, dtype, per_block = TESTS / "verify_output", 6, "float64", 23

    if reference.exists():
        worst = compare_with_reference(config, reference)
        say("1. The scheme of WAM2layers, written in JAX",
            f"largest difference with its reference output: {worst:.1e} of the maximum")

    # Weather, grid and region, used in everything below
    lat, lon = io.read_coordinates(config)
    data, steps = run.load_period(config, config.tracking_start_date, config.tracking_end_date, dtype)
    result = run.run(config, dtype=dtype, write=False)
    grid, region, dt = result["grid"], result["regions"][0], float(config.timestep)
    always = steps._replace(tagging=jnp.ones_like(steps.tagging))
    kg = lambda x: float((x * grid.area).sum())  # noqa: E731

    # The same question asked in two directions, for two boxes of a quarter of the domain
    ny, nx = lat.size, lon.size
    start = jnp.zeros((1, 2, ny, nx), dtype)
    a = jnp.zeros((1, ny, nx), dtype).at[0, ny // 4 : ny // 2, nx // 5 : 2 * nx // 5].set(1)
    b = jnp.zeros((1, ny, nx), dtype).at[0, ny // 3 : 3 * ny // 4, 2 * nx // 5 : 3 * nx // 4].set(1)
    lines = []
    for name, scheme, back in (
        ("WAM2layers", MAIN, track.backward),
        ("WAM2layers, closed balance", MAIN._replace(units_bug=False, close_balance=True), track.backward),
        ("linear model", Physics(), track.adjoint),
    ):
        _, f = track.forward(start, a, data, always, grid, dt, scheme)
        _, r = back(start, b, data, always, grid, dt, scheme)
        x, y = kg((f["p_track_upper"] + f["p_track_lower"]) * b), kg(r["e_track"] * a)
        lines.append(f"{name:28} forward {x:.6e} kg, backward {y:.6e} kg, difference {y / x - 1:+.1e}")
    say("2. How much evaporation from box A rains out in box B?", *lines)

    names = {"e_track": "evaporation", "inflow": "edge of the domain",
             "atmosphere": "already in the air", "appear": "unexplained"}
    lines = []
    for name, scheme in (("open balance", Physics(close_balance=False, leak=False)), ("closed balance", Physics())):
        parts = run.budget(run.run(config, dtype=dtype, physics=scheme, write=False))
        lines.append(f"{name}: " + ", ".join(f"{names[k]} {percent(v[0])}" for k, v in parts.items())
                     + f"; sum {percent(sum(v[0] for v in parts.values()))}")
    say("3. Where did the rain in the region come from?", *lines)

    # All boxes at the same time
    boxes = operators.boxes(lat, lon, box_size)
    t = time.perf_counter()
    everything = {"tagging_start_date": config.tracking_start_date, "tagging_end_date": config.tracking_end_date}
    for key, value in everything.items():
        setattr(config, key, value)
    many = run.run(config, regions=boxes, dtype=dtype, write=False)
    t = time.perf_counter() - t
    area = np.asarray(grid.area)
    evap = np.asarray(jax.vmap(lambda now: track.interpolate(data.evap, now))(steps.middle)).sum(0) * dt
    transfer = transfer_matrix(np.asarray(many["totals"]["e_track"]) * area, boxes, evap * area)
    from_box = (boxes * evap * area).sum((1, 2))
    rain = (np.asarray(many["totals"]["tagged_precip"]) * area).sum((1, 2))
    again = operators.cascade(transfer, np.clip(from_box / np.maximum(rain, 1e-9), 0, 1))
    direct, cascade = ((x * from_box).sum() / (evap * area).sum() for x in (transfer, again))
    say(f"4. Sources of the rain in {len(boxes)} regions at the same time: {t:.1f} s",
        f"evaporation that rains out within the domain and period: {percent(direct)}",
        f"counting rain that evaporates and rains out again: {percent(cascade)}")

    _, cycle, info = operators.repeating_cycle(region[None], data, steps, grid, dt)
    say("5. The same weather, repeated forever (solved with GMRES, no spin-up)",
        f"part from evaporation: {percent(kg(cycle['e_track']) / kg(cycle['tagged_precip']))}, "
        f"in {info['iterations']} iterations")

    # In one run: how does the answer depend on every wind, in every cell, at every hour?
    t = time.perf_counter()
    value, (d_data, d_kvf) = sensitivity.share_and_gradient(
        data, jnp.asarray(config.kvf, dtype), region, grid.interior, steps, grid, dt, per_block)
    count = sum(x.size for x in (data.s0, data.fx, data.fy, data.precip, data.evap))
    t = time.perf_counter() - t
    say(f"6. Sensitivity of 'part from evaporation' ({percent(value)}) to {count / 1e6:.1f} million inputs: {t:.1f} s",
        f"1% more evaporation everywhere: {100 * float((d_data.evap * data.evap).sum()) / 100:+.4f} percentage points",
        f"vertical mixing (kvf) from {config.kvf:g} to {config.kvf + 1:g}: about {100 * float(d_kvf):+.3f} percentage points")

    e_main = np.asarray(run.run(config_for_region(config, args), "main", dtype=dtype, write=False)["totals"]["e_track"][0])
    e = np.asarray(result["totals"]["e_track"][0])
    wind = np.asarray((d_data.fx * data.fx + d_data.fy * data.fy).sum((0, 1))) * 100
    draw(figure, lon, lat, np.asarray(region), e, e - e_main, wind, np.asarray(boxes), transfer, many, area)
    print(f"\nFigure: {figure}\nReady in {time.perf_counter() - clock:.0f} s")


def config_for_region(config, args):
    """The original tagging period again."""
    path = "config-eiffel.yaml" if args.eiffel else TESTS / "config_rhine.yaml"
    old = io.Config.from_yaml(path)
    config.tagging_start_date, config.tagging_end_date = old.tagging_start_date, old.tagging_end_date
    return config


def draw(path, lon, lat, region, e, difference, wind, boxes, transfer, many, area):
    rain = (np.asarray(many["totals"]["tagged_precip"]) * area).sum((1, 2))
    with np.errstate(invalid="ignore", divide="ignore"):
        sources = (np.asarray(many["totals"]["e_track"]) * area).sum((1, 2)) / rain
    share = np.where(rain > 0, sources, np.nan)[np.argmax(boxes, axis=0)] * 100
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.5), layout="constrained")
    panels = [
        (e, "Evaporation that became rain in the region (outline)", "mm", BLUES, False),
        (difference, "Linear model minus the scheme of WAM2layers", "mm", DIVERGING, True),
        (share, "For rain in each box: part from evaporation in the domain", "%", BLUES, False),
        (wind, "Effect of 1% stronger moisture fluxes on the part from evaporation", "0.01 percentage point per cell", DIVERGING, True),
    ]
    for ax, (x, title, unit, cmap, signed) in zip(axes.flat, panels):
        top = np.nanpercentile(abs(x), 99.8)
        image = ax.pcolormesh(lon, lat, x, cmap=cmap, vmin=-top if signed else 0, vmax=top, rasterized=True)
        ax.contour(lon, lat, region, [0.5], colors="#191919", linewidths=1)
        ax.set_title(title, fontsize=10, loc="left", color="#191919")
        ax.tick_params(colors="#666666", labelsize=8)
        ax.spines[:].set_visible(False)
        bar = fig.colorbar(image, ax=ax, shrink=0.8, extend="both" if signed else "max")
        bar.set_label(unit, color="#666666")
        bar.outline.set_visible(False)
    fig.supxlabel("Longitude", fontsize=9, color="#666666")
    fig.supylabel("Latitude", fontsize=9, color="#666666")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
