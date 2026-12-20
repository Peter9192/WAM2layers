"""Estimate the numerical diffusion of a real experiment while it runs.

In each step, the tracked moisture spreads by C(1-C)dx2 in x and C(1-C)dy2 in y, with C
the fraction that moves to the next cell. Keep the average over all tracked moisture in
the atmosphere. Newly tagged moisture has not spread yet, so it lowers the average.
Rain or evaporation removes moisture with the average spread; the average over all that
is removed tells how much the final result is smeared out.

As a check, compare runs with other timesteps or on another grid: the sources should be
spread out more where the estimate says so.

uv run python trailblaze/diffusion_estimate.py <output folder> <config file> <timestep> ...
"""

import sys

import numpy as np
from pyproj import Geod

from wam2layers.config import Config
from wam2layers.tracking import simulation
from wam2layers.tracking.simulation import Simulation
from wam2layers.utils.grid import get_grid_info

original_step = simulation.step


def run(config_file, timestep, output_folder):
    config = Config.from_yaml(config_file)
    config.timestep = timestep
    config.output_folder = output_folder
    sim = Simulation(config)
    sim.write = lambda: None  # so the totals are not reset
    _, dy, dx = get_grid_info(sim.output)

    in_air = np.zeros(2)  # average variance in x and y of moisture in the atmosphere
    removed, removed_mass = np.zeros(2), 0

    def step(s_track, s_start, s_end, fx, fy, fz, source, sink, area, dt, *args):
        nonlocal in_air, removed, removed_mass
        result = original_step(
            s_track, s_start, s_end, fx, fy, fz, source, sink, area, dt, *args
        )
        mass = s_track * area
        if mass.sum() > 0:
            moisture = (s_start * area)[:, 1:-1, 1:-1]
            px = abs(fx[:, :, 1:] + fx[:, :, :-1]) / 2 * dt / moisture
            py = abs(fy[:, 1:] + fy[:, :-1]) / 2 * dt / moisture
            weights = mass[:, 1:-1, 1:-1]
            in_air = in_air + [
                np.average(px * (1 - px) * dx[1:-1] ** 2, weights=weights),
                np.average(py * (1 - py) * dy**2, weights=weights),
            ]
        new_s_track, tracked, losses, _ = result
        out = (tracked * area).sum()
        removed = removed + in_air * out
        removed_mass += out
        tagged = (source * area).sum() * dt
        if (total := mass.sum() + tagged) > 0:
            in_air = in_air * mass.sum() / total
        return result

    simulation.step = step
    sim.run()
    simulation.step = original_step

    # How far are the sources spread around their average position, in km?
    sources = sim.output.e_track
    weights = (sources.values * get_grid_info(sources)[0][:, None]).ravel()
    lon, lat = (a.ravel() for a in np.meshgrid(sources.longitude, sources.latitude))
    lon0, lat0 = np.average(lon, weights=weights), np.average(lat, weights=weights)
    azimuth, _, distance = Geod(ellps="sphere").inv(
        np.full_like(lon, lon0), np.full_like(lat, lat0), lon, lat
    )
    spread = np.average((distance / 1000) ** 2, weights=weights)
    estimate = removed.sum() / removed_mass / 1e6
    print(
        f"{config_file} timestep {timestep:4d} s: estimated numerical diffusion "
        f"{estimate**0.5:4.0f} km in evaporated moisture, "
        f"{(in_air.sum() / 1e6) ** 0.5:4.0f} km in what is still in the air; "
        f"spread of the sources {spread**0.5:.0f} km"
    )
    return estimate, spread


results = [
    run(file, int(timestep), sys.argv[1])
    for file, timestep in zip(sys.argv[2::2], sys.argv[3::2])
]
for estimate, spread in results[1:]:
    print(
        f"compared to the first run: variance {spread - results[0][1]:+.0f} km2, "
        f"estimated {estimate - results[0][0]:+.0f} km2"
    )
