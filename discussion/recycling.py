"""For REPLY.md: how much rain comes from rain that evaporated again? (question of bmi)

python discussion/recycling.py <folder with config-eiffel.yaml and data> <land_eiffel.npz of right-answer>

Forward, in time order, with a store of water in every cell. All evaporation is tagged. The rain of
tagged water goes into the store; what evaporates from the store is followed a second time.
"""

import os
import sys

import jax
import jax.numpy as jnp
import numpy as np

from linearwam import io, physics, run, track

folder, land_file = (os.path.abspath(x) for x in sys.argv[1:3])
os.chdir(folder)


@jax.jit
def one_day(state, data, steps, grid, dt, land):
    def one_step(state, now):
        first, again, store, from_rain, total = state
        c = physics.prepare(track.weather_at(data, now), grid, dt, physics.Physics())
        evap = c.evap[1]
        # Which part of what evaporates here fell as (tracked) rain since the start?
        # The store is well mixed. Without water at the start, it holds only new rain, used first
        taken = jnp.minimum(evap, store)
        repeated = taken * physics.ratio(from_rain, store) * land
        store, from_rain = store - taken, from_rain - repeated

        def move(tagged, source):
            new, rain = physics.step(tagged, c, grid)
            return grid.interior * new.at[1].add(source), rain.sum(0)

        first, rain_1 = move(first, evap)
        again, rain_2 = move(again, repeated)
        store = store + c.precip.sum(0)
        from_rain = from_rain + rain_1 + rain_2
        amounts = jnp.stack([(x * grid.area).sum() for x in (evap, rain_1, repeated, rain_2)])
        return (first, again, store, from_rain, total + amounts), None

    return jax.lax.scan(one_step, state, steps)[0]


config = io.Config.from_yaml("config-eiffel.yaml", output_folder="/none")
lat, lon = io.read_coordinates(config)
grid = jax.tree.map(lambda x: x.astype("f4"), physics.make_grid(lat, lon, dtype="f8"))
with np.load(land_file) as f:
    mask = np.unpackbits(f["land"])[: f["lat"].size * f["lon"].size].reshape(f["lat"].size, f["lon"].size)
    land = mask[np.abs(f["lat"][:, None] - lat).argmin(0)][:, np.abs(f["lon"][:, None] - lon).argmin(0)].astype("f4")
print(f"land: {100 * land.mean():.0f}% of the cells")
print(f"{'evaporates again':14} {'water in the store at the start':34} rains out  extra by repeats (both % of evaporation), relative")
day = np.timedelta64(1, "D")
for where, area in (("everywhere", np.ones_like(land)), ("land only", land)):
    for water in (0, 50, 300):
        zero = jnp.zeros((2, 121, 321), "f4")
        state = zero, zero, zero[0] + water, zero[0], jnp.zeros(4, "f4")
        for start in np.arange(config.tracking_start_date, config.tracking_end_date, day):
            data, steps = run.load_period(config, start, start + day)
            state = one_day(state, data, steps, grid, float(config.timestep), jnp.asarray(area))
        evap, rain_1, repeated, rain_2 = np.asarray(state[-1], "f8")
        print(f"{where:16} {water:4} mm{'':28}{100 * rain_1 / evap:8.2f} {100 * rain_2 / evap:8.2f} {100 * rain_2 / rain_1:8.1f}%", flush=True)
