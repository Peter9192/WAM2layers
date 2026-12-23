"""Many time steps: `forward`, `adjoint`, and `backward` as in WAM2layers.

All three track any number of regions at the same time, because the weather, and so the
coefficients of each step, are the same for all regions. `tagged` and `value` have shape
[region, layer, latitude, longitude], regions have shape [region, latitude, longitude].
"""

from functools import partial
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from linearwam.physics import (
    LOWER,
    MAIN,
    Physics,
    Weather,
    clipped_step,
    prepare,
    reverse,
    step,
    transposed_step,
)


class Steps(NamedTuple):
    """When the time steps are, relative to the input data, and when we tag.

    Moments are counted from the first input time, in input intervals.
    """

    start: jax.Array  # [step]
    middle: jax.Array
    end: jax.Array
    tagging: jax.Array  # [step]: 1 when tagging, 0 when not


def make_steps(n, per_interval, tagging, dtype="float32") -> Steps:
    k = np.arange(n)
    moments = (np.asarray(x / per_interval) for x in (k, k + 0.5, k + 1))
    return Steps(*moments, np.asarray(tagging, dtype))


def interpolate(x, moment):
    first = jnp.clip(jnp.floor(moment).astype(int), 0, x.shape[0] - 1)
    second = jnp.minimum(first + 1, x.shape[0] - 1)
    weight = (moment - first).astype(x.dtype)
    return x[first] + weight * (x[second] - x[first])


def weather_at(data: Weather, now: Steps) -> Weather:
    """The weather of one time step: moisture before and after, fluxes in the middle."""
    fluxes = (interpolate(x, now.middle) for x in data[2:])
    return Weather(interpolate(data.s0, now.start), interpolate(data.s0, now.end), *fluxes)


def total(outputs, new):
    return {name: outputs[name] + new[name] for name in new}


def zeros(regions, names):
    return {name: jnp.zeros_like(regions) for name in names}


@partial(jax.jit, static_argnames="physics")
def forward(tagged, regions, data: Weather, steps: Steps, grid, dt, physics: Physics = Physics()):
    """Where does evaporation from the regions rain out?"""

    def one_step(carry, now):
        tagged, out = carry
        w = weather_at(data, now)
        c = prepare(w, grid, dt, physics)

        def one_region(tagged, region):
            source = now.tagging * region * c.evap
            if physics.clip:
                new, rain, losses, gains = clipped_step(tagged, source, c, w.s1, grid, physics.periodic)
            else:
                new, rain = step(tagged, c, grid, physics.periodic)
                new = new + source
                losses, gains = ((1 - grid.interior) * new).sum(0), jnp.zeros_like(region)
                losses = losses + (c.leak * tagged / c.s).sum(0)
                new = grid.interior * new
            return new, {
                "p_track_upper": rain[0],
                "p_track_lower": rain[1],
                "tagged_evap": source[LOWER],
                "losses": losses,
                "gains": gains,
            }

        tagged, new = jax.vmap(one_region)(tagged, regions)
        return (tagged, total(out, new)), None

    names = ["p_track_upper", "p_track_lower", "tagged_evap", "losses", "gains"]
    (tagged, out), _ = jax.lax.scan(one_step, (tagged, zeros(regions, names)), steps)
    return tagged, out


@partial(jax.jit, static_argnames="physics")
def backward(tagged, regions, data: Weather, steps: Steps, grid, dt, physics: Physics = MAIN):
    """Where did rain in the regions evaporate? With reversed fluxes, as in WAM2layers."""

    def one_step(carry, now):
        tagged, out = carry
        w = weather_at(data, now)
        c = reverse(prepare(w, grid, dt, physics, backward=True))

        def one_region(tagged, region):
            source = now.tagging * region * c.evap  # after `reverse` this is precipitation
            new, sink, losses, gains = clipped_step(tagged, source, c, w.s0, grid, physics.periodic)
            return new, {
                "e_track": sink[LOWER],
                "tagged_precip": source.sum(0),
                "losses": losses,
                "gains": gains,
            }

        tagged, new = jax.vmap(one_region)(tagged, regions)
        return (tagged, total(out, new)), None

    names = ["e_track", "tagged_precip", "losses", "gains"]
    (tagged, out), _ = jax.lax.scan(one_step, (tagged, zeros(regions, names)), steps, reverse=True)
    return tagged, out


@partial(jax.jit, static_argnames="physics")
def adjoint(value, regions, data: Weather, steps: Steps, grid, dt, physics: Physics = Physics()):
    """Where did rain in the regions evaporate? With the exact transpose of `forward`.

    `value` is the part of the water at each place that will rain out in the region (while
    tagging). Multiplied with any amount of water that enters the atmosphere, it gives the
    part of the rain that comes from there. This gives a complete budget of the rain:

    - e_track: from evaporation
    - appear: from water that is in the weather data for no reason that we know
      (changes that evaporation, rain and transport don't explain)
    - inflow: from water that was at the edge of the domain
    - what is left at the end: value * moisture, from water that was already there
    """

    def one_step(carry, now):
        value, out = carry
        c = prepare(weather_at(data, now), grid, dt, physics)

        def one_region(value, region):
            value = grid.interior * value
            source = {
                "e_track": c.evap[LOWER] * value[LOWER],
                "appear": (c.appear * value).sum(0),
                "tagged_precip": now.tagging * region * c.precip.sum(0),
            }
            value = transposed_step(value, now.tagging * region, c, grid, physics.periodic)
            source["inflow"] = ((1 - grid.interior) * value * c.s).sum(0)
            return value, source

        value, new = jax.vmap(one_region)(value, regions)
        return (value, total(out, new)), None

    names = ["e_track", "appear", "tagged_precip", "inflow"]
    (value, out), _ = jax.lax.scan(one_step, (value, zeros(regions, names)), steps, reverse=True)
    return value, out
