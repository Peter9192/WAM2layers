"""The moisture tracking model itself. It reads no data and writes no files."""

import numpy as np

from wam2layers.bmi.component import Component
from wam2layers.bmi.variables import (
    DIAGNOSTICS,
    FLUXES,
    METERS,
    STATES,
    TAG,
    TRACKED_STATES,
)
from wam2layers.tracking.core import (
    horizontal_advection,
    keep_within_bounds,
    limit_horizontal_fluxes,
    vertical_exchange,
    vertical_flux,
)
from wam2layers.utils.grid import get_grid_info


class Tracker(Component):
    """Tracks tagged water forward or backward in time.

    Before each update, the inputs should have the water content of the atmosphere at the
    start and the end of the step, and the fluxes halfway. When tracking backward, the
    start of the step is the latest of the two on the calendar. The fluxes keep the sign
    that they have in the real world: the tracker reverses them.

    The tagged water is both input and output, so that a run can be continued.
    """

    name = "WAM2layers"
    inputs = {**STATES, **FLUXES, **TAG, **TRACKED_STATES}
    outputs = {**TRACKED_STATES, **METERS, **DIAGNOSTICS}

    def setup(self, x, y, timestep, end_time, direction, kvf, periodic_boundary):
        self.allocate(x, y)
        self.timestep = timestep
        self.end_time = end_time
        self.forward = direction == "forward"
        self.kvf = kvf
        self.periodic = periodic_boundary
        self.area, self.dy, self.dx = get_grid_info(self.y, self.x)

    def step(self):
        v, dt, area, periodic = self.values, self.timestep, self.area, self.periodic
        s_lower, s_upper = start = v["s_lower_start"], v["s_upper_start"]
        end = v["s_lower_end"], v["s_upper_end"]

        # Horizontal transport per grid cell, in kg s-1
        *lower_transport, factor_lower = limit_horizontal_fluxes(
            v["fx_lower"] * self.dy, v["fy_lower"] * self.dx, s_lower * area, dt
        )
        *upper_transport, factor_upper = limit_horizontal_fluxes(
            v["fx_upper"] * self.dy, v["fy_upper"] * self.dx, s_upper * area, dt
        )
        factor = np.minimum(factor_lower, factor_upper)
        v["limited_fraction"][:] = np.mean(factor < 1)
        v["strongest_limit"][:] = factor.min()

        s0, s1 = (start, end) if self.forward else (end, start)
        transport = (lower_transport, upper_transport)
        fz = vertical_flux(
            s0, s1, transport, v["precip"], v["evap"], area, dt, self.kvf, periodic
        )

        # Forward, tagged water enters with evaporation and leaves with precipitation.
        # Backward it is the other way around. Precipitation comes from both layers.
        share_lower = s_lower / (s_lower + s_upper)
        precip_lower = v["precip"] * share_lower
        precip_upper = v["precip"] - precip_lower
        if self.forward:
            sign = 1
            into_lower, into_upper = v["evap"], 0
            out_of_lower, out_of_upper = precip_lower, precip_upper
        else:
            sign = -1
            into_lower, into_upper = precip_lower, precip_upper
            out_of_lower, out_of_upper = v["evap"], 0

        # Concentration of tagged water
        c_lower = np.minimum(v["s_track_lower"] / s_lower, 1)
        c_upper = np.minimum(v["s_track_upper"] / s_upper, 1)

        downward = vertical_exchange(sign * fz, c_lower, c_upper, self.kvf)
        advection_lower, advection_upper = (
            horizontal_advection(c, sign * fx, sign * fy, periodic) / area
            for c, (fx, fy) in zip((c_lower, c_upper), transport)
        )
        entering_lower = v["tag"] * into_lower
        entering_upper = v["tag"] * into_upper
        leaving_lower = c_lower * out_of_lower
        leaving_upper = c_upper * out_of_upper

        lower = v["s_track_lower"] + dt * (
            advection_lower + downward + entering_lower - leaving_lower
        )
        upper = v["s_track_upper"] + dt * (
            advection_upper - downward + entering_upper - leaving_upper
        )
        lower, upper, losses, gains = keep_within_bounds(lower, upper, *end, periodic)

        v["s_track_lower"][:] = lower
        v["s_track_upper"][:] = upper
        v["entered"] += dt * (entering_lower + entering_upper)
        v["left_lower"] += dt * leaving_lower
        v["left_upper"] += dt * leaving_upper
        v["losses"] += losses
        v["gains"] += gains
