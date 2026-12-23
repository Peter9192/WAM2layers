"""Run the functions of wam2layers.tracking itself on a Case, without files."""

from types import SimpleNamespace

import numpy as np
import xarray as xr

from wam2layers.numerics.case import load_case
from wam2layers.tracking.backtrack import backtrack
from wam2layers.tracking.core import calculate_fz, stabilize_fluxes
from wam2layers.tracking.forwardtrack import forwardtrack
from wam2layers.utils.grid import get_grid_info

VERIFY = "tests/test_data/verify_output"
NAMES = {
    True: ("e_track", "tagged_precip"),
    False: ("p_track_upper", "p_track_lower", "tagged_evap"),
}


def rhine():
    """Six hours of rain, tracked back over 18 hours, on 41 x 41 cells."""
    return load_case(
        "tests/test_data/config_rhine.yaml", root=".", data=f"{VERIFY}/preprocessed_data"
    ).but(end=18 * 3600.0)


def dataset(case, **variables):
    coords = {"latitude": case.lat, "longitude": case.lon}
    return xr.Dataset(
        {k: (("latitude", "longitude"), np.array(v)) for k, v in variables.items()}, coords
    )


def states(case, t):
    s = case.at("s", t)
    return dataset(case, s_upper=s[0], s_lower=s[1])


def track_with_wam2layers(case, m0=None):
    """The time loop of run_experiment, with its own functions for the numerics."""
    config = SimpleNamespace(
        timestep=case.timestep, kvf=case.kvf, periodic_boundary=case.periodic
    )
    quiet = SimpleNamespace(track_stability_correction=lambda *args: None)
    zero = np.zeros(case.tag.shape)
    m0 = [zero, zero] if m0 is None else m0
    output = dataset(
        case,
        s_track_upper_restart=m0[0],
        s_track_lower_restart=m0[1],
        losses=zero,
        gains=zero,
        **{name: zero for name in NAMES[case.backward]},
    )
    for t0, t1 in case.steps():
        th = 0.5 * (t0 + t1)
        S0, S1 = states(case, t0), states(case, t1)
        fx, fy = case.at("fx", th), case.at("fy", th)
        F = dataset(
            case, fx_upper=fx[0], fx_lower=fx[1], fy_upper=fy[0], fy_lower=fy[1],
            evap=case.at("evap", th), precip=case.at("precip", th),
        )  # fmt: skip
        _, dy, dx = get_grid_info(F)
        for level in ["upper", "lower"]:
            F["fx_" + level] *= dy
            F["fy_" + level] *= dx
        stabilize_fluxes(F, S1 if case.backward else S0, quiet, config, None)
        F["f_vert"] = calculate_fz(F, S0, S1, config.timestep, config.kvf)
        tag = case.tag * case.is_tagged(t0, t1)
        step = backtrack if case.backward else forwardtrack
        step(F, S1, S0, tag, output, config)
    fields = {name: output[name].values for name in output}
    fields["m"] = np.stack([fields["s_track_upper_restart"], fields["s_track_lower_restart"]])
    fields["total"] = fields["m"].sum(axis=0) + fields["losses"] - fields["gains"]
    fields["total"] += sum(fields[n] for n in ("e_track", "p_track_upper", "p_track_lower") if n in fields)
    return fields
