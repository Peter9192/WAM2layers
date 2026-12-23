"""Names and units of the variables that components exchange.

BMI asks for CSDMS standard names: `object__quantity`. The coupler connects an input to
the output with the same name. In our own code we use the short names on the left.
"""

from typing import NamedTuple


class Variable(NamedTuple):
    name: str
    units: str
    is_scalar: bool = False


UPPER = "atmosphere_layer~upper_water"
LOWER = "atmosphere_layer~lower_water"

# BMI has no way to say for which time a value is meant, so it has to be in the name.
STATES = {
    "s_upper_start": Variable(f"{UPPER}__start-of-step_mass-per-area", "kg m-2"),
    "s_lower_start": Variable(f"{LOWER}__start-of-step_mass-per-area", "kg m-2"),
    "s_upper_end": Variable(f"{UPPER}__end-of-step_mass-per-area", "kg m-2"),
    "s_lower_end": Variable(f"{LOWER}__end-of-step_mass-per-area", "kg m-2"),
}
FLUXES = {
    "fx_upper": Variable(f"{UPPER}__eastward_mass_transport", "kg m-1 s-1"),
    "fy_upper": Variable(f"{UPPER}__northward_mass_transport", "kg m-1 s-1"),
    "fx_lower": Variable(f"{LOWER}__eastward_mass_transport", "kg m-1 s-1"),
    "fy_lower": Variable(f"{LOWER}__northward_mass_transport", "kg m-1 s-1"),
    "precip": Variable("atmosphere_water__precipitation_mass_flux", "kg m-2 s-1"),
    "evap": Variable("land_surface_water__evaporation_mass_flux", "kg m-2 s-1"),
}
TAG = {"tag": Variable("atmosphere_water~entering__tagged_fraction", "1")}

TRACKED_STATES = {
    "s_track_upper": Variable(f"{UPPER}~tagged__mass-per-area", "kg m-2"),
    "s_track_lower": Variable(f"{LOWER}~tagged__mass-per-area", "kg m-2"),
}
# These work like a water meter: they only go up. Everybody can read them at any interval,
# and nobody has to reset them. "Leaving" is the tracked precipitation when tracking
# forward, and the tracked evaporation (going back into the surface) when tracking backward.
METERS = {
    "entered": Variable("atmosphere_water~tagged~entering__cumulative_mass", "kg m-2"),
    "left_upper": Variable(f"{UPPER}~tagged~leaving__cumulative_mass", "kg m-2"),
    "left_lower": Variable(f"{LOWER}~tagged~leaving__cumulative_mass", "kg m-2"),
    "losses": Variable("atmosphere_water~tagged~lost__cumulative_mass", "kg m-2"),
    "gains": Variable("atmosphere_water~tagged~gained__cumulative_mass", "kg m-2"),
}
DIAGNOSTICS = {
    "limited_fraction": Variable("model_grid~flux-limited__area_fraction", "1", True),
    "strongest_limit": Variable("model_flux-limiter__min_of_factor", "1", True),
}
