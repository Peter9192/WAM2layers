"""A simple land surface, to follow moisture over more than one precipitation cycle.

Without it, tagged water that rains out is gone. In reality some of it evaporates again and
travels on: cascading moisture recycling. This component remembers how much of the water on
and in the ground is tagged, so that what evaporates from it can be tagged again.
"""

import numpy as np

from wam2layers.bmi.component import Component
from wam2layers.bmi.variables import FLUXES, METERS, TAG, Variable

REGION = {"region": Variable("land_surface~tagged-region__area_fraction", "1")}
LAND = "land_surface_water"


class Land(Component):
    """Two stores of water in each grid cell, both well mixed.

    - The skin: water on leaves and the surface. Rain fills it first, up to
      `skin_capacity`, and it is the first to evaporate.
    - The soil: gets the rest of the rain, and starts with `soil_water`. Above
      `soil_capacity`, water runs off.

    The evaporation in the forcing is the demand. The soil gives what the skin can't, as
    long as it has water.

    A step starts with the rain of the previous step, because the tracker only knows after
    that step how much of it was tagged. Then follows the evaporation during this step.
    So this component should come before the tracker.

    There is no land mask: the sea is treated as if it were soil.
    """

    name = "WAM2layers land"
    inputs = {
        "precip": FLUXES["precip"],
        "evap": FLUXES["evap"],
        "left_lower": METERS["left_lower"],
        "left_upper": METERS["left_upper"],
        **REGION,
    }
    outputs = {
        **TAG,
        "evap_actual": Variable(f"{LAND}~actual__evaporation_mass_flux", "kg m-2 s-1"),
        "skin": Variable(f"{LAND}~skin__mass-per-area", "kg m-2"),
        "soil": Variable(f"{LAND}~soil__mass-per-area", "kg m-2"),
        "skin_tagged": Variable(f"{LAND}~skin~tagged__mass-per-area", "kg m-2"),
        "soil_tagged": Variable(f"{LAND}~soil~tagged__mass-per-area", "kg m-2"),
        "runoff_tagged": Variable(f"{LAND}~runoff~tagged__cumulative_mass", "kg m-2"),
        "recycled": Variable(
            f"{LAND}~tagged~evaporating-again__cumulative_mass", "kg m-2"
        ),
    }

    def setup(
        self, x, y, timestep, end_time,
        skin_capacity=1.0, soil_water=50.0, soil_capacity=150.0,
    ):  # fmt: skip
        self.allocate(x, y)
        self.timestep = timestep
        self.end_time = end_time
        self.skin_capacity = skin_capacity
        self.soil_capacity = soil_capacity
        self.values["soil"][:] = soil_water
        self.previous_rain = np.zeros_like(self.values["soil"])
        self.previous_meter = np.zeros_like(self.values["soil"])

    def step(self):
        v = self.values
        self._rain_of_previous_step()

        demand = v["evap"] * self.timestep
        from_skin = np.minimum(demand, v["skin"])
        from_soil = np.minimum(demand - from_skin, v["soil"])
        tagged = self._take("skin", from_skin) + self._take("soil", from_soil)
        total = from_skin + from_soil
        recycled_fraction = np.divide(
            tagged, total, out=np.zeros_like(total), where=total > 0
        )

        # In the tagging region everything that evaporates is tagged already
        v["tag"][:] = v["region"] + (1 - v["region"]) * recycled_fraction
        v["recycled"] += (1 - v["region"]) * tagged
        v["evap_actual"][:] = total / self.timestep
        self.previous_rain[:] = v["precip"] * self.timestep

    def _rain_of_previous_step(self):
        v, rain = self.values, self.previous_rain
        meter = v["left_lower"] + v["left_upper"]
        tagged = np.divide(
            meter - self.previous_meter, rain, out=np.zeros_like(rain), where=rain > 0
        )
        self.previous_meter = meter

        to_skin = np.minimum(rain, self.skin_capacity - v["skin"])
        v["skin"] += to_skin
        v["skin_tagged"] += to_skin * tagged
        v["soil"] += rain - to_skin
        v["soil_tagged"] += (rain - to_skin) * tagged
        v["runoff_tagged"] += self._take(
            "soil", np.maximum(v["soil"] - self.soil_capacity, 0)
        )

    def _take(self, store: str, amount: np.ndarray) -> np.ndarray:
        """Take water from a well mixed store. Return how much of it was tagged."""
        water, tagged_water = self.values[store], self.values[f"{store}_tagged"]
        tagged = np.divide(
            amount * tagged_water, water, out=np.zeros_like(water), where=water > 0
        )
        water -= amount
        tagged_water -= tagged
        return tagged
