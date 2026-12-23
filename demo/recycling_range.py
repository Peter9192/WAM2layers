"""How much does recycled rain depend on the size of the land stores, which we guessed?

    uv run --extra bmi python demo/recycling_range.py <folder with the Eiffel reference>

Follows evaporation from the box [0, 44, 10, 52] forward, for the whole period, with several
land surfaces. The result is the extra tracked rain, compared with a run without land.
"""

import logging
import sys
import tempfile
from pathlib import Path

import yaml

from wam2layers.bmi import compose, coupler
from wam2layers.bmi.land import Land
from wam2layers.config import Config


class InstantLand(Land):
    """Evaporation comes from this period's rain only, as in the cascade of linear-jax.

    Old water in the soil is ignored: only new rain can evaporate, while it lasts.
    """

    def setup(self, *args, **kwargs):
        super().setup(*args, **{**kwargs, "skin_capacity": 1e9, "soil_water": 1e9})
        self.soil_capacity = 1e12


def rain(composition, folder):
    model = coupler.Coupler(composition, folder)
    model.run()
    v = model.components["tracker"].values
    total = float((v["left_lower"] + v["left_upper"]).sum())
    model.finalize()
    return total


def main():
    logging.disable(logging.WARNING)
    folder = Path(sys.argv[1]).absolute()
    work = Path(tempfile.mkdtemp())
    settings = yaml.safe_load((folder / "config-eiffel.yaml").read_text())
    settings.update(
        preprocessed_data_folder=folder / "preprocessed_data",
        output_folder=work,
        tracking_direction="forward",
        tagging_region=[0, 44, 10, 52],
        tagging_start_date=settings["tracking_start_date"],
        tagging_end_date=settings["tracking_end_date"],
    )
    config = Config(**settings)
    alone = rain(compose.tracking(config), work / "c")
    print(f"without land: {alone:.0f}", flush=True)
    options = {
        "skin 1, soil 50 mm (demo)": dict(skin_capacity=1.0, soil_water=50.0),
        "skin 0, soil 50 mm": dict(skin_capacity=0.0, soil_water=50.0),
        "skin 0, soil 300 mm": dict(
            skin_capacity=0.0, soil_water=300.0, soil_capacity=500.0
        ),
        "skin 3, soil 50 mm": dict(skin_capacity=3.0, soil_water=50.0),
    }
    for label, option in options.items():
        total = rain(compose.with_land(compose.tracking(config), **option), work / "c")
        print(f"{label:28} {total / alone - 1:+.1%}", flush=True)
    instant = compose.with_land(compose.tracking(config))
    instant["components"]["land"]["class"] = "__main__:InstantLand"
    total = rain(instant, work / "c")
    print(f"{'new rain first, no limit':28} {total / alone - 1:+.1%}", flush=True)


if __name__ == "__main__":
    main()
