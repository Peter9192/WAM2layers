"""Translates a WAM2layers configuration file to a set of BMI components."""

import json
from datetime import timedelta

import pandas as pd

from wam2layers.bmi.land import REGION, Land
from wam2layers.bmi.variables import FLUXES, TAG, TRACKED_STATES
from wam2layers.config import Config
from wam2layers.preprocessing import arco, era5
from wam2layers.tracking.io import output_path

PYTHON_ENGINE = "wam2layers.bmi.tracker:Tracker"


def tracking(config: Config, engine: str = PYTHON_ENGINE) -> dict:
    """Return the composition for a tracking experiment."""
    experiment = json.loads(config.to_string())
    period = {
        "direction": config.tracking_direction,
        "start_date": experiment["tracking_start_date"],
        "end_date": experiment["tracking_end_date"],
        "calendar": config.calendar,
        "timestep": config.timestep,
    }
    steps = (
        config.tracking_end_date - config.tracking_start_date
    ).total_seconds() // config.timestep

    domain = config.tracking_domain
    composition: dict = {
        "components": {
            "forcing": {
                "class": "wam2layers.bmi.forcing:Forcing",
                "config": {
                    "folder": experiment["preprocessed_data_folder"],
                    "domain": str(domain) if domain else None,
                    "input_frequency": config.input_frequency,
                    **period,
                },
            },
            "tagging": {
                "class": "wam2layers.bmi.tagging:Tagging",
                "grid_from": "forcing",
                "config": {
                    "region": experiment["tagging_region"],
                    "tagging_start_date": experiment["tagging_start_date"],
                    "tagging_end_date": experiment["tagging_end_date"],
                    "output_folder": experiment["output_folder"],
                    **period,
                },
            },
            "tracker": {
                "class": engine,
                "grid_from": "forcing",
                "config": {
                    "timestep": config.timestep,
                    "end_time": steps * config.timestep,
                    "direction": config.tracking_direction,
                    "kvf": config.kvf,
                    "periodic_boundary": config.periodic_boundary,
                },
            },
            "output": {
                "class": "wam2layers.bmi.output:Output",
                "grid_from": "forcing",
                "config": {"experiment": experiment},
            },
        }
    }
    if config.restart:
        forward = config.tracking_direction == "forward"
        date = config.tracking_start_date if forward else config.tracking_end_date
        restart = {
            "component": "tracker",
            "file": output_path(date, config),
            "variables": {
                f"{key}_restart": var.name for key, var in TRACKED_STATES.items()
            },
        }
        composition["initial_values"] = [restart]
    return composition


def with_land(composition: dict, **settings) -> dict:
    """Add a land surface to a forward tracking experiment."""
    components = dict(composition["components"])
    tracker, output = components.pop("tracker"), components.pop("output")
    period = {key: tracker["config"][key] for key in ("timestep", "end_time")}
    land = {
        "class": "wam2layers.bmi.land:Land",
        "grid_from": "forcing",
        "config": {**period, **settings},
    }
    tag, evap = TAG["tag"].name, FLUXES["evap"].name
    links = [
        {"from": f"tagging.{tag}", "to": f"land.{REGION['region'].name}"},
        {"from": f"land.{tag}", "to": f"tracker.{tag}"},
        {
            "from": f"land.{Land.outputs['evap_actual'].name}",
            "to": f"tracker.{evap}",
        },
    ]
    # The order matters: see the documentation of Land
    components.update(land=land, tracker=tracker, output=output)
    return {**composition, "components": components, "links": links}


def preprocessing(config: Config, source: str) -> dict:
    """Return the composition for preprocessing."""
    experiment = json.loads(config.to_string())
    period = {
        "start_date": experiment["preprocess_start_date"],
        "end_date": experiment["preprocess_end_date"],
        "calendar": config.calendar,
        "input_frequency": config.input_frequency,
    }
    attributes = {"ERA5": era5.PREPROCESS_ATTRS, "ARCO": arco.PREPROCESS_ATTRS}
    return {
        "components": {
            "raw": {
                "class": "wam2layers.bmi.raw:RawData",
                "config": {"source": source, "experiment": experiment, **period},
            },
            "files": {
                "class": "wam2layers.bmi.raw:PreprocessedFiles",
                "grid_from": "raw",
                "config": {
                    "folder": experiment["preprocessed_data_folder"],
                    "attributes": attributes.get(source, {}),
                    **period,
                },
            },
        }
    }


def one_day_each(config: Config) -> list[Config]:
    """Split the preprocessing into parts that can run at the same time."""
    start, end = config.preprocess_start_date, config.preprocess_end_date
    parts = []
    while start <= end:
        midnight = start.replace(hour=0, minute=0) + timedelta(days=1)
        last = midnight - pd.Timedelta(config.input_frequency)
        dates = {"preprocess_start_date": start, "preprocess_end_date": min(last, end)}
        parts.append(config.model_copy(update=dates))
        start = midnight
    return parts
