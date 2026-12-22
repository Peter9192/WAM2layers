"""The settings: one YAML file for preprocessing, tracking and analysis.

A config has a section for each kind of data (`raw_data`, `forcing_data`) and the
settings of the tracking at the top level; see `run.Config`.
"""

from wam2layers.config.atmosphere import RawDataSettings
from wam2layers.config.forcing import LAYER_SETTINGS, ForcingSettings
from wam2layers.config.run import Config
from wam2layers.config.settings import BoundingBox, Settings
from wam2layers.config.upgrade import upgrade_v3

__all__ = [
    "LAYER_SETTINGS",
    "BoundingBox",
    "Config",
    "ForcingSettings",
    "RawDataSettings",
    "Settings",
    "upgrade_v3",
]
