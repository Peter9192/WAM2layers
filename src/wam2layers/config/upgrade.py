"""Read the settings of a WAM2layers v3 config into the sections of this one."""

from wam2layers.config.forcing import LAYER_SETTINGS

V3_RAW = {"filename_template": "location", "calendar": "calendar"}
V3_RAW |= {name: name for name in ["input_frequency", "level_type", "levels"]}
V3_FORCING = {"preprocess_start_date": "start_date", "preprocess_end_date": "end_date"}
V3_FORCING |= {name: name for name in LAYER_SETTINGS}
V3_FORCING |= {name: name for name in ["parallel_preprocess", "parallel_processes"]}


def upgrade_v3(settings: dict) -> dict:
    """Return the settings of a v3 config in the sections of this one.

    The preprocessed data folder becomes the store, or the source if it is a URL.
    """
    settings = dict(settings)
    raw = {new: settings.pop(old) for old, new in V3_RAW.items() if old in settings}
    forcing = {
        new: settings.pop(old) for old, new in V3_FORCING.items() if old in settings
    }
    if "preprocessed_data_folder" in settings:
        folder = str(settings.pop("preprocessed_data_folder"))
        forcing["source" if folder.startswith("http") else "store"] = folder
    if "output_folder" in settings:
        settings["output_data"] = settings.pop("output_folder")
    return settings | {"raw_data": raw, "forcing_data": forcing}
