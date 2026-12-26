import pandas as pd

from wam2layers.config import Config
from wam2layers.utils.calendar import CfDateTime


def get_times(config: Config) -> list[CfDateTime]:
    """Return the start of each timestep and the end of the last one.

    They are in the order of the tracking, so backward tracking starts at the end date.
    """
    dt = pd.Timedelta(seconds=config.timestep)
    n_steps = (config.tracking_end_date - config.tracking_start_date) // dt
    if config.tracking_direction == "backward":
        return [config.tracking_end_date - i * dt for i in range(n_steps + 1)]
    return [config.tracking_start_date + i * dt for i in range(n_steps + 1)]
