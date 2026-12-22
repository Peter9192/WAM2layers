"""Tracking: from forcing data to output data.

    output = track(forcing, config)  # OutputData, made as the run goes
    output.save(folder)

    output = run(config)  # as the config says: forcing data, restart, output folder

For a run step by step, see Simulation; the numerics are in model/.
"""

import numpy as np

from wam2layers import forcing as forcing_data
from wam2layers import output as output_data
from wam2layers.config import Config
from wam2layers.forcing import ForcingData
from wam2layers.output import OutputData
from wam2layers.track.simulation import Simulation

__all__ = ["Simulation", "run", "track"]


def track(
    forcing: ForcingData, config: Config, s_track: np.ndarray | None = None
) -> OutputData:
    """Track moisture through the forcing data; the output is made as it is asked for.

    Arguments:
        forcing: the forcing data, such as forcing.from_config(config)
        config: the settings of the experiment
        s_track: the tracked moisture at the start, [L, M, N]; by default none
    """

    def items():
        sim = Simulation(forcing, config, s_track=s_track)
        for time, output in sim.run():
            yield time, output_data.formatted(output, time, config)

    return OutputData(items, output_data.direction_of(config))


def run(config: Config, forcing: ForcingData | None = None) -> OutputData:
    """Track moisture as the config says, and write the output to output_data."""
    s_track = output_data.restart_state(config) if config.restart else None
    forcing = forcing or forcing_data.from_config(config)
    output = track(forcing, config, s_track)
    return output.save(config.output_data)
