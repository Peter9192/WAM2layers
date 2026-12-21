"""The workflows of the command line, as functions for scripts and notebooks."""

import logging

from wam2layers.config import Config
from wam2layers.tracking import io
from wam2layers.tracking.io import ForcingData
from wam2layers.tracking.simulation import Simulation

logger = logging.getLogger(__name__)


def track(config: Config, forcing_data: ForcingData | None = None) -> None:
    """Track moisture, and write the output.

    Arguments:
        config: the settings of the experiment
        forcing_data: by default, the preprocessed data in the config
    """
    s_track = io.restart_state(config) if config.restart else None
    forcing_data = forcing_data or io.forcing_data(config)
    sim = Simulation(forcing_data, config, s_track=s_track)
    logger.info(f"Output will be written to {config.output_folder.absolute()}.")
    for time, output in sim.run():
        with sim.profile("writing"):
            io.write_output(output, time, config)
