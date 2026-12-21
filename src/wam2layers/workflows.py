"""The workflows of the command line, as functions for scripts and notebooks."""

import logging

from wam2layers.config import Config
from wam2layers.tracking import io
from wam2layers.tracking.simulation import Simulation

logger = logging.getLogger(__name__)


def track(config: Config) -> None:
    """Track moisture with the forcing data in the config, and write the output."""
    s_track = io.restart_state(config) if config.restart else None
    sim = Simulation(io.forcing_data(config), config, s_track=s_track)
    logger.info(f"Output will be written to {config.output_folder.absolute()}.")
    for time, output in sim.run():
        with sim.profile("writing"):
            io.write_output(output, time, config)
