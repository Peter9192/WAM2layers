"""Make a movie of the tracked moisture while a simulation runs."""

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation

from wam2layers.analysis.visualization import plot_map
from wam2layers.config import Config
from wam2layers.tracking.simulation import Simulation

logger = logging.getLogger(__name__)


def animate(config: Config, path, every="1h", fps=10):
    """Run the simulation, and save the tracked moisture in the atmosphere as a movie.

    No output files are written. A path ending in .gif needs nothing else; other
    formats, such as .mp4, need ffmpeg.

    Arguments:
        config: the settings of the experiment
        path: where to save the movie
        every: the time between the frames of the movie
        fps: the number of frames per second
    """
    from wam2layers.workflows import forcing_data

    sim = Simulation(forcing_data(config), config)
    steps = max(1, round(pd.Timedelta(every) / abs(sim.dt)))
    frames, times = [], []
    while not sim.finished:
        for _ in range(steps):
            if not sim.finished:
                sim.step()
        frames.append(sim.state.s_track.sum(axis=0).astype("float32"))
        times.append(sim.time)

    field = sim.output.s_track_restart[0].copy(data=frames[0])
    field.attrs = {"long_name": "tracked moisture", "units": "mm"}
    vmax = np.quantile(np.array(frames), 0.999) or 1
    ax = plot_map(field, sim.tagging_region, vmin=0, vmax=vmax)
    mesh = ax.collections[0]
    title = "Tracked moisture in the atmosphere, {}"

    def update(i):
        mesh.set_array(frames[i].ravel())
        ax.set_title(title.format(times[i].strftime("%Y-%m-%d %H:%M")), loc="left")
        return [mesh]

    animation = FuncAnimation(ax.figure, update, frames=len(frames), blit=False)
    animation.save(path, fps=fps, dpi=80)
    plt.close(ax.figure)
    logger.info(f"Movie with {len(frames)} frames written to {path}.")
