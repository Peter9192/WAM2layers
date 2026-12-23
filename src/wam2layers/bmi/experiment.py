"""A complete tracking experiment as one BMI component, for tools that want to run it."""

from pathlib import Path

from bmipy import Bmi

from wam2layers.bmi import compose
from wam2layers.bmi.coupler import Coupler
from wam2layers.config import Config


def _of_tracker(function: str):
    """Make a method that passes the question on to the tracker."""

    def method(self, *args):
        return getattr(self.tracker, function)(*args)

    return method


class Experiment(Bmi):
    """Initialize it with an ordinary WAM2layers configuration file.

    Its variables are those of the tracker. Setting the ones that come from the forcing has
    no effect, because they are replaced before the next update.
    """

    # First let the tracker answer everything, then replace what is about the whole
    for _name in Bmi.__abstractmethods__:
        vars()[_name] = _of_tracker(_name)

    def initialize(self, config_file: str) -> None:
        config = Config.from_yaml(config_file)
        folder = Path(config.output_folder) / "components"
        self.coupler = Coupler(compose.tracking(config), folder)
        self.tracker = self.coupler.components["tracker"]

        # Units of time can say when it started, but not that the calendar goes backward
        forward = config.tracking_direction == "forward"
        start = f"{config.tracking_start_date:%Y-%m-%d %H:%M:%S}"
        self.time_units = f"seconds since {start}" if forward else "s"

    def update(self) -> None:
        self.coupler.update()

    def update_until(self, time: float) -> None:
        while self.get_current_time() < time - 1e-6:
            self.update()

    def finalize(self) -> None:
        self.coupler.finalize()

    def get_component_name(self) -> str:
        return "WAM2layers experiment"

    def get_time_units(self) -> str:
        return self.time_units
