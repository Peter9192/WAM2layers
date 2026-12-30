"""Run commands in the tests, as you would on the command line."""

from pathlib import Path

import yaml

from wam2layers.cli import app


def run(*command) -> None:
    """Run a command, such as run("track", "config.yaml")."""
    words = [str(word) for word in command]
    app.meta(words, exit_on_error=False, result_action="return_value")


def write_config(file, example, **changes) -> None:
    """Write a config file: that of an example, with some other settings."""
    settings = yaml.safe_load(Path(example).read_text())
    for name, value in changes.items():
        settings[name] = str(value) if isinstance(value, Path) else value
    Path(file).write_text(yaml.safe_dump(settings))
