"""Output data: what happened to the tracked moisture, at each output time.

Make it with one of these functions, not with OutputData itself:

    output = wam2layers.track.track(forcing, config)  # made as the run goes
    output = open_folder("./output_data", "backtrack")
    output = open_url(url, "backtrack", times)
    output = download(url, "./output_data", "backtrack", times)

    output.at(time)  # one output time, as in the file
    for time, ds in output: ...  # all of them, in the order of the run
    output.save(folder)  # writes the files, gives the output in the folder
"""

from wam2layers.output.data import (
    OutputData,
    direction_of,
    download,
    file_name,
    formatted,
    open_folder,
    open_url,
    restart_state,
)

__all__ = [
    "OutputData",
    "direction_of",
    "download",
    "file_name",
    "formatted",
    "open_folder",
    "open_url",
    "restart_state",
]
