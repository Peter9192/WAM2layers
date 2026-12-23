"""Text for the methods section, and what to cite."""

import re

from wam2layers.settings import settings

REFERENCES = {
    "10.5194/gmd-18-4335-2025": "Kalverla, P., Benedict, I., Weijenborg, C., and van der Ent, "
    "R. J.: Atmospheric moisture tracking with WAM2layers v3, Geosci. Model Dev., 18, "
    "4335-4352, 2025.",
    "10.5281/zenodo.7010594": "The WAM2layers code (choose the DOI of the version you used).",
    "10.1002/qj.3803": "Hersbach, H., et al.: The ERA5 global reanalysis, Q. J. R. Meteorol. "
    "Soc., 146, 1999-2049, 2020.",
    "10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0.v1": "Bakels, L., van der Ent, R. J., "
    "Wang-Erlandsson, L., and Kalverla, P.: WAM2layers preprocessed data, 4TU.ResearchData, "
    "2025.",
    "10.4121/f9572240-f179-4338-9e1b-82c5598529e2.v1": "Input data of the Eifel example, "
    "4TU.ResearchData.",
}


def methods(result):
    """A first version of the methods section, with the settings and references.

    It says what the model did. Why that is a good choice is up to you.
    """
    kept = settings(result)
    run, data, extra = kept["track"], kept["data"], kept["extra"]
    backward = run["direction"] == "backward"
    region = run["region"]
    if isinstance(region, list):
        region = "a box of {} to {} degrees east and {} to {} degrees north".format(
            *(f"{region[i]:g}" for i in (0, 2, 1, 3))
        )
    else:
        region = f"the region in {region}"
    event = extra.get("event_exact", run["event"])
    text = [
        f"We used the moisture tracking model WAM2layers (version {kept['wam2layers']}) to "
        + (
            "find where the rain evaporated"
            if backward
            else "find where the evaporation rained out"
        )
        + f" for {region}, from {event[0]} to {event[1]} UTC.",
        f"The input was {data['source']} ({data['grid']}; {data['domain'][0]:g} to "
        f"{data['domain'][2]:g} degrees east, {data['domain'][1]:g} to {data['domain'][3]:g} "
        "degrees north).",
    ]
    if "tracked_exact" in extra:
        first, last = extra["tracked_exact"]
        way = f"back from {last} to {first}" if backward else f"from {first} to {last}"
        text.append(f"The water was followed {way}, with a time step of {run['timestep']:g} s.")
    else:
        text.append(
            f"We did one run for each period of {extra['every']}, and followed the water for "
            f"{run['lead']} {'before' if backward else 'after'} it."
        )
    text.append(f"The extra vertical mixing was {run['kvf']:g} times the net vertical flux (kvf).")
    if extra.get("limited_percent", 0) >= 0.1:
        text.append(
            f"Horizontal fluxes were limited for numerical stability in "
            f"{extra['limited_percent']:.1f}% of the grid cells and time steps."
        )
    if run["like_v3"]:
        text.append(
            "Precipitation and evaporation were neglected in the vertical flux, as in version 3."
        )
    if not run["check"]:
        text.append("The checks of the input data were switched off.")

    dois = ["10.5194/gmd-18-4335-2025", "10.5281/zenodo.7010594"]
    dois += [d for d in re.findall(r"10\.\d{4,}/[^\s,;]+", data["references"]) if d not in dois]
    cite = [f"- {REFERENCES.get(d, '')} https://doi.org/{d}".replace("  ", " ") for d in dois]
    notice = []
    if "ERA5" in data["source"]:
        year = data["period"][1][:4]
        notice = ["", f"Contains modified Copernicus Climate Change Service information {year}."]
    return "\n".join([" ".join(text), "", "References", *cite, *notice])
