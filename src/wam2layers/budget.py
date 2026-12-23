"""Numbers for in the text: what happened to all the water of an event?"""

import numpy as np
import pandas as pd
import xarray as xr

from wam2layers.grid import land_fraction
from wam2layers.settings import settings

FOUND = ["the region itself", "other land", "other sea"]
NOT_FOUND = ["outside the domain", "still in the air", "cut off", "added (-)"]


def totals(result):
    """One map for each variable: add up the periods. The tracked water is that of the end."""
    if "time" not in result.dims:
        return result
    backward = "tagged_precip" in result
    states = ["s_track_upper", "s_track_lower"]
    with xr.set_options(keep_attrs=True):
        summed = result.drop_vars([*states, "region"]).sum("time")
    last = result[states].isel(time=0 if backward else -1, drop=True)
    return summed.merge(last).assign(region=result.region)


def _terms(result):
    """Water in each term of the budget in kg, as a dict."""
    r = totals(result)
    backward = "tagged_precip" in r
    found = r.e_track if backward else r.p_track
    land = xr.DataArray(land_fraction(r), dims=("latitude", "longitude"))

    def total(field):
        return float((field * r.area).sum())

    return {
        "tagged": total(r.tagged_precip if backward else r.tagged_evap),
        "the region itself": total(found * r.region),
        "other land": total(found * (1 - r.region) * land),
        "other sea": total(found * (1 - r.region) * (1 - land)),
        "outside the domain": total(r.left_domain),
        "still in the air": total(r.s_track_upper + r.s_track_lower),
        "cut off": total(r.lost),
        "added (-)": -total(r.gained),
        "region area": total(r.region),
    }


def budget(result):
    """What happened to the water of one event: a table in %, mm over the region, and km3.

    Backward the rows say where the rain came from, forward where the evaporation went. "Cut
    off" and "added" is water that the calculation had to remove or invent; if that isn't
    close to zero, something is wrong. For many runs, see compare().
    """
    if "event" in result.dims:
        raise ValueError(
            f"This has {result.sizes['event']} runs. Use compare(runs) for a table with one row "
            "for each run, or budget(runs.isel(event=0)) for one of them."
        )
    terms = _terms(result)
    tagged, area = terms.pop("tagged"), terms.pop("region area")
    if not tagged > 0:
        raise ValueError(
            "Nothing was tagged: there was no "
            f"{'rain' if 'tagged_precip' in result else 'evaporation'} in the region during "
            f"the event ({' to '.join(settings(result)['track']['event'])})."
        )
    kg = pd.Series(terms)
    kg["total"] = kg.sum()
    table = pd.DataFrame({"%": 100 * kg / tagged, "mm": kg / area, "km3": kg / 1e12})
    table.index.name = "from" if "tagged_precip" in result else "to"
    return table.round({"%": 1, "mm": 2, "km3": 3}) + 0.0  # no -0.0


def compare(runs):
    """One row for each run: the water that was tagged (mm), and what happened to it (%).

    Arguments:
        runs: result of track_each(), or a dict with names and results of track()
    """
    if isinstance(runs, xr.Dataset):
        if "event" not in runs.dims:
            raise ValueError("This is one run: use budget(result).")
        times = runs.indexes["event"]
        items = [(t, runs.sel(event=t)) for t in times]
    else:
        items = list(runs.items())
    rows = {}
    for name, result in items:
        terms = _terms(result)
        tagged, area = terms.pop("tagged"), terms.pop("region area")
        rows[name] = {"tagged (mm)": tagged / area} | {
            term: 100 * kg / tagged if tagged > 0 else np.nan for term, kg in terms.items()
        }
    table = pd.DataFrame(rows).T
    if isinstance(runs, xr.Dataset):
        table.index = times
    return table.round(2) + 0.0  # no -0.0


def all_events(runs):
    """All events together, as if they were one: events with more rain count more."""
    if "event" not in runs.dims:
        return runs
    with xr.set_options(keep_attrs=True):
        return runs.drop_vars("region").sum("event").assign(region=runs.region)


def sentence(result):
    """The result in words. Check it, and make it your own."""
    result = all_events(result)
    table = budget(result)
    percent, mm = table["%"], table["mm"]["total"]
    kept = settings(result)
    backward = kept["track"]["direction"] == "backward"
    when = _period(*kept["extra"].get("event_exact", kept["track"]["event"]))
    outside, unknown = percent["outside the domain"], percent["still in the air"]
    if backward:
        text = (
            f"Of the {mm:.1f} mm of rain that fell on the region {when}, "
            f"{percent['the region itself']:.0f}% evaporated in the region itself, "
            f"{percent['other land']:.0f}% from other land and {percent['other sea']:.0f}% from "
            f"sea. Another {outside:.0f}% entered from outside the domain, and "
            f"for {unknown:.0f}% the source wasn't found, because it was in the air already when "
            "the tracking period started."
        )
    else:
        text = (
            f"Of the {mm:.1f} mm that evaporated in the region {when}, "
            f"{percent['the region itself']:.0f}% rained out in the region itself, "
            f"{percent['other land']:.0f}% over other land and {percent['other sea']:.0f}% over "
            f"sea. Another {outside:.0f}% left the domain, and {unknown:.0f}% was "
            "still in the air when the tracking period ended."
        )
    error = abs(percent["cut off"] + percent["added (-)"])
    if error >= 1:
        text += f" Careful: {error:.0f}% of the water was cut off or added by the calculation."
    return text


def _period(start, end):
    """In words. Midnight at the end means that the day before is the last one."""
    start, end = str(start).replace("T", " "), str(end).replace("T", " ")
    whole_days = start.endswith("00:00:00") and end.endswith("00:00:00")
    if not whole_days:
        return f"from {_date(start)}, {start[11:16]} to {_date(end)}, {end[11:16]} UTC"
    last = str(np.datetime64(end[:10]) - np.timedelta64(1, "D"))
    if last == start[:10]:
        return f"on {_date(start)}"
    first = _date(start)
    if last[:7] == start[:7]:
        first = first.split()[0]
    return f"from {first} to {_date(last)} (whole days in UTC)"


def _date(text):
    """2021-07-13 00:00:00 -> 13 July 2021."""
    months = (
        "January February March April May June July August September October November December"
    ).split()
    year, month, day = text[:10].split("-")
    return f"{int(day)} {months[int(month) - 1]} {int(year)}"
