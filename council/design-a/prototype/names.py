"""One list of all variables: unit, name and meaning. Files, documentation and citations read it here."""
PER = "Added up over the input interval that starts at `time`."
NAMES = {
    "water": ("kg m-2", "water in the air", "Water vapour (and cloud water, if the source has it) per layer; layer 0 is at the ground."),
    "east": ("kg m-1 s-1", "eastward water flux", "Water carried east through a layer, per metre of width."),
    "north": ("kg m-1 s-1", "northward water flux", "Water carried north through a layer, per metre of width."),
    "tagged": ("kg m-2", "tagged water", "The rain or evaporation that is followed. " + PER),
    "evaporation": ("kg m-2", "evaporation that becomes the tagged rain", "Origin of the tagged rain on the ground. " + PER),
    "rain": ("kg m-2", "rain from the tagged evaporation", "Where the tagged water falls, dew included. " + PER),
    "edge": ("kg m-2", "tagged water through the edge of the domain", "In the cell next to the edge. " + PER),
    "unexplained": ("kg m-2", "tagged water without explanation", "Water that the weather data gains or loses without a reason. " + PER),
    "air": ("kg m-2", "tagged water still in the air", "What is left when tracking stops, per layer."),
    "part": ("1", "tagged part", "0: not tagged, 1: all of it."),
    "area": ("m2", "area of a grid cell", "On a sphere with a radius of 6371 km."),
}
REFERENCES = ["Van der Ent et al. (2014), doi:10.5194/esd-5-471-2014", "WAM2layers, doi:10.5281/zenodo.7010594"]


def describe(data):
    """Add unit, name and meaning. A variable that isn't in the list can't be written."""
    unknown = set(data.data_vars) - set(NAMES)
    if unknown:
        raise ValueError(f"no unit and meaning for {', '.join(sorted(unknown))}: add them to names.py")
    data = data.copy()
    for name in set(data.variables) & set(NAMES):
        data[name].attrs = dict(zip(("units", "long_name", "description"), NAMES[name]))
    for name, unit in (("latitude", "degrees_north"), ("longitude", "degrees_east")):
        if name in data.coords:
            data[name].attrs = {"units": unit, "standard_name": name}
    return data
