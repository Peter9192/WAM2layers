"""One map. In its own file, so that a change in library.py doesn't change the records of figures."""

from ..flow import budget


def picture(output, name="found"):
    """A map of one variable, added up over time, tags and layers; a line around what was tagged."""
    from matplotlib.figure import Figure  # an extra: reading a figure doesn't need it

    grid = {"latitude", "longitude"}
    field, tag = (output[n].sum(set(output[n].dims) - grid) for n in (name, "tagged"))
    shape = output.sizes["latitude"] / output.sizes["longitude"]
    figure = Figure(
        figsize=(6.4, 1.2 + 5.2 * min(max(shape, 0.35), 1.1)), layout="constrained", dpi=120
    )
    axes = figure.subplots()
    top = float(field.quantile(0.995)) or float(field.max()) or 1.0
    image = axes.pcolormesh(field.longitude, field.latitude, field, cmap="Blues", vmin=0, vmax=top)
    axes.contour(tag.longitude, tag.latitude, tag > 0, levels=[0.5], colors="0.15", linewidths=1)
    figure.colorbar(image, label=f"{name.replace('_', ' ')} [kg m-2]", extend="max", shrink=0.9)
    kg = budget(output)
    part = float(kg[name].sum() / kg.tagged.sum()) if name in kg and name != "tagged" else None
    which = "rain" if output.attrs.get("direction") == "backward" else "evaporation"
    what = {
        "found": f"Origin of the {which}" if which == "rain" else "Where the evaporation rains out"
    }
    text = what.get(name, name.replace("_", " ").capitalize())
    axes.set_title(
        text + (f": {part:.1%} of it is on this map" if part is not None else ""), size=10
    )
    axes.set(xlabel="longitude (line: what was tagged)", ylabel="latitude")
    axes.spines[["top", "right"]].set_visible(False)
    return figure
