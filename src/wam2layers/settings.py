"""How was this made? Settings travel with results and figures."""

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

__version__ = "4.0.0a1"


def describe_data(data):
    """What we need to recognise the input data later."""
    times, lat, lon = data.indexes["time"], data.latitude.values, data.longitude.values
    # Three moments are enough to see that data is different, and quick for large data
    moments = data.isel(time=sorted({0, len(times) // 2, len(times) - 1}))
    content = hashlib.sha1()
    for name in sorted(n for n in data.data_vars if set(data[n].dims) >= {"time", "latitude"}):
        content.update(np.ascontiguousarray(moments[name].values.astype("float32")))
    return {
        "source": data.attrs.get("source", "unknown"),
        "references": data.attrs.get("references", ""),
        "period": [str(times[0]), str(times[-1])],
        "grid": f"{len(lat)} x {len(lon)} cells of {abs(lat[1] - lat[0]):.4g} x "
        f"{abs(lon[1] - lon[0]):.4g} degrees, every "
        f"{(times[1] - times[0]).total_seconds() / 3600:g} h",
        "domain": [round(float(x), 4) for x in (lon.min(), lat.min(), lon.max(), lat.max())],
        "fingerprint": content.hexdigest()[:12],
    }


def to_attrs(track, data, extra=None):
    """Attributes for a result. JSON, because netCDF attributes can't be nested."""
    region = track["region"]
    if isinstance(region, xr.DataArray):
        content = hashlib.sha1(np.ascontiguousarray(region.values.astype("float32")))
        region = f"array {content.hexdigest()[:12]}: see the variable 'region' of the result"
    elif isinstance(region, (str, Path)):
        region = str(region)
    else:
        region = [float(x) for x in region]
    track = dict(track, region=region, event=[str(t) for t in track["event"]])
    return {
        "title": "Moisture tracking with WAM2layers",
        "settings": json.dumps(
            {
                "track": track,
                "data": data,
                "extra": extra or {},
                "wam2layers": __version__,
                "made": f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
            }
        ),
    }


def settings(source):
    """The settings of a result, or of a file with a result or figure.

    Repeat a run with `track(data, **settings("figure1.png")["track"])`.
    """
    if isinstance(source, xr.Dataset):
        attrs, where = source.attrs, "this dataset"
    elif isinstance(source, dict):
        attrs, where = source, "these attributes"
    else:
        path = Path(source)
        where = f"'{path}'"
        if not path.exists():
            raise FileNotFoundError(f"There is no file '{path}' (looked in {Path.cwd()}).")
        if path.suffix == ".nc":
            with xr.open_dataset(path) as ds:
                attrs = dict(ds.attrs)
        else:
            attrs = _from_figure(path)
    if "settings" not in attrs:
        raise ValueError(
            f"There are no settings in {where}. Results of track() have them, and figures "
            "that were saved with savefig()."
        )
    return json.loads(attrs["settings"])


def savefig(fig, path, result, **options):
    """Save a figure as png or pdf, with the settings of the result inside."""
    key = {".png": "Description", ".pdf": "Subject"}.get(Path(path).suffix)
    if key is None:
        raise ValueError(f"I can keep settings in .png and .pdf files, not in '{path}'.")
    kept = json.dumps(settings(result))
    fig.savefig(path, **{"dpi": 300, "bbox_inches": "tight", **options, "metadata": {key: kept}})


def _from_figure(path):
    if path.suffix == ".png":
        from PIL import Image

        with Image.open(path) as image:
            text = getattr(image, "text", {}).get("Description", "")
    elif path.suffix == ".pdf":
        found = re.search(rb"/Subject \((.*?)(?<!\\)\)", path.read_bytes(), re.S)
        text = re.sub(r"\\(.)", r"\1", found[1].decode("latin1")) if found else ""
    else:
        raise ValueError(f"I can read settings from .nc, .png and .pdf files, not '{path}'.")
    return {"settings": text} if '"track"' in text else {}
