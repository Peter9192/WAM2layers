# /// script
# requires-python = ">=3.12"
# dependencies = ["pyshp", "shapely"]
# ///
"""Make a shapefile with the catchments of some rivers, to use as a tagging region.

uv run examples/catchments.py eiffel_rivers

This makes eiffel_rivers.shp in the current folder. The others are amazon and yarlung_zangbo, and it is
easy to add your own: see REGIONS. The shapes come from HydroBASINS (5 to 80 MB). Its licence
doesn't allow to share the shapes as such, so everybody has to run this. The credit that it asks for
is in a text file next to the shapes. If you publish something that you made with them, include that.
"""

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

import shapefile
import shapely

CREDIT = """\
{name} incorporates data from the HydroSHEDS version 1 database which is © World Wildlife Fund, Inc.
(2006-2022) and has been used herein under license. WWF has not evaluated the data as altered and
incorporated within {name}, and therefore gives no warranty regarding its accuracy, completeness,
currency or suitability for any particular purpose. Portions of the HydroSHEDS v1 database
incorporate data which are the intellectual property rights of © USGS (2006-2008), NASA (2000-2005),
ESRI (1992-1998), CIAT (2004-2006), UNEP-WCMC (1993), WWF (2004), Commonwealth of Australia (2007),
and Her Royal Majesty and the British Crown and are used under license. The HydroSHEDS v1 database
and more information are available at https://www.hydrosheds.org.

To cite: Lehner, B., Verdin, K., Jarvis, A. (2008): New global hydrography derived from spaceborne
elevation data. Eos, Transactions, AGU, 89(10): 93-94. And for the catchments: Lehner, B., Grill, G.
(2013): Global river hydrography and network routing: baseline data and new approaches to study the
world's large river systems. Hydrological Processes, 27(15): 2171-2186.
https://doi.org/10.1002/hyp.9740
"""
URL = "https://data.hydrosheds.org/file/hydrobasins/standard/hybas_{continent}_lev{level}_v1c.zip"
# The continent, the level of detail from 01 to 12, and a point (longitude and latitude) close to
# where each river ends. We take everything that flows into it
REGIONS = {
    "eiffel_rivers": (  # the floods of July 2021
        "eu",
        "12",
        {
            "Ahr": (7.20, 50.55),
            "Erft": (6.72, 51.16),
            "Kyll": (6.69, 49.83),
            "Prüm": (6.466, 49.828),
            "Rur": (6.03, 51.17),
            "Vesdre": (5.66, 50.61),
            "Geul": (5.75, 50.88),
        },
    ),
    "amazon": ("sa", "06", {"Amazon": (-51.5, -1.3)}),
    # Until the gorge, where the river leaves the plateau
    "yarlung_zangbo": ("as", "08", {"Yarlung Zangbo": (94.57, 29.46)}),
}

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("region", choices=REGIONS)
name = parser.parse_args().region
continent, level, mouths = REGIONS[name]
target = Path(f"{name}.shp")
url = URL.format(continent=continent, level=level)
downloaded = Path(Path(url).name)
if not downloaded.exists():
    request = urllib.request.Request(url, headers={"User-Agent": "wam2layers"})
    downloaded.write_bytes(urllib.request.urlopen(request).read())

# All small basins of the continent, and into which other one each of them flows
with zipfile.ZipFile(downloaded) as files:
    names = {Path(name).suffix: name for name in files.namelist()}
    parts = {part: io.BytesIO(files.read(names[f".{part}"])) for part in ["shp", "dbf"]}
basins = shapefile.Reader(**parts)
records = [record.as_dict() for record in basins.records()]
downstream = {record["HYBAS_ID"]: record["NEXT_DOWN"] for record in records}
number = {record["HYBAS_ID"]: i for i, record in enumerate(records)}

for extension in [".shp", ".shx", ".dbf"]:  # the package can't replace files
    target.with_suffix(extension).unlink(missing_ok=True)
with shapefile.Writer(target, shapeType=shapefile.POLYGON) as rivers:
    rivers.field("name", "C")
    rivers.field("area_km2", "N", decimal=1)
    for name, (x, y) in mouths.items():
        nearby = basins.iterShapes(bbox=[x, y, x, y])
        point = shapely.Point(x, y)
        [last] = [s for s in nearby if shapely.geometry.shape(s).covers(point)]
        last = records[last.oid]["HYBAS_ID"]
        # All basins that flow into it, step by step upstream
        catchment, new = set(), {last}
        while new:
            catchment |= new
            new = {basin for basin, into in downstream.items() if into in new}

        area = sum(records[number[basin]]["SUB_AREA"] for basin in catchment)
        shapes = [shapely.geometry.shape(basins.shape(number[b])) for b in catchment]
        rivers.record(name, area)
        rivers.shape(shapely.geometry.mapping(shapely.union_all(shapes)))
        print(f"{name}: {len(catchment)} basins, {area:.0f} km2")
target.with_suffix(".txt").write_text(CREDIT.format(name=target.stem), encoding="utf-8")
