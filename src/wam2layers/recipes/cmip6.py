"""CMIP6, on pressure levels, from netCDF files as ESGF gives them.

    open_atmosphere("cmip/*.nc", cmip6)

It needs hus, ua, va, huss, uas, vas (6hrPlevPt), ps (6hrLev), pr and hfls (3hr). Give all
files of a period at once: a variable may be split over more files.
"""

from ..atmosphere import Recipe

cmip6 = Recipe(
    q="hus",
    u="ua",
    v="va",
    rain="pr",
    evaporation="hfls",
    surface_pressure="ps",
    surface=dict(q="huss", u="uas", v="vas"),
)
