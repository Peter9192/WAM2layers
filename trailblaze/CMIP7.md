# CMIP7 with UKESM: a feasibility study

21 December 2026. Question: can WAM2layers run on CMIP7 data from UKESM, for a case like
Eiffel (rain at 49.5-51.5N, 5-8E, tracked back over 50W-30E, 30-60N in July 2021)?

**Verdict: yes, with one big caveat.** CMIP7 UKESM data for July 2021 is online, without
login, and a tiny backtrack ran end to end. But a historical run is free-running: its July
2021 is model weather, not the 2021 flood. A "CMIP7 Eiffel case" means an extreme in the
model's own weather over that region, or a climatology, not a reproduction of 2021.

## What exists

- The old ESGF search endpoints only list CMIP7 forcing data (input4MIPs), no model
  output. The new ESGF-NG STAC API at `https://api.stac.esgf.ceda.ac.uk` (collection
  `CMIP7`) lists model output, from 19 models.
- UK models: **UKESM1-3-LL** (no "UKESM2"), UKCM2-0-LL and UKCM2a-0-HH. UKESM1-3-LL
  `historical` and `esm-hist` both run to 2022-01-01. CMIP6 UKESM1-0-LL ends in 2014.
- `esm-hist`, members r2 and r3 (checked again myself with `list.py`):
  - 6-hourly, instantaneous, 85 model levels: `hus_tpt-al-hxy-u`, `ua_...`, `va_...`,
    `ta_...`, and `ps_tpt-u-hxy-u`. About 9 GB per variable per year, global.
  - Rain and evaporation (`pr`, `hfls`): daily means only.
  - Pressure levels: only daily means (19 levels), so not usable for fluxes.
- Plain `historical` has no sub-daily data. Other models with 6-hourly model-level
  humidity: CanESM5-1, ICON-XPP-1-1, IPSL-CM7A. 3-hourly rain exists for several models,
  3-hourly `hfls` hardly anywhere.

## Access

- Only plain HTTPS at `https://esgf.ceda.ac.uk/data/esg_cmip7/...`: no OPeNDAP, and no
  Zarr or Kerchunk copies found (Globus and cloud mirrors not checked).
- The files are netCDF4 and the server accepts byte ranges, so
  `xr.open_dataset(url + "#mode=bytes", engine="netcdf4")` reads them lazily, without
  login or new dependencies. Each chunk is one global 3D field per time, so a time range
  is cheap, but cropping to a region doesn't reduce the transfer.
- Three weeks for the Eiffel domain: whole files would be about 37 GB; with byte ranges
  about 1.8 GB is transferred (4 minutes), and about 100 MB kept after cropping.

## What doesn't fit our reader

`preprocessing/cmip.py` can't be used as it is: it expects pressure levels and 3-hourly
fluxes. For UKESM:

- **Hybrid-height levels** (`z = a + b * orog`), not pressure. `dp` has to come from the
  hypsometric equation with `ps`, `ta` and `hus`. Not validated yet; daily `pfull` could
  check it.
- **Staggered grid**: `ua` and `va` are shifted half a cell (and on other levels than
  `hus`). The adapter interpolates them to the cell centres. They might fit the face
  fluxes (fluxes through the sides of the cells) directly.
- **Daily rain and evaporation**: the adapter repeats the daily mean for each 6-hourly
  time.
- Already fine: the 360-day calendar (`calendar: 360_day`), latitude from south to
  north, longitude 0-360.

## The tiny run

`cmip7/ukesm_adapter.py` replaces `cmip.get_input_data` from a script (no change to the
package) and calls `shared.prep_experiment`; `cmip7/fetch.py` finds the files through
STAC and reads a subset with byte ranges; `cmip7/config-ukesm.yaml` is the config.
Member r3i1p1f1, 12-15 July 2021, tagging box [5, 49.5, 8, 51.5]:

- Preprocessing took seconds; the input checks passed and `dp` sums to `ps`.
- Tracking back took 2 s, tagging closure 100%. After 3 days, 32% of the tagged rain
  was traced to evaporation, 66% was still in the atmosphere, 1.7% left the domain.

## Effort and next steps

About 1-2 days for a proper reader (STAC lookup, byte ranges, hybrid-height `dp`, winds
from the staggered grid, daily fluxes, config for frequencies), and a few days to
validate it. Open choices:

1. The target: a July extreme over the Eiffel region in UKESM `esm-hist` (found from
   daily rain), a climatology over several members, or a model with 3-hourly rain.
2. Daily fluxes: accept them, or prefer models with 3-hourly rain.
3. Validate `dp` against `pfull`, and the fluxes against the vertically integrated
   moisture fluxes (`intuaw`, `intvaw`) that UKCM2-0-LL has in its scenario runs.
4. Try face fluxes straight from the staggered winds.
5. Ask CEDA whether Kerchunk or Zarr references are planned.
