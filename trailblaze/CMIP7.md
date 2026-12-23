# CMIP7 with UKESM: a feasibility study

## Follow-up (round 5)

21 December 2026. Which CMIP7 runs have the sub-daily data that tracking needs, how does
CMIP6 compare, what does the literature say, and what would a first climatology study cost?

### CMIP7: what the STAC catalogue has

I queried the ESGF-NG STAC API (`https://api.stac.esgf.ceda.ac.uk`, collection `CMIP7`) for
all 1-, 3- and 6-hourly items of `hus`, `ua`, `va`, `ta`, `ps`, `pr`, `hfls`, `evspsbl` and
a few more, and opened one file header per model with byte ranges. Of the 17 models with
`hus` at any frequency, only 5 have it sub-daily, and only 4 on model levels with winds:

| Model | Grid (points, spacing) | 3D, 6-hourly | `pr` | `hfls` | Runs and span |
|---|---|---|---|---|---|
| UKESM1-3-LL | 192x144, 1.9x1.25 deg ("250 km"), 85 levels | model levels | daily | daily | `esm-hist` r2, r3, 1850-2021; `esm-scen7-vl/m/h` r1-r3, 2022-2100 |
| CanESM5-1 | 128x64, 2.8 deg ("500 km"), 49 levels | model levels, 7 pressure levels | 3-hourly | daily | `esm-hist` 25 members, 1850-2021; `esm-scen7-vl/m/h` 5-6 members, 2021-2100; `hist-GHG`, `hist-nat` |
| ICON-XPP-1-1 | 360x180, 1 deg ("100 km") on pressure levels; model levels on grid g142 (not opened) | model levels, 7 pressure levels | 1-hourly | daily | `historical` r1, 1850-2021; `scen7-vl/m/h/hl` 5 members, 2022-2100 (and to 2150) |
| IPSL-CM7A | 270x135, 1.3 deg ("100 km"), 95 levels | model levels | 3-hourly | not found | only `piControl-spinup` (10 years) and `1pctCO2` so far |
| UKCM2-0-LL | as UKESM ("250 km") | `hus` on 7 pressure levels, no 3D winds | 3-hourly | daily | `scen7-vl/m/h`, 2022-2101; has 6-hourly `intuaw`, `intvaw` |

- No model with sub-daily 3D fields has sub-daily evaporation. Sub-daily `hfls` exists only
  for FGOALS-f3-L (one scenario run) and AWI-ESM3 (`1pctCO2`), which lack 6-hourly 3D
  fields. `evspsbl` is nowhere sub-daily.
- 7 pressure levels (`p7h`) are too few to integrate over; the model levels count.
- I couldn't open ICON's model-level files (grid g142, 38 GB per variable per year): the
  DKRZ server needs about 10 s per byte-range request, and reading the header timed out.
  Not checked either: Globus or cloud copies, and whether scenario members continue the
  historical members with the same label.

All four model-level datasets accept byte ranges. Volumes (global, per member and year,
`hus` + `ua` + `va`, plus `ta` where `dp` needs it): UKESM 37 GB, CanESM5-1 about 5 GB,
ICON model levels about 115 GB (the last two scaled from the size of `hus`).

### CMIP6 for comparison

The same STAC API has a `CMIP6` collection, but it is incomplete: it seems to index what
CEDA holds (MPI-ESM1-2-HR, for instance, has only 545 items and no `6hrLev`). Found there:

- `6hrLev` (model levels): UKESM1-0-LL, HadGEM3-GC31-LL/MM, IPSL-CM6A-LR,
  IPSL-CM5A2-INCA, for `historical` and several SSPs.
- HighResMIP (Haarsma et al., 2016): `6hrPlevPt` `hus`, `ua`, `va` for EC-Earth3P(-HR),
  CNRM-CM6-1(-HR), CMCC-CM2-(V)HR4 and others. **EC-Earth3P-HR** has the whole set our
  CMIP reader expects: 27 pressure levels on 1024x512 points (0.35 deg, about 40 km), 3-hourly
  `pr`, `hfls`, `ps`, `huss`, `uas`, `vas`, for `hist-1950` (1950-2014) and `highres-future`
  (SSP5-8.5, 2015-2050), members r1 and r2. About 100 GB per member and year, global.
  CEDA's server accepts byte ranges for these files too.

So CMIP6 HighResMIP has finer grids and sub-daily evaporation; CMIP7 has longer runs,
emission-driven runs and larger ensembles, but coarse grids and daily evaporation.

### Literature (each DOI checked on Crossref; claims from the abstracts)

Moisture tracking with climate model output:
- van der Ent et al. (2025), EGU25-6337, [10.5194/egusphere-egu25-6337](https://doi.org/10.5194/egusphere-egu25-6337):
  reviews tracking with climate models, the resolution it needs (time, horizontal, vertical),
  and asks CMIP7 to provide such data. Closest to this study; worth reading the slides.
- Benedict et al. (2020), J. Hydrometeorol., [10.1175/JHM-D-19-0094.1](https://doi.org/10.1175/JHM-D-19-0094.1):
  Eulerian offline tracking on a ~25 km climate model, present and RCP4.5, Mississippi;
  sources become less local.
- Findell et al. (2019), J. Climate, [10.1175/JCLI-D-19-0145.1](https://doi.org/10.1175/JCLI-D-19-0145.1):
  continental recycling ratios in GFDL-ESM2G drop 2-3 % per degree of warming.
- Staal et al. (2025), Earth Syst. Dynam., [10.5194/esd-16-215-2025](https://doi.org/10.5194/esd-16-215-2025):
  Lagrangian UTrack forced by CMIP6 NorESM2 for four SSPs; terrestrial recycling falls
  with warming (about 1.5 % per degree).
- Fremme et al. (2023), Weather Clim. Dynam., [10.5194/wcd-4-449-2023](https://doi.org/10.5194/wcd-4-449-2023):
  Lagrangian source diagnostic on NorESM1-M and CAM5.1 (LGM, pre-industrial, RCP6.0);
  some source differences are larger between the models than between the climates.
- Fernández-Alvarez et al. (2023), Nat. Commun., [10.1038/s41467-023-41915-1](https://doi.org/10.1038/s41467-023-41915-1):
  North Atlantic and Mediterranean sources under SSP5-8.5 in CESM2.
- Review: Gimeno et al. (2012), Rev. Geophys., [10.1029/2012RG000389](https://doi.org/10.1029/2012RG000389).

Extremes in CMIP data:
- Kharin et al. (2013), Clim. Change, [10.1007/s10584-013-0705-8](https://doi.org/10.1007/s10584-013-0705-8):
  temperature and precipitation extremes in CMIP5.
- Li et al. (2021), J. Climate, [10.1175/JCLI-D-19-1013.1](https://doi.org/10.1175/JCLI-D-19-1013.1):
  in CMIP6, daily rain extremes (2-50 year return periods) grow about 7 % per degree.
- Pfahl et al. (2017), Nat. Clim. Change, [10.1038/nclimate3287](https://doi.org/10.1038/nclimate3287):
  the regional pattern of change in extremes, split in thermodynamic and dynamic parts.
- Fischer and Knutti (2016), Nat. Clim. Change, [10.1038/nclimate3110](https://doi.org/10.1038/nclimate3110):
  observed increase of heavy rain matches the models.
- Tradowsky et al. (2023), Clim. Change, [10.1007/s10584-023-03502-7](https://doi.org/10.1007/s10584-023-03502-7):
  attribution of the July 2021 rain (our Eiffel case).
- Insua-Costa et al. (2022), npj Clim. Atmos. Sci., [10.1038/s41612-022-00234-w](https://doi.org/10.1038/s41612-022-00234-w):
  sources of 160 western Mediterranean extremes (reanalysis-driven); mostly remote.

I found no study that combines multi-day extremes, moisture tracking and CMIP output.

### Two feasible first studies

Cost scaled from Eiffel: tracking took 35 s for 38,400 cells and 2,520 steps, so about
0.4 µs per cell and step. Rough: fixed costs per step don't shrink with the grid.

**1. Sources of summer rain over West-Central Europe, now versus 2100, UKESM1-3-LL (CMIP7).**
Track back JJA rain over the Rhine basin (the Eiffel box is only 2x2 UKESM cells), 1995-2014 (`esm-hist`) against
2081-2100 (`esm-scen7-h`), members r2 and r3, with May as spin-up. Domain 80W-60E,
20-80N: 75x48 = 3,600 cells, 900 s steps. Afterwards, pick the wettest 3-day events in the
box from daily `pr` and compare their sources with the mean.
- Tracking: about 5 minutes per member and period, 20 minutes in all.
- Data: 4 months of 6-hourly `hus`, `ua`, `va`, `ta` is about 12.5 GB per year; 80 years
  in all is about 1 TB to transfer, about 37 hours at the 7.5 MB/s measured before. Kept
  after cropping and preprocessing: a few GB.
- Needs the proper UKESM reader (1-2 days, see below) and accepts daily rain and evaporation.

**2. The same question at 40 km with 3-hourly fluxes: EC-Earth3P-HR (CMIP6 HighResMIP).**
Same box and domain, 2005-2014 (`hist-1950`) against 2041-2050 (`highres-future`), r1
and r2. The existing CMIP reader expects this kind of data (pressure levels, 3-hourly
`pr` and `hfls`), so probably only remote access and file names are new (not tried).
- Domain: 400x171 = 68,000 cells, 600 s steps: about 1.2 hours per member and period.
- Data: about 34 GB per year for May-August, 1.4 TB for the four runs (about 50 hours).
  I didn't check the chunking of these files, so byte ranges may save less.
- The warming signal by 2050 is small; this study is mainly a check of study 1 on
  resolution and on daily versus 3-hourly fluxes.

A cheap check first, with the Eiffel ERA5 data: replace hourly rain and evaporation by
their daily means and see how much the sources change. That tells whether UKESM's daily
fluxes are acceptable for a climatology. CanESM5-1 (25 members, 3-hourly rain, 5 GB per
year) suits a study of natural variability against the forced change, but at 2.8 degrees
a Rhine-sized box is a few cells.

## The first study (round 4)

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

`cmip7/ukesm_adapter.py` replaced `cmip.get_input_data` from a script (no change to the
package) and called `shared.prep_experiment`; since round 5 it is the dataset module
`wam2layers/datasets/ukesm.py` (`fetch` and `fix`); `cmip7/fetch.py` finds the files through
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
