(examples)=
# Examples from the literature

We found about 100 published studies that use WAM2layers, its predecessors or its
output. This page shows what they studied, and how to set up some of those cases
yourself. The cases were chosen so that other moisture tracking methods studied them
too. That way you can compare your
results with more than one model.

```{note}
Several releases of version 3 fixed problems that change the results (see the
[changelog](https://github.com/WAM2layers/WAM2layers/blob/main/CHANGELOG.md)).
Results from older versions are therefore not exactly reproducible with the current
version, and small differences are to be expected.
```

## Highlights

We searched the literature in December 2026. The list of studies is in the
[appendix](examples-appendix) at the bottom of this page. Some things stand out:

- **Regions.** About a third of the studies look at the Tibetan Plateau and China.
  South America and global studies come next, with about 15 each. Europe, North
  America and Africa have about 6 or 7 each.
- **Forcing data.** Most studies use reanalysis: ERA-Interim until about 2020, ERA5
  since 2021. Twelve studies use climate or weather model output, for example
  EC-Earth, MetUM, GFDL-ESM2G, ICON and regional models.
- **Versions.** Most papers do not say which version of the model they used. About 12
  name a v3 release.
- **Shared output.** Nine studies share their output. Some of them are good
  references to compare with:
  - global forward tracking from all land: Link et al. (2020),
    [PANGAEA](https://doi.org/10.1594/PANGAEA.908705), and Posada-Marín et al. (2023),
    [Zenodo](https://doi.org/10.5281/zenodo.7567899);
  - three extreme events with 14 methods: INSPIRE, Benedict et al. (2026),
    [4TU](https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5);
  - two basins on the Tibetan Plateau, WAM2layers and FLEXPART: Li et al. (2024),
    [Zenodo](https://doi.org/10.5281/zenodo.12780143);
  - the July 2021 floods in western Europe, forced with ICON: Fohrmann et al. (2026),
    [Zenodo](https://doi.org/10.5281/zenodo.19818501);
  - every land cell in South America, 1990–2019: AguaTrack-ARCO-SA, Hung et al. (2026),
    [Hugging Face](https://doi.org/10.57967/hf/8650).
- **Comparisons with other methods.** WAM2layers took part in INSPIRE, the first
  intercomparison of many moisture tracking methods ([Benedict et al.,
  2026](https://doi.org/10.1175/BAMS-D-25-0057.1)). Li et al.
  ([2024](https://doi.org/10.5194/acp-24-10741-2024)) compared it with
  FLEXPART-WaterSip on the Tibetan Plateau.
- **Configurations.** Almost no paper shares its configuration; the INSPIRE archive is
  an exception. WAM2layers copies the configuration file into the output folder, so it
  is easy to share it with your data.

## Walkthroughs

Each walkthrough describes a case, how to set it up, and what was published. The
configuration files are a starting point. They only contain options that exist in
WAM2layers; see the [configuration](userguide/config.md) page for what each option
does. Adapt the paths and check the dates before you run them.

Most cases use ERA5 on model levels, as in the [Eiffel example](example-data). There
are two ways to get it:

- Download ERA5 yourself (see [input data](input-data)) and preprocess it with
  `wam2layers preprocess era5 config.yaml`. This gives the full 0.25° resolution.
- Use the preprocessed ERA5 data at 0.5° from 1941 to 2024 (see
  [remote data](opendap)), and run `wam2layers download-from-config config.yaml`.
  This saves a lot of time and disk space. The preprocessing options in the
  configuration are then not used, but they cannot be left out.

A tagging region can be a box (`[west, south, east, north]`) or a file. To make a
mask from a shapefile or from the IPCC regions, see [tagging regions](userguide/regions.md).

### Extreme events

#### INSPIRE: Pakistan 2022, eastern Australia 2022 and Scotland 2023

**The case.** INSPIRE compared 14 moisture tracking methods for three extreme
precipitation events ([Benedict et al., 2026](https://doi.org/10.1175/BAMS-D-25-0057.1)):

- Pakistan, 10–24 August 2022: monsoon rain of almost 300 mm in 15 days, which caused
  severe floods.
- Eastern Australia, 22–28 February 2022: persistent convective rain, with easterly
  flow from the Coral Sea.
- Scotland, 6–8 October 2023: an atmospheric river with a quasi-stationary front.

All groups used ERA5 and the same sink regions: boxes on the ERA5 grid. The results
were summed over IPCC reference regions. The outputs of all methods, the sink masks,
and the WAM2layers configuration files and logs are on
[4TU](https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5). The scripts for
the analysis and figures are on [Zenodo](https://doi.org/10.5281/zenodo.17242977).

**How to reproduce it.** The WAM2layers runs used hourly ERA5 at 0.25° on 22 model
levels, for the whole globe, with a timestep of 6 minutes. Tracking went back 35 days
before the start of the event. This is the configuration for Pakistan, based on the one
in the 4TU archive:

```yaml
# Data: hourly ERA5 on model levels, the whole globe
filename_template: ./ERA5/{year}/{month:02}/ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc
preprocessed_data_folder: ./preprocessed_data
output_folder: ./output_pakistan
level_type: model_levels
levels: [20,40,60,80,90,95,100,105,110,115,120,123,125,128,130,131,132,133,134,135,136,137]
input_frequency: "1h"
preprocess_start_date: "2022-07-01T00:00"
preprocess_end_date: "2022-08-25T00:00"

# Tracking
tracking_direction: backward
tracking_domain: null  # the whole domain of the preprocessed data
periodic_boundary: true
tracking_start_date: "2022-07-06T00:00"  # 35 days before the event
tracking_end_date: "2022-08-25T00:00"
timestep: 360
kvf: 3
output_frequency: "1D"
restart: false

# Tagging: the INSPIRE sink region
tagging_region: [67, 24, 71, 30]
tagging_start_date: "2022-08-10T00:00"
tagging_end_date: "2022-08-25T00:00"
```

For the other two cases, change these options:

| | Australia | Scotland |
|---|---|---|
| `tagging_region` | `[149, -32, 158, -22]` | `[-8, 52, -1, 60]` |
| `tagging_start_date` | `"2022-02-22T00:00"` | `"2023-10-06T00:00"` |
| `tagging_end_date` | `"2022-03-01T00:00"` | `"2023-10-09T00:00"` |
| `tracking_start_date` | `"2022-01-18T00:00"` | `"2023-09-01T00:00"` |
| `tracking_end_date` | `"2022-03-01T00:00"` | `"2023-10-09T00:00"` |
| `preprocess_start_date` | `"2022-01-01T00:00"` | `"2023-09-01T00:00"` |
| `preprocess_end_date` | `"2022-03-01T00:00"` | `"2023-10-09T00:00"` |

The boxes are the cell centres of the INSPIRE masks. The tagging region includes the
cells on its edges, so the box gives the same cells as the mask. A global run at 0.25°
takes a while: the Pakistan run in the archive took about 50 minutes on the authors'
computer. To try the setup
first, use the 0.5° data with `download-from-config`.

**Published results.** For all three events, most moisture came from the ocean. For
Pakistan, the main source was the Indian Ocean, with moisture carried across the
equator by the Somali jet. There were also sources in Pakistan itself and south of the
Himalayas. For Australia, most moisture came from the Coral Sea and the Pacific. For
Scotland, the main sources were between the Canary Islands and the Azores.

The methods agreed on the patterns, but not on the amounts. For Pakistan, the
recycling ratio (the part of the rain that evaporated in the sink region itself) ranged
from 2% to 20% between methods. The methods agreed best for Australia and least for
Scotland. Compared with the other methods, WAM2layers gave the most spread-out sources,
with more moisture from far away and from outside the IPCC regions. In a principal
component analysis, WAM2layers grouped with 2LDRM, UTrack, BTrIMS and HAMSTER. The
authors relate this to how the methods treat evaporation: these methods use the
evaporation from ERA5 directly, or correct towards it.

WAM2layers tagged 239.6, 133.2 and 24.9 mm of precipitation (area-weighted sums) for
Pakistan, Australia and Scotland, and found sources for 233.9, 130.9 and 23.8 mm. The
log of the Pakistan run shows that after 35 days, 97.6% of the tagged moisture was
traced to evaporation, 2.0% was still in the atmosphere, and 0.4% had crossed the
domain boundary.

**Other studies of the same events.** Yuan et al.
([2023](https://doi.org/10.1016/j.accre.2023.11.016)) compared the Pakistan floods of
2022 and 2010 with a moisture tracking model. They found more moisture from the
southern Indian Ocean and the northern Indian continent in 2022. For 2010, Martius et
al. ([2013](https://doi.org/10.1002/qj.2082)) found with trajectories that 60–90% of
the moisture was taken up from land along the monsoon pathway. For eastern Australia,
Holgate et al. ([2020](https://doi.org/10.1175/JCLI-D-19-0926.1)) give a climatology of
moisture sources and recycling from Lagrangian back trajectories. The weather of the
Scotland event is described by Graham et al. ([2023](https://doi.org/10.1002/wea.4501)).

#### Western Europe, July 2021

**The case.** On 13–14 July 2021, extreme rain caused floods in the Ahr, Erft and Meuse
catchments. This is the [backward example](example-data) that comes with WAM2layers,
see the [quickstart](quickstart.md).

**Published results.** With the example setup, the sources were mostly over Germany
and France, with a large part from the Atlantic and a small part from the Mediterranean
([Kalverla et al., 2025](https://doi.org/10.5194/gmd-18-4335-2025)). The example uses a
small domain and a short time, so 54% of the tagged moisture leaves the domain. For a
real comparison, use a larger domain. Fohrmann et al.
([2026](https://doi.org/10.5194/egusphere-2026-2424), preprint) tracked the same event
with WAM2layers v3 on ICON simulations, regridded to 0.15°. They used a domain from
80°W to 60°E and 25°N to 65°N, and tracked back to 1 July. The North Atlantic and
central Europe were the largest sources. Their output is on
[Zenodo](https://doi.org/10.5281/zenodo.19818501).

**Other studies of the same event.** Insua-Costa et al.
([2022](https://doi.org/10.1088/1748-9326/ac6f6b)) used tracers in WRF. They found that
more than half of the water came from vegetation, and that North American forests
supplied more than the nearby seas. Staal and Koren
([2023](https://doi.org/10.1088/1748-9326/acc260)) replied that the contribution of
North American land was below average for the time of year, and that the unusual part
of the moisture came mainly from European land.

#### Storm Daniel, September 2023

**The case.** Storm Daniel brought more than 700 mm of rain in 18 hours to Greece, and
then became a tropical-like cyclone that hit Libya. Argüeso et al.
([2024](https://doi.org/10.1038/s41612-024-00872-2)) studied the role of the warm
Mediterranean with WRF, and tracked the moisture with WAM2layers v3.0.0 on ERA5.

**How to reproduce it.** Make two backward runs, one for each phase. The paper's focus
regions are 37–41°N, 20–25°E (Greece) and 30–34°N, 20–25°E (Libya); the tagging regions
of the tracking are drawn in their Fig. 5. Change these options in the Pakistan
configuration above:

```yaml
output_folder: ./output_daniel_greece
preprocess_start_date: "2023-08-22T00:00"
preprocess_end_date: "2023-09-12T00:00"
tracking_start_date: "2023-08-22T00:00"
tracking_end_date: "2023-09-09T00:00"
tagging_region: [20, 37, 25, 41]
tagging_start_date: "2023-09-03T00:00"
tagging_end_date: "2023-09-09T00:00"
```

For Libya, use `tagging_region: [20, 30, 25, 34]`, tag from 7 to 12 September, and set
`tracking_end_date: "2023-09-12T00:00"`.

**Published results.** For Greece, 84% of the rain was traced back to its sources;
36% came from the sea within the domain of their WRF runs, and 56% from all oceans. For
Libya, 91% was traced; 59% came from the sea within the WRF domain, and 74% from all
oceans. Flaounas et al.
([2025](https://doi.org/10.5194/wcd-6-1515-2025)) describe the dynamics and impacts
of the storm.

### Climatologies

#### Amazon and Congo rainforests

**The case.** Much of the rain over the Amazon comes from evaporation of the forest
itself, and much of the Amazon's evaporation rains out downwind, for example over the
La Plata basin. This makes the region sensitive to deforestation. It is one of the most
studied regions in moisture tracking. The Congo rainforest makes a good partner case.

**How to reproduce it.** Two runs answer two questions. A backward run tags the rain
over the Amazon: how much of it evaporated over the Amazon (precipitation recycling)?
A forward run tags the evaporation: how much of it rains out over the Amazon again
(evaporation recycling)? This configuration uses the 0.5° data and a basin shapefile
that you provide:

```yaml
preprocessed_data_folder: ./preprocessed_data
output_folder: ./output_amazon_backward
tracking_direction: backward

# Preprocessing: not used with the 0.5° data, but these options cannot be left out
filename_template: ./ERA5_{year}-{month:02d}-{day:02d}{levtype}_{variable}.nc
preprocess_start_date: "2018-12-01T00:00"
preprocess_end_date: "2020-01-01T00:00"
level_type: model_levels
levels: [20,40,60,80,90,95,100,105,110,115,120,123,125,128,130,131,132,133,134,135,136,137]

# Tracking
tracking_domain: null
periodic_boundary: true
tracking_start_date: "2018-12-01T00:00"  # one month before tagging starts
tracking_end_date: "2020-01-01T00:00"
input_frequency: "1h"
timestep: 600
kvf: 3
output_frequency: "1D"
restart: false

# Tagging: all rain over the Amazon basin in 2019
tagging_region: ./amazon_basin.shp
tagging_start_date: "2019-01-01T00:00"
tagging_end_date: "2020-01-01T00:00"
```

For the forward run, set `tracking_direction: forward`, and track from the start of
tagging until a month after its end (`tracking_start_date: "2019-01-01T00:00"`,
`tracking_end_date: "2020-02-01T00:00"`). A year of global data is a large download,
so you may want to try a month first. Then compute the recycling ratio from the
output. The tagging region must be on the same grid as the output; see
[tagging regions](userguide/regions.md) for how to make it.

```python
import numpy as np
import xarray as xr

ds = xr.open_mfdataset("output_amazon_backward/backtrack_*.nc")
mask = xr.open_dataarray("amazon_basin.nc")  # the tagging region as a 0-1 mask
area = np.cos(np.deg2rad(ds.latitude))  # relative cell area on a regular grid

tracked = ds.e_track.sum("time") * area
tagged = ds.tagged_precip.sum("time") * area
print("precipitation recycling ratio:", float((tracked * mask).sum() / tagged.sum()))

# For the forward run, use the tracked precipitation and the tagged evaporation:
# tracked = (ds.p_track_lower + ds.p_track_upper).sum("time") * area
# tagged = ds.tagged_evap.sum("time") * area
```

**Published results.** Bakels et al. ([2026](https://doi.org/10.1029/2025WR043039))
analysed 1980–2023. On average, 21% of the rain in the Amazon rainforest and 24% in the
Congo rainforest came from the rainforest itself. Of the rainforest evaporation, 41%
(Amazon) and 32% (Congo) rained out over the rainforest again. In the dry season,
the first number goes up a little and the second goes down. Zemp et al.
([2014](https://doi.org/10.5194/acp-14-13337-2014)) used WAM-2layers to build a network
of moisture flows between all cells in South America. In the wet season, 18–23% of the
rain over the La Plata basin came directly from the Amazon, and 24–29% when moisture
that rained and evaporated again on the way is included. AguaTrack-ARCO-SA ([Hung et
al., 2026](https://doi.org/10.5194/essd-2026-547), preprint) gives the sources of the
rain on every land cell in South America for 1990–2019, made with WAM2layers v3 on
ERA5 at 0.25°.

**Other studies of the same region.** Drumond et al.
([2014](https://doi.org/10.5194/hess-18-2577-2014)) used FLEXPART for 1979–2012; the
tropical Atlantic was the main source for the Amazon. Dominguez et al.
([2022](https://doi.org/10.1029/2021JD035259)) used tracers in WRF, and note that
earlier estimates put the recycling in the Amazon at 25–35%. For the Congo, Dyer et al.
([2017](https://doi.org/10.1002/2016JD026240)) found a recycling ratio of about 25%
with tracers in CESM. Numbers from different studies depend on how the region is drawn,
and on the period.

### Moisture recycling

#### Tibetan Plateau

**The case.** The Tibetan Plateau gets moisture from the Indian monsoon in the south
and from the westerlies in the north, and a large part from evaporation on the plateau
itself. Li et al. ([2024](https://doi.org/10.5194/acp-24-10741-2024)) compared
WAM2layers with FLEXPART-WaterSip for July 2022 in two basins: the Yarlung Zangbo basin
(monsoon) and the upper Tarim basin (westerlies).

**How to reproduce it.** Tag the rain in July 2022 and track back to 1 June. Li et al.
used a domain from 40°W to 140°E and 30°S to 80°N, and ERA5 at 1° and 3 hours, with
tests at 0.25° and 1 hour. The outlines of the basins are in their supplement. Change
these options in the Amazon configuration above:

```yaml
output_folder: ./output_yarlung_zangbo
preprocess_start_date: "2022-06-01T00:00"
preprocess_end_date: "2022-08-01T00:00"
tracking_domain: [-40, -30, 140, 75]  # Li et al. went to 80°N; the 0.5° data stop at 75°N
periodic_boundary: false  # the domain does not go around the globe
tracking_start_date: "2022-06-01T00:00"
tracking_end_date: "2022-08-01T00:00"
tagging_region: ./yarlung_zangbo.shp
tagging_start_date: "2022-07-01T00:00"
tagging_end_date: "2022-08-01T00:00"
```

**Published results.** Both models found local recycling and the monsoon regions as
the main sources for the Yarlung Zangbo basin, and local recycling and the westerlies
for the upper Tarim basin. With 1° and 3-hourly data, WAM2layers attributed 32% of the
rain in the Yarlung Zangbo basin to the Tibetan Plateau, against 53% for FLEXPART-WaterSip.
For the upper Tarim basin this was 28% against 72%. With 0.25° and hourly data, the
WAM2layers numbers went up to 51% and 44%, closer to FLEXPART. The authors recommend
high-resolution forcing data, and a fine time resolution in particular. The study used
v3.0.0-beta.5, so a rerun with the current version also shows how later changes affect
the result. Their output is on [Zenodo](https://doi.org/10.5281/zenodo.12780143).

**Other studies of the same region.** Zhang et al.
([2017](https://doi.org/10.1175/JCLI-D-15-0842.1)) used a modified WAM and found that
about 18% of the rain in their target region came from inside it. Zhang et al.
([2019](https://doi.org/10.1175/JHM-D-18-0094.1)) found that the westerlies supply 38.9%
of the moisture for the northern plateau, and the monsoon regions 51.4% for the southern
plateau. With an atmospheric budget of a high-resolution analysis, Curio et al.
([2015](https://doi.org/10.5194/esd-6-109-2015)) estimated that 63% of the moisture for
precipitation comes from recycling on the plateau. These numbers are not directly
comparable, because the regions and definitions differ. A recycling ratio grows with
the size of the region.

(examples-appendix)=
## Appendix: published studies that use WAM2layers

We compiled this list in December 2026 from OpenAlex (papers that cite WAM2layers or the
papers that describe it), the list of studies in the supplement of the [v3
paper](https://doi.org/10.5194/gmd-18-4335-2025), Europe PMC and web search. We checked
the authors, title, journal and DOI of each paper. The settings come from the full text
where we could read it, and otherwise from the abstract, so details may be missing. The
titles are sometimes shortened.

Use: **R** = ran the model (confirmed in the text). **A** = the abstract says it ran
WAM2layers; the details were not checked. **D** = reused an existing WAM2layers output
dataset. **V** = used WAM2layers only for comparison or validation. n/c = not checked;
n/s = not stated in the text that we read.

Did we miss your study, or get something wrong? Please let us know on
[GitHub](https://github.com/WAM2layers/WAM2layers/discussions).

### 2010–2019: the first versions and v2

| # | Study | Use | Region, period, direction | Forcing | Version and settings | Shared |
|---|---|---|---|---|---|---|
| 1 | van der Ent, Savenije, Schaefli, Steele-Dunne (2010) Origin and fate of atmospheric moisture over continents. WRR. [10.1029/2010WR009127](https://doi.org/10.1029/2010WR009127) | R | Global continents, 1999–2008, forward and backward | ERA-Interim 1.5° | WAM **1-layer** (predecessor), MATLAB | no |
| 2 | Keys et al. (2012) Analyzing precipitationsheds… Biogeosciences. [10.5194/bg-9-733-2012](https://doi.org/10.5194/bg-9-733-2012) | R | Dryland sink regions, 1998–2008, backward | ERA-I 1.5° | WAM (adapted 1-layer) | no |
| 3 | van der Ent & Savenije (2013) Oceanic sources of continental precipitation… WRR. [10.1002/wrcr.20296](https://doi.org/10.1002/wrcr.20296) | A | Global oceans→land, forward | ERA-I | WAM (layer count n/c) | n/c |
| 4 | van der Ent, Tuinenburg, Knoche, Kunstmann, Savenije (2013) Should we use a simple or complex model…? HESS. [10.5194/hess-17-4869-2013](https://doi.org/10.5194/hess-17-4869-2013) | R | West Africa, RCM "virtual reality" test | MM5 regional climate model output | WAM 1-layer, then extended to **2 layers** (origin of WAM-2layers) | no |
| 5 | van der Ent, Wang-Erlandsson, Keys, Savenije (2014) Contrasting roles of interception and transpiration… Part 2. ESD. [10.5194/esd-5-471-2014](https://doi.org/10.5194/esd-5-471-2014) | R | Global, tagged interception/transpiration, forward and backward, 1999–2008 | STEAM E + ERA-I 1.5°, 3-6 h | **v2.3.01** (MATLAB); dt 0.25 h; layer split ~ model level near 800 hPa | code later on GitHub (ruudvdent/WAM2layersPython) |
| 6 | Keys, Barnes, van der Ent, Gordon (2014) Variability of moisture recycling using a precipitationshed framework. HESS. [10.5194/hess-18-3937-2014](https://doi.org/10.5194/hess-18-3937-2014) | R | W Sahel, N China, La Plata; growing seasons 1980–2011; backward | ERA-I 1.5° and MERRA 1.0°×1.25° | v2.3.01; dt 15 min | no |
| 7 | Zemp et al. (2014) On the importance of cascading moisture recycling in South America. ACP. [10.5194/acp-14-13337-2014](https://doi.org/10.5194/acp-14-13337-2014) | R | South America, each land cell, 2001–2010 | MODIS+TRMM ("MOD") and land-flux ensemble ("LFE") inputs, with ERA-I dynamics; 1.5°, 3 h | v2.3.01 | no |
| 8 | van der Ent (2014) A new view on the hydrological cycle over continents. PhD thesis, TU Delft. [10.4233/uuid:0ab824ee-6956-4cc3-b530-3245ab4f32be](https://doi.org/10.4233/uuid:0ab824ee-6956-4cc3-b530-3245ab4f32be) | R | Global | ERA-I | WAM-2layers model description (chapter 2) | thesis |
| 9 | Zhao et al. (2016) Source of atmospheric moisture and precipitation over China's major river basins. Front. Earth Sci. [10.1007/s11707-015-0497-4](https://doi.org/10.1007/s11707-015-0497-4) | A | China river basins | ERA-I | n/c | n/c |
| 10 | Keys, Wang-Erlandsson, Gordon (2016) Revealing Invisible Water… PLOS ONE. [10.1371/journal.pone.0151993](https://doi.org/10.1371/journal.pone.0151993) | R | Global, land evaporation forward, 1997–2014 | ERA-I 1.5°, 3 h | v2 (n/s); dt 15 min (linear interpolation) | data on TU Delft repository |
| 11 | Duerinck et al. (2016) Observed soil moisture–precipitation feedback in Illinois… JHM. [10.1175/JHM-D-15-0032.1](https://doi.org/10.1175/JHM-D-15-0032.1) | A | Illinois, May–July 2003–2013, backward | ERA-I | n/c | n/c |
| 12 | van der Ent & Tuinenburg (2017) The residence time of water in the atmosphere revisited. HESS. [10.5194/hess-21-779-2017](https://doi.org/10.5194/hess-21-779-2017) | R | Global age tracking, 2002–2008 (+1 yr spin-up) | ERA-I 1.5° | v2 with added age tracking; dt 0.25 h; notes polar instability | no |
| 13 | Zemp et al. (2017) Self-amplified Amazon forest loss… Nat. Commun. [10.1038/ncomms14681](https://doi.org/10.1038/ncomms14681) | R | Amazon networks | Monthly P/ET downscaled to 3 h with ERA-I, 1.5° | V2.3.01 | on request; "basic version" on GitHub |
| 14 | Li et al. (2017) Grassland restoration reduces water yield… Sci. Rep. [10.1038/s41598-017-02413-9](https://doi.org/10.1038/s41598-017-02413-9) | R | Yangtze headstream, regional recycling | ERA-I | n/s | no |
| 15 | Keys et al. (2017) Approaching moisture recycling governance. Glob. Environ. Change. [10.1016/j.gloenvcha.2017.04.007](https://doi.org/10.1016/j.gloenvcha.2017.04.007) | D | Global precipitationsheds | ERA-I | reuses earlier runs | n/c |
| 16 | Wang-Erlandsson et al. (2018) Remote land use impacts on river flows through atmospheric teleconnections. HESS. [10.5194/hess-22-4311-2018](https://doi.org/10.5194/hess-22-4311-2018) | R | Global, forward, 2000–2013 (spin-up 1999/2014), iteratively coupled with STEAM | ERA-I 6 h model levels, MSWEP P, 1.5° | **MATLAB** v2; dt 15 min | Python version link only |
| 17 | Weng et al. (2018) Aerial and surface rivers… HESS. [10.5194/hess-22-911-2018](https://doi.org/10.5194/hess-22-911-2018) | R/D | Amazon to Peru/Bolivia, 2000–2010, backward | Reuses Zemp "MOD" run, 1.5°, 3 h | v2.3.01; layer ~800 hPa | GitHub link to v2 Python |
| 18 | Keys, Wang-Erlandsson, Gordon (2018) Megacity precipitationsheds… PLOS ONE. [10.1371/journal.pone.0194311](https://doi.org/10.1371/journal.pone.0194311) | R | 29 megacities, 36 years, backward | ERA-I 6 h (q, u, v, ps), 3 h (P, E) | v2; dt 15 min | output at CSU repository (hdl:10217/184640) |
| 19 | Keys & Wang-Erlandsson (2018) On the social dynamics of moisture recycling. ESD. [10.5194/esd-9-829-2018](https://doi.org/10.5194/esd-9-829-2018) | R | Mongolia, Niger, Bolivia, backward | ERA-I 6 h | v2 | "from other work" |
| 20 | Guo et al. (2019) Moisture sources for East Asian precipitation… JHM. [10.1175/JHM-D-18-0188.1](https://doi.org/10.1175/JHM-D-18-0188.1) | R | 5 East Asian subregions, 1979–2015, backward | ERA-I 1.5°, 6 h model levels | v2 (n/s) | supplement only |
| 21 | Zhang, Tang, Chen, van der Ent et al. (2019) Moisture source changes… northern and southern Tibetan Plateau. JHM. [10.1175/JHM-D-18-0094.1](https://doi.org/10.1175/JHM-D-18-0094.1) | A | N and S Tibetan Plateau, 1979–2016, backward | ERA-I + observed P and E | "improved" WAM (Zhang et al. 2017 variant) | n/c |
| 22 | Findell et al. (2019) Rising temperatures increase importance of oceanic evaporation… J. Climate. [10.1175/JCLI-D-19-0145.1](https://doi.org/10.1175/JCLI-D-19-0145.1) | A | Global recycling, historical and future | **GFDL-ESM2G** (Earth system model) + 2 reanalyses | v2 (n/c) | n/c |
| 23 | Weng et al. (2019) Aerial river management by smart cross-border reforestation. Land Use Policy. [10.1016/j.landusepol.2019.03.010](https://doi.org/10.1016/j.landusepol.2019.03.010) | D/A | Santa Cruz de la Sierra (Bolivia), backward | ERA-I-based | v2 | n/c |

### 2020–2023: v2 in Python, ERA-Interim and then ERA5

| # | Study | Use | Region, period, direction | Forcing | Version and settings | Shared |
|---|---|---|---|---|---|---|
| 24 | Benedict, van Heerwaarden, van der Ent et al. (2020) Decline in terrestrial moisture sources of the Mississippi River basin in a future climate. JHM. [10.1175/JHM-D-19-0094.1](https://doi.org/10.1175/JHM-D-19-0094.1) | A | Mississippi basin, present and future (RCP4.5), backward | **EC-Earth** ~25 km | v2 (EC-Earth preprocessing script existed in v3 betas until removed in beta.4) | n/c |
| 25 | Bosmans et al. (2020) Precession- and obliquity-induced changes in moisture sources… N Africa. Paleoceanogr. Paleoclimatol. [10.1029/2019PA003655](https://doi.org/10.1029/2019PA003655) | A | North Africa monsoon, orbital experiments | **EC-Earth** | v2 | n/c |
| 26 | Zhang, C. (2020) Moisture sources for precipitation in Southwest China in summer… J. Hydrol. [10.1016/j.jhydrol.2020.125333](https://doi.org/10.1016/j.jhydrol.2020.125333) | A | SW China summer | ERA-I | n/c (closed) | n/c |
| 27 | Zhang, C. (2020) Moisture source assessment … Tibetan Plateau. ERL. [10.1088/1748-9326/abac78](https://doi.org/10.1088/1748-9326/abac78) | R | Tibetan Plateau, backward | TRMM P + observation-based E + ERA-I | WAM-2layers (Zhang et al. 2017 variant) | on request |
| 28 | Zhang, Y. et al. (2020) Atmospheric Basins… JGR-A. [10.1029/2020JD032796](https://doi.org/10.1029/2020JD032796) | R | Global 3° networks, summers/winters 2007–2016 | ERA-I and MERRA-2 | v2 Python (n/c) | n/c |
| 29 | Link, van der Ent, Berger et al. (2020) The fate of land evaporation – a global dataset. ESSD. [10.5194/essd-12-1897-2020](https://doi.org/10.5194/essd-12-1897-2020) | R | Global, forward from every land cell, 2001–2018 | ERA-I 1.5°, 3–6 h, model levels | **v2 Python** (van der Ent 2019) with modified pre/post-processing | dataset at PANGAEA [10.1594/PANGAEA.908705](https://doi.org/10.1594/PANGAEA.908705) |
| 30 | Guo, van der Ent, Klingaman et al. (2020) Effects of horizontal resolution and air–sea coupling on simulated moisture source for East Asian precipitation in MetUM GA6/GC2. GMD. [10.5194/gmd-13-6011-2020](https://doi.org/10.5194/gmd-13-6011-2020) | R | East Asia, backward | ERA-I 1.5° and **MetUM** (HadGEM3) runs at several resolutions | v2 | n/c |
| 31 | Ampuero et al. (2020) The forest effects on the isotopic composition of rainfall in the NW Amazon. JGR-A. [10.1029/2019JD031445](https://doi.org/10.1029/2019JD031445) | A | NW Amazon | ERA-I | n/c | n/c |
| 32 | Benedict, van Heerwaarden, van der Linden, Weerts, Hazeleger (2021) Anomalous moisture sources of the Rhine basin during the extremely dry summers of 2003 and 2018. WACE. [10.1016/j.wace.2020.100302](https://doi.org/10.1016/j.wace.2020.100302) | A | Rhine basin, summers 1979–2018 (2003, 2018), backward | ERA5 | v2 Python (n/c) | n/c |
| 33 | Pranindita et al. (2022) Moisture recycling and forests as a moisture source during European heatwaves. Clim. Dyn. [10.1007/s00382-021-05921-7](https://doi.org/10.1007/s00382-021-05921-7) | A | N, W and S Europe, 20 heatwaves 1979–2018, backward | ERA-I (per v3 supplement) | n/c | n/c |
| 34 | Mu, Biggs, De Sales (2021) Forests mitigate drought in an agricultural region of the Brazilian Amazon. GRL. [10.1029/2020GL091380](https://doi.org/10.1029/2020GL091380) | A | Mato Grosso | ERA-I | n/c | n/c |
| 35 | Cluett, Thomas, Evans, Keys (2021) Seasonal variations in moisture origin explain… isotope seasonality. JGR-A. [10.1029/2020JD033543](https://doi.org/10.1029/2020JD033543) | A | n/c | ERA-I | n/c | n/c |
| 36 | Xiao & Cui (2021) Source of evaporation for the seasonal precipitation in the Pearl River Delta. WRR. [10.1029/2020WR028564](https://doi.org/10.1029/2020WR028564) | A | Pearl River Delta | ERA5 | n/c | n/c |
| 37 | Liu, Zhang, Tang et al. (2021) Moisture source variations for summer rainfall in different intensity classes over Huaihe. Clim. Dyn. [10.1007/s00382-021-05762-4](https://doi.org/10.1007/s00382-021-05762-4) | A | Huaihe basin, summer | ERA-I | n/c | n/c |
| 38 | Li, Wang, Peng et al. (2021) Contribution of moisture sources to precipitation changes in the Three Gorges Reservoir Region. HESS. [10.5194/hess-25-4759-2021](https://doi.org/10.5194/hess-25-4759-2021) | R | Three Gorges region, 1979–2015, backward | ERA-I 6 h, 17 model levels, regridded to 1°; MERRA-2 check | v2; dt 0.25 h; layer split at ~813 hPa (8th of 17 levels) | n/c |
| 39 | Al Hasan, Link, van der Ent (2021) Effect of water vapor from land on the 2018 drought in Europe. Water. [10.3390/w13202856](https://doi.org/10.3390/w13202856) | D | Europe May–Oct 2018 | Link et al. (2020) dataset | — | — |
| 40 | Link, Berger, van der Ent et al. (2021) Fate of evaporated water across basin boundaries… EST. [10.1021/acs.est.0c04526](https://doi.org/10.1021/acs.est.0c04526) | D | Global basins | Link 2020 dataset | — | — |
| 41 | Liu, Garcia, Zhang, Tang (2022) Recent decrease in summer precipitation over the Iberian Peninsula… HESS. [10.5194/hess-26-1925-2022](https://doi.org/10.5194/hess-26-1925-2022) | R | Iberian Peninsula summers, 1980–1997 vs 1998–2019, backward | ERA5 | n/s | on request |
| 42 | Keys, Warrier, van der Ent et al. (2022) Analysis of Kenya's atmospheric moisture sources and sinks. Earth Interact. [10.1175/EI-D-21-0016.1](https://doi.org/10.1175/EI-D-21-0016.1) | A | Kenya, backward and forward | **MERRA-2** | v2 (n/c) | n/c |
| 43 | Shi, Li, Zhao et al. (2022) Atmospheric recycling of agricultural ET in the Tarim Basin. Front. Earth Sci. [10.3389/feart.2022.950299](https://doi.org/10.3389/feart.2022.950299) | R | Tarim Basin, 39 years, forward and backward, irrigation scenarios | ERA5 0.75°, 17 model levels | v2 Python from GitHub; layer split at ERA5 level 113 (~835 hPa); dt 0.25 h; global domain without poles | code is v2 |
| 44 | Lobos-Roco et al. (2022) Multi-scale temporal analysis of evaporation on a saline lake in the Atacama Desert. HESS. [10.5194/hess-26-3709-2022](https://doi.org/10.5194/hess-26-3709-2022) | R | Atacama saline lake, 1997–2018, forward (fate of lake evaporation) | ERA-I 1.5°, 6/3 h | n/s | n/c |
| 45 | Li, Wang, Huang et al. (2022) Spatial distribution of oceanic moisture contributions to precipitation over the Tibetan Plateau. HESS. [10.5194/hess-26-6413-2022](https://doi.org/10.5194/hess-26-6413-2022) | R | TP, forward from oceans, 1979–2015 | ERA-I, MERRA-2, JRA-55; 1° | v2; dt 0.25 h (tested against 10 min); layer split ~812 hPa; gross vertical flux 4× net / 3× opposite (v2 dispersion) | n/c |
| 46 | Enciso et al. (2022) Precipitation recycling and moisture sources over the Colombian Pacific. Atmosphere. [10.3390/atmos13081202](https://doi.org/10.3390/atmos13081202) | R | Colombian Pacific, 1980–2017 | ERA-I, 3 h P/E, 24 pressure levels | v2 | n/c |
| 47 | Xia, Welker, Winnick (2022) Seasonality of deuterium excess in non-polar precipitation. GBC. [10.1029/2021GB007245](https://doi.org/10.1029/2021GB007245) | A | Global stations | ERA5 | n/c | n/c |
| 48 | Chen, Li, Xiong et al. (2023) Moisture sources of summer precipitation in 1998 and 2020 in the middle and lower Yangtze. IJOC. [10.1002/joc.8040](https://doi.org/10.1002/joc.8040) | A | Yangtze MLYRB, summers 1998 and 2020, backward | ERA5 | n/c | n/c |
| 49 | Zhang, He, Ren et al. (2023) Precipitation recycling and the shift to heavy precipitation over the TP. Front. Earth Sci. [10.3389/feart.2023.1078501](https://doi.org/10.3389/feart.2023.1078501) | R | TP, 1979–2019 | ERA5 hourly | **modified** v2, dt 10 min for ERA5 | n/c |
| 50 | Zhang, Liu, Liu et al. (2023) Examining moisture contribution for precipitation in response to climate change and anthropogenic… J. Hydrol. [10.1016/j.jhydrol.2023.129562](https://doi.org/10.1016/j.jhydrol.2023.129562) | A | n/c | ERA5 | n/c | n/c |
| 51 | Yuan, Yang, Sun et al. (2023) Why was Pakistan extreme precipitation stronger in 2022 than in 2010? Adv. Clim. Change Res. [10.1016/j.accre.2023.11.016](https://doi.org/10.1016/j.accre.2023.11.016) | A | Pakistan, Jul–Aug 2010 and 2022, backward | ERA5 | n/c | n/c |
| 52 | Yuan, Yang, Lu et al. (2023) Weakened subtropical westerlies reduced early spring precipitation in the SE TP. J. Climate. [10.1175/JCLI-D-22-0770.1](https://doi.org/10.1175/JCLI-D-22-0770.1) | A | SE TP, spring | ERA5 | n/c | n/c |
| 53 | Mu, Biggs, Jones (2023) Shifting circulation and dry-season moisture sources in the Brazilian Amazon. GRL. [10.1029/2023GL103167](https://doi.org/10.1029/2023GL103167) | A | Brazilian Amazon dry season | ERA5 | n/c | n/c |
| 54 | Posada-Marín, Arias, Jaramillo, Salazar (2023) Global impacts of El Niño on terrestrial moisture recycling. GRL. [10.1029/2023GL103147](https://doi.org/10.1029/2023GL103147) | A | Global, 40-year forward | ERA-I | v2 (n/c) | output on Zenodo [10.5281/zenodo.7567899](https://doi.org/10.5281/zenodo.7567899) |
| 55 | Zhang, Chen, Tang, Huang (2023) Fate and changes in moisture evaporated from the Tibetan Plateau (2000–2020). WRR. [10.1029/2022WR034165](https://doi.org/10.1029/2022WR034165) | A | TP, forward | ERA5 | "extended Eulerian model" (variant) | n/c |

### 2024–2026: v3

| # | Study | Use | Region, period, direction | Forcing | Version and settings | Shared |
|---|---|---|---|---|---|---|
| 56 | Li, Wang, Tang et al. (2024) Unraveling the discrepancies between Eulerian and Lagrangian moisture tracking models in monsoon- and westerly-dominated basins of the TP. ACP. [10.5194/acp-24-10741-2024](https://doi.org/10.5194/acp-24-10741-2024) | R | TP basins, precipitation of July 2022 tracked back to 1 June; domain 30°S–80°N, 40°W–140°E; backward | ERA5 1°/3 h (base) and 1°/1 h, 0.25°/3 h, 0.25°/1 h (sensitivity) | **v3.0.0-beta.5**; layer ~810 hPa (~520 hPa over TP); vertical exchange 4×/3× (v2 style); further config in supplement S2 | code GitHub; output Zenodo [10.5281/zenodo.12780143](https://doi.org/10.5281/zenodo.12780143) |
| 57 | Zhou & Shi (2024) Precipitation moisture sources during droughts in the Vietnamese Mekong Delta. WRR. [10.1029/2023WR035920](https://doi.org/10.1029/2023WR035920) | A | Mekong Delta, 1980–2020, backward | ERA5 | n/c | n/c |
| 58 | Liu, Guo, Zhang et al. (2024) Moisture sources of precipitation over the Pearl River Basin. IJOC. [10.1002/joc.8447](https://doi.org/10.1002/joc.8447) | A | Pearl River Basin, 1980–2020 | ERA5 | n/c | n/c |
| 59 | Cao, Wang, Wei et al. (2024) Revegetation impacts on moisture recycling… Loess Plateau. WRR. [10.1029/2024WR038199](https://doi.org/10.1029/2024WR038199) | A | Loess Plateau, 1982–2019 | ERA5 | "modified WAM-2layers" | n/c |
| 60 | Bedoya-Soto & Poveda (2024) Moisture recycling in the Colombian Andes. WRR. [10.1029/2022WR033601](https://doi.org/10.1029/2022WR033601) | A | NW tropical South America (4°S–12°N, 80°W–66°W) regional runs, 1980–2020 | ERA5 0.25° native | n/c | n/c |
| 61 | De Hertog, Lopez-Fabara, van der Ent et al. (2024) Effects of idealized land cover and land management changes on the atmospheric water cycle. ESD. [10.5194/esd-15-265-2024](https://doi.org/10.5194/esd-15-265-2024) | R | Global, land-cover experiments | **3 ESMs** (LAMACLIMA: CESM, MPI-ESM, EC-Earth); 6 h, EC-Earth atmosphere daily; pressure levels | **adapted** v2; inputs interpolated to 15 min | adapted code on GitHub (VUB-HYDR/2023) |
| 62 | Franco-Díaz, Klingaman, Turner et al. (2024) SST biases and the East Asian Summer Monsoon in MetUM GA7. Clim. Dyn. [10.1007/s00382-023-06954-w](https://doi.org/10.1007/s00382-023-06954-w) | A | East Asia | **MetUM GA7** + ERA5 | n/c | n/c |
| 63 | Zhang, Tang, Zhao et al. (2024) 2020 vs 1998 super Meiyu-flood events in the Yangtze. WACE. [10.1016/j.wace.2024.100644](https://doi.org/10.1016/j.wace.2024.100644) | A | Yangtze, Meiyu 1998 and 2020 | ERA5 | n/c | n/c |
| 64 | Liu, Tang, Zhang et al. (2024) Evaporation from melting Arctic sea ice and cold-season land precipitation. npj Clim. Atmos. Sci. [10.1038/s41612-024-00680-8](https://doi.org/10.1038/s41612-024-00680-8) | R | Arctic seas, forward | ERA5 1° | dt **4 min** for stability at high latitude; checked against UTrack | no |
| 65 | Carr & Ummenhofer (2024) Atmospheric circulation variability and US Midwest moisture sources. J. Climate. [10.1175/JCLI-D-23-0178.1](https://doi.org/10.1175/JCLI-D-23-0178.1) | A | US Midwest | ERA5 | n/c | n/c |
| 66 | Argüeso, Marcos, Amores (2024) Storm Daniel fueled by anomalously high SSTs in the Mediterranean. npj Clim. Atmos. Sci. [10.1038/s41612-024-00872-2](https://doi.org/10.1038/s41612-024-00872-2) | R | Greece 3–9 Sep 2023 and Libya 7–12 Sep 2023, backward | ERA5 | **v3.0.0** (Zenodo) | on request |
| 67 | Posada-Marín, Salazar, Rulli et al. (2024) Upwind moisture supply increases risk to water security. Nat. Water. [10.1038/s44221-024-00291-w](https://doi.org/10.1038/s44221-024-00291-w) | V | 10 largest basins (check of UTrack) | ERA-I (per supplement) | n/c | UTrack code |
| 68 | Keys et al. (2024) Atmospheric water recycling an essential feature of critical natural asset stewardship. Glob. Sustain. [10.1017/sus.2023.24](https://doi.org/10.1017/sus.2023.24) | D | Global | ERA-I runs | — | — |
| 69 | Kalverla, Benedict, Weijenborg, van der Ent (2025) Atmospheric moisture tracking with WAM2layers v3. GMD. [10.5194/gmd-18-4335-2025](https://doi.org/10.5194/gmd-18-4335-2025) | R | Eiffel 13–14 Jul 2021 back to 1 Jul; Volta (Ghana) evaporation Jul 1998, forward to end of Aug | ERA5 0.25° | v3 | code, docs, 4TU example data |
| 70 | Zhang, Zhong, Cai et al. (2025) Multi-model dataset of global atmospheric moisture source–sink relationships (AMSSRAB). Sci. Data. [10.1038/s41597-025-06123-0](https://doi.org/10.1038/s41597-025-06123-0) | R | Global, every cell, by season | ERA5 (with UTrack and WaterSip) 1°, 80°S–80°N | **v2.4.08** (WAM2layersPython release) | dataset at TPDC [10.11888/Atmos.tpdc.30047842](https://doi.org/10.11888/Atmos.tpdc.30047842) (this DOI did not resolve on 21 Dec 2026) |
| 71 | Sala, Zorzetto, Li (2025) Land and oceanic moisture contributions to summer rainfall over the SE US. JGR-A. [10.1029/2024JD042039](https://doi.org/10.1029/2024JD042039) | A | SE US, per rainfall-intensity class | reanalysis (n/c) | n/c | n/c |
| 72 | Sala (2025) Ocean and land moisture contributions to Midwest US summertime precipitation. Clim. Dyn. [10.1007/s00382-025-07617-8](https://doi.org/10.1007/s00382-025-07617-8) | A | US Midwest | n/c (closed) | n/c | n/c |
| 73 | Zhang, Wu, Wang-Erlandsson et al. (2025) Significant shifts in continental precipitation sources in the 21st century. WRR. [10.1029/2025WR040157](https://doi.org/10.1029/2025WR040157) | A | Global continents, 1941–2023 | ERA5 (period matches the 4TU preprocessed 1941–2024 set; n/c) | n/c, likely v3 | n/c |
| 74 | Wei, Wang, Cao et al. (2025) Has the Three Gorges Reservoir impacted regional moisture recycling? WRR. [10.1029/2024WR038208](https://doi.org/10.1029/2024WR038208) | A | TGR basin, 1980–2002 vs 2003–2022, backward; tests forcing data, **timesteps** and WAM vs UTrack | ERA5 and others | n/c | n/c |
| 75 | Wang, Feng, Xu et al. (2025) Increasing Selin Co lake area in the TP and its moisture cycle. Sustainability. [10.3390/su17052024](https://doi.org/10.3390/su17052024) | R | Selin Co basin, 1991–2020, backward | ERA5 0.25° hourly (dew point and TCWV too) | v3 (cites readthedocs); dt 10 min | on request |
| 76 | Yue, Li, Xiao (2025) Bimodal precipitation seasonality … Western TP. J. Hydrol. Reg. Stud. [10.1016/j.ejrh.2025.102634](https://doi.org/10.1016/j.ejrh.2025.102634) | A | Western TP | n/c | n/c | n/c |
| 77 | Ampting, van der Ent, van de Giesen et al. (2025, preprint) Recent rise of Lake Nakuru water levels… EarthArXiv. [10.31223/X5M70D](https://doi.org/10.31223/X5M70D) | R | Lake Nakuru (Kenya), from 1981, backward 10 days; domain 40°S–40°N, 0–100°E | ERA5 hourly 0.25° | v3 (GitHub, Zenodo) | code link only |
| 78 | Cui, Lian, van der Ent et al. (2026) Atmospheric circulation vs ET in reshaping terrestrial moisture recycling. Sci. Bull. [10.1016/j.scib.2025.11.060](https://doi.org/10.1016/j.scib.2025.11.060) | A | Global | n/c | n/c | n/c |
| 79 | Cui, Piao, Huntingford et al. (2026) Historical deforestation drives strong rainfall decline across the southern Amazon. Nat. Commun. [10.1038/s41467-026-68361-z](https://doi.org/10.1038/s41467-026-68361-z) | R | Amazon, forward per cell | ERA5 with GLEAM/GPCP-based fluxes | v2 style (dt 15 min); uses Link 2020 data as well | data sources listed |
| 80 | Weng, Fu, Hung et al. (2026) Hydrological regimes and drainage systems of aerial rivers across South America. Nat. Commun. [10.1038/s41467-026-76303-y](https://doi.org/10.1038/s41467-026-76303-y) | R | South America, 2006–2015 | ERA-I 1.5°, 3 h | v2 settings (cites the v3 GitHub repository) | code link |
| 81 | Bakels, Wang-Erlandsson, van der Ent et al. (2026) Enhanced dry-season moisture recycling in the Congo and Amazon. WRR. [10.1029/2025WR043039](https://doi.org/10.1029/2025WR043039) | A | Amazon and Congo, dry seasons 1980–2023 | n/c (paywall blocked) | n/c, likely v3 | n/c |
| 82 | Zhang, Gao, Wang-Erlandsson et al. (2026) Origins of precipitation in the world's water towers. GRL. [10.1029/2025GL118244](https://doi.org/10.1029/2025GL118244) | A | 73 water-tower units, with UTrack | n/c | n/c | n/c |
| 83 | Wang, Wu, Zhang et al. (2026) Reduced upwind moisture transport and drought in the agro-pastoral ecotone of N China. GRL. [10.1029/2025GL119587](https://doi.org/10.1029/2025GL119587) | A | N China ecotone, 2000–2023 | n/c | n/c | n/c |
| 84 | Humphreys, Keys, Schumacher et al. (2026, preprint) Evaporative moisture sources of Colorado's Front Range… 2023. EGUsphere. [10.5194/egusphere-2026-796](https://doi.org/10.5194/egusphere-2026-796) | R | Front Range, MJJ 2023 vs 2000–2022, backward; domain 0–80°N; 3-month spin-up | ERA5 hourly | **v3.0.0-beta.5** | no statement |
| 85 | Deng, Quan, Tang et al. (2026) Hydrological implications of vegetation-associated precipitation recycling… Loess Plateau. HESS. [10.5194/hess-30-5455-2026](https://doi.org/10.5194/hess-30-5455-2026) | R | Loess Plateau, Jul–Aug 2000–2022, backward | ERA5 hourly 0.25° | dt 10 min (CFL argument); layer ~812 hPa | n/c |
| 86 | Fohrmann, Szemkus, Heuser et al. (2026, preprint) Influence of soil moisture on the heavy precipitation event in July 2021 in Western Europe. EGUsphere. [10.5194/egusphere-2026-2424](https://doi.org/10.5194/egusphere-2026-2424) | R | Ahr/Eiffel region, precipitation 13–15 Jul 2021 tracked back to 1 Jul; domain 80°W–60°E, 25–65°N | **ICON** runs (ICON-DREAM + wet/dry soil scenarios), hourly, regridded to **0.15°** | v3 | output Zenodo [10.5281/zenodo.19818501](https://doi.org/10.5281/zenodo.19818501); plotting code GitHub tfohrmann/july21_eval |
| 87 | Wang, Miao, Shen et al. (2026) Moisture sink regions between wet and dry years in the Yellow River Basin. WACE. [10.1016/j.wace.2026.100934](https://doi.org/10.1016/j.wace.2026.100934) | A | Yellow River Basin, 1980–2023, forward | ERA5 | n/c | n/c |
| 88 | Wang, Miao, Ji et al. (2026) Trends in atmospheric net moisture flux… Yellow River Basin. Earth's Future. [10.1029/2025EF007347](https://doi.org/10.1029/2025EF007347) | A | Yellow River Basin, 1980–2023, forward and backward | ERA5 | n/c | n/c |
| 89 | Zhang, Li, Zorn et al. (2026) Precipitation sources and evaporation sinks of China's drylands 2001–2024. J. Hydrol. Reg. Stud. [10.1016/j.ejrh.2026.104229](https://doi.org/10.1016/j.ejrh.2026.104229) | A | China drylands, both directions | ERA5 | n/c | n/c |
| 90 | Hou & Yurova (2026) Spring vegetation greening and moisture recycling in the eastern TP. JHM. [10.1175/JHM-D-25-0140.1](https://doi.org/10.1175/JHM-D-25-0140.1) | A | Eastern TP, 2001–2017 | ERA5, GPM-IMERG | n/c | n/c |
| 91 | Hung, Lin, Tseng et al. (2026, preprint) AguaTrack-ARCO-SA: a 30-year high-resolution moisture tracking dataset for South America. ESSD Discuss. [10.5194/essd-2026-547](https://doi.org/10.5194/essd-2026-547) | R | ~25,000 South American land cells, each tracked back; 1990–2019, daily | ERA5 0.25°, 22 model levels (ARCO-ERA5) | **v3** (compared with v2 in replies) | data Hugging Face [10.57967/hf/8650](https://doi.org/10.57967/hf/8650); tutorial GitHub (generation code still to be added) |
| 92 | Benedict, Keune, Weijenborg et al. (2026) INSPIRE: three extreme precipitation case studies. BAMS. [10.1175/BAMS-D-25-0057.1](https://doi.org/10.1175/BAMS-D-25-0057.1) | R | Pakistan 10–24 Aug 2022; E Australia 22–28 Feb 2022; Scotland 6–8 Oct 2023 (atmospheric river); backward, 35 days for WAM2layers (other methods 10–90 days) | ERA5 1 h, 0.25°, 22 model levels, global; common sink masks; IPCC source regions | v3 (configs and logs on 4TU are named "rerun_v321"); dt 6 min; kvf 3; 14-method intercomparison | all method outputs on 4TU [10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5](https://doi.org/10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5); notebooks [10.5281/zenodo.17242977](https://doi.org/10.5281/zenodo.17242977) |
| 93 | Wang, Tang, Yu (2026, preprint) Summer precipitation recycling ratio and moisture sources over eastern China. Research Square. [10.21203/rs.3.rs-9993443/v1](https://doi.org/10.21203/rs.3.rs-9993443/v1) | R | Eastern China, May–Aug 1979–2019 | ERA5 and two RCMs (**RegCM, WRF**) interpolated to **0.125°** | v3 (cites Kalverla 2025) | n/c |
| 94 | Feder, Randall, Dazlich (2026, preprint) Reconstructed Pliocene SSTs strengthen the North American Monsoon. ESS Open Archive. [10.22541/essoar.15013754/v1](https://doi.org/10.22541/essoar.15013754/v1) | A | SW United States (split at 115°W), JJA, backward | Pliocene climate model runs | n/c | monthly model output and masks on Zenodo ([10.5281/zenodo.24023108](https://doi.org/10.5281/zenodo.24023108)) |
| 95 | He, Tang, Lan et al. (2026) Precipitation recycling and summer precipitation variability. Clim. Dyn. [10.1007/s00382-026-08112-4](https://doi.org/10.1007/s00382-026-08112-4) | A | n/c (closed) | n/c | n/c | n/c |
| 96 | Du, Yan, He et al. (2026/2027) External moisture vs local recycling in the TP summer precipitation dipole. J. Hydrol. [10.1016/j.jhydrol.2026.136854](https://doi.org/10.1016/j.jhydrol.2026.136854) | A | TP | n/c (closed) | n/c | n/c |
| 97 | Guo, Zuo, Xu et al. (2026) Vegetation greening modulates precipitation pattern in China. Earth's Future. [10.1029/2026EF008972](https://doi.org/10.1029/2026EF008972) | A | China | n/c | "advanced moisture tracking model" (WAM2layers per citation) | n/c |
| 98 | Zhang, Wang, Janus et al. (2026) Intensity-stratified moisture sources in major global river basins. J. Hydrol. [10.1016/j.jhydrol.2026.135049](https://doi.org/10.1016/j.jhydrol.2026.135049) | A | Global basins | n/c (closed) | n/c | n/c |
| 99 | Yuan, Wang, Yang et al. (2026) Enhanced internal moisture redistribution… summer wetting over the TP. Adv. Atmos. Sci. [10.1007/s00376-026-6078-5](https://doi.org/10.1007/s00376-026-6078-5) | A | TP | n/c (closed) | n/c | n/c |
