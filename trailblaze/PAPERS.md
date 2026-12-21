# Published uses of WAM-2layers / WAM2layers

Compiled 2026-12-21. Sources: OpenAlex (papers citing the v3 GMD paper, the Zenodo concept DOI 10.5281/zenodo.7010594, ESD 2014, HESS 2013, ACP 2024, plus full-text search for "WAM-2layers" / "WAM2layers"), the authors' own list of 62 primary studies in the v3 paper supplement (`WAM2layers primary - essential info.xlsx`, doi:10.5194/gmd-18-4335-2025-supplement), Europe PMC, and web search.
Every paper's authors, title, journal, year and DOI were checked against Crossref. Titles in the table
are sometimes shortened, so copy them from the DOI. A second check resolved all 114 DOIs: 104 on Crossref,
9 data DOIs at doi.org, and one that did not resolve (marked).
Settings come from the full text where it could be read (marked **[ft]**). Otherwise they come from the abstract or the v3 supplement (**[abs]**), so the details are thinner.

Use: **R** = ran the model (confirmed in the text). **A** = the abstract says it ran WAM-2layers, but the details were not checked. **D** = reused an existing WAM-2layers output dataset. **V** = WAM-2layers only for comparison or validation.
Repro (reproducibility): **easy** = version and config/data given; **possible** = settings described; **hard** = custom version, coupled models, or unclear settings.
Example potential: **+++** strong candidate, **++** useful, **+** limited.
n/c = not checked; n/s = not stated in the text that was read.

## Pre-v2 and v2 era (2010–2019)

| # | Citation | Use | Target, period, direction | Forcing, resolution | Version, settings | Shared | Repro | Example potential |
|---|---|---|---|---|---|---|---|---|
| 1 | van der Ent, Savenije, Schaefli, Steele-Dunne (2010) Origin and fate of atmospheric moisture over continents. WRR. doi:10.1029/2010WR009127 | R | Global continents, 1999–2008, forward and backward | ERA-Interim 1.5° | WAM **1-layer** (predecessor), MATLAB | no | hard | + (historic baseline only) |
| 2 | Keys et al. (2012) Analyzing precipitationsheds… Biogeosciences. doi:10.5194/bg-9-733-2012 [ft] | R | Dryland sink regions, 1998–2008, backward | ERA-I 1.5° | WAM (adapted 1-layer) | no | hard | + |
| 3 | van der Ent & Savenije (2013) Oceanic sources of continental precipitation… WRR. doi:10.1002/wrcr.20296 [abs] | A | Global oceans→land, forward | ERA-I | WAM (layer count n/c) | n/c | hard | + |
| 4 | van der Ent, Tuinenburg, Knoche, Kunstmann, Savenije (2013) Should we use a simple or complex model…? HESS. doi:10.5194/hess-17-4869-2013 [ft] | R | West Africa, RCM "virtual reality" test | MM5 regional climate model output | WAM 1-layer, then extended to **2 layers** (origin of WAM-2layers) | no | hard | ++ (benchmark idea: online tagging as truth) |
| 5 | van der Ent, Wang-Erlandsson, Keys, Savenije (2014) Contrasting roles of interception and transpiration… Part 2. ESD. doi:10.5194/esd-5-471-2014 [ft] | R | Global, tagged interception/transpiration, forward and backward, 1999–2008 | STEAM E + ERA-I 1.5°, 3-6 h | **v2.3.01** (MATLAB); dt 0.25 h; layer split ~ model level near 800 hPa | code later on GitHub (ruudvdent/WAM2layersPython) | possible | + |
| 6 | Keys, Barnes, van der Ent, Gordon (2014) Variability of moisture recycling using a precipitationshed framework. HESS. doi:10.5194/hess-18-3937-2014 [ft] | R | W Sahel, N China, La Plata; growing seasons 1980–2011; backward | ERA-I 1.5° and MERRA 1.0°×1.25° | v2.3.01; dt 15 min | no | possible | ++ (two-reanalysis comparison; non-square MERRA grid) |
| 7 | Zemp et al. (2014) On the importance of cascading moisture recycling in South America. ACP. doi:10.5194/acp-14-13337-2014 [ft] | R | South America, each land cell, 2001–2010 | MODIS+TRMM ("MOD") and land-flux ensemble ("LFE") inputs, with ERA-I dynamics; 1.5°, 3 h | v2.3.01 | no | hard | + |
| 8 | van der Ent (2014) A new view on the hydrological cycle over continents. PhD thesis, TU Delft. doi:10.4233/uuid:0ab824ee-6956-4cc3-b530-3245ab4f32be [abs] | R | Global | ERA-I | WAM-2layers model description (chapter 2) | thesis | possible | + |
| 9 | Zhao et al. (2016) Source of atmospheric moisture and precipitation over China's major river basins. Front. Earth Sci. doi:10.1007/s11707-015-0497-4 [abs] | A | China river basins | ERA-I | n/c | n/c | hard | + |
| 10 | Keys, Wang-Erlandsson, Gordon (2016) Revealing Invisible Water… PLOS ONE. doi:10.1371/journal.pone.0151993 [ft] | R | Global, land evaporation forward, 1997–2014 | ERA-I 1.5°, 3 h | v2 (n/s); dt 15 min (linear interpolation) | data on TU Delft repository | possible | + |
| 11 | Duerinck et al. (2016) Observed soil moisture–precipitation feedback in Illinois… JHM. doi:10.1175/JHM-D-15-0032.1 [abs] | A | Illinois, May–July 2003–2013, backward | ERA-I | n/c | n/c | possible | ++ (small sink, soil moisture link) |
| 12 | van der Ent & Tuinenburg (2017) The residence time of water in the atmosphere revisited. HESS. doi:10.5194/hess-21-779-2017 [ft] | R | Global age tracking, 2002–2008 (+1 yr spin-up) | ERA-I 1.5° | v2 with added age tracking; dt 0.25 h; notes polar instability | no | possible | + |
| 13 | Zemp et al. (2017) Self-amplified Amazon forest loss… Nat. Commun. doi:10.1038/ncomms14681 [ft] | R | Amazon networks | Monthly P/ET downscaled to 3 h with ERA-I, 1.5° | V2.3.01 | on request; "basic version" on GitHub | hard | + |
| 14 | Li et al. (2017) Grassland restoration reduces water yield… Sci. Rep. doi:10.1038/s41598-017-02413-9 [ft] | R | Yangtze headstream, regional recycling | ERA-I | n/s | no | hard | + |
| 15 | Keys et al. (2017) Approaching moisture recycling governance. Glob. Environ. Change. doi:10.1016/j.gloenvcha.2017.04.007 | D | Global precipitationsheds | ERA-I | reuses earlier runs | n/c | hard | + |
| 16 | Wang-Erlandsson et al. (2018) Remote land use impacts on river flows through atmospheric teleconnections. HESS. doi:10.5194/hess-22-4311-2018 [ft] | R | Global, forward, 2000–2013 (spin-up 1999/2014), iteratively coupled with STEAM | ERA-I 6 h model levels, MSWEP P, 1.5° | **MATLAB** v2; dt 15 min | Python version link only | hard | + |
| 17 | Weng et al. (2018) Aerial and surface rivers… HESS. doi:10.5194/hess-22-911-2018 [ft] | R/D | Amazon to Peru/Bolivia, 2000–2010, backward | Reuses Zemp "MOD" run, 1.5°, 3 h | v2.3.01; layer ~800 hPa | GitHub link to v2 Python | hard | + |
| 18 | Keys, Wang-Erlandsson, Gordon (2018) Megacity precipitationsheds… PLOS ONE. doi:10.1371/journal.pone.0194311 [ft] | R | 29 megacities, 36 years, backward | ERA-I 6 h (q, u, v, ps), 3 h (P, E) | v2; dt 15 min | output at CSU repository (hdl:10217/184640) | possible | ++ (small urban sinks; published output to compare with) |
| 19 | Keys & Wang-Erlandsson (2018) On the social dynamics of moisture recycling. ESD. doi:10.5194/esd-9-829-2018 [ft] | R | Mongolia, Niger, Bolivia, backward | ERA-I 6 h | v2 | "from other work" | possible | + |
| 20 | Guo et al. (2019) Moisture sources for East Asian precipitation… JHM. doi:10.1175/JHM-D-18-0188.1 [ft] | R | 5 East Asian subregions, 1979–2015, backward | ERA-I 1.5°, 6 h model levels | v2 (n/s) | supplement only | possible | + |
| 21 | Zhang, Tang, Chen, van der Ent et al. (2019) Moisture source changes… northern and southern Tibetan Plateau. JHM. doi:10.1175/JHM-D-18-0094.1 [abs] | A | N and S Tibetan Plateau, 1979–2016, backward | ERA-I + observed P and E | "improved" WAM (Zhang et al. 2017 variant) | n/c | hard | + |
| 22 | Findell et al. (2019) Rising temperatures increase importance of oceanic evaporation… J. Climate. doi:10.1175/JCLI-D-19-0145.1 [abs] | A | Global recycling, historical and future | **GFDL-ESM2G** (Earth system model) + 2 reanalyses | v2 (n/c) | n/c | hard | +++ for CMIP7 (template: ESM historical + scenario) |
| 23 | Weng et al. (2019) Aerial river management by smart cross-border reforestation. Land Use Policy. doi:10.1016/j.landusepol.2019.03.010 [abs] | D/A | Santa Cruz de la Sierra (Bolivia), backward | ERA-I-based | v2 | n/c | hard | + |

## 2020–2023 (v2 Python era, mostly ERA-I then ERA5)

| # | Citation | Use | Target, period, direction | Forcing, resolution | Version, settings | Shared | Repro | Example potential |
|---|---|---|---|---|---|---|---|---|
| 24 | Benedict, van Heerwaarden, van der Ent et al. (2020) Decline in terrestrial moisture sources of the Mississippi River basin in a future climate. JHM. doi:10.1175/JHM-D-19-0094.1 [abs] | A | Mississippi basin, present and future (RCP4.5), backward | **EC-Earth** ~25 km | v2 (EC-Earth preprocessing script existed in v3 betas until removed in beta.4) | n/c | hard | +++ for CMIP7 |
| 25 | Bosmans et al. (2020) Precession- and obliquity-induced changes in moisture sources… N Africa. Paleoceanogr. Paleoclimatol. doi:10.1029/2019PA003655 [abs] | A | North Africa monsoon, orbital experiments | **EC-Earth** | v2 | n/c | hard | ++ (non-standard calendars and climates) |
| 26 | Zhang, C. (2020) Moisture sources for precipitation in Southwest China in summer… J. Hydrol. doi:10.1016/j.jhydrol.2020.125333 | A | SW China summer | ERA-I | n/c (closed) | n/c | hard | + |
| 27 | Zhang, C. (2020) Moisture source assessment … Tibetan Plateau. ERL. doi:10.1088/1748-9326/abac78 [ft] | R | Tibetan Plateau, backward | TRMM P + observation-based E + ERA-I | WAM-2layers (Zhang et al. 2017 variant) | on request | hard | + |
| 28 | Zhang, Y. et al. (2020) Atmospheric Basins… JGR-A. doi:10.1029/2020JD032796 [abs] | R | Global 3° networks, summers/winters 2007–2016 | ERA-I and MERRA-2 | v2 Python (n/c) | n/c | possible | + |
| 29 | Link, van der Ent, Berger et al. (2020) The fate of land evaporation – a global dataset. ESSD. doi:10.5194/essd-12-1897-2020 [ft] | R | Global, forward from every land cell, 2001–2018 | ERA-I 1.5°, 3–6 h, model levels | **v2 Python** (van der Ent 2019) with modified pre/post-processing | dataset at PANGAEA doi:10.1594/PANGAEA.908705 | possible | ++ (published global output, regression target for global forward runs) |
| 30 | Guo, van der Ent, Klingaman et al. (2020) Effects of horizontal resolution and air–sea coupling on simulated moisture source for East Asian precipitation in MetUM GA6/GC2. GMD. doi:10.5194/gmd-13-6011-2020 [ft] | R | East Asia, backward | ERA-I 1.5° and **MetUM** (HadGEM3) runs at several resolutions | v2 | n/c | hard | +++ for CMIP7 (UK model family, like UKESM) |
| 31 | Ampuero et al. (2020) The forest effects on the isotopic composition of rainfall in the NW Amazon. JGR-A. doi:10.1029/2019JD031445 [abs] | A | NW Amazon | ERA-I | n/c | n/c | hard | + |
| 32 | Benedict, van Heerwaarden, van der Linden, Weerts, Hazeleger (2021) Anomalous moisture sources of the Rhine basin during the extremely dry summers of 2003 and 2018. WACE. doi:10.1016/j.wace.2020.100302 [abs] | A | Rhine basin, summers 1979–2018 (2003, 2018), backward | ERA5 | v2 Python (n/c) | n/c | possible (core developers) | +++ (basin next to the Eiffel domain, drought rather than flood) |
| 33 | Pranindita et al. (2022) Moisture recycling and forests as a moisture source during European heatwaves. Clim. Dyn. doi:10.1007/s00382-021-05921-7 [abs] | A | N, W and S Europe, 20 heatwaves 1979–2018, backward | ERA-I (per v3 supplement) | n/c | n/c | possible | ++ |
| 34 | Mu, Biggs, De Sales (2021) Forests mitigate drought in an agricultural region of the Brazilian Amazon. GRL. doi:10.1029/2020GL091380 [abs] | A | Mato Grosso | ERA-I | n/c | n/c | possible | + |
| 35 | Cluett, Thomas, Evans, Keys (2021) Seasonal variations in moisture origin explain… isotope seasonality. JGR-A. doi:10.1029/2020JD033543 [abs] | A | n/c | ERA-I | n/c | n/c | possible | + |
| 36 | Xiao & Cui (2021) Source of evaporation for the seasonal precipitation in the Pearl River Delta. WRR. doi:10.1029/2020WR028564 [abs] | A | Pearl River Delta | ERA5 | n/c | n/c | possible | + |
| 37 | Liu, Zhang, Tang et al. (2021) Moisture source variations for summer rainfall in different intensity classes over Huaihe. Clim. Dyn. doi:10.1007/s00382-021-05762-4 [abs] | A | Huaihe basin, summer | ERA-I | n/c | n/c | possible | + |
| 38 | Li, Wang, Peng et al. (2021) Contribution of moisture sources to precipitation changes in the Three Gorges Reservoir Region. HESS. doi:10.5194/hess-25-4759-2021 [ft] | R | Three Gorges region, 1979–2015, backward | ERA-I 6 h, 17 model levels, regridded to 1°; MERRA-2 check | v2; dt 0.25 h; layer split at ~813 hPa (8th of 17 levels) | n/c | possible | + |
| 39 | Al Hasan, Link, van der Ent (2021) Effect of water vapor from land on the 2018 drought in Europe. Water. doi:10.3390/w13202856 [ft] | D | Europe May–Oct 2018 | Link et al. (2020) dataset | — | — | easy (data public) | + |
| 40 | Link, Berger, van der Ent et al. (2021) Fate of evaporated water across basin boundaries… EST. doi:10.1021/acs.est.0c04526 | D | Global basins | Link 2020 dataset | — | — | easy | + |
| 41 | Liu, Garcia, Zhang, Tang (2022) Recent decrease in summer precipitation over the Iberian Peninsula… HESS. doi:10.5194/hess-26-1925-2022 [ft] | R | Iberian Peninsula summers, 1980–1997 vs 1998–2019, backward | ERA5 | n/s | on request | hard | ++ (European, small domain) |
| 42 | Keys, Warrier, van der Ent et al. (2022) Analysis of Kenya's atmospheric moisture sources and sinks. Earth Interact. doi:10.1175/EI-D-21-0016.1 [abs] | A | Kenya, backward and forward | **MERRA-2** | v2 (n/c) | n/c | possible | ++ (MERRA-2 input; Africa) |
| 43 | Shi, Li, Zhao et al. (2022) Atmospheric recycling of agricultural ET in the Tarim Basin. Front. Earth Sci. doi:10.3389/feart.2022.950299 [ft] | R | Tarim Basin, 39 years, forward and backward, irrigation scenarios | ERA5 0.75°, 17 model levels | v2 Python from GitHub; layer split at ERA5 level 113 (~835 hPa); dt 0.25 h; global domain without poles | code is v2 | possible | + |
| 44 | Lobos-Roco et al. (2022) Multi-scale temporal analysis of evaporation on a saline lake in the Atacama Desert. HESS. doi:10.5194/hess-26-3709-2022 [ft] | R | Atacama saline lake, 1997–2018, forward (fate of lake evaporation) | ERA-I 1.5°, 6/3 h | n/s | n/c | possible | + |
| 45 | Li, Wang, Huang et al. (2022) Spatial distribution of oceanic moisture contributions to precipitation over the Tibetan Plateau. HESS. doi:10.5194/hess-26-6413-2022 [ft] | R | TP, forward from oceans, 1979–2015 | ERA-I, MERRA-2, JRA-55; 1° | v2; dt 0.25 h (tested against 10 min); layer split ~812 hPa; gross vertical flux 4× net / 3× opposite (v2 dispersion) | n/c | possible | ++ (three-reanalysis spread) |
| 46 | Enciso et al. (2022) Precipitation recycling and moisture sources over the Colombian Pacific. Atmosphere. doi:10.3390/atmos13081202 [ft] | R | Colombian Pacific, 1980–2017 | ERA-I, 3 h P/E, 24 pressure levels | v2 | n/c | possible | + |
| 47 | Xia, Welker, Winnick (2022) Seasonality of deuterium excess in non-polar precipitation. GBC. doi:10.1029/2021GB007245 [abs] | A | Global stations | ERA5 | n/c | n/c | hard | + |
| 48 | Chen, Li, Xiong et al. (2023) Moisture sources of summer precipitation in 1998 and 2020 in the middle and lower Yangtze. IJOC. doi:10.1002/joc.8040 [abs] | A | Yangtze MLYRB, summers 1998 and 2020, backward | ERA5 | n/c | n/c | possible | ++ (famous floods) |
| 49 | Zhang, He, Ren et al. (2023) Precipitation recycling and the shift to heavy precipitation over the TP. Front. Earth Sci. doi:10.3389/feart.2023.1078501 [ft] | R | TP, 1979–2019 | ERA5 hourly | **modified** v2, dt 10 min for ERA5 | n/c | hard | + |
| 50 | Zhang, Liu, Liu et al. (2023) Examining moisture contribution for precipitation in response to climate change and anthropogenic… J. Hydrol. doi:10.1016/j.jhydrol.2023.129562 [abs] | A | n/c | ERA5 | n/c | n/c | hard | + |
| 51 | Yuan, Yang, Sun et al. (2023) Why was Pakistan extreme precipitation stronger in 2022 than in 2010? Adv. Clim. Change Res. doi:10.1016/j.accre.2023.11.016 [abs] | A | Pakistan, Jul–Aug 2010 and 2022, backward | ERA5 | n/c | n/c | possible | +++ (same event as INSPIRE; 4TU input dataset exists) |
| 52 | Yuan, Yang, Lu et al. (2023) Weakened subtropical westerlies reduced early spring precipitation in the SE TP. J. Climate. doi:10.1175/JCLI-D-22-0770.1 [abs] | A | SE TP, spring | ERA5 | n/c | n/c | possible | + |
| 53 | Mu, Biggs, Jones (2023) Shifting circulation and dry-season moisture sources in the Brazilian Amazon. GRL. doi:10.1029/2023GL103167 [abs] | A | Brazilian Amazon dry season | ERA5 | n/c | n/c | possible | + |
| 54 | Posada-Marín, Arias, Jaramillo, Salazar (2023) Global impacts of El Niño on terrestrial moisture recycling. GRL. doi:10.1029/2023GL103147 [abs] | A | Global, 40-year forward | ERA-I | v2 (n/c) | output on Zenodo doi:10.5281/zenodo.7567899 | possible | ++ |
| 55 | Zhang, Chen, Tang, Huang (2023) Fate and changes in moisture evaporated from the Tibetan Plateau (2000–2020). WRR. doi:10.1029/2022WR034165 [abs] | A | TP, forward | ERA5 | "extended Eulerian model" (variant) | n/c | hard | + |

## 2024–2026 (v3 era)

| # | Citation | Use | Target, period, direction | Forcing, resolution | Version, settings | Shared | Repro | Example potential |
|---|---|---|---|---|---|---|---|---|
| 56 | Li, Wang, Tang et al. (2024) Unraveling the discrepancies between Eulerian and Lagrangian moisture tracking models in monsoon- and westerly-dominated basins of the TP. ACP. doi:10.5194/acp-24-10741-2024 [ft] | R | TP basins, precipitation of July 2022 tracked back to 1 June; domain 30°S–80°N, 40°W–140°E; backward | ERA5 1°/3 h (base) and 1°/1 h, 0.25°/3 h, 0.25°/1 h (sensitivity) | **v3.0.0-beta.5**; layer ~810 hPa (~520 hPa over TP); vertical exchange 4×/3× (v2 style); further config in supplement S2 | code GitHub; output Zenodo doi:10.5281/zenodo.12780143 | easy | +++ (before-and-after for the vertical flux fix; FLEXPART comparison) |
| 57 | Zhou & Shi (2024) Precipitation moisture sources during droughts in the Vietnamese Mekong Delta. WRR. doi:10.1029/2023WR035920 [abs] | A | Mekong Delta, 1980–2020, backward | ERA5 | n/c | n/c | possible | + |
| 58 | Liu, Guo, Zhang et al. (2024) Moisture sources of precipitation over the Pearl River Basin. IJOC. doi:10.1002/joc.8447 [abs] | A | Pearl River Basin, 1980–2020 | ERA5 | n/c | n/c | possible | + |
| 59 | Cao, Wang, Wei et al. (2024) Revegetation impacts on moisture recycling… Loess Plateau. WRR. doi:10.1029/2024WR038199 [abs] | A | Loess Plateau, 1982–2019 | ERA5 | "modified WAM-2layers" | n/c | hard | + |
| 60 | Bedoya-Soto & Poveda (2024) Moisture recycling in the Colombian Andes. WRR. doi:10.1029/2022WR033601 [abs] | A | NW tropical South America (4°S–12°N, 80°W–66°W) regional runs, 1980–2020 | ERA5 0.25° native | n/c | n/c | possible | ++ (regional domain, steep terrain) |
| 61 | De Hertog, Lopez-Fabara, van der Ent et al. (2024) Effects of idealized land cover and land management changes on the atmospheric water cycle. ESD. doi:10.5194/esd-15-265-2024 [ft] | R | Global, land-cover experiments | **3 ESMs** (LAMACLIMA: CESM, MPI-ESM, EC-Earth); 6 h, EC-Earth atmosphere daily; pressure levels | **adapted** v2; inputs interpolated to 15 min | adapted code on GitHub (VUB-HYDR/2023) | possible | +++ for CMIP7 (ESM pressure-level output, multi-model) |
| 62 | Franco-Díaz, Klingaman, Turner et al. (2024) SST biases and the East Asian Summer Monsoon in MetUM GA7. Clim. Dyn. doi:10.1007/s00382-023-06954-w [abs] | A | East Asia | **MetUM GA7** + ERA5 | n/c | n/c | hard | ++ for CMIP7 |
| 63 | Zhang, Tang, Zhao et al. (2024) 2020 vs 1998 super Meiyu-flood events in the Yangtze. WACE. doi:10.1016/j.wace.2024.100644 [abs] | A | Yangtze, Meiyu 1998 and 2020 | ERA5 | n/c | n/c | possible | ++ |
| 64 | Liu, Tang, Zhang et al. (2024) Evaporation from melting Arctic sea ice and cold-season land precipitation. npj Clim. Atmos. Sci. doi:10.1038/s41612-024-00680-8 [ft] | R | Arctic seas, forward | ERA5 1° | dt **4 min** for stability at high latitude; checked against UTrack | no | possible | ++ (stress test for the polar wind limit) |
| 65 | Carr & Ummenhofer (2024) Atmospheric circulation variability and US Midwest moisture sources. J. Climate. doi:10.1175/JCLI-D-23-0178.1 [abs] | A | US Midwest | ERA5 | n/c | n/c | possible | + |
| 66 | Argüeso, Marcos, Amores (2024) Storm Daniel fueled by anomalously high SSTs in the Mediterranean. npj Clim. Atmos. Sci. doi:10.1038/s41612-024-00872-2 [ft] | R | Greece 3–9 Sep 2023 and Libya 7–12 Sep 2023, backward | ERA5 | **v3.0.0** (Zenodo) | on request | possible | +++ (well-known event, short, two small sinks) |
| 67 | Posada-Marín, Salazar, Rulli et al. (2024) Upwind moisture supply increases risk to water security. Nat. Water. doi:10.1038/s44221-024-00291-w [ft] | V | 10 largest basins (check of UTrack) | ERA-I (per supplement) | n/c | UTrack code | hard | + |
| 68 | Keys et al. (2024) Atmospheric water recycling an essential feature of critical natural asset stewardship. Glob. Sustain. doi:10.1017/sus.2023.24 | D | Global | ERA-I runs | — | — | hard | + |
| 69 | Kalverla, Benedict, Weijenborg, van der Ent (2025) Atmospheric moisture tracking with WAM2layers v3. GMD. doi:10.5194/gmd-18-4335-2025 [ft] | R | Eiffel 13–14 Jul 2021 back to 1 Jul; Volta (Ghana) evaporation Jul 1998, forward to end of Aug | ERA5 0.25° | v3 | code, docs, 4TU example data | easy | (existing examples) |
| 70 | Zhang, Zhong, Cai et al. (2025) Multi-model dataset of global atmospheric moisture source–sink relationships (AMSSRAB). Sci. Data. doi:10.1038/s41597-025-06123-0 [ft] | R | Global, every cell, by season | ERA5 (with UTrack and WaterSip) 1°, 80°S–80°N | **v2.4.08** (WAM2layersPython release) | dataset at TPDC doi:10.11888/Atmos.tpdc.30047842 (this DOI did not resolve on 21 Dec 2026) | possible | ++ (multi-model global benchmark) |
| 71 | Sala, Zorzetto, Li (2025) Land and oceanic moisture contributions to summer rainfall over the SE US. JGR-A. doi:10.1029/2024JD042039 [abs] | A | SE US, per rainfall-intensity class | reanalysis (n/c) | n/c | n/c | possible | + |
| 72 | Sala (2025) Ocean and land moisture contributions to Midwest US summertime precipitation. Clim. Dyn. doi:10.1007/s00382-025-07617-8 | A | US Midwest | n/c (closed) | n/c | n/c | hard | + |
| 73 | Zhang, Wu, Wang-Erlandsson et al. (2025) Significant shifts in continental precipitation sources in the 21st century. WRR. doi:10.1029/2025WR040157 [abs] | A | Global continents, 1941–2023 | ERA5 (period matches the 4TU preprocessed 1941–2024 set; n/c) | n/c, likely v3 | n/c | possible | ++ |
| 74 | Wei, Wang, Cao et al. (2025) Has the Three Gorges Reservoir impacted regional moisture recycling? WRR. doi:10.1029/2024WR038208 [abs] | A | TGR basin, 1980–2002 vs 2003–2022, backward; tests forcing data, **timesteps** and WAM vs UTrack | ERA5 and others | n/c | n/c | possible | ++ (published timestep sensitivity) |
| 75 | Wang, Feng, Xu et al. (2025) Increasing Selin Co lake area in the TP and its moisture cycle. Sustainability. doi:10.3390/su17052024 [ft] | R | Selin Co basin, 1991–2020, backward | ERA5 0.25° hourly (dew point and TCWV too) | v3 (cites readthedocs); dt 10 min | on request | possible | + |
| 76 | Yue, Li, Xiao (2025) Bimodal precipitation seasonality … Western TP. J. Hydrol. Reg. Stud. doi:10.1016/j.ejrh.2025.102634 [abs] | A | Western TP | n/c | n/c | n/c | possible | + |
| 77 | Ampting, van der Ent, van de Giesen et al. (2025, preprint) Recent rise of Lake Nakuru water levels… EarthArXiv. doi:10.31223/X5M70D [ft] | R | Lake Nakuru (Kenya), from 1981, backward 10 days; domain 40°S–40°N, 0–100°E | ERA5 hourly 0.25° | v3 (GitHub, Zenodo) | code link only | possible | ++ (tiny sink, East Africa) |
| 78 | Cui, Lian, van der Ent et al. (2026) Atmospheric circulation vs ET in reshaping terrestrial moisture recycling. Sci. Bull. doi:10.1016/j.scib.2025.11.060 | A | Global | n/c | n/c | n/c | hard | + |
| 79 | Cui, Piao, Huntingford et al. (2026) Historical deforestation drives strong rainfall decline across the southern Amazon. Nat. Commun. doi:10.1038/s41467-026-68361-z [ft] | R | Amazon, forward per cell | ERA5 with GLEAM/GPCP-based fluxes | v2 style (dt 15 min); uses Link 2020 data as well | data sources listed | hard | + |
| 80 | Weng, Fu, Hung et al. (2026) Hydrological regimes and drainage systems of aerial rivers across South America. Nat. Commun. doi:10.1038/s41467-026-76303-y [ft] | R | South America, 2006–2015 | ERA-I 1.5°, 3 h | v2 settings (cites the v3 GitHub repository) | code link | possible | + |
| 81 | Bakels, Wang-Erlandsson, van der Ent et al. (2026) Enhanced dry-season moisture recycling in the Congo and Amazon. WRR. doi:10.1029/2025WR043039 [abs] | A | Amazon and Congo, dry seasons 1980–2023 | n/c (paywall blocked) | n/c, likely v3 | n/c | possible | ++ |
| 82 | Zhang, Gao, Wang-Erlandsson et al. (2026) Origins of precipitation in the world's water towers. GRL. doi:10.1029/2025GL118244 [abs] | A | 73 water-tower units, with UTrack | n/c | n/c | n/c | possible | + |
| 83 | Wang, Wu, Zhang et al. (2026) Reduced upwind moisture transport and drought in the agro-pastoral ecotone of N China. GRL. doi:10.1029/2025GL119587 [abs] | A | N China ecotone, 2000–2023 | n/c | n/c | n/c | possible | + |
| 84 | Humphreys, Keys, Schumacher et al. (2026, preprint) Evaporative moisture sources of Colorado's Front Range… 2023. EGUsphere. doi:10.5194/egusphere-2026-796 [ft] | R | Front Range, MJJ 2023 vs 2000–2022, backward; domain 0–80°N; 3-month spin-up | ERA5 hourly | **v3.0.0-beta.5** | no statement | possible | ++ (pre-fix version, North America) |
| 85 | Deng, Quan, Tang et al. (2026) Hydrological implications of vegetation-associated precipitation recycling… Loess Plateau. HESS. doi:10.5194/hess-30-5455-2026 [ft] | R | Loess Plateau, Jul–Aug 2000–2022, backward | ERA5 hourly 0.25° | dt 10 min (CFL argument); layer ~812 hPa | n/c | possible | + |
| 86 | Fohrmann, Szemkus, Heuser et al. (2026, preprint) Influence of soil moisture on the heavy precipitation event in July 2021 in Western Europe. EGUsphere. doi:10.5194/egusphere-2026-2424 [ft] | R | Ahr/Eiffel region, precipitation 13–15 Jul 2021 tracked back to 1 Jul; domain 80°W–60°E, 25–65°N | **ICON** runs (ICON-DREAM + wet/dry soil scenarios), hourly, regridded to **0.15°** | v3 | output Zenodo doi:10.5281/zenodo.19818501; plotting code GitHub tfohrmann/july21_eval | easy | +++ (same event as the Eiffel example, model-output forcing) |
| 87 | Wang, Miao, Shen et al. (2026) Moisture sink regions between wet and dry years in the Yellow River Basin. WACE. doi:10.1016/j.wace.2026.100934 [abs] | A | Yellow River Basin, 1980–2023, forward | ERA5 | n/c | n/c | possible | + |
| 88 | Wang, Miao, Ji et al. (2026) Trends in atmospheric net moisture flux… Yellow River Basin. Earth's Future. doi:10.1029/2025EF007347 [abs] | A | Yellow River Basin, 1980–2023, forward and backward | ERA5 | n/c | n/c | possible | + |
| 89 | Zhang, Li, Zorn et al. (2026) Precipitation sources and evaporation sinks of China's drylands 2001–2024. J. Hydrol. Reg. Stud. doi:10.1016/j.ejrh.2026.104229 [abs] | A | China drylands, both directions | ERA5 | n/c | n/c | possible | + |
| 90 | Hou & Yurova (2026) Spring vegetation greening and moisture recycling in the eastern TP. JHM. doi:10.1175/JHM-D-25-0140.1 [abs] | A | Eastern TP, 2001–2017 | ERA5, GPM-IMERG | n/c | n/c | possible | + |
| 91 | Hung, Lin, Tseng et al. (2026, preprint) AguaTrack-ARCO-SA: a 30-year high-resolution moisture tracking dataset for South America. ESSD Discuss. doi:10.5194/essd-2026-547 [ft] | R | ~25,000 South American land cells, each tracked back; 1990–2019, daily | ERA5 0.25°, 22 model levels (ARCO-ERA5) | **v3** (compared with v2 in replies) | data Hugging Face doi:10.57967/hf/8650; tutorial GitHub (generation code still to be added) | easy | ++ (large-scale v3 production, cloud data) |
| 92 | Benedict, Keune, Weijenborg et al. (2026) INSPIRE: three extreme precipitation case studies. BAMS. doi:10.1175/BAMS-D-25-0057.1 [ft] | R | Pakistan 10–24 Aug 2022; E Australia 22–28 Feb 2022; Scotland 6–8 Oct 2023 (atmospheric river); backward, 30 days | ERA5 1 h, 0.25°, 22 model levels; common sink masks; IPCC source regions | v3 (14-method intercomparison) | all method outputs on 4TU doi:10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5; notebooks doi:10.5281/zenodo.17242977 | easy | +++ (community benchmark) |
| 93 | Wang, Tang, Yu (2026, preprint) Summer precipitation recycling ratio and moisture sources over eastern China. Research Square. doi:10.21203/rs.3.rs-9993443/v1 [ft] | R | Eastern China, May–Aug 1979–2019 | ERA5 and two RCMs (**RegCM, WRF**) interpolated to **0.125°** | v3 (cites Kalverla 2025) | n/c | possible | ++ (RCM forcing at very high resolution) |
| 94 | Feder, Randall, Dazlich (2026, preprint) Reconstructed Pliocene SSTs strengthen the North American Monsoon. ESS Open Archive. doi:10.22541/essoar.15013754/v1 [abs] | A | SW United States (split at 115°W), JJA, backward | Pliocene climate model runs | n/c | monthly model output and masks on Zenodo (doi:10.5281/zenodo.24023108) | possible | ++ (climate-model forcing) |
| 95 | He, Tang, Lan et al. (2026) Precipitation recycling and summer precipitation variability. Clim. Dyn. doi:10.1007/s00382-026-08112-4 | A | n/c (closed) | n/c | n/c | n/c | hard | + |
| 96 | Du, Yan, He et al. (2026/2027) External moisture vs local recycling in the TP summer precipitation dipole. J. Hydrol. doi:10.1016/j.jhydrol.2026.136854 | A | TP | n/c (closed) | n/c | n/c | hard | + |
| 97 | Guo, Zuo, Xu et al. (2026) Vegetation greening modulates precipitation pattern in China. Earth's Future. doi:10.1029/2026EF008972 [abs] | A | China | n/c | "advanced moisture tracking model" (WAM2layers per citation) | n/c | possible | + |
| 98 | Zhang, Wang, Janus et al. (2026) Intensity-stratified moisture sources in major global river basins. J. Hydrol. doi:10.1016/j.jhydrol.2026.135049 | A | Global basins | n/c (closed) | n/c | n/c | hard | + |
| 99 | Yuan, Wang, Yang et al. (2026) Enhanced internal moisture redistribution… summer wetting over the TP. Adv. Atmos. Sci. doi:10.1007/s00376-026-6078-5 | A | TP | n/c (closed) | n/c | n/c | hard | + |

**Cite WAM2layers but the model use was not confirmed, so these are left out of the counts:** Thompson et al. 2026 Clim. Dyn. (doi:10.1007/s00382-026-08181-5, July 2021 floods), Aerenson et al. 2026 GRL (doi:10.1029/2026GL122565, CONUS trends), Cattelan et al. 2026 GRL (doi:10.1029/2026GL122705), Bai & Tian 2026 J. Hydrol. (doi:10.1016/j.jhydrol.2026.135157), Sheehan et al. 2023 J. Climate (doi:10.1175/JCLI-D-22-0288.1), Dominguez et al. 2020 JHM (2L-DRM, compares with WAM-type models).
**Checked and excluded (another tracking model):** Tuinenburg & Staal 2020 (UTrack), te Wierik et al. 2022 (FLEXPART), Dey et al. 2023 (TRACMASS), Wunderling et al. 2026 Nature (UTrack), Pranindita et al. 2025 Nat. Water (UTrack), De Petrillo et al. 2025 (UTrack), Fahrländer et al. 2024 (Lagrangian), Huang et al. 2026 Nat. Commun. (UTrack data), Guan et al. 2022 (HYSPLIT), Nakamura et al. 2026 (own 2D model).

## Summary

99 verified entries. Of these, 42 were checked in the full text and 57 rest on the abstract or supplement. Excluding the 1-layer predecessors and the dataset reuses, about 85 ran WAM-2layers.

**By version (as stated in the paper):**
- WAM 1-layer predecessor: 3–4.
- v2.x named explicitly: about 12 (v2.3.01 MATLAB ×6, MATLAB/Python v2 ×4, v2.4.08 ×1).
- Modified or "improved" variants (Zhang/Tang group, Cao/Wei group, De Hertog): about 8.
- v3.x: 12 (v3.0.0-beta.5 ×2, v3.0.0 ×1, other v3 ×9).
- Not stated or not checked: about 60. Most papers give no version at all, and none gives a config file.

**By forcing (some use several):**
- ERA-Interim: about 35.
- ERA5: about 50, all from 2021 on.
- MERRA/MERRA-2: 5. JRA-55: 1.
- Climate or weather model output: 12. These are MM5, GFDL-ESM2G, EC-Earth ×2, MetUM ×2, the 3 LAMACLIMA ESMs, ICON, RegCM/WRF and a Pliocene GCM.
- Observation-merged fluxes (STEAM, MODIS/TRMM, MSWEP, GLEAM): about 7.

**By region:**
- Tibetan Plateau and China: about 33.
- South America: about 15.
- Global: about 16.
- Africa: about 6.
- Europe: about 7.
- North America: about 7.
- South and Southeast Asia (Pakistan, Mekong, Pearl): about 5.
- Arctic: 1.

**Sharing:** 9 papers share model output with a DOI (Link 2020, Keys 2018, Posada 2023, Li 2024, Zhang 2025, Fohrmann 2026, AguaTrack, INSPIRE, plus the v3 paper's own data). Only De Hertog 2024 shares a modified model. No paper shares a full run config. v3 copies the config into the output folder, so future papers could share it easily.

## Best candidates for new example cases or reproduction

1. **INSPIRE Pakistan (Aug 2022), plus Australia (Feb 2022) and Scotland (Oct 2023)** (#92, #51). The protocol is fixed: ERA5 1 h, 0.25°, 22 levels, 30 days back. Sink masks and the outputs of all 14 methods are on 4TU, and a WAM2layers input set for Pakistan Aug 2022 is already on 4TU. This would be a test against a community spread rather than against ourselves.
2. **Fohrmann et al. (July 2021, ICON)** (#86). It is the same event as the Eiffel example, but forced by ICON model output regridded to 0.15°, and the output is public. It shows the non-ERA5 path and is a direct way to check our results after the fixes. At 0.15° the stability limiter will be active, so the new substepping should make a difference.
3. **Storm Daniel, Sep 2023** (#66). This is a v3.0.0 run on ERA5 with two short (about 1 week) sinks in Greece and Libya. It is a well-known event and cheap to run, and a good Mediterranean companion to Eiffel.
4. **Li et al. 2024, Tibetan Plateau, July 2022** (#56). It used v3.0.0-beta.5 and documents its settings and its sensitivity to resolution, and the output is on Zenodo. It is ideal for "what changed since beta.5": it predates the vertical flux fix and the cell-size and periodic boundary fixes, and it was compared with FLEXPART.
5. **Benedict et al. 2021, Rhine droughts 2003 and 2018** (#32). This is a drought case on a basin next to the Eiffel domain, and the authors are core developers, so the configs are probably recoverable.
6. **Climate-model templates for CMIP7:** Benedict 2020 (EC-Earth, #24), Guo 2020 (MetUM/HadGEM3, the same model family as UKESM, #30), De Hertog 2024 (3 ESMs on pressure levels, adapted code public, #61) and Findell 2019 (GFDL-ESM2G, #22). They show what ESM output was enough: 6-hourly pressure levels, or daily for EC-Earth.
7. **Global forward regression:** Link et al. 2020 (PANGAEA) or Posada-Marín 2023 (Zenodo). Either is a published v2 global output to compare a v3 global forward run against.

## Papers that may depend on behaviour changed by bugfixes (hypotheses, not tested)

- **Direction of the vertical flux** (#274, fixed in v3.0.0-beta.6, Dec 2023, described as "long-existing"). This possibly affects every v2 run and the two **v3.0.0-beta.5** papers, Li 2024 (#56) and Humphreys 2026 (#84). The effect is likely largest where the exchange between the layers matters: strong shear, monsoons, and the Tibetan Plateau, where the layer boundary drops to ~520 hPa. The same PR replaced the v2 "4× net / 3× opposite" gross flux with `kvf·|Fv|·dS/dz`. Li 2022 (#45) and Li 2024 state that they used the old form.
- **Meridional advection ignored the smaller cells towards the poles** (#320, fixed by v3.2.0). This matters for global and high-latitude runs with versions before 3.2.0: Liu 2024 Arctic (#64, which needed a 4-min step), Humphreys (0–80°N), Zhang 2025 (#73), and possibly the v2 global datasets (#29, #54, #70). Whether v2 had this bug was not checked.
- **Periodic boundary fixes** (v3.1.0, v3.2.0, v3.2.1, and in Unreleased the periodic vertical flux) affect global v3 runs before March 2025, possibly #73 and #84.
- **Unreleased: substepping instead of reducing the wind.** The largest changes are expected for fine grids: Fohrmann (0.15°), Wang 2026 (0.125° RCMs), AguaTrack, and the 0.25° Andes and TP runs (#60, #75, #85). Wei 2025 (#74) reports sensitivity to the timestep, which fits the limiter being active.
- **Unreleased: P and E left out of the vertical flux** (#539). This is a slight change, for all v3 runs.
- **Grid-cell area wrong when Δlat ≠ Δlon.** This applies to v3 runs on non-square grids, and to v2 only if v2 shared the error (not checked). It matters for future CMIP work (for example UKESM at 1.25°×1.875°) and possibly Keys 2014 MERRA 1.0°×1.25°.
- **CMIP preprocessing: north and south swapped, dew subtracted** (v3.2.0+). None of the papers found used `preprocess cmip`, so no published result is affected, but it is directly relevant to the CMIP7 study.
- **Tagging-region masks misplaced on regional grids** (regionmask/shapefile, v3.2.0+). This may affect basin-mask v3 users such as Wang 2025 (Selin Co).

## Coverage gaps

- Full texts behind AGU/Wiley, AMS, Elsevier and closed Springer could not be read: 403 errors, bot checks on PMC, or paywalls. That covers about 60 entries, and many settings are therefore n/c.
- Chinese-language papers (for example Zhang 2021 in the Journal of Natural Resources, and Qian 2026 in Adv. Water Sci.) were found but not assessed.
- About 1100 citers of van der Ent 2010 and 230 of the 2011 length-scales paper were only screened through OpenAlex full-text search, not one by one. Google Scholar was not used, so theses and conference abstracts are under-represented.
- The supplement of the v3 paper lists 62 primary studies. All of them are included here, but the forcing data for some of them comes from that list rather than from the paper itself.
