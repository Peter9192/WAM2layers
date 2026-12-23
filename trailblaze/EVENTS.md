# Events and regions that moisture tracking studies come back to

Compiled 2026-12-21, as input for the example walkthroughs in `docs/examples.md`. The aim is to find
cases that many methods have studied, so that a WAM2layers example can be compared with other
results, not only with itself.

How this was checked. Every DOI below was resolved on Crossref (title, authors, year and journal
match). The claim next to each reference comes from its abstract (Crossref or OpenAlex), unless it
says "full text" (read as PDF) or "title only" (no abstract was available, so only the topic is
certain). The method named is the one the abstract names; "not stated" means the abstract does not
say which model was used. Search: Crossref and OpenAlex keyword searches, the reference lists of
INSPIRE (Benedict et al. 2026) and Li et al. (2024), and `PAPERS.md`. This is a scan, not a
systematic review: Google Scholar was not used, and Chinese-language papers were not assessed.

Method names: FLEXPART (Lagrangian particle model, with the Stohl & James 2004 or WaterSip /
Sodemann et al. 2008 diagnostic), LAGRANTO (trajectories), UTrack (Lagrangian, ERA5), 2LDRM (two-layer
dynamic recycling model), WRF-WVT (online tracers in WRF), QIBT (quasi-isentropic back trajectories,
Dirmeyer & Brubaker), RCM/GCM tagging (online tracers in a regional or global model).

## Summary: which cases overlap most

| Case | Methods so far | WAM2layers | Good example? |
|---|---|---|---|
| Pakistan, Aug 2022 | 14 in INSPIRE; WAM2layers-type in Yuan 2023 | yes (INSPIRE, Yuan 2023) | **yes**: outputs of 14 methods are public |
| Eastern Australia, Feb 2022 | 14 in INSPIRE; Lagrangian climatology (Holgate 2020) | yes (INSPIRE) | **yes** |
| Scotland, Oct 2023 | 14 in INSPIRE | yes (INSPIRE) | **yes**; biggest spread between methods |
| Western Europe, Jul 2021 | WRF-WVT (Insua-Costa 2022), a reply with another method (Staal & Koren 2023), WAM2layers on ERA5 and ICON | yes (v3 paper, Fohrmann 2026) | **yes**: already our Eiffel example |
| Central Europe (Elbe), Aug 2002 | FLEXPART (Stohl & James 2004), tagging in a mesoscale model (Sodemann 2009), mesoscale model + trajectories (Gangoiti 2011) | no | **yes**: three different methods, a classic case |
| Pakistan, Jul 2010 | LAGRANTO-type trajectories (Martius 2013); WAM2layers-type (Yuan 2023) | yes (Yuan 2023) | yes, as a pair with 2022 |
| Eastern Europe, May 2010 | Eulerian tracers vs Lagrangian diagnostic (Winschall 2014) | no | yes: a published Eulerian–Lagrangian comparison |
| Storm Daniel, Sep 2023 | WAM2layers v3.0.0 (Argüeso 2024) | yes | yes, but only one tracking study found |
| Mississippi, 1988 drought and 1993 flood | QIBT (Dirmeyer & Brubaker 1999; Brubaker 2001) | no (Benedict 2020 did the basin with EC-Earth) | yes, but needs pre-ERA5 years: ERA5 starts in 1940, so it is possible |
| Amazon / South America climatology | WAM (van der Ent 2010; Zemp 2014; Bakels 2026; AguaTrack 2026), FLEXPART (Drumond 2014), WRF-WVT (Dominguez 2022), UTrack-type (Staal 2018, title only) | yes | **yes** |
| Tibetan Plateau | WAM variants (Zhang 2017, 2019), WAM2layers vs FLEXPART-WaterSip (Li 2024), atmospheric budget with HAR (Curio 2015) | yes | **yes** |
| Congo | CESM tagging (Dyer 2017), FLEXPART (Sorí 2017), WAM (van der Ent 2010; Bakels 2026) | yes | yes, as a partner of the Amazon case |
| Sahel / West Africa | FLEXPART (Nieto 2006), RCM tagging (Knoche & Kunstmann 2013), WAM vs RCM tagging (van der Ent 2013) | yes | yes: already our Volta example |
| North Atlantic atmospheric rivers (Norway, Iberia) | FLEXPART (Stohl 2008), mesoscale tracers (Sodemann & Stohl 2013), FLEXPART diagnostics vs WRF-WVT (Crespo-Otero 2025) | no (only Scotland in INSPIRE) | maybe: Scotland covers this type |

Events that are studied often but where this scan found only one tracking study, or only
conference abstracts: Henan July 2021 (Nie & Sun 2022, Lagrangian), Yangtze Meiyu 2020 (Li et al.
2024 AR with an isotope-enabled regional model; WAM2layers in Chen 2023 and Zhang 2024, see
`PAPERS.md`), Valencia October 2024 and Central Europe September 2024 (only EGU abstracts so far),
Storm Ianos 2020 (a preprint, Coll-Hidalgo et al., EGUsphere, doi:10.5194/egusphere-2025-1775, not
assessed).

## Extreme events

### Pakistan floods, August 2022
- Benedict et al. (2026) INSPIRE. BAMS 107, E1880–E1908. doi:10.1175/BAMS-D-25-0057.1. **Full text.**
  14 methods (Eulerian offline: WAM2layers; online: WRF-WVT; Lagrangian: 2LDRM, UTrack, BTrIMS,
  TRACMASS, FLEXPART with several diagnostics, LAGRANTO). Precipitation 10–24 Aug 2022 in a box over
  southern Pakistan. Recycling ratio spread 2–20% between methods (2–12% without TRACMASS).
  Data: doi:10.4121/0fb9c4e7-5596-4fec-9390-6da856bc3ba5; scripts: doi:10.5281/zenodo.17242977.
- Yuan et al. (2023) Why was Pakistan extreme precipitation stronger in 2022 than in 2010? Adv.
  Clim. Change Res. 14, 913–920. doi:10.1016/j.accre.2023.11.016. "A moisture track model" (WAM2layers
  according to `PAPERS.md`); more moisture from the southern Indian Ocean and the northern Indian
  continent in 2022 than in 2010.
- Context without tracking: Nanditha et al. (2023) Earth's Future, doi:10.1029/2022EF003230 (two
  atmospheric rivers over southern Pakistan, ~15 days of extreme rain); Otto et al. (2023) Environ.
  Res. Climate, doi:10.1088/2752-5295/acbfd5 (attribution); Hong et al. (2023) npj Clim. Atmos. Sci.,
  doi:10.1038/s41612-023-00492-2 (causes).

### Pakistan floods, July 2010
- Martius et al. (2013) The role of upper-level dynamics and surface processes for the Pakistan
  flood of July 2010. QJRMS 139, 1780–1797. doi:10.1002/qj.2082. Trajectories: along the monsoon
  pathway 60–90% of the precipitated moisture was taken up from evapotranspiration over land.
- Yuan et al. (2023), above.

### Eastern Australia, February 2022
- INSPIRE, above: precipitation 22–28 Feb 2022, box 149–158°E, 32–22°S. Best agreement between
  methods of the three cases; main sources Coral Sea and Pacific.
- Context without tracking: Reid et al. (2025) A multiscale evaluation of the wet 2022 in eastern
  Australia. J. Climate 38, 909–929. doi:10.1175/JCLI-D-24-0224.1. De Vries et al. (2026) Extreme
  weather in the Southern Hemisphere in early 2022. BAMS 107, E1613–E1642. doi:10.1175/BAMS-D-23-0141.1
  (Rossby wave breaking steered moisture transport from nearby oceans).
- Climatology to compare with: Holgate et al. (2020) Australian precipitation recycling and
  evaporative source regions. J. Climate 33, 8721–8735. doi:10.1175/JCLI-D-19-0926.1. Lagrangian
  back trajectories, 1979–2013; recycling for Australia ~11% (winter) to ~21% (summer).

### Scotland, 6–8 October 2023 (atmospheric river)
- INSPIRE, above: box 8–1°W, 52–60°N. Least agreement in source patterns of the three cases; main
  sources between the Canary Islands and the Azores.
- Synoptic context: Graham et al. (2023) Weather 78, 340–343. doi:10.1002/wea.4501.

### Western Europe, July 2021
- Insua-Costa et al. (2022) The central role of forests in the 2021 European floods. ERL 17,
  064053. doi:10.1088/1748-9326/ac6f6b. WRF-WVT; more than half of the water from vegetation (41%
  transpiration, 11% interception); North American forests a larger source than nearby seas.
- Staal & Koren (2023) Comment on 'The central role of forests…'. ERL 18, 048002.
  doi:10.1088/1748-9326/acc260. The North American land contribution was below average; the
  anomalous moisture came mainly from European land. (Method not named in the abstract.)
- Kalverla et al. (2025) WAM2layers v3. GMD 18, 4335–4352. doi:10.5194/gmd-18-4335-2025. **Full
  text.** The Eiffel example: 13–14 Jul 2021, back to 1 Jul; sources mostly over Germany and France,
  plus the Atlantic; matches the two studies above.
- Fohrmann et al. (2026, preprint) The influence of soil moisture on the heavy precipitation event
  in July 2021 in Western Europe. EGUsphere. doi:10.5194/egusphere-2026-2424. **Full text.**
  WAM2layers v3 on ICON runs regridded to 0.15°, 13–15 Jul 2021, back to 1 Jul, domain 80°W–60°E,
  25–65°N. North Atlantic and Mid-Europe are the largest sources. Output: doi:10.5281/zenodo.19818501.
- Not peer reviewed: Benedict et al. EGU 2022 and 2023 abstracts (doi:10.5194/egusphere-egu22-11221,
  doi:10.5194/egusphere-egu23-9026); Weijenborg et al. EMS 2022 (doi:10.5194/ems2022-407).

### Central Europe (Elbe), August 2002
- Stohl & James (2004) A Lagrangian analysis of the atmospheric branch of the global water cycle.
  Part I. J. Hydrometeor. 5, 656–678. doi:10.1175/1525-7541(2004)005<0656:ALAOTA>2.0.CO;2. FLEXPART;
  a strong Mediterranean source and much water from land, after a wet spell that saturated soils.
- Sodemann et al. (2009) Sources of water vapour contributing to the Elbe flood in August 2002 — a
  tagging study in a mesoscale model. QJRMS 135, 205–223. doi:10.1002/qj.374. Widely separated
  sources (Atlantic, Mediterranean, land, subtropics outside the domain) at different times.
- Gangoiti et al. (2011) Origin of the water vapor responsible for the European extreme rainfalls of
  August 2002: 2. JGR 116, D21103. doi:10.1029/2010JD015538. Mesoscale model + back trajectories,
  11–13 Aug; sources shift from south to north and east, and from sea to land during the event.

### Eastern Europe, May 2010
- Winschall et al. (2014) Comparison of Eulerian and Lagrangian moisture source diagnostics — the
  flood event in eastern Europe in May 2010. ACP 14, 6605–6619. doi:10.5194/acp-14-6605-2014. Both
  methods: largest share from European land evapotranspiration, then the North Atlantic; the
  Mediterranean only ~10%.

### Central Europe, Vb cyclones
- Krug et al. (2022) Moisture sources of heavy precipitation in Central Europe in synoptic
  situations with Vb-cyclones. Clim. Dyn. 59, 3227–3245. doi:10.1007/s00382-022-06256-7. Lagrangian
  diagnostics for 16 events; up to 80% of the precipitation from the European continent.

### Storm Daniel, September 2023
- Argüeso et al. (2024) Storm Daniel fueled by anomalously high sea surface temperatures in the
  Mediterranean. npj Clim. Atmos. Sci. 7, 307. doi:10.1038/s41612-024-00872-2. **Full text.**
  WRF experiments, plus WAM2layers v3.0.0 on ERA5: Greece 3–9 Sep (84% tracked, 36% from the local
  sea), Libya 7–12 Sep (91% tracked, 59% from the local sea), both back to 22 Aug. (The paper calls
  WAM2layers Lagrangian; it is Eulerian.)
- Flaounas et al. (2025) Dynamics, predictability, impacts and climate change considerations of the
  catastrophic Mediterranean Storm Daniel (2023). WCD 6, 1515–1538. doi:10.5194/wcd-6-1515-2025. No
  moisture tracking in the abstract; useful for context.

### Mississippi, 1988 drought and 1993 flood
- Dirmeyer & Brubaker (1999) Contrasting evaporative moisture sources during the drought of 1988 and
  the flood of 1993. JGR 104, 19383–19397. doi:10.1029/1999JD900222. QIBT; recycling in the basin 41%
  (Apr–Jul 1988) and 33% (1993).
- Brubaker et al. (2001) A 36-yr climatological description of the evaporative sources of
  warm-season precipitation in the Mississippi River basin. J. Hydrometeor. 2, 537–557.
  doi:10.1175/1525-7541(2001)002<0537:AYCDOT>2.0.CO;2. 32% recycled in the basin, ~20% from the Gulf of
  Mexico and Caribbean, 1963–98.

### North Atlantic atmospheric rivers
- Stohl et al. (2008) Remote sources of water vapor forming precipitation on the Norwegian west coast
  at 60°N — a tale of hurricanes and an atmospheric river. JGR 113. doi:10.1029/2007JD009006.
  Lagrangian; September 2005, (sub)tropical sources from two former hurricanes.
- Sodemann & Stohl (2013) Moisture origin and meridional transport in atmospheric rivers and their
  association with multiple cyclones. MWR 141, 2850–2868. doi:10.1175/MWR-D-12-00256.1. Mesoscale
  model with tracers, December 2006.
- Crespo-Otero et al. (2025) Simple physics-based adjustments reconcile the results of Eulerian and
  Lagrangian techniques for moisture tracking in atmospheric rivers. ESD 16, 1483–1501.
  doi:10.5194/esd-16-1483-2025. Five AR events; FLEXPART diagnostics against WRF-WVT.

### Other single events (one tracking study found)
- Henan, July 2021: Nie & Sun (2022) GRL 49, e2021GL097446. doi:10.1029/2021GL097446. Lagrangian;
  southern China 38.1%, western North Pacific 30.0%.
- Yangtze Meiyu, 19 Jun–10 Jul 2020: Li et al. (2024) Atmos. Res. 297, 107114.
  doi:10.1016/j.atmosres.2023.107114. Isotopic regional spectral model; Indian Ocean moisture
  dominant in the mid levels.
- Western Mediterranean floods, October and November 1982: Cloux et al. (2021) HESS 25, 6465–6477.
  doi:10.5194/hess-25-6465-2021. FLEXPART-WRF against WRF-WVT; remote tropical sources underestimated
  by the Lagrangian method (6 times lower for the October event).
- Great Lakes snowstorm, November 2014: Insua-Costa & Miguez-Macho (2018) ESD 9, 167–185.
  doi:10.5194/esd-9-167-2018. Formulation of WRF-WVT.
- Southern Sweden summer extremes: Gustafsson et al. (2010) Tellus A 62, 605.
  doi:10.1111/j.1600-0870.2010.00456.x. Trajectories; Europe and the Baltic as sources.

## Regions (climatologies and recycling)

### Amazon and South America
- van der Ent et al. (2010) Origin and fate of atmospheric moisture over continents. WRR 46,
  W09525. doi:10.1029/2010WR009127. WAM (1 layer); Río de la Plata gets 70% of its water from Amazon
  evaporation; local recycling important near the Andes.
- Zemp et al. (2014) On the importance of cascading moisture recycling in South America. ACP 14,
  13337–13359. doi:10.5194/acp-14-13337-2014. **Full text.** WAM-2layers v2.3.01; cascading
  recycling 9–10% of South American precipitation, 17–18% for La Plata; Amazon share of La Plata
  wet-season rain 18–23% direct, 24–29% with cascades.
- Drumond et al. (2014) The role of the Amazon Basin moisture in the atmospheric branch of the
  hydrological cycle: a Lagrangian analysis. HESS 18, 2577–2598. doi:10.5194/hess-18-2577-2014.
  FLEXPART, 1979–2012; tropical Atlantic the main remote source; Amazon moisture feeds southeastern
  South America.
- Staal et al. (2018) Forest-rainfall cascades buffer against drought across the Amazon. Nat. Clim.
  Change 8, 539–543. doi:10.1038/s41558-018-0177-y. **Title only** (publisher hides the abstract).
- Dominguez et al. (2022) Amazonian moisture recycling revisited using WRF with water vapor tracers.
  JGR 127, e2021JD035259. doi:10.1029/2021JD035259. WRF-WVT; earlier estimates 25–35% of Amazon
  precipitation from basin evapotranspiration; strong diurnal cycle.
- Bakels et al. (2026) Enhanced dry season moisture recycling in the Congo and Amazon rainforests.
  WRR 62, e2025WR043039. doi:10.1029/2025WR043039. Model not named in the abstract (WAM2layers
  according to `PAPERS.md`). 1980–2023; rainfall reliance on rainforest moisture 21% → 22% (Amazon)
  and 24% → 27% (Congo) in the dry season; the fraction of rainforest evaporation that stays in the
  rainforest drops from 41% to 32% (Amazon) and 32% to 25% (Congo).
- Hung et al. (2026, preprint) AguaTrack-ARCO-SA. ESSD Discuss. doi:10.5194/essd-2026-547. **Full
  text.** WAM2layers v3, ERA5 0.25°, 1 h, 22 model levels, domain 90–25°W, 60°S–15°N, 10 min
  timestep, 30 days spin-up, ~25,000 land cells tracked backward, 1990–2019. Data
  doi:10.57967/hf/8650.

### Congo
- Dyer et al. (2017) Congo Basin precipitation: assessing seasonality, regional interactions, and
  sources of moisture. JGR 122, 6882–6898. doi:10.1002/2016JD026240. CESM water tagging; recycling
  ~25%; southwestern Indian Ocean ~21%.
- Sorí et al. (2017) A Lagrangian perspective of the hydrological cycle in the Congo River basin. ESD
  8, 653–675. doi:10.5194/esd-8-653-2017. FLEXPART; the basin itself gives more than 50% of the
  moisture contribution to its precipitation (E–P diagnostic, not the same as a recycling ratio).
- van der Ent et al. (2010) and Bakels et al. (2026), above.

### Tibetan Plateau
- Curio et al. (2015) A 12-year high-resolution climatology of atmospheric water transport over the
  Tibetan Plateau. ESD 6, 109–124. doi:10.5194/esd-6-109-2015. Atmospheric budget with the High Asia
  Refined analysis (not a tracking model); 36.8 ± 6.3% of the moisture for precipitation comes from
  outside the plateau, 63.2% from local recycling.
- Zhang et al. (2017) Recent changes in the moisture source of precipitation over the Tibetan
  Plateau. J. Climate 30, 1807–1819. doi:10.1175/JCLI-D-15-0842.1. Modified WAM; recycling in the
  target region about 18%; land >69%, ocean >21%.
- Zhang et al. (2019) Moisture source changes contributed to different precipitation changes over the
  northern and southern Tibetan Plateau. JHM 20, 217–229. doi:10.1175/JHM-D-18-0094.1. Improved WAM;
  the northwest (westerlies) gives 38.9% for the northern plateau, the southeast (monsoons) 51.4% for
  the southern plateau.
- Li et al. (2024) Unraveling the discrepancies between Eulerian and Lagrangian moisture tracking
  models in monsoon- and westerly-dominated basins of the Tibetan Plateau. ACP 24, 10741–10758.
  doi:10.5194/acp-24-10741-2024. **Full text.** WAM2layers v3.0.0-beta.5 against FLEXPART-WaterSip,
  July 2022. Output: doi:10.5281/zenodo.12780143.
- Chen et al. (2012) On the origin and destination of atmospheric moisture and air mass over the
  Tibetan Plateau. Theor. Appl. Climatol. 110, 423–435. doi:10.1007/s00704-012-0641-y. **Title only.**

### Sahel and West Africa
- Nieto et al. (2006) A Lagrangian identification of major sources of Sahel moisture. GRL 33.
  doi:10.1029/2006GL027232. FLEXPART, 2000–2004; recycling the main source, plus the North Atlantic
  and the Mediterranean.
- Knoche & Kunstmann (2013) Tracking atmospheric water pathways by direct evaporation tagging: a
  case study for West Africa. JGR 118. doi:10.1002/2013JD019976. RCM tagging of Lake Volta
  evaporation.
- van der Ent et al. (2013) Should we use a simple or complex model for moisture recycling and
  atmospheric moisture tracking? HESS 17, 4869–4884. doi:10.5194/hess-17-4869-2013. WAM against
  RCM tagging over West Africa; origin of the two-layer version.

### Global
- van der Ent et al. (2010), above: 40% of land precipitation from land evaporation, 57% of land
  evaporation returns to land.
- Gimeno et al. (2010) On the origin of continental precipitation. GRL 37.
  doi:10.1029/2010GL043712. FLEXPART; the North Atlantic subtropics feed the largest land area.
- Dirmeyer & Brubaker (2007) Characterization of the global hydrologic cycle from a back-trajectory
  analysis of atmospheric water vapor. JHM 8, 20–37. doi:10.1175/JHM557.1. QIBT, all land, 1979–2003.
- Tuinenburg et al. (2020) High-resolution global atmospheric moisture connections from evaporation
  to precipitation. ESSD 12, 3177–3188. doi:10.5194/essd-12-3177-2020. UTrack on ERA5, 2008–2017,
  monthly climatology at 0.5° and 1°.
- Cheng & Lu (2023) Global Lagrangian tracking of continental precipitation recycling, footprints,
  and cascades. J. Climate 36, 1923–1941. doi:10.1175/JCLI-D-22-0185.1. 62% of continental
  precipitation from evapotranspiration, 1971–2010.
- Theeuwen et al. (2023) Local moisture recycling across the globe. HESS 27, 1457–1476.
  doi:10.5194/hess-27-1457-2023. UTrack-based; on average 1.7% of evaporation returns within 0.5°.
- WAM2layers global datasets: Link et al. (2020, PANGAEA doi:10.1594/PANGAEA.908705), Posada-Marín et
  al. (2023, doi:10.5281/zenodo.7567899), see `PAPERS.md`.

### Polar regions
- Sodemann et al. (2008) Interannual variability of Greenland winter precipitation sources. JGR 113.
  doi:10.1029/2007JD008503. Introduces the WaterSip diagnostic; North Atlantic and Nordic seas.
- Sodemann & Stohl (2009) Asymmetries in the moisture origin of Antarctic precipitation. GRL 36.
  doi:10.1029/2009GL040242. Lagrangian; mean source latitudes 45–40°S for the high East Antarctic
  plateau.

## Reviews and method comparisons (for the background of all examples)
- Gimeno et al. (2012) Oceanic and terrestrial sources of continental precipitation. Rev. Geophys.
  50. doi:10.1029/2012RG000389. Review of methods and global sources.
- Gimeno et al. (2016) Major mechanisms of atmospheric moisture transport and their role in extreme
  precipitation events. Annu. Rev. Environ. Resour. 41, 117–141.
  doi:10.1146/annurev-environ-110615-085558. Low-level jets and atmospheric rivers in extremes.
- Tuinenburg & Staal (2020) Tracking the global flows of atmospheric moisture and associated
  uncertainties. HESS 24, 2419–2435. doi:10.5194/hess-24-2419-2020. Several ERA5-forced tracking
  setups compared.
- Dominguez et al. (2020) Two-layer dynamic recycling model (2L-DRM). JHM 21, 3–16.
  doi:10.1175/JHM-D-19-0101.1. Compared with WRF-WVT for the North American monsoon.
- Keune et al. (2022) A unified framework to estimate the origins of atmospheric moisture and heat
  using Lagrangian models. GMD 15, 1875–1898. doi:10.5194/gmd-15-1875-2022. HAMSTER; bias correction
  of FLEXPART source–receptor relations.
- Comparisons already listed above: van der Ent 2013, Winschall 2014, Cloux 2021, Li 2024,
  Crespo-Otero 2025, INSPIRE 2026.

## Ideas for the next examples (not in the docs yet)
1. **Elbe, August 2002**: three published methods with different designs, and ERA5 covers it. A
   backward run from a box over the Elbe and Vltava catchments for 11–13 Aug 2002.
2. **Mississippi 1988 vs 1993**: a drought–flood pair with published QIBT recycling ratios (41% and
   33% for April–July). A good test of recycling over a large basin, with the 0.5° 4TU data.
3. **Congo next to the Amazon**: same setup, published numbers from three methods (CESM tagging,
   FLEXPART, Bakels 2026).
4. **Eastern Europe, May 2010**: a published Eulerian–Lagrangian comparison of one event.
