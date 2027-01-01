# West Africa, July 1998

**Where does the water rain out that evaporates around Lake Volta in Ghana?**

This is the forward example of the paper about version 3
([Kalverla et al., 2025](https://doi.org/10.5194/gmd-18-4335-2025)). The paper used ERA5
at 0.25°, and here it is 0.5°. We tag all evaporation of July 1998 in the region, and
follow it until the end of August.

![Map of where the evaporation around Lake Volta rained out](volta.png)

*Where the water rained out that evaporated in the box in July 1998.*

| % of the evaporation | This example | Published |
|---|---|---|
| Rained out | 91 | 86 |
| of which in the region itself | 7.5 | 7.8 |
| Left the map | 9 | 14 |

We don't know yet why less water leaves our map. The cells are twice as large here, and our map may also be larger
than the one in the paper.

**Script:** [volta.py](volta.py)

**It takes** half an hour, mostly for the download of 62 days. It needs 0.7 GB of memory, 1.4 GB of disk space and no
account.

**Good to know:** north of 25°N and south of 5°S, the wind is at times too strong for steps of 600 seconds. There we
limit the moisture flux, to 27% at the lowest. Hardly any of the tagged water gets there.

The original files of this example (ERA5 on model levels at 0.25°,
[10.4121/bbe10a2a-39dc-4098-a69f-0f677d06ecdd](https://doi.org/10.4121/bbe10a2a-39dc-4098-a69f-0f677d06ecdd)) couldn't be
downloaded on 1 January 2027. So we use preprocessed data.

**Credit:** preprocessed ERA5 from Bakels et al. ([2025](https://doi.org/10.4121/00f7fa45-899e-4573-ae23-234f6c5193d0)). Contains
modified Copernicus Climate Change Service information 2027.

**Version:** the figures and numbers were made on 1 January 2027, with WAM2layers 3.3.1 and the changes in this
branch.
