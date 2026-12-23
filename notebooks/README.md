# Three people and their papers

Written before any code. What each of them wants to have at the end decides what the package
must do; everything else can wait.

## Sanne, master's student, one flood

She has six months for a thesis about the flood of July 2021 in the Eifel. She knows some
Python from a course, works on a laptop, and has never used a command line for longer than a
minute. Her supervisor wants to see a first map on Friday.

- **Figure 1**: a map of where the rain of 13 and 14 July evaporated, in mm, with the coastline and
  the outline of the region.
- **Sentence**: "Of the *R* mm of rain that fell on the region on 13 and 14 July 2021, *x*%
  evaporated from sea and *y*% from land in the two weeks before; *z*% came from outside
  our domain."
- **What stops her**: an account that takes a day, gigabytes of downloads, a settings file with
  twenty entries that she doesn't understand, an error message about array shapes.

## Amina, PhD student, a climatology

She needs moisture recycling for one region, for forty years, by month. She runs things at night on
a cluster, things crash, and reviewer 2 will ask her to do everything again with other settings.

- **Figure 3**: the recycling ratio through the year with the spread between years, next to a map
  of the average source area.
- **Sentence**: "On average, *x*% of the precipitation in the region evaporated in the region
  itself, from *y*% in winter to *z*% in summer; *u*% can't be attributed."
- **What stops her**: writing loops around settings files, finding out after a week that three of
  the 480 runs are missing, summing fields without weighting by area, disks full of output.

## Ines, experienced modeller, comparisons

She has used three tracking models and trusts none of them. She wants to know which choice matters.

- **Figure 5**: the difference in sources between settings, all with one colour scale, next to a
  table with every term of the moisture budget.
- **Sentence**: "The fraction of rain that comes from sea changes by *x* percentage points if we
  switch off the extra vertical mixing, and by *y* if we use coarser input, while the unexplained
  residual stays below *z*%."
- **What stops her**: hidden corrections, a budget that doesn't mention what was lost, defaults that
  change without notice, a package that only reads ERA5 files with one kind of name.

## The notebooks

| notebook | for | data |
| --- | --- | --- |
| `1_flood_event.ipynb` | Sanne | comes with the package, then downloads without an account |
| `2_recycling_climatology.ipynb` | Amina | comes with the package: two weeks, so **not** a climatology |
| `3_compare_settings.ipynb` | Ines | comes with the package; the last part takes a path to the Eiffel data |
