
(analysis)=
# Analysis and visualization

It can be useful to quickly make some standard plots of the input and output.
To this end, WAM2layers includes a few visualization scripts.

```
# See what's available
wam2layers visualize --help

# Visualize the pre-processed data
wam2layers visualize input config-file.yaml

# Visualize the output data after tracking
wam2layers visualize output output_folder

# Make a web page with an animation, to share your results
wam2layers generate report output_folder
```

The figures are written to the folder `figures` in your output folder. For the output, WAM2layers
finds the settings in the output files. You can also give your config file instead of the folder.
If there is more than one run in the folder, choose the files, for example with
`--files "backtrack_2021-07-*.nc"`.

The figure of the input shows the rain, evaporation, water and transport during the tagging
period. The figure of the output shows where the tagged rain evaporated, or where the tagged
evaporation rained out. Both have the outline of the tagging region.

You can also make them in Python, for example to look at new input before you start tracking:

```python
import wam2layers as wam

start, end = "2021-07-13", "2021-07-14"
wam_input = wam.read_input("preprocessed_data/{date}_fluxes_storages.nc", start, end)
region = wam.load_region("region.nc", wam_input)
figure, axes = wam.plot_input(wam_input, start, end, region)
figure.savefig("input.png")

# After tracking, with all output files that you want to add up
files = ["output/backtrack_2021-07-14T00-00.nc", "output/backtrack_2021-07-13T00-00.nc"]
output = wam.combine([wam.read_output(file) for file in files])
figure, ax = wam.plot_output(output, region)
figure.savefig("output.png")
```

You get the figure and its maps from matplotlib, so you can change them before you save:

```python
ax.set_title("Eifel, July 2021", loc="left")
ax.set_xlim(-10, 20)
ax.plot(6.8, 50.5, "r*")  # mark a place
figure.savefig("output.png", dpi=200, bbox_inches="tight")  # without white edges
```

To see later how a figure was made, save the history of the output in it. This also works for figures
that you make yourself:

```python
figure.savefig("output.png", metadata={"Description": output.attrs["history"]})
```

To read it again, use `PIL.Image.open("output.png").text["Description"]`.

`read_input` keeps the whole period in memory. For a long period, call `average_input` for each
day, and give the result of `combine_averages` to
`plot_average_input`.

Of course, you are free to analyse and plot the data completely to your own
liking. These utilities are just meant to quickly inspect the data!

## A report to share

`wam2layers generate report` writes `report.html` in your output folder. Open it in a browser,
or send it to somebody: it is one file that works without internet. It has:

- an animation of the tagged water in the air, and of where we find it
- maps of what we tagged and where we found it. You can download them as an image, with the
  title, the scale and the source
- how much water evaporated or rained out on the map, and how much crossed the edge
- where the results come from: the input and its licence, what to cite, the version of WAM2layers,
  and all settings, also of the preprocessing

Each output file is one frame of the animation, so `output_frequency` decides how smooth it is.
We recommend 3 hours. This has no effect on the results.

The settings include the names of your folders. Keep that in mind if you publish the page.

In Python, you can also choose the title:

```python
# In the order of the tracking: backward, the last period comes first
outputs = [wam.read_output(file) for file in files]
wam.create_report(
    outputs, "report.html", region, title="Where did the Eifel flood come from?"
)
```

## More examples

More visualizations of users can be found on [User
Examples](https://github.com/WAM2layers/user-examples)
and we welcome your contribution as well!

If you find yourself constantly making another type of plot, and you think it
might be useful to have this as a standard plot in WAM2layers,
please [reach out to us
through GitHub](https://github.com/waM2layers/waM2layers/issues/new).
