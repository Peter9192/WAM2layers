# Worked examples

Each example is a case that others also studied. A short script downloads the data, does the tracking
and makes the figure, and a page compares our numbers with what is published. They show what you can do with
WAM2layers, and they are a start for your own study. They are not new science.

| Example | Direction | Input | Time | Disk | Account |
|---|---|---|---|---|---|
| [Flood in western Europe, July 2021](july-2021/README.md), in five reanalyses | backward | ERA5, MERRA-2, JRA-3Q and CERRA | 12 minutes, after the downloads | 2.5 GB | yes, two |
| [Three extreme events of INSPIRE](inspire/README.md) | backward | ERA5 at 0.25°, nearly global | a few hours | 25 GB | no |
| [Storm Daniel, September 2023](storm-daniel/README.md), with a region that moves | backward | ERA5 at 0.5° | 15 minutes | 1 GB | no |
| [The Amazon](amazon/README.md): how much rain is recycled? | both | ERA5 at 0.5° | 1 hour | 2.5 GB | no |
| [The Tibetan Plateau, July 2022](tibetan-plateau/README.md) | backward | ERA5 at 0.5° | 1 hour | 2.5 GB | no |
| [West Africa, July 1998](west-africa/README.md) | forward | ERA5 at 0.5° | half an hour | 1.4 GB | no |
| [Climate models](climate-models/README.md), now and in the future | forward | 20 models of CMIP6 | 1 to 2 hours | 1 GB | no |

Do you want something else than the standard workflow? See [Make your own workflow](own-workflow/README.md).

There is also a list of about 100 [studies that used WAM2layers](studies.md).

## Run an example

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a copy of this repository.
Make a folder for the data, and start the script from there:

```sh
git clone https://github.com/WAM2layers/WAM2layers
mkdir storm-daniel
cd storm-daniel
uv run ../WAM2layers/examples/storm-daniel/storm_daniel.py
```

The first lines of a script tell `uv` which packages to install. The settings are at the top. If a
script stops, for example because a server doesn't answer, start it again: it skips what is ready.

## Ideas for more

- The flood of the Elbe in 2002
- The heat wave in eastern Europe and Russia in 2010
- The Mississippi: the drought of 1988 and the flood of 1993
- The rainforest of the Congo, next to the Amazon
