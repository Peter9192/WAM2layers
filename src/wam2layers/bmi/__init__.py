"""WAM2layers as a set of components that only talk through the Basic Model Interface.

- `component.py`: what all our components share: the 41 functions of BMI
- `variables.py`: the names and units of everything that is exchanged
- `forcing.py`, `tagging.py`, `tracker.py`, `output.py`: together a tracking experiment
- `raw.py`: preprocessing, as a component that reads raw data and one that writes files
- `land.py`: a simple land surface, to follow moisture over several precipitation cycles
- `coupler.py`: runs any set of BMI components and knows nothing about moisture
- `compose.py`: translates a WAM2layers configuration file to a set of components
"""
