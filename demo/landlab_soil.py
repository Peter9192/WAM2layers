"""The soil moisture model of landlab, with the BMI that landlab makes itself."""

from landlab.bmi import wrap_as_bmi
from landlab.components import SoilMoisture

SoilMoistureBMI = wrap_as_bmi(SoilMoisture)
