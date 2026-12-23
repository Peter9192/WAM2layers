"""The types that the settings use, and the base class of each section."""

import logging
from pathlib import Path
from typing import Annotated, Literal, NamedTuple

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    ValidationInfo,
    WithJsonSchema,
    model_validator,
)

from wam2layers.utils.calendar import (
    CfDateTime,
    cftime_from_iso,
)

logger = logging.getLogger(__name__)


CALENDAR_TYPES = Literal[
    "standard",
    "gregorian",
    "proleptic_gregorian",
    "noleap",
    "365_day",
    "360_day",
    "julian",
    "all_leap",
    "366_day",
]


def read_date(value, info: ValidationInfo):
    """Read a date like "2021-07-15T23:00", in the calendar of the raw data."""
    if isinstance(value, str):
        raw_data = info.data.get("raw_data")
        return cftime_from_iso(value, raw_data.calendar if raw_data else "standard")
    return value


Date = Annotated[
    CfDateTime,
    BeforeValidator(read_date),
    PlainSerializer(lambda date: date.strftime("%Y-%m-%dT%H:%M"), return_type=str),
    WithJsonSchema({"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$"}),
]


class BoundingBox(NamedTuple):
    west: Annotated[float, Field(ge=-180, le=180)]
    south: Annotated[float, Field(ge=-80, le=80)]
    east: Annotated[float, Field(ge=-180, le=180)]
    north: Annotated[float, Field(ge=-80, le=80)]

    def __str__(self):
        return f"{self.west}, {self.south}, {self.east}, {self.north}"


def validate_region(region):
    """Check if region is existing path or valid bbox."""
    if isinstance(region, Path):
        return region.absolute()

    assert -180 <= region.west <= 180, "longitude should be between -180 and 180"
    assert -180 <= region.east <= 180, "longitude should be between -180 and 180"
    assert -80 <= region.north <= 80, "latitude should be between -80 and 80"
    assert -80 <= region.south <= 80, "latitude should be between -80 and 80"
    assert region.south < region.north, "south should be smaller than north"
    if region.west > region.east:
        logger.info("west > east, coordinates will be rolled around meridian")
    return region


class Settings(BaseModel):
    """A section of the config; unknown settings give a warning."""

    # The docstring below each field is its description in the JSON schema, so that
    # the config form in the documentation shows the same help as the reference.
    model_config = ConfigDict(validate_assignment=True, use_attribute_docstrings=True)

    @model_validator(mode="before")
    @classmethod
    def warn_about_unknown_settings(cls, settings):
        """A typo in an optional setting would otherwise go unnoticed."""
        if isinstance(settings, dict):
            for name in settings.keys() - cls.model_fields.keys():
                logger.warning(
                    f"Ignoring unknown setting '{name}' in the configuration."
                )
        return settings
