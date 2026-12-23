import logging
from pathlib import Path

import cftime
import pytest
import yaml

from wam2layers.config import BoundingBox, Config, RawDataSettings

EXAMPLE_CONFIG = "example_config.yaml"
TEST_CONFIG = "tests/test_data/config_rhine.yaml"


def test_load_example_config():
    """Verify that the example config file can be loaded"""
    Config.from_yaml(EXAMPLE_CONFIG)


def test_load_test_config():
    """Verify that the test config file can be loaded"""
    Config.from_yaml(TEST_CONFIG)


@pytest.mark.parametrize("config_file", [EXAMPLE_CONFIG, TEST_CONFIG])
def test_config_export(tmp_path, config_file):
    """Verify that a config written to a file is identical to the original one."""
    cfg = Config.from_yaml(config_file)
    export_path = tmp_path / "config.yaml"
    cfg.to_file(export_path)
    cfg_exported = Config.from_yaml(export_path)
    assert cfg_exported == cfg


def test_check_date_order_invalid_tracking():
    """Raise error when tracking_end_date is earlier than tracking_start_date."""
    config = Config.from_yaml(TEST_CONFIG)
    with pytest.raises(
        ValueError, match="tracking_end_date should be later than tracking_start_date"
    ):
        config.tracking_end_date = cftime.DatetimeGregorian(2022, 7, 30)


def test_check_date_order_invalid_tagging():
    """Raise error when tagging_end_date is earlier than tagging_start_date."""
    config = Config.from_yaml(TEST_CONFIG)
    with pytest.raises(
        ValueError, match="tagging_end_date should be later than tagging_start_date"
    ):
        config.tagging_end_date = cftime.DatetimeGregorian(2022, 7, 30)


def test_check_date_order_invalid_preprocess():
    """Raise error when the forcing period ends before it starts."""
    settings = yaml.safe_load(Path(TEST_CONFIG).read_text())
    settings["forcing_data"] |= {"start_date": "2022-08-31T00:00"}
    settings["forcing_data"] |= {"end_date": "2022-07-30T00:00"}
    with pytest.raises(ValueError, match="end_date should be later than start_date"):
        Config(**settings)


@pytest.mark.parametrize("config_file", [EXAMPLE_CONFIG, TEST_CONFIG])
def test_warn_about_typo(config_file, tmp_path, caplog):
    """A typo in an optional setting should not go unnoticed."""
    Config.from_yaml(config_file)
    assert "unknown setting" not in caplog.text

    config_with_typo = tmp_path / "config.yaml"
    original = Path(config_file).read_text()
    config_with_typo.write_text(original + "\ntracking_domian: [0, 50, 10, 55]")
    Config.from_yaml(config_with_typo)
    assert "unknown setting 'tracking_domian'" in caplog.text


@pytest.mark.parametrize("value", ["all", "All"])
def test_all_levels(value):
    config = Config.from_yaml(TEST_CONFIG)
    settings = config.raw_data.model_dump() | {"levels": value}
    assert RawDataSettings(**settings).levels == "all"


def test_home_directory(tmp_path, monkeypatch):
    """The documentation uses paths that start with ~, so these should work."""
    monkeypatch.setenv("HOME", str(tmp_path))
    config = Config.from_yaml(TEST_CONFIG)
    config.output_data = "~/output"
    assert config.output_data == tmp_path / "output"


class TestValidateRegion:
    def test_path_expanded(self):
        """Check path is expanded."""
        config = Config.from_yaml(TEST_CONFIG)
        assert config.tagging_region.is_absolute()
        config.tagging_region = "tests/test_data/region_rhine.nc"
        assert config.tagging_region.is_absolute()

    def test_invalid_path(self):
        """Raise error for invalid path."""
        config = Config.from_yaml(TEST_CONFIG)
        with pytest.raises(Exception, match="does not point to a file"):
            config.tagging_region = "weird/path.exe"

    def test_valid_bbox_ok(self):
        """Check that we can set region to a bbox"""
        config = Config.from_yaml(TEST_CONFIG)
        config.tagging_region = BoundingBox(0, 50, 10, 55)
        assert config.tagging_region == BoundingBox(0, 50, 10, 55)

    def test_invalid_south(self):
        """Raise error for invalid bbox."""
        config = Config.from_yaml(TEST_CONFIG)
        with pytest.raises(Exception, match="south should be smaller than north"):
            config.tagging_region = BoundingBox(0, 60, -10, 55)

    def test_wrap_meridian(self, caplog):
        """Warn for bbox crossing the antimeridian"""
        config = Config.from_yaml(TEST_CONFIG)
        with caplog.at_level(logging.INFO):
            config.tagging_region = BoundingBox(10, 50, -10, 55)
        assert "coordinates will be rolled" in caplog.text
        assert config.tagging_region.west == 10


@pytest.mark.parametrize(
    "field,value,expected",
    [
        ("input_frequency", "H", "h"),
        ("input_frequency", "5H", "5h"),
        ("input_frequency", "MS", "MS"),  # should not be changed
        ("output_frequency", "T", "min"),
        ("output_frequency", "10T", "10min"),
        ("output_frequency", "ms", "ms"),  # already valid
    ],
)
def test_frequency_validators(field, value, expected, tmp_path):
    """Test that input/output_frequency fields are normalized by validators."""
    # Start from a valid config file
    cfg = Config.from_yaml("tests/test_data/config_rhine.yaml")

    # Update the field with a deprecated/valid alias
    section = cfg.raw_data if field == "input_frequency" else cfg
    setattr(section, field, value)

    # The validator should normalize on assignment
    assert getattr(section, field) == expected

    # Check that roundtripping through file keeps the normalized version
    out_path = tmp_path / "config.yaml"
    cfg.to_file(out_path)
    cfg_roundtrip = Config.from_yaml(out_path)
    section = cfg_roundtrip.raw_data if field == "input_frequency" else cfg_roundtrip
    assert getattr(section, field) == expected


def test_dates_in_other_calendar(tmp_path):
    """Dates are read in the calendar of the configuration, and written back."""
    settings = yaml.safe_load(Path(TEST_CONFIG).read_text())
    settings["raw_data"]["calendar"] = "noleap"
    config = Config(**settings)
    config.tracking_start_date = "2022-08-30T06:00"
    assert config.tracking_start_date == cftime.DatetimeNoLeap(2022, 8, 30, 6)

    config.to_file(tmp_path / "config.yaml")
    exported = Config.from_yaml(tmp_path / "config.yaml")
    assert exported.tracking_start_date == config.tracking_start_date


def test_no_folders_when_loading(tmp_path):
    """Loading a configuration should not change anything on disk."""
    settings = yaml.safe_load(Path(TEST_CONFIG).read_text())
    settings |= {"output_data": str(tmp_path / "output")}
    settings |= {"forcing_data": {"store": str(tmp_path / "input")}}
    Config(**settings)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("config_file", sorted(Path("configs").glob("*.yaml")))
def test_example_configs(tmp_path, config_file):
    """The configs in the configs folder load, also the ones linked from the docs.

    A tagging region in a file that the user provides is replaced by the test shapefile.
    """
    settings = yaml.safe_load(config_file.read_text())
    region = settings["tagging_region"]
    if isinstance(region, str) and not Path(region).exists():
        settings["tagging_region"] = "tests/test_data/shape/Rhine.shp"
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(settings))
    Config.from_yaml(tmp_path / "config.yaml")


def test_v3_config(tmp_path, caplog):
    """A config of WAM2layers v3 is read in the new sections, with a warning."""
    settings = yaml.safe_load(Path(TEST_CONFIG).read_text())
    v3 = {k: v for k, v in settings.items() if k not in ["raw_data", "forcing_data"]}
    v3 |= {"filename_template": settings["raw_data"]["location"]}
    v3 |= {k: settings["raw_data"][k] for k in ["level_type", "levels"]}
    v3 |= {"input_frequency": "1h", "output_folder": v3.pop("output_data")}
    v3 |= {"preprocessed_data_folder": settings["forcing_data"]["store"]}
    (tmp_path / "v3.yaml").write_text(yaml.safe_dump(v3))
    assert Config.from_yaml(tmp_path / "v3.yaml") == Config.from_yaml(TEST_CONFIG)
    assert "settings of WAM2layers v3" in caplog.text


@pytest.mark.parametrize("date", ["2022-08-31T12:00", "2022-08-31", "2022-08-31 12:00"])
def test_date_schema(date):
    """The JSON schema (used by the config form) accepts the dates that the config does."""
    import re

    pattern = Config.model_json_schema()["properties"]["tagging_start_date"]["pattern"]
    settings = yaml.safe_load(Path(TEST_CONFIG).read_text())
    try:
        Config(**settings | {"tagging_start_date": date})
        accepted = True
    except ValueError:
        accepted = False
    assert bool(re.match(pattern, date)) == accepted
