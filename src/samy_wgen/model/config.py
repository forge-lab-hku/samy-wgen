"""Packaged defaults for observation preparation and stationary calibration."""

from dataclasses import dataclass
from importlib.resources import files

import yaml


@dataclass(frozen=True)
class CalibrationSettings:
    max_gap_hours: int
    calibration_seed: int
    reference_start: int
    reference_years: int


def _load_settings() -> CalibrationSettings:
    resource = files("samy_wgen.config").joinpath("config.yaml")
    return CalibrationSettings(**yaml.safe_load(resource.read_text(encoding="utf-8"))["multiscale"])


DEFAULTS = _load_settings()
