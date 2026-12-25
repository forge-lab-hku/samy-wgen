"""Portable weather model archives. Only JSON and numeric arrays are stored."""

from dataclasses import asdict
import json
from pathlib import Path

import numpy as np

from samy_wgen.model import ClimateReference, FittedWeather, Site
from samy_wgen.model.climatology import Climatology, DewpointNorm, QuantileTransform
from samy_wgen.model.generator import Dynamics
from samy_wgen.model.regimes import Regimes
from samy_wgen.model.regression import Regression


def save_model(
    path: Path,
    model: FittedWeather,
    *,
    include_reference: bool = False,
    observations_sha256: str | None = None,
) -> None:
    """Store a fitted model and optionally calibrate its climate reference once."""
    dynamics = model.dynamics
    metadata = dict(
        format="multiscale-weather",
        schema=3,
        observations_sha256=observations_sha256,
        site=asdict(dynamics.site),
        baseline=model.baseline,
        minute=model.minute,
        diagnostics=model.diagnostics,
    )
    arrays = dict(calm=model.calm, solar_shifts=model.solar_shifts)
    for name, group in (
        ("regimes", dynamics.regimes),
        ("daily", dynamics.daily),
        ("hourly", dynamics.hourly),
    ):
        arrays.update({f"{name}_{key}": value for key, value in vars(group).items()})
    for name, climate in (("daily", dynamics.daily_climate), ("hourly", dynamics.hourly_climate)):
        arrays[f"{name}_mean"] = climate.mean
        arrays[f"{name}_std"] = climate.std
        arrays[f"{name}_temperature_nodes"] = climate.temperature.nodes
        arrays[f"{name}_temperature_slopes"] = climate.temperature.slopes
        arrays[f"{name}_dewpoint_nodes"] = climate.dewpoint.nodes
        arrays[f"{name}_dewpoint_slopes"] = climate.dewpoint.slopes
        arrays[f"{name}_dewpoint_column"] = np.array(climate.dewpoint_column)
    norm = dynamics.dewpoint_norm
    if norm is not None:
        arrays["dewpoint_norm_daily_mu"] = norm.daily_mu
        arrays["dewpoint_norm_daily_sigma"] = norm.daily_sigma
        arrays["dewpoint_norm_hourly_mu"] = norm.hourly_mu
        arrays["dewpoint_norm_hourly_sigma"] = norm.hourly_sigma
    if include_reference:
        reference = ClimateReference.from_model(model)
        arrays["toa_cap"] = reference.toa_cap
        arrays.update({f"reference_{k}": v for k, v in reference.grids.items()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez_compressed(f, metadata=json.dumps(metadata, allow_nan=False), **arrays)


def load_model(path: Path) -> tuple[FittedWeather, ClimateReference | None]:
    """Load a model without loading raw observations or executable Python objects."""
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        if meta.get("format") != "multiscale-weather" or meta.get("schema") != 3:
            raise ValueError("Unsupported weather model archive")
        arrays = {k: archive[k] for k in archive.files if k != "metadata"}
    if any(not np.isfinite(a).all() for a in arrays.values()):
        raise ValueError("Non-finite weather model parameters")

    def group(prefix):
        return {k.removeprefix(prefix): v for k, v in arrays.items() if k.startswith(prefix)}

    def climate(name):
        return Climatology(
            arrays[f"{name}_mean"],
            arrays[f"{name}_std"],
            QuantileTransform(
                arrays[f"{name}_temperature_nodes"], arrays[f"{name}_temperature_slopes"]
            ),
            QuantileTransform(arrays[f"{name}_dewpoint_nodes"], arrays[f"{name}_dewpoint_slopes"]),
            int(arrays[f"{name}_dewpoint_column"]),
        )

    def regression(name):
        return Regression(arrays[f"{name}_coefficients"], arrays[f"{name}_cholesky"])

    site = Site(**meta["site"])
    norm = None
    if "dewpoint_norm_daily_mu" in arrays:
        norm = DewpointNorm(
            arrays["dewpoint_norm_daily_mu"],
            arrays["dewpoint_norm_daily_sigma"],
            arrays["dewpoint_norm_hourly_mu"],
            arrays["dewpoint_norm_hourly_sigma"],
        )
    dynamics = Dynamics(
        site,
        climate("daily"),
        climate("hourly"),
        Regimes(**group("regimes_")),
        regression("daily"),
        regression("hourly"),
        norm,
    )
    model = FittedWeather(
        dynamics,
        arrays["calm"],
        arrays["solar_shifts"],
        meta["minute"],
        meta["diagnostics"],
        tuple(meta["baseline"]),
    )
    reference = None
    if "toa_cap" in arrays:
        reference = ClimateReference(
            site, model.baseline, model.minute, group("reference_"), arrays["toa_cap"]
        )
    return model, reference
