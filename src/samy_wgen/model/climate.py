"""Transfer rolling climate changes onto stationary weather paths."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from samy_wgen.utils.solar_latent import solar_geometry

from .config import DEFAULTS
from .generator import WEATHER_COLUMNS, FittedWeather
from .observations import Site, hourly_index
from .quantiles import ranks, regularize, sample_curve, seasonal_grid, transfer
from .reconstruction import reconstruct


def projection_window(year: int) -> tuple[int, int]:
    """Inclusive climate years used by download, validation and transfer."""
    start = min(year - 10, 2081)
    return start, start + 19


def _summaries(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Reduce hourly fields to daily transfer coordinates. Use g/kg for specific humidity."""
    temp = frame["temp"].to_numpy().reshape(-1, 24)
    return dict(
        temp=temp.mean(1),
        dtr=np.ptp(temp, axis=1),
        pressure=frame["pressure"].to_numpy().reshape(-1, 24).mean(1),
        wind=frame["wind_speed"].to_numpy().reshape(-1, 24).mean(1),
        q=frame["specific_humidity"].to_numpy().reshape(-1, 24).mean(1) * 1000,
    )


@dataclass(frozen=True)
class ClimateForcing:
    daily: pd.DataFrame
    radiation: pd.Series

    @classmethod
    def from_cmip6(cls, daily: pd.DataFrame, monthly: pd.DataFrame) -> "ClimateForcing":
        """Use native daily specific humidity, sea-level pressure and monthly shortwave."""
        for frame, freq in ((daily, "D"), (monthly, "M")):
            if (
                not isinstance(frame.index, pd.DatetimeIndex)
                or frame.empty
                or frame.index.hasnans
                or not frame.index.is_monotonic_increasing
                or frame.index.to_period(freq).has_duplicates
            ):
                raise ValueError(f"Expected unique, ordered climate dates at frequency {freq}")
        missing = {"tas", "tasmax", "tasmin", "psl", "huss"} - set(daily)
        if missing or "rsds" not in monthly:
            raise ValueError(f"Missing daily fields {sorted(missing)} or monthly rsds")
        wind = daily.get("sfcWind")
        if wind is None or wind.isna().any():
            if "sfcWind" not in monthly:
                raise ValueError("Need daily or monthly sfcWind")
            by_month = monthly["sfcWind"].copy()
            by_month.index = monthly.index.to_period("M")
            if wind is not None:
                group = wind.groupby(daily.index.to_period("M"))
                by_month = by_month.fillna(group.mean().where(group.count() == group.size()))
            wind = by_month.reindex(daily.index.to_period("M")).to_numpy()
        fields = pd.DataFrame(
            dict(
                temp=daily.tas - 273.15,
                pressure=daily.psl / 100,
                dtr=daily.tasmax - daily.tasmin,
                wind=wind,
                q=daily.huss * 1000,
            ),
            index=daily.index,
        )
        return cls(fields, monthly["rsds"])

    def validated_period(self, start: int, end: int) -> tuple[pd.DataFrame, pd.Series]:
        """Check all native variables before starting an expensive fit."""
        if start >= end:
            raise ValueError("Climate alignment requires at least two years")
        daily = self.daily.loc[str(start) : str(end)]
        sun = self.radiation.loc[str(start) : str(end)]
        for frame, freq in ((daily, "D"), (sun, "M")):
            expected = pd.period_range(f"{start}-01-01", f"{end}-12-31", freq=freq)
            if (
                not frame.index.to_period(freq).equals(expected)
                or not np.isfinite(frame.to_numpy()).all()
            ):
                missing = expected.difference(frame.index.to_period(freq))
                detail = f"first missing {missing[0]}" if len(missing) else "non-finite values"
                raise ValueError(f"Incomplete {freq} climate forcing for {start}–{end}: {detail}")
        if (
            (daily[["wind", "q", "dtr"]] < 0).any().any()
            or (daily.pressure <= 0).any()
            or (sun < 0).any()
        ):
            raise ValueError("Invalid climate forcing")
        return daily, sun

    def window(
        self, start: int, end: int, center: float
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Align temperature to the target year and obtain seasonal quantiles."""
        daily, sun = self.validated_period(start, end)
        years = daily.index.year.to_numpy()
        unique = np.unique(years)
        temp = daily.temp.to_numpy()
        slope = np.polyfit(unique, [temp[years == y].mean() for y in unique], 1)[0]
        fields = {name: daily[name].to_numpy() for name in daily}
        fields["temp"] = temp + slope * (center - years)
        grids = {k: seasonal_grid(v, daily.index) for k, v in fields.items()}
        return grids, sun.groupby(sun.index.month).mean().to_numpy()


@dataclass(frozen=True)
class ClimateReference:
    """Stationary quantiles and monthly radiation envelopes shared across scenarios."""

    site: Site
    baseline: tuple[int, int]
    minute: int
    grids: dict[str, np.ndarray]
    toa_cap: np.ndarray

    @classmethod
    def from_model(cls, model: FittedWeather) -> "ClimateReference":
        # A separate 60-year calendar is reserved for simulation of the stationary reference.
        if model.baseline[0] >= model.baseline[1]:
            raise ValueError("Climate alignment requires at least two training years")
        start = DEFAULTS.reference_start
        weather = model.generate(
            start, start + DEFAULTS.reference_years - 1, seed=model.diagnostics["calibration_seed"]
        )
        dates = weather.index[::24]
        grids = {k: seasonal_grid(v, dates) for k, v in _summaries(weather).items()}
        site = model.dynamics.site
        train = hourly_index(*model.baseline, model.minute)
        toa = solar_geometry(train, site.latitude, site.longitude)[2]
        cap = np.array([toa[train.month == m].mean() for m in range(1, 13)])
        return cls(site, model.baseline, model.minute, grids, cap)

    def project(self, stationary: pd.DataFrame, forcing: ClimateForcing) -> pd.DataFrame:
        """Apply centered 20-year changes, anchoring the last window at 2081–2100."""
        index = stationary.index
        if (
            not isinstance(index, pd.DatetimeIndex)
            or index.empty
            or not index.equals(hourly_index(index[0].year, index[-1].year, self.minute))
            or index[-1].year > 2100
        ):
            raise ValueError("Expected complete local weather years through 2100")
        if not stationary.columns.is_unique or not set(WEATHER_COLUMNS).issubset(stationary):
            raise ValueError("Expected the nine generated hourly weather fields")
        weather = stationary[list(WEATHER_COLUMNS)]
        if not np.isfinite(weather.to_numpy()).all():
            raise ValueError("Stationary weather contains invalid values")
        hist, sun_hist = forcing.window(*self.baseline, sum(self.baseline) / 2)
        dates = index[::24]
        values = _summaries(weather)
        coords = {k: ranks(self.grids[k], dates, x) for k, x in values.items()}
        targets = {k: np.empty(len(dates)) for k in values}
        solar = np.empty((len(dates), 2))
        for year in np.unique(dates.year):
            future, sun = forcing.window(*projection_window(year), year)
            mask = dates.year == year
            months = dates.month.to_numpy()[mask] - 1
            solar[mask] = np.column_stack([sun_hist[months], sun[months]])
            for name, x in values.items():
                ref = self.grids[name]
                raw = transfer(name, ref, hist[name], future[name])
                change = regularize(name, ref, raw) - ref
                day, rank = coords[name]
                target = x[mask] + sample_curve(change, day[mask], rank[mask])
                if name in ("wind", "dtr", "q"):
                    target = np.maximum(target, 0)
                targets[name][mask] = target
        local_range = max(float(np.median(self.grids["dtr"])), 1e-6)
        grid_range = max(float(np.median(hist["dtr"])), 1e-6)
        mismatch = max(local_range / grid_range, grid_range / local_range)
        return reconstruct(weather, targets, solar, self.site, self.toa_cap, mismatch)
