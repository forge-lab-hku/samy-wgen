"""Reconstruct hourly fields while preserving daily targets and physical bounds."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from samy_wgen.utils.calculate_weather_var import calc_RH_from_dewpoint
from samy_wgen.utils.pressure import station_pressure_pa
from samy_wgen.utils.solar_latent import _solve_shift, solar_geometry

from .observations import Site
from .quantiles import DTR_MISMATCH


def _sat_vp_hpa(t_c: np.ndarray) -> np.ndarray:
    return 6.112 * np.exp(17.67 * t_c / (t_c + 243.5))


def smooth_midnight(
    t: np.ndarray,
    new: np.ndarray,
    *,
    iters: int = 6,
) -> np.ndarray:
    """Midnight continuity taper restoring exact daily mean and DTR."""
    if len(t) < 2:
        return new.copy()
    w = (1.0 + np.cos(np.pi * np.arange(6) / 6.0)) / 2.0
    desired = t[1:, 0] - t[:-1, -1]
    span = np.ptp(t, axis=1)
    scale = np.divide(np.ptp(new, axis=1), span, out=np.ones_like(span), where=span >= 0.2)
    desired = desired * ((scale[:-1] + scale[1:]) / 2.0)
    blended = new.copy()
    for _ in range(iters):
        delta = (blended[1:, 0] - blended[:-1, -1] - desired) / 2.0
        if np.max(np.abs(delta)) < 1e-6:
            break
        blended[1:, :6] -= delta[:, None] * w
        blended[:-1, -6:] += delta[:, None] * w[::-1]
        span = np.ptp(blended, axis=1)
        factor = np.divide(np.ptp(new, axis=1), span, out=np.ones_like(span), where=span > 0)
        blended = new.mean(1)[:, None] + factor[:, None] * (blended - blended.mean(1)[:, None])
    return blended


def _shift_dewpoint_depression(
    new_t: np.ndarray, td_eff: np.ndarray, delta: np.ndarray
) -> np.ndarray:
    """Compute hourly RH (%) under a smooth diurnal-Td-preserving dewpoint-depression shift.

    For drying (delta <= 0): Td_new = td_eff + delta (exact uniform Td shift, 0 diurnal distortion).
    For moistening (delta > 0): depression D = T - td_eff contracts via D * exp(-delta / D),
    matching slope -1 at delta=0, keeping Td < T strictly everywhere, and preserving uniform Td
    shift whenever D >> delta.
    """
    dep = np.maximum(new_t - td_eff, 0.0)
    d = delta[:, None]
    # Safe exponent for moistening branch
    ratio = np.divide(d, np.maximum(dep, 1e-6), where=dep > 0.0, out=np.zeros_like(dep))
    dep_moist = np.where(dep > 0.0, dep * np.exp(-np.clip(ratio, 0.0, 60.0)), 0.0)
    dep_new = np.where(d <= 0.0, dep - d, dep_moist)
    td_new = new_t - dep_new
    return np.clip(calc_RH_from_dewpoint(new_t, td_new), 1e-6, 100.0)


def _solve_dd_for_mean_q(
    new_t: np.ndarray,
    td_eff: np.ndarray,
    new_p_hpa: np.ndarray,
    elev_m: float,
    target_q_gkg: np.ndarray,
) -> np.ndarray:
    """Solve daily 1-D smooth dewpoint-depression shift to match daily mean `target_q` (g/kg)."""
    es = _sat_vp_hpa(new_t)
    p_st = station_pressure_pa(new_p_hpa * 100, elev_m, "sea_level") / 100
    rh0 = np.clip(calc_RH_from_dewpoint(new_t, td_eff), 1e-6, 100.0)
    e0 = (rh0 / 100.0) * es
    q0_mean = (1000.0 * 0.622 * e0 / np.maximum(p_st - 0.378 * e0, 1.0)).mean(1)
    q_sat_mean = (1000.0 * 0.622 * es / np.maximum(p_st - 0.378 * es, 1.0)).mean(1)

    tgt = np.clip(target_q_gkg, 1e-6, q_sat_mean * (1.0 - 1e-6))
    lo = np.full_like(tgt, -80.0)
    hi = np.full_like(tgt, 80.0)
    for _ in range(54):
        mid = 0.5 * (lo + hi)
        r = _shift_dewpoint_depression(new_t, td_eff, mid) / 100.0
        e = r * es
        qm = (1000.0 * 0.622 * e / np.maximum(p_st - 0.378 * e, 1.0)).mean(1)
        low = qm < tgt
        lo = np.where(low, mid, lo)
        hi = np.where(low, hi, mid)
    mid = 0.5 * (lo + hi)
    out = _shift_dewpoint_depression(new_t, td_eff, mid)
    same = np.abs(q0_mean - target_q_gkg) < 1e-11
    out[same] = rh0[same]
    return np.clip(out, 1e-6, 100.0)


def solar_target(local: float, hist: float, future: float, toa_mean: float) -> float:
    """Bounded change of period means in W/m² on a shared horizontal TOA scale."""
    values = np.array([local, hist, future], dtype=float)
    if not np.isfinite(toa_mean) or not np.isfinite(values).all():
        raise ValueError("Missing solar mean or TOA envelope")
    if (values < 0).any() or (values > toa_mean).any():
        raise ValueError(f"Solar means {values} outside horizontal TOA range 0..{toa_mean}")
    if hist == future:
        return float(local)  # Includes a zero-capacity dark period.
    delta = future - hist
    fraction = delta / (hist if delta < 0 else toa_mean - hist)
    return float(local + (local if delta < 0 else toa_mean - local) * fraction)


def clear_sky_dni_cap(cosz: np.ndarray, normal: np.ndarray, elevation_m: float = 0.0) -> np.ndarray:
    """Elevation-adjusted Kasten-Young clear-sky DNI upper envelope (strictly < 1,250 W/m^2 < 1,367)."""
    cos_eff = np.maximum(cosz, 0.05)
    elev_deg = np.rad2deg(np.arcsin(np.clip(cos_eff, 0.0, 1.0)))
    airmass = 1.0 / (cos_eff + 0.50572 * np.power(elev_deg + 6.07995, -1.6364))
    p_rel = np.power(max(0.1, 1.0 - 2.25577e-5 * elevation_m), 5.25588)
    am_eff = np.minimum(airmass * p_rel, 38.0)
    cap = normal * np.power(0.88, np.power(am_eff, 0.678))
    return np.where(cosz > 0.0, np.minimum(cap, 1250.0), 0.0)


def shift_solar(
    ghi: np.ndarray,
    dni: np.ndarray,
    normal: np.ndarray,
    toa: np.ndarray,
    target: float,
    *,
    cosz: np.ndarray,
    elevation_m: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Shift monthly GHI preserving horizontal beam share, with a clear-sky DNI ceiling.

    Any capped beam excess cosZ * (DNI_raw - DNI_cap) is transferred exactly into DHI,
    preserving GHI = cosZ * DNI + DHI to machine precision and 0 <= DHI <= GHI.
    """
    kt = np.divide(ghi, toa, out=np.zeros_like(ghi), where=toa > 0)
    beam = np.divide(dni, normal * kt, out=np.zeros_like(ghi), where=kt > 0)
    logits = logit(np.clip(kt, 1e-9, 1.0 - 1e-9))
    shift = _solve_shift(logits, toa, target * len(ghi))
    new_kt = expit(logits + shift)
    g = toa * new_kt
    if abs(float(ghi.mean()) - float(target)) < 1e-12:
        g = ghi.copy()
        b_raw = dni.copy()
    else:
        b_raw = np.where(toa > 0, normal * new_kt * np.clip(beam, 0.0, 1.0), 0.0)

    b = np.minimum(b_raw, clear_sky_dni_cap(cosz, normal, elevation_m))
    return g, b, g - b * np.maximum(cosz, 0)


def _moisture(
    t: np.ndarray,
    rh: np.ndarray,
    td: np.ndarray,
    q: np.ndarray,
    new_t: np.ndarray,
    new_p: np.ndarray,
    target: np.ndarray,
    elevation_m: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconcile daily moisture changes with the reconstructed hourly temperature."""
    # Limit excess moisture using saturation headroom at unchanged relative humidity.
    station = station_pressure_pa(new_p * 100, elevation_m, "sea_level") / 100
    es = _sat_vp_hpa(new_t)
    e = np.clip(rh / 100.0, 0, 1) * es
    saturation = (622.0 * es / np.maximum(station - 0.378 * es, 1.0)).mean(1)
    constant_rh = (622.0 * e / np.maximum(station - 0.378 * e, 1.0)).mean(1)
    margin = 0.35 * np.maximum(saturation - constant_rh, 1e-6)
    excess = target - constant_rh
    safe = np.where(excess > 0, constant_rh + margin * np.tanh(excess / margin), target)
    unchanged = (np.max(abs(new_t - t), axis=1) < 1e-12) & (abs(target - q.mean(1) * 1000) < 1e-11)
    safe[unchanged] = target[unchanged]
    anchor = np.minimum(new_t, td + (new_t.mean(1) - t.mean(1))[:, None])
    new_rh = _solve_dd_for_mean_q(new_t, anchor, new_p, elevation_m, safe)
    new_rh[unchanged] = rh[unchanged]
    log_e = np.log(new_rh / 100) + 17.67 * new_t / (243.5 + new_t)
    vapor = 6.112 * np.exp(log_e)
    new_td = 243.5 * log_e / (17.67 - log_e)
    new_q = 0.622 * vapor / (station - 0.378 * vapor)

    return new_rh, new_td, new_q


def _radiation(
    stationary: pd.DataFrame,
    solar: np.ndarray,
    toa_cap: np.ndarray,
    geometry: tuple[np.ndarray, ...],
    elevation_m: float,
) -> np.ndarray:
    """Shift each month's energy while retaining hourly beam and diffuse closure."""
    index = stationary.index
    cos, normal, toa = geometry
    radiation = np.empty((len(index), 3))
    periods = index.to_period("M")
    cuts = np.r_[0, np.flatnonzero(periods[1:] != periods[:-1]) + 1, len(index)]
    ghi, dni = stationary[["GHI", "DNI"]].to_numpy().T
    for a, b in zip(cuts[:-1], cuts[1:]):
        target = solar_target(
            float(ghi[a:b].mean()), *solar[a // 24], toa_cap[periods[a].month - 1]
        )
        target = min(target, float(toa[a:b].mean()))
        components = shift_solar(
            ghi[a:b],
            dni[a:b],
            normal[a:b],
            toa[a:b],
            target,
            cosz=cos[a:b],
            elevation_m=elevation_m,
        )
        radiation[a:b] = np.column_stack(components)
        if abs(components[0].mean() - target) > 1e-5:
            raise ValueError(f"Solar target missed in {periods[a]}")

    return radiation


def reconstruct(
    stationary: pd.DataFrame,
    targets: dict[str, np.ndarray],
    solar: np.ndarray,
    site: Site,
    toa_cap: np.ndarray,
    mismatch: float,
) -> pd.DataFrame:
    """Apply daily changes to a continuous path, including across year boundaries."""
    index = stationary.index
    geometry = solar_geometry(index, site.latitude, site.longitude)
    fields = (
        "temp",
        "relative_humidity",
        "dewpoint",
        "specific_humidity",
        "wind_speed",
        "pressure",
    )
    t, rh, td, q, w, p = (stationary[key].to_numpy().reshape(-1, 24) for key in fields)
    alpha = np.clip((mismatch - DTR_MISMATCH) / DTR_MISMATCH, 0.0, 1.0)
    bounds = (0.5 + alpha * (0.7 - 0.5), 2.0 + alpha * (1.4 - 2.0))
    span = np.ptp(t, axis=1)
    scale = np.divide(targets["dtr"], span, out=np.ones_like(span), where=span >= 0.2)
    affine = targets["temp"][:, None] + np.clip(scale, *bounds)[:, None] * (t - t.mean(1)[:, None])
    new_t = smooth_midnight(t, affine)
    new_p = p + (targets["pressure"] - p.mean(1))[:, None]
    avg = w.mean(1)
    new_w = w * np.divide(targets["wind"], avg, out=np.ones_like(avg), where=avg >= 0.1)[:, None]

    new_rh, new_td, new_q = _moisture(t, rh, td, q, new_t, new_p, targets["q"], site.elevation_m)
    radiation = _radiation(stationary, solar, toa_cap, geometry, site.elevation_m)

    hourly = (new_t, new_rh, new_td, new_q, new_w, new_p)
    values = np.column_stack([v.ravel() for v in hourly] + [radiation])
    if (
        not np.isfinite(values).all()
        or (new_td > new_t + 1e-6).any()
        or (new_p <= 0).any()
        or (new_w < 0).any()
        or (radiation < -1e-6).any()
        or (new_q <= 0).any()
        or (new_q >= 1).any()
    ):
        raise ValueError("Invalid reconstructed hourly weather")
    return pd.DataFrame(values, index=index, columns=(*fields, "GHI", "DNI", "DHI"))
