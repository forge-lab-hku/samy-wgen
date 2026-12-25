"""Matched hourly distributions and tail diagnostics."""

import numpy as np

from scipy.stats import wasserstein_distance
from samy_wgen.utils.calculate_weather_var import calc_RH_from_dewpoint

from prepare import P


def w1(a, b):
    return np.mean(np.abs(np.sort(a) - np.sort(b))) if len(a) else np.nan


def acf(x, cells, k):
    """Center each series on its month-hour means. Require intact lag windows."""
    ok = np.isfinite(x)
    sums = np.bincount(cells[ok], weights=x[ok], minlength=288)
    counts = np.bincount(cells[ok], minlength=288)
    dev = x - (sums / np.maximum(1, counts))[cells]
    missing = np.r_[0, np.cumsum(~ok)]
    valid = missing[k + 1 :] == missing[: -k - 1]
    if valid.sum() < 2:
        return np.nan
    return np.corrcoef(dev[k:][valid], dev[:-k][valid])[0, 1]


def paired_scores(obs, weather, cos, cuts):
    """Use observation availability for both series and separate hot-hour thresholds."""
    t, td = obs[["temp", "dewpoint"]].to_numpy().T
    st, srh, sd, sq, wind, sp, ghi, dni, dhi = weather.T
    ix = obs.index
    ok = np.isfinite(t) & np.isfinite(td)
    if not ok.any():
        raise ValueError("No paired temperature and dewpoint observations")
    cells = ((ix.month - 1) * 24 + ix.hour).to_numpy()
    rh = calc_RH_from_dewpoint(t, td)
    hot_obs = ok & (t >= np.quantile(t[ok], 0.95))
    hot_sim = ok & (st >= np.quantile(st[ok], 0.95))
    valid = np.isfinite(t)
    lag = acf(t, cells, 1)
    sim_lag = acf(np.where(valid, st, np.nan), cells, 1)

    def rates(temp, dew):
        near = np.mean(temp[ok] - dew[ok] < P["near_saturation_K"])
        joint = np.mean((temp[ok] > cuts.t90) & (dew[ok] > cuts.td99))
        return 100 * near, 8766 * joint

    near, joint = rates(t, td)
    sim_near, sim_joint = rates(st, sd)
    result = dict(
        W1_T=w1(t[valid], st[valid]),
        W1_Td=w1(td[np.isfinite(td)], sd[np.isfinite(td)]),
        W1_RH=w1(rh[ok], srh[ok]),
        acf1_err=abs(lag - sim_lag),
        hot5_hour_Td=wasserstein_distance(td[hot_obs], sd[hot_sim]),
        near_pct_err=abs(near - sim_near),
        hotwet_err=abs(joint - sim_joint),
        **{"Td_P99.6_err": abs(np.percentile(td[ok], 99.6) - np.percentile(sd[ok], 99.6))},
    )
    result["invalid_hours"] = int(
        (
            ~np.isfinite(weather).all(1)
            | (st + 1e-6 < sd)
            | (srh <= 0)
            | (srh > 100 + 1e-6)
            | (wind < 0)
            | (sp <= 0)
            | (sq <= 0)
            | (sq >= 1)
            | (ghi < -1e-6)
            | (dni < -1e-6)
            | (dhi < -1e-6)
            | (abs(ghi - dhi - dni * cos) > 1e-6)
        ).sum()
    )
    return result
