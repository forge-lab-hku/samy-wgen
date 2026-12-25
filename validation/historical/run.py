"""Fit once per city and score two projections without persisting weather arrays."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import pandas as pd

from prepare import (
    CMIP, HERE, OBS, OUT, P, ROOT, SPEC, export_source, prepare_solar, sha, training,
)

CUTS = HERE / "calibration/cuts.csv"
METRICS = [
    "W1_T", "W1_TN", "acf1_err", "W1_Td", "W1_RH", "hot5_hour_Td",
    "Td_P99.6_err", "near_pct_err", "hotwet_err", "W1_wind", "W1_GHI",
]


def score(frame, obs, site, cuts):
    from metrics import paired_scores, w1
    from samy_wgen.model.generator import WEATHER_COLUMNS
    from samy_wgen.utils.solar_latent import solar_geometry

    if not frame.index.equals(obs.index) or tuple(frame.columns) != WEATHER_COLUMNS:
        raise ValueError("Unaligned weather data")
    cos = solar_geometry(obs.index, site.latitude, site.longitude)[0]
    result = paired_scores(obs, frame.to_numpy(), cos, cuts)
    if result["invalid_hours"]:
        raise ValueError(f"Physical checks failed for {result['invalid_hours']} hours")
    t = obs.temp.to_numpy().reshape(-1, 24)
    valid = np.isfinite(t).all(axis=1)
    tn = frame.temp.to_numpy().reshape(-1, 24).min(axis=1)
    result["W1_TN"] = w1(t.min(axis=1)[valid], tn[valid])
    for key, col in [("wind", "wind_speed"), ("GHI", "GHI")]:
        keep = np.isfinite(obs[col].to_numpy())
        if key == "GHI":
            keep &= cos > 0.05
        result["W1_" + key] = w1(obs[col].to_numpy()[keep], frame[col].to_numpy()[keep])
    if not all(np.isfinite(result[k]) for k in METRICS):
        raise ValueError("Missing validation metric")
    return {k: result[k] for k in METRICS}


def run_city(city):
    from samy_wgen.model import ClimateReference, fit_weather
    from samy_wgen.pipeline.climate_inputs import forcing_files, load_forcing

    site, train, inputs = training(city)
    forcing = load_forcing(CMIP, city, P["scenario"], P["gcm"])
    inputs += forcing_files(CMIP, city, P["scenario"], P["gcm"])
    gap = P["gap_hours"].get(city, P["gap_hours"]["default"])
    model = fit_weather(train, site, max_gap_hours=gap)
    ref = ClimateReference.from_model(model)
    cuts = pd.read_csv(CUTS, float_precision="round_trip").set_index("city").loc[city]
    rows = []
    for window, years in P["windows"].items():
        path = model.generate(*years, seed=P["seed"])
        frame = ref.project(path, forcing)
        files = [OBS[window] / city / f for f in ("screened.parquet", "solar_test.parquet")]
        inputs.extend(files)
        obs = pd.concat([pd.read_parquet(f).loc[path.index] for f in files], axis=1)
        values = score(frame, obs, site, cuts)
        rows.append(dict(window=window, city=city, **values))
    print(city, "complete", flush=True)
    return rows, dict(K=len(model.dynamics.regimes.mean), inputs={f"{i}_{f.name}": sha(f) for i, f in enumerate(inputs)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="Use all 18 cities")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    cities = P["cities"] if args.all else P["default_cities"]
    dest = args.output or ROOT / "tests/output" / ("historical_all" if args.all else "historical")
    missing = [c for c in cities if not (OUT / "training" / c / "solar.parquet").exists()]
    if missing:
        export_source(P["scorer"], "src")
        export_source(P["scorer"], "experiments/candidate_b")
        with ProcessPoolExecutor(args.workers) as pool:
            list(pool.map(prepare_solar, missing))
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_city, cities))
    table = pd.DataFrame([row for rows, _ in results for row in rows])
    means = table.groupby("window", sort=False)[METRICS].mean()
    print(means.round(4).to_string())
    package = ROOT / "src/samy_wgen"
    sources = sorted(package.rglob("*.py")) + sorted(HERE.glob("*.py"))
    sources.append(package / "config/config.yaml")
    manifest = dict(
        sources={str(f.relative_to(ROOT)): sha(f) for f in sources},
        protocol=sha(SPEC), settings=P, cuts=sha(CUTS),
        cities={c: meta for c, (_, meta) in zip(cities, results)},
    )
    dest.mkdir(parents=True, exist_ok=True)
    table.to_csv(dest / "scores.csv", index=False, float_format="%.8g")
    (dest / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
