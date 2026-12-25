"""Pinned inputs for the historical benchmark."""

import hashlib
import json
import os
from pathlib import Path
import subprocess

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SPEC = HERE / "protocol.json"
P = json.loads(SPEC.read_text())
OUT = Path(
    os.environ.get("SAMY_VALIDATION_CACHE", ROOT / "tests/output/historical_cache")
).resolve()
DATA = Path(os.environ.get("SAMY_DATA_PUB", ROOT.parent / "data_pub")).resolve()
CACHE = ROOT / "tests/output/candidate_b"
V1 = CACHE / "frozen_v1"
OBS = {"development": V1, "independent": CACHE / "frozen_v3_tdlag/independent"}
CMIP = DATA / "data/CMIP6"
REPRO = DATA / "output/mpi_reproduction_full_7066708"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_source(revision, folder):
    """Extract only the pinned source tree without switching branches."""
    dest = OUT / ".sources" / revision
    if not (dest / folder).exists():
        dest.mkdir(parents=True, exist_ok=True)
        archive = subprocess.check_output(["git", "archive", revision, folder], cwd=ROOT)
        subprocess.run(["tar", "-xf", "-", "-C", dest], input=archive, check=True)
    return dest


def training(city):
    from samy_wgen.model import Site
    from samy_wgen.model.observations import hourly_index

    meta = V1 / city / "inputs.json"
    station = json.loads(meta.read_text())["site"]
    site = Site(
        station["lat"], station["lon"], station["elevation_m"], station["index"], station["city"]
    )
    weather = V1 / city / "screened.parquet"
    solar = OUT / "training" / city / "solar.parquet"
    times = hourly_index(*P["training"], station["minute_offset"])
    frame = pd.read_parquet(weather).loc[times].copy()
    sun = pd.read_parquet(solar).loc[times]
    frame[sun.columns] = sun.reindex(times)
    return site, frame, [meta, weather, solar]


def prepare_solar(city):
    """Recreate the archived training-only solar fit and verify both held-out windows."""
    import sys
    import numpy as np

    snapshot = OUT / ".sources" / P["scorer"]
    sys.path[:0] = [str(snapshot / "src"), str(snapshot / "experiments/candidate_b/frozen_v1")]
    os.environ["SAMY_SOURCE"] = str(DATA)
    import prepare_inputs as old

    original = json.loads((V1 / city / "inputs.json").read_text())
    site = original["site"]
    manifest = REPRO / city / "observations/raw_preparation" / city / "manifest.json"
    meta = json.loads(manifest.read_text())
    if meta["station_id"] != site["isd"]:
        raise ValueError(f"Station changed for {city}")
    first, last = P["training"]
    end = P["windows"]["independent"][1]
    ix = old.city_index(str(first), str(end + 1), site["minute_offset"])
    offset = site["utc_offset_h"]
    lat, lon = site["lat"], site["lon"]
    cos, _, toa = old.solar_geometry(ix, lat, lon)
    path = DATA / meta["era5_file"]
    era = old._read_era5_ssrd(path, lat, lon) / 3600
    era.index = (era.index + pd.Timedelta(hours=offset)).tz_localize(None)
    files = [DATA / f for f in meta["nsrdb_files"]]
    shift = meta["solar_metadata"].get("nsrdb_utc_to_lst_hours", offset)
    ns = old._load_nsrdb_combined(files, float(shift))
    solar, fit = old._solar_input_general(site, ix.year <= last, era.reindex(ix), ns, cos, toa)
    if fit != original["solar_fit"]:
        raise ValueError(f"Solar calibration mismatch for {city}: {fit}")
    encoded, _ = old.encode_solar(solar, lat, lon)
    screened = solar.where(encoded.notna().all(axis=1), axis=0)
    for root in OBS.values():
        expected = pd.read_parquet(root / city / "solar_test.parquet")
        np.testing.assert_allclose(
            screened.loc[expected.index].values, expected.values, rtol=0, atol=1e-9, equal_nan=True
        )
    target = OUT / "training" / city
    target.mkdir(parents=True, exist_ok=True)
    solar.loc[ix.year <= last].to_parquet(target / "solar.parquet")
    sources = {os.path.relpath(f, DATA): sha(f) for f in [manifest, path, *files]}
    (target / "solar.json").write_text(json.dumps(dict(fit=fit, sources=sources), indent=2))
    print(city, "solar verified", flush=True)
