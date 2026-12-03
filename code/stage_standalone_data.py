#!/usr/bin/env python3
"""
Stage standalone, SHA-256-verified data extracts into `data/`:
  1. `data/rki_clean_triangles.npz`: Preprocessed RKI (DE 00+, 16 States 00+, DE 6 age strata,
     D=21 1,334 days + D=40 1,315 days + value_>80d finalized totals).
  2. `data/rki_raw_triangles.npz`: Un-preprocessed RKI (`COVID-19_hospitalizations.csv` from
     KITmetricslab hub) preserving exact signed raw increments (negative revisions intact).
  3. `data/pr_dengue_triangle.npz`: Second independent public surveillance dataset —
     Puerto Rico Dengue (`NobBS::denguedat`, 1990-01-01 to 2010-06-21, 1,069 mature weeks,
     D=8 weeks, 26-week exact finalized totals, zero negative revisions).
  4. `data/v2_dichotomy_suite.npz`: Generated directly via self-contained `src/v2_simulator.py`.
  5. `data/b5_model_config.json`: Hyperparameters & provenance for external `b5_rki_de_predictions.npz`.
  6. `data/data_manifest.json`: SHA-256 digests, dimensions, upstream URLs, and licenses.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import urllib.request

import numpy as np
import pandas as pd

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(CODE_DIR)
WORK_ROOT = os.path.dirname(PROJ_DIR)
T2_DIR = os.path.join(WORK_ROOT, "t2-formal-study")
DATA_DIR = os.path.join(PROJ_DIR, "data")
sys.path.insert(0, os.path.join(PROJ_DIR, "src"))

DELAY_MAX = 21
DELAY_LONG = 40
DENGUE_DMAX = 8
PREPROC_RKI_URL = "https://raw.githubusercontent.com/KITmetricslab/hospitalization-nowcast-hub/main/data-truth/COVID-19/COVID-19_hospitalizations_preprocessed.csv"
RAW_RKI_URL = "https://raw.githubusercontent.com/KITmetricslab/hospitalization-nowcast-hub/main/data-truth/COVID-19/COVID-19_hospitalizations.csv"
DENGUE_RDATA_URL = "https://raw.githubusercontent.com/cran/NobBS/master/data/denguedat.RData"


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _extract_rki_panels(df: pd.DataFrame, clip_negative: bool) -> dict:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    lag_cols_21 = [f"value_{d}d" for d in range(DELAY_MAX + 1)]
    lag_cols_40 = [f"value_{d}d" for d in range(DELAY_LONG + 1)]
    all_val_cols = [c for c in df.columns if c.startswith("value_")]

    def extract_mat(loc: str, ag: str, lag_cols: list[str], trim_end: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        g = df[(df["location"] == loc) & (df["age_group"] == ag)].sort_values("date").reset_index(drop=True)
        diffs = g["date"].diff().dropna().dt.days
        assert (diffs == 1).all(), f"Non-consecutive dates in {loc} {ag}"
        g = g.iloc[: len(g) - trim_end].reset_index(drop=True)
        mat = g[lag_cols].to_numpy(dtype=np.float32)
        assert not np.isnan(mat).any(), f"Unexpected NaNs in {loc} {ag}"
        if clip_negative:
            mat = np.maximum(mat, 0.0)
        tot_80plus = g[all_val_cols].to_numpy(dtype=np.float32).sum(axis=1)
        return mat, tot_80plus, g["date"].dt.day_of_week.to_numpy(dtype=np.int64), g["date"].dt.strftime("%Y-%m-%d").to_numpy()

    de_00, de_80p, dow, dates = extract_mat("DE", "00+", lag_cols_21, DELAY_MAX)
    state_names = sorted(l for l in df["location"].unique() if l != "DE")
    st_res = [extract_mat(s, "00+", lag_cols_21, DELAY_MAX) for s in state_names]
    states_00 = np.stack([r[0] for r in st_res], axis=0)
    states_80p = np.stack([r[1] for r in st_res], axis=0)

    age_names = ["00-04", "05-14", "15-34", "35-59", "60-79", "80+"]
    de_ages = np.stack([extract_mat("DE", a, lag_cols_21, DELAY_MAX)[0] for a in age_names], axis=0)

    de_d40, _, dow_d40, dates_d40 = extract_mat("DE", "00+", lag_cols_40, DELAY_LONG)
    states_d40 = np.stack([extract_mat(s, "00+", lag_cols_40, DELAY_LONG)[0] for s in state_names], axis=0)

    return {
        "de_00plus": de_00,
        "de_final_80plus": de_80p,
        "states_00plus": states_00,
        "states_final_80plus": states_80p,
        "state_names": np.asarray(state_names, dtype="U16"),
        "de_ages": de_ages,
        "age_names": np.asarray(age_names, dtype="U16"),
        "dow": dow,
        "dates": dates.astype("U10"),
        "de_d40": de_d40,
        "states_d40": states_d40,
        "dow_d40": dow_d40,
        "dates_d40": dates_d40.astype("U10"),
    }


def stage_rki() -> dict:
    csv_path = os.path.join(T2_DIR, "real_data", "raw", "COVID-19_hospitalizations_preprocessed.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        with tempfile.TemporaryDirectory() as td:
            tmp_csv = os.path.join(td, "COVID-19_hospitalizations_preprocessed.csv")
            urllib.request.urlretrieve(PREPROC_RKI_URL, tmp_csv)
            df = pd.read_csv(tmp_csv)
    arrs = _extract_rki_panels(df, clip_negative=True)
    out_path = os.path.join(DATA_DIR, "rki_clean_triangles.npz")
    np.savez_compressed(out_path, **arrs)
    return {
        "file": "data/rki_clean_triangles.npz",
        "sha256": sha256_file(out_path),
        "n_days": int(len(arrs["dates"])),
        "n_days_d40": int(len(arrs["dates_d40"])),
        "date_range": [str(arrs["dates"][0]), str(arrs["dates"][-1])],
        "n_states": int(len(arrs["state_names"])),
        "age_strata": arrs["age_names"].astype(str).tolist(),
        "preprocessing": "KITmetricslab backward negative-increment reallocation",
    }


def stage_raw_rki(clean_dates: np.ndarray) -> dict:
    """Download raw un-preprocessed KIT RKI CSV, align exact date window, keep signed increments."""
    with tempfile.TemporaryDirectory() as td:
        raw_csv = os.path.join(td, "COVID-19_hospitalizations.csv")
        urllib.request.urlretrieve(RAW_RKI_URL, raw_csv)
        df = pd.read_csv(raw_csv)
    # Align date upper bound to clean dataset (2024-11-29 + 21d horizon = 2024-12-20, plus buffer)
    max_raw_date = pd.to_datetime(clean_dates[-1]) + pd.Timedelta(days=DELAY_MAX)
    df = df[pd.to_datetime(df["date"]) <= max_raw_date].copy()
    arrs = _extract_rki_panels(df, clip_negative=False)
    assert np.array_equal(arrs["dates"], clean_dates), "Aligned date mismatch between raw and preprocessed RKI"

    neg_cells_st = int((arrs["states_00plus"] < 0).sum())
    frac_neg_st = float((arrs["states_00plus"] < 0).mean())
    neg_cells_d40 = int((arrs["states_d40"] < 0).sum())

    out_path = os.path.join(DATA_DIR, "rki_raw_triangles.npz")
    np.savez_compressed(out_path, **arrs)
    return {
        "file": "data/rki_raw_triangles.npz",
        "sha256": sha256_file(out_path),
        "upstream_url": RAW_RKI_URL,
        "n_days": int(len(arrs["dates"])),
        "n_days_d40": int(len(arrs["dates_d40"])),
        "neg_cells_states_d21": neg_cells_st,
        "frac_neg_states_d21": frac_neg_st,
        "neg_cells_states_d40": neg_cells_d40,
        "preprocessing": "None (exact signed raw increments preserved)",
    }


def stage_pr_dengue() -> dict:
    """Download NobBS::denguedat.RData and build exact weekly Puerto Rico Dengue triangle (D=8w)."""
    with tempfile.TemporaryDirectory() as td:
        rdata = os.path.join(td, "denguedat.RData")
        out_csv = os.path.join(td, "dengue_cases.csv")
        urllib.request.urlretrieve(DENGUE_RDATA_URL, rdata)
        r_script = (
            f"load('{rdata.replace(os.sep, '/')}'); "
            f"write.csv(denguedat, '{out_csv.replace(os.sep, '/')}', row.names=FALSE)"
        )
        subprocess.run(["Rscript", "-e", r_script], check=True)
        df = pd.read_csv(out_csv)

    df["onset"] = pd.to_datetime(df["onset_week"])
    df["report"] = pd.to_datetime(df["report_week"])
    df["lag_w"] = ((df["report"] - df["onset"]).dt.days // 7).astype(int)
    assert (df["lag_w"] >= 0).all()

    full_weeks = pd.date_range(df["onset"].min(), df["onset"].max(), freq="7D")
    n_w = len(full_weeks)
    w_map = {d: i for i, d in enumerate(full_weeks)}
    weekly_inc = np.zeros((n_w, DENGUE_DMAX + 1), dtype=np.float32)
    y_ov = np.zeros(n_w, dtype=np.float32)

    for row in df.itertuples(index=False):
        wi = w_map[row.onset]
        lw = int(row.lag_w)
        if lw <= DENGUE_DMAX:
            weekly_inc[wi, lw] += 1.0
        else:
            y_ov[wi] += 1.0

    # Trim at max report_week - 26w so every retained onset week has exact 26-week finalized totals (1,069 weeks)
    max_rep = df["report"].max()
    mature_mask = (full_weeks + pd.Timedelta(weeks=26)) <= max_rep
    n_mat = int(mature_mask.sum())
    weekly_inc = weekly_inc[:n_mat]
    y_ov = y_ov[:n_mat]
    dates = full_weeks[:n_mat].strftime("%Y-%m-%d").to_numpy().astype("U10")

    out_path = os.path.join(DATA_DIR, "pr_dengue_triangle.npz")
    np.savez_compressed(out_path, weekly_inc=weekly_inc, y_ov=y_ov, dates=dates)
    return {
        "file": "data/pr_dengue_triangle.npz",
        "sha256": sha256_file(out_path),
        "upstream_url": DENGUE_RDATA_URL,
        "license": "GPL-3 (NobBS CRAN package example dataset)",
        "n_weeks": int(n_mat),
        "n_cases": int(weekly_inc.sum() + y_ov.sum()),
        "date_range": [str(dates[0]), str(dates[-1])],
        "delay_max_weeks": DENGUE_DMAX,
    }


def stage_v2_from_local() -> dict:
    from v2_simulator import DICHOTOMY_REGIMES, generate_v2_dichotomy_suite

    v2 = generate_v2_dichotomy_suite()
    out_path = os.path.join(DATA_DIR, "v2_dichotomy_suite.npz")
    np.savez_compressed(
        out_path,
        T_obs=v2["T_obs"].astype(np.float32),
        y_final=v2["y_final"].astype(np.float32),
        regime_names=v2["regime_names"],
        h1_freeze_days=v2["h1_freeze_days"].astype(np.int64),
    )
    return {
        "file": "data/v2_dichotomy_suite.npz",
        "sha256": sha256_file(out_path),
        "generator": "src/v2_simulator.py (self-contained, MIT)",
        "regimes": list(DICHOTOMY_REGIMES),
        "n_outbreaks": int(len(v2["y_final"])),
    }


def write_b5_config(manifest: dict) -> None:
    b5_path = os.path.join(DATA_DIR, "b5_rki_de_predictions.npz")
    cfg = {
        "model_name": "B5_Structured_Surveillance_NPE_Tri",
        "role": "External frozen neural baseline (black-box posterior check)",
        "architecture": {
            "summary_network": "Multi-scale 1D-CNN + triangle summary encoder",
            "summary_dim": 112,
            "flow_type": "Coupling spline normalizing flow",
            "flow_layers": 8,
            "flow_hidden": 176,
            "posterior_draws_per_window": 200,
            "inference_seed": 20261202,
        },
        "training_contract": {
            "source": "Synthetic epidemic reporting simulator (zero RKI training samples)",
            "window_length_days": 84,
            "delay_horizon_days": 21,
            "evaluation_windows": 1230,
            "window_end_indices": [83, 1312],
        },
        "staged_predictions_file": "data/b5_rki_de_predictions.npz",
        "staged_predictions_sha256": sha256_file(b5_path),
    }
    with open(os.path.join(DATA_DIR, "b5_model_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    manifest["datasets"]["b5_rki_de"] = {
        "file": "data/b5_rki_de_predictions.npz",
        "sha256": cfg["staged_predictions_sha256"],
        "config_file": "data/b5_model_config.json",
        "n_windows": 1230,
        "c_range": [83, 1312],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", nargs="+", default=["rki", "raw", "dengue", "v2"], choices=["rki", "raw", "dengue", "v2"])
    args = ap.parse_args()
    os.makedirs(DATA_DIR, exist_ok=True)

    man_path = os.path.join(DATA_DIR, "data_manifest.json")
    manifest = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else {"datasets": {}}

    rki_path = os.path.join(DATA_DIR, "rki_clean_triangles.npz")
    if "rki" in args.steps:
        print("Staging preprocessed RKI (D=21 & D=40)...")
        manifest["datasets"]["rki"] = stage_rki()
    clean_dates = np.load(rki_path, allow_pickle=False)["dates"]

    if "raw" in args.steps:
        print("Staging raw un-preprocessed RKI (signed increments)...")
        manifest["datasets"]["rki_raw"] = stage_raw_rki(clean_dates)

    if "dengue" in args.steps:
        print("Staging Puerto Rico Dengue weekly reporting triangle...")
        manifest["datasets"]["pr_dengue"] = stage_pr_dengue()

    if "v2" in args.steps:
        print("Generating self-contained v2 dichotomy suite via src/v2_simulator.py...")
        manifest["datasets"]["v2"] = stage_v2_from_local()

    write_b5_config(manifest)
    manifest["upstream_licenses"] = {
        "rki_kit_hub": "RKI data CC-BY-4.0; KITmetricslab code MIT (see https://github.com/KITmetricslab/hospitalization-nowcast-hub)",
        "pr_dengue_nobbs": "GPL-3 example dataset from CRAN NobBS package (McGough et al., 2020)",
        "v2_synthetic": "MIT (generated by src/v2_simulator.py)",
    }

    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print("Wrote", man_path)
    for k, v in manifest["datasets"].items():
        print(f"  [{k}] {v['file']} sha256={v['sha256'][:16]}...")


if __name__ == "__main__":
    main()
