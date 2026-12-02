#!/usr/bin/env python3
"""
Stage standalone, SHA-256-verified data extracts into `data/` so `et-aci-nowcasting`
runs with zero sibling-repo dependencies after cloning:
  1. `data/rki_clean_triangles.npz` (DE 00+, 16 States 00+, DE 6 age strata, 1,334 days)
  2. `data/v2_dichotomy_suite.npz` (8 dichotomy regimes from T2 v2, 800 outbreaks)
  3. `data/b5_rki_de_predictions.npz` (frozen B5-NPE sliding 84d predictions on DE days 83..1312)
  4. `data/data_manifest.json` (SHA-256 digests & provenance)

Usage (needs PyTorch only if regenerating `b5_rki_de_predictions.npz`):
    <torch_python> -B code/stage_standalone_data.py
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np

CODE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJ_DIR = os.path.dirname(CODE_DIR)
WORK_ROOT = os.path.dirname(PROJ_DIR)
T2_DIR = os.path.join(WORK_ROOT, "t2-formal-study")
DATA_DIR = os.path.join(PROJ_DIR, "data")

DELAY_MAX = 21


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stage_rki() -> dict:
    import pandas as pd

    csv_path = os.path.join(
        T2_DIR, "real_data", "raw", "COVID-19_hospitalizations_preprocessed.csv"
    )
    df = pd.read_csv(csv_path)
    df["date"] = pd.to_datetime(df["date"])
    lag_cols = [f"value_{d}d" for d in range(DELAY_MAX + 1)]

    def extract_mat(loc: str, ag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = df[(df["location"] == loc) & (df["age_group"] == ag)].sort_values("date").reset_index(drop=True)
        diffs = g["date"].diff().dropna().dt.days
        assert (diffs == 1).all(), f"Non-consecutive dates in {loc} {ag}"
        g = g.iloc[: len(g) - DELAY_MAX].reset_index(drop=True)
        mat = g[lag_cols].to_numpy(dtype=np.float32)
        assert not np.isnan(mat).any(), f"Unexpected NaNs in {loc} {ag}"
        mat = np.maximum(mat, 0.0)
        return mat, g["date"].dt.day_of_week.to_numpy(dtype=np.int64), g["date"].dt.strftime("%Y-%m-%d").to_numpy()

    de_00, dow, dates = extract_mat("DE", "00+")
    state_names = sorted(l for l in df["location"].unique() if l != "DE")
    states_00 = np.stack([extract_mat(s, "00+")[0] for s in state_names], axis=0)
    age_names = ["00-04", "05-14", "15-34", "35-59", "60-79", "80+"]
    de_ages = np.stack([extract_mat("DE", a)[0] for a in age_names], axis=0)

    out_path = os.path.join(DATA_DIR, "rki_clean_triangles.npz")
    np.savez_compressed(
        out_path,
        de_00plus=de_00,
        states_00plus=states_00,
        state_names=np.asarray(state_names, dtype="U16"),
        de_ages=de_ages,
        age_names=np.asarray(age_names, dtype="U16"),
        dow=dow,
        dates=dates.astype("U10"),
    )
    return {
        "file": "data/rki_clean_triangles.npz",
        "sha256": sha256_file(out_path),
        "n_days": int(len(dates)),
        "date_range": [str(dates[0]), str(dates[-1])],
        "n_states": int(len(state_names)),
        "age_strata": age_names,
    }


def stage_v2_dichotomy() -> dict:
    v2_path = os.path.join(T2_DIR, "benchmark", "frozen_suite_v2.npz")
    d = np.load(v2_path, allow_pickle=False)
    reg = d["regime_names"].astype(str)
    wanted = (
        "P0_Base", "P8_Drift", "P1_Step3", "P2_Step6",
        "P7_Step6Freeze5", "P4_Freeze3", "P5_Freeze5", "P6_Freeze7",
    )
    keep = np.isin(reg, wanted)
    rng_h1 = np.random.default_rng(20270102)
    _ = rng_h1.integers(0, 7, size=100)
    h1_days = rng_h1.integers(20, 46, size=100)

    out_path = os.path.join(DATA_DIR, "v2_dichotomy_suite.npz")
    np.savez_compressed(
        out_path,
        T_obs=d["T_obs"][keep].astype(np.float32),
        y_final=d["y_final"][keep].astype(np.float32),
        regime_names=reg[keep],
        h1_freeze_days=h1_days.astype(np.int64),
    )
    return {
        "file": "data/v2_dichotomy_suite.npz",
        "sha256": sha256_file(out_path),
        "regimes": list(wanted),
        "n_outbreaks": int(keep.sum()),
    }


def stage_b5_rki_predictions(rki_npz_path: str) -> dict:
    import torch

    torch.set_num_threads(int(os.environ.get("ETACI_THREADS", "4")))
    sys.path.insert(0, os.path.join(T2_DIR, "benchmark"))
    sys.path.insert(0, os.path.join(T2_DIR, "sbi"))
    from simulator import DELAY_MAX as SIM_DMAX, TRUNC_MASK, extract_triangle_features  # noqa: E402
    from track_b_models import StructuredSurveillanceJointNPE  # noqa: E402

    rki = np.load(rki_npz_path, allow_pickle=False)
    de_inc = rki["de_00plus"].astype(np.float64)  # (1334, 22)
    T_all = de_inc.shape[0]
    # Build causal 84-day truncated triangles ending at day c = 83..1312 (1,230 windows)
    c_start, c_end = 83, T_all - DELAY_MAX  # 83..1312 inclusive -> range(83, 1313)
    c_idx = np.arange(c_start, c_end)
    W = 84
    B = len(c_idx)
    T_win = np.zeros((B, W, SIM_DMAX + 1), dtype=np.float32)
    y_win = np.zeros((B, W), dtype=np.float32)
    mask = TRUNC_MASK.astype(np.float32)  # (84, 22)
    for idx_b, c in enumerate(c_idx):
        sl_inc = de_inc[c - W + 1 : c + 1, :].astype(np.float32)
        T_obs_i = sl_inc * mask
        T_win[idx_b] = T_obs_i
        y_win[idx_b] = T_obs_i.sum(axis=-1)

    tri_feats = extract_triangle_features(y_win, T_win)
    ckpt = os.path.join(T2_DIR, "sbi", "checkpoints_b", "B5_Structured_Surveillance_NPE_Tri.pt")
    model = StructuredSurveillanceJointNPE(summary_dim=112, flow_layers=8, flow_hidden=176)
    model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True), strict=True)
    model.eval()

    torch.manual_seed(20261202)
    s_med = np.zeros(B, dtype=np.float64)
    s_q10 = np.zeros(B, dtype=np.float64)
    s_q90 = np.zeros(B, dtype=np.float64)
    s_std = np.zeros(B, dtype=np.float64)
    with torch.no_grad():
        for i in range(0, B, 128):
            sl = slice(i, min(i + 128, B))
            _, _, yf14, _ = model.sample_joint(y_win[sl], tri_feats[sl], num_samples=200)
            s_draws = yf14[:, :, -7:].sum(axis=2)  # (b, 200) 7-day rolling sum draws
            s_med[sl] = np.median(s_draws, axis=1)
            s_q10[sl] = np.quantile(s_draws, 0.10, axis=1)
            s_q90[sl] = np.quantile(s_draws, 0.90, axis=1)
            s_std[sl] = np.std(s_draws, axis=1)

    out_path = os.path.join(DATA_DIR, "b5_rki_de_predictions.npz")
    np.savez_compressed(
        out_path,
        c_indices=c_idx.astype(np.int64),
        s_med=s_med,
        s_q10=s_q10,
        s_q90=s_q90,
        s_std=s_std,
    )
    return {
        "file": "data/b5_rki_de_predictions.npz",
        "sha256": sha256_file(out_path),
        "n_windows": int(B),
        "c_range": [int(c_start), int(c_end - 1)],
        "seed": 20261202,
        "checkpoint": "B5_Structured_Surveillance_NPE_Tri.pt",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=("all", "rki_v2", "b5"), default="all")
    args = ap.parse_args()
    t0 = time.perf_counter()
    os.makedirs(DATA_DIR, exist_ok=True)
    man_path = os.path.join(DATA_DIR, "data_manifest.json")
    manifest = json.load(open(man_path, encoding="utf-8")) if os.path.exists(man_path) else {
        "upstream_rki_source": "KITmetricslab hospitalization-nowcast-hub preprocessed CSV (00+ & age strata)",
        "datasets": {},
    }

    if args.step in ("all", "rki_v2"):
        print("Staging standalone RKI triangles...", flush=True)
        manifest["datasets"]["rki"] = stage_rki()
        print("Staging standalone T2 v2 dichotomy subset...", flush=True)
        manifest["datasets"]["v2"] = stage_v2_dichotomy()
    if args.step in ("all", "b5"):
        print("Running frozen B5-NPE on 1,230 causal DE windows...", flush=True)
        manifest["datasets"]["b5_rki_de"] = stage_b5_rki_predictions(os.path.join(DATA_DIR, "rki_clean_triangles.npz"))

    manifest["generated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"Done in {time.perf_counter() - t0:.1f}s -> {man_path}")


if __name__ == "__main__":
    main()
