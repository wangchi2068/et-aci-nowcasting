"""
Unclamped conformal evaluation metrics, causal exogenous surge masks,
Pareto frontier / width-matched comparison helpers, 28-day block bootstrap,
and calendar-clustered shock-episode inference.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np


def define_rki_winter_waves(
    dates: np.ndarray,
    n_loc: int,
    eval_start: int,
    eval_end: int,
) -> np.ndarray:
    """
    Purely calendar-exogenous German RKI winter / major-variant wave periods:
    2021-10-15..2022-04-01 (Delta + Omicron BA.1/BA.2),
    2022-09-15..2023-01-15 (Autumn/Winter 2022-23), and
    2023-10-15..2024-01-15 (Winter 2023-24), intersected with [eval_start, eval_end).
    Zero dependence on finalized counts, model predictions, or coverage outcomes.
    """
    T = len(dates)
    d_str = np.asarray(dates, dtype=str)
    cal = np.zeros(T, dtype=bool)
    for ds, de in (("2021-10-15", "2022-04-01"), ("2022-09-15", "2023-01-15"), ("2023-10-15", "2024-01-15")):
        cal |= (d_str >= ds) & (d_str <= de)
    cal[:eval_start] = False
    cal[eval_end:] = False
    return np.broadcast_to(cal[None, :], (n_loc, T)).copy()


def define_dengue_high_season(
    dates: np.ndarray,
    eval_start: int,
    eval_end: int,
) -> np.ndarray:
    """
    Purely calendar-exogenous Puerto Rico Dengue high-transmission season
    (August-December, months 8..12) intersected with [eval_start, eval_end).
    """
    T = len(dates)
    months = np.array([int(str(s)[5:7]) for s in dates], dtype=np.int64)
    cal = np.isin(months, [8, 9, 10, 11, 12])
    cal[:eval_start] = False
    cal[eval_end:] = False
    return cal[None, :].copy()


def summarize_unclamped_comparison(
    cov_d: float,
    cov_et: float,
    w_d: float,
    w_et: float,
    nominal: float = 0.90,
) -> dict:
    """
    Report unclamped signed nominal gaps, absolute percentage-point gain, and
    qualified relative deficit reduction (never clamping negative deficits to +100%).
    """
    gap_d = cov_d - nominal
    gap_et = cov_et - nominal
    abs_gain_pp = 100.0 * (cov_et - cov_d)

    if cov_d >= nominal and cov_et >= nominal:
        status = "both_above_nominal"
        rel_red = None
    elif cov_d < nominal and cov_et >= nominal:
        status = "exceeds_nominal"
        rel_red = None
    elif cov_d < nominal and cov_et < nominal:
        status = "both_under_nominal"
        rel_red = 1.0 - (nominal - cov_et) / (nominal - cov_d)
    else:
        status = "delayed_above_et_below"
        rel_red = None

    return {
        "cov_delayed": float(cov_d),
        "cov_et": float(cov_et),
        "width_delayed": float(w_d),
        "width_et": float(w_et),
        "signed_gap_delayed_pp": float(100.0 * gap_d),
        "signed_gap_et_pp": float(100.0 * gap_et),
        "abs_gain_pp": float(abs_gain_pp),
        "status": status,
        "rel_deficit_red": float(rel_red) if rel_red is not None else None,
    }


def pareto_hull_and_halfwidth(
    delayed_pts: List[dict],
    et_pts: List[dict],
    nominal: float = 0.90,
    ref_eta_d: float = 0.10,
) -> dict:
    """
    Construct monotone upper Pareto hull of ET-ACI and compute:
      - comparison at pre-specified Delayed-ACI step size `ref_eta_d`
      - comparison at Delayed-ACI's peak coverage point (reported transparently alongside fixed-eta)
      - minimum ET-ACI width matching Delayed's peak / reference coverage
    """
    ec_sorted = sorted(et_pts, key=lambda r: r["width"])
    et_hull: List[dict] = []
    max_c = -1.0
    for p in ec_sorted:
        if p["cov"] >= max_c - 1e-9:
            et_hull.append(p)
            max_c = p["cov"]

    hw = np.array([p["width"] for p in et_hull], dtype=np.float64)
    hc = np.array([p["cov"] for p in et_hull], dtype=np.float64)
    hs = np.array([p["score"] for p in et_hull], dtype=np.float64)

    pos_d = [p for p in delayed_pts if p["eta"] > 0]
    d_peak = max(pos_d, key=lambda r: (r["cov"], -r["width"]))
    d_ref = min(pos_d, key=lambda r: abs(r["eta"] - ref_eta_d))
    d_best_sc = min(delayed_pts, key=lambda r: r["score"])
    e_best_sc = min(et_pts, key=lambda r: r["score"])

    def eval_at_width(wd: float, cd: float, sd: float, eta_d: float) -> dict | None:
        if wd < hw[0] - 0.01 or wd > hw[-1] + 0.02:
            cands = [p for p in et_pts if p["width"] <= wd + 0.015]
            if not cands:
                return None
            bp = max(cands, key=lambda r: r["cov"])
            ce, se, we = bp["cov"], bp["score"], bp["width"]
        else:
            wc = float(np.clip(wd, hw[0], hw[-1]))
            ce = float(np.interp(wc, hw, hc))
            se = float(np.interp(wc, hw, hs))
            we = wd
        comp = summarize_unclamped_comparison(cd, ce, wd, we, nominal=nominal)
        comp["eta_delayed"] = float(eta_d)
        comp["score_delayed"] = float(sd)
        comp["score_et"] = float(se)
        return comp

    matched_at_peak = eval_at_width(d_peak["width"], d_peak["cov"], d_peak["score"], d_peak["eta"])
    matched_at_ref = eval_at_width(d_ref["width"], d_ref["cov"], d_ref["score"], d_ref["eta"])

    if hc[-1] >= d_peak["cov"] - 1e-9:
        w_et_match_cov = float(np.interp(d_peak["cov"], hc, hw))
        beats = [p for p in et_hull if p["cov"] >= d_peak["cov"] - 1e-9]
        disc_beat = min(beats, key=lambda r: r["width"]) if beats else None
        width_ratio_interp = float(w_et_match_cov / max(d_peak["width"], 1e-9))
        width_ratio_disc = float(disc_beat["width"] / max(d_peak["width"], 1e-9)) if disc_beat else None
    else:
        w_et_match_cov = None
        disc_beat = None
        width_ratio_interp = None
        width_ratio_disc = None

    return {
        "delayed_peak": d_peak,
        "delayed_ref": d_ref,
        "delayed_best_score": d_best_sc,
        "et_best_score": e_best_sc,
        "matched_at_peak": matched_at_peak,
        "matched_at_ref": matched_at_ref,
        "halfwidth_beat": {
            "delayed_peak_cov": float(d_peak["cov"]),
            "delayed_peak_width": float(d_peak["width"]),
            "et_interp_width_for_same_cov": w_et_match_cov,
            "width_ratio_interp": width_ratio_interp,
            "et_discrete_beat_point": disc_beat,
            "width_ratio_discrete": width_ratio_disc,
        },
        "et_hull": et_hull,
    }


def block_bootstrap_pair(
    cov_et: np.ndarray,       # (N, L)
    cov_d: np.ndarray,        # (N, L)
    w_et: np.ndarray,         # (N, L)
    w_d: np.ndarray,          # (N, L)
    pb_et: np.ndarray,        # (N, L)
    pb_d: np.ndarray,         # (N, L)
    block_len: int = 28,
    n_boot: int = 2000,
    seed: int = 20261202,
    active_mask: np.ndarray | None = None,
) -> dict:
    """
    Joint temporal + spatial block bootstrap: partitions calendar axis L into
    disjoint blocks of length `block_len` and resamples blocks jointly across all N.
    """
    N, L = cov_et.shape
    if active_mask is None:
        active_mask = np.ones((N, L), dtype=bool)

    d_cov = cov_et - cov_d
    d_w = w_et - w_d
    d_pb = pb_et - pb_d

    b_cnt, b_dc, b_dw, b_dp, b_c_et, b_c_d = [], [], [], [], [], []
    for st in range(0, L, block_len):
        en = min(L, st + block_len)
        m = active_mask[:, st:en]
        n_act = int(m.sum())
        if n_act == 0:
            continue
        b_cnt.append(n_act)
        b_dc.append(float(d_cov[:, st:en][m].sum()))
        b_dw.append(float(d_w[:, st:en][m].sum()))
        b_dp.append(float(d_pb[:, st:en][m].sum()))
        b_c_et.append(float(cov_et[:, st:en][m].sum()))
        b_c_d.append(float(cov_d[:, st:en][m].sum()))

    cnt = np.asarray(b_cnt, dtype=np.float64)
    dc = np.asarray(b_dc, dtype=np.float64)
    dw = np.asarray(b_dw, dtype=np.float64)
    dp = np.asarray(b_dp, dtype=np.float64)
    ce = np.asarray(b_c_et, dtype=np.float64)
    cd = np.asarray(b_c_d, dtype=np.float64)

    n_blk = len(cnt)
    if n_blk == 0:
        return {"n_blocks": 0, "block_len": int(block_len), "n_boot": int(n_boot)}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_blk, size=(n_boot, n_blk))
    tot = np.maximum(cnt[idx].sum(axis=1), 1.0)

    def ci95(arr: np.ndarray, obs: float) -> Tuple[float, float, float]:
        return float(obs), float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975))

    tot_obs = float(cnt.sum())
    return {
        "n_blocks": int(n_blk),
        "block_len": int(block_len),
        "n_boot": int(n_boot),
        "cov_diff_pp": [100.0 * v for v in ci95(dc[idx].sum(axis=1) / tot, dc.sum() / tot_obs)],
        "width_diff": list(ci95(dw[idx].sum(axis=1) / tot, dw.sum() / tot_obs)),
        "pinball_diff": list(ci95(dp[idx].sum(axis=1) / tot, dp.sum() / tot_obs)),
        "cov_et_ci": list(ci95(ce[idx].sum(axis=1) / tot, ce.sum() / tot_obs)),
        "cov_delayed_ci": list(ci95(cd[idx].sum(axis=1) / tot, cd.sum() / tot_obs)),
    }


def clustered_mean_ci(cluster_vals: np.ndarray, n_boot: int = 2000, seed: int = 20261202) -> Tuple[float, float, float]:
    """Cluster bootstrap 95% CI across independent calendar episode clusters (e.g., 10 start dates)."""
    vals = np.asarray(cluster_vals, dtype=np.float64)
    k = len(vals)
    obs = float(vals.mean())
    if k <= 1:
        return obs, obs, obs
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, k, size=(n_boot, k))
    boots = vals[idx].mean(axis=1)
    return obs, float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))
