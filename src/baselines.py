"""
Independent non-conformal and static-inflation comparators plus a weekday-aligned
cross-lag backfill volume drop detector for withholding classification:
  1. `run_static_inflation_curve`: constant additive offset `Static + c` frontier
  2. `run_empirical_rolling_baseline`: causal rolling empirical residual quantile
     (Johnson et al., 2025 `baselinenowcast`-style historical error interval)
  3. `run_backfill_drop_detector`: causal same-weekday cross-lag backfill monitor
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from et_aci import ALPHA_DEFAULT, Q_MAX_DEFAULT, Q_MIN_DEFAULT, _summarize_one_sided


def run_static_inflation_curve(
    y_final: np.ndarray,
    n_hat: np.ndarray,
    q0_U: float,
    eval_start: int,
    eval_end: int,
    offsets: Sequence[float] | None = None,
    window_masks: Dict[str, np.ndarray] | None = None,
    alpha: float = ALPHA_DEFAULT,
    q_min: float = Q_MIN_DEFAULT,
    q_max: float = Q_MAX_DEFAULT,
    y_eval: np.ndarray | None = None,
) -> list[dict]:
    """Evaluate constant inflation `q_U = clip(q0_U + offset, q_min, q_max)` across widths."""
    if offsets is None:
        offsets = np.linspace(0.0, 1.8, 37)
    y_score = y_final if y_eval is None else y_eval
    N, T = y_score.shape
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    sl = slice(eval_start, eval_end)
    pts = []
    for off in offsets:
        q_val = float(np.clip(q0_U + float(off), q_min, q_max))
        summ = _summarize_one_sided(np.full((N, T), q_val), y_score, log_nhat, sl, alpha, window_masks)
        pts.append({
            "offset": float(off),
            "overall": {"cov": summ["overall"]["cov_mean"], "width": summ["overall"]["width_mean"], "score": summ["overall"]["score_mean"]},
            "windows": {wn: {"cov": w["cov_mean"], "width": w["width_mean"], "score": w["score_mean"]} for wn, w in summ["windows"].items()},
        })
    return pts


def run_empirical_rolling_baseline(
    y_final: np.ndarray,
    n_hat: np.ndarray,
    H: int,
    cal_start: int,
    cal_end: int,
    eval_start: int,
    eval_end: int,
    roll_win: int | None = 60,
    window_masks: Dict[str, np.ndarray] | None = None,
    alpha: float = ALPHA_DEFAULT,
    q_min: float = Q_MIN_DEFAULT,
    q_max: float = Q_MAX_DEFAULT,
    return_trajectories: bool = False,
    y_eval: np.ndarray | None = None,
) -> dict:
    """
    Non-conformal online historical-error uncertainty baseline:
    issues the empirical (1 - alpha) quantile of trailing `roll_win` matured
    log-residuals `log(1 + y_final[t]) - log(1 + n_hat[t])` strictly over
    t in [max(cal_start, c - H - roll_win), c - H) (or [cal_start, c - H) when
    `roll_win is None` for an expanding window), matching Delayed-ACI freshness.
    """
    y_score = y_final if y_eval is None else y_eval
    N, T = y_final.shape
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    res_all = np.log1p(np.maximum(y_final, 0.0)) - log_nhat
    q0_U = float(np.clip(max(float(np.quantile(res_all[:, cal_start:cal_end], 1.0 - alpha)), 0.03), q_min, q_max))
    sl = slice(eval_start, eval_end)

    qU = np.full((N, T), q0_U, dtype=np.float64)
    for c in range(eval_start, eval_end):
        t_hi = c - H
        t_lo = cal_start if roll_win is None else max(cal_start, t_hi - roll_win)
        if t_hi - t_lo >= 10:
            q_loc = np.quantile(res_all[:, t_lo:t_hi], 1.0 - alpha, axis=1)
            qU[:, c] = np.clip(np.maximum(q_loc, 0.02), q_min, q_max)
        else:
            qU[:, c] = q0_U

    return _summarize_one_sided(qU, y_score, log_nhat, sl, alpha, window_masks, return_trajectories)


def run_backfill_drop_detector(
    Y_inc: np.ndarray,
    eval_start: int,
    eval_end: int,
    min_lag: int = 4,
    ratio_thresh: float = 0.35,
) -> np.ndarray:
    """
    Causal weekday-aligned cross-lag backfill drop detector:
    sums incoming older-lag increments `sum_{d=min_lag}^{D} max(Y_{c-d, d}, 0)` arriving
    on calendar day `c` and checks whether the trailing 3-day backfill volume drops below
    `ratio_thresh` of its same-weekday trailing 4-week median. Because delay shifts retain
    older-lag backfill whereas freezes suppress all diagonals simultaneously, this cleanly
    separates withholding freezes from delay-shift anomalies.
    """
    N, T, Dp1 = Y_inc.shape
    backfill = np.zeros((N, T), dtype=np.float64)
    for c in range(Dp1, T):
        s = np.zeros(N, dtype=np.float64)
        for d in range(min_lag, Dp1):
            s += np.maximum(Y_inc[:, c - d, d], 0.0)
        backfill[:, c] = s

    flags = np.zeros((N, T), dtype=bool)
    for c in range(max(eval_start, Dp1 + 30), eval_end):
        cur3 = backfill[:, c - 2 : c + 1].sum(axis=1)
        hist3 = np.stack([backfill[:, c - 7 * w - 2 : c - 7 * w + 1].sum(axis=1) for w in range(1, 5)], axis=1)
        base_med = np.median(hist3, axis=1)
        flags[:, c] = (base_med >= 5.0) & (cur3 < ratio_thresh * base_med)
    return flags


def run_delayed_conformal_pid(
    y_final: np.ndarray,
    n_hat: np.ndarray,
    H: int,
    cal_start: int,
    cal_end: int,
    eval_start: int,
    eval_end: int,
    eta: float = 0.05,
    ki: float = 0.05,
    c_sat: float = 1.0,
    decay: float = 0.95,
    window_masks: Dict[str, np.ndarray] | None = None,
    alpha: float = ALPHA_DEFAULT,
    q_min: float = Q_MIN_DEFAULT,
    q_max: float = Q_MAX_DEFAULT,
    return_trajectories: bool = False,
    y_eval: np.ndarray | None = None,
) -> dict:
    """
    Causal Wait-H Delayed Conformal PID controller (Angelopoulos et al., 2023):
    adds a saturating tangent error integrator `ki * tanh(r_sum / c_sat)` over the
    proportional P-controller `q_base`, updating strictly on lag-H observed counts `y_final`.
    """
    y_score = y_final if y_eval is None else y_eval
    N, T = y_final.shape
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    res_cal = np.log1p(np.maximum(y_final[:, cal_start:cal_end], 0.0)) - log_nhat[:, cal_start:cal_end]
    q0_U = float(np.clip(max(float(np.quantile(res_cal, 1.0 - alpha)), 0.03), q_min, q_max))
    sl = slice(eval_start, eval_end)

    q_base = np.full(N, q0_U, dtype=np.float64)
    r_sum = np.zeros(N, dtype=np.float64)
    qU = np.full((N, T), q0_U, dtype=np.float64)
    err = np.zeros((N, T), dtype=np.float64)

    for c in range(eval_start, eval_end):
        q_c = np.clip(q_base + ki * np.tanh(r_sum / max(c_sat, 1e-12)), q_min, q_max)
        qU[:, c] = q_c
        Uc = np.expm1(log_nhat[:, c] + q_c)
        err[:, c] = (y_final[:, c] > Uc).astype(np.float64)
        ts = c - H
        if ts >= eval_start:
            e_diff = err[:, ts] - alpha
            q_base = np.clip(q_base + eta * e_diff, q_min, q_max)
            r_sum = decay * r_sum + e_diff

    return _summarize_one_sided(qU, y_score, log_nhat, sl, alpha, window_masks, return_trajectories)


def compute_backfill_detector_roc(
    pos_Y_list: Sequence[np.ndarray],
    neg_Y_list: Sequence[np.ndarray],
    t_shock: int,
    win_days: int = 4,
    min_lag: int = 4,
    thresholds: Sequence[float] | None = None,
) -> dict:
    """
    Evaluate episode-level TPR, FPR, and ROC-AUC of `run_backfill_drop_detector`
    within `[t_shock + 1, t_shock + win_days]` across candidate `ratio_thresh` cutoffs.
    """
    if thresholds is None:
        thresholds = [0.05, 0.10, 0.20, 0.30, 0.35, 0.45, 0.60, 0.80, 1.00, 1.25, 1.50]

    def _scores(Y_list: Sequence[np.ndarray]) -> np.ndarray:
        # Minimum daily ratio (cur3 / base_med) over days [t_shock+1, t_shock+win_days] per series
        out_min = []
        for Y_inc in Y_list:
            N, T, Dp1 = Y_inc.shape
            backfill = np.zeros((N, T), dtype=np.float64)
            for c in range(Dp1, T):
                s = np.zeros(N, dtype=np.float64)
                for d in range(min_lag, Dp1):
                    s += np.maximum(Y_inc[:, c - d, d], 0.0)
                backfill[:, c] = s
            day_ratios = []
            for c in range(t_shock + 1, t_shock + win_days + 1):
                cur3 = backfill[:, c - 2 : c + 1].sum(axis=1)
                hist3 = np.stack([backfill[:, c - 7 * w - 2 : c - 7 * w + 1].sum(axis=1) for w in range(1, 5)], axis=1)
                base_med = np.median(hist3, axis=1)
                rat = np.where(base_med >= 5.0, cur3 / np.maximum(base_med, 1e-12), np.inf)
                day_ratios.append(rat)
            out_min.append(np.min(np.stack(day_ratios, axis=1), axis=1))
        return np.concatenate(out_min, axis=0)

    pos_s = _scores(pos_Y_list)
    neg_s = _scores(neg_Y_list)
    # Pairwise ROC-AUC via trapezoidal integration across sorted thresholds
    curve = []
    fprs, tprs = [0.0], [0.0]
    for th in sorted(float(x) for x in thresholds):
        tpr = float((pos_s < th).mean())
        fpr = float((neg_s < th).mean())
        curve.append({"threshold": th, "tpr": tpr, "fpr": fpr})
        fprs.append(fpr)
        tprs.append(tpr)
    fprs.append(1.0)
    tprs.append(1.0)
    auc = float(np.trapezoid(tprs, fprs)) if hasattr(np, "trapezoid") else float(np.trapz(tprs, fprs))
    return {"auc": auc, "curve": curve, "n_pos": int(pos_s.size), "n_neg": int(neg_s.size)}
