"""
Independent non-conformal and static-inflation comparators plus an online
lag-0 drop detector for withholding detection:
  1. `run_static_inflation_curve`: constant additive offset `Static + c` frontier
  2. `run_empirical_rolling_baseline`: causal rolling empirical residual quantile
     (Johnson et al., 2025 `baselinenowcast`-style historical error interval)
  3. `run_withholding_drop_detector`: causal online monitor of 3-day lag-0 count drops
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
) -> list[dict]:
    """Evaluate constant inflation `q_U = clip(q0_U + offset, q_min, q_max)` across widths."""
    if offsets is None:
        offsets = np.linspace(0.0, 1.8, 37)
    N, T = y_final.shape
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    sl = slice(eval_start, eval_end)
    pts = []
    for off in offsets:
        q_val = float(np.clip(q0_U + float(off), q_min, q_max))
        summ = _summarize_one_sided(np.full((N, T), q_val), y_final, log_nhat, sl, alpha, window_masks)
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
    roll_win: int = 60,
    window_masks: Dict[str, np.ndarray] | None = None,
    alpha: float = ALPHA_DEFAULT,
    q_min: float = Q_MIN_DEFAULT,
    q_max: float = Q_MAX_DEFAULT,
    return_trajectories: bool = False,
) -> dict:
    """
    Non-conformal online historical-error uncertainty baseline:
    issues the empirical (1 - alpha) quantile of trailing `roll_win` matured
    log-residuals `log(1 + y_final[t]) - log(1 + n_hat[t])` over t <= c - H.
    """
    N, T = y_final.shape
    log_nhat = np.log1p(np.maximum(n_hat, 0.0))
    res_all = np.log1p(np.maximum(y_final, 0.0)) - log_nhat
    q0_U = max(float(np.quantile(res_all[:, cal_start:cal_end], 1.0 - alpha)), 0.03)
    sl = slice(eval_start, eval_end)

    qU = np.full((N, T), q0_U, dtype=np.float64)
    for c in range(eval_start, eval_end):
        t_hi = c - H
        t_lo = max(cal_start, t_hi - roll_win)
        if t_hi - t_lo >= 10:
            q_loc = np.quantile(res_all[:, t_lo : t_hi + 1], 1.0 - alpha, axis=1)
            qU[:, c] = np.clip(np.maximum(q_loc, 0.02), q_min, q_max)
        else:
            qU[:, c] = q0_U

    return _summarize_one_sided(qU, y_final, log_nhat, sl, alpha, window_masks, return_trajectories)


def run_withholding_drop_detector(
    Y_inc: np.ndarray,
    eval_start: int,
    eval_end: int,
    lookback: int = 28,
    ratio_thresh: float = 0.45,
) -> np.ndarray:
    """
    Causal online withholding detector checking whether the 3-day trailing sum of
    day-0 reported increments falls below `ratio_thresh` of its baseline median
    over `[c - lookback - 2, c - 3]`. Returns boolean flag matrix `(N, T)`.
    """
    N, T, _ = Y_inc.shape
    y0 = np.maximum(Y_inc[:, :, 0], 0.0)
    flags = np.zeros((N, T), dtype=bool)
    for c in range(max(eval_start, lookback + 3), eval_end):
        cur3 = y0[:, c - 2 : c + 1].sum(axis=1)
        hist3 = np.stack([y0[:, s - 2 : s + 1].sum(axis=1) for s in range(c - lookback, c - 2)], axis=1)
        base_med = np.median(hist3, axis=1)
        flags[:, c] = (base_med >= 5.0) & (cur3 < ratio_thresh * base_med)
    return flags
